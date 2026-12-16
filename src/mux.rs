use crate::error::{Error, Result};
use crate::flac::{AudioPcmF32, EncodedFlacClip, encode_verbatim_flac};
use crate::isom::{
    AvcConfigurationBox, ChunkLargeOffsetBox, ChunkOffsetBox, ColorInfoBox, DINF, DataEntryUrlBox,
    DataReferenceBox, DEFAULT_MATRIX, FileTypeBox, FlacSampleEntryBox, FlacSpecificBox,
    HANDLER_SOUND, HANDLER_VIDEO, HandlerBox, IsomBox, MDAT, MDIA, MINF, MOOV, MediaHeaderBox,
    MovieHeaderBox, STBL, SampleDescriptionBox, SampleSizeBox, SampleToChunkBox,
    SampleToChunkEntry, SoundMediaHeaderBox, SyncSampleBox, TRACK_FLAG_ENABLED,
    TRACK_FLAG_IN_MOVIE, TRAK, TimeToSampleBox, TimeToSampleEntry, TrackHeaderBox,
    VideoMediaHeaderBox, VisualSampleEntryBox, box_header_size, write_box_header,
};

const MOVIE_TIMESCALE: u32 = 1_000_000;

/// One H.264 access unit in 4-byte length-prefixed AVCC format (no Annex-B start codes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedVideoFrame {
    pub data: Vec<u8>,
    pub keyframe: bool,
}

/// Complete constant-frame-rate H.264 clip ready for MP4 muxing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedH264Clip {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Raw H.264 SPS NALU bytes (without start code or length prefix).
    pub sps: Vec<u8>,
    /// Raw H.264 PPS NALU bytes (without start code or length prefix).
    pub pps: Vec<u8>,
    pub frames: Vec<EncodedVideoFrame>,
}

/// Convenience wrapper that encodes planar `f32` PCM as verbatim FLAC and muxes
/// it alongside `video` into a fast-start MP4.
pub fn mux_mp4_pcm(video: &EncodedH264Clip, audio: Option<AudioPcmF32<'_>>) -> Result<Vec<u8>> {
    let encoded_audio = match audio {
        Some(pcm) => Some(encode_verbatim_flac(pcm)?),
        None => None,
    };
    mux_mp4(video, encoded_audio.as_ref())
}

/// Mux a CFR H.264 clip and optional FLAC audio clip into a single-pass
/// fast-start (`ftyp` -> `moov` -> `mdat`) ISO-BMFF MP4.
pub fn mux_mp4(video: &EncodedH264Clip, audio: Option<&EncodedFlacClip>) -> Result<Vec<u8>> {
    validate_video(video)?;
    if let Some(a) = audio {
        validate_audio(a)?;
    }

    let video_payload_len: u64 = video.frames.iter().map(|f| f.data.len() as u64).sum();
    let audio_payload_len: u64 = audio
        .map(|a| a.frames.iter().map(|f| f.data.len() as u64).sum())
        .unwrap_or(0);
    let mdat_payload_len = video_payload_len
        .checked_add(audio_payload_len)
        .ok_or_else(|| Error::Isom("mdat payload length overflow".to_owned()))?;
    let mdat_header_len = box_header_size(mdat_payload_len);

    let ftyp = IsomBox::FileType(FileTypeBox {
        major_brand: *b"isom",
        minor_version: 0x0000_0200,
        compatible_brands: vec![*b"isom", *b"iso2", *b"avc1", *b"mp41"],
    });

    // Two-pass size calculation: build moov once with placeholder chunk offsets
    // (32-bit stco unless the final audio offset exceeds u32::MAX, in which case
    // rebuild with 64-bit co64).
    let mut use_co64 = false;
    let (moov, video_offset, audio_offset) = loop {
        let probe_moov = build_moov(video, audio, 0, 0, use_co64)?;
        let data_start = ftyp.total_size() + probe_moov.total_size() + mdat_header_len;
        let v_off = data_start;
        let a_off = data_start + video_payload_len;
        if !use_co64 && a_off > u64::from(u32::MAX) {
            use_co64 = true;
            continue;
        }
        let final_moov = build_moov(video, audio, v_off, a_off, use_co64)?;
        debug_assert_eq!(final_moov.total_size(), probe_moov.total_size());
        break (final_moov, v_off, a_off);
    };

    let total_file_size = usize::try_from(
        ftyp.total_size() + moov.total_size() + mdat_header_len + mdat_payload_len,
    )
    .map_err(|_| Error::Isom("MP4 file size exceeds addressable memory".to_owned()))?;

    let mut out = Vec::with_capacity(total_file_size);
    ftyp.write(&mut out);
    moov.write(&mut out);
    write_box_header(MDAT, mdat_payload_len, &mut out);
    debug_assert_eq!(out.len() as u64, video_offset);
    for frame in &video.frames {
        out.extend_from_slice(&frame.data);
    }
    debug_assert_eq!(out.len() as u64, audio_offset);
    if let Some(a) = audio {
        for frame in &a.frames {
            out.extend_from_slice(&frame.data);
        }
    }
    debug_assert_eq!(out.len(), total_file_size);
    Ok(out)
}

fn validate_video(video: &EncodedH264Clip) -> Result<()> {
    if video.width == 0 || video.height == 0 {
        return Err(Error::InvalidInput(
            "video width and height must be non-zero".to_owned(),
        ));
    }
    if u16::try_from(video.width).is_err() || u16::try_from(video.height).is_err() {
        return Err(Error::InvalidInput(format!(
            "video dimensions {}x{} exceed MP4 u16 limit",
            video.width, video.height
        )));
    }
    if video.fps == 0 {
        return Err(Error::InvalidInput("video fps must be non-zero".to_owned()));
    }
    if video.sps.len() < 4 {
        return Err(Error::InvalidBitstream(
            "H.264 SPS NALU must be at least 4 bytes".to_owned(),
        ));
    }
    if video.pps.is_empty() {
        return Err(Error::InvalidBitstream(
            "H.264 PPS NALU must be non-empty".to_owned(),
        ));
    }
    if video.frames.is_empty() {
        return Err(Error::InvalidInput(
            "video clip must contain at least one frame".to_owned(),
        ));
    }
    Ok(())
}

fn validate_audio(audio: &EncodedFlacClip) -> Result<()> {
    if audio.sample_rate == 0 || audio.channels == 0 || audio.frames.is_empty() {
        return Err(Error::InvalidInput(
            "audio clip must have non-zero sample_rate, channels, and frames".to_owned(),
        ));
    }
    Ok(())
}

fn scale_duration(ticks: u64, src_scale: u32, dst_scale: u32) -> u64 {
    ((u128::from(ticks) * u128::from(dst_scale)) / u128::from(src_scale)) as u64
}

fn build_moov(
    video: &EncodedH264Clip,
    audio: Option<&EncodedFlacClip>,
    video_offset: u64,
    audio_offset: u64,
    use_co64: bool,
) -> Result<IsomBox> {
    let video_dur_movie = scale_duration(video.frames.len() as u64, video.fps, MOVIE_TIMESCALE);
    let audio_dur_movie = audio
        .map(|a| scale_duration(a.total_samples, a.sample_rate, MOVIE_TIMESCALE))
        .unwrap_or(0);
    let movie_dur = video_dur_movie.max(audio_dur_movie);

    let mvhd = IsomBox::MovieHeader(MovieHeaderBox {
        creation_time: 0,
        modification_time: 0,
        timescale: MOVIE_TIMESCALE,
        duration: movie_dur,
        rate: 0x0001_0000,
        volume: 0x0100,
        matrix: DEFAULT_MATRIX,
        next_track_id: if audio.is_some() { 3 } else { 2 },
    });

    let mut children = vec![mvhd, build_video_trak(video, video_dur_movie, video_offset, use_co64)?];
    if let Some(a) = audio {
        children.push(build_audio_trak(a, audio_dur_movie, audio_offset, use_co64)?);
    }

    Ok(IsomBox::container(MOOV, children))
}

fn build_video_trak(
    video: &EncodedH264Clip,
    movie_duration: u64,
    chunk_offset: u64,
    use_co64: bool,
) -> Result<IsomBox> {
    let frame_count = u32::try_from(video.frames.len())
        .map_err(|_| Error::Isom("video frame count exceeds u32".to_owned()))?;

    let tkhd = IsomBox::TrackHeader(TrackHeaderBox {
        flags: TRACK_FLAG_ENABLED | TRACK_FLAG_IN_MOVIE,
        creation_time: 0,
        modification_time: 0,
        track_id: 1,
        duration: movie_duration,
        layer: 0,
        alternate_group: 0,
        volume: 0,
        matrix: DEFAULT_MATRIX,
        width_fixed: video.width << 16,
        height_fixed: video.height << 16,
    });

    let mdhd = IsomBox::MediaHeader(MediaHeaderBox {
        creation_time: 0,
        modification_time: 0,
        timescale: video.fps,
        duration: u64::from(frame_count),
        language: MediaHeaderBox::LANG_UND,
    });

    let hdlr = IsomBox::Handler(HandlerBox {
        handler_type: HANDLER_VIDEO,
        name: "VideoHandler".to_owned(),
    });

    let avcc = IsomBox::AvcConfiguration(AvcConfigurationBox {
        configuration_version: 1,
        profile_indication: video.sps[1],
        profile_compatibility: video.sps[2],
        level_indication: video.sps[3],
        length_size: 4,
        chroma_format: 1, // 4:2:0.
        bit_depth_luma: 8,
        bit_depth_chroma: 8,
        sps: vec![video.sps.clone()],
        pps: vec![video.pps.clone()],
    });

    let avc1 = IsomBox::VisualSampleEntry(VisualSampleEntryBox {
        data_reference_index: 1,
        width: video.width as u16,
        height: video.height as u16,
        horiz_resolution: 0x0048_0000,
        vert_resolution: 0x0048_0000,
        frame_count: 1,
        compressor_name: String::new(),
        depth: 0x0018,
        children: vec![avcc, IsomBox::ColorInfo(ColorInfoBox::bt709_limited())],
    });

    let stsd = IsomBox::SampleDescription(SampleDescriptionBox {
        entries: vec![avc1],
    });

    let stts = IsomBox::TimeToSample(TimeToSampleBox {
        entries: vec![TimeToSampleEntry {
            count: frame_count,
            delta: 1,
        }],
    });

    let sync_samples: Vec<u32> = video
        .frames
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.keyframe.then_some((i + 1) as u32))
        .collect();

    let stsc = IsomBox::SampleToChunk(SampleToChunkBox {
        entries: vec![SampleToChunkEntry {
            first_chunk: 1,
            samples_per_chunk: frame_count,
            sample_description_index: 1,
        }],
    });

    let mut sample_sizes = Vec::with_capacity(video.frames.len());
    for f in &video.frames {
        let sz = u32::try_from(f.data.len())
            .map_err(|_| Error::Isom("video frame size exceeds u32".to_owned()))?;
        sample_sizes.push(sz);
    }
    let stsz = IsomBox::SampleSize(SampleSizeBox::variable(sample_sizes));

    let chunk_box = if use_co64 {
        IsomBox::ChunkLargeOffset(ChunkLargeOffsetBox {
            offsets: vec![chunk_offset],
        })
    } else {
        IsomBox::ChunkOffset(ChunkOffsetBox {
            offsets: vec![chunk_offset as u32],
        })
    };

    let mut stbl_children = vec![stsd, stts];
    if !sync_samples.is_empty() {
        stbl_children.push(IsomBox::SyncSample(SyncSampleBox {
            sample_numbers: sync_samples,
        }));
    }
    stbl_children.push(stsc);
    stbl_children.push(stsz);
    stbl_children.push(chunk_box);

    let dinf = IsomBox::container(
        DINF,
        vec![IsomBox::DataReference(DataReferenceBox {
            entries: vec![IsomBox::DataEntryUrl(DataEntryUrlBox::self_contained())],
        })],
    );
    let minf = IsomBox::container(
        MINF,
        vec![
            IsomBox::VideoMediaHeader(VideoMediaHeaderBox::default()),
            dinf,
            IsomBox::container(STBL, stbl_children),
        ],
    );
    let mdia = IsomBox::container(MDIA, vec![mdhd, hdlr, minf]);
    Ok(IsomBox::container(TRAK, vec![tkhd, mdia]))
}

fn build_audio_trak(
    audio: &EncodedFlacClip,
    movie_duration: u64,
    chunk_offset: u64,
    use_co64: bool,
) -> Result<IsomBox> {
    let frame_count = u32::try_from(audio.frames.len())
        .map_err(|_| Error::Isom("audio frame count exceeds u32".to_owned()))?;

    let tkhd = IsomBox::TrackHeader(TrackHeaderBox {
        flags: TRACK_FLAG_ENABLED | TRACK_FLAG_IN_MOVIE,
        creation_time: 0,
        modification_time: 0,
        track_id: 2,
        duration: movie_duration,
        layer: 0,
        alternate_group: 1,
        volume: 0x0100,
        matrix: DEFAULT_MATRIX,
        width_fixed: 0,
        height_fixed: 0,
    });

    let mdhd = IsomBox::MediaHeader(MediaHeaderBox {
        creation_time: 0,
        modification_time: 0,
        timescale: audio.sample_rate,
        duration: audio.total_samples,
        language: MediaHeaderBox::LANG_UND,
    });

    let hdlr = IsomBox::Handler(HandlerBox {
        handler_type: HANDLER_SOUND,
        name: "SoundHandler".to_owned(),
    });

    let sample_rate_fixed = if audio.sample_rate <= u32::from(u16::MAX) {
        audio.sample_rate << 16
    } else {
        0
    };
    let flac_entry = IsomBox::FlacSampleEntry(FlacSampleEntryBox {
        data_reference_index: 1,
        channel_count: u16::from(audio.channels),
        sample_size: u16::from(audio.bits_per_sample),
        sample_rate_fixed,
        children: vec![IsomBox::FlacSpecific(FlacSpecificBox {
            streaminfo: audio.streaminfo,
        })],
    });

    let stsd = IsomBox::SampleDescription(SampleDescriptionBox {
        entries: vec![flac_entry],
    });

    // Run-length encode FLAC frame sample counts into stts.
    let mut stts_entries: Vec<TimeToSampleEntry> = Vec::new();
    for frame in &audio.frames {
        if let Some(last) = stts_entries.last_mut().filter(|e| e.delta == frame.sample_count) {
            last.count += 1;
        } else {
            stts_entries.push(TimeToSampleEntry {
                count: 1,
                delta: frame.sample_count,
            });
        }
    }
    let stts = IsomBox::TimeToSample(TimeToSampleBox {
        entries: stts_entries,
    });

    let stsc = IsomBox::SampleToChunk(SampleToChunkBox {
        entries: vec![SampleToChunkEntry {
            first_chunk: 1,
            samples_per_chunk: frame_count,
            sample_description_index: 1,
        }],
    });

    let mut sample_sizes = Vec::with_capacity(audio.frames.len());
    for f in &audio.frames {
        let sz = u32::try_from(f.data.len())
            .map_err(|_| Error::Isom("audio frame size exceeds u32".to_owned()))?;
        sample_sizes.push(sz);
    }
    let stsz = IsomBox::SampleSize(SampleSizeBox::variable(sample_sizes));

    let chunk_box = if use_co64 {
        IsomBox::ChunkLargeOffset(ChunkLargeOffsetBox {
            offsets: vec![chunk_offset],
        })
    } else {
        IsomBox::ChunkOffset(ChunkOffsetBox {
            offsets: vec![chunk_offset as u32],
        })
    };

    let dinf = IsomBox::container(
        DINF,
        vec![IsomBox::DataReference(DataReferenceBox {
            entries: vec![IsomBox::DataEntryUrl(DataEntryUrlBox::self_contained())],
        })],
    );
    let minf = IsomBox::container(
        MINF,
        vec![
            IsomBox::SoundMediaHeader(SoundMediaHeaderBox::default()),
            dinf,
            IsomBox::container(STBL, vec![stsd, stts, stsc, stsz, chunk_box]),
        ],
    );
    let mdia = IsomBox::container(MDIA, vec![mdhd, hdlr, minf]);
    Ok(IsomBox::container(TRAK, vec![tkhd, mdia]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isom::{FTYP, MDAT, MOOV, read_all_boxes};

    #[test]
    fn muxes_faststart_video_and_audio_roundtrip() {
        let video = EncodedH264Clip {
            width: 320,
            height: 240,
            fps: 24,
            sps: vec![0x67, 0x64, 0x00, 0x1E, 0xAC],
            pps: vec![0x68, 0xEE, 0x3C, 0x80],
            frames: vec![
                EncodedVideoFrame {
                    data: vec![0, 0, 0, 2, 0x65, 0xAA],
                    keyframe: true,
                },
                EncodedVideoFrame {
                    data: vec![0, 0, 0, 2, 0x41, 0xBB],
                    keyframe: false,
                },
            ],
        };
        let pcm = vec![0.0f32; 48_000 / 12 * 2];
        let mp4 = mux_mp4_pcm(
            &video,
            Some(AudioPcmF32 {
                sample_rate: 48_000,
                channels: 2,
                planar: &pcm,
            }),
        )
        .unwrap();

        let top = read_all_boxes(&mp4).unwrap();
        assert_eq!(top.len(), 3);
        assert_eq!(top[0].fourcc(), FTYP);
        assert_eq!(top[1].fourcc(), MOOV);
        assert_eq!(top[2].fourcc(), MDAT);
    }
}
