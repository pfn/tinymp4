//! Progressive-MP4 H.264 demuxing: walk the box tree, map samples through the
//! sample tables, and emit Annex-B access units ready for an H.264 decoder.

use std::collections::BTreeSet;

use super::IsomBox;
use crate::annexb::avcc_sample_to_annexb;
use crate::error::{Error, Result};
use crate::isom::boxes::*;
use crate::isom::{HANDLER_VIDEO, MDAT, MOOV};

const START_CODE: [u8; 4] = [0, 0, 0, 1];

macro_rules! find_stbl {
    ($boxes:expr, $name:literal, $variant:path) => {
        $boxes
            .iter()
            .find_map(|box_| match box_ {
                $variant(b) => Some(b),
                _ => None,
            })
            .ok_or_else(|| Error::Isom(format!("stbl lacks {}", $name)))
    };
}

/// One demuxed H.264 access unit in Annex-B form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemuxedSample {
    /// Annex-B access unit. Keyframes are prefixed with the SPS and PPS NALUs.
    pub annexb: Vec<u8>,
    /// Decode timestamp in microseconds.
    pub timestamp_us: u64,
    /// Composition offset in microseconds; presentation time is
    /// `timestamp_us + composition_offset_us` (may be negative for B-frames).
    pub composition_offset_us: i64,
    pub keyframe: bool,
}

/// The demuxed H.264 video track of a progressive MP4 file.
///
/// Samples are owned host bytes sized to the whole clip; stream demuxing is a
/// future concern. Only H.264 in `avc1` sample entries with an `avcC`
/// configuration is supported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemuxedVideoTrack {
    pub width: u32,
    pub height: u32,
    /// Nominal frame rate rounded from the sample count and media duration
    /// (at least one).
    pub fps: u32,
    /// Media duration in microseconds, summed over sample deltas.
    pub duration_us: u64,
    /// SPS NALU with a four-byte start-code prefix.
    pub sps_annexb: Vec<u8>,
    /// PPS NALU with a four-byte start-code prefix.
    pub pps_annexb: Vec<u8>,
    pub samples: Vec<DemuxedSample>,
}

/// Demux the H.264 video track of a progressive MP4 byte buffer.
///
/// Chunk offsets are absolute file offsets, so `mdat` boxes may precede or
/// follow `moov` and are skipped without copying their payloads. Edit lists
/// (`elst`) are ignored: timestamps are media times, not composition-adjusted
/// presentation times.
pub fn demux_h264_progressive_mp4(data: &[u8]) -> Result<DemuxedVideoTrack> {
    let moov = read_top_level_moov(data)?;
    let track = find_video_track(children_of(&moov)).ok_or_else(|| {
        Error::Isom("no video track (hdlr `vide`) in moov".to_owned())
    })?;

    let media = track_media(track)?;
    let timescale = media.timescale;
    if timescale == 0 {
        return Err(Error::Isom("mdhd timescale is zero".to_owned()));
    }
    let stbl = track_stbl(track)?;

    let stbl_children = children_of(stbl);
    let stsd = find_stbl!(stbl_children, "stsd", IsomBox::SampleDescription)?;
    let entry = stsd
        .entries
        .iter()
        .find_map(|entry| match entry {
            IsomBox::VisualSampleEntry(visual) => Some(visual),
            _ => None,
        });
    let Some(entry) = entry else {
        let found = stsd
            .entries
            .iter()
            .map(|entry| {
                let fourcc = entry.fourcc();
                std::str::from_utf8(&fourcc).unwrap_or("????").to_owned()
            })
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Error::Isom(format!(
            "stsd has no H.264 (avc1) visual sample entry (found sample entry: {found}); \
             the demuxer supports H.264 video only"
        )));
    };
    let width = u32::from(entry.width);
    let height = u32::from(entry.height);
    if width == 0 || height == 0 {
        return Err(Error::Isom("visual sample entry has zero extent".to_owned()));
    }
    let avcc = entry
        .children
        .iter()
        .find_map(|child| match child {
            IsomBox::AvcConfiguration(avcc) => Some(avcc),
            _ => None,
        })
        .ok_or_else(|| Error::Isom("visual sample entry has no avcC configuration".to_owned()))?;
    if avcc.sps.is_empty() || avcc.pps.is_empty() {
        return Err(Error::Isom("avcC lacks SPS or PPS".to_owned()));
    }
    let length_size = usize::from(avcc.length_size);
    let sps_annexb = start_code_prefixed(&avcc.sps[0]);
    let pps_annexb = start_code_prefixed(&avcc.pps[0]);

    let stts = find_stbl!(stbl_children, "stts", IsomBox::TimeToSample)?;
    let stsc = find_stbl!(stbl_children, "stsc", IsomBox::SampleToChunk)?;
    let stsz = find_stbl!(stbl_children, "stsz", IsomBox::SampleSize)?;
    let chunk_offsets: Vec<u64> = match find_stbl!(stbl_children, "stco", IsomBox::ChunkOffset) {
        Ok(stco) => stco.offsets.iter().map(|&offset| u64::from(offset)).collect(),
        Err(_) => {
            find_stbl!(stbl_children, "co64", IsomBox::ChunkLargeOffset)?
                .offsets
                .clone()
        }
    };
    if chunk_offsets.is_empty() {
        return Err(Error::Isom("no chunk offsets in stbl".to_owned()));
    }
    let sync_samples: BTreeSet<u32> = find_stbl!(stbl_children, "stss", IsomBox::SyncSample)
        .map(|stss| stss.sample_numbers.iter().copied().collect())
        .unwrap_or_default();
    let composition: Option<&CompositionOffsetBox> =
        find_stbl!(stbl_children, "ctts", IsomBox::CompositionOffset).ok();

    let sample_count = stsz.len();
    if sample_count == 0 {
        return Err(Error::Isom("stsz declares no samples".to_owned()));
    }
    // Every sample occupies at least one byte of the file, so a count beyond
    // the file length cannot describe real samples and would overflow the
    // per-sample allocations below.
    if sample_count > data.len() {
        return Err(Error::Isom(format!(
            "stsz declares {sample_count} samples, more than the file could hold"
        )));
    }
    let deltas = expand_deltas(&stts.entries, sample_count)?;
    let per_chunk = expand_samples_per_chunk(&stsc.entries, chunk_offsets.len())?;
    let composition_offsets =
        composition_offsets_for(composition.map(|ctts| &ctts.offsets), sample_count);

    let mut samples = Vec::with_capacity(sample_count);
    let mut dts = 0u64;
    let mut sample_index = 0usize;
    for (chunk_index, &chunk_offset) in chunk_offsets.iter().enumerate() {
        let mut offset = chunk_offset;
        for _ in 0..per_chunk[chunk_index] {
            if sample_index >= sample_count {
                return Err(Error::Isom(
                    "sample tables declare more samples than stsz provides".to_owned(),
                ));
            }
            let size = usize::try_from(
                stsz.sample_size(sample_index)
                    .ok_or_else(|| Error::Isom("sample index exceeds stsz".to_owned()))?,
            )
            .map_err(|_| Error::Isom("sample size exceeds addressable memory".to_owned()))?;
            let start = usize::try_from(offset).map_err(|_| {
                Error::Isom("chunk offset exceeds addressable memory".to_owned())
            })?;
            if start.checked_add(size).is_none_or(|end| end > data.len()) {
                return Err(Error::Isom(format!(
                    "sample {sample_index} at offset {start} + {size} exceeds the file length {}",
                    data.len()
                )));
            }
            let keyframe = if sync_samples.is_empty() {
                true
            } else {
                sync_samples.contains(&((sample_index + 1) as u32))
            };
            let mut annexb = if keyframe {
                let mut prefixed =
                    Vec::with_capacity(sps_annexb.len() + pps_annexb.len() + 16 + size * 2);
                prefixed.extend_from_slice(&sps_annexb);
                prefixed.extend_from_slice(&pps_annexb);
                prefixed
            } else {
                Vec::with_capacity(size * 2)
            };
            annexb.extend_from_slice(&avcc_sample_to_annexb(
                &data[start..start + size],
                length_size,
            )?);
            samples.push(DemuxedSample {
                annexb,
                timestamp_us: scaled_us(dts, timescale),
                composition_offset_us: scaled_us_signed(
                    composition_offsets[sample_index],
                    timescale,
                ),
                keyframe,
            });
            dts += u64::from(deltas[sample_index]);
            offset += u64::from(
                stsz.sample_size(sample_index)
                    .ok_or_else(|| Error::Isom("sample index exceeds stsz".to_owned()))?,
            );
            sample_index += 1;
        }
    }
    if sample_index != sample_count {
        return Err(Error::Isom(format!(
            "sample tables provide room for only {sample_index} of {sample_count} samples"
        )));
    }

    let duration = dts;
    if duration == 0 {
        return Err(Error::Isom("media duration from sample deltas is zero".to_owned()));
    }
    let duration_us = scaled_us(duration, timescale);
    let fps = ((u128::from(u64::try_from(sample_count).unwrap_or(0)) * 1_000_000
        + u128::from(duration_us) / 2)
        / u128::from(duration_us)) as u32;
    Ok(DemuxedVideoTrack {
        width,
        height,
        fps: fps.max(1),
        duration_us,
        sps_annexb,
        pps_annexb,
        samples,
    })
}

fn start_code_prefixed(nalu: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(START_CODE.len() + nalu.len());
    out.extend_from_slice(&START_CODE);
    out.extend_from_slice(nalu);
    out
}

/// Walk the top-level boxes without copying `mdat` payloads; return the owned `moov`.
fn read_top_level_moov(data: &[u8]) -> Result<IsomBox> {
    let mut cursor = 0usize;
    let mut moov = None;
    while cursor < data.len() {
        if data.len() - cursor < 8 {
            return Err(Error::Isom("truncated top-level box header".to_owned()));
        }
        let size32 = u32::from_be_bytes([data[cursor], data[cursor + 1], data[cursor + 2], data[cursor + 3]]);
        let (total, _header_len) = match size32 {
            0 => (data.len() - cursor, 8usize),
            1 => {
                if data.len() - cursor < 16 {
                    return Err(Error::Isom("truncated 64-bit box header".to_owned()));
                }
                let size64 = u64::from_be_bytes(data[cursor + 8..cursor + 16].try_into().unwrap());
                (
                    usize::try_from(size64)
                        .map_err(|_| Error::Isom("64-bit box size exceeds addressable memory".to_owned()))?,
                    16usize,
                )
            }
            s if s < 8 => return Err(Error::Isom(format!("invalid box size {s}"))),
            // u32 box sizes always fit usize on supported targets.
            s => (s as usize, 8usize),
        };
        if total > data.len() - cursor {
            return Err(Error::Isom("top-level box exceeds the file length".to_owned()));
        }
        let fourcc = [data[cursor + 4], data[cursor + 5], data[cursor + 6], data[cursor + 7]];
        if fourcc == MOOV {
            if moov.is_some() {
                return Err(Error::Isom("multiple moov boxes".to_owned()));
            }
            let (parsed, _rest) = IsomBox::read_one(&data[cursor..cursor + total])?;
            if parsed.fourcc() != MOOV {
                return Err(Error::Isom("moov header mismatch".to_owned()));
            }
            moov = Some(parsed);
        } else if fourcc != MDAT {
            // Parse to validate structure, then discard; small non-media boxes only.
            IsomBox::read_one(&data[cursor..cursor + total])?;
        }
        cursor += total;
    }
    moov.ok_or_else(|| Error::Isom("no moov box".to_owned()))
}

fn children_of(box_: &IsomBox) -> &[IsomBox] {
    match box_ {
        IsomBox::Container { children, .. } => children,
        _ => &[],
    }
}

fn find_video_track(moov_children: &[IsomBox]) -> Option<&IsomBox> {
    moov_children
        .iter()
        .filter(|box_| box_.fourcc() == crate::isom::TRAK)
        .find(|trak| {
            children_of(trak)
                .iter()
                .filter(|box_| box_.fourcc() == crate::isom::MDIA)
                .flat_map(children_of)
                .filter(|box_| box_.fourcc() == crate::isom::HDLR)
                .any(|hdlr| matches!(hdlr, IsomBox::Handler(handler) if handler.handler_type == HANDLER_VIDEO))
        })
}

fn track_media(trak: &IsomBox) -> Result<&MediaHeaderBox> {
    children_of(trak)
        .iter()
        .filter(|box_| box_.fourcc() == crate::isom::MDIA)
        .flat_map(children_of)
        .find_map(|box_| match box_ {
            IsomBox::MediaHeader(media) => Some(media),
            _ => None,
        })
        .ok_or_else(|| Error::Isom("video track has no mdhd".to_owned()))
}

fn track_stbl(trak: &IsomBox) -> Result<&IsomBox> {
    children_of(trak)
        .iter()
        .filter(|box_| box_.fourcc() == crate::isom::MDIA)
        .flat_map(children_of)
        .filter(|box_| box_.fourcc() == crate::isom::MINF)
        .flat_map(children_of)
        .find(|box_| box_.fourcc() == crate::isom::STBL)
        .ok_or_else(|| Error::Isom("video track has no stbl".to_owned()))
}


/// Composition offsets for `sample_count` samples. Real-world muxers
/// sometimes emit one fewer ctts entry than samples (the last sample omitted)
/// or extra trailing entries; ffmpeg treats a shortfall as composition offset
/// 0 for the remaining samples and ignores extras. A missing ctts box means
/// every sample has offset 0.
fn composition_offsets_for(ctts: Option<&Vec<i64>>, sample_count: usize) -> Vec<i64> {
    match ctts {
        Some(offsets) if offsets.len() >= sample_count => offsets[..sample_count].to_vec(),
        Some(offsets) => {
            let mut offsets = offsets.clone();
            offsets.resize(sample_count, 0);
            offsets
        }
        None => vec![0; sample_count],
    }
}

/// Microsecond conversion that cannot overflow on hostile timestamps.
fn scaled_us(value: u64, timescale: u32) -> u64 {
    u64::try_from(u128::from(value) * 1_000_000 / u128::from(timescale)).unwrap_or(u64::MAX)
}

fn scaled_us_signed(value: i64, timescale: u32) -> i64 {
    i64::try_from(i128::from(value) * 1_000_000 / i128::from(timescale))
        .unwrap_or(if value < 0 { i64::MIN } else { i64::MAX })
}

fn expand_deltas(entries: &[TimeToSampleEntry], sample_count: usize) -> Result<Vec<u32>> {
    // Validate the total before any allocation: a hostile entry could
    // otherwise drive an unbounded expansion loop.
    let total = entries
        .iter()
        .try_fold(0usize, |sum, entry| sum.checked_add(entry.count as usize))
        .ok_or_else(|| Error::Isom("stts sample count overflow".to_owned()))?;
    if total != sample_count {
        return Err(Error::Isom(format!(
            "stts provides {total} deltas for {sample_count} samples"
        )));
    }
    let mut deltas = Vec::with_capacity(sample_count);
    for entry in entries {
        if entry.count == 0 {
            return Err(Error::Isom("stts entry declares zero samples".to_owned()));
        }
        deltas.extend(std::iter::repeat_n(entry.delta, entry.count as usize));
    }
    Ok(deltas)
}

fn expand_samples_per_chunk(
    entries: &[SampleToChunkEntry],
    chunk_count: usize,
) -> Result<Vec<u32>> {
    if entries.is_empty() {
        return Err(Error::Isom("stsc has no entries".to_owned()));
    }
    let mut per_chunk = Vec::with_capacity(chunk_count);
    for chunk in 1..=chunk_count {
        let chunk = chunk as u32;
        let entry = entries
            .iter()
            .rev()
            .find(|entry| entry.first_chunk <= chunk)
            .ok_or_else(|| Error::Isom("stsc does not cover chunk 1".to_owned()))?;
        if entry.samples_per_chunk == 0 {
            return Err(Error::Isom(
                "stsc entry declares zero samples per chunk".to_owned(),
            ));
        }
        per_chunk.push(entry.samples_per_chunk);
    }
    Ok(per_chunk)
}

/// Parse `ctts` bytes directly into a box (helper for tests).
#[cfg(test)]
pub(crate) fn read_ctts(data: &[u8]) -> Result<CompositionOffsetBox> {
    CompositionOffsetBox::read_payload(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mux::{mux_mp4, EncodedH264Clip, EncodedVideoFrame};

    fn synthetic_clip(frames: usize) -> EncodedH264Clip {
        let sps = vec![0x67, 0x64, 0x00, 0x28, 0xAC, 0xD9, 0x40];
        let pps = vec![0x68, 0xEE, 0x3C, 0x80];
        let mut clip = EncodedH264Clip {
            width: 640,
            height: 360,
            fps: 2,
            sps: sps.clone(),
            pps: pps.clone(),
            frames: Vec::new(),
        };
        for index in 0..frames {
            // AVCC sample: 4-byte length prefix + one fake NALU (IDR for keyframes).
            let nalu_type = if index % 4 == 0 { 0x65 } else { 0x41 };
            let nalu = vec![nalu_type, 0x88, 0x84, 0x21, index as u8, 0x00, 0x11];
            let mut data = Vec::with_capacity(4 + nalu.len());
            data.extend_from_slice(&(nalu.len() as u32).to_be_bytes());
            data.extend_from_slice(&nalu);
            clip.frames.push(EncodedVideoFrame {
                data,
                keyframe: index % 4 == 0,
            });
        }
        clip
    }

    #[test]
    fn round_trips_a_muxed_clip() {
        let clip = synthetic_clip(8);
        let mp4 = mux_mp4(&clip, None).expect("mux");
        let track = demux_h264_progressive_mp4(&mp4).expect("demux");
        assert_eq!((track.width, track.height), (640, 360));
        assert_eq!(track.fps, 2);
        assert_eq!(track.samples.len(), 8);
        assert_eq!(track.sps_annexb, start_code_prefixed(&clip.sps));
        assert_eq!(track.pps_annexb, start_code_prefixed(&clip.pps));
        for (index, sample) in track.samples.iter().enumerate() {
            assert_eq!(sample.keyframe, index % 4 == 0);
            if sample.keyframe {
                // Keyframes carry the parameter sets before the coded NALU.
                assert!(sample.annexb.starts_with(&track.sps_annexb));
                assert!(sample.annexb.windows(5).any(|w| w == [0, 0, 0, 1, 0x65]));
            }
            let expected_us = u64::from(index as u32) * 1_000_000 / 2;
            assert_eq!(sample.timestamp_us, expected_us);
        }
        assert_eq!(track.duration_us, 8 * 1_000_000 / 2);
    }


    #[test]
    fn tolerates_short_and_extra_composition_offset_tables() {
        // One entry fewer than samples: the tail defaults to offset 0
        // (the real-world muxer quirk behind "ctts has 360 offsets for
        // 361 samples").
        let short = composition_offsets_for(Some(&vec![5i64, -3, 9]), 5);
        assert_eq!(short, vec![5, -3, 9, 0, 0]);
        // Extra trailing entries are ignored.
        let extra = composition_offsets_for(Some(&vec![5i64, -3, 9, 1, 1, 1]), 3);
        assert_eq!(extra, vec![5, -3, 9]);
        // Exact length passes through unchanged.
        let exact = composition_offsets_for(Some(&vec![5i64, -3]), 2);
        assert_eq!(exact, vec![5, -3]);
        // Absent ctts: everything at offset 0.
        assert_eq!(composition_offsets_for(None, 3), vec![0, 0, 0]);
    }

    #[test]
    fn parses_signed_and_unsigned_composition_offsets() {
        // Version 0 (unsigned).
        let mut v0 = Vec::new();
        v0.extend_from_slice(&0u32.to_be_bytes());
        v0.extend_from_slice(&2u32.to_be_bytes());
        v0.extend_from_slice(&5u32.to_be_bytes());
        v0.extend_from_slice(&7u32.to_be_bytes());
        let box0 = read_ctts(&v0).expect("v0");
        assert_eq!(box0.offsets, vec![5, 7]);
        // Version 1 (signed): the version occupies the top byte of the word.
        let mut v1 = Vec::new();
        v1.extend_from_slice(&(1u32 << 24).to_be_bytes());
        v1.extend_from_slice(&2u32.to_be_bytes());
        v1.extend_from_slice(&(-3i32).to_be_bytes());
        v1.extend_from_slice(&9i32.to_be_bytes());
        let box1 = read_ctts(&v1).expect("v1");
        assert_eq!(box1.offsets, vec![-3, 9]);
    }

    #[test]
    fn rejects_truncated_avcc_samples() {
        let err = avcc_sample_to_annexb(&[0, 0, 0, 10, 0x65], 4).expect_err("must fail");
        assert!(err.to_string().contains("exceeds sample payload"));
        let err = avcc_sample_to_annexb(&[0, 0, 5], 4).expect_err("must fail");
        assert!(err.to_string().contains("truncated"));
    }

    #[test]
    fn rejects_clips_without_a_video_track() {
        let clip = synthetic_clip(2);
        let mp4 = mux_mp4(&clip, None).expect("mux");
        // Corrupt the hdlr handler type so no track is visual.
        let corrupted = replace_once(&mp4, b"vide", b"xxxx");
        assert!(demux_h264_progressive_mp4(&corrupted).is_err());
    }

    fn replace_once(data: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
        let mut out = data.to_vec();
        if let Some(position) = out
            .windows(from.len())
            .position(|window| window == from)
        {
            out[position..position + to.len()].copy_from_slice(to);
        }
        out
    }
}
