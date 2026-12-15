mod boxes;
mod demux;

pub use boxes::*;
pub use demux::{demux_h264_progressive_mp4, DemuxedSample, DemuxedVideoTrack};

use crate::error::{Error, Result};

pub const DEFAULT_MATRIX: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];

pub const HANDLER_VIDEO: [u8; 4] = *b"vide";
pub const HANDLER_SOUND: [u8; 4] = *b"soun";

pub const FTYP: [u8; 4] = *b"ftyp";
pub const MOOV: [u8; 4] = *b"moov";
pub const MVHD: [u8; 4] = *b"mvhd";
pub const TRAK: [u8; 4] = *b"trak";
pub const TKHD: [u8; 4] = *b"tkhd";
pub const MDIA: [u8; 4] = *b"mdia";
pub const MDHD: [u8; 4] = *b"mdhd";
pub const HDLR: [u8; 4] = *b"hdlr";
pub const MINF: [u8; 4] = *b"minf";
pub const VMHD: [u8; 4] = *b"vmhd";
pub const SMHD: [u8; 4] = *b"smhd";
pub const DINF: [u8; 4] = *b"dinf";
pub const DREF: [u8; 4] = *b"dref";
pub const URL: [u8; 4] = *b"url ";
pub const STBL: [u8; 4] = *b"stbl";
pub const STSD: [u8; 4] = *b"stsd";
pub const AVC1: [u8; 4] = *b"avc1";
pub const AVCC: [u8; 4] = *b"avcC";
pub const COLR: [u8; 4] = *b"colr";
pub const FLAC: [u8; 4] = *b"fLaC";
pub const DFLA: [u8; 4] = *b"dfLa";
pub const STTS: [u8; 4] = *b"stts";
pub const CTOS: [u8; 4] = *b"ctts";
pub const STSS: [u8; 4] = *b"stss";
pub const STSC: [u8; 4] = *b"stsc";
pub const STSZ: [u8; 4] = *b"stsz";
pub const STCO: [u8; 4] = *b"stco";
pub const CO64: [u8; 4] = *b"co64";
pub const MDAT: [u8; 4] = *b"mdat";

/// Header byte count for a box with the given payload byte length.
pub fn box_header_size(payload_size: u64) -> u64 {
    if payload_size + 8 <= u64::from(u32::MAX) {
        8
    } else {
        16
    }
}

pub fn write_box_header(fourcc: [u8; 4], payload_size: u64, out: &mut Vec<u8>) {
    let total = payload_size + box_header_size(payload_size);
    if total <= u64::from(u32::MAX) {
        out.extend_from_slice(&(total as u32).to_be_bytes());
        out.extend_from_slice(&fourcc);
    } else {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(&fourcc);
        out.extend_from_slice(&total.to_be_bytes());
    }
}

pub fn write_fullbox_header(version: u8, flags: u32, out: &mut Vec<u8>) {
    let word = (u32::from(version) << 24) | (flags & 0x00FF_FFFF);
    out.extend_from_slice(&word.to_be_bytes());
}

/// Typed ISO Base Media File Format (ISOBMFF) box tree supporting two-pass size
/// computation, serialization, and binary round-trip parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IsomBox {
    FileType(FileTypeBox),
    Container { fourcc: [u8; 4], children: Vec<IsomBox> },
    MovieHeader(MovieHeaderBox),
    TrackHeader(TrackHeaderBox),
    MediaHeader(MediaHeaderBox),
    Handler(HandlerBox),
    VideoMediaHeader(VideoMediaHeaderBox),
    SoundMediaHeader(SoundMediaHeaderBox),
    DataReference(DataReferenceBox),
    DataEntryUrl(DataEntryUrlBox),
    SampleDescription(SampleDescriptionBox),
    VisualSampleEntry(VisualSampleEntryBox),
    AvcConfiguration(AvcConfigurationBox),
    ColorInfo(ColorInfoBox),
    FlacSampleEntry(FlacSampleEntryBox),
    FlacSpecific(FlacSpecificBox),
    TimeToSample(TimeToSampleBox),
    CompositionOffset(CompositionOffsetBox),
    SyncSample(SyncSampleBox),
    SampleToChunk(SampleToChunkBox),
    SampleSize(SampleSizeBox),
    ChunkOffset(ChunkOffsetBox),
    ChunkLargeOffset(ChunkLargeOffsetBox),
    MediaData(MediaDataBox),
    Unknown { fourcc: [u8; 4], payload: Vec<u8> },
}

impl IsomBox {
    pub fn container(fourcc: [u8; 4], children: Vec<IsomBox>) -> Self {
        Self::Container { fourcc, children }
    }

    pub fn fourcc(&self) -> [u8; 4] {
        match self {
            Self::FileType(_) => FTYP,
            Self::Container { fourcc, .. } => *fourcc,
            Self::MovieHeader(_) => MVHD,
            Self::TrackHeader(_) => TKHD,
            Self::MediaHeader(_) => MDHD,
            Self::Handler(_) => HDLR,
            Self::VideoMediaHeader(_) => VMHD,
            Self::SoundMediaHeader(_) => SMHD,
            Self::DataReference(_) => DREF,
            Self::DataEntryUrl(_) => URL,
            Self::SampleDescription(_) => STSD,
            Self::VisualSampleEntry(_) => AVC1,
            Self::AvcConfiguration(_) => AVCC,
            Self::ColorInfo(_) => COLR,
            Self::FlacSampleEntry(_) => FLAC,
            Self::FlacSpecific(_) => DFLA,
            Self::TimeToSample(_) => STTS,
            Self::CompositionOffset(_) => CTOS,
            Self::SyncSample(_) => STSS,
            Self::SampleToChunk(_) => STSC,
            Self::SampleSize(_) => STSZ,
            Self::ChunkOffset(_) => STCO,
            Self::ChunkLargeOffset(_) => CO64,
            Self::MediaData(_) => MDAT,
            Self::Unknown { fourcc, .. } => *fourcc,
        }
    }

    pub fn payload_size(&self) -> u64 {
        match self {
            Self::FileType(b) => b.payload_size(),
            Self::Container { children, .. } => children.iter().map(IsomBox::total_size).sum(),
            Self::MovieHeader(b) => b.payload_size(),
            Self::TrackHeader(b) => b.payload_size(),
            Self::MediaHeader(b) => b.payload_size(),
            Self::Handler(b) => b.payload_size(),
            Self::VideoMediaHeader(b) => b.payload_size(),
            Self::SoundMediaHeader(b) => b.payload_size(),
            Self::DataReference(b) => b.payload_size(),
            Self::DataEntryUrl(b) => b.payload_size(),
            Self::SampleDescription(b) => b.payload_size(),
            Self::VisualSampleEntry(b) => b.payload_size(),
            Self::AvcConfiguration(b) => b.payload_size(),
            Self::ColorInfo(b) => b.payload_size(),
            Self::FlacSampleEntry(b) => b.payload_size(),
            Self::FlacSpecific(b) => b.payload_size(),
            Self::TimeToSample(b) => b.payload_size(),
            Self::CompositionOffset(b) => b.payload_size(),
            Self::SyncSample(b) => b.payload_size(),
            Self::SampleToChunk(b) => b.payload_size(),
            Self::SampleSize(b) => b.payload_size(),
            Self::ChunkOffset(b) => b.payload_size(),
            Self::ChunkLargeOffset(b) => b.payload_size(),
            Self::MediaData(b) => b.payload_size(),
            Self::Unknown { payload, .. } => payload.len() as u64,
        }
    }

    pub fn total_size(&self) -> u64 {
        let payload = self.payload_size();
        payload + box_header_size(payload)
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        let payload = self.payload_size();
        write_box_header(self.fourcc(), payload, out);
        let start = out.len();
        match self {
            Self::FileType(b) => b.write_payload(out),
            Self::Container { children, .. } => {
                for child in children {
                    child.write(out);
                }
            }
            Self::MovieHeader(b) => b.write_payload(out),
            Self::TrackHeader(b) => b.write_payload(out),
            Self::MediaHeader(b) => b.write_payload(out),
            Self::Handler(b) => b.write_payload(out),
            Self::VideoMediaHeader(b) => b.write_payload(out),
            Self::SoundMediaHeader(b) => b.write_payload(out),
            Self::DataReference(b) => b.write_payload(out),
            Self::DataEntryUrl(b) => b.write_payload(out),
            Self::SampleDescription(b) => b.write_payload(out),
            Self::VisualSampleEntry(b) => b.write_payload(out),
            Self::AvcConfiguration(b) => b.write_payload(out),
            Self::ColorInfo(b) => b.write_payload(out),
            Self::FlacSampleEntry(b) => b.write_payload(out),
            Self::FlacSpecific(b) => b.write_payload(out),
            Self::TimeToSample(b) => b.write_payload(out),
            Self::CompositionOffset(b) => b.write_payload(out),
            Self::SyncSample(b) => b.write_payload(out),
            Self::SampleToChunk(b) => b.write_payload(out),
            Self::SampleSize(b) => b.write_payload(out),
            Self::ChunkOffset(b) => b.write_payload(out),
            Self::ChunkLargeOffset(b) => b.write_payload(out),
            Self::MediaData(b) => b.write_payload(out),
            Self::Unknown { payload, .. } => out.extend_from_slice(payload),
        }
        debug_assert_eq!((out.len() - start) as u64, payload);
    }

    /// Parse one box from the beginning of `data`, returning `(box, remaining_slice)`.
    pub fn read_one(data: &[u8]) -> Result<(Self, &[u8])> {
        if data.len() < 8 {
            return Err(Error::Isom("truncated box header".to_owned()));
        }
        let size32 = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        let fourcc = [data[4], data[5], data[6], data[7]];
        let (total_size, header_len) = match size32 {
            0 => (data.len() as u64, 8usize),
            1 => {
                if data.len() < 16 {
                    return Err(Error::Isom("truncated 64-bit box header".to_owned()));
                }
                let size64 = u64::from_be_bytes(data[8..16].try_into().unwrap());
                if size64 < 16 {
                    return Err(Error::Isom("invalid 64-bit box size".to_owned()));
                }
                (size64, 16usize)
            }
            s if s < 8 => return Err(Error::Isom(format!("invalid box size {s}"))),
            s => (u64::from(s), 8usize),
        };
        let total = usize::try_from(total_size)
            .map_err(|_| Error::Isom("box size exceeds addressable memory".to_owned()))?;
        if total > data.len() {
            return Err(Error::Isom(format!(
                "box {} declares {total} bytes but only {} remain",
                String::from_utf8_lossy(&fourcc),
                data.len()
            )));
        }
        let payload = &data[header_len..total];
        let rest = &data[total..];

        let parsed = match fourcc {
            FTYP => Self::FileType(FileTypeBox::read_payload(payload)?),
            MOOV | TRAK | MDIA | MINF | DINF | STBL => {
                let children = read_all_boxes(payload)?;
                Self::Container { fourcc, children }
            }
            MVHD => Self::MovieHeader(MovieHeaderBox::read_payload(payload)?),
            TKHD => Self::TrackHeader(TrackHeaderBox::read_payload(payload)?),
            MDHD => Self::MediaHeader(MediaHeaderBox::read_payload(payload)?),
            HDLR => Self::Handler(HandlerBox::read_payload(payload)?),
            VMHD => Self::VideoMediaHeader(VideoMediaHeaderBox::read_payload(payload)?),
            SMHD => Self::SoundMediaHeader(SoundMediaHeaderBox::read_payload(payload)?),
            DREF => Self::DataReference(DataReferenceBox::read_payload(payload)?),
            URL => Self::DataEntryUrl(DataEntryUrlBox::read_payload(payload)?),
            STSD => Self::SampleDescription(SampleDescriptionBox::read_payload(payload)?),
            AVC1 => Self::VisualSampleEntry(VisualSampleEntryBox::read_payload(payload)?),
            AVCC => Self::AvcConfiguration(AvcConfigurationBox::read_payload(payload)?),
            COLR => Self::ColorInfo(ColorInfoBox::read_payload(payload)?),
            FLAC => Self::FlacSampleEntry(FlacSampleEntryBox::read_payload(payload)?),
            DFLA => Self::FlacSpecific(FlacSpecificBox::read_payload(payload)?),
            STTS => Self::TimeToSample(TimeToSampleBox::read_payload(payload)?),
            CTOS => Self::CompositionOffset(CompositionOffsetBox::read_payload(payload)?),
            STSS => Self::SyncSample(SyncSampleBox::read_payload(payload)?),
            STSC => Self::SampleToChunk(SampleToChunkBox::read_payload(payload)?),
            STSZ => Self::SampleSize(SampleSizeBox::read_payload(payload)?),
            STCO => Self::ChunkOffset(ChunkOffsetBox::read_payload(payload)?),
            CO64 => Self::ChunkLargeOffset(ChunkLargeOffsetBox::read_payload(payload)?),
            MDAT => Self::MediaData(MediaDataBox {
                data: payload.to_vec(),
            }),
            _ => Self::Unknown {
                fourcc,
                payload: payload.to_vec(),
            },
        };
        Ok((parsed, rest))
    }
}

pub fn read_all_boxes(mut data: &[u8]) -> Result<Vec<IsomBox>> {
    let mut boxes = Vec::new();
    while !data.is_empty() {
        let (b, rest) = IsomBox::read_one(data)?;
        boxes.push(b);
        data = rest;
    }
    Ok(boxes)
}
