use crate::error::{Error, Result};
use crate::isom::{IsomBox, read_all_boxes, write_fullbox_header};

pub const AVC_PROFILE_BASELINE: u8 = 66;
pub const AVC_PROFILE_MAIN: u8 = 77;
pub const AVC_PROFILE_EXTENDED: u8 = 88;
pub const AVC_PROFILE_HIGH: u8 = 100;
pub const AVC_PROFILE_HIGH10: u8 = 110;
pub const AVC_PROFILE_HIGH422: u8 = 122;
pub const AVC_PROFILE_HIGH444: u8 = 244;

struct Cursor<'a> {
    data: &'a [u8],
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    fn remaining(&self) -> &'a [u8] {
        self.data
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.data.len() < n {
            return Err(Error::Isom(format!(
                "unexpected EOF: need {n} bytes, {} remain",
                self.data.len()
            )));
        }
        let (head, tail) = self.data.split_at(n);
        self.data = tail;
        Ok(head)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_fourcc(&mut self) -> Result<[u8; 4]> {
        Ok(self.take(4)?.try_into().unwrap())
    }

    fn read_fullbox(&mut self) -> Result<(u8, u32)> {
        let word = self.read_u32()?;
        Ok(((word >> 24) as u8, word & 0x00FF_FFFF))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileTypeBox {
    pub major_brand: [u8; 4],
    pub minor_version: u32,
    pub compatible_brands: Vec<[u8; 4]>,
}

impl FileTypeBox {
    pub fn payload_size(&self) -> u64 {
        8 + (self.compatible_brands.len() as u64) * 4
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.major_brand);
        out.extend_from_slice(&self.minor_version.to_be_bytes());
        for brand in &self.compatible_brands {
            out.extend_from_slice(brand);
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        let major_brand = c.read_fourcc()?;
        let minor_version = c.read_u32()?;
        if !c.remaining().len().is_multiple_of(4) {
            return Err(Error::Isom("ftyp compatible_brands not 4-byte aligned".to_owned()));
        }
        let mut compatible_brands = Vec::with_capacity(c.remaining().len() / 4);
        while !c.remaining().is_empty() {
            compatible_brands.push(c.read_fourcc()?);
        }
        Ok(Self {
            major_brand,
            minor_version,
            compatible_brands,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MovieHeaderBox {
    pub creation_time: u64,
    pub modification_time: u64,
    pub timescale: u32,
    pub duration: u64,
    pub rate: u32,
    pub volume: u16,
    pub matrix: [u32; 9],
    pub next_track_id: u32,
}

impl MovieHeaderBox {
    fn version(&self) -> u8 {
        if self.creation_time <= u64::from(u32::MAX)
            && self.modification_time <= u64::from(u32::MAX)
            && self.duration <= u64::from(u32::MAX)
        {
            0
        } else {
            1
        }
    }

    pub fn payload_size(&self) -> u64 {
        if self.version() == 0 { 100 } else { 112 }
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        let v = self.version();
        write_fullbox_header(v, 0, out);
        if v == 0 {
            out.extend_from_slice(&(self.creation_time as u32).to_be_bytes());
            out.extend_from_slice(&(self.modification_time as u32).to_be_bytes());
            out.extend_from_slice(&self.timescale.to_be_bytes());
            out.extend_from_slice(&(self.duration as u32).to_be_bytes());
        } else {
            out.extend_from_slice(&self.creation_time.to_be_bytes());
            out.extend_from_slice(&self.modification_time.to_be_bytes());
            out.extend_from_slice(&self.timescale.to_be_bytes());
            out.extend_from_slice(&self.duration.to_be_bytes());
        }
        out.extend_from_slice(&self.rate.to_be_bytes());
        out.extend_from_slice(&self.volume.to_be_bytes());
        out.extend_from_slice(&[0u8; 10]);
        for m in self.matrix {
            out.extend_from_slice(&m.to_be_bytes());
        }
        out.extend_from_slice(&[0u8; 24]);
        out.extend_from_slice(&self.next_track_id.to_be_bytes());
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        let (v, _) = c.read_fullbox()?;
        let (creation_time, modification_time, timescale, duration) = match v {
            0 => (
                u64::from(c.read_u32()?),
                u64::from(c.read_u32()?),
                c.read_u32()?,
                u64::from(c.read_u32()?),
            ),
            1 => (c.read_u64()?, c.read_u64()?, c.read_u32()?, c.read_u64()?),
            _ => return Err(Error::Isom(format!("unsupported mvhd version {v}"))),
        };
        let rate = c.read_u32()?;
        let volume = c.read_u16()?;
        c.take(10)?;
        let mut matrix = [0u32; 9];
        for slot in &mut matrix {
            *slot = c.read_u32()?;
        }
        c.take(24)?;
        let next_track_id = c.read_u32()?;
        Ok(Self {
            creation_time,
            modification_time,
            timescale,
            duration,
            rate,
            volume,
            matrix,
            next_track_id,
        })
    }
}

pub const TRACK_FLAG_ENABLED: u32 = 1 << 0;
pub const TRACK_FLAG_IN_MOVIE: u32 = 1 << 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackHeaderBox {
    pub flags: u32,
    pub creation_time: u64,
    pub modification_time: u64,
    pub track_id: u32,
    pub duration: u64,
    pub layer: u16,
    pub alternate_group: u16,
    pub volume: u16,
    pub matrix: [u32; 9],
    /// Fixed-point 16.16 display width.
    pub width_fixed: u32,
    /// Fixed-point 16.16 display height.
    pub height_fixed: u32,
}

impl TrackHeaderBox {
    fn version(&self) -> u8 {
        if self.creation_time <= u64::from(u32::MAX)
            && self.modification_time <= u64::from(u32::MAX)
            && self.duration <= u64::from(u32::MAX)
        {
            0
        } else {
            1
        }
    }

    pub fn payload_size(&self) -> u64 {
        if self.version() == 0 { 84 } else { 96 }
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        let v = self.version();
        write_fullbox_header(v, self.flags, out);
        if v == 0 {
            out.extend_from_slice(&(self.creation_time as u32).to_be_bytes());
            out.extend_from_slice(&(self.modification_time as u32).to_be_bytes());
            out.extend_from_slice(&self.track_id.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&(self.duration as u32).to_be_bytes());
        } else {
            out.extend_from_slice(&self.creation_time.to_be_bytes());
            out.extend_from_slice(&self.modification_time.to_be_bytes());
            out.extend_from_slice(&self.track_id.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&self.duration.to_be_bytes());
        }
        out.extend_from_slice(&[0u8; 8]);
        out.extend_from_slice(&self.layer.to_be_bytes());
        out.extend_from_slice(&self.alternate_group.to_be_bytes());
        out.extend_from_slice(&self.volume.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        for m in self.matrix {
            out.extend_from_slice(&m.to_be_bytes());
        }
        out.extend_from_slice(&self.width_fixed.to_be_bytes());
        out.extend_from_slice(&self.height_fixed.to_be_bytes());
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        let (v, flags) = c.read_fullbox()?;
        let (creation_time, modification_time, track_id, duration) = match v {
            0 => {
                let ct = u64::from(c.read_u32()?);
                let mt = u64::from(c.read_u32()?);
                let tid = c.read_u32()?;
                c.take(4)?;
                let dur = u64::from(c.read_u32()?);
                (ct, mt, tid, dur)
            }
            1 => {
                let ct = c.read_u64()?;
                let mt = c.read_u64()?;
                let tid = c.read_u32()?;
                c.take(4)?;
                let dur = c.read_u64()?;
                (ct, mt, tid, dur)
            }
            _ => return Err(Error::Isom(format!("unsupported tkhd version {v}"))),
        };
        c.take(8)?;
        let layer = c.read_u16()?;
        let alternate_group = c.read_u16()?;
        let volume = c.read_u16()?;
        c.take(2)?;
        let mut matrix = [0u32; 9];
        for slot in &mut matrix {
            *slot = c.read_u32()?;
        }
        let width_fixed = c.read_u32()?;
        let height_fixed = c.read_u32()?;
        Ok(Self {
            flags,
            creation_time,
            modification_time,
            track_id,
            duration,
            layer,
            alternate_group,
            volume,
            matrix,
            width_fixed,
            height_fixed,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaHeaderBox {
    pub creation_time: u64,
    pub modification_time: u64,
    pub timescale: u32,
    pub duration: u64,
    /// Packed ISO-639-2/T language code (`0x55C4` for `"und"`).
    pub language: u16,
}

impl MediaHeaderBox {
    pub const LANG_UND: u16 = 0x55C4;

    fn version(&self) -> u8 {
        if self.creation_time <= u64::from(u32::MAX)
            && self.modification_time <= u64::from(u32::MAX)
            && self.duration <= u64::from(u32::MAX)
        {
            0
        } else {
            1
        }
    }

    pub fn payload_size(&self) -> u64 {
        if self.version() == 0 { 24 } else { 36 }
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        let v = self.version();
        write_fullbox_header(v, 0, out);
        if v == 0 {
            out.extend_from_slice(&(self.creation_time as u32).to_be_bytes());
            out.extend_from_slice(&(self.modification_time as u32).to_be_bytes());
            out.extend_from_slice(&self.timescale.to_be_bytes());
            out.extend_from_slice(&(self.duration as u32).to_be_bytes());
        } else {
            out.extend_from_slice(&self.creation_time.to_be_bytes());
            out.extend_from_slice(&self.modification_time.to_be_bytes());
            out.extend_from_slice(&self.timescale.to_be_bytes());
            out.extend_from_slice(&self.duration.to_be_bytes());
        }
        out.extend_from_slice(&self.language.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        let (v, _) = c.read_fullbox()?;
        let (creation_time, modification_time, timescale, duration) = match v {
            0 => (
                u64::from(c.read_u32()?),
                u64::from(c.read_u32()?),
                c.read_u32()?,
                u64::from(c.read_u32()?),
            ),
            1 => (c.read_u64()?, c.read_u64()?, c.read_u32()?, c.read_u64()?),
            _ => return Err(Error::Isom(format!("unsupported mdhd version {v}"))),
        };
        let language = c.read_u16()?;
        c.take(2)?;
        Ok(Self {
            creation_time,
            modification_time,
            timescale,
            duration,
            language,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandlerBox {
    pub handler_type: [u8; 4],
    pub name: String,
}

impl HandlerBox {
    pub fn payload_size(&self) -> u64 {
        24 + (self.name.len() as u64) + 1
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        out.extend_from_slice(&0u32.to_be_bytes()); // pre_defined.
        out.extend_from_slice(&self.handler_type);
        out.extend_from_slice(&[0u8; 12]); // reserved.
        out.extend_from_slice(self.name.as_bytes());
        out.push(0); // NUL terminator.
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        c.take(4)?;
        let handler_type = c.read_fourcc()?;
        c.take(12)?;
        let raw = c.remaining();
        let trimmed = raw.strip_suffix(&[0]).unwrap_or(raw);
        let name = std::str::from_utf8(trimmed)
            .map_err(|_| Error::Isom("hdlr name is not valid UTF-8".to_owned()))?
            .to_owned();
        Ok(Self { handler_type, name })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VideoMediaHeaderBox {
    pub graphics_mode: u16,
    pub opcolor: [u16; 3],
}

impl VideoMediaHeaderBox {
    pub fn payload_size(&self) -> u64 {
        12
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 1, out); // ISO 14496-12 mandates flags = 1.
        out.extend_from_slice(&self.graphics_mode.to_be_bytes());
        for c in self.opcolor {
            out.extend_from_slice(&c.to_be_bytes());
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let graphics_mode = c.read_u16()?;
        let opcolor = [c.read_u16()?, c.read_u16()?, c.read_u16()?];
        Ok(Self {
            graphics_mode,
            opcolor,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SoundMediaHeaderBox {
    pub balance: u16,
}

impl SoundMediaHeaderBox {
    pub fn payload_size(&self) -> u64 {
        8
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        out.extend_from_slice(&self.balance.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let balance = c.read_u16()?;
        c.take(2)?;
        Ok(Self { balance })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataReferenceBox {
    pub entries: Vec<IsomBox>,
}

impl DataReferenceBox {
    pub fn payload_size(&self) -> u64 {
        8 + self.entries.iter().map(IsomBox::total_size).sum::<u64>()
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        out.extend_from_slice(&(self.entries.len() as u32).to_be_bytes());
        for entry in &self.entries {
            entry.write(out);
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let count = c.read_u32()? as usize;
        let entries = read_all_boxes(c.remaining())?;
        if entries.len() != count {
            return Err(Error::Isom(format!(
                "dref entry count mismatch: header {count}, found {}",
                entries.len()
            )));
        }
        Ok(Self { entries })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataEntryUrlBox {
    pub flags: u32,
    pub location: String,
}

impl DataEntryUrlBox {
    pub fn self_contained() -> Self {
        Self {
            flags: 1,
            location: String::new(),
        }
    }

    pub fn payload_size(&self) -> u64 {
        4 + if self.location.is_empty() {
            0
        } else {
            self.location.len() as u64 + 1
        }
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, self.flags, out);
        if !self.location.is_empty() {
            out.extend_from_slice(self.location.as_bytes());
            out.push(0);
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        let (_, flags) = c.read_fullbox()?;
        let raw = c.remaining();
        let trimmed = raw.strip_suffix(&[0]).unwrap_or(raw);
        let location = std::str::from_utf8(trimmed)
            .map_err(|_| Error::Isom("url location is not valid UTF-8".to_owned()))?
            .to_owned();
        Ok(Self { flags, location })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleDescriptionBox {
    pub entries: Vec<IsomBox>,
}

impl SampleDescriptionBox {
    pub fn payload_size(&self) -> u64 {
        8 + self.entries.iter().map(IsomBox::total_size).sum::<u64>()
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        out.extend_from_slice(&(self.entries.len() as u32).to_be_bytes());
        for entry in &self.entries {
            entry.write(out);
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let count = c.read_u32()? as usize;
        let entries = read_all_boxes(c.remaining())?;
        if entries.len() != count {
            return Err(Error::Isom(format!(
                "stsd entry count mismatch: header {count}, found {}",
                entries.len()
            )));
        }
        Ok(Self { entries })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisualSampleEntryBox {
    pub data_reference_index: u16,
    pub width: u16,
    pub height: u16,
    pub horiz_resolution: u32,
    pub vert_resolution: u32,
    pub frame_count: u16,
    pub compressor_name: String,
    pub depth: u16,
    pub children: Vec<IsomBox>,
}

impl VisualSampleEntryBox {
    pub fn payload_size(&self) -> u64 {
        78 + self.children.iter().map(IsomBox::total_size).sum::<u64>()
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[0u8; 6]);
        out.extend_from_slice(&self.data_reference_index.to_be_bytes());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&self.width.to_be_bytes());
        out.extend_from_slice(&self.height.to_be_bytes());
        out.extend_from_slice(&self.horiz_resolution.to_be_bytes());
        out.extend_from_slice(&self.vert_resolution.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&self.frame_count.to_be_bytes());

        let mut name_buf = [0u8; 32];
        let name_bytes = self.compressor_name.as_bytes();
        let copy_len = name_bytes.len().min(31);
        name_buf[0] = copy_len as u8;
        name_buf[1..1 + copy_len].copy_from_slice(&name_bytes[..copy_len]);
        out.extend_from_slice(&name_buf);

        out.extend_from_slice(&self.depth.to_be_bytes());
        out.extend_from_slice(&0xFFFFu16.to_be_bytes()); // pre_defined = -1.

        for child in &self.children {
            child.write(out);
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.take(6)?;
        let data_reference_index = c.read_u16()?;
        c.take(16)?;
        let width = c.read_u16()?;
        let height = c.read_u16()?;
        let horiz_resolution = c.read_u32()?;
        let vert_resolution = c.read_u32()?;
        c.take(4)?;
        let frame_count = c.read_u16()?;
        let name_raw = c.take(32)?;
        let name_len = usize::from(name_raw[0]).min(31);
        let compressor_name = std::str::from_utf8(&name_raw[1..1 + name_len])
            .map_err(|_| Error::Isom("avc1 compressor_name is not valid UTF-8".to_owned()))?
            .to_owned();
        let depth = c.read_u16()?;
        c.take(2)?;
        let children = read_all_boxes(c.remaining())?;
        Ok(Self {
            data_reference_index,
            width,
            height,
            horiz_resolution,
            vert_resolution,
            frame_count,
            compressor_name,
            depth,
            children,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AvcConfigurationBox {
    pub configuration_version: u8,
    pub profile_indication: u8,
    pub profile_compatibility: u8,
    pub level_indication: u8,
    pub length_size: u8,
    pub chroma_format: u8,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
}

impl AvcConfigurationBox {
    fn has_high_profile_ext(&self) -> bool {
        !matches!(
            self.profile_indication,
            AVC_PROFILE_BASELINE | AVC_PROFILE_MAIN | AVC_PROFILE_EXTENDED
        )
    }

    pub fn payload_size(&self) -> u64 {
        let mut size = 7u64;
        for nalu in &self.sps {
            size += 2 + nalu.len() as u64;
        }
        for nalu in &self.pps {
            size += 2 + nalu.len() as u64;
        }
        if self.has_high_profile_ext() {
            size += 4;
        }
        size
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        out.push(self.configuration_version);
        out.push(self.profile_indication);
        out.push(self.profile_compatibility);
        out.push(self.level_indication);
        out.push(0xFC | ((self.length_size.saturating_sub(1)) & 0x03));
        out.push(0xE0 | ((self.sps.len() as u8) & 0x1F));
        for nalu in &self.sps {
            out.extend_from_slice(&(nalu.len() as u16).to_be_bytes());
            out.extend_from_slice(nalu);
        }
        out.push(self.pps.len() as u8);
        for nalu in &self.pps {
            out.extend_from_slice(&(nalu.len() as u16).to_be_bytes());
            out.extend_from_slice(nalu);
        }
        if self.has_high_profile_ext() {
            out.push(0xFC | (self.chroma_format & 0x03));
            out.push(0xF8 | ((self.bit_depth_luma.saturating_sub(8)) & 0x07));
            out.push(0xF8 | ((self.bit_depth_chroma.saturating_sub(8)) & 0x07));
            out.push(0); // numOfSequenceParameterSetExt.
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        let configuration_version = c.read_u8()?;
        let profile_indication = c.read_u8()?;
        let profile_compatibility = c.read_u8()?;
        let level_indication = c.read_u8()?;
        let length_size = (c.read_u8()? & 0x03) + 1;

        let num_sps = usize::from(c.read_u8()? & 0x1F);
        let mut sps = Vec::with_capacity(num_sps);
        for _ in 0..num_sps {
            let len = usize::from(c.read_u16()?);
            sps.push(c.take(len)?.to_vec());
        }

        let num_pps = usize::from(c.read_u8()?);
        let mut pps = Vec::with_capacity(num_pps);
        for _ in 0..num_pps {
            let len = usize::from(c.read_u16()?);
            pps.push(c.take(len)?.to_vec());
        }

        let mut chroma_format = 1;
        let mut bit_depth_luma = 8;
        let mut bit_depth_chroma = 8;
        if !matches!(
            profile_indication,
            AVC_PROFILE_BASELINE | AVC_PROFILE_MAIN | AVC_PROFILE_EXTENDED
        ) && c.remaining().len() >= 4
        {
            chroma_format = c.read_u8()? & 0x03;
            bit_depth_luma = (c.read_u8()? & 0x07) + 8;
            bit_depth_chroma = (c.read_u8()? & 0x07) + 8;
            let num_ext = usize::from(c.read_u8()?);
            for _ in 0..num_ext {
                let len = usize::from(c.read_u16()?);
                c.take(len)?;
            }
        }

        Ok(Self {
            configuration_version,
            profile_indication,
            profile_compatibility,
            level_indication,
            length_size,
            chroma_format,
            bit_depth_luma,
            bit_depth_chroma,
            sps,
            pps,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColorInfoBox {
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    pub full_range: bool,
}

impl ColorInfoBox {
    pub fn bt709_limited() -> Self {
        Self {
            primaries: 1,
            transfer: 1,
            matrix: 1,
            full_range: false,
        }
    }

    pub fn payload_size(&self) -> u64 {
        11
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"nclx");
        out.extend_from_slice(&self.primaries.to_be_bytes());
        out.extend_from_slice(&self.transfer.to_be_bytes());
        out.extend_from_slice(&self.matrix.to_be_bytes());
        out.push(if self.full_range { 0x80 } else { 0x00 });
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        let kind = c.read_fourcc()?;
        // ISO 14496-12: 'nclx' carries the full-range flag; 'nclc' omits it
        // (range comes from the video component, i.e. limited).
        if &kind != b"nclx" && &kind != b"nclc" {
            return Err(Error::Isom(format!(
                "unsupported colr type '{}'",
                String::from_utf8_lossy(&kind)
            )));
        }
        let primaries = c.read_u16()?;
        let transfer = c.read_u16()?;
        let matrix = c.read_u16()?;
        let full_range = &kind == b"nclx" && (c.read_u8()? & 0x80) != 0;
        Ok(Self {
            primaries,
            transfer,
            matrix,
            full_range,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlacSampleEntryBox {
    pub data_reference_index: u16,
    pub channel_count: u16,
    pub sample_size: u16,
    /// Fixed-point 16.16 sample rate (`0` when actual sample rate exceeds 65535 Hz).
    pub sample_rate_fixed: u32,
    pub children: Vec<IsomBox>,
}

impl FlacSampleEntryBox {
    pub fn payload_size(&self) -> u64 {
        28 + self.children.iter().map(IsomBox::total_size).sum::<u64>()
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[0u8; 6]);
        out.extend_from_slice(&self.data_reference_index.to_be_bytes());
        out.extend_from_slice(&[0u8; 8]);
        out.extend_from_slice(&self.channel_count.to_be_bytes());
        out.extend_from_slice(&self.sample_size.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&self.sample_rate_fixed.to_be_bytes());
        for child in &self.children {
            child.write(out);
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.take(6)?;
        let data_reference_index = c.read_u16()?;
        c.take(8)?;
        let channel_count = c.read_u16()?;
        let sample_size = c.read_u16()?;
        c.take(4)?;
        let sample_rate_fixed = c.read_u32()?;
        let children = read_all_boxes(c.remaining())?;
        Ok(Self {
            data_reference_index,
            channel_count,
            sample_size,
            sample_rate_fixed,
            children,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlacSpecificBox {
    pub streaminfo: [u8; 34],
}

impl FlacSpecificBox {
    pub fn payload_size(&self) -> u64 {
        4 + 4 + 34
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        out.extend_from_slice(&[0x80, 0x00, 0x00, 34]); // Last metadata block, STREAMINFO, 34 bytes.
        out.extend_from_slice(&self.streaminfo);
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let hdr = c.take(4)?;
        if (hdr[0] & 0x7F) != 0 {
            return Err(Error::Isom("dfLa first metadata block is not STREAMINFO".to_owned()));
        }
        let len = ((usize::from(hdr[1])) << 16) | ((usize::from(hdr[2])) << 8) | usize::from(hdr[3]);
        if len != 34 {
            return Err(Error::Isom(format!("invalid dfLa STREAMINFO length {len}")));
        }
        let streaminfo: [u8; 34] = c.take(34)?.try_into().unwrap();
        Ok(Self { streaminfo })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeToSampleEntry {
    pub count: u32,
    pub delta: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimeToSampleBox {
    pub entries: Vec<TimeToSampleEntry>,
}

impl TimeToSampleBox {
    pub fn payload_size(&self) -> u64 {
        8 + (self.entries.len() as u64) * 8
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        out.extend_from_slice(&(self.entries.len() as u32).to_be_bytes());
        for e in &self.entries {
            out.extend_from_slice(&e.count.to_be_bytes());
            out.extend_from_slice(&e.delta.to_be_bytes());
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let count = c.read_u32()? as usize;
        // A hostile count must not force a huge allocation before the
        // per-entry reads hit the payload end.
        if count > c.remaining().len() / 8 {
            return Err(Error::Isom(format!(
                "stts entry count {count} exceeds the box payload"
            )));
        }
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            entries.push(TimeToSampleEntry {
                count: c.read_u32()?,
                delta: c.read_u32()?,
            });
        }
        Ok(Self { entries })
    }
}

/// Composition offsets (`ctts`): signed presentation offset per sample, in media
/// timescale units. Version 0 stores unsigned offsets; version 1 stores signed
/// offsets, normalized here to `i64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompositionOffsetBox {
    pub offsets: Vec<i64>,
}

impl CompositionOffsetBox {
    pub fn payload_size(&self) -> u64 {
        8 + (self.offsets.len() as u64) * 4
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        let signed = self.offsets.iter().any(|&offset| offset < 0);
        debug_assert!(self.offsets.iter().all(|&offset| i32::try_from(offset).is_ok()));
        let version = u8::from(signed);
        write_fullbox_header(version, 0, out);
        out.extend_from_slice(&(self.offsets.len() as u32).to_be_bytes());
        for &offset in &self.offsets {
            // Two's-complement bytes round-trip every in-range value; version 0
            // writers reuse the same encoding for the unsigned range they stored.
            out.extend_from_slice(&(offset as u32).to_be_bytes());
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        let (version, _) = c.read_fullbox()?;
        let count = c.read_u32()? as usize;
        // A hostile count must not force a huge allocation before the
        // per-entry reads hit the payload end.
        if count > c.remaining().len() / 4 {
            return Err(Error::Isom(format!(
                "ctts entry count {count} exceeds the box payload"
            )));
        }
        let mut offsets = Vec::with_capacity(count);
        match version {
            0 => {
                for _ in 0..count {
                    offsets.push(i64::from(c.read_u32()?));
                }
            }
            1 => {
                for _ in 0..count {
                    offsets.push(i64::from(c.read_i32()?));
                }
            }
            v => return Err(Error::Isom(format!("unsupported ctts version {v}"))),
        }
        Ok(Self { offsets })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyncSampleBox {
    /// 1-based sample indices of keyframes.
    pub sample_numbers: Vec<u32>,
}

impl SyncSampleBox {
    pub fn payload_size(&self) -> u64 {
        8 + (self.sample_numbers.len() as u64) * 4
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        out.extend_from_slice(&(self.sample_numbers.len() as u32).to_be_bytes());
        for &n in &self.sample_numbers {
            out.extend_from_slice(&n.to_be_bytes());
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let count = c.read_u32()? as usize;
        // A hostile count must not force a huge allocation before the
        // per-entry reads hit the payload end.
        if count > c.remaining().len() / 4 {
            return Err(Error::Isom(format!(
                "stss entry count {count} exceeds the box payload"
            )));
        }
        let mut sample_numbers = Vec::with_capacity(count);
        for _ in 0..count {
            sample_numbers.push(c.read_u32()?);
        }
        Ok(Self { sample_numbers })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleToChunkEntry {
    pub first_chunk: u32,
    pub samples_per_chunk: u32,
    pub sample_description_index: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleToChunkBox {
    pub entries: Vec<SampleToChunkEntry>,
}

impl SampleToChunkBox {
    pub fn payload_size(&self) -> u64 {
        8 + (self.entries.len() as u64) * 12
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        out.extend_from_slice(&(self.entries.len() as u32).to_be_bytes());
        for e in &self.entries {
            out.extend_from_slice(&e.first_chunk.to_be_bytes());
            out.extend_from_slice(&e.samples_per_chunk.to_be_bytes());
            out.extend_from_slice(&e.sample_description_index.to_be_bytes());
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let count = c.read_u32()? as usize;
        // A hostile count must not force a huge allocation before the
        // per-entry reads hit the payload end.
        if count > c.remaining().len() / 12 {
            return Err(Error::Isom(format!(
                "stsc entry count {count} exceeds the box payload"
            )));
        }
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            entries.push(SampleToChunkEntry {
                first_chunk: c.read_u32()?,
                samples_per_chunk: c.read_u32()?,
                sample_description_index: c.read_u32()?,
            });
        }
        Ok(Self { entries })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleSizeBox {
    sample_sizes: SampleSizes,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SampleSizes {
    /// `count` entries all of `constant_size`. Never materialized: a hostile
    /// `count` in a uniform `stsz` has no payload to bound it, so the sizes
    /// are computed on demand.
    Uniform { constant_size: u32, count: usize },
    Variable(Vec<u32>),
}

impl SampleSizeBox {
    /// A variable-size `stsz` with one size per sample.
    pub fn variable(sample_sizes: Vec<u32>) -> Self {
        Self { sample_sizes: SampleSizes::Variable(sample_sizes) }
    }

    /// Number of samples the box declares.
    pub fn len(&self) -> usize {
        match &self.sample_sizes {
            SampleSizes::Uniform { count, .. } => *count,
            SampleSizes::Variable(sizes) => sizes.len(),
        }
    }

    /// Whether the box declares no samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Size of the sample at `index`, or `None` past the declared count.
    pub fn sample_size(&self, index: usize) -> Option<u32> {
        match &self.sample_sizes {
            SampleSizes::Uniform { constant_size, count } => {
                (index < *count).then_some(*constant_size)
            }
            SampleSizes::Variable(sizes) => sizes.get(index).copied(),
        }
    }

    pub fn payload_size(&self) -> u64 {
        match &self.sample_sizes {
            SampleSizes::Uniform { .. } => 12,
            SampleSizes::Variable(sizes) => 12 + (sizes.len() as u64) * 4,
        }
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        match &self.sample_sizes {
            SampleSizes::Uniform { constant_size, count } => {
                out.extend_from_slice(&constant_size.to_be_bytes());
                out.extend_from_slice(&(*count as u32).to_be_bytes());
            }
            SampleSizes::Variable(sizes) => {
                out.extend_from_slice(&0u32.to_be_bytes()); // Variable sample size.
                out.extend_from_slice(&(sizes.len() as u32).to_be_bytes());
                for &sz in sizes {
                    out.extend_from_slice(&sz.to_be_bytes());
                }
            }
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let constant_size = c.read_u32()?;
        let count = c.read_u32()? as usize;
        let sample_sizes = if constant_size == 0 {
            // A hostile count must not force a huge allocation before the
            // per-entry reads hit the payload end.
            if count > c.remaining().len() / 4 {
                return Err(Error::Isom(format!(
                    "stsz entry count {count} exceeds the box payload"
                )));
            }
            let mut sizes = Vec::with_capacity(count);
            for _ in 0..count {
                sizes.push(c.read_u32()?);
            }
            SampleSizes::Variable(sizes)
        } else {
            SampleSizes::Uniform { constant_size, count }
        };
        Ok(Self { sample_sizes })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkOffsetBox {
    pub offsets: Vec<u32>,
}

impl ChunkOffsetBox {
    pub fn payload_size(&self) -> u64 {
        8 + (self.offsets.len() as u64) * 4
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        out.extend_from_slice(&(self.offsets.len() as u32).to_be_bytes());
        for &off in &self.offsets {
            out.extend_from_slice(&off.to_be_bytes());
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let count = c.read_u32()? as usize;
        // A hostile count must not force a huge allocation before the
        // per-entry reads hit the payload end.
        if count > c.remaining().len() / 4 {
            return Err(Error::Isom(format!(
                "stco entry count {count} exceeds the box payload"
            )));
        }
        let mut offsets = Vec::with_capacity(count);
        for _ in 0..count {
            offsets.push(c.read_u32()?);
        }
        Ok(Self { offsets })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkLargeOffsetBox {
    pub offsets: Vec<u64>,
}

impl ChunkLargeOffsetBox {
    pub fn payload_size(&self) -> u64 {
        8 + (self.offsets.len() as u64) * 8
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        write_fullbox_header(0, 0, out);
        out.extend_from_slice(&(self.offsets.len() as u32).to_be_bytes());
        for &off in &self.offsets {
            out.extend_from_slice(&off.to_be_bytes());
        }
    }

    pub fn read_payload(data: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(data);
        c.read_fullbox()?;
        let count = c.read_u32()? as usize;
        // A hostile count must not force a huge allocation before the
        // per-entry reads hit the payload end.
        if count > c.remaining().len() / 8 {
            return Err(Error::Isom(format!(
                "co64 entry count {count} exceeds the box payload"
            )));
        }
        let mut offsets = Vec::with_capacity(count);
        for _ in 0..count {
            offsets.push(c.read_u64()?);
        }
        Ok(Self { offsets })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaDataBox {
    pub data: Vec<u8>,
}

impl MediaDataBox {
    pub fn payload_size(&self) -> u64 {
        self.data.len() as u64
    }

    pub fn write_payload(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isom::{DEFAULT_MATRIX, HANDLER_SOUND, HANDLER_VIDEO, MOOV, TRAK};

    fn roundtrip(b: IsomBox) {
        let mut bytes = Vec::new();
        b.write(&mut bytes);
        assert_eq!(bytes.len() as u64, b.total_size());
        let (parsed, rest) = IsomBox::read_one(&bytes).unwrap();
        assert!(rest.is_empty());
        assert_eq!(parsed, b);
    }


    #[test]
    fn parses_nclc_color_boxes_without_the_range_flag() {
        // 'nclc' payload: primaries, transfer, matrix — no full-range byte.
        let payload = [[0u8, 1], [0, 1], [0, 1]].concat();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(8 + 4 + payload.len() as u32).to_be_bytes());
        bytes.extend_from_slice(b"colr");
        bytes.extend_from_slice(b"nclc");
        bytes.extend_from_slice(&payload);
        let (parsed, rest) = IsomBox::read_one(&bytes).unwrap();
        assert!(rest.is_empty());
        assert_eq!(
            parsed,
            IsomBox::ColorInfo(ColorInfoBox {
                primaries: 1,
                transfer: 1,
                matrix: 1,
                full_range: false,
            })
        );
    }

    #[test]
    fn roundtrip_individual_boxes() {
        roundtrip(IsomBox::FileType(FileTypeBox {
            major_brand: *b"isom",
            minor_version: 0x200,
            compatible_brands: vec![*b"isom", *b"iso2", *b"avc1", *b"mp41"],
        }));
        roundtrip(IsomBox::MovieHeader(MovieHeaderBox {
            creation_time: 0,
            modification_time: 0,
            timescale: 1000,
            duration: 5000,
            rate: 0x0001_0000,
            volume: 0x0100,
            matrix: DEFAULT_MATRIX,
            next_track_id: 3,
        }));
        roundtrip(IsomBox::TrackHeader(TrackHeaderBox {
            flags: TRACK_FLAG_ENABLED | TRACK_FLAG_IN_MOVIE,
            creation_time: 0,
            modification_time: 0,
            track_id: 1,
            duration: 5000,
            layer: 0,
            alternate_group: 0,
            volume: 0,
            matrix: DEFAULT_MATRIX,
            width_fixed: 1280 << 16,
            height_fixed: 720 << 16,
        }));
        roundtrip(IsomBox::MediaHeader(MediaHeaderBox {
            creation_time: 0,
            modification_time: 0,
            timescale: 24,
            duration: 121,
            language: MediaHeaderBox::LANG_UND,
        }));
        roundtrip(IsomBox::Handler(HandlerBox {
            handler_type: HANDLER_VIDEO,
            name: "VideoHandler".to_owned(),
        }));
        roundtrip(IsomBox::Handler(HandlerBox {
            handler_type: HANDLER_SOUND,
            name: "SoundHandler".to_owned(),
        }));
        roundtrip(IsomBox::VideoMediaHeader(VideoMediaHeaderBox::default()));
        roundtrip(IsomBox::SoundMediaHeader(SoundMediaHeaderBox::default()));
        roundtrip(IsomBox::DataReference(DataReferenceBox {
            entries: vec![IsomBox::DataEntryUrl(DataEntryUrlBox::self_contained())],
        }));
        roundtrip(IsomBox::AvcConfiguration(AvcConfigurationBox {
            configuration_version: 1,
            profile_indication: AVC_PROFILE_HIGH,
            profile_compatibility: 0,
            level_indication: 40,
            length_size: 4,
            chroma_format: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            sps: vec![vec![0x67, 0x64, 0x00, 0x28]],
            pps: vec![vec![0x68, 0xEE, 0x3C, 0x80]],
        }));
        roundtrip(IsomBox::ColorInfo(ColorInfoBox::bt709_limited()));
        roundtrip(IsomBox::VisualSampleEntry(VisualSampleEntryBox {
            data_reference_index: 1,
            width: 1280,
            height: 720,
            horiz_resolution: 0x0048_0000,
            vert_resolution: 0x0048_0000,
            frame_count: 1,
            compressor_name: String::new(),
            depth: 0x0018,
            children: vec![IsomBox::ColorInfo(ColorInfoBox::bt709_limited())],
        }));
        roundtrip(IsomBox::FlacSampleEntry(FlacSampleEntryBox {
            data_reference_index: 1,
            channel_count: 2,
            sample_size: 16,
            sample_rate_fixed: 48000 << 16,
            children: vec![IsomBox::FlacSpecific(FlacSpecificBox {
                streaminfo: [0xAB; 34],
            })],
        }));
        roundtrip(IsomBox::TimeToSample(TimeToSampleBox {
            entries: vec![TimeToSampleEntry {
                count: 121,
                delta: 1,
            }],
        }));
        roundtrip(IsomBox::SyncSample(SyncSampleBox {
            sample_numbers: vec![1, 49, 97],
        }));
        roundtrip(IsomBox::SampleToChunk(SampleToChunkBox {
            entries: vec![SampleToChunkEntry {
                first_chunk: 1,
                samples_per_chunk: 121,
                sample_description_index: 1,
            }],
        }));
        roundtrip(IsomBox::SampleSize(SampleSizeBox {
            sample_sizes: SampleSizeBox::variable(vec![1024, 512, 256]).sample_sizes,
        }));
        roundtrip(IsomBox::ChunkOffset(ChunkOffsetBox {
            offsets: vec![512],
        }));
        roundtrip(IsomBox::ChunkLargeOffset(ChunkLargeOffsetBox {
            offsets: vec![0x1_0000_0000],
        }));
        roundtrip(IsomBox::container(
            MOOV,
            vec![IsomBox::container(TRAK, vec![])],
        ));
    }

    #[test]
    fn avcc_writes_reserved_one_bits() {
        let avcc = IsomBox::AvcConfiguration(AvcConfigurationBox {
            configuration_version: 1,
            profile_indication: AVC_PROFILE_HIGH,
            profile_compatibility: 0x00,
            level_indication: 0x28,
            length_size: 4,
            chroma_format: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            sps: vec![vec![0x67, 0x64, 0x00, 0x28]],
            pps: vec![vec![0x68, 0xEE]],
        });
        let mut out = Vec::new();
        avcc.write(&mut out);
        // Header (8) + ver(1) + profile(1) + compat(1) + level(1) + lenSizeMinusOne(1) + numSps(1).
        assert_eq!(out[12], 0xFF);
        assert_eq!(out[13], 0xE1);
        // Trailing High-profile extension bytes: chroma_format, luma, chroma, num_ext.
        let tail = &out[out.len() - 4..];
        assert_eq!(tail, &[0xFD, 0xF8, 0xF8, 0x00]);
    }
}
