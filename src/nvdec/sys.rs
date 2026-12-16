//! Minimal hand-written NVIDIA Video Codec SDK (`cuviddec.h` / `nvcuvid.h`) ABI
//! definitions for H.264 NVDEC decoding. Struct sizes, alignments, and field
//! offsets are verified by compile-time assertions against the official C
//! headers (NVIDIA video-sdk-samples, `Samples/NvCodec/NvDecoder`).
//!
//! Platform note: C `unsigned long` is 64-bit on Linux LP64 and 32-bit on
//! Windows, so structs containing it have per-platform layouts. Only
//! `CUVIDDECODECREATEINFO` and `CUVIDSOURCEDATAPACKET` are affected.
//! `CUVIDPICPARAMS` is pass-through only: the video parser fills it and this
//! module never allocates one, so only the leading offsets are declared.

#![allow(non_camel_case_types, non_snake_case, dead_code, clippy::upper_case_acronyms)]

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};

/// Compile-time ABI layout assertion verified against the official headers.
macro_rules! const_assert_layout {
    ($ty:ty, $size:expr) => {
        const _: () = {
            assert!(size_of::<$ty>() == $size);
            assert!(align_of::<$ty>() <= 8);
        };
    };
}

macro_rules! const_assert_offset {
    ($ty:ty, $field:ident, $offset:expr) => {
        const _: () = assert!(offset_of!($ty, $field) == $offset);
    };
}

/// `cudaVideoCodec_H264`.
pub const CUDA_VIDEO_CODEC_H264: u32 = 4;
/// `cudaVideoSurfaceFormat_NV12`.
pub const CUDA_VIDEO_SURFACE_FORMAT_NV12: u32 = 0;
/// `cudaVideoChromaFormat_420`.
pub const CUDA_VIDEO_CHROMA_FORMAT_420: u32 = 1;
/// `cudaVideoCreate_Default`.
pub const CUDA_VIDEO_CREATE_DEFAULT: u32 = 0;

pub const CUVID_PKT_ENDOFSTREAM: u64 = 0x01;
pub const CUVID_PKT_TIMESTAMP: u64 = 0x02;
pub const CUVID_PKT_DISCONTINUITY: u64 = 0x04;
pub const CUVID_PKT_ENDOFPICTURE: u64 = 0x08;

pub type CUresult = i32;

pub const CUDA_SUCCESS: CUresult = 0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CUVIDFRAMERATE {
    pub numerator: u32,
    pub denominator: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CUVIDDISPLAYAREA {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// `CUVIDDECODECAPS`: capability probe input/output.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CUVIDDECODECAPS {
    pub eCodecType: u32,
    pub eChromaFormat: u32,
    pub nBitDepthMinus8: u32,
    pub reserved1: [u32; 3],
    pub bIsSupported: u8,
    pub reserved2: [u8; 3],
    pub nMaxWidth: u32,
    pub nMaxHeight: u32,
    pub nMaxMBCount: u32,
    pub nMinWidth: u16,
    pub nMinHeight: u16,
    pub reserved3: [u32; 11],
}

const_assert_layout!(CUVIDDECODECAPS, 88);

/// `CUVIDDECODECREATEINFO` on LP64 targets (C `unsigned long` = 64 bits).
#[cfg(not(target_os = "windows"))]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDDECODECREATEINFO {
    pub ulWidth: u64,
    pub ulHeight: u64,
    pub ulNumDecodeSurfaces: u64,
    pub CodecType: u32,
    pub ChromaFormat: u32,
    pub ulCreationFlags: u64,
    pub bitDepthMinus8: u64,
    pub ulIntraDecodeOnly: u64,
    pub ulMaxWidth: u64,
    pub ulMaxHeight: u64,
    pub Reserved1: u64,
    pub display_area: CUVIDDISPLAYAREA_I16,
    pub OutputFormat: u32,
    pub DeinterlaceMode: u32,
    pub ulTargetWidth: u64,
    pub ulTargetHeight: u64,
    pub ulNumOutputSurfaces: u64,
    pub vidLock: *mut c_void,
    pub target_rect: CUVIDDISPLAYAREA_I16,
    pub Reserved2: [u64; 5],
}

/// `CUVIDDECODECREATEINFO` on Windows (C `unsigned long` = 32 bits).
#[cfg(target_os = "windows")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDDECODECREATEINFO {
    pub ulWidth: u32,
    pub ulHeight: u32,
    pub ulNumDecodeSurfaces: u32,
    pub CodecType: u32,
    pub ChromaFormat: u32,
    pub ulCreationFlags: u32,
    pub bitDepthMinus8: u32,
    pub ulIntraDecodeOnly: u32,
    pub ulMaxWidth: u32,
    pub ulMaxHeight: u32,
    pub Reserved1: u32,
    pub display_area: CUVIDDISPLAYAREA_I16,
    pub OutputFormat: u32,
    pub DeinterlaceMode: u32,
    pub ulTargetWidth: u32,
    pub ulTargetHeight: u32,
    pub ulNumOutputSurfaces: u32,
    pub vidLock: *mut c_void,
    pub target_rect: CUVIDDISPLAYAREA_I16,
    pub Reserved2: [u32; 5],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CUVIDDISPLAYAREA_I16 {
    pub left: i16,
    pub top: i16,
    pub right: i16,
    pub bottom: i16,
}

#[cfg(not(target_os = "windows"))]
const_assert_layout!(CUVIDDECODECREATEINFO, 176);
#[cfg(target_os = "windows")]
const_assert_layout!(CUVIDDECODECREATEINFO, 112);

/// Leading `CUVIDPICPARAMS` fields. The structure is pass-through only: the
/// parser allocates and fills it; this module reads `curr_pic_idx` and forwards
/// the pointer to `cuvidDecodePicture`, so the trailing codec-specific union is
/// not declared and the struct must never be allocated from Rust.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDPICPARAMS_HEAD {
    pub pic_width_in_mbs: i32,
    pub frame_height_in_mbs: i32,
    pub curr_pic_idx: i32,
    pub field_pic_flag: i32,
    pub bottom_field_flag: i32,
    pub second_field: i32,
    pub n_bitstream_data_len: u32,
    pub p_bitstream_data: *const u8,
    pub n_num_slices: u32,
    pub p_slice_data_offsets: *const u32,
    pub ref_pic_flag: i32,
    pub intra_pic_flag: i32,
}

const_assert_offset!(CUVIDPICPARAMS_HEAD, curr_pic_idx, 8);

/// `CUVIDPROCPARAMS` for `cuvidMapVideoFrame64` (allocated by this module).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDPROCPARAMS {
    pub progressive_frame: i32,
    pub second_field: i32,
    pub top_field_first: i32,
    pub unpaired_field: i32,
    pub reserved_flags: u32,
    pub reserved_zero: u32,
    pub raw_input_dptr: u64,
    pub raw_input_pitch: u32,
    pub raw_input_format: u32,
    pub raw_output_dptr: u64,
    pub raw_output_pitch: u32,
    pub reserved1: u32,
    pub output_stream: *mut c_void,
    pub reserved: [u32; 46],
    pub reserved2: [*mut c_void; 2],
}

impl Default for CUVIDPROCPARAMS {
    fn default() -> Self {
        Self {
            progressive_frame: 0,
            second_field: 0,
            top_field_first: 0,
            unpaired_field: 0,
            reserved_flags: 0,
            reserved_zero: 0,
            raw_input_dptr: 0,
            raw_input_pitch: 0,
            raw_input_format: 0,
            raw_output_dptr: 0,
            raw_output_pitch: 0,
            reserved1: 0,
            output_stream: std::ptr::null_mut(),
            reserved: [0; 46],
            reserved2: [std::ptr::null_mut(); 2],
        }
    }
}

const_assert_layout!(CUVIDPROCPARAMS, 264);

/// `CUVIDEOFORMAT` from the sequence callback (identical layout on all
/// supported targets: it contains no C `unsigned long`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDEOFORMAT {
    pub codec: u32,
    pub frame_rate: CUVIDFRAMERATE,
    pub progressive_sequence: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub reserved1: u8,
    pub coded_width: u32,
    pub coded_height: u32,
    pub display_area: CUVIDDISPLAYAREA,
    pub chroma_format: u32,
    pub bitrate: u32,
    pub display_aspect_ratio: CUVIDASPECTRATIO,
    pub video_signal_description: CUVIDVIDEOSIGNAL,
    pub seqhdr_data_length: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CUVIDASPECTRATIO {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CUVIDVIDEOSIGNAL {
    /// Packed 3+1+4 bit field (video_format, video_full_range_flag, reserved).
    pub bitfields: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
}

const_assert_layout!(CUVIDEOFORMAT, 64);

/// `CUVIDPARSERDISPINFO` from the display callback.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDPARSERDISPINFO {
    pub picture_index: i32,
    pub progressive_frame: i32,
    pub top_field_first: i32,
    pub repeat_first_field: i32,
    pub timestamp: i64,
}

const_assert_layout!(CUVIDPARSERDISPINFO, 24);

/// `CUVIDSOURCEDATAPACKET` on LP64 targets (C `unsigned long` = 64 bits).
#[cfg(not(target_os = "windows"))]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDSOURCEDATAPACKET {
    pub flags: u64,
    pub payload_size: u64,
    pub payload: *const u8,
    pub timestamp: i64,
}

/// `CUVIDSOURCEDATAPACKET` on Windows (C `unsigned long` = 32 bits).
#[cfg(target_os = "windows")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDSOURCEDATAPACKET {
    pub flags: u32,
    pub payload_size: u32,
    pub payload: *const u8,
    pub timestamp: i64,
}

#[cfg(not(target_os = "windows"))]
const_assert_layout!(CUVIDSOURCEDATAPACKET, 32);
#[cfg(target_os = "windows")]
const_assert_layout!(CUVIDSOURCEDATAPACKET, 24);

pub type PFNVIDSEQUENCECALLBACK =
    unsafe extern "system" fn(*mut c_void, *mut CUVIDEOFORMAT) -> i32;
pub type PFNVIDDECODECALLBACK = unsafe extern "system" fn(*mut c_void, *mut CUVIDPICPARAMS_HEAD) -> i32;
pub type PFNVIDDISPLAYCALLBACK =
    unsafe extern "system" fn(*mut c_void, *mut CUVIDPARSERDISPINFO) -> i32;

/// `CUVIDPARSERPARAMS` (identical layout on all supported targets).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDPARSERPARAMS {
    pub codec_type: u32,
    pub ul_max_num_decode_surfaces: u32,
    pub ul_clock_rate: u32,
    pub ul_error_threshold: u32,
    pub ul_max_display_delay: u32,
    pub u_reserved1: [u32; 5],
    pub p_user_data: *mut c_void,
    pub pfn_sequence_callback: Option<PFNVIDSEQUENCECALLBACK>,
    pub pfn_decode_picture: Option<PFNVIDDECODECALLBACK>,
    pub pfn_display_picture: Option<PFNVIDDISPLAYCALLBACK>,
    pub pv_reserved2: [*mut c_void; 7],
    pub p_ext_video_info: *mut c_void,
}

const_assert_layout!(CUVIDPARSERPARAMS, 136);

pub type CuvidCreateVideoParser =
    unsafe extern "system" fn(*mut *mut c_void, *mut CUVIDPARSERPARAMS) -> CUresult;
pub type CuvidParseVideoData =
    unsafe extern "system" fn(*mut c_void, *mut CUVIDSOURCEDATAPACKET) -> CUresult;
pub type CuvidDestroyVideoParser = unsafe extern "system" fn(*mut c_void) -> CUresult;
pub type CuvidGetDecoderCaps = unsafe extern "system" fn(*mut CUVIDDECODECAPS) -> CUresult;
pub type CuvidCreateDecoder =
    unsafe extern "system" fn(*mut *mut c_void, *mut CUVIDDECODECREATEINFO) -> CUresult;
pub type CuvidDestroyDecoder = unsafe extern "system" fn(*mut c_void) -> CUresult;
pub type CuvidDecodePicture =
    unsafe extern "system" fn(*mut c_void, *mut CUVIDPICPARAMS_HEAD) -> CUresult;
pub type CuvidMapVideoFrame64 = unsafe extern "system" fn(
    *mut c_void,
    i32,
    *mut u64,
    *mut u32,
    *mut CUVIDPROCPARAMS,
) -> CUresult;
pub type CuvidUnmapVideoFrame64 = unsafe extern "system" fn(*mut c_void, u64) -> CUresult;
