//! H.264 NVDEC decode sessions over the dynamically loaded Video Decoder API.
//!
//! A [`DecoderSession`] mirrors the SDK `NvDecoder` flow: a video parser parses
//! the Annex-B bitstream and invokes callbacks that create the decoder on the
//! first sequence header, submit pictures to `cuvidDecodePicture`, and queue
//! display-ready frames. Mapped NV12 frames are copied to host memory, so no
//! CUDA allocation is owned by this module. Everything fails closed: any
//! callback or driver failure is recorded and surfaced by the next session
//! method call.

mod sys;

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;

use libloading::Library;

use crate::cuda::CudaDriver;
use crate::error::{Error, Result};
use sys::*;

/// Capabilities probed from an NVDEC H.264 + NV12 device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecCapabilities {
    pub max_width: u32,
    pub max_height: u32,
    pub max_mb_count: u32,
}

/// One decoded frame: packed NV12 (`[H * 3 / 2, W]`, BT.601/709 per stream).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvdecOutput {
    pub nv12: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Presentation timestamp in microseconds (from the fed packet timestamp).
    pub timestamp_us: u64,
    pub keyframe: bool,
}

/// Dynamically loaded NVDEC and CUDA driver entry points.
pub struct NvdecLibrary {
    _lib: Library,
    cuda: CudaDriver,
    get_decoder_caps: CuvidGetDecoderCaps,
    create_decoder: CuvidCreateDecoder,
    decode_picture: CuvidDecodePicture,
    destroy_decoder: CuvidDestroyDecoder,
    map_frame: CuvidMapVideoFrame64,
    unmap_frame: CuvidUnmapVideoFrame64,
    create_parser: CuvidCreateVideoParser,
    parse_data: CuvidParseVideoData,
    destroy_parser: CuvidDestroyVideoParser,
}

// SAFETY: Loaded driver function pointers are process-global and thread-safe.
unsafe impl Send for NvdecLibrary {}
unsafe impl Sync for NvdecLibrary {}

impl NvdecLibrary {
    /// Dynamically load `libnvidia-decode` and `libcuda` and resolve the
    /// decoder/parser entry points.
    pub fn load() -> Result<Self> {
        let cuda = CudaDriver::load()?;

        // Desktop driver branches install `libnvidia-decode.so.1`; data-center
        // branches install the same ABI as `libnvcuvid.so.1`. The Windows decode
        // DLL carries no `64` suffix, unlike `nvEncodeAPI64.dll`.
        #[cfg(not(target_os = "windows"))]
        let lib = unsafe { Library::new("libnvidia-decode.so.1") }
            .or_else(|_| unsafe { Library::new("libnvcuvid.so.1") });
        #[cfg(target_os = "windows")]
        let lib = unsafe { Library::new("nvcuvid.dll") }
            .or_else(|_| unsafe { Library::new("nvcuvid64.dll") });
        let lib = lib.map_err(|e| {
            Error::NvdecUnavailable(format!(
                "failed to load libnvidia-decode.so.1 / libnvcuvid.so.1 (ensure an NVDEC-capable GPU and, in containers, NVIDIA 'video' capability): {e}"
            ))
        })?;

        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                let sym = unsafe { lib.get::<$ty>(concat!($name, "\0").as_bytes()) }.map_err(|e| {
                    Error::NvdecUnavailable(format!("NVDEC driver missing symbol {}: {e}", $name))
                })?;
                *sym
            }};
        }

        Ok(Self {
            cuda,
            get_decoder_caps: load_sym!("cuvidGetDecoderCaps", CuvidGetDecoderCaps),
            create_decoder: load_sym!("cuvidCreateDecoder", CuvidCreateDecoder),
            decode_picture: load_sym!("cuvidDecodePicture", CuvidDecodePicture),
            destroy_decoder: load_sym!("cuvidDestroyDecoder", CuvidDestroyDecoder),
            map_frame: load_sym!("cuvidMapVideoFrame64", CuvidMapVideoFrame64),
            unmap_frame: load_sym!("cuvidUnmapVideoFrame64", CuvidUnmapVideoFrame64),
            create_parser: load_sym!("cuvidCreateVideoParser", CuvidCreateVideoParser),
            parse_data: load_sym!("cuvidParseVideoData", CuvidParseVideoData),
            destroy_parser: load_sym!("cuvidDestroyVideoParser", CuvidDestroyVideoParser),
            _lib: lib,
        })
    }

    /// Runs the discarded first-call 2D-copy warm-up on `context`.
    ///
    /// The first `cuMemcpy2DAsync_v2` call in a process has been observed to
    /// fail with CUDA_ERROR_INVALID_VALUE on some driver branches; callers
    /// invoke this once at library load. Remove when the first call succeeds
    /// (criterion: decode works without the warm-up).
    ///
    /// # Safety
    ///
    /// `context` must be a valid CUDA context handle.
    pub unsafe fn warm_up(&self, context: *mut c_void) -> crate::Result<()> {
        let _guard = unsafe { self.cuda.push_context(context)? };
        self.cuda.warm_up_copy2d().map_err(|rc| {
            crate::Error::NvdecUnavailable(format!("warm-up 2D copy failed: CUresult {rc}"))
        })
    }

    /// Probe H.264 4:2:0 8-bit decode support for extents up to `width`x`height`.
    ///
    /// # Safety
    /// `context` must be a valid live CUDA context for the calling rank.
    pub unsafe fn probe_h264(
        &self,
        context: *mut c_void,
        width: u32,
        height: u32,
    ) -> Result<NvdecCapabilities> {
        let _guard = unsafe { self.cuda.push_context(context)? };
        let mut caps = CUVIDDECODECAPS {
            eCodecType: CUDA_VIDEO_CODEC_H264,
            eChromaFormat: CUDA_VIDEO_CHROMA_FORMAT_420,
            nBitDepthMinus8: 0,
            ..Default::default()
        };
        let rc = unsafe { (self.get_decoder_caps)(&mut caps) };
        if rc != CUDA_SUCCESS {
            return Err(Error::NvdecUnavailable(format!(
                "cuvidGetDecoderCaps failed with CUresult {rc}"
            )));
        }
        if caps.bIsSupported == 0 {
            return Err(Error::NvdecUnavailable(
                "H.264 4:2:0 8-bit decode is not supported by this device".to_owned(),
            ));
        }
        if u64::from(width) * u64::from(height) / 256 > u64::from(caps.nMaxMBCount)
            || width > caps.nMaxWidth
            || height > caps.nMaxHeight
        {
            return Err(Error::NvdecUnavailable(format!(
                "{}x{} exceeds device decode caps ({}x{}, {} MBs)",
                width, height, caps.nMaxWidth, caps.nMaxHeight, caps.nMaxMBCount
            )));
        }
        Ok(NvdecCapabilities {
            max_width: caps.nMaxWidth,
            max_height: caps.nMaxHeight,
            max_mb_count: caps.nMaxMBCount,
        })
    }
}

struct SessionState {
    library: *const NvdecLibrary,
    context: *mut c_void,
    /// Display dimensions: the `display_area` crop when the stream signals one,
    /// otherwise the coded dimensions.
    width: u32,
    height: u32,
    /// Macroblock-aligned decode surface height; the chroma plane of a mapped
    /// NV12 frame starts at `pitch * surface_height`.
    surface_height: u32,
    decoder: *mut c_void,
    keyframes: BTreeMap<i32, bool>,
    display_queue: VecDeque<CUVIDPARSERDISPINFO>,
    failure: Option<String>,
}

impl SessionState {
    fn fail(&mut self, message: String) {
        if self.failure.is_none() {
            self.failure = Some(message);
        }
    }
}

// SAFETY: the state owns no Rust references; it is only accessed from the
// session (single-threaded) and from synchronous parser callbacks on the
// same thread.
unsafe impl Send for SessionState {}

/// A decode session for one H.264 clip on one CUDA context.
///
/// Feed Annex-B access units (as produced by `isom::demux`) with per-frame
/// timestamps, then drain decoded NV12 frames with [`DecoderSession::recv`].
pub struct DecoderSession<'a> {
    library: &'a NvdecLibrary,
    parser: *mut c_void,
    state: *mut SessionState,
}

impl<'a> DecoderSession<'a> {
    /// Create the parser. The decoder is created on the first sequence header.
    pub fn new(
        library: &'a NvdecLibrary,
        context: *mut c_void,
        clock_rate_hz: u32,
    ) -> Result<Self> {
        let state = Box::new(SessionState {
            library,
            context,
            width: 0,
            height: 0,
            surface_height: 0,
            decoder: std::ptr::null_mut(),
            keyframes: BTreeMap::new(),
            display_queue: VecDeque::new(),
            failure: None,
        });
        let state_ptr = Box::into_raw(state);
        let mut params = CUVIDPARSERPARAMS {
            codec_type: CUDA_VIDEO_CODEC_H264,
            ul_max_num_decode_surfaces: 20,
            ul_clock_rate: clock_rate_hz.max(1),
            ul_error_threshold: 0,
            ul_max_display_delay: 2,
            u_reserved1: [0; 5],
            // One derivation of the allocation address: the callbacks receive
            // exactly the pointer this struct is created from.
            p_user_data: state_ptr as *mut c_void,
            pfn_sequence_callback: Some(sequence_callback),
            pfn_decode_picture: Some(decode_callback),
            pfn_display_picture: Some(display_callback),
            pv_reserved2: [std::ptr::null_mut(); 7],
            p_ext_video_info: std::ptr::null_mut(),
        };
        let mut parser: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (library.create_parser)(&mut parser, &mut params) };
        if rc != CUDA_SUCCESS || parser.is_null() {
            return Err(Error::NvdecUnavailable(format!(
                "cuvidCreateVideoParser failed with CUresult {rc}"
            )));
        }
        Ok(Self {
            library,
            parser,
            state: state_ptr,
        })
    }

    /// Feed one Annex-B access unit with an optional microsecond timestamp.
    pub fn feed(&mut self, annexb: &[u8], timestamp_us: Option<u64>) -> Result<()> {
        self.take_failure()?;
        let mut packet = CUVIDSOURCEDATAPACKET {
            flags: if timestamp_us.is_some() {
                CUVID_PKT_TIMESTAMP
            } else {
                0
            },
            payload_size: annexb.len() as _,
            payload: annexb.as_ptr(),
            timestamp: timestamp_us.unwrap_or(0) as _,
        };
        self.parse_packet(&mut packet)
    }

    /// Signal end of stream so queued pictures flush through the parser.
    pub fn finish(&mut self) -> Result<()> {
        self.take_failure()?;
        let mut packet = CUVIDSOURCEDATAPACKET {
            flags: CUVID_PKT_ENDOFSTREAM,
            payload_size: 0,
            payload: std::ptr::null(),
            timestamp: 0,
        };
        self.parse_packet(&mut packet)
    }

    /// Pop the next decoded frame in display order, or `None` while the
    /// pipeline is still draining.
    pub fn recv(&mut self) -> Result<Option<NvdecOutput>> {
        self.take_failure()?;
        let state = unsafe { &mut *self.state };
        let Some(disp) = state.display_queue.pop_front() else {
            return Ok(None);
        };
        let (width, height) = (state.width, state.height);
        if width == 0 || height == 0 {
            return Err(Error::NvdecUnavailable(
                "display callback arrived before a sequence header".to_owned(),
            ));
        }
        let surface_height = state.surface_height;
        let keyframe = state.keyframes.remove(&disp.picture_index).unwrap_or(false);
        let _guard = unsafe { self.library.cuda.push_context(state.context)? };
        let mut device_ptr = 0u64;
        let mut pitch = 0u32;
        let mut proc_params = CUVIDPROCPARAMS {
            progressive_frame: disp.progressive_frame,
            top_field_first: disp.top_field_first,
            ..Default::default()
        };
        let rc = unsafe {
            (self.library.map_frame)(
                state.decoder,
                disp.picture_index,
                &mut device_ptr,
                &mut pitch,
                &mut proc_params,
            )
        };
        if rc != CUDA_SUCCESS {
            state.fail(format!(
                "cuvidMapVideoFrame64 failed with CUresult {rc}"
            ));
            return Err(Error::NvdecUnavailable(format!(
                "cuvidMapVideoFrame64 failed with CUresult {rc}"
            )));
        }
        let width_bytes = width as usize;
        // NV12 chroma is ceil(H/2) rows; the decode surface is
        // macroblock-aligned, so the extra row of an odd display height is
        // always resident. (hyperflare rejects odd dimensions outright.)
        let chroma_rows = (height as usize).div_ceil(2);
        let mut nv12 = vec![0u8; width_bytes * (height as usize + chroma_rows)];
        let copied = unsafe {
            self.library.cuda.memcpy_2d_d2h_sync(
                device_ptr,
                pitch as usize,
                width_bytes,
                height as usize,
                &mut nv12[..width_bytes * height as usize],
            )
        };
        let chroma_copied = if copied.is_ok() {
            unsafe {
                self.library.cuda.memcpy_2d_d2h_sync(
                    device_ptr + (pitch as u64) * u64::from(surface_height),
                    pitch as usize,
                    width_bytes,
                    chroma_rows,
                    &mut nv12[width_bytes * height as usize..],
                )
            }
        } else {
            copied
        };
        let unmap_rc =
            unsafe { (self.library.unmap_frame)(state.decoder, device_ptr) };
        if let Err(code) = chroma_copied {
            state.fail(format!("NV12 D2H copy failed with CUresult {code}"));
            return Err(Error::NvdecUnavailable(format!(
                "NV12 D2H copy failed with CUresult {code}"
            )));
        }
        if unmap_rc != CUDA_SUCCESS {
            state.fail(format!(
                "cuvidUnmapVideoFrame64 failed with CUresult {unmap_rc}"
            ));
            return Err(Error::NvdecUnavailable(format!(
                "cuvidUnmapVideoFrame64 failed with CUresult {unmap_rc}"
            )));
        }
        Ok(Some(NvdecOutput {
            nv12,
            width,
            height,
            timestamp_us: disp.timestamp as u64,
            keyframe,
        }))
    }

    fn parse_packet(&mut self, packet: &mut CUVIDSOURCEDATAPACKET) -> Result<()> {
        // Deref the state through a raw pointer and drop the borrow before the
        // parser call: the parser callbacks take their own `&mut` to the same
        // session state, so holding the borrow across the call would alias.
        let context = unsafe { (*self.state).context };
        let _guard = unsafe { self.library.cuda.push_context(context)? };
        let rc = unsafe { (self.library.parse_data)(self.parser, packet) };
        if rc != CUDA_SUCCESS {
            unsafe { (*self.state).fail(format!("cuvidParseVideoData failed with CUresult {rc}")) };
            return Err(Error::NvdecUnavailable(format!(
                "cuvidParseVideoData failed with CUresult {rc}"
            )));
        }
        self.take_failure()
    }

    fn take_failure(&mut self) -> Result<()> {
        let state = unsafe { &mut *self.state };
        match state.failure.take() {
            Some(message) => Err(Error::NvdecUnavailable(format!(
                "NVDEC session failed: {message}"
            ))),
            None => Ok(()),
        }
    }
}

impl Drop for DecoderSession<'_> {
    fn drop(&mut self) {
        let state = unsafe { &mut *self.state };
        // Hold the context current across the destroys: dropping the guard at
        // the end of a statement would tear the parsers down contextless.
        let guard = unsafe { self.library.cuda.push_context(state.context) };
        if !self.parser.is_null() {
            unsafe { (self.library.destroy_parser)(self.parser) };
        }
        if !state.decoder.is_null() {
            unsafe { (self.library.destroy_decoder)(state.decoder) };
        }
        drop(guard);
        unsafe { drop(Box::from_raw(self.state)) };
    }
}

unsafe extern "system" fn sequence_callback(user_data: *mut c_void, format: *mut CUVIDEOFORMAT) -> i32 {
    let state = unsafe { &mut *(user_data as *mut SessionState) };
    let library = unsafe { &*state.library };
    let format = unsafe { &*format };
    if format.codec != CUDA_VIDEO_CODEC_H264
        || format.chroma_format != CUDA_VIDEO_CHROMA_FORMAT_420
        || format.bit_depth_luma_minus8 != 0
    {
        state.fail("parser reported a non-H.264 4:2:0 8-bit stream".to_owned());
        return 0;
    }
    if !state.decoder.is_null() {
        // Resolution changes are out of scope for single-clip sessions.
        if format.coded_width != state.width || format.coded_height != state.height {
            state.fail("mid-stream format change".to_owned());
            return 0;
        }
        return 1;
    }
    let width = u64::from(format.coded_width);
    let height = u64::from(format.coded_height);
    let create = CUVIDDECODECREATEINFO {
        ulWidth: width,
        ulHeight: height,
        ulNumDecodeSurfaces: 20,
        CodecType: format.codec,
        ChromaFormat: format.chroma_format,
        ulCreationFlags: CUDA_VIDEO_CREATE_DEFAULT as _,
        bitDepthMinus8: u64::from(format.bit_depth_luma_minus8),
        ulIntraDecodeOnly: 0,
        ulMaxWidth: width,
        ulMaxHeight: height,
        Reserved1: 0,
        display_area: CUVIDDISPLAYAREA_I16 {
            left: format.display_area.left as i16,
            top: format.display_area.top as i16,
            right: format.display_area.right as i16,
            bottom: format.display_area.bottom as i16,
        },
        OutputFormat: CUDA_VIDEO_SURFACE_FORMAT_NV12,
        DeinterlaceMode: 0,
        ulTargetWidth: width,
        ulTargetHeight: height,
        ulNumOutputSurfaces: 2,
        vidLock: std::ptr::null_mut(),
        target_rect: CUVIDDISPLAYAREA_I16 {
            left: 0,
            top: 0,
            right: format.coded_width as i16,
            bottom: format.coded_height as i16,
        },
        Reserved2: Default::default(),
    };
    let _guard = match unsafe { library.cuda.push_context(state.context) } {
        Ok(guard) => guard,
        Err(error) => {
            state.fail(error.to_string());
            return 0;
        }
    };
    let mut decoder: *mut c_void = std::ptr::null_mut();
    let mut create = create;
    let rc = unsafe { (library.create_decoder)(&mut decoder, &mut create) };
    if rc != CUDA_SUCCESS || decoder.is_null() {
        state.fail(format!("cuvidCreateDecoder failed with CUresult {rc}"));
        return 0;
    }
    state.decoder = decoder;
    state.surface_height = format.coded_height;
    let (left, top, right, bottom) = (
        format.display_area.left,
        format.display_area.top,
        format.display_area.right,
        format.display_area.bottom,
    );
    if right > left && bottom > top {
        state.width = (right - left) as u32;
        state.height = (bottom - top) as u32;
    } else {
        state.width = format.coded_width;
        state.height = format.coded_height;
    }
    1
}

unsafe extern "system" fn decode_callback(user_data: *mut c_void, pic_params: *mut CUVIDPICPARAMS_HEAD) -> i32 {
    let state = unsafe { &mut *(user_data as *mut SessionState) };
    let library = unsafe { &*state.library };
    let params = unsafe { &*pic_params };
    if state.decoder.is_null() {
        state.fail("picture callback before sequence callback".to_owned());
        return 0;
    }
    state
        .keyframes
        .insert(params.curr_pic_idx, params.intra_pic_flag != 0);
    // The decode surface is macroblock-aligned; the chroma plane of a mapped
    // NV12 frame sits after the aligned luma plane, not after the display rows.
    state.surface_height = (params.frame_height_in_mbs.max(0) as u32) * 16;
    let _guard = match unsafe { library.cuda.push_context(state.context) } {
        Ok(guard) => guard,
        Err(error) => {
            state.fail(error.to_string());
            return 0;
        }
    };
    let rc = unsafe { (library.decode_picture)(state.decoder, pic_params) };
    if rc != CUDA_SUCCESS {
        state.fail(format!("cuvidDecodePicture failed with CUresult {rc}"));
        return 0;
    }
    1
}

unsafe extern "system" fn display_callback(user_data: *mut c_void, disp: *mut CUVIDPARSERDISPINFO) -> i32 {
    let state = unsafe { &mut *(user_data as *mut SessionState) };
    state.display_queue.push_back(unsafe { *disp });
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_fails_closed_without_the_driver_library() {
        match NvdecLibrary::load() {
            // Host with NVDEC: nothing to assert beyond a clean load.
            Ok(_library) => {}
            Err(Error::NvdecUnavailable(message)) => {
                assert!(
                    message.contains("failed to load libnvidia-decode")
                        || message.contains("failed to load nvcuvid64.dll")
                        || message.contains("failed to load CUDA driver"),
                    "unexpected load failure message: {message}"
                );
            }
            Err(error) => panic!("unexpected error kind: {error}"),
        }
    }
}
