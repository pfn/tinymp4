use crate::annexb;
mod cuda;
mod sys;

use std::ffi::c_void;

use libloading::Library;

use crate::error::{Error, Result};
use crate::mux::{EncodedH264Clip, EncodedVideoFrame};
use cuda::CudaDriver;
use sys::*;

/// Capabilities probed from an NVENC H.264 + NV12 device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvencCapabilities {
    pub driver_major: u32,
    pub driver_minor: u32,
    pub min_width: u32,
    pub min_height: u32,
    pub max_width: u32,
    pub max_height: u32,
}

/// Device-resident contiguous NV12 video clip (`[T, H * 3 / 2, W]`, `uint8`, BT.709 limited).
#[derive(Clone, Copy, Debug)]
pub struct Nv12ClipInput {
    pub device_ptr: u64,
    pub width: u32,
    pub height: u32,
    pub frame_count: usize,
    pub fps: u32,
}

/// Configuration for H.264 4:2:0 IPPP encoding via NVENC.
#[derive(Clone, Copy, Debug)]
pub struct H264EncodeConfig {
    /// Constant-quality target in VBR CQ mode (`1..=51`; lower is higher quality).
    pub target_quality: u8,
    /// IDR keyframe interval in frames (`0` defaults to `2 * fps`).
    pub gop_length: u32,
}

impl Default for H264EncodeConfig {
    fn default() -> Self {
        Self {
            target_quality: 21,
            gop_length: 0,
        }
    }
}

/// Dynamically loaded NVENC and CUDA driver entry points.
pub struct NvencLibrary {
    _nvenc_lib: Library,
    cuda: CudaDriver,
    fns: NV_ENCODE_API_FUNCTION_LIST,
    driver_major: u32,
    driver_minor: u32,
}

// SAFETY: Loaded driver function tables are process-global and thread-safe.
unsafe impl Send for NvencLibrary {}
unsafe impl Sync for NvencLibrary {}

impl NvencLibrary {
    /// Dynamically load `libnvidia-encode` and `libcuda` and verify the driver supports
    /// at least NVENC API 12.0.
    pub fn load() -> Result<Self> {
        let cuda = CudaDriver::load()?;

        #[cfg(target_os = "windows")]
        let lib_name = "nvEncodeAPI64.dll";
        #[cfg(not(target_os = "windows"))]
        let lib_name = "libnvidia-encode.so.1";

        let nvenc_lib = unsafe { Library::new(lib_name) }.map_err(|e| {
            Error::NvencUnavailable(format!(
                "failed to load {lib_name} (ensure an NVENC-capable GPU and, in containers, NVIDIA 'video' capability): {e}"
            ))
        })?;

        let get_max_ver = unsafe {
            nvenc_lib
                .get::<NvEncodeAPIGetMaxSupportedVersion>(b"NvEncodeAPIGetMaxSupportedVersion\0")
        }
        .map_err(|e| {
            Error::NvencUnavailable(format!(
                "missing NvEncodeAPIGetMaxSupportedVersion in {lib_name}: {e}"
            ))
        })?;

        let mut max_ver = 0u32;
        let status = unsafe { get_max_ver(&mut max_ver) };
        if status != NV_ENC_SUCCESS {
            return Err(Error::NvencUnavailable(format!(
                "NvEncodeAPIGetMaxSupportedVersion failed: {}",
                status_name(status)
            )));
        }
        let driver_major = max_ver >> 4;
        let driver_minor = max_ver & 0xF;
        if (driver_major, driver_minor) < (NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION) {
            return Err(Error::NvencUnavailable(format!(
                "host NVENC driver API {driver_major}.{driver_minor} is older than required {NVENCAPI_MAJOR_VERSION}.{NVENCAPI_MINOR_VERSION}"
            )));
        }

        let create_instance = unsafe {
            nvenc_lib.get::<NvEncodeAPICreateInstance>(b"NvEncodeAPICreateInstance\0")
        }
        .map_err(|e| {
            Error::NvencUnavailable(format!(
                "missing NvEncodeAPICreateInstance in {lib_name}: {e}"
            ))
        })?;

        let mut fns = NV_ENCODE_API_FUNCTION_LIST {
            version: NV_ENCODE_API_FUNCTION_LIST_VER,
            ..Default::default()
        };
        let status = unsafe { create_instance(&mut fns) };
        if status != NV_ENC_SUCCESS {
            return Err(Error::NvencUnavailable(format!(
                "NvEncodeAPICreateInstance failed: {}",
                status_name(status)
            )));
        }

        Ok(Self {
            _nvenc_lib: nvenc_lib,
            cuda,
            fns,
            driver_major,
            driver_minor,
        })
    }

    /// Open a temporary probe session on `cuda_ctx`, verify H.264 + NV12 support and
    /// dimension limits, and immediately close the session.
    ///
    /// # Safety
    /// `cuda_ctx` must be a valid, live `CUcontext`.
    pub unsafe fn probe_h264_nv12(
        &self,
        cuda_ctx: *mut c_void,
        max_width: u32,
        max_height: u32,
    ) -> Result<NvencCapabilities> {
        let _ctx_guard = unsafe { self.cuda.push_context(cuda_ctx)? };
        let encoder = unsafe { self.open_session(cuda_ctx)? };
        let probe = unsafe { self.query_h264_nv12_caps(encoder) };
        unsafe {
            let _ = self.destroy_session(encoder);
        }
        let caps = probe?;
        if max_width > caps.max_width || max_height > caps.max_height {
            return Err(Error::NvencUnavailable(format!(
                "requested {max_width}x{max_height} exceeds NVENC H.264 maximum {}x{}",
                caps.max_width, caps.max_height
            )));
        }
        Ok(caps)
    }

    /// Encode a complete device-resident NV12 clip into 4-byte length-prefixed AVCC H.264
    /// frames using a fresh per-clip NVENC session and 2-slot ping-pong staging.
    ///
    /// # Safety
    /// - `cuda_ctx` must be a valid `CUcontext` owning `input.device_ptr` and `cuda_stream`.
    /// - `cuda_stream` must be a valid `CUstream` (or null for the default stream).
    /// - `input.device_ptr` must remain valid and unmodified for the duration of this call
    ///   and hold at least `frame_count * height * 3 / 2 * width` contiguous bytes.
    pub unsafe fn encode_nv12_clip(
        &self,
        cuda_ctx: *mut c_void,
        cuda_stream: *mut c_void,
        input: &Nv12ClipInput,
        config: &H264EncodeConfig,
    ) -> Result<EncodedH264Clip> {
        validate_clip_input(input, config)?;
        let _ctx_guard = unsafe { self.cuda.push_context(cuda_ctx)? };

        let encoder = unsafe { self.open_session(cuda_ctx)? };
        let mut session = ClipSession::new(self, encoder, cuda_stream);
        let result = unsafe { session.encode(input, config) };
        let drain_result = unsafe { session.finish() };

        match (result, drain_result) {
            (Ok(clip), Ok(())) => Ok(clip),
            (Err(err), Ok(())) => Err(err),
            (Ok(_), Err(drain_msg)) => Err(Error::NvencEncode {
                drained: false,
                message: drain_msg,
            }),
            (Err(err), Err(drain_msg)) => Err(Error::NvencEncode {
                drained: false,
                message: format!("{err}; stream drain failed: {drain_msg}"),
            }),
        }
    }

    unsafe fn open_session(&self, cuda_ctx: *mut c_void) -> Result<*mut c_void> {
        let open_fn = self
            .fns
            .nv_enc_open_encode_session_ex
            .ok_or_else(|| Error::NvencUnavailable("missing nvEncOpenEncodeSessionEx".to_owned()))?;

        let mut params = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
            version: NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER,
            device_type: NV_ENC_DEVICE_TYPE_CUDA,
            device: cuda_ctx,
            api_version: NVENCAPI_VERSION,
            ..Default::default()
        };
        let mut encoder: *mut c_void = std::ptr::null_mut();
        let status = unsafe { open_fn(&mut params, &mut encoder) };
        if status != NV_ENC_SUCCESS || encoder.is_null() {
            return Err(Error::NvencSessionOpen(format!(
                "nvEncOpenEncodeSessionEx failed: {}",
                status_name(status)
            )));
        }
        Ok(encoder)
    }

    unsafe fn destroy_session(&self, encoder: *mut c_void) -> NVENCSTATUS {
        if let Some(destroy_fn) = self.fns.nv_enc_destroy_encoder {
            unsafe { destroy_fn(encoder) }
        } else {
            NV_ENC_SUCCESS
        }
    }

    unsafe fn query_h264_nv12_caps(&self, encoder: *mut c_void) -> Result<NvencCapabilities> {
        let get_guid_count = self
            .fns
            .nv_enc_get_encode_guid_count
            .ok_or_else(|| Error::NvencUnavailable("missing nvEncGetEncodeGUIDCount".to_owned()))?;
        let get_guids = self
            .fns
            .nv_enc_get_encode_guids
            .ok_or_else(|| Error::NvencUnavailable("missing nvEncGetEncodeGUIDs".to_owned()))?;

        let mut guid_count = 0u32;
        check_avail("nvEncGetEncodeGUIDCount", unsafe {
            get_guid_count(encoder, &mut guid_count)
        })?;
        let mut guids = vec![GUID::default(); guid_count as usize];
        let mut returned = 0u32;
        check_avail("nvEncGetEncodeGUIDs", unsafe {
            get_guids(encoder, guids.as_mut_ptr(), guid_count, &mut returned)
        })?;
        if !guids[..returned as usize].contains(&NV_ENC_CODEC_H264_GUID) {
            return Err(Error::NvencUnavailable(
                "NVENC device does not advertise H.264 encoding".to_owned(),
            ));
        }

        let get_fmt_count = self
            .fns
            .nv_enc_get_input_format_count
            .ok_or_else(|| Error::NvencUnavailable("missing nvEncGetInputFormatCount".to_owned()))?;
        let get_fmts = self
            .fns
            .nv_enc_get_input_formats
            .ok_or_else(|| Error::NvencUnavailable("missing nvEncGetInputFormats".to_owned()))?;

        let mut fmt_count = 0u32;
        check_avail("nvEncGetInputFormatCount", unsafe {
            get_fmt_count(encoder, NV_ENC_CODEC_H264_GUID, &mut fmt_count)
        })?;
        let mut fmts = vec![0u32; fmt_count as usize];
        let mut fmt_returned = 0u32;
        check_avail("nvEncGetInputFormats", unsafe {
            get_fmts(
                encoder,
                NV_ENC_CODEC_H264_GUID,
                fmts.as_mut_ptr(),
                fmt_count,
                &mut fmt_returned,
            )
        })?;
        if !fmts[..fmt_returned as usize].contains(&NV_ENC_BUFFER_FORMAT_NV12) {
            return Err(Error::NvencUnavailable(
                "NVENC H.264 encoder does not advertise NV12 input format".to_owned(),
            ));
        }

        let get_caps = self
            .fns
            .nv_enc_get_encode_caps
            .ok_or_else(|| Error::NvencUnavailable("missing nvEncGetEncodeCaps".to_owned()))?;

        let query_cap = |cap: u32| -> Result<u32> {
            let mut param = NV_ENC_CAPS_PARAM {
                version: NV_ENC_CAPS_PARAM_VER,
                caps_to_query: cap,
                ..Default::default()
            };
            let mut val = 0i32;
            check_avail("nvEncGetEncodeCaps", unsafe {
                get_caps(encoder, NV_ENC_CODEC_H264_GUID, &mut param, &mut val)
            })?;
            Ok(val.max(0) as u32)
        };

        Ok(NvencCapabilities {
            driver_major: self.driver_major,
            driver_minor: self.driver_minor,
            min_width: query_cap(NV_ENC_CAPS_WIDTH_MIN)?,
            min_height: query_cap(NV_ENC_CAPS_HEIGHT_MIN)?,
            max_width: query_cap(NV_ENC_CAPS_WIDTH_MAX)?,
            max_height: query_cap(NV_ENC_CAPS_HEIGHT_MAX)?,
        })
    }
}

fn check_avail(op: &str, status: NVENCSTATUS) -> Result<()> {
    if status == NV_ENC_SUCCESS {
        Ok(())
    } else {
        Err(Error::NvencUnavailable(format!(
            "{op} failed: {}",
            status_name(status)
        )))
    }
}

fn check_encode(op: &str, status: NVENCSTATUS) -> Result<()> {
    if status == NV_ENC_SUCCESS {
        Ok(())
    } else {
        Err(Error::NvencEncode {
            drained: true,
            message: format!("{op} failed: {}", status_name(status)),
        })
    }
}

fn validate_clip_input(input: &Nv12ClipInput, config: &H264EncodeConfig) -> Result<()> {
    if input.device_ptr == 0 {
        return Err(Error::InvalidInput("input device_ptr is null".to_owned()));
    }
    if input.width == 0
        || input.height == 0
        || !input.width.is_multiple_of(2)
        || !input.height.is_multiple_of(2)
    {
        return Err(Error::InvalidInput(format!(
            "NV12 dimensions must be positive even integers, got {}x{}",
            input.width, input.height
        )));
    }
    if input.frame_count == 0 {
        return Err(Error::InvalidInput(
            "frame_count must be non-zero".to_owned(),
        ));
    }
    if input.fps == 0 {
        return Err(Error::InvalidInput("fps must be non-zero".to_owned()));
    }
    if config.target_quality == 0 || config.target_quality > 51 {
        return Err(Error::InvalidInput(format!(
            "target_quality must be in 1..=51, got {}",
            config.target_quality
        )));
    }
    Ok(())
}

struct PingPongSlot {
    device_ptr: u64,
    pitch: usize,
    registered: *mut c_void,
    mapped: *mut c_void,
    bitstream: *mut c_void,
    in_flight: bool,
}

impl Default for PingPongSlot {
    fn default() -> Self {
        Self {
            device_ptr: 0,
            pitch: 0,
            registered: std::ptr::null_mut(),
            mapped: std::ptr::null_mut(),
            bitstream: std::ptr::null_mut(),
            in_flight: false,
        }
    }
}

struct ClipSession<'a> {
    lib: &'a NvencLibrary,
    encoder: *mut c_void,
    stream: *mut c_void,
    slots: [PingPongSlot; 2],
    finished: bool,
}

impl<'a> ClipSession<'a> {
    fn new(lib: &'a NvencLibrary, encoder: *mut c_void, stream: *mut c_void) -> Self {
        Self {
            lib,
            encoder,
            stream,
            slots: [PingPongSlot::default(), PingPongSlot::default()],
            finished: false,
        }
    }

    unsafe fn encode(
        &mut self,
        input: &Nv12ClipInput,
        config: &H264EncodeConfig,
    ) -> Result<EncodedH264Clip> {
        let get_preset = self
            .lib
            .fns
            .nv_enc_get_encode_preset_config_ex
            .ok_or_else(|| Error::NvencEncode {
                drained: true,
                message: "missing nvEncGetEncodePresetConfigEx".to_owned(),
            })?;

        let mut preset_cfg = NV_ENC_PRESET_CONFIG {
            version: NV_ENC_PRESET_CONFIG_VER,
            preset_cfg: NV_ENC_CONFIG {
                version: NV_ENC_CONFIG_VER,
                ..Default::default()
            },
            ..Default::default()
        };
        check_encode("nvEncGetEncodePresetConfigEx", unsafe {
            get_preset(
                self.encoder,
                NV_ENC_CODEC_H264_GUID,
                NV_ENC_PRESET_P4_GUID,
                NV_ENC_TUNING_INFO_HIGH_QUALITY,
                &mut preset_cfg,
            )
        })?;

        let gop = if config.gop_length == 0 {
            input.fps.saturating_mul(2).max(1)
        } else {
            config.gop_length
        };

        let mut enc_cfg = preset_cfg.preset_cfg;
        enc_cfg.version = NV_ENC_CONFIG_VER;
        enc_cfg.profile_guid = NV_ENC_H264_PROFILE_HIGH_GUID;
        enc_cfg.gop_length = gop;
        enc_cfg.frame_interval_p = 1; // IPPP: no B-frames, PTS == DTS.

        // Constant-quality VBR with spatial AQ and zero lookahead.
        enc_cfg.rc_params.rate_control_mode = NV_ENC_PARAMS_RC_VBR;
        enc_cfg.rc_params.average_bit_rate = 0;
        enc_cfg.rc_params.max_bit_rate = 0;
        enc_cfg.rc_params.target_quality = config.target_quality;
        enc_cfg.rc_params.target_quality_lsb = 0;
        enc_cfg.rc_params.flags &=
            !(RC_FLAG_ENABLE_LOOKAHEAD | RC_FLAG_ENABLE_TEMPORAL_AQ | RC_FLAG_AQ_STRENGTH_MASK);
        enc_cfg.rc_params.flags |= RC_FLAG_ENABLE_AQ | (8 << RC_FLAG_AQ_STRENGTH_SHIFT);

        enc_cfg.h264_config.idr_period = gop;
        enc_cfg.h264_config.chroma_format_idc = 1; // 4:2:0.
        enc_cfg.h264_config.flags &= !H264_FLAG_REPEAT_SPSPPS;

        let vui = &mut enc_cfg.h264_config.h264_vui_parameters;
        vui.video_signal_type_present_flag = 1;
        vui.video_format = 5; // Unspecified.
        vui.video_full_range_flag = 0; // Limited (TV) range.
        vui.colour_description_present_flag = 1;
        vui.colour_primaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;
        vui.transfer_characteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
        vui.colour_matrix = NV_ENC_VUI_MATRIX_COEFFS_BT709;

        let init_fn = self
            .lib
            .fns
            .nv_enc_initialize_encoder
            .ok_or_else(|| Error::NvencEncode {
                drained: true,
                message: "missing nvEncInitializeEncoder".to_owned(),
            })?;
        let mut init_params = NV_ENC_INITIALIZE_PARAMS {
            version: NV_ENC_INITIALIZE_PARAMS_VER,
            encode_guid: NV_ENC_CODEC_H264_GUID,
            preset_guid: NV_ENC_PRESET_P4_GUID,
            encode_width: input.width,
            encode_height: input.height,
            dar_width: input.width,
            dar_height: input.height,
            frame_rate_num: input.fps,
            frame_rate_den: 1,
            enable_encode_async: 0,
            enable_ptd: 1,
            encode_config: &mut enc_cfg,
            max_encode_width: input.width,
            max_encode_height: input.height,
            tuning_info: NV_ENC_TUNING_INFO_HIGH_QUALITY,
            buffer_format: NV_ENC_BUFFER_FORMAT_NV12,
            ..Default::default()
        };
        check_encode("nvEncInitializeEncoder", unsafe {
            init_fn(self.encoder, &mut init_params)
        })?;

        if !self.stream.is_null()
            && let Some(set_streams) = self.lib.fns.nv_enc_set_io_cuda_streams
        {
            let mut in_stream = self.stream;
            let mut out_stream = self.stream;
            check_encode("nvEncSetIOCudaStreams", unsafe {
                set_streams(
                    self.encoder,
                    (&mut in_stream as *mut *mut c_void).cast(),
                    (&mut out_stream as *mut *mut c_void).cast(),
                )
            })?;
        }

        let (sps, pps) = unsafe { self.fetch_sps_pps()? };
        unsafe { self.allocate_ping_pong_slots(input.width, input.height)? };

        let width = input.width as usize;
        let height = input.height as usize;
        let uv_height = height / 2;
        let frame_nv12_rows = height + uv_height;
        let frame_bytes = (frame_nv12_rows * width) as u64;

        let mut frames = Vec::with_capacity(input.frame_count);
        for t in 0..input.frame_count {
            let slot_idx = t & 1;
            let src_y = input.device_ptr + (t as u64) * frame_bytes;
            let src_uv = src_y + (height * width) as u64;

            unsafe {
                self.submit_frame(slot_idx, t as u32, input.width, input.height, src_y, src_uv)?;
            }

            if t > 0 {
                let prev_idx = (t - 1) & 1;
                frames.push(unsafe { self.drain_slot(prev_idx)? });
            }
        }

        let last_idx = (input.frame_count - 1) & 1;
        frames.push(unsafe { self.drain_slot(last_idx)? });

        // Send EOS to flush any internal session state cleanly.
        let encode_fn = self.lib.fns.nv_enc_encode_picture.unwrap();
        let mut eos = NV_ENC_PIC_PARAMS {
            version: NV_ENC_PIC_PARAMS_VER,
            encode_pic_flags: NV_ENC_PIC_FLAG_EOS,
            ..Default::default()
        };
        let _ = unsafe { encode_fn(self.encoder, &mut eos) };

        Ok(EncodedH264Clip {
            width: input.width,
            height: input.height,
            fps: input.fps,
            sps,
            pps,
            frames,
        })
    }

    unsafe fn fetch_sps_pps(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        let get_seq = self
            .lib
            .fns
            .nv_enc_get_sequence_params
            .ok_or_else(|| Error::NvencEncode {
                drained: true,
                message: "missing nvEncGetSequenceParams".to_owned(),
            })?;
        let mut buf = [0u8; 4096];
        let mut out_size = 0u32;
        let mut payload = NV_ENC_SEQUENCE_PARAM_PAYLOAD {
            version: NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER,
            in_buffer_size: buf.len() as u32,
            spspps_buffer: buf.as_mut_ptr().cast(),
            out_spspps_payload_size: &mut out_size,
            ..Default::default()
        };
        check_encode("nvEncGetSequenceParams", unsafe {
            get_seq(self.encoder, &mut payload)
        })?;
        let n = (out_size as usize).min(buf.len());
        annexb::extract_sps_pps(&buf[..n])
    }

    unsafe fn allocate_ping_pong_slots(&mut self, width: u32, height: u32) -> Result<()> {
        let reg_fn = self
            .lib
            .fns
            .nv_enc_register_resource
            .ok_or_else(|| Error::NvencEncode {
                drained: true,
                message: "missing nvEncRegisterResource".to_owned(),
            })?;
        let create_bs = self
            .lib
            .fns
            .nv_enc_create_bitstream_buffer
            .ok_or_else(|| Error::NvencEncode {
                drained: true,
                message: "missing nvEncCreateBitstreamBuffer".to_owned(),
            })?;

        let nv12_height = (height as usize) * 3 / 2;
        for slot in &mut self.slots {
            let (ptr, pitch) = unsafe { self.lib.cuda.alloc_pitch(width as usize, nv12_height) }
                .map_err(|rc| Error::NvencEncode {
                    drained: true,
                    message: format!("cuMemAllocPitch_v2 failed with CUresult {rc}"),
                })?;
            slot.device_ptr = ptr;
            slot.pitch = pitch;

            let mut reg = NV_ENC_REGISTER_RESOURCE {
                version: NV_ENC_REGISTER_RESOURCE_VER,
                resource_type: NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR,
                width,
                height,
                pitch: pitch as u32,
                resource_to_register: ptr as usize as *mut c_void,
                buffer_format: NV_ENC_BUFFER_FORMAT_NV12,
                buffer_usage: NV_ENC_INPUT_IMAGE,
                ..Default::default()
            };
            check_encode("nvEncRegisterResource", unsafe {
                reg_fn(self.encoder, &mut reg)
            })?;
            slot.registered = reg.registered_resource;

            let mut bs = NV_ENC_CREATE_BITSTREAM_BUFFER {
                version: NV_ENC_CREATE_BITSTREAM_BUFFER_VER,
                ..Default::default()
            };
            check_encode("nvEncCreateBitstreamBuffer", unsafe {
                create_bs(self.encoder, &mut bs)
            })?;
            slot.bitstream = bs.bitstream_buffer;
        }
        Ok(())
    }

    unsafe fn submit_frame(
        &mut self,
        slot_idx: usize,
        frame_idx: u32,
        width: u32,
        height: u32,
        src_y: u64,
        src_uv: u64,
    ) -> Result<()> {
        let slot = &mut self.slots[slot_idx];
        let w = width as usize;
        let h = height as usize;

        // Copy tightly packed Y plane and interleaved UV plane into pitched NV12 slot.
        unsafe {
            self.lib
                .cuda
                .memcpy_2d_d2d_async(src_y, w, slot.device_ptr, slot.pitch, w, h, self.stream)
                .map_err(|rc| Error::NvencEncode {
                    drained: true,
                    message: format!("cuMemcpy2DAsync_v2 (Y) failed with CUresult {rc}"),
                })?;
            self.lib
                .cuda
                .memcpy_2d_d2d_async(
                    src_uv,
                    w,
                    slot.device_ptr + (slot.pitch * h) as u64,
                    slot.pitch,
                    w,
                    h / 2,
                    self.stream,
                )
                .map_err(|rc| Error::NvencEncode {
                    drained: true,
                    message: format!("cuMemcpy2DAsync_v2 (UV) failed with CUresult {rc}"),
                })?;
        }

        let map_fn = self.lib.fns.nv_enc_map_input_resource.unwrap();
        let mut map = NV_ENC_MAP_INPUT_RESOURCE {
            version: NV_ENC_MAP_INPUT_RESOURCE_VER,
            registered_resource: slot.registered,
            ..Default::default()
        };
        check_encode("nvEncMapInputResource", unsafe {
            map_fn(self.encoder, &mut map)
        })?;
        slot.mapped = map.mapped_resource;

        let encode_fn = self.lib.fns.nv_enc_encode_picture.unwrap();
        let mut pic = NV_ENC_PIC_PARAMS {
            version: NV_ENC_PIC_PARAMS_VER,
            input_width: width,
            input_height: height,
            input_pitch: slot.pitch as u32,
            frame_idx,
            input_time_stamp: u64::from(frame_idx),
            input_duration: 1,
            input_buffer: slot.mapped,
            output_bitstream: slot.bitstream,
            buffer_fmt: map.mapped_buffer_fmt,
            picture_struct: NV_ENC_PIC_STRUCT_FRAME,
            ..Default::default()
        };
        check_encode("nvEncEncodePicture", unsafe {
            encode_fn(self.encoder, &mut pic)
        })?;
        slot.in_flight = true;
        Ok(())
    }

    unsafe fn drain_slot(&mut self, slot_idx: usize) -> Result<EncodedVideoFrame> {
        let slot = &mut self.slots[slot_idx];
        let lock_fn = self.lib.fns.nv_enc_lock_bitstream.unwrap();
        let unlock_fn = self.lib.fns.nv_enc_unlock_bitstream.unwrap();
        let unmap_fn = self.lib.fns.nv_enc_unmap_input_resource.unwrap();

        let mut lock = NV_ENC_LOCK_BITSTREAM {
            version: NV_ENC_LOCK_BITSTREAM_VER,
            output_bitstream: slot.bitstream,
            ..Default::default()
        };
        let lock_status = unsafe { lock_fn(self.encoder, &mut lock) };
        if lock_status != NV_ENC_SUCCESS {
            return Err(Error::NvencEncode {
                drained: true,
                message: format!("nvEncLockBitstream failed: {}", status_name(lock_status)),
            });
        }

        let avcc_res = if lock.bitstream_buffer_ptr.is_null() || lock.bitstream_size_in_bytes == 0 {
            Err(Error::InvalidBitstream(
                "NVENC returned empty bitstream packet".to_owned(),
            ))
        } else {
            let slice = unsafe {
                std::slice::from_raw_parts(
                    lock.bitstream_buffer_ptr.cast::<u8>(),
                    lock.bitstream_size_in_bytes as usize,
                )
            };
            annexb::annexb_to_avcc(slice)
        };
        let keyframe = matches!(lock.picture_type, NV_ENC_PIC_TYPE_IDR | NV_ENC_PIC_TYPE_I);

        let unlock_status = unsafe { unlock_fn(self.encoder, slot.bitstream) };
        slot.in_flight = false;

        if !slot.mapped.is_null() {
            let _ = unsafe { unmap_fn(self.encoder, slot.mapped) };
            slot.mapped = std::ptr::null_mut();
        }

        check_encode("nvEncUnlockBitstream", unlock_status)?;
        let data = avcc_res?;
        Ok(EncodedVideoFrame { data, keyframe })
    }

    unsafe fn finish(mut self) -> std::result::Result<(), String> {
        self.finished = true;

        // Drain any remaining in-flight bitstreams before synchronizing the CUDA stream.
        for idx in 0..self.slots.len() {
            if self.slots[idx].in_flight {
                let _ = unsafe { self.drain_slot(idx) };
            }
        }

        if let Err(rc) = unsafe { self.lib.cuda.stream_synchronize(self.stream) } {
            // Unconfirmed drain: retain NVENC session and pitched surfaces until process exit
            // rather than freeing resources that GPU work may still reference.
            return Err(format!("cuStreamSynchronize failed with CUresult {rc}"));
        }

        unsafe { self.teardown_resources() };
        Ok(())
    }

    unsafe fn teardown_resources(&mut self) {
        let unmap_fn = self.lib.fns.nv_enc_unmap_input_resource;
        let unreg_fn = self.lib.fns.nv_enc_unregister_resource;
        let destroy_bs = self.lib.fns.nv_enc_destroy_bitstream_buffer;

        for slot in &mut self.slots {
            if !slot.mapped.is_null() {
                if let Some(f) = unmap_fn {
                    let _ = unsafe { f(self.encoder, slot.mapped) };
                }
                slot.mapped = std::ptr::null_mut();
            }
            if !slot.registered.is_null() {
                if let Some(f) = unreg_fn {
                    let _ = unsafe { f(self.encoder, slot.registered) };
                }
                slot.registered = std::ptr::null_mut();
            }
            if !slot.bitstream.is_null() {
                if let Some(f) = destroy_bs {
                    let _ = unsafe { f(self.encoder, slot.bitstream) };
                }
                slot.bitstream = std::ptr::null_mut();
            }
        }

        if !self.encoder.is_null() {
            let _ = unsafe { self.lib.destroy_session(self.encoder) };
            self.encoder = std::ptr::null_mut();
        }

        for slot in &mut self.slots {
            if slot.device_ptr != 0 {
                let _ = unsafe { self.lib.cuda.free(slot.device_ptr) };
                slot.device_ptr = 0;
            }
        }
    }
}

impl Drop for ClipSession<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // Unwinding drop: only free resources if stream drain succeeds.
            if unsafe { self.lib.cuda.stream_synchronize(self.stream) }.is_ok() {
                unsafe { self.teardown_resources() };
            }
        }
    }
}
