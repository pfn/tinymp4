//! Live NVENC → MP4 → demux → NVDEC round trip on real hardware.
//!
//! Skips silently on hosts without a CUDA device or without the NVDEC driver
//! library; runs end to end where both are present.

#![cfg(all(feature = "nvdec", feature = "nvenc"))]

use std::ffi::{c_int, c_uint, c_void};

use libloading::Library;
use tinymp4::isom::demux_h264_progressive_mp4;
use tinymp4::{
    DecoderSession, H264EncodeConfig, Nv12ClipInput, NvdecLibrary, NvencLibrary, mux_mp4,
};

fn cuda_device_count() -> c_int {
    #[cfg(target_os = "windows")]
    let name = "nvcuda.dll";
    #[cfg(not(target_os = "windows"))]
    let name = "libcuda.so.1";
    let Ok(lib) = (unsafe { Library::new(name) }) else {
        eprintln!("libcuda unavailable; skipping");
        return 0;
    };
    unsafe {
        let cu_init = *lib
            .get::<unsafe extern "system" fn(c_uint) -> c_int>(b"cuInit\0")
            .unwrap();
        let get_count = *lib
            .get::<unsafe extern "system" fn(*mut c_int) -> c_int>(b"cuDeviceGetCount\0")
            .unwrap();
        assert_eq!(cu_init(0), 0, "cuInit failed");
        let mut count = 0;
        assert_eq!(get_count(&mut count), 0, "cuDeviceGetCount failed");
        count
    }
}

struct TestCuda {
    _lib: Library,
    ctx: *mut c_void,
    stream: *mut c_void,
    dev: c_int,
    mem_alloc: unsafe extern "system" fn(*mut u64, usize) -> c_int,
    mem_free: unsafe extern "system" fn(u64) -> c_int,
    memcpy_htod: unsafe extern "system" fn(u64, *const c_void, usize) -> c_int,
    stream_destroy: unsafe extern "system" fn(*mut c_void) -> c_int,
    primary_ctx_release: unsafe extern "system" fn(c_int) -> c_int,
}

impl TestCuda {
    fn open(device: c_int) -> Self {
        #[cfg(target_os = "windows")]
        let name = "nvcuda.dll";
        #[cfg(not(target_os = "windows"))]
        let name = "libcuda.so.1";

        let lib = unsafe { Library::new(name) }.expect("load libcuda");
        unsafe {
            let cu_init = *lib
                .get::<unsafe extern "system" fn(c_uint) -> c_int>(b"cuInit\0")
                .unwrap();
            let retain = *lib
                .get::<unsafe extern "system" fn(*mut *mut c_void, c_int) -> c_int>(
                    b"cuDevicePrimaryCtxRetain\0",
                )
                .unwrap();
            let set_ctx = *lib
                .get::<unsafe extern "system" fn(*mut c_void) -> c_int>(b"cuCtxSetCurrent\0")
                .unwrap();
            let mem_alloc = *lib
                .get::<unsafe extern "system" fn(*mut u64, usize) -> c_int>(b"cuMemAlloc_v2\0")
                .unwrap();
            let mem_free = *lib
                .get::<unsafe extern "system" fn(u64) -> c_int>(b"cuMemFree_v2\0")
                .unwrap();
            let memcpy_htod = *lib
                .get::<unsafe extern "system" fn(u64, *const c_void, usize) -> c_int>(
                    b"cuMemcpyHtoD_v2\0",
                )
                .unwrap();
            let stream_create = *lib
                .get::<unsafe extern "system" fn(*mut *mut c_void, c_uint) -> c_int>(
                    b"cuStreamCreate\0",
                )
                .unwrap();
            let stream_destroy = *lib
                .get::<unsafe extern "system" fn(*mut c_void) -> c_int>(b"cuStreamDestroy_v2\0")
                .unwrap();
            let primary_ctx_release = *lib
                .get::<unsafe extern "system" fn(c_int) -> c_int>(b"cuDevicePrimaryCtxRelease_v2\0")
                .unwrap();

            assert_eq!(cu_init(0), 0, "cuInit failed");
            let mut ctx = std::ptr::null_mut();
            assert_eq!(retain(&mut ctx, device), 0, "cuDevicePrimaryCtxRetain failed");
            assert_eq!(set_ctx(ctx), 0, "cuCtxSetCurrent failed");
            let mut stream = std::ptr::null_mut();
            assert_eq!(stream_create(&mut stream, 1), 0, "cuStreamCreate failed");

            Self {
                _lib: lib,
                ctx,
                stream,
                dev: device,
                mem_alloc,
                mem_free,
                memcpy_htod,
                stream_destroy,
                primary_ctx_release,
            }
        }
    }

    fn upload(&self, data: &[u8]) -> u64 {
        let mut ptr = 0u64;
        unsafe {
            assert_eq!((self.mem_alloc)(&mut ptr, data.len()), 0, "cuMemAlloc_v2 failed");
            assert_eq!(
                (self.memcpy_htod)(ptr, data.as_ptr().cast(), data.len()),
                0,
                "cuMemcpyHtoD_v2 failed"
            );
        }
        ptr
    }

    fn free(&self, ptr: u64) {
        unsafe {
            assert_eq!((self.mem_free)(ptr), 0, "cuMemFree_v2 failed");
        }
    }
}

impl Drop for TestCuda {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.stream_destroy)(self.stream);
            let _ = (self.primary_ctx_release)(self.dev);
        }
    }
}

/// Synthesize `frame_count` contiguous BT.709 limited-range NV12 frames with
/// moving color bars (same pattern as the NVENC fixture).
fn synthesize_nv12_bars(width: usize, height: usize, frame_count: usize) -> Vec<u8> {
    const BARS: [(u8, u8, u8); 8] = [
        (235, 128, 128), // White.
        (219, 16, 138),  // Yellow.
        (188, 154, 16),  // Cyan.
        (173, 42, 26),   // Green.
        (78, 214, 230),  // Magenta.
        (63, 102, 240),  // Red.
        (32, 240, 118),  // Blue.
        (16, 128, 128),  // Black.
    ];
    let frame_size = width * (height * 3 / 2);
    let mut buf = vec![0u8; frame_size * frame_count];
    for t in 0..frame_count {
        let shift = (t * 8) % width;
        let frame = &mut buf[t * frame_size..(t + 1) * frame_size];
        let (y_plane, uv_plane) = frame.split_at_mut(width * height);
        for row in 0..height {
            let y_row = &mut y_plane[row * width..(row + 1) * width];
            for (col, px) in y_row.iter_mut().enumerate() {
                let x = (col + shift) % width;
                let bar = (x * BARS.len()) / width;
                *px = BARS[bar].0;
            }
        }
        for row in 0..(height / 2) {
            let uv_row = &mut uv_plane[row * width..(row + 1) * width];
            for col in (0..width).step_by(2) {
                let x = (col + shift) % width;
                let bar = (x * BARS.len()) / width;
                uv_row[col] = BARS[bar].1;
                uv_row[col + 1] = BARS[bar].2;
            }
        }
    }
    buf
}

fn mean_luma(frame: &[u8], width: usize, height: usize) -> f64 {
    let luma = width * height;
    frame[..luma].iter().map(|&b| b as u64).sum::<u64>() as f64 / luma as f64
}

#[test]
fn nvdec_decodes_an_nvenc_clip_round_trip() {
    if cuda_device_count() == 0 {
        eprintln!("no CUDA device; skipping");
        return;
    }
    let Ok(nvenc) = NvencLibrary::load() else {
        eprintln!("NVENC unavailable; skipping");
        return;
    };
    let Ok(nvdec) = NvdecLibrary::load() else {
        eprintln!("NVDEC unavailable; skipping");
        return;
    };

    const WIDTH: usize = 640;
    const HEIGHT: usize = 360;
    const FRAMES: usize = 16;
    const FPS: u32 = 8;
    let cuda = TestCuda::open(0);
    let source = synthesize_nv12_bars(WIDTH, HEIGHT, FRAMES);

    let caps = unsafe { nvenc.probe_h264_nv12(cuda.ctx, WIDTH as u32, HEIGHT as u32) }
        .expect("probe NVENC H.264 NV12");
    assert!(caps.max_width >= WIDTH as u32 && caps.max_height >= HEIGHT as u32);
    unsafe { nvdec.probe_h264(cuda.ctx, WIDTH as u32, HEIGHT as u32) }
        .expect("probe NVDEC H.264 NV12");

    let device_ptr = cuda.upload(&source);
    let clip = unsafe {
        nvenc.encode_nv12_clip(
            cuda.ctx,
            cuda.stream,
            &Nv12ClipInput {
                device_ptr,
                width: WIDTH as u32,
                height: HEIGHT as u32,
                frame_count: FRAMES,
                fps: FPS,
            },
            &H264EncodeConfig::default(),
        )
    }
    .expect("encode 640x360 NV12 clip");
    cuda.free(device_ptr);
    assert_eq!(clip.frames.len(), FRAMES);
    assert!(clip.frames[0].keyframe, "first encoded frame must be an IDR");

    let mp4 = mux_mp4(&clip, None).expect("mux");
    let track = demux_h264_progressive_mp4(&mp4).expect("demux");
    assert_eq!(track.samples.len(), FRAMES);
    assert_eq!((track.width, track.height), (WIDTH as u32, HEIGHT as u32));
    assert_eq!(track.fps, FPS);

    let mut session = DecoderSession::new(&nvdec, cuda.ctx, 1_000_000).expect("create session");
    for (index, sample) in track.samples.iter().enumerate() {
        let timestamp_us = index as u64 * 1_000_000 / FPS as u64;
        session.feed(&sample.annexb, Some(timestamp_us)).expect("feed");
    }
    session.finish().expect("finish");

    let mut decoded = Vec::new();
    while let Some(output) = session.recv().expect("recv") {
        assert_eq!((output.width, output.height), (WIDTH as u32, HEIGHT as u32));
        assert_eq!(output.nv12.len(), WIDTH * (HEIGHT * 3 / 2));
        decoded.push(output);
    }
    assert_eq!(decoded.len(), FRAMES, "decoded frame count");
    assert!(decoded[0].keyframe, "first decoded frame must be a keyframe");
    for (index, output) in decoded.iter().enumerate() {
        let expected_us = index as u64 * 1_000_000 / FPS as u64;
        let drift = output.timestamp_us.abs_diff(expected_us);
        assert!(drift <= 1_000_000 / FPS as u64, "timestamp drift {drift}us at {index}");
    }

    // CQ 21 H.264 of the bars pattern stays close to the source luma and keeps
    // the inter-frame motion.
    for (index, output) in decoded.iter().enumerate() {
        let source_mean = mean_luma(&source[index * WIDTH * (HEIGHT * 3 / 2)..], WIDTH, HEIGHT);
        let decoded_mean = mean_luma(&output.nv12, WIDTH, HEIGHT);
        assert!(
            (source_mean - decoded_mean).abs() <= 16.0,
            "frame {index} luma drifted: source {source_mean:.1} decoded {decoded_mean:.1}"
        );
    }
    // A cyclic shift of the bar pattern preserves the global mean, so motion
    // is checked per pixel: the last frame's luma must differ from the first's
    // in a substantial fraction of columns.
    let luma = WIDTH * HEIGHT;
    let differing = decoded[FRAMES - 1].nv12[..luma]
        .iter()
        .zip(decoded[0].nv12[..luma].iter())
        .filter(|(a, b)| a.abs_diff(**b) > 8)
        .count();
    assert!(
        differing * 10 > luma,
        "moving bars should differ between first and last frame: {differing}/{luma}"
    );
}
