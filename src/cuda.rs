use std::ffi::{c_int, c_uint, c_void};

use libloading::Library;

use crate::error::{Error, Result};

const CUDA_SUCCESS: c_int = 0;
const CU_MEMORYTYPE_HOST: c_uint = 1;
const CU_MEMORYTYPE_DEVICE: c_uint = 2;

#[repr(C)]
struct CudaMemcpy2D {
    src_x_in_bytes: usize,
    src_y: usize,
    src_memory_type: c_uint,
    src_host: *const c_void,
    src_device: u64,
    src_array: *mut c_void,
    src_pitch: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_memory_type: c_uint,
    dst_host: *mut c_void,
    dst_device: u64,
    dst_array: *mut c_void,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
}

type CuCtxPushCurrent = unsafe extern "system" fn(*mut c_void) -> c_int;
type CuCtxPopCurrent = unsafe extern "system" fn(*mut *mut c_void) -> c_int;
type CuMemAllocPitch = unsafe extern "system" fn(*mut u64, *mut usize, usize, usize, c_uint) -> c_int;
type CuMemFree = unsafe extern "system" fn(u64) -> c_int;
type CuMemcpy2DAsync = unsafe extern "system" fn(*const CudaMemcpy2D, *mut c_void) -> c_int;
type CuStreamSynchronize = unsafe extern "system" fn(*mut c_void) -> c_int;

pub(crate) struct CudaDriver {
    _library: Library,
    ctx_push: CuCtxPushCurrent,
    ctx_pop: CuCtxPopCurrent,
    mem_alloc_pitch: CuMemAllocPitch,
    mem_free: CuMemFree,
    memcpy_2d_async: CuMemcpy2DAsync,
    stream_sync: CuStreamSynchronize,
}

// SAFETY: CUDA driver function pointers are process-global and thread-safe.
unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    pub(crate) fn load() -> Result<Self> {
        #[cfg(target_os = "windows")]
        let lib_name = "nvcuda.dll";
        #[cfg(not(target_os = "windows"))]
        let lib_name = "libcuda.so.1";

        let library = unsafe { Library::new(lib_name) }.map_err(|e| {
            Error::CudaUnavailable(format!("failed to load CUDA driver {lib_name}: {e}"))
        })?;

        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                let sym = unsafe { library.get::<$ty>(concat!($name, "\0").as_bytes()) }.map_err(
                    |e| {
                        Error::CudaUnavailable(format!(
                            "CUDA driver missing symbol {}: {e}",
                            $name
                        ))
                    },
                )?;
                *sym
            }};
        }

        let ctx_push = load_sym!("cuCtxPushCurrent_v2", CuCtxPushCurrent);
        let ctx_pop = load_sym!("cuCtxPopCurrent_v2", CuCtxPopCurrent);
        let mem_alloc_pitch = load_sym!("cuMemAllocPitch_v2", CuMemAllocPitch);
        let mem_free = load_sym!("cuMemFree_v2", CuMemFree);
        let memcpy_2d_async = load_sym!("cuMemcpy2DAsync_v2", CuMemcpy2DAsync);
        let stream_sync = load_sym!("cuStreamSynchronize", CuStreamSynchronize);

        Ok(Self {
            _library: library,
            ctx_push,
            ctx_pop,
            mem_alloc_pitch,
            mem_free,
            memcpy_2d_async,
            stream_sync,
        })
    }

    pub(crate) unsafe fn push_context(&self, ctx: *mut c_void) -> Result<ContextGuard<'_>> {
        let rc = unsafe { (self.ctx_push)(ctx) };
        if rc != CUDA_SUCCESS {
            return Err(Error::CudaUnavailable(format!(
                "cuCtxPushCurrent_v2 failed with CUresult {rc}"
            )));
        }
        Ok(ContextGuard { driver: self })
    }

    pub(crate) unsafe fn alloc_pitch(
        &self,
        width_bytes: usize,
        height: usize,
    ) -> std::result::Result<(u64, usize), c_int> {
        let mut ptr = 0u64;
        let mut pitch = 0usize;
        let rc = unsafe { (self.mem_alloc_pitch)(&mut ptr, &mut pitch, width_bytes, height, 16) };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        Ok((ptr, pitch))
    }

    pub(crate) unsafe fn free(&self, ptr: u64) -> std::result::Result<(), c_int> {
        let rc = unsafe { (self.mem_free)(ptr) };
        if rc != CUDA_SUCCESS { Err(rc) } else { Ok(()) }
    }

    /// Copy a device-resident image row-major into a host buffer, honoring the
    /// device pitch and packing the host rows contiguously.
    pub(crate) unsafe fn memcpy_2d_d2h_sync(
        &self,
        src_device: u64,
        src_pitch: usize,
        width_bytes: usize,
        height: usize,
        dst_host: &mut [u8],
    ) -> std::result::Result<(), c_int> {
        if width_bytes * height > dst_host.len() {
            return Err(-1);
        }
        let mut copy = CudaMemcpy2D {
            src_x_in_bytes: 0,
            src_y: 0,
            src_memory_type: CU_MEMORYTYPE_DEVICE,
            src_host: std::ptr::null(),
            src_device,
            src_array: std::ptr::null_mut(),
            src_pitch,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_memory_type: CU_MEMORYTYPE_HOST,
            dst_host: dst_host.as_mut_ptr().cast(),
            dst_device: 0,
            dst_array: std::ptr::null_mut(),
            dst_pitch: width_bytes,
            width_in_bytes: width_bytes,
            height,
        };
        let rc = unsafe { (self.memcpy_2d_async)(&mut copy, std::ptr::null_mut()) };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        unsafe { self.stream_synchronize(std::ptr::null_mut()) }
    }

    /// Performs one discarded small device-to-device 2D copy.
    ///
    /// The first `cuMemcpy2DAsync_v2` call in a process has been observed to
    /// fail with CUDA_ERROR_INVALID_VALUE on some driver branches even with
    /// valid parameters; callers run this warm-up once at library load and
    /// ignore the result. Remove when the first call succeeds (criterion:
    /// decode works without the warm-up).
    pub(crate) fn warm_up_copy2d(&self) -> std::result::Result<(), c_int> {
        unsafe {
            let (src, src_pitch) = self.alloc_pitch(64, 64)?;
            let result = match self.alloc_pitch(64, 64) {
                Ok((dst, dst_pitch)) => {
                    let copied = self.memcpy_2d_d2d_async(
                        src,
                        src_pitch,
                        dst,
                        dst_pitch,
                        64,
                        64,
                        std::ptr::null_mut(),
                    );
                    let _ = self.free(dst);
                    copied
                }
                Err(error) => Err(error),
            };
            let _ = self.free(src);
            result
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn memcpy_2d_d2d_async(
        &self,
        src_device: u64,
        src_pitch: usize,
        dst_device: u64,
        dst_pitch: usize,
        width_bytes: usize,
        height: usize,
        stream: *mut c_void,
    ) -> std::result::Result<(), c_int> {
        let copy = CudaMemcpy2D {
            src_x_in_bytes: 0,
            src_y: 0,
            src_memory_type: CU_MEMORYTYPE_DEVICE,
            src_host: std::ptr::null(),
            src_device,
            src_array: std::ptr::null_mut(),
            src_pitch,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_memory_type: CU_MEMORYTYPE_DEVICE,
            dst_host: std::ptr::null_mut(),
            dst_device,
            dst_array: std::ptr::null_mut(),
            dst_pitch,
            width_in_bytes: width_bytes,
            height,
        };
        let rc = unsafe { (self.memcpy_2d_async)(&copy, stream) };
        if rc != CUDA_SUCCESS { Err(rc) } else { Ok(()) }
    }

    pub(crate) unsafe fn stream_synchronize(&self, stream: *mut c_void) -> std::result::Result<(), c_int> {
        let rc = unsafe { (self.stream_sync)(stream) };
        if rc != CUDA_SUCCESS { Err(rc) } else { Ok(()) }
    }
}

pub(crate) struct ContextGuard<'a> {
    driver: &'a CudaDriver,
}

impl Drop for ContextGuard<'_> {
    fn drop(&mut self) {
        let mut popped: *mut c_void = std::ptr::null_mut();
        unsafe {
            let _ = (self.driver.ctx_pop)(&mut popped);
        }
    }
}
