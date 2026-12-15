use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error)]
pub enum Error {
    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("invalid bitstream: {0}")]
    InvalidBitstream(String),

    #[error("isom error: {0}")]
    Isom(String),

    #[error("cuda driver unavailable: {0}")]
    CudaUnavailable(String),

    #[cfg(feature = "nvenc")]
    #[error("nvenc unavailable: {0}")]
    NvencUnavailable(String),

    #[cfg(feature = "nvenc")]
    #[error("nvenc session open failed: {0}")]
    NvencSessionOpen(String),

    #[cfg(feature = "nvenc")]
    #[error("nvenc encoding failed (drained={drained}): {message}")]
    NvencEncode { drained: bool, message: String },

    #[cfg(feature = "nvdec")]
    #[error("nvdec unavailable: {0}")]
    NvdecUnavailable(String),
}

impl Error {
    /// Returns `false` when an NVENC CUDA stream failed to confirm drain and the
    /// caller must retain GPU resources and library handles until process exit.
    pub fn is_drained(&self) -> bool {
        match self {
            #[cfg(feature = "nvenc")]
            Self::NvencEncode { drained, .. } => *drained,
            _ => true,
        }
    }
}
