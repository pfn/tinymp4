#[cfg_attr(not(any(feature = "nvenc", feature = "nvdec")), allow(dead_code))]
mod annexb;
// `cuda` drives the CUDA library through `libloading`, which only the
// driver-using features depend on.
#[cfg(any(feature = "nvenc", feature = "nvdec"))]
mod cuda;
pub mod error;
pub mod flac;
pub mod isom;
pub mod mux;
pub mod wav;

#[cfg(feature = "nvdec")]
pub mod nvdec;

#[cfg(feature = "nvenc")]
pub mod nvenc;

pub use error::{Error, Result};
pub use flac::{
    AudioPcmF32, EncodedFlacClip, FlacFrame, FlacStreamEncoder, encode_verbatim_flac,
};
pub use mux::{EncodedH264Clip, EncodedVideoFrame, mux_mp4, mux_mp4_pcm};
pub use wav::{
    DecodedWav, decode_wav, encode_pcm_s16le, encode_wav, encode_wav_header, resample_planar_f32,
};

#[cfg(feature = "nvdec")]
pub use nvdec::{DecoderSession, NvdecCapabilities, NvdecLibrary, NvdecOutput};

#[cfg(feature = "nvenc")]
pub use nvenc::{H264EncodeConfig, Nv12ClipInput, NvencCapabilities, NvencLibrary};
