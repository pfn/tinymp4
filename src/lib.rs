mod annexb;
pub mod error;
pub mod flac;
pub mod isom;
pub mod mux;
pub mod wav;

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

#[cfg(feature = "nvenc")]
pub use nvenc::{H264EncodeConfig, Nv12ClipInput, NvencCapabilities, NvencLibrary};
