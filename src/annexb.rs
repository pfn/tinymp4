use crate::error::{Error, Result};

const NALU_TYPE_SPS: u8 = 7;
const NALU_TYPE_PPS: u8 = 8;
const NALU_TYPE_AUD: u8 = 9;

/// Iterate raw NALUs (without start codes) in an Annex-B byte stream.
pub fn split_annexb(data: &[u8]) -> Vec<&[u8]> {
    let mut nalus = Vec::new();
    let mut i = 0usize;
    let mut start: Option<usize> = None;

    while i < data.len() {
        let sc_len = if i + 3 < data.len()
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
            4
        } else if i + 2 < data.len() && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            3
        } else {
            0
        };

        if sc_len > 0 {
            if let Some(s) = start {
                let slice = trim_trailing_zeros(&data[s..i]);
                if !slice.is_empty() {
                    nalus.push(slice);
                }
            }
            i += sc_len;
            start = Some(i);
        } else {
            i += 1;
        }
    }

    if let Some(s) = start {
        let slice = trim_trailing_zeros(&data[s..]);
        if !slice.is_empty() {
            nalus.push(slice);
        }
    }
    nalus
}

fn trim_trailing_zeros(mut s: &[u8]) -> &[u8] {
    while s.last() == Some(&0) {
        s = &s[..s.len() - 1];
    }
    s
}

/// Extract the first H.264 SPS and PPS NALUs from an Annex-B sequence header payload.
pub fn extract_sps_pps(annexb: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut sps: Option<Vec<u8>> = None;
    let mut pps: Option<Vec<u8>> = None;
    for nalu in split_annexb(annexb) {
        let nalu_type = nalu[0] & 0x1F;
        match nalu_type {
            NALU_TYPE_SPS if sps.is_none() => sps = Some(nalu.to_vec()),
            NALU_TYPE_PPS if pps.is_none() => pps = Some(nalu.to_vec()),
            _ => {}
        }
    }
    let sps = sps.ok_or_else(|| Error::InvalidBitstream("sequence header missing SPS".to_owned()))?;
    let pps = pps.ok_or_else(|| Error::InvalidBitstream("sequence header missing PPS".to_owned()))?;
    Ok((sps, pps))
}

/// Convert one length-size-prefixed AVCC sample into an Annex-B access unit.
/// Each length-prefixed NALU becomes a start-code-prefixed NALU; parameter sets
/// must be prepended by the caller when required.
pub fn avcc_sample_to_annexb(avcc: &[u8], length_size: usize) -> Result<Vec<u8>> {
    if !(1..=4).contains(&length_size) {
        return Err(Error::InvalidBitstream(format!(
            "AVCC length size {length_size} outside 1..=4"
        )));
    }
    let start_code: &[u8] = &[0, 0, 0, 1];
    let mut out = Vec::with_capacity(avcc.len() + 4 * start_code.len());
    let mut rest = avcc;
    while !rest.is_empty() {
        if rest.len() < length_size {
            return Err(Error::InvalidBitstream(
                "truncated AVCC NALU length prefix".to_owned(),
            ));
        }
        let mut length = 0usize;
        for &byte in &rest[..length_size] {
            length = (length << 8) | usize::from(byte);
        }
        rest = &rest[length_size..];
        if length > rest.len() {
            return Err(Error::InvalidBitstream(
                "AVCC NALU length exceeds sample payload".to_owned(),
            ));
        }
        if length == 0 {
            return Err(Error::InvalidBitstream("zero-length AVCC NALU".to_owned()));
        }
        out.extend_from_slice(start_code);
        out.extend_from_slice(&rest[..length]);
        rest = &rest[length..];
    }
    if out.is_empty() {
        return Err(Error::InvalidBitstream(
            "AVCC sample contained no NALUs".to_owned(),
        ));
    }
    Ok(out)
}

/// Convert an Annex-B H.264 access unit into 4-byte length-prefixed AVCC format,
/// stripping redundant inline SPS/PPS/AUD NALUs.
pub fn annexb_to_avcc(annexb: &[u8]) -> Result<Vec<u8>> {
    let nalus = split_annexb(annexb);
    let mut out = Vec::with_capacity(annexb.len());
    for nalu in nalus {
        let nalu_type = nalu[0] & 0x1F;
        if matches!(nalu_type, NALU_TYPE_SPS | NALU_TYPE_PPS | NALU_TYPE_AUD) {
            continue;
        }
        let len = u32::try_from(nalu.len())
            .map_err(|_| Error::InvalidBitstream("H.264 NALU exceeds u32 length".to_owned()))?;
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(nalu);
    }
    if out.is_empty() {
        return Err(Error::InvalidBitstream(
            "H.264 access unit contained no coded slice NALUs".to_owned(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_sps_and_pps_from_mixed_start_codes() {
        let stream = [
            0, 0, 0, 1, 0x67, 0x64, 0x00, 0x28, 0xAC, // SPS (4-byte start code).
            0, 0, 1, 0x68, 0xEE, 0x3C, 0x80, // PPS (3-byte start code).
        ];
        let (sps, pps) = extract_sps_pps(&stream).unwrap();
        assert_eq!(sps, vec![0x67, 0x64, 0x00, 0x28, 0xAC]);
        assert_eq!(pps, vec![0x68, 0xEE, 0x3C, 0x80]);
    }

    #[test]
    fn converts_annexb_frame_to_avcc_stripping_aud_and_headers() {
        let frame = [
            0, 0, 0, 1, 0x09, 0x10, // AUD.
            0, 0, 0, 1, 0x67, 0x64, 0x00, 0x28, // Inline SPS.
            0, 0, 0, 1, 0x68, 0xEE, // Inline PPS.
            0, 0, 0, 1, 0x65, 0x88, 0x84, 0x21, // IDR slice.
        ];
        let avcc = annexb_to_avcc(&frame).unwrap();
        assert_eq!(avcc, vec![0, 0, 0, 4, 0x65, 0x88, 0x84, 0x21]);
    }
}
