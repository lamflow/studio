//! Typed image and tensor helpers over `lmflow::Packet` (`Builtin::Buffer`).

use lmflow::metadata::MetadataValue;
use lmflow::packet::{dtype, BufferData, Builtin};
use lmflow::{Error, Packet, Result};

/// Parse a `#RRGGBB` or `#RGB` hex color into `[r, g, b]`.
pub fn parse_hex_rgb(hex: &str, fallback: [u8; 3]) -> [u8; 3] {
    let s = hex.trim().trim_start_matches('#');
    if s.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return [r, g, b];
        }
    } else if s.len() == 3 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..1], 16),
            u8::from_str_radix(&s[1..2], 16),
            u8::from_str_radix(&s[2..3], 16),
        ) {
            return [r * 17, g * 17, b * 17];
        }
    }
    fallback
}

/// Borrow an RGBA8 buffer packet with shape `[height, width, 4]`.
pub fn read_rgba(pkt: &Packet) -> Result<(usize, usize, &[u8])> {
    let buf = match pkt.as_builtin() {
        Some(Builtin::Buffer(b)) => b,
        _ => {
            return Err(Error::Kernel(
                "expected Builtin::Buffer RGBA8 packet".into(),
            ))
        }
    };
    if buf.dtype != dtype::U8 {
        return Err(Error::Kernel(format!(
            "expected U8 RGBA buffer, got dtype {}",
            buf.dtype
        )));
    }
    let shape = buf.shape_slice();
    if shape.len() != 3 || shape[2] != 4 || shape[0] <= 0 || shape[1] <= 0 {
        return Err(Error::Kernel(format!(
            "expected RGBA shape [H, W, 4], got {:?}",
            shape
        )));
    }
    let h = shape[0] as usize;
    let w = shape[1] as usize;
    let expected = h * w * 4;
    if buf.bytes.len() != expected {
        return Err(Error::Kernel(format!(
            "RGBA byte length mismatch: expected {expected}, got {}",
            buf.bytes.len()
        )));
    }
    Ok((w, h, &buf.bytes))
}

/// Construct an RGBA8 buffer packet with shape `[height, width, 4]`.
pub fn make_rgba(w: usize, h: usize, pixels: &[u8]) -> Result<Packet> {
    let mut buf = BufferData::new(&[h as i64, w as i64, 4], dtype::U8)?;
    if buf.bytes.len() != pixels.len() {
        return Err(Error::Kernel(format!(
            "RGBA output length mismatch: expected {}, got {}",
            buf.bytes.len(),
            pixels.len()
        )));
    }
    buf.bytes.copy_from_slice(pixels);
    Ok(Packet::from_builtin(Builtin::Buffer(buf)))
}

/// Borrow a single-channel U8 buffer packet with shape `[height, width]`.
pub fn read_gray(pkt: &Packet) -> Result<(usize, usize, &[u8])> {
    let buf = match pkt.as_builtin() {
        Some(Builtin::Buffer(b)) => b,
        _ => {
            return Err(Error::Kernel(
                "expected Builtin::Buffer Gray/Alpha U8 packet".into(),
            ))
        }
    };
    if buf.dtype != dtype::U8 {
        return Err(Error::Kernel(format!(
            "expected U8 single-channel buffer, got dtype {}",
            buf.dtype
        )));
    }
    let shape = buf.shape_slice();
    if shape.len() != 2 || shape[0] <= 0 || shape[1] <= 0 {
        return Err(Error::Kernel(format!(
            "expected Gray/Alpha shape [H, W], got {:?}",
            shape
        )));
    }
    let h = shape[0] as usize;
    let w = shape[1] as usize;
    if buf.bytes.len() != h * w {
        return Err(Error::Kernel("Gray/Alpha byte length mismatch".into()));
    }
    Ok((w, h, &buf.bytes))
}

/// Construct a single-channel U8 buffer packet with shape `[height, width]`.
pub fn make_gray(w: usize, h: usize, data: &[u8]) -> Result<Packet> {
    let mut buf = BufferData::new(&[h as i64, w as i64], dtype::U8)?;
    if buf.bytes.len() != data.len() {
        return Err(Error::Kernel("Gray/Alpha output length mismatch".into()));
    }
    buf.bytes.copy_from_slice(data);
    Ok(Packet::from_builtin(Builtin::Buffer(buf)))
}

/// Read an NCHW F32 tensor buffer packet with shape `[N, C, H, W]`.
pub fn read_f32_tensor(pkt: &Packet) -> Result<([usize; 4], Vec<f32>)> {
    let buf = match pkt.as_builtin() {
        Some(Builtin::Buffer(b)) => b,
        _ => {
            return Err(Error::Kernel(
                "expected Builtin::Buffer F32 tensor packet".into(),
            ))
        }
    };
    if buf.dtype != dtype::F32 {
        return Err(Error::Kernel(format!(
            "expected F32 tensor buffer, got dtype {}",
            buf.dtype
        )));
    }
    let shape = buf.shape_slice();
    if shape.len() != 4 || shape.iter().any(|&d| d <= 0) {
        return Err(Error::Kernel(format!(
            "expected 4D NCHW F32 tensor shape, got {:?}",
            shape
        )));
    }
    let dims = [
        shape[0] as usize,
        shape[1] as usize,
        shape[2] as usize,
        shape[3] as usize,
    ];
    let elem_count = dims[0] * dims[1] * dims[2] * dims[3];
    if buf.bytes.len() != elem_count * 4 {
        return Err(Error::Kernel("F32 tensor byte length mismatch".into()));
    }
    let mut values = vec![0.0f32; elem_count];
    for (dst, chunk) in values.iter_mut().zip(buf.bytes.chunks_exact(4)) {
        *dst = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok((dims, values))
}

/// Construct an NCHW F32 tensor buffer packet with shape `[N, C, H, W]`.
pub fn make_f32_tensor(dims: [usize; 4], values: &[f32]) -> Result<Packet> {
    let shape = [
        dims[0] as i64,
        dims[1] as i64,
        dims[2] as i64,
        dims[3] as i64,
    ];
    let mut buf = BufferData::new(&shape, dtype::F32)?;
    if values.len() * 4 != buf.bytes.len() {
        return Err(Error::Kernel("F32 tensor output length mismatch".into()));
    }
    for (dst, &val) in buf.bytes.chunks_exact_mut(4).zip(values.iter()) {
        dst.copy_from_slice(&val.to_ne_bytes());
    }
    Ok(Packet::from_builtin(Builtin::Buffer(buf)))
}

/// Read an F32 planar PCM audio buffer packet with shape `[channels, samples]`.
pub fn read_audio_pcm(pkt: &Packet) -> Result<(usize, usize, Vec<f32>)> {
    let buf = match pkt.as_builtin() {
        Some(Builtin::Buffer(b)) => b,
        _ => {
            return Err(Error::Kernel(
                "expected Builtin::Buffer F32 audio PCM packet".into(),
            ))
        }
    };
    if buf.dtype != dtype::F32 {
        return Err(Error::Kernel(format!(
            "expected F32 audio PCM buffer, got dtype {}",
            buf.dtype
        )));
    }
    let shape = buf.shape_slice();
    if shape.len() != 2 || shape[0] <= 0 || shape[1] <= 0 {
        return Err(Error::Kernel(format!(
            "expected audio PCM shape [channels, samples], got {:?}",
            shape
        )));
    }
    let channels = shape[0] as usize;
    let samples = shape[1] as usize;
    let elem_count = channels
        .checked_mul(samples)
        .ok_or_else(|| Error::Kernel("audio PCM dimensions overflow".into()))?;
    if buf.bytes.len() != elem_count * 4 {
        return Err(Error::Kernel(format!(
            "audio PCM byte length mismatch: expected {}, got {}",
            elem_count * 4,
            buf.bytes.len()
        )));
    }
    let mut values = vec![0.0f32; elem_count];
    for (dst, chunk) in values.iter_mut().zip(buf.bytes.chunks_exact(4)) {
        *dst = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok((channels, samples, values))
}

/// Construct an F32 planar PCM audio buffer packet with shape `[channels, samples]`.
pub fn make_audio_pcm(channels: usize, samples: usize, pcm: &[f32]) -> Result<Packet> {
    if channels == 0 || samples == 0 {
        return Err(Error::Kernel(
            "audio PCM channels and samples must be > 0".into(),
        ));
    }
    let expected = channels
        .checked_mul(samples)
        .ok_or_else(|| Error::Kernel("audio PCM dimensions overflow".into()))?;
    if pcm.len() != expected {
        return Err(Error::Kernel(format!(
            "audio PCM length mismatch: expected {expected}, got {}",
            pcm.len()
        )));
    }
    let mut buf = BufferData::new(&[channels as i64, samples as i64], dtype::F32)?;
    for (dst, &val) in buf.bytes.chunks_exact_mut(4).zip(pcm.iter()) {
        dst.copy_from_slice(&val.to_ne_bytes());
    }
    Ok(Packet::from_builtin(Builtin::Buffer(buf)))
}

/// Extract `sample_rate` metadata from an audio packet, clamped to a safe range.
pub fn audio_sample_rate(pkt: &Packet, fallback: u32) -> u32 {
    let raw = match pkt.metadata().get("sample_rate") {
        Some(MetadataValue::I64(v)) => *v as f64,
        Some(MetadataValue::F64(v)) => *v,
        _ => fallback as f64,
    };
    if !raw.is_finite() || raw <= 0.0 {
        return fallback;
    }
    (raw.round() as u32).clamp(8000, 192000)
}

#[inline(always)]
pub fn clamp_u8(v: f32) -> u8 {
    // Branchless clamp + round-to-nearest; lowers to f32.max/min + f32.nearest + trunc_sat
    v.max(0.0).min(255.0).round() as u8
}
