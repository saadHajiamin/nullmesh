//! Pure-Rust uncompressed scanline OpenEXR 2.0 writer (float32 and half-float channels).
//! Zero external EXR crates; supports arbitrary sorted multi-pass/layer channel names.

use std::fs::File;
use std::io::{BufWriter, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExrPixelType {
    #[allow(dead_code)]
    Half = 1,
    Float = 2,
}

impl ExrPixelType {
    fn byte_size(self) -> usize {
        match self {
            Self::Half => 2,
            Self::Float => 4,
        }
    }
}

pub struct ExrChannel<'a> {
    pub name: String,
    pub pixel_type: ExrPixelType,
    pub data: &'a [f32],
}

/// Converts an IEEE-754 `f32` to IEEE-754 binary16 (`u16` bits), preserving sign, subnormals, inf, and NaN.
pub fn f32_to_half_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN
        if mant != 0 {
            return sign | 0x7e00 | ((mant >> 13) as u16).max(1);
        }
        return sign | 0x7c00;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - half_exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let rounded = mant + 0x1000;
    if (rounded & 0x0080_0000) != 0 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16)
}

fn write_cstr(out: &mut Vec<u8>, s: &str) -> Result<(), String> {
    if s.as_bytes().contains(&0) {
        return Err(format!("EXR identifier '{s}' contains NUL byte"));
    }
    if s.len() > 255 {
        return Err(format!("EXR identifier '{s}' exceeds 255 bytes"));
    }
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    Ok(())
}

fn write_attr(out: &mut Vec<u8>, name: &str, ty: &str, val: &[u8]) -> Result<(), String> {
    write_cstr(out, name)?;
    write_cstr(out, ty)?;
    let len = i32::try_from(val.len()).map_err(|_| "EXR attribute exceeds i32".to_string())?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(val);
    Ok(())
}

/// Writes a valid uncompressed scanline OpenEXR 2.0 file with channels sorted lexicographically.
pub fn write_scanline_exr(
    path: &str,
    width: u32,
    height: u32,
    channels: &[ExrChannel<'_>],
) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err(format!("EXR dimensions must be positive, got {width}x{height}"));
    }
    if channels.is_empty() {
        return Err("EXR requires at least one channel".to_string());
    }
    let px_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("EXR pixel count overflow")?;
    for ch in channels {
        if ch.name.is_empty() {
            return Err("EXR channel name cannot be empty".to_string());
        }
        if ch.data.len() != px_count {
            return Err(format!(
                "EXR channel '{}' length {} != {} ({width}x{height})",
                ch.name,
                ch.data.len(),
                px_count
            ));
        }
    }

    let mut sorted: Vec<&ExrChannel<'_>> = channels.iter().collect();
    sorted.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    for w in sorted.windows(2) {
        if w[0].name == w[1].name {
            return Err(format!("duplicate EXR channel name '{}'", w[0].name));
        }
    }

    let max_x = i32::try_from(width - 1)
        .map_err(|_| format!("EXR width {width} exceeds i32::MAX"))?;
    let max_y = i32::try_from(height - 1)
        .map_err(|_| format!("EXR height {height} exceeds i32::MAX"))?;

    let mut header = Vec::with_capacity(512);
    // OpenEXR magic number (20000630) and version field (2 = scanline single-part, 0x400 = long names).
    let version: u32 = if sorted.iter().any(|c| c.name.len() > 31) {
        2u32 | 0x400
    } else {
        2u32
    };
    header.extend_from_slice(&20000630u32.to_le_bytes());
    header.extend_from_slice(&version.to_le_bytes());

    // channels (chlist)
    let mut chlist = Vec::new();
    for ch in &sorted {
        write_cstr(&mut chlist, &ch.name)?;
        chlist.extend_from_slice(&(ch.pixel_type as i32).to_le_bytes());
        chlist.push(0); // pLinear
        chlist.extend_from_slice(&[0u8; 3]); // reserved
        chlist.extend_from_slice(&1i32.to_le_bytes()); // xSampling
        chlist.extend_from_slice(&1i32.to_le_bytes()); // ySampling
    }
    chlist.push(0);
    write_attr(&mut header, "channels", "chlist", &chlist)?;

    // compression = NO_COMPRESSION (0)
    write_attr(&mut header, "compression", "compression", &[0u8])?;

    // dataWindow & displayWindow: [0, 0, width - 1, height - 1]
    let mut box2i = Vec::with_capacity(16);
    for v in [0i32, 0i32, max_x, max_y] {
        box2i.extend_from_slice(&v.to_le_bytes());
    }
    write_attr(&mut header, "dataWindow", "box2i", &box2i)?;
    write_attr(&mut header, "displayWindow", "box2i", &box2i)?;

    // lineOrder = INCREASING_Y (0)
    write_attr(&mut header, "lineOrder", "lineOrder", &[0u8])?;

    // pixelAspectRatio = 1.0
    write_attr(&mut header, "pixelAspectRatio", "float", &1.0f32.to_le_bytes())?;

    // screenWindowCenter = (0.0, 0.0)
    let mut center = Vec::with_capacity(8);
    center.extend_from_slice(&0.0f32.to_le_bytes());
    center.extend_from_slice(&0.0f32.to_le_bytes());
    write_attr(&mut header, "screenWindowCenter", "v2f", &center)?;

    // screenWindowWidth = 1.0
    write_attr(&mut header, "screenWindowWidth", "float", &1.0f32.to_le_bytes())?;

    // End of header
    header.push(0);

    let mut row_pixel_bytes = 0usize;
    for ch in &sorted {
        let ch_row = (width as usize)
            .checked_mul(ch.pixel_type.byte_size())
            .ok_or("EXR scanline byte size overflow")?;
        row_pixel_bytes = row_pixel_bytes
            .checked_add(ch_row)
            .ok_or("EXR scanline byte size overflow")?;
    }
    let row_chunk_bytes = 8usize
        .checked_add(row_pixel_bytes)
        .ok_or("EXR chunk size overflow")?;
    let table_bytes = (height as usize)
        .checked_mul(8)
        .ok_or("EXR offset table overflow")?;
    let first_chunk_offset = (header
        .len()
        .checked_add(table_bytes)
        .ok_or("EXR header offset overflow")?) as u64;

    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create directory for '{path}': {e}"))?;
        }
    }
    let file = File::create(path).map_err(|e| format!("cannot create EXR '{path}': {e}"))?;
    let mut w = BufWriter::new(file);
    w.write_all(&header)
        .map_err(|e| format!("failed writing EXR header '{path}': {e}"))?;

    for y in 0..height as usize {
        let off = first_chunk_offset + (y as u64) * (row_chunk_bytes as u64);
        w.write_all(&off.to_le_bytes())
            .map_err(|e| format!("failed writing EXR offset table '{path}': {e}"))?;
    }

    let row_data_len = i32::try_from(row_pixel_bytes)
        .map_err(|_| "EXR scanline exceeds i32 bytes".to_string())?;
    let mut row_buf = Vec::with_capacity(row_chunk_bytes);
    let wi = width as usize;

    for y in 0..height as usize {
        row_buf.clear();
        row_buf.extend_from_slice(&(y as i32).to_le_bytes());
        row_buf.extend_from_slice(&row_data_len.to_le_bytes());
        let row_start = y * wi;
        for ch in &sorted {
            let slice = &ch.data[row_start..row_start + wi];
            match ch.pixel_type {
                ExrPixelType::Float => {
                    for &v in slice {
                        row_buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                ExrPixelType::Half => {
                    for &v in slice {
                        row_buf.extend_from_slice(&f32_to_half_bits(v).to_le_bytes());
                    }
                }
            }
        }
        w.write_all(&row_buf)
            .map_err(|e| format!("failed writing EXR scanline {y} '{path}': {e}"))?;
    }
    w.flush()
        .map_err(|e| format!("failed flushing EXR '{path}': {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_cstr(bytes: &[u8], pos: &mut usize) -> String {
        let end = bytes[*pos..].iter().position(|&b| b == 0).unwrap() + *pos;
        let s = std::str::from_utf8(&bytes[*pos..end]).unwrap().to_string();
        *pos = end + 1;
        s
    }

    #[test]
    fn f32_to_half_preserves_sign_and_special_values() {
        assert_eq!(f32_to_half_bits(0.0), 0x0000);
        assert_eq!(f32_to_half_bits(-0.0), 0x8000);
        assert_eq!(f32_to_half_bits(1.0), 0x3c00);
        assert_eq!(f32_to_half_bits(-2.0), 0xc000);
        assert_eq!(f32_to_half_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_half_bits(f32::NEG_INFINITY), 0xfc00);
        assert_ne!(f32_to_half_bits(f32::NAN) & 0x03ff, 0);
    }

    #[test]
    fn scanline_exr_header_sorted_channels_and_payload_roundtrip() {
        let dir = std::env::temp_dir().join(format!("nullmesh_exr_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("test.exr");
        let w = 4u32;
        let h = 3u32;
        let n = (w * h) as usize;
        let r: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
        let g: Vec<f32> = (0..n).map(|i| -(i as f32) * 0.5).collect();
        let b: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let crypto = vec![f32::from_bits(0x4b12_3456); n];

        let channels = [
            ExrChannel { name: "R".into(), pixel_type: ExrPixelType::Float, data: &r },
            ExrChannel { name: "G".into(), pixel_type: ExrPixelType::Half, data: &g },
            ExrChannel { name: "B".into(), pixel_type: ExrPixelType::Float, data: &b },
            ExrChannel {
                name: "CryptoObject00.R".into(),
                pixel_type: ExrPixelType::Float,
                data: &crypto,
            },
        ];
        write_scanline_exr(path.to_str().unwrap(), w, h, &channels).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..4], &20000630u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &2u32.to_le_bytes());

        let mut pos = 8usize;
        let mut attrs = Vec::new();
        let mut ch_names = Vec::new();
        while bytes[pos] != 0 {
            let name = read_cstr(&bytes, &mut pos);
            let ty = read_cstr(&bytes, &mut pos);
            let len = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if name == "channels" {
                assert_eq!(ty, "chlist");
                let mut cp = pos;
                while bytes[cp] != 0 {
                    ch_names.push(read_cstr(&bytes, &mut cp));
                    cp += 16;
                }
            }
            attrs.push(name);
            pos += len;
        }
        pos += 1; // null terminator
        assert_eq!(ch_names, vec!["B", "CryptoObject00.R", "G", "R"]);
        assert!(attrs.contains(&"dataWindow".to_string()));
        assert!(attrs.contains(&"compression".to_string()));
        assert!(attrs.contains(&"lineOrder".to_string()));

        // Verify offset table and first scanline data
        let off0 = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()) as usize;
        assert_eq!(off0, pos + h as usize * 8);
        let y0 = i32::from_le_bytes(bytes[off0..off0 + 4].try_into().unwrap());
        let sz0 = i32::from_le_bytes(bytes[off0 + 4..off0 + 8].try_into().unwrap());
        assert_eq!(y0, 0);
        // 3 float channels (12B) + 1 half channel (2B) = 14B * width(4) = 56B
        assert_eq!(sz0, 56);
        let b0 = f32::from_le_bytes(bytes[off0 + 8..off0 + 12].try_into().unwrap());
        assert_eq!(b0, 0.0);
        let b1 = f32::from_le_bytes(bytes[off0 + 12..off0 + 16].try_into().unwrap());
        assert_eq!(b1, 1.0);
        let c0 = u32::from_le_bytes(bytes[off0 + 24..off0 + 28].try_into().unwrap());
        assert_eq!(c0, 0x4b12_3456);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
