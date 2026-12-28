//! GLB and binary STL export. `factor` converts scene units to the file's unit.
//! glTF is Y-up and in meters, so (x, y, z) is written as (x, z, -y).
//! STL keeps Z-up and is written in millimeters, which slicers assume.

use crate::mesh::Part;
use glam::DVec3;
use serde_json::{json, Value};

fn to_gltf(v: DVec3) -> [f32; 3] {
    [v.x as f32, v.z as f32, -v.y as f32]
}

fn push_vec3(
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    accessors: &mut Vec<Value>,
    data: &[[f32; 3]],
) -> usize {
    let offset = bin.len();
    for value in data.iter().flatten() {
        bin.extend_from_slice(&value.to_le_bytes());
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in data {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    views.push(json!({"buffer": 0, "byteOffset": offset, "byteLength": bin.len() - offset,
                      "target": 34962}));
    accessors.push(json!({"bufferView": views.len() - 1, "componentType": 5126,
                          "count": data.len(), "type": "VEC3", "min": lo, "max": hi}));
    accessors.len() - 1
}

pub fn write_glb(parts: &[Part], path: &str, factor: f64) -> Result<(), String> {
    let mut bin = Vec::new();
    let (mut views, mut accessors, mut meshes, mut nodes) = (vec![], vec![], vec![], vec![]);

    for part in parts {
        // Unindexed triangles give crisp flat shading in every viewer.
        let (mut positions, mut normals) = (Vec::new(), Vec::new());
        for face in &part.faces {
            let p = part.corners(face);
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            positions.extend(p.map(|v| to_gltf(v * factor)));
            normals.extend([to_gltf(n); 3]);
        }
        let pos = push_vec3(&mut bin, &mut views, &mut accessors, &positions);
        let nrm = push_vec3(&mut bin, &mut views, &mut accessors, &normals);
        meshes.push(json!({"name": part.name, "primitives": [
            {"attributes": {"POSITION": pos, "NORMAL": nrm}, "material": 0}]}));
        nodes.push(json!({"name": part.name, "mesh": meshes.len() - 1}));
    }

    let document = json!({
        "asset": {"version": "2.0", "generator": "NullMesh"},
        "scene": 0,
        "scenes": [{"nodes": (0..nodes.len()).collect::<Vec<_>>()}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [{"name": "default", "pbrMetallicRoughness": {
            "baseColorFactor": [0.72, 0.74, 0.78, 1.0],
            "metallicFactor": 0.0, "roughnessFactor": 0.7}}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}],
    });

    let mut text = serde_json::to_vec(&document).map_err(|e| e.to_string())?;
    text.resize(text.len().next_multiple_of(4), b' ');
    bin.resize(bin.len().next_multiple_of(4), 0);

    let total = 12 + 8 + text.len() + 8 + bin.len();
    let total = u32::try_from(total).map_err(|_| "scene exceeds the 4 GiB GLB limit".to_string())?;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    for (kind, chunk) in [(b"JSON", &text), (b"BIN\0", &bin)] {
        out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(chunk);
    }
    std::fs::write(path, out).map_err(|e| format!("cannot write '{path}': {e}"))
}

pub fn write_stl(parts: &[Part], path: &str, factor: f64) -> Result<(), String> {
    let count: usize = parts.iter().map(|p| p.faces.len()).sum();
    let count = u32::try_from(count).map_err(|_| "too many triangles for STL".to_string())?;
    let mut out = vec![0u8; 80];
    out.extend_from_slice(&count.to_le_bytes());
    for part in parts {
        for face in &part.faces {
            let p = part.corners(face).map(|v| v * factor);
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            for c in [n, p[0], p[1], p[2]].iter().flat_map(|v| v.as_vec3().to_array()) {
                out.extend_from_slice(&c.to_le_bytes());
            }
            out.extend_from_slice(&[0, 0]);
        }
    }
    std::fs::write(path, out).map_err(|e| format!("cannot write '{path}': {e}"))
}

fn sanitize_filename(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    if s.is_empty() { "part".to_string() } else { s }
}

/// Write one part as a little-endian binary triangle PLY in Z-up coordinates
/// with crease-split corner normals matching the `wgpu` renderer.
pub fn write_part_ply(part: &Part, path: &str, factor: f64) -> Result<(), String> {
    let face_count = part.faces.len();
    let vert_count = face_count * 3;
    let normals =
        crate::wgpu_render::compute_split_normals(part, crate::wgpu_render::CREASE_ANGLE_DEG);
    let header = format!(
        "ply\n\
         format binary_little_endian 1.0\n\
         element vertex {vert_count}\n\
         property float x\n\
         property float y\n\
         property float z\n\
         property float nx\n\
         property float ny\n\
         property float nz\n\
         element face {face_count}\n\
         property list uchar int vertex_indices\n\
         end_header\n"
    );
    let mut out = Vec::with_capacity(header.len() + vert_count * 24 + face_count * 13);
    out.extend_from_slice(header.as_bytes());
    for (fi, face) in part.faces.iter().enumerate() {
        let corners = part.corners(face);
        let nrms = normals[fi];
        for k in 0..3 {
            let p = (corners[k] * factor).as_vec3();
            let n = nrms[k];
            for v in [p.x, p.y, p.z, n.x, n.y, n.z] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    for fi in 0..face_count {
        let base = (fi * 3) as i32;
        out.push(3u8);
        out.extend_from_slice(&base.to_le_bytes());
        out.extend_from_slice(&(base + 1).to_le_bytes());
        out.extend_from_slice(&(base + 2).to_le_bytes());
    }
    std::fs::write(path, out).map_err(|e| format!("cannot write '{path}': {e}"))
}

/// Export all non-empty scene parts to binary PLY files under `dir`.
/// Returns a JSON array of `{name, path, material, role, vertex_count, face_count}`.
pub fn export_part_plys(parts: &[Part], dir: &str, factor: f64) -> Result<String, String> {
    if !(factor.is_finite() && factor > 0.0) {
        return Err(format!("PLY scale factor must be positive and finite, got {factor:?}"));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create directory '{dir}': {e}"))?;
    let base_dir = std::path::Path::new(dir);
    let mut manifest = Vec::with_capacity(parts.len());
    for (idx, part) in parts.iter().enumerate() {
        if part.faces.is_empty() {
            continue;
        }
        let filename = format!("{idx:04}_{}.ply", sanitize_filename(&part.name));
        let full_path = base_dir.join(filename);
        let path_str = full_path.to_string_lossy().into_owned();
        write_part_ply(part, &path_str, factor)?;
        manifest.push(json!({
            "name": part.name,
            "path": path_str,
            "material": part.material,
            "role": part.material.role,
            "vertex_count": part.faces.len() * 3,
            "face_count": part.faces.len(),
        }));
    }
    serde_json::to_string(&manifest).map_err(|e| e.to_string())
}

#[inline]
fn linear_channel_to_srgb(v: f32) -> u8 {
    let c = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5).min(255.0) as u8
}

/// Convert interleaved linear float RGB or RGBA pixels into tightly packed sRGB RGB24 bytes.
pub fn linear_to_srgb_rgb24(data: &[f32], channels: usize) -> Result<Vec<u8>, String> {
    if channels != 3 && channels != 4 {
        return Err(format!("channels must be 3 or 4, got {channels}"));
    }
    if !data.len().is_multiple_of(channels) {
        return Err(format!(
            "float buffer length {} is not divisible by channels {channels}",
            data.len()
        ));
    }
    let pixels = data.len() / channels;
    let mut out = Vec::with_capacity(pixels * 3);
    for px in data.chunks_exact(channels) {
        out.push(linear_channel_to_srgb(px[0]));
        out.push(linear_channel_to_srgb(px[1]));
        out.push(linear_channel_to_srgb(px[2]));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::cuboid;

    #[test]
    fn binary_ply_header_vertex_and_face_layout() {
        let part = cuboid("box1".into(), 2.0, 1.0, 0.5);
        let dir = std::env::temp_dir().join(format!("nullmesh_ply_test_{}", std::process::id()));
        let dir_str = dir.to_string_lossy().into_owned();
        let json_str = export_part_plys(&[part], &dir_str, 1.0).unwrap();
        let parsed: Vec<Value> = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0]["name"], "box1");
        assert_eq!(parsed[0]["role"], "Solid");
        assert_eq!(parsed[0]["face_count"], 12);
        assert_eq!(parsed[0]["vertex_count"], 36);

        let ply_path = parsed[0]["path"].as_str().unwrap();
        let bytes = std::fs::read(ply_path).unwrap();
        let marker = b"end_header\n";
        let end_idx = bytes.windows(marker.len()).position(|w| w == marker).unwrap();
        let header = std::str::from_utf8(&bytes[..end_idx + marker.len()]).unwrap();
        assert!(header.starts_with("ply\nformat binary_little_endian 1.0\n"));
        assert!(header.contains("element vertex 36\n"));
        assert!(header.contains("element face 12\n"));
        assert!(header.contains("property float nx\n"));
        assert!(header.contains("property list uchar int vertex_indices\n"));

        let body = &bytes[end_idx + marker.len()..];
        assert_eq!(body.len(), 36 * 24 + 12 * 13);

        // Verify first vertex has unit-length axis-aligned normal (flat cuboid face)
        let n0 = [
            f32::from_le_bytes(body[12..16].try_into().unwrap()),
            f32::from_le_bytes(body[16..20].try_into().unwrap()),
            f32::from_le_bytes(body[20..24].try_into().unwrap()),
        ];
        let nlen = (n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]).sqrt();
        assert!((nlen - 1.0).abs() < 1e-4);
        assert!(n0[0].abs() > 0.99 || n0[1].abs() > 0.99 || n0[2].abs() > 0.99);

        // Verify first face record: count=3, indices=[0, 1, 2]
        let f0 = &body[36 * 24..36 * 24 + 13];
        assert_eq!(f0[0], 3);
        assert_eq!(i32::from_le_bytes(f0[1..5].try_into().unwrap()), 0);
        assert_eq!(i32::from_le_bytes(f0[5..9].try_into().unwrap()), 1);
        assert_eq!(i32::from_le_bytes(f0[9..13].try_into().unwrap()), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn linear_rgba_and_rgb_to_srgb_rgb24() {
        let rgba = [
            0.0, 0.5, 1.0, 0.25,
            f32::NAN, -0.5, 2.0, 1.0,
            0.001, 0.18, 0.0031308, 0.9,
        ];
        let out = linear_to_srgb_rgb24(&rgba, 4).unwrap();
        assert_eq!(out.len(), 9);
        assert_eq!(out[0], 0);
        assert!((out[1] as i32 - 188).abs() <= 1); // sRGB(0.5) ~= 0.735 -> 188
        assert_eq!(out[2], 255);
        assert_eq!(&out[3..6], &[0, 0, 255]); // NaN/neg -> 0, >1 -> 255
        assert_eq!(out[6], 3); // 0.001 * 12.92 * 255 ~= 3.3 -> 3
        assert!((out[7] as i32 - 117).abs() <= 1); // sRGB(0.18) ~= 0.461 -> 118
        assert_eq!(out[8], 10); // 0.0031308 * 12.92 * 255 ~= 10.3 -> 10

        let rgb = [0.0, 1.0, 0.5];
        let out3 = linear_to_srgb_rgb24(&rgb, 3).unwrap();
        assert_eq!(out3, vec![0, 255, out[1]]);

        assert!(linear_to_srgb_rgb24(&[0.0, 1.0], 4).is_err());
        assert!(linear_to_srgb_rgb24(&[0.0, 1.0], 2).is_err());
    }
}
