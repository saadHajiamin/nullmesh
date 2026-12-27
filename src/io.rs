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
