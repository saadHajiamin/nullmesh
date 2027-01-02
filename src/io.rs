//! Exporters and image helpers: GLB (PBR + UVs + colors + hierarchy), compressed GLB
//! (`KHR_mesh_quantization`), OpenUSD ASCII (`.usda`), FBX 7.4 ASCII, binary STL, PLY,
//! sRGB conversion, RMSE image comparison, and dynamic-grid orthographic SVG blueprint.

use crate::csg;
use crate::lookdev::PartRole;
use crate::mesh::Part;
use glam::DVec3;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as FmtWrite;

fn to_gltf(v: DVec3) -> [f32; 3] {
    [v.x as f32, v.z as f32, -v.y as f32]
}

fn push_vec3_f32(
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    accessors: &mut Vec<Value>,
    data: &[[f32; 3]],
) -> usize {
    bin.resize(bin.len().next_multiple_of(4), 0);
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
    views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": bin.len() - offset,
        "target": 34962
    }));
    accessors.push(json!({
        "bufferView": views.len() - 1,
        "componentType": 5126,
        "count": data.len(),
        "type": "VEC3",
        "min": lo,
        "max": hi
    }));
    accessors.len() - 1
}

fn push_vec2_f32(
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    accessors: &mut Vec<Value>,
    data: &[[f32; 2]],
) -> usize {
    bin.resize(bin.len().next_multiple_of(4), 0);
    let offset = bin.len();
    for value in data.iter().flatten() {
        bin.extend_from_slice(&value.to_le_bytes());
    }
    views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": bin.len() - offset,
        "target": 34962
    }));
    accessors.push(json!({
        "bufferView": views.len() - 1,
        "componentType": 5126,
        "count": data.len(),
        "type": "VEC2"
    }));
    accessors.len() - 1
}

fn part_gltf_material(part: &Part) -> Value {
    let m = &part.material;
    let alpha = if m.role == PartRole::Fx || m.opacity < 0.999 || m.transmission > 0.05 {
        m.opacity.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut obj = json!({
        "name": format!("{}_mat", part.name),
        "pbrMetallicRoughness": {
            "baseColorFactor": [m.base_color[0], m.base_color[1], m.base_color[2], alpha],
            "metallicFactor": m.metallic.clamp(0.0, 1.0),
            "roughnessFactor": m.roughness.clamp(0.02, 1.0),
        }
    });
    if m.emissive_strength > 0.0 {
        let s = m.emissive_strength;
        obj["emissiveFactor"] = json!([
            (m.emissive_color[0] * s).min(1.0),
            (m.emissive_color[1] * s).min(1.0),
            (m.emissive_color[2] * s).min(1.0),
        ]);
    }
    if alpha < 0.999 {
        obj["alphaMode"] = json!("BLEND");
        obj["doubleSided"] = json!(true);
    }
    obj
}

fn pack_glb_container(document: &Value, mut bin: Vec<u8>) -> Result<Vec<u8>, String> {
    let mut text = serde_json::to_vec(document).map_err(|e| e.to_string())?;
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
    Ok(out)
}

fn write_file_ensuring_parent(path: &str, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create directory for '{path}': {e}"))?;
        }
    }
    std::fs::write(path, bytes).map_err(|e| format!("cannot write '{path}': {e}"))
}

fn build_acyclic_parent_map(parts: &[Part]) -> (HashMap<usize, Vec<usize>>, Vec<usize>) {
    let name_to_idx: HashMap<&str, usize> = parts
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.as_str(), i))
        .collect();
    let mut parent_of: Vec<Option<usize>> = vec![None; parts.len()];
    for (i, p) in parts.iter().enumerate() {
        if let Some(ref parent_name) = p.parent {
            if let Some(&pi) = name_to_idx.get(parent_name.as_str()) {
                if pi != i {
                    parent_of[i] = Some(pi);
                }
            }
        }
    }
    // Break any cycle defensively so every part stays reachable from a root.
    for i in 0..parts.len() {
        let mut seen = HashSet::new();
        let mut cur = i;
        while let Some(p) = parent_of[cur] {
            if !seen.insert(cur) || p == i {
                parent_of[cur] = None;
                break;
            }
            cur = p;
        }
    }
    let mut children_map: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut roots = Vec::new();
    for (i, par) in parent_of.into_iter().enumerate() {
        if let Some(pi) = par {
            children_map.entry(pi).or_default().push(i);
        } else {
            roots.push(i);
        }
    }
    (children_map, roots)
}

fn wire_node_hierarchy(parts: &[Part], nodes: &mut [Value]) -> Vec<usize> {
    let (children_map, roots) = build_acyclic_parent_map(parts);
    for (pi, kids) in children_map {
        nodes[pi]["children"] = json!(kids);
    }
    roots
}

fn push_vec3_f32_opt(
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    accessors: &mut Vec<Value>,
    data: &[[f32; 3]],
) -> usize {
    push_vec3_f32(bin, views, accessors, data)
}

fn gltf_material_from(m: &crate::lookdev::Material, name: String) -> Value {
    let alpha = if m.role == PartRole::Fx || m.opacity < 0.999 || m.transmission > 0.05 {
        m.opacity.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut obj = json!({
        "name": name,
        "pbrMetallicRoughness": {
            "baseColorFactor": [m.base_color[0], m.base_color[1], m.base_color[2], alpha],
            "metallicFactor": m.metallic.clamp(0.0, 1.0),
            "roughnessFactor": m.roughness.clamp(0.02, 1.0),
        }
    });
    if m.emissive_strength > 0.0 {
        let s = m.emissive_strength;
        obj["emissiveFactor"] = json!([
            (m.emissive_color[0] * s).min(1.0),
            (m.emissive_color[1] * s).min(1.0),
            (m.emissive_color[2] * s).min(1.0),
        ]);
    }
    if alpha < 0.999 {
        obj["alphaMode"] = json!("BLEND");
        obj["doubleSided"] = json!(true);
    }
    obj
}

fn build_glb_bytes(parts: &[Part], factor: f64) -> Result<Vec<u8>, String> {
    if !(factor.is_finite() && factor > 0.0) {
        return Err(format!("GLB scale factor must be positive finite, got {factor:?}"));
    }
    let mut bin = Vec::new();
    let (mut views, mut accessors, mut meshes, mut materials, mut nodes) =
        (vec![], vec![], vec![], vec![], vec![]);

    for part in parts {
        let has_uv = part.mesh.uvs.len() == part.vert_count() && !part.mesh.uvs.is_empty();
        let has_vc =
            part.mesh.vertex_colors.len() == part.vert_count() && !part.mesh.vertex_colors.is_empty();
        let normals_split = crate::mesh::compute_part_normals(part);
        let has_slots = !part.material_slots.is_empty()
            && part.mesh.face_materials.len() == part.face_count();

        let mut slot_groups: std::collections::BTreeMap<u16, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (fi, _) in part.mesh.faces.iter().enumerate() {
            let s = if has_slots { part.mesh.face_materials[fi] } else { 0 };
            slot_groups.entry(s).or_default().push(fi);
        }

        let mut primitives = Vec::with_capacity(slot_groups.len());
        for (slot, face_idxs) in slot_groups {
            let mut positions = Vec::with_capacity(face_idxs.len() * 3);
            let mut normals = Vec::with_capacity(face_idxs.len() * 3);
            let mut uvs = if has_uv { Vec::with_capacity(face_idxs.len() * 3) } else { Vec::new() };
            let mut vcols = if has_vc { Vec::with_capacity(face_idxs.len() * 3) } else { Vec::new() };
            for fi in face_idxs {
                let face = &part.mesh.faces[fi];
                let p = part.corners(face);
                let nrms = normals_split[fi];
                for k in 0..3 {
                    positions.push(to_gltf(p[k] * factor));
                    normals.push(to_gltf(nrms[k].as_dvec3()));
                    if has_uv {
                        let uv = part.mesh.uvs[face[k] as usize];
                        uvs.push([uv[0], 1.0 - uv[1]]);
                    }
                    if has_vc {
                        vcols.push(part.mesh.vertex_colors[face[k] as usize]);
                    }
                }
            }
            let pos_acc = push_vec3_f32_opt(&mut bin, &mut views, &mut accessors, &positions);
            let nrm_acc = push_vec3_f32_opt(&mut bin, &mut views, &mut accessors, &normals);
            let mut attrs = serde_json::Map::new();
            attrs.insert("POSITION".to_string(), json!(pos_acc));
            attrs.insert("NORMAL".to_string(), json!(nrm_acc));
            if has_uv {
                let uv_acc = push_vec2_f32(&mut bin, &mut views, &mut accessors, &uvs);
                attrs.insert("TEXCOORD_0".to_string(), json!(uv_acc));
            }
            if has_vc {
                let col_acc = push_vec3_f32(&mut bin, &mut views, &mut accessors, &vcols);
                attrs.insert("COLOR_0".to_string(), json!(col_acc));
            }
            let mat_idx = materials.len();
            let mat_name = if slot == 0 {
                format!("{}_mat", part.name)
            } else {
                format!("{}_slot_{slot}_mat", part.name)
            };
            materials.push(gltf_material_from(part.slot_material(slot), mat_name));
            primitives.push(json!({"attributes": attrs, "material": mat_idx}));
        }

        meshes.push(json!({
            "name": part.name,
            "primitives": primitives
        }));
        nodes.push(json!({"name": part.name, "mesh": meshes.len() - 1}));
    }

    let roots = wire_node_hierarchy(parts, &mut nodes);
    let document = json!({
        "asset": {"version": "2.0", "generator": "NullMesh"},
        "scene": 0,
        "scenes": [{"nodes": roots}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}],
    });
    pack_glb_container(&document, bin)
}

pub fn write_glb(parts: &[Part], path: &str, factor: f64) -> Result<(), String> {
    let bytes = build_glb_bytes(parts, factor)?;
    write_file_ensuring_parent(path, &bytes)
}

fn draco_encoder_available() -> bool {
    std::process::Command::new("draco_encoder")
        .arg("-h")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok()
}

/// Writes a glTF 2.0 GLB compressed via genuine `KHR_mesh_quantization` (symmetric normalized i16
/// positions/normals clamped to `-32767..=32767`, index deduplication, optional pre-simplification).
pub fn write_compressed_glb(
    parts: &[Part],
    path: &str,
    factor: f64,
    quantize_bits: u32,
    simplify_tolerance: Option<f64>,
) -> Result<String, String> {
    if !(8..=16).contains(&quantize_bits) {
        return Err(format!("quantize_bits must be 8..=16, got {quantize_bits}"));
    }
    if let Some(tol) = simplify_tolerance {
        if !(tol.is_finite() && tol > 0.0) {
            return Err(format!("simplify_tolerance must be positive finite, got {tol:?}"));
        }
    }
    let raw_bytes = build_glb_bytes(parts, factor)?.len();

    let quant_step = (1i32 << (16 - quantize_bits)) as f32;
    let mut bin = Vec::new();
    let (mut views, mut accessors, mut meshes, mut materials, mut nodes) =
        (vec![], vec![], vec![], vec![], vec![]);
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;

    // Mesh nodes sit at `parts.len()..` when hierarchy requires separate unscaled parent transforms.
    let mut mesh_child_nodes: Vec<Value> = Vec::new();

    for part in parts {
        let owned_part;
        let active_part = if let Some(tol) = simplify_tolerance {
            match csg::decimate_mesh(part, 1.0, Some(tol)) {
                Ok((p, _)) => {
                    owned_part = p;
                    &owned_part
                }
                Err(_) => part,
            }
        } else {
            part
        };

        let normals_split = crate::mesh::compute_part_normals(active_part);
        let has_uv =
            active_part.mesh.uvs.len() == active_part.vert_count() && !active_part.mesh.uvs.is_empty();

        // Compute bounds in glTF coordinates for tight i16 normalization.
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for wp in active_part.world_positions() {
            let g = to_gltf(wp * factor);
            for k in 0..3 {
                lo[k] = lo[k].min(g[k]);
                hi[k] = hi[k].max(g[k]);
            }
        }
        let center = [
            (lo[0] + hi[0]) * 0.5,
            (lo[1] + hi[1]) * 0.5,
            (lo[2] + hi[2]) * 0.5,
        ];
        let half = [
            ((hi[0] - lo[0]) * 0.5).max(1e-7),
            ((hi[1] - lo[1]) * 0.5).max(1e-7),
            ((hi[2] - lo[2]) * 0.5).max(1e-7),
        ];

        // Deduplicate quantized vertices into indexed triangles.
        type QuantVertKey = ([i16; 3], [i16; 3], [i32; 2]);
        let mut dedup: HashMap<QuantVertKey, u32> = HashMap::new();
        let mut q_pos: Vec<[i16; 3]> = Vec::new();
        let mut q_nrm: Vec<[i16; 3]> = Vec::new();
        let mut uvs: Vec<[f32; 2]> = Vec::new();
        let mut indices: Vec<u32> = Vec::with_capacity(active_part.face_count() * 3);

        for (fi, face) in active_part.mesh.faces.iter().enumerate() {
            let corners = active_part.corners(face);
            let nrms = normals_split[fi];
            for k in 0..3 {
                let g = to_gltf(corners[k] * factor);
                let qp = [0, 1, 2].map(|c| {
                    let norm = ((g[c] - center[c]) / half[c]).clamp(-1.0, 1.0);
                    (((norm * 32767.0) / quant_step).round() * quant_step)
                        .clamp(-32767.0, 32767.0) as i16
                });
                let gn = to_gltf(nrms[k].as_dvec3());
                // Leaf node applies non-uniform scale = half; glTF viewers transform normals by
                // (S^-1)^T, so pre-multiply by half and renormalize to preserve world normals.
                let sn = [gn[0] * half[0], gn[1] * half[1], gn[2] * half[2]];
                let sn_len = (sn[0] * sn[0] + sn[1] * sn[1] + sn[2] * sn[2]).sqrt();
                let ln = if sn_len > 1e-12 {
                    [sn[0] / sn_len, sn[1] / sn_len, sn[2] / sn_len]
                } else {
                    gn
                };
                let qn = [0, 1, 2].map(|c| {
                    (ln[c].clamp(-1.0, 1.0) * 32767.0)
                        .round()
                        .clamp(-32767.0, 32767.0) as i16
                });
                let uv = if has_uv {
                    let u = active_part.mesh.uvs[face[k] as usize];
                    [u[0], 1.0 - u[1]]
                } else {
                    [0.0, 0.0]
                };
                let uv_key = [(uv[0] * 10000.0).round() as i32, (uv[1] * 10000.0).round() as i32];
                let idx = *dedup.entry((qp, qn, uv_key)).or_insert_with(|| {
                    let id = q_pos.len() as u32;
                    q_pos.push(qp);
                    q_nrm.push(qn);
                    if has_uv {
                        uvs.push(uv);
                    }
                    id
                });
                indices.push(idx);
            }
        }
        total_verts += q_pos.len();
        total_tris += active_part.face_count();

        // Pack normalized i16 VEC3 positions with 8-byte stride (4th i16 = 0 pad for 4-byte alignment).
        bin.resize(bin.len().next_multiple_of(4), 0);
        let pos_off = bin.len();
        let (mut p_min, mut p_max) = ([i16::MAX; 3], [i16::MIN; 3]);
        for p in &q_pos {
            for k in 0..3 {
                p_min[k] = p_min[k].min(p[k]);
                p_max[k] = p_max[k].max(p[k]);
                bin.extend_from_slice(&p[k].to_le_bytes());
            }
            bin.extend_from_slice(&0i16.to_le_bytes());
        }
        views.push(json!({
            "buffer": 0,
            "byteOffset": pos_off,
            "byteLength": bin.len() - pos_off,
            "byteStride": 8,
            "target": 34962
        }));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": views.len() - 1,
            "componentType": 5122,
            "normalized": true,
            "count": q_pos.len(),
            "type": "VEC3",
            "min": p_min,
            "max": p_max
        }));

        // Pack normalized i16 VEC3 normals with 8-byte stride.
        let nrm_off = bin.len();
        for n in &q_nrm {
            for &val in n {
                bin.extend_from_slice(&val.to_le_bytes());
            }
            bin.extend_from_slice(&0i16.to_le_bytes());
        }
        views.push(json!({
            "buffer": 0,
            "byteOffset": nrm_off,
            "byteLength": bin.len() - nrm_off,
            "byteStride": 8,
            "target": 34962
        }));
        let nrm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": views.len() - 1,
            "componentType": 5122,
            "normalized": true,
            "count": q_nrm.len(),
            "type": "VEC3"
        }));

        let mut attrs = serde_json::Map::new();
        attrs.insert("POSITION".to_string(), json!(pos_acc));
        attrs.insert("NORMAL".to_string(), json!(nrm_acc));
        if has_uv {
            let uv_acc = push_vec2_f32(&mut bin, &mut views, &mut accessors, &uvs);
            attrs.insert("TEXCOORD_0".to_string(), json!(uv_acc));
        }

        // Pack u16 or u32 indices.
        bin.resize(bin.len().next_multiple_of(4), 0);
        let idx_off = bin.len();
        let use_u16 = q_pos.len() <= 65535;
        if use_u16 {
            for &ix in &indices {
                bin.extend_from_slice(&(ix as u16).to_le_bytes());
            }
        } else {
            for &ix in &indices {
                bin.extend_from_slice(&ix.to_le_bytes());
            }
        }
        views.push(json!({
            "buffer": 0,
            "byteOffset": idx_off,
            "byteLength": bin.len() - idx_off,
            "target": 34963
        }));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": views.len() - 1,
            "componentType": if use_u16 { 5123 } else { 5125 },
            "count": indices.len(),
            "type": "SCALAR"
        }));

        let mat_idx = materials.len();
        materials.push(part_gltf_material(active_part));
        let mesh_idx = meshes.len();
        meshes.push(json!({
            "name": active_part.name,
            "primitives": [{
                "attributes": attrs,
                "indices": idx_acc,
                "material": mat_idx
            }]
        }));
        // Place transform on a leaf mesh node so parent hierarchy nodes remain unscaled.
        let child_node_idx = parts.len() + mesh_child_nodes.len();
        mesh_child_nodes.push(json!({
            "name": format!("{}_geom", active_part.name),
            "mesh": mesh_idx,
            "translation": center,
            "scale": half
        }));
        nodes.push(json!({"name": active_part.name, "children": [child_node_idx]}));
    }

    let roots = wire_node_hierarchy(parts, &mut nodes);
    // Merge mesh_child_nodes into parent `children` arrays cleanly.
    for (i, _) in parts.iter().enumerate() {
        if let Some(arr) = nodes[i].get_mut("children").and_then(|v| v.as_array_mut()) {
            let geom_id = parts.len() + i;
            if !arr.iter().any(|v| v.as_u64() == Some(geom_id as u64)) {
                arr.push(json!(geom_id));
            }
        }
    }
    nodes.extend(mesh_child_nodes);

    let document = json!({
        "asset": {"version": "2.0", "generator": "NullMesh"},
        "extensionsUsed": ["KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "scene": 0,
        "scenes": [{"nodes": roots}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}],
    });
    let compressed = pack_glb_container(&document, bin)?;
    let compressed_bytes = compressed.len();
    write_file_ensuring_parent(path, &compressed)?;
    let ratio = if raw_bytes > 0 {
        (compressed_bytes as f64 / raw_bytes as f64 * 10000.0).round() / 10000.0
    } else {
        1.0
    };
    serde_json::to_string(&json!({
        "type": "compressed_glb",
        "path": path,
        "raw_bytes": raw_bytes,
        "compressed_bytes": compressed_bytes,
        "ratio": ratio,
        "quantize_bits": quantize_bits,
        "simplify_tolerance": simplify_tolerance,
        "draco_available": draco_encoder_available(),
        "method": "KHR_mesh_quantization",
        "parts": parts.len(),
        "vertices": total_verts,
        "triangles": total_tris,
    }))
    .map_err(|e| e.to_string())
}

fn usd_ident(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if s.is_empty() || s.as_bytes()[0].is_ascii_digit() {
        s.insert(0, '_');
    }
    s
}

/// Writes a spec-compliant Pixar OpenUSD ASCII (`.usda`) scene with materials, normals, UVs, colors, and hierarchy.
pub fn write_usd(parts: &[Part], path: &str, factor: f64) -> Result<String, String> {
    if !(factor.is_finite() && factor > 0.0) {
        return Err(format!("USD scale factor must be positive finite, got {factor:?}"));
    }
    let mut out = String::with_capacity(8192);
    let _ = writeln!(out, "#usda 1.0");
    let _ = writeln!(out, "(");
    let _ = writeln!(out, "    doc = \"Exported by NullMesh\"");
    let _ = writeln!(out, "    metersPerUnit = 1.0");
    let _ = writeln!(out, "    upAxis = \"Z\"");
    let _ = writeln!(out, "    defaultPrim = \"World\"");
    let _ = writeln!(out, ")\n");
    let _ = writeln!(out, "def Xform \"World\" (");
    let _ = writeln!(out, "    kind = \"assembly\"");
    let _ = writeln!(out, ")\n{{");

    // Materials scope.
    let _ = writeln!(out, "    def Scope \"Materials\"");
    let _ = writeln!(out, "    {{");
    for (pi, part) in parts.iter().enumerate() {
        let m = &part.material;
        let mid = format!("Mat_{pi}_{}", usd_ident(&part.name));
        let _ = writeln!(out, "        def Material \"{mid}\"");
        let _ = writeln!(out, "        {{");
        let _ = writeln!(
            out,
            "            token outputs:surface.connect = </World/Materials/{mid}/PreviewSurface.outputs:surface>"
        );
        let _ = writeln!(out, "            def Shader \"PreviewSurface\"");
        let _ = writeln!(out, "            {{");
        let _ = writeln!(out, "                uniform token info:id = \"UsdPreviewSurface\"");
        let _ = writeln!(
            out,
            "                color3f inputs:diffuseColor = ({:.5}, {:.5}, {:.5})",
            m.base_color[0], m.base_color[1], m.base_color[2]
        );
        let _ = writeln!(out, "                float inputs:metallic = {:.5}", m.metallic);
        let _ = writeln!(out, "                float inputs:roughness = {:.5}", m.roughness);
        let _ = writeln!(out, "                float inputs:opacity = {:.5}", m.opacity);
        let _ = writeln!(out, "                float inputs:ior = {:.5}", m.ior);
        if m.emissive_strength > 0.0 {
            let _ = writeln!(
                out,
                "                color3f inputs:emissiveColor = ({:.5}, {:.5}, {:.5})",
                m.emissive_color[0] * m.emissive_strength,
                m.emissive_color[1] * m.emissive_strength,
                m.emissive_color[2] * m.emissive_strength,
            );
        }
        let _ = writeln!(out, "                token outputs:surface");
        let _ = writeln!(out, "            }}");
        let _ = writeln!(out, "        }}");
    }
    let _ = writeln!(out, "    }}\n");

    let (children, roots) = build_acyclic_parent_map(parts);

    let mut total_verts = 0usize;
    let mut total_faces = 0usize;

    fn emit_usd_part(
        idx: usize,
        parts: &[Part],
        children: &HashMap<usize, Vec<usize>>,
        factor: f64,
        indent: usize,
        out: &mut String,
    ) {
        let pad = "    ".repeat(indent);
        let p = &parts[idx];
        let id = usd_ident(&p.name);
        let mat_id = format!("Mat_{idx}_{id}");
        let (lo, hi) = p.bounds();
        let lo_s = lo * factor;
        let hi_s = hi * factor;
        let _ = writeln!(
            out,
            "{pad}def Mesh \"{id}\" (prepend apiSchemas = [\"MaterialBindingAPI\"])"
        );
        let _ = writeln!(out, "{pad}{{");
        let _ = writeln!(
            out,
            "{pad}    float3[] extent = [({:.6}, {:.6}, {:.6}), ({:.6}, {:.6}, {:.6})]",
            lo_s.x, lo_s.y, lo_s.z, hi_s.x, hi_s.y, hi_s.z
        );
        let counts: Vec<&str> = vec!["3"; p.face_count()];
        let _ = writeln!(out, "{pad}    int[] faceVertexCounts = [{}]", counts.join(", "));
        let idxs: Vec<String> = p.mesh.faces.iter().flatten().map(|i| i.to_string()).collect();
        let _ = writeln!(out, "{pad}    int[] faceVertexIndices = [{}]", idxs.join(", "));
        let pts: Vec<String> = p
            .world_positions()
            .map(|v| {
                let s = v * factor;
                format!("({:.6}, {:.6}, {:.6})", s.x, s.y, s.z)
            })
            .collect();
        let _ = writeln!(out, "{pad}    point3f[] points = [{}]", pts.join(", "));

        let nrms = crate::mesh::compute_part_normals(p);
        let nrm_strs: Vec<String> = nrms
            .iter()
            .flatten()
            .map(|n| format!("({:.5}, {:.5}, {:.5})", n.x, n.y, n.z))
            .collect();
        let _ = writeln!(
            out,
            "{pad}    normal3f[] normals = [{}] (interpolation = \"faceVarying\")",
            nrm_strs.join(", ")
        );
        if p.mesh.uvs.len() == p.vert_count() && !p.mesh.uvs.is_empty() {
            let uv_strs: Vec<String> = p
                .mesh
                .uvs
                .iter()
                .map(|uv| format!("({:.5}, {:.5})", uv[0], uv[1]))
                .collect();
            let _ = writeln!(
                out,
                "{pad}    texCoord2f[] primvars:st = [{}] (interpolation = \"vertex\")",
                uv_strs.join(", ")
            );
        }
        if p.mesh.vertex_colors.len() == p.vert_count() && !p.mesh.vertex_colors.is_empty() {
            let c_strs: Vec<String> = p
                .mesh
                .vertex_colors
                .iter()
                .map(|c| format!("({:.5}, {:.5}, {:.5})", c[0], c[1], c[2]))
                .collect();
            let _ = writeln!(
                out,
                "{pad}    color3f[] primvars:displayColor = [{}] (interpolation = \"vertex\")",
                c_strs.join(", ")
            );
        }
        let _ = writeln!(
            out,
            "{pad}    rel material:binding = </World/Materials/{mat_id}>"
        );
        if let Some(kids) = children.get(&idx) {
            for &kid in kids {
                emit_usd_part(kid, parts, children, factor, indent + 1, out);
            }
        }
        let _ = writeln!(out, "{pad}}}");
    }

    for &root in &roots {
        emit_usd_part(root, parts, &children, factor, 1, &mut out);
    }
    for p in parts {
        total_verts += p.vert_count();
        total_faces += p.face_count();
    }
    let _ = writeln!(out, "}}");

    let bytes = out.len();
    write_file_ensuring_parent(path, out.as_bytes())?;
    serde_json::to_string(&json!({
        "type": "usd",
        "path": path,
        "format": "usda",
        "bytes": bytes,
        "parts": parts.len(),
        "vertex_count": total_verts,
        "face_count": total_faces,
    }))
    .map_err(|e| e.to_string())
}

fn fbx_safe_name(name: &str) -> String {
    name.chars()
        .map(|c| if c == '"' || c == '\r' || c == '\n' || c == '\0' { '_' } else { c })
        .collect()
}

/// Writes a genuine FBX 7.4 ASCII scene file with geometry, normals, UVs, materials, and hierarchy.
pub fn write_fbx(parts: &[Part], path: &str, factor: f64) -> Result<String, String> {
    if !(factor.is_finite() && factor > 0.0) {
        return Err(format!("FBX scale factor must be positive finite, got {factor:?}"));
    }
    let mut out = String::with_capacity(8192);
    let _ = writeln!(out, "; FBX 7.4.0 project file exported by NullMesh");
    let _ = writeln!(out, "FBXHeaderExtension:  {{");
    let _ = writeln!(out, "\tFBXHeaderVersion: 1003");
    let _ = writeln!(out, "\tFBXVersion: 7400");
    let _ = writeln!(out, "\tCreator: \"NullMesh\"");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out, "GlobalSettings:  {{");
    let _ = writeln!(out, "\tVersion: 1000");
    let _ = writeln!(out, "\tProperties70:  {{");
    let _ = writeln!(out, "\t\tP: \"UpAxis\", \"int\", \"Integer\", \"\",2");
    let _ = writeln!(out, "\t\tP: \"UpAxisSign\", \"int\", \"Integer\", \"\",1");
    let _ = writeln!(out, "\t\tP: \"FrontAxis\", \"int\", \"Integer\", \"\",1");
    let _ = writeln!(out, "\t\tP: \"FrontAxisSign\", \"int\", \"Integer\", \"\",-1");
    let _ = writeln!(out, "\t\tP: \"CoordAxis\", \"int\", \"Integer\", \"\",0");
    let _ = writeln!(out, "\t\tP: \"CoordAxisSign\", \"int\", \"Integer\", \"\",1");
    let _ = writeln!(out, "\t\tP: \"OriginalUpAxis\", \"int\", \"Integer\", \"\",2");
    let _ = writeln!(out, "\t\tP: \"OriginalUpAxisSign\", \"int\", \"Integer\", \"\",1");
    let _ = writeln!(out, "\t\tP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",100");
    let _ = writeln!(out, "\t}}");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out, "Definitions:  {{");
    let _ = writeln!(out, "\tVersion: 100");
    let _ = writeln!(out, "\tCount: {}", parts.len() * 3 + 1);
    let _ = writeln!(out, "\tObjectType: \"GlobalSettings\" {{ Count: 1 }}");
    let _ = writeln!(out, "\tObjectType: \"Geometry\" {{ Count: {} }}", parts.len());
    let _ = writeln!(out, "\tObjectType: \"Model\" {{ Count: {} }}", parts.len());
    let _ = writeln!(out, "\tObjectType: \"Material\" {{ Count: {} }}", parts.len());
    let _ = writeln!(out, "}}");
    let _ = writeln!(out, "Objects:  {{");

    let mut total_verts = 0usize;
    let mut total_faces = 0usize;

    for (pi, part) in parts.iter().enumerate() {
        let geom_id = 1000 + pi as u64 * 3;
        let model_id = geom_id + 1;
        let mat_id = geom_id + 2;
        total_verts += part.vert_count();
        total_faces += part.face_count();

        let verts: Vec<String> = part
            .world_positions()
            .flat_map(|p| {
                let s = p * factor;
                [format!("{:.6}", s.x), format!("{:.6}", s.y), format!("{:.6}", s.z)]
            })
            .collect();
        let poly_idx: Vec<String> = part
            .mesh
            .faces
            .iter()
            .flat_map(|&[a, b, c]| [a.to_string(), b.to_string(), (-(c as i64) - 1).to_string()])
            .collect();
        let nrms = crate::mesh::compute_part_normals(part);
        let nrm_vals: Vec<String> = nrms
            .iter()
            .flatten()
            .flat_map(|n| [format!("{:.5}", n.x), format!("{:.5}", n.y), format!("{:.5}", n.z)])
            .collect();

        let safe_name = fbx_safe_name(&part.name);
        let _ = writeln!(out, "\tGeometry: {geom_id}, \"Geometry::{safe_name}\", \"Mesh\" {{");
        let _ = writeln!(out, "\t\tVertices: *{} {{ a: {} }}", verts.len(), verts.join(","));
        let _ = writeln!(
            out,
            "\t\tPolygonVertexIndex: *{} {{ a: {} }}",
            poly_idx.len(),
            poly_idx.join(",")
        );
        let _ = writeln!(out, "\t\tGeometryVersion: 124");
        let _ = writeln!(out, "\t\tLayerElementNormal: 0 {{");
        let _ = writeln!(out, "\t\t\tVersion: 101");
        let _ = writeln!(out, "\t\t\tMappingInformationType: \"ByPolygonVertex\"");
        let _ = writeln!(out, "\t\t\tReferenceInformationType: \"Direct\"");
        let _ = writeln!(out, "\t\t\tNormals: *{} {{ a: {} }}", nrm_vals.len(), nrm_vals.join(","));
        let _ = writeln!(out, "\t\t}}");
        let has_uv = part.mesh.uvs.len() == part.vert_count() && !part.mesh.uvs.is_empty();
        if has_uv {
            let uv_vals: Vec<String> = part
                .mesh
                .uvs
                .iter()
                .flat_map(|uv| [format!("{:.5}", uv[0]), format!("{:.5}", uv[1])])
                .collect();
            let uv_idx: Vec<String> = part.mesh.faces.iter().flatten().map(|i| i.to_string()).collect();
            let _ = writeln!(out, "\t\tLayerElementUV: 0 {{");
            let _ = writeln!(out, "\t\t\tVersion: 101");
            let _ = writeln!(out, "\t\t\tMappingInformationType: \"ByPolygonVertex\"");
            let _ = writeln!(out, "\t\t\tReferenceInformationType: \"IndexToDirect\"");
            let _ = writeln!(out, "\t\t\tUV: *{} {{ a: {} }}", uv_vals.len(), uv_vals.join(","));
            let _ = writeln!(out, "\t\t\tUVIndex: *{} {{ a: {} }}", uv_idx.len(), uv_idx.join(","));
            let _ = writeln!(out, "\t\t}}");
        }
        let _ = writeln!(out, "\t\tLayerElementMaterial: 0 {{");
        let _ = writeln!(out, "\t\t\tVersion: 101");
        let _ = writeln!(out, "\t\t\tMappingInformationType: \"AllSame\"");
        let _ = writeln!(out, "\t\t\tReferenceInformationType: \"IndexToDirect\"");
        let _ = writeln!(out, "\t\t\tMaterials: *1 {{ a: 0 }}");
        let _ = writeln!(out, "\t\t}}");
        let _ = writeln!(out, "\t\tLayer: 0 {{");
        let _ = writeln!(out, "\t\t\tVersion: 100");
        let _ = writeln!(out, "\t\t\tLayerElement: {{ Type: \"LayerElementNormal\", TypedIndex: 0 }}");
        if has_uv {
            let _ = writeln!(out, "\t\t\tLayerElement: {{ Type: \"LayerElementUV\", TypedIndex: 0 }}");
        }
        let _ = writeln!(out, "\t\t\tLayerElement: {{ Type: \"LayerElementMaterial\", TypedIndex: 0 }}");
        let _ = writeln!(out, "\t\t}}");
        let _ = writeln!(out, "\t}}");

        let _ = writeln!(out, "\tModel: {model_id}, \"Model::{safe_name}\", \"Mesh\" {{");
        let _ = writeln!(out, "\t\tVersion: 232");
        let _ = writeln!(out, "\t\tProperties70: {{");
        let _ = writeln!(out, "\t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",0,0,0");
        let _ = writeln!(out, "\t\t\tP: \"Lcl Rotation\", \"Lcl Rotation\", \"\", \"A\",0,0,0");
        let _ = writeln!(out, "\t\t\tP: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",1,1,1");
        let _ = writeln!(out, "\t\t}}");
        let _ = writeln!(out, "\t\tShading: T");
        let _ = writeln!(out, "\t\tCulling: \"CullingOff\"");
        let _ = writeln!(out, "\t}}");

        let m = &part.material;
        let _ = writeln!(out, "\tMaterial: {mat_id}, \"Material::{safe_name}_mat\", \"\" {{");
        let _ = writeln!(out, "\t\tVersion: 102");
        let _ = writeln!(out, "\t\tShadingModel: \"phong\"");
        let _ = writeln!(out, "\t\tProperties70: {{");
        let _ = writeln!(
            out,
            "\t\t\tP: \"DiffuseColor\", \"Color\", \"\", \"A\",{:.5},{:.5},{:.5}",
            m.base_color[0], m.base_color[1], m.base_color[2]
        );
        let _ = writeln!(
            out,
            "\t\t\tP: \"EmissiveColor\", \"Color\", \"\", \"A\",{:.5},{:.5},{:.5}",
            m.emissive_color[0] * m.emissive_strength,
            m.emissive_color[1] * m.emissive_strength,
            m.emissive_color[2] * m.emissive_strength
        );
        let _ = writeln!(out, "\t\t\tP: \"Opacity\", \"double\", \"Number\", \"\",{:.5}", m.opacity);
        let _ = writeln!(
            out,
            "\t\t\tP: \"Shininess\", \"double\", \"Number\", \"\",{:.5}",
            ((1.0 - m.roughness) * 100.0).max(1.0)
        );
        let _ = writeln!(out, "\t\t}}");
        let _ = writeln!(out, "\t}}");
    }
    let _ = writeln!(out, "}}");

    let (fbx_children, _) = build_acyclic_parent_map(parts);
    let mut fbx_parent_of: Vec<Option<usize>> = vec![None; parts.len()];
    for (pi, kids) in fbx_children {
        for kid in kids {
            fbx_parent_of[kid] = Some(pi);
        }
    }
    let _ = writeln!(out, "Connections:  {{");
    for (pi, _) in parts.iter().enumerate() {
        let geom_id = 1000 + pi as u64 * 3;
        let model_id = geom_id + 1;
        let mat_id = geom_id + 2;
        let parent_id = fbx_parent_of[pi]
            .map(|pidx| 1000 + pidx as u64 * 3 + 1)
            .unwrap_or(0);
        let _ = writeln!(out, "\tC: \"OO\",{model_id},{parent_id}");
        let _ = writeln!(out, "\tC: \"OO\",{geom_id},{model_id}");
        let _ = writeln!(out, "\tC: \"OO\",{mat_id},{model_id}");
    }
    let _ = writeln!(out, "}}");

    let bytes = out.len();
    write_file_ensuring_parent(path, out.as_bytes())?;
    serde_json::to_string(&json!({
        "type": "fbx",
        "path": path,
        "format": "fbx_7.4_ascii",
        "bytes": bytes,
        "parts": parts.len(),
        "vertex_count": total_verts,
        "face_count": total_faces,
    }))
    .map_err(|e| e.to_string())
}

pub fn write_stl(parts: &[Part], path: &str, factor: f64) -> Result<(), String> {
    if !(factor.is_finite() && factor > 0.0) {
        return Err(format!("STL scale factor must be positive finite, got {factor:?}"));
    }
    let count: usize = parts.iter().map(Part::face_count).sum();
    let count = u32::try_from(count).map_err(|_| "too many triangles for STL".to_string())?;
    let mut out = vec![0u8; 80];
    out.extend_from_slice(&count.to_le_bytes());
    for part in parts {
        for face in &part.mesh.faces {
            let p = part.corners(face).map(|v| v * factor);
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            for c in [n, p[0], p[1], p[2]].iter().flat_map(|v| v.as_vec3().to_array()) {
                out.extend_from_slice(&c.to_le_bytes());
            }
            out.extend_from_slice(&[0, 0]);
        }
    }
    write_file_ensuring_parent(path, &out)
}

/// Writes a Wavefront `.obj` mesh (and optional sibling `.mtl` file) honoring
/// `compute_part_normals`, UVs, multi-material slots, and texture map paths.
pub fn write_obj(parts: &[Part], path: &str, factor: f64, write_mtl: bool) -> Result<String, String> {
    if !(factor.is_finite() && factor > 0.0) {
        return Err(format!("OBJ scale factor must be positive finite, got {factor:?}"));
    }
    let obj_path = std::path::Path::new(path);
    if let Some(parent) = obj_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create directory for '{path}': {e}"))?;
        }
    }
    let mtl_path_opt = if write_mtl {
        Some(obj_path.with_extension("mtl"))
    } else {
        None
    };

    let mut obj = String::with_capacity(8192);
    let mut mtl = String::with_capacity(2048);
    let _ = writeln!(obj, "# Exported by NullMesh");
    if let Some(ref mp) = mtl_path_opt {
        if let Some(fname) = mp.file_name().and_then(|s| s.to_str()) {
            let _ = writeln!(obj, "mtllib {fname}");
        }
    }

    let mut v_off = 1usize;
    let mut vt_off = 1usize;
    let mut vn_off = 1usize;
    let mut total_verts = 0usize;
    let mut total_faces = 0usize;
    let mut total_mats = 0usize;

    for (pi, part) in parts.iter().enumerate() {
        let p_id = sanitize_filename(&part.name);
        let _ = writeln!(obj, "o {p_id}");
        for wp in part.world_positions() {
            let s = wp * factor;
            let _ = writeln!(obj, "v {:.6} {:.6} {:.6}", s.x, s.y, s.z);
        }
        let has_uv = part.mesh.uvs.len() == part.vert_count() && !part.mesh.uvs.is_empty();
        if has_uv {
            for uv in &part.mesh.uvs {
                let _ = writeln!(obj, "vt {:.6} {:.6}", uv[0], uv[1]);
            }
        }
        let nrms = crate::mesh::compute_part_normals(part);
        for tri_n in &nrms {
            for n in tri_n {
                let _ = writeln!(obj, "vn {:.6} {:.6} {:.6}", n.x, n.y, n.z);
            }
        }

        let has_slots = !part.material_slots.is_empty()
            && part.mesh.face_materials.len() == part.face_count();
        let slot_count = if has_slots { part.material_slots.len() + 1 } else { 1 };
        let mut emitted_slots = std::collections::BTreeSet::new();
        if has_slots {
            for &s in &part.mesh.face_materials {
                emitted_slots.insert(s.min((slot_count - 1) as u16));
            }
        } else if part.face_count() > 0 {
            emitted_slots.insert(0);
        }
        for &slot in &emitted_slots {
            let m = part.slot_material(slot);
            let mname = format!("mat_{pi}_{slot}_{p_id}");
            total_mats += 1;
            let _ = writeln!(mtl, "newmtl {mname}");
            let _ = writeln!(
                mtl,
                "Kd {:.5} {:.5} {:.5}",
                m.base_color[0], m.base_color[1], m.base_color[2]
            );
            let spec = 0.04 + 0.96 * m.metallic.clamp(0.0, 1.0);
            let _ = writeln!(
                mtl,
                "Ks {:.5} {:.5} {:.5}",
                spec * (1.0 - m.metallic + m.metallic * m.base_color[0]),
                spec * (1.0 - m.metallic + m.metallic * m.base_color[1]),
                spec * (1.0 - m.metallic + m.metallic * m.base_color[2]),
            );
            let _ = writeln!(mtl, "Pm {:.5}", m.metallic.clamp(0.0, 1.0));
            let _ = writeln!(mtl, "Pr {:.5}", m.roughness.clamp(0.02, 1.0));
            let r = m.roughness.clamp(0.02, 1.0);
            let ns = (2.0 / (r * r * r * r) - 2.0).clamp(1.0, 1000.0);
            let _ = writeln!(mtl, "Ns {ns:.3}");
            let _ = writeln!(mtl, "d {:.5}", m.opacity.clamp(0.0, 1.0));
            let _ = writeln!(mtl, "Ni {:.5}", m.ior.clamp(1.0, 3.0));
            if m.emissive_strength > 0.0 {
                let _ = writeln!(
                    mtl,
                    "Ke {:.5} {:.5} {:.5}",
                    m.emissive_color[0] * m.emissive_strength,
                    m.emissive_color[1] * m.emissive_strength,
                    m.emissive_color[2] * m.emissive_strength,
                );
            }
            let _ = writeln!(mtl, "illum 2");
            if let Some(ref p) = m.albedo_tex_path {
                let _ = writeln!(mtl, "map_Kd {p}");
            }
            if let Some(ref p) = m.roughness_tex_path {
                let _ = writeln!(mtl, "map_Pr {p}");
            }
            if let Some(ref p) = m.metallic_tex_path {
                let _ = writeln!(mtl, "map_Pm {p}");
            }
            if let Some(ref p) = m.normal_tex_path {
                let _ = writeln!(mtl, "map_Bump {p}");
            }
            let _ = writeln!(mtl);
        }

        let mut active_slot: Option<u16> = None;
        for (fi, f) in part.mesh.faces.iter().enumerate() {
            let slot = if has_slots {
                part.mesh.face_materials[fi].min((slot_count - 1) as u16)
            } else {
                0
            };
            if write_mtl && active_slot != Some(slot) {
                let _ = writeln!(obj, "usemtl mat_{pi}_{slot}_{p_id}");
                active_slot = Some(slot);
            }
            let ni0 = vn_off + fi * 3;
            if has_uv {
                let _ = writeln!(
                    obj,
                    "f {}/{}/{} {}/{}/{} {}/{}/{}",
                    v_off + f[0] as usize,
                    vt_off + f[0] as usize,
                    ni0,
                    v_off + f[1] as usize,
                    vt_off + f[1] as usize,
                    ni0 + 1,
                    v_off + f[2] as usize,
                    vt_off + f[2] as usize,
                    ni0 + 2,
                );
            } else {
                let _ = writeln!(
                    obj,
                    "f {}//{} {}//{} {}//{}",
                    v_off + f[0] as usize,
                    ni0,
                    v_off + f[1] as usize,
                    ni0 + 1,
                    v_off + f[2] as usize,
                    ni0 + 2,
                );
            }
        }

        v_off += part.vert_count();
        if has_uv {
            vt_off += part.vert_count();
        }
        vn_off += part.face_count() * 3;
        total_verts += part.vert_count();
        total_faces += part.face_count();
    }

    std::fs::write(obj_path, obj.as_bytes()).map_err(|e| format!("cannot write '{path}': {e}"))?;
    let mtl_str = if let Some(mp) = mtl_path_opt {
        let s = mp.to_string_lossy().into_owned();
        std::fs::write(&mp, mtl.as_bytes()).map_err(|e| format!("cannot write '{s}': {e}"))?;
        Value::String(s)
    } else {
        Value::Null
    };

    serde_json::to_string(&json!({
        "type": "obj",
        "path": path,
        "mtl_path": mtl_str,
        "parts": parts.len(),
        "vertices": total_verts,
        "faces": total_faces,
        "materials": total_mats,
    }))
    .map_err(|e| e.to_string())
}

/// Averages equal-sized RGB24 frames (used by multi-subframe motion blur accumulation).
pub fn blend_rgb24_frames(frames: &[Vec<u8>]) -> Result<Vec<u8>, String> {
    if frames.is_empty() {
        return Err("blend_rgb24_frames requires at least one frame".to_string());
    }
    let len = frames[0].len();
    if len == 0 || !len.is_multiple_of(3) {
        return Err(format!("RGB24 frame length must be a positive multiple of 3, got {len}"));
    }
    for (i, f) in frames.iter().enumerate() {
        if f.len() != len {
            return Err(format!(
                "frame {i} length {} does not match frame 0 length {len}",
                f.len()
            ));
        }
    }
    let n = frames.len() as u64;
    let half = n / 2;
    let mut out = vec![0u8; len];
    for (i, dst) in out.iter_mut().enumerate() {
        let mut sum = 0u64;
        for f in frames {
            sum += u64::from(f[i]);
        }
        *dst = ((sum + half) / n).min(255) as u8;
    }
    Ok(out)
}

fn sanitize_filename(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    if s.is_empty() { "part".to_string() } else { s }
}

/// Write one part as a little-endian binary triangle PLY in Z-up coordinates.
pub fn write_part_ply(part: &Part, path: &str, factor: f64) -> Result<(), String> {
    if !(factor.is_finite() && factor > 0.0) {
        return Err(format!("PLY scale factor must be positive finite, got {factor:?}"));
    }
    let face_count = part.face_count();
    let vert_count = face_count * 3;
    let normals =
        crate::mesh::compute_part_normals(part);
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
    for (fi, face) in part.mesh.faces.iter().enumerate() {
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
    write_file_ensuring_parent(path, &out)
}

pub fn export_part_plys(parts: &[Part], dir: &str, factor: f64) -> Result<String, String> {
    if !(factor.is_finite() && factor > 0.0) {
        return Err(format!("PLY scale factor must be positive and finite, got {factor:?}"));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create directory '{dir}': {e}"))?;
    let base_dir = std::path::Path::new(dir);
    let mut manifest = Vec::with_capacity(parts.len());
    for (idx, part) in parts.iter().enumerate() {
        if part.mesh.faces.is_empty() {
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
            "vertex_count": part.face_count() * 3,
            "face_count": part.face_count(),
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

fn heatmap_rgb(t: f32) -> [u8; 3] {
    let c = t.clamp(0.0, 1.0);
    let (r, g, b) = if c <= 0.0 {
        (0.02, 0.03, 0.07)
    } else if c < 0.3 {
        let u = c / 0.3;
        (0.02 + 0.10 * u, 0.03 + 0.38 * u, 0.07 + 0.85 * u)
    } else if c < 0.6 {
        let u = (c - 0.3) / 0.3;
        (0.12 + 0.82 * u, 0.41 - 0.25 * u, 0.92 - 0.35 * u)
    } else if c < 0.85 {
        let u = (c - 0.6) / 0.25;
        (0.94 + 0.06 * u, 0.16 + 0.52 * u, 0.57 - 0.52 * u)
    } else {
        let u = (c - 0.85) / 0.15;
        (1.0, 0.68 + 0.32 * u, 0.05 + 0.65 * u)
    };
    [
        (r * 255.0).round().clamp(0.0, 255.0) as u8,
        (g * 255.0).round().clamp(0.0, 255.0) as u8,
        (b * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

pub fn compare_render(
    path_a: &str,
    path_b: &str,
    diff_out: Option<&str>,
) -> Result<String, String> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::{ExtendedColorType, ImageEncoder, ImageReader};

    let img_a = ImageReader::open(path_a)
        .map_err(|e| format!("cannot open '{path_a}': {e}"))?
        .decode()
        .map_err(|e| format!("cannot decode '{path_a}': {e}"))?
        .to_rgb8();
    let img_b = ImageReader::open(path_b)
        .map_err(|e| format!("cannot open '{path_b}': {e}"))?
        .decode()
        .map_err(|e| format!("cannot decode '{path_b}': {e}"))?
        .to_rgb8();

    let (wa, ha) = img_a.dimensions();
    let (wb, hb) = img_b.dimensions();
    if (wa, ha) != (wb, hb) {
        return Err(format!("image dimensions mismatch: {wa}x{ha} vs {wb}x{hb}"));
    }

    let raw_a = img_a.as_raw();
    let raw_b = img_b.as_raw();
    let total_pixels = (u64::from(wa) * u64::from(ha)).max(1);
    let mut sum_sq: f64 = 0.0;
    let mut max_diff: u8 = 0;
    let mut changed_pixels: u64 = 0;
    let mut heat = diff_out.map(|_| Vec::with_capacity((total_pixels * 3) as usize));

    for (pa, pb) in raw_a.as_chunks::<3>().0.iter().zip(raw_b.as_chunks::<3>().0.iter()) {
        let dr = pa[0].abs_diff(pb[0]);
        let dg = pa[1].abs_diff(pb[1]);
        let db = pa[2].abs_diff(pb[2]);
        sum_sq += f64::from(dr) * f64::from(dr)
            + f64::from(dg) * f64::from(dg)
            + f64::from(db) * f64::from(db);
        let pmax = dr.max(dg).max(db);
        if pmax > max_diff {
            max_diff = pmax;
        }
        if pmax > 0 {
            changed_pixels += 1;
        }
        if let Some(ref mut buf) = heat {
            let mag = (f32::from(pmax) * 4.0 / 255.0).clamp(0.0, 1.0);
            buf.extend_from_slice(&heatmap_rgb(mag));
        }
    }

    let mse = sum_sq / (total_pixels as f64 * 3.0);
    let rmse = mse.sqrt();
    let nrmse = rmse / 255.0;
    let identical = rmse == 0.0;
    let psnr_db = if identical {
        Value::Null
    } else {
        let p = 20.0 * (255.0 / rmse).log10();
        json!((p * 1000.0).round() / 1000.0)
    };
    let changed_pct = (100.0 * changed_pixels as f64 / total_pixels as f64 * 1000.0).round() / 1000.0;

    let mut result = json!({
        "type": "compare_render",
        "path_a": path_a,
        "path_b": path_b,
        "width": wa,
        "height": ha,
        "rmse": (rmse * 10000.0).round() / 10000.0,
        "nrmse": (nrmse * 1_000_000.0).round() / 1_000_000.0,
        "psnr_db": psnr_db,
        "identical": identical,
        "max_diff": max_diff,
        "changed_pct": changed_pct,
    });

    if let (Some(out_path), Some(buf)) = (diff_out, heat) {
        if let Some(parent) = std::path::Path::new(out_path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create directory for '{out_path}': {e}"))?;
            }
        }
        let file = std::fs::File::create(out_path)
            .map_err(|e| format!("cannot create '{out_path}': {e}"))?;
        PngEncoder::new_with_quality(
            std::io::BufWriter::new(file),
            CompressionType::Fast,
            FilterType::Up,
        )
        .write_image(&buf, wa, ha, ExtendedColorType::Rgb8)
        .map_err(|e| format!("cannot write '{out_path}': {e}"))?;
        result["diff_path"] = json!(out_path);
    }

    serde_json::to_string(&result).map_err(|e| e.to_string())
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn quant_pt(p: DVec3) -> [i64; 3] {
    [
        (p.x * 1e6).round() as i64,
        (p.y * 1e6).round() as i64,
        (p.z * 1e6).round() as i64,
    ]
}

fn fmt_dim(v: f64) -> String {
    let r = (v * 1000.0).round() / 1000.0 + 0.0;
    if (r - r.round()).abs() < 1e-6 {
        format!("{r:.1}")
    } else {
        let s = format!("{r:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

struct BpView {
    label: &'static str,
    right: DVec3,
    up: DVec3,
    forward: DVec3,
}

fn bp_view(label: &'static str, forward: DVec3) -> BpView {
    let forward = forward.normalize();
    let right = if forward.z.abs() > 0.999 {
        DVec3::X
    } else {
        forward.cross(DVec3::Z).normalize()
    };
    BpView { label, right, up: right.cross(forward), forward }
}

fn parse_blueprint_views(views_req: Option<&[String]>) -> Result<Vec<BpView>, String> {
    let default_names = ["FRONT", "RIGHT", "TOP", "ISO"];
    let req: Vec<String> = match views_req {
        None => default_names.iter().map(|s| (*s).to_string()).collect(),
        Some(list) => {
            if list.is_empty() {
                return Err("blueprint views cannot be empty".to_string());
            }
            list.to_vec()
        }
    };
    let mut seen = HashSet::new();
    let mut views = Vec::with_capacity(req.len());
    for raw in req {
        let upper = raw.trim().to_ascii_uppercase();
        let v = match upper.as_str() {
            "FRONT" => bp_view("FRONT", DVec3::Y),
            "BACK" => bp_view("BACK", DVec3::NEG_Y),
            "RIGHT" => bp_view("RIGHT", DVec3::NEG_X),
            "LEFT" => bp_view("LEFT", DVec3::X),
            "TOP" => bp_view("TOP", DVec3::NEG_Z),
            "BOTTOM" => bp_view("BOTTOM", DVec3::Z),
            "ISO" => bp_view("ISO", DVec3::new(-1.0, 1.0, -0.8)),
            other => {
                return Err(format!(
                    "unknown blueprint view '{other}'; available: FRONT, RIGHT, TOP, ISO, BACK, LEFT, BOTTOM"
                ));
            }
        };
        if !seen.insert(v.label) {
            return Err(format!("duplicate blueprint view '{}'", v.label));
        }
        views.push(v);
    }
    Ok(views)
}

/// Export an orthographic vector SVG blueprint with selectable views and dynamic grid layout.
pub fn export_blueprint_svg(
    parts: &[Part],
    path: &str,
    units_str: &str,
    scale_override: Option<f64>,
    views_req: Option<&[String]>,
) -> Result<String, String> {
    if parts.is_empty() {
        return Err("cannot export blueprint: scene is empty".to_string());
    }
    if let Some(s) = scale_override {
        if !(s.is_finite() && s > 0.0) {
            return Err(format!("blueprint scale must be positive and finite, got {s:?}"));
        }
    }
    let views = parse_blueprint_views(views_req)?;
    let view_labels: Vec<&'static str> = views.iter().map(|v| v.label).collect();

    let has_solid = parts.iter().any(|p| p.material.role == PartRole::Solid);
    let active: Vec<&Part> = parts
        .iter()
        .filter(|p| !has_solid || p.material.role == PartRole::Solid)
        .collect();
    let (lo, hi) = crate::mesh::bounds(active.iter().flat_map(|p| p.world_positions()));
    let size = hi - lo;
    let center = (lo + hi) * 0.5;
    let diag = size.length().max(1e-6);

    let cols = if views.len() == 1 { 1 } else { 2 };
    let rows = views.len().div_ceil(cols);
    let margin = 24.0_f64;
    let title_h = 72.0_f64;
    let cell_w = 576.0_f64;
    let cell_h = 400.0_f64;
    let grid_w = cell_w * cols as f64;
    let grid_h = cell_h * rows as f64;
    let canvas_w = grid_w + 2.0 * margin;
    let canvas_h = grid_h + 2.0 * margin + title_h;

    let mut max_extent = 1e-6_f64;
    for v in &views {
        for part in &active {
            for p in part.world_positions() {
                let q = p - center;
                max_extent = max_extent.max(q.dot(v.right).abs()).max(q.dot(v.up).abs());
            }
        }
    }
    let usable = cell_w.min(cell_h) * 0.34;
    let proj_scale = match scale_override {
        Some(s) => usable * s / max_extent,
        None => usable / max_extent,
    };

    struct EdgeRecord {
        a: DVec3,
        b: DVec3,
        normals: Vec<DVec3>,
    }
    let mut all_edges: Vec<EdgeRecord> = Vec::new();
    for part in &active {
        let mut map: HashMap<([i64; 3], [i64; 3]), EdgeRecord> = HashMap::new();
        for face in &part.mesh.faces {
            let [p0, p1, p2] = part.corners(face);
            let Some(n) = (p1 - p0).cross(p2 - p0).try_normalize() else {
                continue;
            };
            for (u, w) in [(p0, p1), (p1, p2), (p2, p0)] {
                let qu = quant_pt(u);
                let qw = quant_pt(w);
                let (key, ea, eb) = if qu <= qw {
                    ((qu, qw), u, w)
                } else {
                    ((qw, qu), w, u)
                };
                map.entry(key)
                    .or_insert_with(|| EdgeRecord { a: ea, b: eb, normals: Vec::new() })
                    .normals
                    .push(n);
            }
        }
        all_edges.extend(map.into_values());
    }

    let cos_crease = 25.0_f64.to_radians().cos();
    let mut svg = String::with_capacity(16_384);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {canvas_w:.0} {canvas_h:.0}\" width=\"{canvas_w:.0}\" height=\"{canvas_h:.0}\">"
    );
    let _ = writeln!(svg, "  <rect x=\"0\" y=\"0\" width=\"{canvas_w:.0}\" height=\"{canvas_h:.0}\" fill=\"#ffffff\"/>");
    let _ = writeln!(
        svg,
        "  <rect x=\"{margin:.1}\" y=\"{margin:.1}\" width=\"{grid_w:.1}\" height=\"{:.1}\" fill=\"none\" stroke=\"#1e293b\" stroke-width=\"2\"/>",
        grid_h + title_h
    );
    for c in 1..cols {
        let x = margin + c as f64 * cell_w;
        let _ = writeln!(
            svg,
            "  <line x1=\"{x:.1}\" y1=\"{margin:.1}\" x2=\"{x:.1}\" y2=\"{:.1}\" stroke=\"#cbd5e1\" stroke-width=\"1.2\"/>",
            margin + grid_h
        );
    }
    for r in 1..rows {
        let y = margin + r as f64 * cell_h;
        let _ = writeln!(
            svg,
            "  <line x1=\"{margin:.1}\" y1=\"{y:.1}\" x2=\"{:.1}\" y2=\"{y:.1}\" stroke=\"#cbd5e1\" stroke-width=\"1.2\"/>",
            margin + grid_w
        );
    }
    let _ = writeln!(
        svg,
        "  <line x1=\"{margin:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#1e293b\" stroke-width=\"1.6\"/>",
        margin + grid_h,
        margin + grid_w,
        margin + grid_h
    );

    let zbuf_res = 240usize;
    let z_eps = diag * 0.008;
    let mut total_edges_drawn = 0usize;

    for (vi, v) in views.iter().enumerate() {
        let ox = margin + (vi % cols) as f64 * cell_w;
        let oy = margin + (vi / cols) as f64 * cell_h;
        let cx = ox + cell_w * 0.5;
        let cy = oy + cell_h * 0.5 + 4.0;
        let zb_half = zbuf_res as f64 * 0.5;
        let zb_scale = (zbuf_res as f64 * 0.34) / max_extent;

        let mut zbuf = vec![f64::INFINITY; zbuf_res * zbuf_res];
        for part in &active {
            for face in &part.mesh.faces {
                let world = part.corners(face);
                let Some(n) = (world[1] - world[0]).cross(world[2] - world[0]).try_normalize() else {
                    continue;
                };
                if n.dot(v.forward) >= 0.0 {
                    continue;
                }
                let [a, b, c] = world.map(|p| {
                    let q = p - center;
                    DVec3::new(
                        zb_half + q.dot(v.right) * zb_scale,
                        zb_half - q.dot(v.up) * zb_scale,
                        q.dot(v.forward),
                    )
                });
                let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                if area.abs() < 1e-6 {
                    continue;
                }
                let x0 = a.x.min(b.x).min(c.x).floor().max(0.0) as usize;
                let x1 = (a.x.max(b.x).max(c.x).ceil().max(0.0) as usize).min(zbuf_res);
                let y0 = a.y.min(b.y).min(c.y).floor().max(0.0) as usize;
                let y1 = (a.y.max(b.y).max(c.y).ceil().max(0.0) as usize).min(zbuf_res);
                for y in y0..y1 {
                    let py = y as f64 + 0.5;
                    for x in x0..x1 {
                        let px = x as f64 + 0.5;
                        let w0 = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area;
                        let w1 = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6 {
                            continue;
                        }
                        let z = w0 * a.z + w1 * b.z + w2 * c.z;
                        let idx = y * zbuf_res + x;
                        if z < zbuf[idx] {
                            zbuf[idx] = z;
                        }
                    }
                }
            }
        }

        let is_hidden = |p: DVec3| -> bool {
            let q = p - center;
            let sx = zb_half + q.dot(v.right) * zb_scale;
            let sy = zb_half - q.dot(v.up) * zb_scale;
            let sz = q.dot(v.forward);
            let ix = sx.round() as isize;
            let iy = sy.round() as isize;
            let mut min_z = f64::INFINITY;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let x = ix + dx;
                    let y = iy + dy;
                    if x >= 0 && y >= 0 && x < zbuf_res as isize && y < zbuf_res as isize {
                        min_z = min_z.min(zbuf[y as usize * zbuf_res + x as usize]);
                    }
                }
            }
            min_z.is_finite() && sz > min_z + z_eps
        };

        let _ = writeln!(svg, "  <g id=\"view-{}\">", v.label.to_ascii_lowercase());
        let _ = writeln!(
            svg,
            "    <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"monospace\" font-size=\"14\" font-weight=\"bold\" fill=\"#0f172a\">{}</text>",
            ox + 14.0,
            oy + 24.0,
            v.label
        );

        let mut visible_lines = String::new();
        let mut hidden_lines = String::new();

        for edge in &all_edges {
            let feature = if edge.normals.len() == 1 {
                true
            } else {
                let mut has_front = false;
                let mut has_back = false;
                let mut sharp = false;
                for &n in &edge.normals {
                    if n.dot(v.forward) < 0.0 {
                        has_front = true;
                    } else {
                        has_back = true;
                    }
                }
                if edge.normals.len() >= 2 {
                    for i in 0..edge.normals.len() {
                        for j in (i + 1)..edge.normals.len() {
                            if edge.normals[i].dot(edge.normals[j]) < cos_crease {
                                sharp = true;
                            }
                        }
                    }
                }
                (has_front && has_back) || sharp
            };
            if !feature {
                continue;
            }
            let qa = edge.a - center;
            let qb = edge.b - center;
            let x1 = cx + qa.dot(v.right) * proj_scale;
            let y1 = cy - qa.dot(v.up) * proj_scale;
            let x2 = cx + qb.dot(v.right) * proj_scale;
            let y2 = cy - qb.dot(v.up) * proj_scale;
            if ((x2 - x1).powi(2) + (y2 - y1).powi(2)) < 0.04 {
                continue;
            }
            let mut hidden_samples = 0;
            for t in [0.25_f64, 0.5, 0.75] {
                if is_hidden(edge.a.lerp(edge.b, t)) {
                    hidden_samples += 1;
                }
            }
            let target = if hidden_samples >= 2 { &mut hidden_lines } else { &mut visible_lines };
            let _ = writeln!(
                target,
                "    <line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\"/>"
            );
            total_edges_drawn += 1;
        }

        if !hidden_lines.is_empty() {
            let _ = writeln!(
                svg,
                "    <g stroke=\"#94a3b8\" stroke-width=\"0.7\" stroke-dasharray=\"4 3\" stroke-linecap=\"round\">"
            );
            svg.push_str(&hidden_lines);
            let _ = writeln!(svg, "    </g>");
        }
        if !visible_lines.is_empty() {
            let _ = writeln!(
                svg,
                "    <g stroke=\"#0f172a\" stroke-width=\"1.4\" stroke-linecap=\"round\">"
            );
            svg.push_str(&visible_lines);
            let _ = writeln!(svg, "    </g>");
        }

        let mut h_min = f64::INFINITY;
        let mut h_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for part in &active {
            for p in part.world_positions() {
                let q = p - center;
                h_min = h_min.min(cx + q.dot(v.right) * proj_scale);
                h_max = h_max.max(cx + q.dot(v.right) * proj_scale);
                v_min = v_min.min(cy - q.dot(v.up) * proj_scale);
                v_max = v_max.max(cy - q.dot(v.up) * proj_scale);
            }
        }
        let u_esc = escape_xml(units_str);
        if matches!(v.label, "FRONT" | "BACK" | "RIGHT" | "LEFT" | "TOP" | "BOTTOM") {
            let h_val = match v.label {
                "FRONT" | "BACK" | "TOP" | "BOTTOM" => size.x,
                _ => size.y,
            };
            let v_val = match v.label {
                "TOP" | "BOTTOM" => size.y,
                _ => size.z,
            };
            let dy = (v_max + 22.0).min(oy + cell_h - 14.0);
            let _ = writeln!(
                svg,
                "    <line x1=\"{h_min:.2}\" y1=\"{dy:.2}\" x2=\"{h_max:.2}\" y2=\"{dy:.2}\" stroke=\"#2563eb\" stroke-width=\"0.9\"/>"
            );
            let _ = writeln!(
                svg,
                "    <text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"11\" fill=\"#2563eb\">{} {u_esc}</text>",
                (h_min + h_max) * 0.5,
                dy + 12.0,
                fmt_dim(h_val)
            );
            let dx = (h_max + 22.0).min(ox + cell_w - 46.0);
            let _ = writeln!(
                svg,
                "    <line x1=\"{dx:.2}\" y1=\"{v_min:.2}\" x2=\"{dx:.2}\" y2=\"{v_max:.2}\" stroke=\"#2563eb\" stroke-width=\"0.9\"/>"
            );
            let _ = writeln!(
                svg,
                "    <text x=\"{:.2}\" y=\"{:.2}\" font-family=\"monospace\" font-size=\"11\" fill=\"#2563eb\">{} {u_esc}</text>",
                dx + 6.0,
                (v_min + v_max) * 0.5 + 4.0,
                fmt_dim(v_val)
            );
        }
        let _ = writeln!(svg, "  </g>");
    }

    let dim_summary = format!(
        "{} x {} x {} {}",
        fmt_dim(size.x),
        fmt_dim(size.y),
        fmt_dim(size.z),
        units_str
    );
    let scale_label = match scale_override {
        Some(s) => format!("{s:.2}x"),
        None => format!("auto ({proj_scale:.2} px/{units_str})"),
    };
    let ty = margin + grid_h;
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"monospace\" font-size=\"15\" font-weight=\"bold\" fill=\"#0f172a\">NULLMESH ORTHOGRAPHIC BLUEPRINT</text>",
        margin + 18.0,
        ty + 30.0
    );
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"monospace\" font-size=\"12\" fill=\"#334155\">PARTS: {} | EDGES: {total_edges_drawn} | SCALE: {}</text>",
        margin + 18.0,
        ty + 52.0,
        active.len(),
        escape_xml(&scale_label)
    );
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"14\" font-weight=\"bold\" fill=\"#2563eb\">W x D x H: {}</text>",
        margin + grid_w - 18.0,
        ty + 42.0,
        escape_xml(&dim_summary)
    );
    let _ = writeln!(svg, "</svg>");

    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create directory for '{path}': {e}"))?;
        }
    }
    std::fs::write(path, svg.as_bytes()).map_err(|e| format!("cannot write '{path}': {e}"))?;

    serde_json::to_string(&json!({
        "type": "blueprint",
        "path": path,
        "units": units_str,
        "views": view_labels,
        "width": canvas_w as u32,
        "height": canvas_h as u32,
        "size": [
            (size.x * 1e6).round() / 1e6,
            (size.y * 1e6).round() / 1e6,
            (size.z * 1e6).round() / 1e6,
        ],
        "parts": active.len(),
        "edge_count": total_edges_drawn,
        "scale": (proj_scale * 10000.0).round() / 10000.0,
    }))
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{auto_uv_unwrap, cuboid};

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
        let n0 = [
            f32::from_le_bytes(body[12..16].try_into().unwrap()),
            f32::from_le_bytes(body[16..20].try_into().unwrap()),
            f32::from_le_bytes(body[20..24].try_into().unwrap()),
        ];
        let nlen = (n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]).sqrt();
        assert!((nlen - 1.0).abs() < 1e-4);
        assert!(n0[0].abs() > 0.99 || n0[1].abs() > 0.99 || n0[2].abs() > 0.99);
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
        assert!((out[1] as i32 - 188).abs() <= 1);
        assert_eq!(out[2], 255);
        assert_eq!(&out[3..6], &[0, 0, 255]);
        assert_eq!(out[6], 3);
        assert!((out[7] as i32 - 117).abs() <= 1);
        assert_eq!(out[8], 10);

        let rgb = [0.0, 1.0, 0.5];
        let out3 = linear_to_srgb_rgb24(&rgb, 3).unwrap();
        assert_eq!(out3, vec![0, 255, out[1]]);
        assert!(linear_to_srgb_rgb24(&[0.0, 1.0], 4).is_err());
        assert!(linear_to_srgb_rgb24(&[0.0, 1.0], 2).is_err());
    }

    #[test]
    fn compare_render_identical_different_and_mismatch() {
        use image::codecs::png::PngEncoder;
        use image::{ExtendedColorType, ImageEncoder};

        let dir = std::env::temp_dir().join(format!("nullmesh_cmp_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pa = dir.join("a.png");
        let pb = dir.join("b.png");
        let pc = dir.join("c.png");
        let pd = dir.join("diff.png");

        let write_png = |p: &std::path::Path, w: u32, h: u32, data: &[u8]| {
            let f = std::fs::File::create(p).unwrap();
            PngEncoder::new(f).write_image(data, w, h, ExtendedColorType::Rgb8).unwrap();
        };

        let buf_a = vec![100u8; 4 * 4 * 3];
        let mut buf_b = buf_a.clone();
        buf_b[0] = 200;
        let buf_c = vec![100u8; 6 * 4 * 3];
        write_png(&pa, 4, 4, &buf_a);
        write_png(&pb, 4, 4, &buf_b);
        write_png(&pc, 6, 4, &buf_c);

        let same: Value = serde_json::from_str(
            &compare_render(pa.to_str().unwrap(), pa.to_str().unwrap(), None).unwrap(),
        )
        .unwrap();
        assert_eq!(same["rmse"], 0.0);
        assert_eq!(same["identical"], true);
        assert!(same["psnr_db"].is_null());
        assert_eq!(same["changed_pct"], 0.0);

        let diff: Value = serde_json::from_str(
            &compare_render(pa.to_str().unwrap(), pb.to_str().unwrap(), Some(pd.to_str().unwrap()))
                .unwrap(),
        )
        .unwrap();
        assert!(diff["rmse"].as_f64().unwrap() > 0.0);
        assert_eq!(diff["identical"], false);
        assert!(diff["psnr_db"].as_f64().unwrap() > 0.0);
        assert_eq!(diff["max_diff"], 100);
        assert!(pd.exists());

        let err = compare_render(pa.to_str().unwrap(), pc.to_str().unwrap(), None).unwrap_err();
        assert!(err.contains("mismatch"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_blueprint_svg_has_panels_edges_and_dimensions() {
        let box_part = cuboid("block".into(), 4.0, 2.0, 1.5);
        let dir = std::env::temp_dir().join(format!("nullmesh_bp_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("bp.svg");
        let meta: Value = serde_json::from_str(
            &export_blueprint_svg(std::slice::from_ref(&box_part), out.to_str().unwrap(), "mm", None, None).unwrap(),
        )
        .unwrap();
        assert!(meta["edge_count"].as_u64().unwrap() > 12);
        assert_eq!(meta["units"], "mm");
        assert_eq!(meta["views"], json!(["FRONT", "RIGHT", "TOP", "ISO"]));
        let text = std::fs::read_to_string(&out).unwrap();
        assert!(text.contains("<svg "));
        assert!(text.contains("<line "));
        assert!(text.contains("FRONT"));
        assert!(text.contains("RIGHT"));
        assert!(text.contains("TOP"));
        assert!(text.contains("ISO"));
        assert!(text.contains("4.0 x 2.0 x 1.5 mm"));

        // Dynamic single-view and multi-view + validation checks.
        let one = dir.join("bp1.svg");
        let m1: Value = serde_json::from_str(
            &export_blueprint_svg(
                std::slice::from_ref(&box_part),
                one.to_str().unwrap(),
                "m",
                None,
                Some(&["front".to_string()]),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(m1["views"], json!(["FRONT"]));
        assert!(m1["width"].as_u64().unwrap() < 700);
        let t1 = std::fs::read_to_string(&one).unwrap();
        assert!(t1.contains("view-front") && !t1.contains("view-right"));

        let three = dir.join("bp3.svg");
        let m3: Value = serde_json::from_str(
            &export_blueprint_svg(
                std::slice::from_ref(&box_part),
                three.to_str().unwrap(),
                "m",
                None,
                Some(&["top".into(), "back".into(), "left".into()]),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(m3["views"], json!(["TOP", "BACK", "LEFT"]));
        assert!(export_blueprint_svg(std::slice::from_ref(&box_part), one.to_str().unwrap(), "m", None, Some(&[])).is_err());
        assert!(export_blueprint_svg(std::slice::from_ref(&box_part), one.to_str().unwrap(), "m", None, Some(&["warp".into()])).is_err());
        assert!(export_blueprint_svg(&[box_part], one.to_str().unwrap(), "m", None, Some(&["FRONT".into(), "front".into()])).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exporters_glb_compressed_glb_usd_and_fbx_are_valid() {
        let dir = std::env::temp_dir().join(format!("nullmesh_exp_p6_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut a = cuboid("body".into(), 2.0, 1.0, 1.0);
        auto_uv_unwrap(&mut a, "box", 1.0).unwrap();
        a.material = crate::lookdev::Material::from_preset("brushed_metal").unwrap();
        let mut b = cuboid("cap".into(), 1.0, 0.5, 0.25);
        b.parent = Some("body".into());
        b.translate_by(DVec3::new(0.0, 0.0, 0.625));

        let p_glb = dir.join("out.glb");
        write_glb(&[a.clone(), b.clone()], p_glb.to_str().unwrap(), 1.0).unwrap();
        let raw_glb = std::fs::read(&p_glb).unwrap();
        assert_eq!(&raw_glb[0..4], b"glTF");
        let jlen = u32::from_le_bytes(raw_glb[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&raw_glb[20..20 + jlen]).unwrap();
        assert_eq!(doc["materials"].as_array().unwrap().len(), 2);
        assert!(doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"].is_number());
        assert_eq!(doc["nodes"][0]["children"], json!([1]));

        let p_cglb = dir.join("out_c.glb");
        let cmeta: Value = serde_json::from_str(
            &write_compressed_glb(&[a.clone(), b.clone()], p_cglb.to_str().unwrap(), 1.0, 14, None)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cmeta["method"], "KHR_mesh_quantization");
        assert!(cmeta["compressed_bytes"].as_u64().unwrap() < cmeta["raw_bytes"].as_u64().unwrap());
        let cbytes = std::fs::read(&p_cglb).unwrap();
        let cjlen = u32::from_le_bytes(cbytes[12..16].try_into().unwrap()) as usize;
        let cdoc: Value = serde_json::from_slice(&cbytes[20..20 + cjlen]).unwrap();
        assert_eq!(cdoc["extensionsUsed"], json!(["KHR_mesh_quantization"]));

        let p_usd = dir.join("out.usda");
        let umeta: Value = serde_json::from_str(
            &write_usd(&[a.clone(), b.clone()], p_usd.to_str().unwrap(), 1.0).unwrap(),
        )
        .unwrap();
        assert_eq!(umeta["format"], "usda");
        let usda = std::fs::read_to_string(&p_usd).unwrap();
        assert!(usda.starts_with("#usda 1.0"));
        assert!(usda.contains("UsdPreviewSurface") && usda.contains("primvars:st"));

        let p_fbx = dir.join("out.fbx");
        let fmeta: Value = serde_json::from_str(
            &write_fbx(&[a, b], p_fbx.to_str().unwrap(), 1.0).unwrap(),
        )
        .unwrap();
        assert_eq!(fmeta["format"], "fbx_7.4_ascii");
        let fbx = std::fs::read_to_string(&p_fbx).unwrap();
        assert!(fbx.contains("FBXVersion: 7400"));
        assert!(fbx.contains("PolygonVertexIndex:") && fbx.contains("LayerElementUV:"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn quantized_glb_bounds_symmetric_obj_mtl_and_blend_frames() {
        let dir = std::env::temp_dir().join(format!("nullmesh_p7_io_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut b = cuboid("sym".into(), 2.0, 2.0, 2.0);
        auto_uv_unwrap(&mut b, "box", 1.0).unwrap();
        let m2 = crate::lookdev::Material { base_color: [0.9, 0.2, 0.1], ..Default::default() };
        b.assign_material_slot(&[0, 1], m2).unwrap();

        let p_cglb = dir.join("sym.glb");
        write_compressed_glb(&[b.clone()], p_cglb.to_str().unwrap(), 1.0, 14, None).unwrap();
        let cbytes = std::fs::read(&p_cglb).unwrap();
        let jlen = u32::from_le_bytes(cbytes[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&cbytes[20..20 + jlen]).unwrap();
        let pos_min = doc["accessors"][0]["min"].as_array().unwrap();
        let pos_max = doc["accessors"][0]["max"].as_array().unwrap();
        for c in 0..3 {
            assert!(pos_min[c].as_i64().unwrap() >= -32767);
            assert!(pos_max[c].as_i64().unwrap() <= 32767);
        }

        let p_obj = dir.join("sym.obj");
        let ometa: Value = serde_json::from_str(
            &write_obj(&[b], p_obj.to_str().unwrap(), 1.0, true).unwrap(),
        )
        .unwrap();
        assert_eq!(ometa["materials"], 2);
        let mtl_path = ometa["mtl_path"].as_str().unwrap();
        assert!(std::path::Path::new(mtl_path).is_file());
        let obj_txt = std::fs::read_to_string(&p_obj).unwrap();
        assert!(obj_txt.contains("mtllib sym.mtl") && obj_txt.contains("usemtl "));

        let blended = blend_rgb24_frames(&[vec![0, 100, 200], vec![100, 200, 255]]).unwrap();
        assert_eq!(blended, vec![50, 150, 228]);
        assert!(blend_rgb24_frames(&[]).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
