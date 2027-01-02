//! Pure-Rust mesh importers: binary/ASCII STL, Wavefront OBJ (+ .mtl), glTF 2.0 GLB
//! (including `KHR_mesh_quantization`, explicit error on Draco), and planar/faceted ISO 10303-21 STEP.
//! Zero external loader crates; all imported geometry is normalized to NullMesh Z-up coordinates.

use crate::lookdev::Material;
use crate::mesh::{validate_raw_mesh, MeshData, Part};
use glam::{DMat4, DQuat, DVec3};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;

fn normalize_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

fn sanitize_part_name(raw: &str, fallback: &str) -> String {
    let mut s: String = raw
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    s = s.trim_matches('_').to_string();
    if s.is_empty() || s == "all" {
        fallback.to_string()
    } else {
        s
    }
}

fn parse_material_val(v: &Value) -> Result<Material, String> {
    if let Some(s) = v.as_str() {
        Material::from_preset(s)
    } else if let Some(obj) = v.as_object() {
        let mut m = Material::default();
        m.apply_ext_json(obj)?;
        Ok(m)
    } else {
        Err("material must be a preset string or JSON object".to_string())
    }
}

fn finish_stats(format: &str, parts: &[Part], warnings: Vec<String>) -> Result<String, String> {
    let names: Vec<&str> = parts.iter().map(|p| p.name.as_str()).collect();
    let vertices: usize = parts.iter().map(Part::vert_count).sum();
    let faces: usize = parts.iter().map(Part::face_count).sum();
    serde_json::to_string(&json!({
        "format": format,
        "parts": names,
        "vertices": vertices,
        "faces": faces,
        "warnings": warnings,
    }))
    .map_err(|e| e.to_string())
}

// --- STL Importer (Binary + ASCII) ---

fn parse_stl_bytes(bytes: &[u8], scale: f64, base_name: &str) -> Result<(Vec<Part>, Vec<String>), String> {
    let is_binary = if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        84usize.checked_add(count.saturating_mul(50)) == Some(bytes.len())
    } else {
        false
    };

    let mut vert_map: HashMap<[u32; 3], u32> = HashMap::new();
    let mut positions: Vec<DVec3> = Vec::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();
    let mut warnings = Vec::new();

    let mut intern = |x: f32, y: f32, z: f32| -> Result<u32, String> {
        let sx = f64::from(x) * scale;
        let sy = f64::from(y) * scale;
        let sz = f64::from(z) * scale;
        if !(sx.is_finite() && sy.is_finite() && sz.is_finite()) {
            return Err("STL contains non-finite vertex coordinates".to_string());
        }
        let key = [
            normalize_zero(x).to_bits(),
            normalize_zero(y).to_bits(),
            normalize_zero(z).to_bits(),
        ];
        Ok(*vert_map.entry(key).or_insert_with(|| {
            let id = positions.len() as u32;
            positions.push(DVec3::new(sx, sy, sz));
            id
        }))
    };

    if is_binary {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if count == 0 {
            return Err("binary STL contains zero triangles".to_string());
        }
        let mut skipped = 0usize;
        for ti in 0..count {
            let off = 84 + ti * 50;
            let read_f32 = |o: usize| -> f32 {
                f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
            };
            let a = intern(read_f32(off + 12), read_f32(off + 16), read_f32(off + 20))?;
            let b = intern(read_f32(off + 24), read_f32(off + 28), read_f32(off + 32))?;
            let c = intern(read_f32(off + 36), read_f32(off + 40), read_f32(off + 44))?;
            if a != b && b != c && c != a {
                faces.push([a, b, c]);
            } else {
                skipped += 1;
            }
        }
        if skipped > 0 {
            warnings.push(format!("skipped {skipped} degenerate STL triangle(s)"));
        }
    } else {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| "STL file is neither valid binary STL nor UTF-8 ASCII STL".to_string())?;
        let mut tri = Vec::with_capacity(3);
        let mut skipped = 0usize;
        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("vertex") {
                let mut parts = rest.split_whitespace();
                let (Some(xs), Some(ys), Some(zs)) = (parts.next(), parts.next(), parts.next()) else {
                    return Err(format!("malformed ASCII STL vertex line: '{trimmed}'"));
                };
                let x: f32 = xs.parse().map_err(|_| format!("bad STL coordinate '{xs}'"))?;
                let y: f32 = ys.parse().map_err(|_| format!("bad STL coordinate '{ys}'"))?;
                let z: f32 = zs.parse().map_err(|_| format!("bad STL coordinate '{zs}'"))?;
                tri.push(intern(x, y, z)?);
                if tri.len() == 3 {
                    let [a, b, c] = [tri[0], tri[1], tri[2]];
                    if a != b && b != c && c != a {
                        faces.push([a, b, c]);
                    } else {
                        skipped += 1;
                    }
                    tri.clear();
                }
            }
        }
        if !tri.is_empty() {
            warnings.push("ignored incomplete trailing ASCII STL facet".to_string());
        }
        if skipped > 0 {
            warnings.push(format!("skipped {skipped} degenerate STL triangle(s)"));
        }
    }

    if positions.is_empty() || faces.is_empty() {
        return Err("STL contains no valid triangles".to_string());
    }
    let part = Part::new(base_name.to_string(), positions, faces);
    Ok((vec![part], warnings))
}

// --- Wavefront OBJ + MTL Importer ---

fn parse_mtl_file(path: &Path, warnings: &mut Vec<String>) -> HashMap<String, Material> {
    let mut mats = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        warnings.push(format!("MTL library '{}' could not be read", path.display()));
        return mats;
    };
    let mtl_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut current_name: Option<String> = None;
    let mut current_mat = Material::default();
    let mut current_metallic_hint = 0.0f32;
    let mut current_has_pr = false;

    let flush = |name: &mut Option<String>, mat: &mut Material, out: &mut HashMap<String, Material>| {
        if let Some(n) = name.take() {
            out.insert(n, mat.clone());
        }
    };

    let strip_mtl_map_opts = |raw_val: &str| -> String {
        // Skip standard Wavefront MTL texture options (-bm, -s, -o, -t, -clamp, etc.)
        // while preserving spaces in the trailing texture filename.
        let mut rest = raw_val.trim();
        while rest.starts_with('-') {
            let mut parts = rest.splitn(2, char::is_whitespace);
            let flag = parts.next().unwrap_or("");
            let after_flag = parts.next().unwrap_or("").trim_start();
            let skip_args = match flag {
                "-bm" | "-boost" | "-clamp" | "-blendu" | "-blendv" | "-cc" | "-imfchan" | "-texres" => 1,
                "-mm" => 2,
                "-o" | "-s" | "-t" => {
                    // Up to 3 numeric values (u [v [w]]).
                    let mut rem = after_flag;
                    let mut consumed = 0usize;
                    while consumed < 3 {
                        let mut p = rem.splitn(2, char::is_whitespace);
                        let tok = p.next().unwrap_or("");
                        if tok.parse::<f32>().is_ok() {
                            rem = p.next().unwrap_or("").trim_start();
                            consumed += 1;
                        } else {
                            break;
                        }
                    }
                    rest = rem;
                    continue;
                }
                _ => break,
            };
            let mut rem = after_flag;
            for _ in 0..skip_args {
                let mut p = rem.splitn(2, char::is_whitespace);
                let _ = p.next();
                rem = p.next().unwrap_or("").trim_start();
            }
            rest = rem;
        }
        rest.trim_matches('"').trim().to_string()
    };

    let resolve_tex = |raw_val: &str, warnings: &mut Vec<String>| -> Option<String> {
        let file_token = strip_mtl_map_opts(raw_val);
        if file_token.is_empty() {
            return None;
        }
        let rel = Path::new(&file_token);
        if rel.is_absolute()
            || rel.components().any(|c| matches!(c, std::path::Component::ParentDir))
        {
            warnings.push(format!(
                "MTL texture path '{file_token}' rejected (must stay inside MTL directory)"
            ));
            return None;
        }
        let candidate = mtl_dir.join(rel);
        if !candidate.is_file() {
            warnings.push(format!("MTL texture '{}' not found", candidate.display()));
            return None;
        }
        if let (Ok(base), Ok(canon)) = (mtl_dir.canonicalize(), candidate.canonicalize()) {
            if !canon.starts_with(&base) {
                warnings.push(format!(
                    "MTL texture path '{file_token}' escapes MTL directory"
                ));
                return None;
            }
        }
        Some(candidate.to_string_lossy().into_owned())
    };

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut iter = line.split_whitespace();
        let Some(kw) = iter.next() else { continue };
        match kw {
            "newmtl" => {
                flush(&mut current_name, &mut current_mat, &mut mats);
                let name = line.strip_prefix("newmtl").unwrap_or("").trim();
                current_name = if name.is_empty() { None } else { Some(name.to_string()) };
                current_mat = Material::default();
                current_mat.preset = name.to_string();
                current_metallic_hint = 0.0;
                current_has_pr = false;
            }
            "Kd" => {
                if let (Some(r), Some(g), Some(b)) = (
                    iter.next().and_then(|s| s.parse::<f32>().ok()),
                    iter.next().and_then(|s| s.parse::<f32>().ok()),
                    iter.next().and_then(|s| s.parse::<f32>().ok()),
                ) {
                    if r.is_finite() && g.is_finite() && b.is_finite() {
                        current_mat.base_color = [r.clamp(0.0, 100.0), g.clamp(0.0, 100.0), b.clamp(0.0, 100.0)];
                    }
                }
            }
            "Ks" => {
                if let (Some(r), Some(g), Some(b)) = (
                    iter.next().and_then(|s| s.parse::<f32>().ok()),
                    iter.next().and_then(|s| s.parse::<f32>().ok()),
                    iter.next().and_then(|s| s.parse::<f32>().ok()),
                ) {
                    if current_metallic_hint <= 0.0 && r.is_finite() && g.is_finite() && b.is_finite() {
                        let spec_lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        if spec_lum > 0.65 {
                            current_mat.metallic = ((spec_lum - 0.5) * 1.8).clamp(0.0, 1.0);
                        }
                    }
                }
            }
            "Pm" => {
                if let Some(m) = iter.next().and_then(|s| s.parse::<f32>().ok()) {
                    if m.is_finite() {
                        current_mat.metallic = m.clamp(0.0, 1.0);
                        current_metallic_hint = 1.0;
                    }
                }
            }
            "Pr" => {
                if let Some(r) = iter.next().and_then(|s| s.parse::<f32>().ok()) {
                    if r.is_finite() {
                        current_mat.roughness = r.clamp(0.02, 1.0);
                        current_has_pr = true;
                    }
                }
            }
            "Ns" => {
                if !current_has_pr {
                    if let Some(ns) = iter.next().and_then(|s| s.parse::<f32>().ok()) {
                        if ns.is_finite() && ns >= 0.0 {
                            let rough = (2.0 / (ns + 2.0)).powf(0.25).clamp(0.02, 1.0);
                            current_mat.roughness = rough;
                        }
                    }
                }
            }
            "Ke" => {
                if let (Some(r), Some(g), Some(b)) = (
                    iter.next().and_then(|s| s.parse::<f32>().ok()),
                    iter.next().and_then(|s| s.parse::<f32>().ok()),
                    iter.next().and_then(|s| s.parse::<f32>().ok()),
                ) {
                    if r.is_finite() && g.is_finite() && b.is_finite() {
                        let max_c = r.max(g).max(b);
                        if max_c > 0.0 {
                            current_mat.emissive_color = [r.max(0.0), g.max(0.0), b.max(0.0)];
                            current_mat.emissive_strength = 1.0;
                        }
                    }
                }
            }
            "d" => {
                if let Some(d) = iter.next().and_then(|s| s.parse::<f32>().ok()) {
                    if d.is_finite() {
                        current_mat.opacity = d.clamp(0.0, 1.0);
                    }
                }
            }
            "Tr" => {
                if let Some(tr) = iter.next().and_then(|s| s.parse::<f32>().ok()) {
                    if tr.is_finite() {
                        current_mat.opacity = (1.0 - tr).clamp(0.0, 1.0);
                    }
                }
            }
            "Ni" => {
                if let Some(ni) = iter.next().and_then(|s| s.parse::<f32>().ok()) {
                    if ni.is_finite() && (1.0..=3.0).contains(&ni) {
                        current_mat.ior = ni;
                    }
                }
            }
            "map_Kd" => {
                let rest = line.strip_prefix("map_Kd").unwrap_or("");
                current_mat.albedo_tex_path = resolve_tex(rest, warnings);
            }
            "map_Pr" | "map_Roughness" => {
                let rest = line.split_once(char::is_whitespace).map(|x| x.1).unwrap_or("");
                current_mat.roughness_tex_path = resolve_tex(rest, warnings);
            }
            "map_Pm" => {
                let rest = line.strip_prefix("map_Pm").unwrap_or("");
                current_mat.metallic_tex_path = resolve_tex(rest, warnings);
            }
            "map_Bump" | "bump" | "norm" => {
                let rest = line.split_once(char::is_whitespace).map(|x| x.1).unwrap_or("");
                current_mat.normal_tex_path = resolve_tex(rest, warnings);
            }
            _ => {}
        }
    }
    flush(&mut current_name, &mut current_mat, &mut mats);
    mats
}

fn resolve_obj_index(raw: &str, count: usize) -> Result<usize, String> {
    let idx: isize = raw.parse().map_err(|_| format!("invalid OBJ index '{raw}'"))?;
    let resolved = if idx > 0 {
        idx - 1
    } else if idx < 0 {
        count as isize + idx
    } else {
        return Err("OBJ index 0 is invalid".to_string());
    };
    if resolved < 0 || resolved as usize >= count {
        return Err(format!("OBJ index {idx} out of range (count={count})"));
    }
    Ok(resolved as usize)
}

fn parse_obj_file(
    path: &Path,
    scale: f64,
    name_override: Option<&str>,
    base_name: &str,
) -> Result<(Vec<Part>, Vec<String>), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read OBJ '{}': {e}", path.display()))?;
    let obj_dir = path.parent().unwrap_or_else(|| Path::new("."));

    let mut global_pos: Vec<DVec3> = Vec::new();
    let mut global_uv: Vec<[f32; 2]> = Vec::new();
    let mut mtl_lib: HashMap<String, Material> = HashMap::new();
    let mut warnings = Vec::new();

    struct ObjBucket {
        name: String,
        positions: Vec<DVec3>,
        uvs: Vec<[f32; 2]>,
        has_any_uv: bool,
        faces: Vec<[u32; 3]>,
        face_mats: Vec<u16>,
        vert_map: HashMap<(usize, Option<usize>), u32>,
        mat_order: Vec<String>,
        mat_slot_map: HashMap<String, u16>,
    }
    impl ObjBucket {
        fn new(name: String) -> Self {
            Self {
                name,
                positions: Vec::new(),
                uvs: Vec::new(),
                has_any_uv: false,
                faces: Vec::new(),
                face_mats: Vec::new(),
                vert_map: HashMap::new(),
                mat_order: Vec::new(),
                mat_slot_map: HashMap::new(),
            }
        }
        fn slot_for(&mut self, mat_name: &str) -> u16 {
            if let Some(&s) = self.mat_slot_map.get(mat_name) {
                return s;
            }
            let s = self.mat_order.len().min(u16::MAX as usize) as u16;
            self.mat_order.push(mat_name.to_string());
            self.mat_slot_map.insert(mat_name.to_string(), s);
            s
        }
    }

    let mut buckets: Vec<ObjBucket> = Vec::new();
    let mut cur_name = name_override
        .map(|s| sanitize_part_name(s, base_name))
        .unwrap_or_else(|| base_name.to_string());
    let mut cur_mat = String::from("__default__");
    let mut cur_idx: Option<usize> = None;

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut iter = line.split_whitespace();
        let Some(kw) = iter.next() else { continue };
        match kw {
            "v" => {
                let (Some(xs), Some(ys), Some(zs)) = (iter.next(), iter.next(), iter.next()) else {
                    return Err(format!("malformed OBJ vertex line: '{line}'"));
                };
                let x: f64 = xs.parse().map_err(|_| format!("bad OBJ vertex '{xs}'"))?;
                let y: f64 = ys.parse().map_err(|_| format!("bad OBJ vertex '{ys}'"))?;
                let z: f64 = zs.parse().map_err(|_| format!("bad OBJ vertex '{zs}'"))?;
                let sx = x * scale;
                let sy = y * scale;
                let sz = z * scale;
                if !(sx.is_finite() && sy.is_finite() && sz.is_finite()) {
                    return Err("OBJ contains non-finite vertex coordinates".to_string());
                }
                global_pos.push(DVec3::new(sx, sy, sz));
            }
            "vt" => {
                if let Some(us) = iter.next() {
                    if let Ok(u) = us.parse::<f32>() {
                        let v = iter.next().and_then(|vs| vs.parse::<f32>().ok()).unwrap_or(0.0);
                        global_uv.push([
                            if u.is_finite() { u } else { 0.0 },
                            if v.is_finite() { v } else { 0.0 },
                        ]);
                    }
                }
            }
            "mtllib" => {
                let rest = line.strip_prefix("mtllib").unwrap_or("").trim();
                if !rest.is_empty() {
                    let rel = Path::new(rest);
                    if rel.is_absolute()
                        || rel.components().any(|c| matches!(c, std::path::Component::ParentDir))
                    {
                        warnings.push(format!("mtllib path '{rest}' rejected (must stay inside OBJ directory)"));
                    } else {
                        let mtl_path = obj_dir.join(rel);
                        let confined = match (obj_dir.canonicalize(), mtl_path.canonicalize()) {
                            (Ok(base), Ok(canon)) => canon.starts_with(&base),
                            _ => true,
                        };
                        if confined {
                            mtl_lib.extend(parse_mtl_file(&mtl_path, &mut warnings));
                        } else {
                            warnings.push(format!("mtllib path '{rest}' escapes OBJ directory"));
                        }
                    }
                }
            }
            "usemtl" => {
                let name = line.strip_prefix("usemtl").unwrap_or("").trim();
                if !name.is_empty() {
                    cur_mat = name.to_string();
                }
            }
            "o" | "g" => {
                if name_override.is_none() {
                    let raw = line.split_once(char::is_whitespace).map(|x| x.1).unwrap_or("").trim();
                    if !raw.is_empty() {
                        cur_name = sanitize_part_name(raw, base_name);
                        cur_idx = None;
                    }
                }
            }
            "f" => {
                let bi = match cur_idx {
                    Some(i) => i,
                    None => {
                        if let Some(pos) = buckets.iter().position(|b| b.name == cur_name) {
                            cur_idx = Some(pos);
                            pos
                        } else {
                            let pos = buckets.len();
                            buckets.push(ObjBucket::new(cur_name.clone()));
                            cur_idx = Some(pos);
                            pos
                        }
                    }
                };
                let bucket = &mut buckets[bi];
                let slot = bucket.slot_for(&cur_mat);
                let mut corners: Vec<u32> = Vec::new();
                for tok in iter {
                    let mut segs = tok.split('/');
                    let v_str = segs.next().unwrap_or("");
                    let vi = resolve_obj_index(v_str, global_pos.len())?;
                    let ti = match segs.next() {
                        Some(t_str) if !t_str.is_empty() && !global_uv.is_empty() => {
                            Some(resolve_obj_index(t_str, global_uv.len())?)
                        }
                        _ => None,
                    };
                    if ti.is_some() {
                        bucket.has_any_uv = true;
                    }
                    let id = *bucket.vert_map.entry((vi, ti)).or_insert_with(|| {
                        let nid = bucket.positions.len() as u32;
                        bucket.positions.push(global_pos[vi]);
                        bucket.uvs.push(ti.map(|t| global_uv[t]).unwrap_or([0.0, 0.0]));
                        nid
                    });
                    corners.push(id);
                }
                if corners.len() >= 3 {
                    for k in 1..(corners.len() - 1) {
                        let [a, b, c] = [corners[0], corners[k], corners[k + 1]];
                        if a != b && b != c && c != a {
                            bucket.faces.push([a, b, c]);
                            bucket.face_mats.push(slot);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut parts = Vec::new();
    for b in buckets {
        if b.positions.is_empty() || b.faces.is_empty() {
            continue;
        }
        let mut resolved_mats: Vec<Material> = b
            .mat_order
            .iter()
            .map(|mn| mtl_lib.get(mn).cloned().unwrap_or_default())
            .collect();
        if resolved_mats.is_empty() {
            resolved_mats.push(Material::default());
        }
        let primary = resolved_mats.remove(0);
        let has_slots = !resolved_mats.is_empty();
        let mesh = MeshData {
            positions: b.positions,
            faces: b.faces,
            uvs: if b.has_any_uv { b.uvs } else { Vec::new() },
            vertex_colors: Vec::new(),
            vertex_ao: Vec::new(),
            edge_wear: Vec::new(),
            face_materials: if has_slots { b.face_mats } else { Vec::new() },
        };
        let mut part = Part::from_mesh_data(b.name, mesh, primary);
        part.material_slots = resolved_mats;
        parts.push(part);
    }

    if parts.is_empty() {
        return Err("OBJ contains no valid faces".to_string());
    }
    Ok((parts, warnings))
}

// --- glTF 2.0 GLB Importer (with KHR_mesh_quantization) ---

type AccessorSlice<'a> = (usize, usize, usize, u32, bool, &'a [u8]);

fn read_accessor_bytes<'a>(
    doc: &'a Value,
    bin: &'a [u8],
    acc_idx: usize,
) -> Result<AccessorSlice<'a>, String> {
    let acc = doc
        .get("accessors")
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(acc_idx))
        .ok_or_else(|| format!("GLB missing accessor {acc_idx}"))?;
    let bv_idx = acc
        .get("bufferView")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("GLB accessor {acc_idx} missing bufferView"))? as usize;
    let bv = doc
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(bv_idx))
        .ok_or_else(|| format!("GLB missing bufferView {bv_idx}"))?;

    let comp_type = acc
        .get("componentType")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("GLB accessor {acc_idx} missing componentType"))? as u32;
    let count = acc
        .get("count")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("GLB accessor {acc_idx} missing count"))? as usize;
    let acc_type = acc
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("GLB accessor {acc_idx} missing type"))?;
    let normalized = acc.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);

    let comp_count = match acc_type {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        other => return Err(format!("unsupported GLB accessor type '{other}'")),
    };
    let comp_size = match comp_type {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        other => return Err(format!("unsupported GLB componentType {other}")),
    };
    let elem_size = comp_count * comp_size;
    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let bv_len = bv
        .get("byteLength")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("GLB bufferView {bv_idx} missing byteLength"))? as usize;
    let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(elem_size as u64) as usize;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

    let start = bv_off
        .checked_add(acc_off)
        .ok_or("GLB accessor byte offset overflow")?;
    let bv_end = bv_off
        .checked_add(bv_len)
        .ok_or("GLB bufferView byte length overflow")?;
    if bv_end > bin.len() || start > bv_end {
        return Err(format!("GLB accessor {acc_idx} exceeds BIN chunk"));
    }
    if stride < elem_size {
        return Err(format!("GLB bufferView {bv_idx} byteStride {stride} < element size {elem_size}"));
    }
    if count > 0 {
        let needed = (count - 1)
            .checked_mul(stride)
            .and_then(|x| x.checked_add(elem_size))
            .ok_or("GLB accessor span overflow")?;
        if start.checked_add(needed).is_none_or(|end| end > bv_end) {
            return Err(format!("GLB accessor {acc_idx} overflows bufferView"));
        }
    }
    Ok((count, stride, comp_count, comp_type, normalized, &bin[start..bv_end]))
}

fn decode_component_f32(slice: &[u8], comp_type: u32, normalized: bool) -> f32 {
    match comp_type {
        5126 => f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
        5120 => {
            let v = slice[0] as i8;
            if normalized { (f32::from(v) / 127.0).max(-1.0) } else { f32::from(v) }
        }
        5121 => {
            let v = slice[0];
            if normalized { f32::from(v) / 255.0 } else { f32::from(v) }
        }
        5122 => {
            let v = i16::from_le_bytes([slice[0], slice[1]]);
            if normalized { (f32::from(v) / 32767.0).max(-1.0) } else { f32::from(v) }
        }
        5123 => {
            let v = u16::from_le_bytes([slice[0], slice[1]]);
            if normalized { f32::from(v) / 65535.0 } else { f32::from(v) }
        }
        5125 => u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as f32,
        _ => 0.0,
    }
}

fn read_glb_vec3(doc: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<[f32; 3]>, String> {
    let (count, stride, comps, ct, norm, slice) = read_accessor_bytes(doc, bin, acc_idx)?;
    if comps < 3 {
        return Err(format!("GLB accessor {acc_idx} expected >= 3 components, got {comps}"));
    }
    let cs = if ct == 5120 || ct == 5121 { 1 } else if ct == 5122 || ct == 5123 { 2 } else { 4 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * stride;
        let x = decode_component_f32(&slice[base..base + cs], ct, norm);
        let y = decode_component_f32(&slice[base + cs..base + 2 * cs], ct, norm);
        let z = decode_component_f32(&slice[base + 2 * cs..base + 3 * cs], ct, norm);
        out.push([x, y, z]);
    }
    Ok(out)
}

fn read_glb_vec2(doc: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<[f32; 2]>, String> {
    let (count, stride, comps, ct, norm, slice) = read_accessor_bytes(doc, bin, acc_idx)?;
    if comps < 2 {
        return Err(format!("GLB accessor {acc_idx} expected >= 2 components, got {comps}"));
    }
    let cs = if ct == 5120 || ct == 5121 { 1 } else if ct == 5122 || ct == 5123 { 2 } else { 4 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * stride;
        let u = decode_component_f32(&slice[base..base + cs], ct, norm);
        let v = decode_component_f32(&slice[base + cs..base + 2 * cs], ct, norm);
        out.push([u, v]);
    }
    Ok(out)
}

fn read_glb_indices(doc: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<u32>, String> {
    let (count, stride, comps, ct, _, slice) = read_accessor_bytes(doc, bin, acc_idx)?;
    if comps != 1 {
        return Err(format!("GLB index accessor {acc_idx} must be SCALAR"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * stride;
        let idx = match ct {
            5121 => u32::from(slice[base]),
            5123 => u32::from(u16::from_le_bytes([slice[base], slice[base + 1]])),
            5125 => u32::from_le_bytes([slice[base], slice[base + 1], slice[base + 2], slice[base + 3]]),
            other => return Err(format!("unsupported GLB index componentType {other}")),
        };
        out.push(idx);
    }
    Ok(out)
}

fn parse_gltf_material(mat_val: &Value) -> Material {
    let mut m = Material::default();
    if let Some(name) = mat_val.get("name").and_then(|v| v.as_str()) {
        m.preset = name.to_string();
    }
    if let Some(pbr) = mat_val.get("pbrMetallicRoughness").and_then(|v| v.as_object()) {
        if let Some(arr) = pbr.get("baseColorFactor").and_then(|v| v.as_array()) {
            if arr.len() >= 3 {
                m.base_color = [
                    arr[0].as_f64().unwrap_or(0.68) as f32,
                    arr[1].as_f64().unwrap_or(0.70) as f32,
                    arr[2].as_f64().unwrap_or(0.74) as f32,
                ];
            }
            if arr.len() >= 4 {
                m.opacity = arr[3].as_f64().unwrap_or(1.0).clamp(0.0, 1.0) as f32;
            }
        }
        if let Some(met) = pbr.get("metallicFactor").and_then(|v| v.as_f64()) {
            m.metallic = met.clamp(0.0, 1.0) as f32;
        }
        if let Some(rgh) = pbr.get("roughnessFactor").and_then(|v| v.as_f64()) {
            m.roughness = rgh.clamp(0.02, 1.0) as f32;
        }
    }
    if let Some(em) = mat_val.get("emissiveFactor").and_then(|v| v.as_array()) {
        if em.len() >= 3 {
            let rgb = [
                em[0].as_f64().unwrap_or(0.0) as f32,
                em[1].as_f64().unwrap_or(0.0) as f32,
                em[2].as_f64().unwrap_or(0.0) as f32,
            ];
            if rgb[0] > 0.0 || rgb[1] > 0.0 || rgb[2] > 0.0 {
                m.emissive_color = rgb;
                m.emissive_strength = 1.0;
            }
        }
    }
    m
}

fn gltf_node_local_matrix(node: &Value) -> DMat4 {
    if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 16 {
            let mut m = [0.0f64; 16];
            for (i, v) in arr.iter().enumerate() {
                m[i] = v.as_f64().unwrap_or(0.0);
            }
            return DMat4::from_cols_array(&m);
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            DVec3::new(
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            )
        })
        .unwrap_or(DVec3::ZERO);
    let r = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| {
            let q = DQuat::from_xyzw(
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
                a[3].as_f64().unwrap_or(1.0),
            );
            if q.length_squared() > 1e-12 && q.is_finite() {
                q.normalize()
            } else {
                DQuat::IDENTITY
            }
        })
        .unwrap_or(DQuat::IDENTITY);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            DVec3::new(
                a[0].as_f64().unwrap_or(1.0),
                a[1].as_f64().unwrap_or(1.0),
                a[2].as_f64().unwrap_or(1.0),
            )
        })
        .unwrap_or(DVec3::ONE);
    DMat4::from_scale_rotation_translation(s, r, t)
}

fn gltf_yup_to_zup(p: DVec3) -> DVec3 {
    // Inverse of io::to_gltf([x, y, z]) -> [x, z, -y]
    DVec3::new(p.x, -p.z, p.y)
}

fn parse_glb_bytes(
    bytes: &[u8],
    scale: f64,
    name_override: Option<&str>,
    base_name: &str,
) -> Result<(Vec<Part>, Vec<String>), String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("invalid GLB file: missing 'glTF' magic header".to_string());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("unsupported GLB version {version} (expected 2)"));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total_len > bytes.len() {
        return Err("truncated GLB container".to_string());
    }

    let mut off = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while off + 8 <= total_len {
        let clen = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
        let ctype = &bytes[off + 4..off + 8];
        off += 8;
        if off.checked_add(clen).is_none_or(|end| end > total_len) {
            return Err("truncated GLB chunk".to_string());
        }
        if ctype == b"JSON" && json_chunk.is_none() {
            json_chunk = Some(&bytes[off..off + clen]);
        } else if ctype == b"BIN\0" && bin_chunk.is_none() {
            bin_chunk = Some(&bytes[off..off + clen]);
        }
        off += clen;
    }

    let json_bytes = json_chunk.ok_or("GLB missing JSON chunk")?;
    let bin = bin_chunk.unwrap_or(&[]);
    let doc: Value = serde_json::from_slice(json_bytes)
        .map_err(|e| format!("invalid GLB JSON chunk: {e}"))?;

    if let Some(req) = doc.get("extensionsRequired").and_then(|v| v.as_array()) {
        for ext in req {
            if let Some(ext_name) = ext.as_str() {
                if ext_name == "KHR_draco_mesh_compression" {
                    return Err(
                        "GLB requires KHR_draco_mesh_compression, which is not supported by the pure-Rust importer; re-export without Draco or use KHR_mesh_quantization"
                            .to_string(),
                    );
                }
                if ext_name != "KHR_mesh_quantization" {
                    return Err(format!(
                        "GLB requires unsupported extension '{ext_name}'"
                    ));
                }
            }
        }
    }

    let gltf_mats: Vec<Material> = doc
        .get("materials")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().map(parse_gltf_material).collect())
        .unwrap_or_default();

    let meshes = doc
        .get("meshes")
        .and_then(|v| v.as_array())
        .ok_or("GLB document contains no meshes")?;
    let mut warnings = Vec::new();
    let mut parts: Vec<Part> = Vec::new();

    let mut emit_mesh = |mesh_idx: usize, world_xform: DMat4, node_name: &str, parent: Option<String>| -> Result<Option<String>, String> {
        let Some(mesh) = meshes.get(mesh_idx) else {
            warnings.push(format!("node references missing mesh {mesh_idx}"));
            return Ok(None);
        };
        let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) else {
            return Ok(None);
        };
        let det_neg = world_xform.determinant() < 0.0;
        let mut all_pos: Vec<[f64; 3]> = Vec::new();
        let mut all_faces: Vec<[u32; 3]> = Vec::new();
        let mut all_uvs: Vec<[f32; 2]> = Vec::new();
        let mut all_cols: Vec<[f32; 3]> = Vec::new();
        let mut has_uv = false;
        let mut has_col = false;
        let mut face_mats: Vec<u16> = Vec::new();
        let mut mat_list: Vec<Material> = Vec::new();

        for prim in prims {
            if prim
                .get("extensions")
                .and_then(|e| e.get("KHR_draco_mesh_compression"))
                .is_some()
            {
                return Err(
                    "GLB primitive uses KHR_draco_mesh_compression, which is not supported by the pure-Rust importer"
                        .to_string(),
                );
            }
            let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
            if mode != 4 {
                warnings.push(format!("skipped non-triangle GLB primitive (mode={mode})"));
                continue;
            }
            let attrs = prim
                .get("attributes")
                .and_then(|v| v.as_object())
                .ok_or("GLB primitive missing attributes")?;
            let pos_acc = attrs
                .get("POSITION")
                .and_then(|v| v.as_u64())
                .ok_or("GLB primitive missing POSITION attribute")? as usize;
            let raw_pos = read_glb_vec3(&doc, bin, pos_acc)?;
            if raw_pos.is_empty() {
                continue;
            }
            let raw_uv = match attrs.get("TEXCOORD_0").and_then(|v| v.as_u64()) {
                Some(i) => {
                    has_uv = true;
                    Some(read_glb_vec2(&doc, bin, i as usize)?)
                }
                None => None,
            };
            let raw_col = match attrs.get("COLOR_0").and_then(|v| v.as_u64()) {
                Some(i) => {
                    has_col = true;
                    Some(read_glb_vec3(&doc, bin, i as usize)?)
                }
                None => None,
            };

            let indices = match prim.get("indices").and_then(|v| v.as_u64()) {
                Some(i) => read_glb_indices(&doc, bin, i as usize)?,
                None => (0..raw_pos.len() as u32).collect(),
            };
            if indices.len() < 3 {
                continue;
            }
            let base_v = all_pos.len() as u32;
            for (vi, rp) in raw_pos.iter().enumerate() {
                let p_g = world_xform.transform_point3(DVec3::new(
                    f64::from(rp[0]),
                    f64::from(rp[1]),
                    f64::from(rp[2]),
                ));
                let p_z = gltf_yup_to_zup(p_g) * scale;
                all_pos.push(p_z.to_array());
                if let Some(ref uv_arr) = raw_uv {
                    let uv = uv_arr.get(vi).copied().unwrap_or([0.0, 0.0]);
                    all_uvs.push([uv[0], 1.0 - uv[1]]);
                } else {
                    all_uvs.push([0.0, 0.0]);
                }
                if let Some(ref c_arr) = raw_col {
                    all_cols.push(c_arr.get(vi).copied().unwrap_or([1.0, 1.0, 1.0]));
                } else {
                    all_cols.push([1.0, 1.0, 1.0]);
                }
            }
            let slot = mat_list.len().min(u16::MAX as usize) as u16;
            let mat = prim
                .get("material")
                .and_then(|v| v.as_u64())
                .and_then(|mi| gltf_mats.get(mi as usize))
                .cloned()
                .unwrap_or_default();
            mat_list.push(mat);

            for tri in indices.as_chunks::<3>().0 {
                let (a, b, c) = (tri[0], tri[1], tri[2]);
                if a as usize >= raw_pos.len() || b as usize >= raw_pos.len() || c as usize >= raw_pos.len() {
                    return Err("GLB index out of range".to_string());
                }
                if a != b && b != c && c != a {
                    if det_neg {
                        all_faces.push([base_v + a, base_v + c, base_v + b]);
                    } else {
                        all_faces.push([base_v + a, base_v + b, base_v + c]);
                    }
                    face_mats.push(slot);
                }
            }
        }

        if all_pos.is_empty() || all_faces.is_empty() {
            return Ok(None);
        }
        let primary = if mat_list.is_empty() { Material::default() } else { mat_list.remove(0) };
        let has_slots = !mat_list.is_empty();
        let mesh_data = validate_raw_mesh(
            all_pos,
            all_faces,
            has_uv.then_some(all_uvs),
            has_col.then_some(all_cols),
            None,
            None,
            has_slots.then_some(face_mats),
        )?;
        let part_name = sanitize_part_name(node_name, base_name);
        let mut p = Part::from_mesh_data(part_name.clone(), mesh_data, primary);
        p.material_slots = mat_list;
        p.parent = parent;
        parts.push(p);
        Ok(Some(part_name))
    };

    if let Some(nodes) = doc.get("nodes").and_then(|v| v.as_array()) {
        let mut has_parent = vec![false; nodes.len()];
        for node in nodes {
            if let Some(kids) = node.get("children").and_then(|v| v.as_array()) {
                for kid in kids {
                    if let Some(ki) = kid.as_u64() {
                        if (ki as usize) < has_parent.len() {
                            has_parent[ki as usize] = true;
                        }
                    }
                }
            }
        }
        let roots: Vec<usize> = doc
            .get("scenes")
            .and_then(|s| s.as_array())
            .and_then(|arr| {
                let si = doc.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                arr.get(si)
            })
            .and_then(|sc| sc.get("nodes"))
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_else(|| {
                (0..nodes.len()).filter(|&i| !has_parent[i]).collect()
            });

        let mut stack: Vec<(usize, DMat4, Option<String>)> = roots
            .into_iter()
            .rev()
            .map(|r| (r, DMat4::IDENTITY, None))
            .collect();
        let mut visited = HashSet::new();
        let mut emitted_any = false;
        while let Some((ni, parent_xf, parent_name)) = stack.pop() {
            if !visited.insert(ni) {
                continue;
            }
            let Some(node) = nodes.get(ni) else { continue };
            let world_xf = parent_xf * gltf_node_local_matrix(node);
            let mut next_parent = parent_name.clone();
            if let Some(mi) = node.get("mesh").and_then(|v| v.as_u64()) {
                let default_name = format!("{base_name}_{ni}");
                let nname = if let Some(ov) = name_override {
                    if !emitted_any {
                        ov.to_string()
                    } else {
                        format!("{ov}_{ni}")
                    }
                } else {
                    node.get("name").and_then(|v| v.as_str()).unwrap_or(&default_name).to_string()
                };
                if let Some(created) = emit_mesh(mi as usize, world_xf, &nname, parent_name)? {
                    emitted_any = true;
                    next_parent = Some(created);
                }
            }
            if let Some(kids) = node.get("children").and_then(|v| v.as_array()) {
                for kid in kids.iter().rev() {
                    if let Some(ki) = kid.as_u64() {
                        stack.push((ki as usize, world_xf, next_parent.clone()));
                    }
                }
            }
        }
    } else {
        for mi in 0..meshes.len() {
            let nname = name_override
                .map(|s| if mi == 0 { s.to_string() } else { format!("{s}_{mi}") })
                .unwrap_or_else(|| format!("{base_name}_{mi}"));
            let _ = emit_mesh(mi, DMat4::IDENTITY, &nname, None)?;
        }
    }

    if parts.is_empty() {
        return Err("GLB contains no importable triangle geometry".to_string());
    }
    Ok((parts, warnings))
}

// --- Faceted / Planar ISO 10303-21 STEP Importer ---

fn strip_step_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        if in_str {
            let ch = bytes[i] as char;
            out.push(ch);
            if ch == '\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    out.push('\'');
                    i += 1;
                } else {
                    in_str = false;
                }
            }
            i += 1;
        } else if bytes[i] == b'\'' {
            in_str = true;
            out.push('\'');
            i += 1;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn split_step_args(arg_str: &str) -> Vec<&str> {
    let mut args = Vec::new();
    let bytes = arg_str.as_bytes();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if in_str {
            if bytes[i] == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 1;
                } else {
                    in_str = false;
                }
            }
        } else {
            match bytes[i] {
                b'\'' => in_str = true,
                b'(' => depth += 1,
                b')' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => {
                    args.push(arg_str[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    let tail = arg_str[start..].trim();
    if !tail.is_empty() {
        args.push(tail);
    }
    args
}

fn parse_step_ref(tok: &str) -> Option<u64> {
    tok.trim().strip_prefix('#')?.parse::<u64>().ok()
}

fn parse_step_ref_list(tok: &str) -> Vec<u64> {
    let inner = tok.trim().strip_prefix('(').and_then(|s| s.strip_suffix(')')).unwrap_or("");
    split_step_args(inner).into_iter().filter_map(parse_step_ref).collect()
}

fn parse_step_vec3(tok: &str) -> Option<DVec3> {
    let inner = tok.trim().strip_prefix('(').and_then(|s| s.strip_suffix(')')).unwrap_or("");
    let nums = split_step_args(inner);
    if nums.len() != 3 {
        return None;
    }
    let x = nums[0].parse::<f64>().ok()?;
    let y = nums[1].parse::<f64>().ok()?;
    let z = nums[2].parse::<f64>().ok()?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some(DVec3::new(x, y, z))
    } else {
        None
    }
}

fn parse_step_bool(tok: &str) -> Option<bool> {
    match tok.trim().to_ascii_uppercase().as_str() {
        ".T." => Some(true),
        ".F." => Some(false),
        _ => None,
    }
}

fn parse_step_file(
    text: &str,
    scale: f64,
    base_name: &str,
) -> Result<(Vec<Part>, Vec<String>), String> {
    if !text.contains("ISO-10303-21") && !text.contains("DATA;") {
        return Err("invalid STEP file: missing ISO-10303-21 / DATA; section".to_string());
    }
    let cleaned = strip_step_comments(text);
    let data_start = cleaned
        .find("DATA;")
        .map(|i| i + 5)
        .ok_or("STEP file missing DATA; section")?;
    let data_end = cleaned[data_start..]
        .find("ENDSEC;")
        .map(|i| data_start + i)
        .unwrap_or(cleaned.len());
    let data_sec = &cleaned[data_start..data_end];

    let mut entities: HashMap<u64, (String, String)> = HashMap::new();
    let mut cur = String::new();
    let mut in_str = false;
    for ch in data_sec.chars() {
        if in_str {
            cur.push(ch);
            if ch == '\'' {
                in_str = false;
            }
        } else if ch == '\'' {
            in_str = true;
            cur.push(ch);
        } else if ch == ';' {
            let stmt = cur.trim();
            if let Some(rest) = stmt.strip_prefix('#') {
                if let Some((id_s, rhs)) = rest.split_once('=') {
                    if let Ok(id) = id_s.trim().parse::<u64>() {
                        let rhs_t = rhs.trim();
                        if let (Some(lp), Some(rp)) = (rhs_t.find('('), rhs_t.rfind(')')) {
                            if rp > lp {
                                let etype = rhs_t[..lp].trim().to_ascii_uppercase();
                                let args = rhs_t[lp + 1..rp].trim().to_string();
                                entities.insert(id, (etype, args));
                            }
                        }
                    }
                }
            }
            cur.clear();
        } else if ch != '\n' && ch != '\r' {
            cur.push(ch);
        }
    }

    let mut points: HashMap<u64, DVec3> = HashMap::new();
    let mut vertices: HashMap<u64, u64> = HashMap::new(); // vertex_id -> cartesian_point_id
    let mut edge_curves: HashMap<u64, (u64, u64, u64)> = HashMap::new(); // id -> (v1, v2, geom)
    let mut oriented_edges: HashMap<u64, (u64, bool)> = HashMap::new(); // id -> (edge_curve, orientation)
    let mut edge_loops: HashMap<u64, Vec<u64>> = HashMap::new();
    let mut poly_loops: HashMap<u64, Vec<u64>> = HashMap::new();
    let mut bounds_map: HashMap<u64, (bool, u64, bool)> = HashMap::new(); // id -> (is_outer, loop_id, orient)
    let mut adv_faces: Vec<(Vec<u64>, u64, bool)> = Vec::new();
    let mut face_surfaces: Vec<(Vec<u64>, bool)> = Vec::new();
    let mut curved_entities: HashSet<String> = HashSet::new();

    for (&id, (etype, args_s)) in &entities {
        let args = split_step_args(args_s);
        match etype.as_str() {
            "CARTESIAN_POINT" if args.len() >= 2 => {
                if let Some(p) = parse_step_vec3(args[1]) {
                    points.insert(id, p);
                }
            }
            "VERTEX_POINT" if args.len() >= 2 => {
                if let Some(cp) = parse_step_ref(args[1]) {
                    vertices.insert(id, cp);
                }
            }
            "EDGE_CURVE" if args.len() >= 4 => {
                if let (Some(v1), Some(v2), Some(g)) = (
                    parse_step_ref(args[1]),
                    parse_step_ref(args[2]),
                    parse_step_ref(args[3]),
                ) {
                    edge_curves.insert(id, (v1, v2, g));
                }
            }
            "ORIENTED_EDGE" if args.len() >= 5 => {
                if let (Some(ec), Some(ori)) = (parse_step_ref(args[3]), parse_step_bool(args[4])) {
                    oriented_edges.insert(id, (ec, ori));
                }
            }
            "EDGE_LOOP" if args.len() >= 2 => {
                edge_loops.insert(id, parse_step_ref_list(args[1]));
            }
            "POLY_LOOP" if args.len() >= 2 => {
                poly_loops.insert(id, parse_step_ref_list(args[1]));
            }
            "FACE_OUTER_BOUND" if args.len() >= 3 => {
                if let (Some(lid), Some(ori)) = (parse_step_ref(args[1]), parse_step_bool(args[2])) {
                    bounds_map.insert(id, (true, lid, ori));
                }
            }
            "FACE_BOUND" if args.len() >= 3 => {
                if let (Some(lid), Some(ori)) = (parse_step_ref(args[1]), parse_step_bool(args[2])) {
                    bounds_map.insert(id, (false, lid, ori));
                }
            }
            "ADVANCED_FACE" if args.len() >= 4 => {
                let bs = parse_step_ref_list(args[1]);
                if let (Some(surf), Some(same)) = (parse_step_ref(args[2]), parse_step_bool(args[3])) {
                    adv_faces.push((bs, surf, same));
                }
            }
            "FACE_SURFACE" if args.len() >= 4 => {
                let bs = parse_step_ref_list(args[1]);
                if let (Some(surf), Some(same)) = (parse_step_ref(args[2]), parse_step_bool(args[3])) {
                    adv_faces.push((bs, surf, same));
                }
            }
            "FACE" if args.len() >= 2 => {
                face_surfaces.push((parse_step_ref_list(args[1]), true));
            }
            "B_SPLINE_SURFACE"
            | "B_SPLINE_SURFACE_WITH_KNOTS"
            | "RATIONAL_B_SPLINE_SURFACE"
            | "CYLINDRICAL_SURFACE"
            | "CONICAL_SURFACE"
            | "SPHERICAL_SURFACE"
            | "TOROIDAL_SURFACE"
            | "SURFACE_OF_REVOLUTION"
            | "SURFACE_OF_LINEAR_EXTRUSION" => {
                curved_entities.insert(etype.clone());
            }
            _ => {}
        }
    }

    let is_curved_surface = |surf_id: u64| -> Option<String> {
        let (et, _) = entities.get(&surf_id)?;
        if et == "PLANE" {
            None
        } else {
            Some(et.clone())
        }
    };

    let is_curved_edge_geom = |geom_id: u64| -> bool {
        matches!(
            entities.get(&geom_id).map(|x| x.0.as_str()),
            Some("CIRCLE" | "ELLIPSE" | "PARABOLA" | "HYPERBOLA" | "B_SPLINE_CURVE" | "B_SPLINE_CURVE_WITH_KNOTS" | "RATIONAL_B_SPLINE_CURVE")
        )
    };

    let mut vert_map: HashMap<[i64; 3], u32> = HashMap::new();
    let mut positions: Vec<DVec3> = Vec::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();
    let mut warnings = Vec::new();
    let mut skipped_curved = 0usize;

    let mut intern = |p: DVec3| -> u32 {
        let ps = p * scale;
        let key = [
            (ps.x * 1e7).round() as i64,
            (ps.y * 1e7).round() as i64,
            (ps.z * 1e7).round() as i64,
        ];
        *vert_map.entry(key).or_insert_with(|| {
            let id = positions.len() as u32;
            positions.push(ps);
            id
        })
    };

    let reconstruct_loop = |loop_id: u64, bound_ori: bool| -> Option<(Vec<DVec3>, bool)> {
        if let Some(cp_ids) = poly_loops.get(&loop_id) {
            let mut pts: Vec<DVec3> = cp_ids.iter().filter_map(|cid| points.get(cid).copied()).collect();
            if pts.len() >= 3 && !bound_ori {
                pts.reverse();
            }
            return (pts.len() >= 3).then_some((pts, false));
        }
        let oe_ids = edge_loops.get(&loop_id)?;
        let mut pts = Vec::with_capacity(oe_ids.len());
        let mut has_curved = false;
        for &oe_id in oe_ids {
            let &(ec_id, oe_ori) = oriented_edges.get(&oe_id)?;
            let &(v1, v2, geom_id) = edge_curves.get(&ec_id)?;
            if is_curved_edge_geom(geom_id) {
                has_curved = true;
            }
            let start_v = if oe_ori { v1 } else { v2 };
            let cp_id = *vertices.get(&start_v)?;
            pts.push(*points.get(&cp_id)?);
        }
        if !bound_ori {
            pts.reverse();
        }
        (pts.len() >= 3).then_some((pts, has_curved))
    };

    let mut triangulate_planar_face = |bound_ids: &[u64], same_sense: bool, skipped_ref: &mut usize| {
        let mut outer: Option<Vec<DVec3>> = None;
        let mut holes: Vec<Vec<DVec3>> = Vec::new();
        for &bid in bound_ids {
            let Some(&(is_outer, lid, b_ori)) = bounds_map.get(&bid) else { continue };
            let Some((pts, curved_edge)) = reconstruct_loop(lid, b_ori) else { continue };
            if curved_edge {
                *skipped_ref += 1;
                return;
            }
            if is_outer && outer.is_none() {
                outer = Some(pts);
            } else {
                holes.push(pts);
            }
        }
        let Some(outer_pts) = outer.or_else(|| if !holes.is_empty() { Some(holes.remove(0)) } else { None }) else {
            return;
        };
        // Newell normal of outer loop
        let mut n = DVec3::ZERO;
        let k = outer_pts.len();
        for i in 0..k {
            let a = outer_pts[i];
            let b = outer_pts[(i + 1) % k];
            n.x += (a.y - b.y) * (a.z + b.z);
            n.y += (a.z - b.z) * (a.x + b.x);
            n.z += (a.x - b.x) * (a.y + b.y);
        }
        let Some(normal) = n.try_normalize() else { return };
        let _ = same_sense;
        let ref_up = if normal.z.abs() > 0.9 { DVec3::X } else { DVec3::Z };
        let u_ax = ref_up.cross(normal).normalize();
        let v_ax = normal.cross(u_ax).normalize();
        let origin = outer_pts[0];

        let mut all_3d: Vec<DVec3> = Vec::new();
        let mut rings_2d: Vec<Vec<[f64; 2]>> = Vec::new();
        let mut push_ring = |pts: Vec<DVec3>, want_ccw: bool| {
            let mut r2: Vec<[f64; 2]> = pts
                .iter()
                .map(|&p| {
                    let d = p - origin;
                    [d.dot(u_ax), d.dot(v_ax)]
                })
                .collect();
            let mut area2 = 0.0;
            for i in 0..r2.len() {
                let a = r2[i];
                let b = r2[(i + 1) % r2.len()];
                area2 += a[0] * b[1] - b[0] * a[1];
            }
            let mut r3 = pts;
            if (want_ccw && area2 < 0.0) || (!want_ccw && area2 > 0.0) {
                r2.reverse();
                r3.reverse();
            }
            rings_2d.push(r2);
            all_3d.extend(r3);
        };
        push_ring(outer_pts, true);
        for h in holes {
            push_ring(h, false);
        }

        if let Some(tris) = manifold3d::triangulate_polygons(&rings_2d, 1e-8) {
            let v_ids: Vec<u32> = all_3d.into_iter().map(&mut intern).collect();
            for [i0, i1, i2] in tris {
                let (a, b, c) = (v_ids[i0 as usize], v_ids[i1 as usize], v_ids[i2 as usize]);
                if a != b && b != c && c != a {
                    faces.push([a, b, c]);
                }
            }
        }
    };

    for (bs, surf_id, same) in adv_faces {
        if is_curved_surface(surf_id).is_some() {
            skipped_curved += 1;
            continue;
        }
        triangulate_planar_face(&bs, same, &mut skipped_curved);
    }
    for (bs, same) in face_surfaces {
        triangulate_planar_face(&bs, same, &mut skipped_curved);
    }

    if faces.is_empty() {
        let detail = if !curved_entities.is_empty() || skipped_curved > 0 {
            let mut list: Vec<&str> = curved_entities.iter().map(|s| s.as_str()).collect();
            list.sort_unstable();
            format!(
                "STEP file contains curved/NURBS surfaces ({}) which are not supported by the pure-Rust faceted STEP importer; tessellate and export as .stl, .obj, or .glb",
                if list.is_empty() { "curved edges".to_string() } else { list.join(", ") }
            )
        } else {
            "STEP file contained no importable planar/faceted B-rep faces".to_string()
        };
        return Err(detail);
    }
    if skipped_curved > 0 {
        warnings.push(format!(
            "skipped {skipped_curved} curved STEP face(s); only planar/faceted B-rep faces were imported"
        ));
    }

    let part = Part::new(base_name.to_string(), positions, faces);
    Ok((vec![part], warnings))
}

/// Pure-Rust unified mesh importer for `.stl`, `.obj` (+`.mtl`), `.glb`, and faceted `.step`/`.stp`.
pub fn import_mesh(
    path: &str,
    scale: f64,
    name: Option<&str>,
) -> Result<(Vec<Part>, String), String> {
    if !(scale.is_finite() && scale > 0.0) {
        return Err(format!("import scale must be positive and finite, got {scale:?}"));
    }
    let p = Path::new(path);
    if !p.is_file() {
        return Err(format!("cannot find mesh file '{path}'"));
    }
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let stem = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("imported");
    let base_name = name
        .map(|s| sanitize_part_name(s, "imported"))
        .unwrap_or_else(|| sanitize_part_name(stem, "imported"));

    let (format, parts, warnings) = match ext.as_str() {
        "stl" => {
            let bytes = std::fs::read(p).map_err(|e| format!("cannot read STL '{path}': {e}"))?;
            let (parts, warnings) = parse_stl_bytes(&bytes, scale, &base_name)?;
            ("stl", parts, warnings)
        }
        "obj" => {
            let (parts, warnings) = parse_obj_file(p, scale, name, &base_name)?;
            ("obj", parts, warnings)
        }
        "glb" => {
            let bytes = std::fs::read(p).map_err(|e| format!("cannot read GLB '{path}': {e}"))?;
            let (parts, warnings) = parse_glb_bytes(&bytes, scale, name, &base_name)?;
            ("glb", parts, warnings)
        }
        "step" | "stp" => {
            let text = std::fs::read_to_string(p)
                .map_err(|e| format!("cannot read STEP '{path}': {e}"))?;
            let (parts, warnings) = parse_step_file(&text, scale, &base_name)?;
            ("step", parts, warnings)
        }
        other => {
            return Err(format!(
                "unsupported mesh format '.{other}'; supported: .glb, .obj, .stl, .step, .stp"
            ));
        }
    };

    let stats = finish_stats(format, &parts, warnings)?;
    Ok((parts, stats))
}

#[allow(dead_code)]
pub fn parse_material_str(ms: &str) -> Result<Material, String> {
    if let Ok(val) = serde_json::from_str::<Value>(ms) {
        parse_material_val(&val)
    } else {
        Material::from_preset(ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{write_compressed_glb, write_glb, write_obj, write_stl};
    use crate::mesh::{auto_uv_unwrap, cuboid, is_watertight, mass};

    #[test]
    fn import_stl_binary_and_ascii_roundtrip() {
        let dir = std::env::temp_dir().join(format!("nullmesh_imp_stl_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let b = cuboid("cube".into(), 2.0, 1.0, 0.5);
        let bin_path = dir.join("cube.stl");
        write_stl(&[b], bin_path.to_str().unwrap(), 1.0).unwrap();

        let (parts, stats_s) = import_mesh(bin_path.to_str().unwrap(), 1.0, Some("imp_bin")).unwrap();
        let stats: Value = serde_json::from_str(&stats_s).unwrap();
        assert_eq!(stats["format"], "stl");
        assert_eq!(parts.len(), 1);
        assert!(is_watertight(&parts[0]));
        assert!((mass(&parts[0]).0 - 1.0).abs() < 1e-5);

        let ascii = "\
solid tri
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 2 0 0
      vertex 0 2 0
    endloop
  endfacet
endsolid tri
";
        let asc_path = dir.join("tri.stl");
        std::fs::write(&asc_path, ascii).unwrap();
        let (ap, _) = import_mesh(asc_path.to_str().unwrap(), 0.5, Some("imp_asc")).unwrap();
        assert_eq!(ap[0].face_count(), 1);
        assert!((ap[0].bounds().1.x - 1.0).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_obj_with_mtl_and_multi_material_roundtrip() {
        let dir = std::env::temp_dir().join(format!("nullmesh_imp_obj_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mut b = cuboid("blk".into(), 2.0, 2.0, 2.0);
        auto_uv_unwrap(&mut b, "box", 1.0).unwrap();
        let red = Material { base_color: [0.9, 0.1, 0.1], ..Default::default() };
        b.assign_material_slot(&[0, 1], red).unwrap();
        let obj_path = dir.join("blk.obj");
        write_obj(&[b], obj_path.to_str().unwrap(), 1.0, true).unwrap();

        let (parts, stats_s) = import_mesh(obj_path.to_str().unwrap(), 1.0, None).unwrap();
        let stats: Value = serde_json::from_str(&stats_s).unwrap();
        assert_eq!(stats["format"], "obj");
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].face_count(), 12);
        assert!(!parts[0].mesh.uvs.is_empty());
        assert_eq!(parts[0].material_slots.len(), 1);
        assert_eq!(parts[0].mesh.face_materials.len(), 12);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_glb_standard_quantized_and_draco_error() {
        let dir = std::env::temp_dir().join(format!("nullmesh_imp_glb_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mut a = cuboid("box".into(), 2.0, 1.0, 3.0);
        auto_uv_unwrap(&mut a, "box", 1.0).unwrap();
        a.material = Material::from_preset("brushed_metal").unwrap();

        let p_glb = dir.join("std.glb");
        write_glb(&[a.clone()], p_glb.to_str().unwrap(), 1.0).unwrap();
        let (parts, stats_s) = import_mesh(p_glb.to_str().unwrap(), 1.0, Some("std_in")).unwrap();
        let stats: Value = serde_json::from_str(&stats_s).unwrap();
        assert_eq!(stats["format"], "glb");
        assert!((parts[0].bounds().1.z - 1.5).abs() < 1e-4);
        assert!((parts[0].bounds().1.y - 0.5).abs() < 1e-4);
        assert!((parts[0].material.metallic - 0.92).abs() < 1e-3);

        // Quantized KHR_mesh_quantization GLB round-trip
        let p_qglb = dir.join("quant.glb");
        write_compressed_glb(&[a], p_qglb.to_str().unwrap(), 1.0, 14, None).unwrap();
        let (qparts, _) = import_mesh(p_qglb.to_str().unwrap(), 1.0, Some("q_in")).unwrap();
        assert!((qparts[0].bounds().1.z - 1.5).abs() < 1e-2);
        assert!((qparts[0].bounds().1.x - 1.0).abs() < 1e-2);

        // Draco-required GLB must fail explicitly (no fake fallback)
        let draco_doc = json!({
            "asset": {"version": "2.0"},
            "extensionsRequired": ["KHR_draco_mesh_compression"],
            "meshes": []
        });
        let mut jbytes = serde_json::to_vec(&draco_doc).unwrap();
        jbytes.resize(jbytes.len().next_multiple_of(4), b' ');
        let total = (12 + 8 + jbytes.len()) as u32;
        let mut draco_glb = Vec::new();
        draco_glb.extend_from_slice(b"glTF");
        draco_glb.extend_from_slice(&2u32.to_le_bytes());
        draco_glb.extend_from_slice(&total.to_le_bytes());
        draco_glb.extend_from_slice(&(jbytes.len() as u32).to_le_bytes());
        draco_glb.extend_from_slice(b"JSON");
        draco_glb.extend_from_slice(&jbytes);
        let p_draco = dir.join("draco.glb");
        std::fs::write(&p_draco, draco_glb).unwrap();
        let err = import_mesh(p_draco.to_str().unwrap(), 1.0, None)
            .err()
            .expect("expected Draco error");
        assert!(err.contains("Draco") || err.contains("KHR_draco_mesh_compression"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_step_faceted_succeeds_and_nurbs_errors_explicitly() {
        let dir = std::env::temp_dir().join(format!("nullmesh_imp_step_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        let faceted = "\
ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('faceted square'),'2;1');
ENDSEC;
DATA;
#1 = CARTESIAN_POINT('',(0.0,0.0,0.0));
#2 = CARTESIAN_POINT('',(2.0,0.0,0.0));
#3 = CARTESIAN_POINT('',(2.0,3.0,0.0));
#4 = CARTESIAN_POINT('',(0.0,3.0,0.0));
#5 = POLY_LOOP('',(#1,#2,#3,#4));
#6 = FACE_OUTER_BOUND('',#5,.T.);
#7 = PLANE('',#8);
#8 = AXIS2_PLACEMENT_3D('',#1,#9,#10);
#9 = DIRECTION('',(0.0,0.0,1.0));
#10 = DIRECTION('',(1.0,0.0,0.0));
#11 = ADVANCED_FACE('',(#6),#7,.T.);
ENDSEC;
END-ISO-10303-21;
";
        let p_ok = dir.join("plate.step");
        std::fs::write(&p_ok, faceted).unwrap();
        let (parts, stats_s) = import_mesh(p_ok.to_str().unwrap(), 1.0, Some("stp_ok")).unwrap();
        let stats: Value = serde_json::from_str(&stats_s).unwrap();
        assert_eq!(stats["format"], "step");
        assert_eq!(parts[0].face_count(), 2);
        assert!((parts[0].bounds().1.x - 2.0).abs() < 1e-6);
        assert!((parts[0].bounds().1.y - 3.0).abs() < 1e-6);

        let nurbs = "\
ISO-10303-21;
DATA;
#1 = CARTESIAN_POINT('',(0.0,0.0,0.0));
#2 = POLY_LOOP('',(#1));
#3 = FACE_OUTER_BOUND('',#2,.T.);
#4 = B_SPLINE_SURFACE_WITH_KNOTS('',3,3,((#1)),.UNSPECIFIED.,.F.,.F.,.F.,(4),(4),(0.,1.),(0.,1.),.UNSPECIFIED.);
#5 = ADVANCED_FACE('',(#3),#4,.T.);
ENDSEC;
END-ISO-10303-21;
";
        let p_nurbs = dir.join("nurbs.step");
        std::fs::write(&p_nurbs, nurbs).unwrap();
        let err = import_mesh(p_nurbs.to_str().unwrap(), 1.0, None)
            .err()
            .expect("expected NURBS error");
        assert!(err.contains("NURBS") || err.contains("B_SPLINE_SURFACE"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
