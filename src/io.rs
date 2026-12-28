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

fn heatmap_rgb(t: f32) -> [u8; 3] {
    // 0.0 -> dark navy, 0.25 -> blue/cyan, 0.55 -> magenta/red, 0.8 -> orange, 1.0 -> bright yellow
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

/// Compare two PNG renders pixel-by-pixel via Rust `image` crate (zero NumPy/Pillow).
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

/// Export a 4-panel orthographic vector SVG blueprint (`FRONT`, `RIGHT`, `TOP`, `ISO`).
pub fn export_blueprint_svg(
    parts: &[Part],
    path: &str,
    units_str: &str,
    scale_override: Option<f64>,
) -> Result<String, String> {
    use crate::lookdev::PartRole;
    use std::collections::HashMap;
    use std::fmt::Write;

    if parts.is_empty() {
        return Err("cannot export blueprint: scene is empty".to_string());
    }
    if let Some(s) = scale_override {
        if !(s.is_finite() && s > 0.0) {
            return Err(format!("blueprint scale must be positive and finite, got {s:?}"));
        }
    }

    let has_solid = parts.iter().any(|p| p.material.role == PartRole::Solid);
    let active: Vec<&Part> = parts
        .iter()
        .filter(|p| !has_solid || p.material.role == PartRole::Solid)
        .collect();
    let (lo, hi) = crate::mesh::bounds(active.iter().flat_map(|p| p.positions.iter().copied()));
    let size = hi - lo;
    let center = (lo + hi) * 0.5;
    let diag = size.length().max(1e-6);

    let views = [
        bp_view("FRONT", DVec3::Y),
        bp_view("RIGHT", DVec3::NEG_X),
        bp_view("TOP", DVec3::NEG_Z),
        bp_view("ISO", DVec3::new(-1.0, 1.0, -0.8)),
    ];

    let canvas_w = 1200.0_f64;
    let canvas_h = 920.0_f64;
    let margin = 24.0_f64;
    let title_h = 72.0_f64;
    let grid_w = canvas_w - 2.0 * margin;
    let grid_h = canvas_h - 2.0 * margin - title_h;
    let cell_w = grid_w * 0.5;
    let cell_h = grid_h * 0.5;

    let mut max_extent = 1e-6_f64;
    for v in &views {
        for part in &active {
            for &p in &part.positions {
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

    // Build shared edge map per part for clean silhouette & crease extraction.
    struct EdgeRecord {
        a: DVec3,
        b: DVec3,
        normals: Vec<DVec3>,
    }
    let mut all_edges: Vec<EdgeRecord> = Vec::new();
    for part in &active {
        let mut map: HashMap<([i64; 3], [i64; 3]), EdgeRecord> = HashMap::new();
        for face in &part.faces {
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
    let _ = writeln!(
        svg,
        "  <line x1=\"{:.1}\" y1=\"{margin:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#cbd5e1\" stroke-width=\"1.2\"/>",
        margin + cell_w,
        margin + cell_w,
        margin + grid_h
    );
    let _ = writeln!(
        svg,
        "  <line x1=\"{margin:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#cbd5e1\" stroke-width=\"1.2\"/>",
        margin + cell_h,
        margin + grid_w,
        margin + cell_h
    );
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
        let ox = margin + (vi % 2) as f64 * cell_w;
        let oy = margin + (vi / 2) as f64 * cell_h;
        let cx = ox + cell_w * 0.5;
        let cy = oy + cell_h * 0.5 + 4.0;
        let zb_half = zbuf_res as f64 * 0.5;
        let zb_scale = (zbuf_res as f64 * 0.34) / max_extent;

        // Lightweight orthographic z-buffer for crisp CAD hidden-line classification.
        let mut zbuf = vec![f64::INFINITY; zbuf_res * zbuf_res];
        for part in &active {
            for face in &part.faces {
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

        // Dimension callouts on orthographic panels.
        let mut h_min = f64::INFINITY;
        let mut h_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for part in &active {
            for &p in &part.positions {
                let q = p - center;
                h_min = h_min.min(cx + q.dot(v.right) * proj_scale);
                h_max = h_max.max(cx + q.dot(v.right) * proj_scale);
                v_min = v_min.min(cy - q.dot(v.up) * proj_scale);
                v_max = v_max.max(cy - q.dot(v.up) * proj_scale);
            }
        }
        let u_esc = escape_xml(units_str);
        if v.label == "FRONT" || v.label == "TOP" || v.label == "RIGHT" {
            let h_val = match v.label {
                "FRONT" | "TOP" => size.x,
                _ => size.y,
            };
            let v_val = match v.label {
                "TOP" => size.y,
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

    #[test]
    fn compare_render_identical_different_and_mismatch() {
        use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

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
        buf_b[0] = 200; // one channel +100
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
            &export_blueprint_svg(&[box_part], out.to_str().unwrap(), "mm", None).unwrap(),
        )
        .unwrap();
        assert!(meta["edge_count"].as_u64().unwrap() > 12);
        assert_eq!(meta["units"], "mm");
        let text = std::fs::read_to_string(&out).unwrap();
        assert!(text.contains("<svg "));
        assert!(text.contains("<line "));
        assert!(text.contains("FRONT"));
        assert!(text.contains("RIGHT"));
        assert!(text.contains("TOP"));
        assert!(text.contains("ISO"));
        assert!(text.contains("4.0 x 2.0 x 1.5 mm"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
