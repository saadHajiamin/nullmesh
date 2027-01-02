//! Everything that goes through the Manifold kernel: solids, booleans, shells, modifiers, fracture and remesh.

use crate::analysis::PartBvh;
use crate::mesh::{compute_vertex_normals, is_watertight, mass, part_topology_details, surface_area, Part};
use glam::DVec3;
use manifold3d::{CrossSection, Manifold};
use std::collections::{HashMap, HashSet};
use std::f64::consts::{FRAC_PI_2, TAU};

/// Volumes below this fraction of a part count as nothing.
const NEGLIGIBLE: f64 = 1e-9;

pub fn to_manifold(part: &Part) -> Result<Manifold, String> {
    let verts: Vec<f64> = part.world_positions().flat_map(|p| p.to_array()).collect();
    let tris: Vec<u64> = part.mesh.faces.iter().flatten().map(|&i| u64::from(i)).collect();
    match Manifold::from_mesh_f64(&verts, 3, &tris) {
        Ok(m) => Ok(m),
        Err(first_err) => {
            // UV seam unwrapping splits vertex indices at identical 3D positions; weld before failing.
            let (lo, hi) = part.bounds();
            if !lo.is_finite() || !hi.is_finite() {
                return Err(format!("part '{}' contains non-finite vertex coordinates", part.name));
            }
            let scale = 1.0 / ((hi - lo).length().max(1e-6) * 1e-8);
            let mut map: HashMap<[i64; 3], u64> = HashMap::with_capacity(part.vert_count());
            let mut remap: Vec<u64> = Vec::with_capacity(part.vert_count());
            let mut w_verts: Vec<f64> = Vec::new();
            for p in part.world_positions() {
                if !p.is_finite() {
                    return Err(format!("part '{}' contains non-finite vertex coordinates", part.name));
                }
                let rel = p - lo;
                let key = [
                    (rel.x * scale).round() as i64,
                    (rel.y * scale).round() as i64,
                    (rel.z * scale).round() as i64,
                ];
                let id = *map.entry(key).or_insert_with(|| {
                    let nid = (w_verts.len() / 3) as u64;
                    w_verts.extend_from_slice(&p.to_array());
                    nid
                });
                remap.push(id);
            }
            let mut w_tris: Vec<u64> = Vec::with_capacity(tris.len());
            for &[a, b, c] in &part.mesh.faces {
                let (Some(&ra), Some(&rb), Some(&rc)) = (
                    remap.get(a as usize),
                    remap.get(b as usize),
                    remap.get(c as usize),
                ) else {
                    return Err(format!("part '{}' has out-of-range face vertex index", part.name));
                };
                if ra != rb && rb != rc && rc != ra {
                    w_tris.extend_from_slice(&[ra, rb, rc]);
                }
            }
            if w_tris.is_empty() {
                return Err(format!("part '{}' is not a valid solid: {first_err}", part.name));
            }
            Manifold::from_mesh_f64(&w_verts, 3, &w_tris)
                .map_err(|e| format!("part '{}' is not a valid solid: {e}", part.name))
        }
    }
}

fn from_manifold(solid: &Manifold, name: String) -> Result<Part, String> {
    solid.status().map_err(|e| format!("geometry kernel failed on '{name}': {e}"))?;
    if solid.is_empty() {
        return Err(format!("'{name}' would be empty"));
    }
    let (props, stride, tris) = solid.to_mesh_f64();
    let positions = props.chunks_exact(stride).map(|v| DVec3::new(v[0], v[1], v[2])).collect();
    let (chunks, _) = tris.as_chunks::<3>();
    let faces = chunks
        .iter()
        .map(|&[a, b, c]| [a as u32, b as u32, c as u32])
        .collect();
    Ok(Part::new(name, positions, faces))
}

pub fn hull(name: String, points: &[DVec3]) -> Result<Part, String> {
    if points.len() < 4 {
        return Err(format!("convex hull '{name}' needs at least 4 points, got {}", points.len()));
    }
    let points: Vec<[f64; 3]> = points.iter().map(|p| p.to_array()).collect();
    from_manifold(&Manifold::hull_pts(&points), name)
}

fn ring(radius: f64, z: f64, segments: u32) -> impl Iterator<Item = DVec3> {
    (0..segments).map(move |i| {
        let a = TAU * f64::from(i) / f64::from(segments);
        DVec3::new(radius * a.cos(), radius * a.sin(), z)
    })
}

pub fn sphere(name: String, r: f64, segments: u32) -> Result<Part, String> {
    from_manifold(&Manifold::sphere(r, segments as i32), name)
}

pub fn cone(name: String, r: f64, h: f64, top: f64, segments: u32) -> Result<Part, String> {
    let mut points: Vec<DVec3> = ring(r, -h * 0.5, segments).collect();
    if top > 0.0 {
        points.extend(ring(top, h * 0.5, segments));
    } else {
        points.push(DVec3::new(0.0, 0.0, h * 0.5));
    }
    hull(name, &points)
}

/// Box with every edge rounded: the hull of a ball placed in each corner.
pub fn rounded_box(name: String, size: DVec3, r: f64, segments: u32) -> Result<Part, String> {
    let ball = sphere(name.clone(), r, segments)?;
    let inner = size * 0.5 - DVec3::splat(r);
    let mut points = Vec::with_capacity(ball.vert_count() * 8);
    for i in 0..8u32 {
        let sign = |bit: u32| if i & bit != 0 { 1.0 } else { -1.0 };
        let corner = inner * DVec3::new(sign(1), sign(2), sign(4));
        points.extend(ball.world_positions().map(|p| p + corner));
    }
    hull(name, &points)
}

pub fn rounded_cylinder(
    name: String,
    r: f64,
    h: f64,
    fillet: f64,
    segments: u32,
) -> Result<Part, String> {
    let steps = (segments / 4).max(2);
    let mut points = Vec::new();
    for k in 0..=steps {
        let a = FRAC_PI_2 * f64::from(k) / f64::from(steps);
        let radius = r - fillet + fillet * a.cos();
        let z = h * 0.5 - fillet + fillet * a.sin();
        points.extend(ring(radius, z, segments));
        points.extend(ring(radius, -z, segments));
    }
    hull(name, &points)
}

/// Extrudes counter-clockwise 2D outlines, centered on z = 0.
pub fn prism(name: String, outlines: &[Vec<[f64; 2]>], height: f64) -> Result<Part, String> {
    let solid = CrossSection::from_polygons(outlines).extrude(height);
    from_manifold(&solid.translate(0.0, 0.0, -height * 0.5), name)
}

pub fn shared_volume(a: &Part, b: &Part) -> f64 {
    match (to_manifold(a), to_manifold(b)) {
        (Ok(a), Ok(b)) => a.intersection(&b).volume(),
        _ => 0.0,
    }
}

fn describe(parts: &[&Part]) -> String {
    let (lo, hi) = crate::mesh::bounds(parts.iter().flat_map(|p| p.world_positions()));
    let fmt = |v: DVec3| v.to_array().map(|c| (c * 1e6).round() / 1e6 + 0.0);
    format!("{:?}..{:?}", fmt(lo), fmt(hi))
}

/// Applies `tool` to the target parts and returns their (volume before, after).
/// `union` merges the targets and tool into one part called `name`.
pub fn boolean(
    parts: &mut Vec<Part>,
    targets: &[usize],
    tool: &[Part],
    op: &str,
    name: &str,
) -> Result<(f64, f64), String> {
    let solids = targets
        .iter()
        .map(|&i| to_manifold(&parts[i]))
        .collect::<Result<Vec<_>, _>>()?;
    let tools = tool.iter().map(to_manifold).collect::<Result<Vec<_>, _>>()?;
    let before: f64 = solids.iter().map(Manifold::volume).sum();

    if op == "union" {
        let mut all = solids;
        all.extend(tools);
        let merged = from_manifold(&Manifold::batch_union(&all), name.to_string())?
            .with_meta_from(&parts[targets[0]]);
        let after = to_manifold(&merged)?.volume();
        for &i in targets.iter().rev() {
            parts.remove(i);
        }
        parts.insert(targets[0], merged);
        return Ok((before, after));
    }

    let tool_solid = Manifold::batch_union(&tools);
    let (mut after, mut changed) = (0.0, Vec::new());
    for (&i, solid) in targets.iter().zip(&solids) {
        let part = &parts[i];
        let result = match op {
            "cut" => solid.difference(&tool_solid),
            "intersect" => solid.intersection(&tool_solid),
            other => return Err(format!("unknown boolean '{other}'")),
        };
        let (v0, v1) = (solid.volume(), result.volume());
        let empty = result.is_empty() || v1 <= v0 * NEGLIGIBLE;
        if empty && op == "intersect" {
            return Err(format!(
                "intersect tool does not overlap '{}': tool bbox {} vs part bbox {}",
                part.name,
                describe(&tool.iter().collect::<Vec<_>>()),
                describe(&[part])
            ));
        }
        if empty {
            return Err(format!("cut would remove all of '{}'", part.name));
        }
        after += v1;
        if op == "intersect" || v0 - v1 > v0 * NEGLIGIBLE {
            let updated = from_manifold(&result, part.name.clone())?.with_meta_from(part);
            changed.push((i, updated));
        }
    }
    if changed.is_empty() {
        let targeted: Vec<&Part> = targets.iter().map(|&i| &parts[i]).collect();
        return Err(format!(
            "cut tool does not intersect the target: tool bbox {} vs target bbox {}",
            describe(&tool.iter().collect::<Vec<_>>()),
            describe(&targeted)
        ));
    }
    for (i, part) in changed {
        parts[i] = part;
    }
    Ok((before, after))
}

/// The distinct face planes as (outward normal, offset).
fn planes(part: &Part) -> Vec<(DVec3, f64)> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for face in &part.mesh.faces {
        let [a, b, c] = part.corners(face);
        let Some(n) = (b - a).cross(c - a).try_normalize() else { continue };
        let d = n.dot(a);
        if seen.insert([n.x, n.y, n.z, d].map(|v| (v * 1e6).round() as i64)) {
            out.push((n, d));
        }
    }
    out
}

/// The convex solid bounded by n.x <= d, built in one pass from the dual hull.
fn from_half_spaces(planes: &[(DVec3, f64)], center: DVec3) -> Option<Manifold> {
    let mut dual = Vec::with_capacity(planes.len());
    for &(n, d) in planes {
        let room = d - n.dot(center);
        if room <= d.abs() * 1e-9 {
            return None;
        }
        dual.push(n / room);
    }
    let dual = hull(String::new(), &dual).ok()?;
    let mut corners = Vec::with_capacity(dual.face_count());
    for face in &dual.mesh.faces {
        let [a, b, c] = dual.corners(face);
        let Some(m) = (b - a).cross(c - a).try_normalize() else { continue };
        let e = m.dot(a);
        if e <= 0.0 {
            return None;
        }
        corners.push((m / e + center).to_array());
    }
    Some(Manifold::hull_pts(&corners))
}

/// Hollows a part to wall thickness `t`, leaving the faces in `open` open.
pub fn shell(part: &Part, t: f64, open: &[DVec3]) -> Result<Part, String> {
    let name = &part.name;
    let solid = to_manifold(part)?;
    let volume = solid.volume();
    let convex = solid.hull().volume() - volume <= volume * 1e-6;
    let too_thick = || format!("wall {t} is too thick for '{name}'");

    let mut norm_open: Vec<DVec3> = Vec::with_capacity(open.len());
    for &o in open {
        if !o.is_finite() {
            return Err("shell open direction must be finite".to_string());
        }
        let Some(no) = o.try_normalize() else {
            return Err("shell open direction cannot be zero".to_string());
        };
        norm_open.push(no);
    }
    let cavity = if convex {
        let planes = planes(part);
        if norm_open.iter().any(|o| !planes.iter().any(|(n, _)| n.dot(*o) > 1.0 - 1e-6)) {
            return Err(format!("'{name}' has no flat face on that side to open"));
        }
        let inner: Vec<(DVec3, f64)> = planes.iter().map(|&(n, d)| (n, d - t)).collect();
        let mut cavity = match from_half_spaces(&inner, mass(part).1) {
            Some(cavity) => cavity,
            None => {
                let mut cavity = to_manifold(part)?;
                for &(n, d) in &inner {
                    cavity = cavity.trim_by_plane((-n).to_array(), -d);
                }
                cavity
            }
        };
        if cavity.is_empty() || cavity.volume() <= volume * NEGLIGIBLE {
            return Err(too_thick());
        }
        for &side in &norm_open {
            let mut points: Vec<DVec3> = from_manifold(&cavity, name.clone())?
                .world_positions()
                .collect();
            let reach = points.iter().map(|p| p.dot(side)).fold(f64::NEG_INFINITY, f64::max);
            let lifted: Vec<DVec3> = points
                .iter()
                .filter(|p| p.dot(side) > reach - t * 1e-6)
                .map(|&p| p + side * t)
                .collect();
            points.extend(lifted);
            let points: Vec<[f64; 3]> = points.iter().map(|p| p.to_array()).collect();
            cavity = Manifold::hull_pts(&points);
        }
        cavity
    } else {
        if !open.is_empty() {
            return Err(format!(
                "open= needs a convex part and '{name}' is not; shell it closed, then cut() the opening"
            ));
        }
        solid.minkowski_difference(&Manifold::sphere(t, 16))
    };

    if cavity.is_empty() || cavity.volume() <= volume * NEGLIGIBLE {
        return Err(too_thick());
    }
    Ok(from_manifold(&solid.difference(&cavity), name.clone())?.with_meta_from(part))
}

// --- Phase 6 modifiers, deformation, fracture, remesh, slicing & mass ---

/// Real edge bevel / chamfer on sharp dihedral edges (`angle_deg` threshold).
/// Convex solids use exact half-space trimming; non-convex solids subtract wedge cutters along sharp convex edges.
pub fn bevel_edges(
    part: &Part,
    width: f64,
    segments: u32,
    angle_deg: f64,
) -> Result<(Part, serde_json::Value), String> {
    if !(width.is_finite() && width > 0.0) {
        return Err(format!("bevel width must be positive and finite, got {width:?}"));
    }
    if !(1..=16).contains(&segments) {
        return Err(format!("bevel segments must be 1..=16, got {segments}"));
    }
    if !(angle_deg.is_finite() && (1.0..=179.0).contains(&angle_deg)) {
        return Err(format!("bevel angle_deg must be in 1..=179, got {angle_deg:?}"));
    }

    let solid = to_manifold(part)?;
    let vol_before = solid.volume();
    let convex = solid.hull().volume() - vol_before <= vol_before * 1e-6;
    let cos_thresh = angle_deg.to_radians().cos();

    struct EdgeInfo {
        a: DVec3,
        b: DVec3,
        faces: Vec<(DVec3, DVec3)>, // (unit normal, face centroid)
    }
    let mut edge_map: HashMap<(u32, u32), EdgeInfo> = HashMap::new();
    for f in &part.mesh.faces {
        let [pa, pb, pc] = part.corners(f);
        let Some(n) = (pb - pa).cross(pc - pa).try_normalize() else { continue };
        let fc = (pa + pb + pc) / 3.0;
        for (u, w, pu, pw) in [(f[0], f[1], pa, pb), (f[1], f[2], pb, pc), (f[2], f[0], pc, pa)] {
            let (key, ea, eb) = if u <= w { ((u, w), pu, pw) } else { ((w, u), pw, pu) };
            edge_map
                .entry(key)
                .or_insert_with(|| EdgeInfo { a: ea, b: eb, faces: Vec::new() })
                .faces
                .push((n, fc));
        }
    }

    let mut beveled_count = 0usize;
    let mut result_solid = solid;

    if convex {
        let mut cut_planes: Vec<(DVec3, f64)> = Vec::new();
        let mut seen = HashSet::new();
        for info in edge_map.values() {
            if info.faces.len() < 2 {
                continue;
            }
            let (n1, _) = info.faces[0];
            let (n2, _) = info.faces[1];
            let dot = n1.dot(n2).clamp(-1.0, 1.0);
            if dot > cos_thresh {
                continue;
            }
            beveled_count += 1;
            let Some(m) = (n1 + n2).try_normalize() else { continue };
            let cos_half = m.dot(n1).clamp(0.05, 0.9999);
            let sin_half = (1.0 - cos_half * cos_half).max(0.0).sqrt().max(1e-4);
            if segments == 1 {
                let depth = (width * 0.5) * sin_half / cos_half;
                let off = m.dot(info.a) - depth;
                let key = [m.x, m.y, m.z, off].map(|v| (v * 1e5).round() as i64);
                if seen.insert(key) {
                    cut_planes.push((m, off));
                }
            } else {
                // Multi-segment circular fillet tangent to both adjacent planes.
                let radius = width / (2.0 * sin_half);
                let center_dist = radius / cos_half;
                for s in 0..segments {
                    let t = (s as f64 + 0.5) / f64::from(segments);
                    let dir = (n1 * (1.0 - t) + n2 * t).normalize();
                    let off = dir.dot(info.a) - center_dist * m.dot(dir) + radius;
                    let key = [dir.x, dir.y, dir.z, off].map(|v| (v * 1e5).round() as i64);
                    if seen.insert(key) {
                        cut_planes.push((dir, off));
                    }
                }
            }
        }
        for (dir, off) in cut_planes {
            result_solid = result_solid.trim_by_plane((-dir).to_array(), -off);
        }
    } else {
        // Non-convex solid: build prism wedge cutters for sharp convex exterior edges.
        let mut wedges: Vec<Manifold> = Vec::new();
        for info in edge_map.values() {
            if info.faces.len() < 2 {
                continue;
            }
            let (n1, c1) = info.faces[0];
            let (n2, c2) = info.faces[1];
            let dot = n1.dot(n2).clamp(-1.0, 1.0);
            if dot > cos_thresh {
                continue;
            }
            let mid = (info.a + info.b) * 0.5;
            // Only bevel convex exterior edges (other face centroid lies behind face 1's plane).
            if (c2 - mid).dot(n1) >= -1e-9 && (c1 - mid).dot(n2) >= -1e-9 {
                continue;
            }
            let Some(edge_dir) = (info.b - info.a).try_normalize() else { continue };
            let Some(m) = (n1 + n2).try_normalize() else { continue };
            let cos_half = m.dot(n1).clamp(0.05, 0.9999);
            let sin_half = (1.0 - cos_half * cos_half).max(0.0).sqrt().max(1e-4);
            let depth = (width * 0.5) * sin_half / cos_half;
            let tang = m.cross(edge_dir).normalize_or_zero();
            if tang.length_squared() < 1e-6 {
                continue;
            }
            let half_w = width * 0.5 + width * 0.05;
            let ext = edge_dir * (width * 0.25);
            let pa = info.a - ext;
            let pb = info.b + ext;
            let pts: Vec<[f64; 3]> = [pa, pb]
                .iter()
                .flat_map(|&p| {
                    [
                        p + m * (width * 0.4),
                        p - m * depth + tang * half_w,
                        p - m * depth - tang * half_w,
                    ]
                })
                .map(|v| v.to_array())
                .collect();
            let wedge = Manifold::hull_pts(&pts);
            if !wedge.is_empty() {
                wedges.push(wedge);
                beveled_count += 1;
            }
            if wedges.len() >= 256 {
                break;
            }
        }
        if !wedges.is_empty() {
            let cutter = Manifold::batch_union(&wedges);
            result_solid = result_solid.difference(&cutter);
        }
    }

    if result_solid.is_empty() || result_solid.volume() <= vol_before * NEGLIGIBLE {
        return Err(format!("bevel width {width} is too large for '{}'", part.name));
    }

    let out = from_manifold(&result_solid, part.name.clone())?.with_meta_from(part);
    let stats = serde_json::json!({
        "part": out.name,
        "beveled_edges": beveled_count,
        "width": width,
        "segments": segments,
        "angle_deg": angle_deg,
        "convex_mode": convex,
        "volume_before": vol_before,
        "volume_after": result_solid.volume(),
        "vertices_before": part.vert_count(),
        "vertices_after": out.vert_count(),
        "faces_before": part.face_count(),
        "faces_after": out.face_count(),
        "watertight": is_watertight(&out),
    });
    Ok((out, stats))
}

/// Real polygon reduction via `Manifold::simplify` with adaptive tolerance search toward `ratio`.
pub fn decimate_mesh(
    part: &Part,
    ratio: f64,
    tolerance: Option<f64>,
) -> Result<(Part, serde_json::Value), String> {
    if !(ratio.is_finite() && ratio > 0.0 && ratio <= 1.0) {
        return Err(format!("decimate ratio must be in (0, 1], got {ratio:?}"));
    }
    if let Some(t) = tolerance {
        if !(t.is_finite() && t > 0.0) {
            return Err(format!("decimate tolerance must be positive finite, got {t:?}"));
        }
    }
    let solid = to_manifold(part)?;
    let faces_before = part.face_count();
    let verts_before = part.vert_count();
    let (lo, hi) = part.bounds();
    let diag = (hi - lo).length().max(1e-6);

    let (chosen, used_tol) = if let Some(tol) = tolerance {
        let s = solid.simplify(tol);
        if s.is_empty() {
            return Err(format!("simplify tolerance {tol} removed all geometry from '{}'", part.name));
        }
        (s, tol)
    } else {
        let target_faces = ((faces_before as f64) * ratio).round().max(4.0) as usize;
        let mut lo_t = diag * 1e-6;
        let mut hi_t = diag * 0.25;
        let mut best = solid.simplify(lo_t);
        let mut best_tol = lo_t;
        let mut best_diff = best.num_tri().abs_diff(target_faces);
        for _ in 0..16 {
            let mid = (lo_t * hi_t).sqrt();
            let cand = solid.simplify(mid);
            if cand.is_empty() || cand.num_tri() < 4 {
                hi_t = mid;
                continue;
            }
            let nf = cand.num_tri();
            let diff = nf.abs_diff(target_faces);
            if diff < best_diff {
                best = cand;
                best_tol = mid;
                best_diff = diff;
            }
            if nf <= target_faces {
                hi_t = mid;
            } else {
                lo_t = mid;
            }
            if diff <= (target_faces / 20).max(2) {
                break;
            }
        }
        (best, best_tol)
    };

    let out = from_manifold(&chosen, part.name.clone())?.with_meta_from(part);
    let stats = serde_json::json!({
        "part": out.name,
        "ratio_requested": ratio,
        "tolerance_used": used_tol,
        "vertices_before": verts_before,
        "vertices_after": out.vert_count(),
        "faces_before": faces_before,
        "faces_after": out.face_count(),
        "actual_ratio": (out.face_count() as f64 / faces_before.max(1) as f64 * 10000.0).round() / 10000.0,
        "watertight": is_watertight(&out),
    });
    Ok((out, stats))
}

fn hash3(ix: i32, iy: i32, iz: i32, seed: u64) -> f64 {
    let mut h = (ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (iz as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ seed.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h as f64 / u64::MAX as f64) * 2.0 - 1.0
}

fn value_noise3(p: DVec3, seed: u64) -> f64 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (DVec3::splat(3.0) - 2.0 * f);
    let (ix, iy, iz) = (i.x as i32, i.y as i32, i.z as i32);
    let (ix1, iy1, iz1) = (ix.wrapping_add(1), iy.wrapping_add(1), iz.wrapping_add(1));
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let n000 = hash3(ix, iy, iz, seed);
    let n100 = hash3(ix1, iy, iz, seed);
    let n010 = hash3(ix, iy1, iz, seed);
    let n110 = hash3(ix1, iy1, iz, seed);
    let n001 = hash3(ix, iy, iz1, seed);
    let n101 = hash3(ix1, iy, iz1, seed);
    let n011 = hash3(ix, iy1, iz1, seed);
    let n111 = hash3(ix1, iy1, iz1, seed);
    let nx00 = lerp(n000, n100, u.x);
    let nx10 = lerp(n010, n110, u.x);
    let nx01 = lerp(n001, n101, u.x);
    let nx11 = lerp(n011, n111, u.x);
    let nxy0 = lerp(nx00, nx10, u.y);
    let nxy1 = lerp(nx01, nx11, u.y);
    lerp(nxy0, nxy1, u.z)
}

fn fbm3(p: DVec3, octaves: u32, seed: u64) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        sum += amp * value_noise3(p * freq, seed.wrapping_add(u64::from(o) * 1013));
        norm += amp;
        amp *= 0.5;
        freq *= 2.02;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

fn parse_axis(s: &str) -> Result<usize, String> {
    match s.to_ascii_lowercase().as_str() {
        "x" => Ok(0),
        "y" => Ok(1),
        "z" => Ok(2),
        other => Err(format!("axis must be 'x', 'y', or 'z', got '{other}'")),
    }
}

/// Refines coarse meshes via `refine_to_length` and warps vertices for `"bend"`, `"twist"`, `"taper"`, or `"displace_noise"`.
pub fn deform_part(
    part: &Part,
    mode: &str,
    params: &serde_json::Value,
) -> Result<(Part, serde_json::Value), String> {
    let obj = params.as_object().ok_or("params_json must be a JSON object")?;
    let m_low = mode.to_ascii_lowercase();
    let (lo, hi) = part.bounds();
    let span = hi - lo;
    let diag = span.length().max(1e-6);
    let center = (lo + hi) * 0.5;

    let mut solid = to_manifold(part)?;
    let default_edge = (diag / 14.0).max(1e-4);
    let refine_len = obj
        .get("refine_length")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default_edge)
        .max(diag / 28.0);
    if solid.num_tri() < 4000 {
        let refined = solid.refine_to_length(refine_len);
        if !refined.is_empty() && refined.num_tri() <= 120_000 {
            solid = refined;
        }
    }

    let axis = match obj.get("axis").and_then(|v| v.as_str()) {
        Some(a) => parse_axis(a)?,
        None => 2,
    };
    let (u_ax, v_ax) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let s_lo = lo[axis];
    let s_span = span[axis].max(1e-6);
    let s_mid = center[axis];

    let deformed = match m_low.as_str() {
        "bend" => {
            let angle_deg = obj.get("angle_deg").and_then(|v| v.as_f64()).unwrap_or(45.0);
            if !(angle_deg.is_finite() && angle_deg.abs() <= 360.0) {
                return Err(format!("bend angle_deg must be in -360..=360, got {angle_deg:?}"));
            }
            if angle_deg.abs() < 1e-6 {
                solid
            } else {
                let bend_dir = match obj.get("bend_axis").and_then(|v| v.as_str()) {
                    Some(b) => parse_axis(b)?,
                    None => u_ax,
                };
                if bend_dir == axis {
                    return Err("bend_axis must differ from axis".to_string());
                }
                let angle_rad = angle_deg.to_radians();
                let radius = s_span / angle_rad;
                solid.warp(|x, y, z| {
                    let mut p = [x, y, z];
                    let rel = p[axis] - s_mid;
                    let theta = rel / radius;
                    let radial = p[bend_dir] - center[bend_dir];
                    let r_eff = radius - radial;
                    p[axis] = s_mid + r_eff * theta.sin();
                    p[bend_dir] = center[bend_dir] + radius - r_eff * theta.cos();
                    p
                })
            }
        }
        "twist" => {
            let angle_deg = obj.get("angle_deg").and_then(|v| v.as_f64()).unwrap_or(90.0);
            if !(angle_deg.is_finite() && angle_deg.abs() <= 1440.0) {
                return Err(format!("twist angle_deg must be in -1440..=1440, got {angle_deg:?}"));
            }
            let angle_rad = angle_deg.to_radians();
            solid.warp(|x, y, z| {
                let mut p = [x, y, z];
                let t = ((p[axis] - s_lo) / s_span).clamp(0.0, 1.0) - 0.5;
                let theta = t * angle_rad;
                let (sn, cs) = theta.sin_cos();
                let du = p[u_ax] - center[u_ax];
                let dv = p[v_ax] - center[v_ax];
                p[u_ax] = center[u_ax] + du * cs - dv * sn;
                p[v_ax] = center[v_ax] + du * sn + dv * cs;
                p
            })
        }
        "taper" => {
            let factor = obj.get("factor").and_then(|v| v.as_f64()).unwrap_or(0.5);
            let start_scale = obj.get("start_scale").and_then(|v| v.as_f64()).unwrap_or(1.0);
            let end_scale = obj.get("end_scale").and_then(|v| v.as_f64()).unwrap_or(factor);
            if !(start_scale.is_finite() && start_scale > 0.0 && end_scale.is_finite() && end_scale > 0.0) {
                return Err("taper scales must be positive finite numbers".to_string());
            }
            solid.warp(|x, y, z| {
                let mut p = [x, y, z];
                let t = ((p[axis] - s_lo) / s_span).clamp(0.0, 1.0);
                let sc = start_scale + (end_scale - start_scale) * t;
                p[u_ax] = center[u_ax] + (p[u_ax] - center[u_ax]) * sc;
                p[v_ax] = center[v_ax] + (p[v_ax] - center[v_ax]) * sc;
                p
            })
        }
        "displace_noise" => {
            let amplitude = obj
                .get("amplitude")
                .and_then(|v| v.as_f64())
                .unwrap_or(diag * 0.04);
            let scale = obj.get("scale").and_then(|v| v.as_f64()).unwrap_or(2.0);
            let octaves = obj
                .get("octaves")
                .and_then(|v| v.as_u64())
                .unwrap_or(3)
                .clamp(1, 6) as u32;
            let seed = obj.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
            if !(amplitude.is_finite() && scale.is_finite() && scale > 0.0) {
                return Err("displace_noise amplitude must be finite and scale > 0".to_string());
            }
            let refined_part = from_manifold(&solid, part.name.clone())?;
            let normals = compute_vertex_normals(&refined_part);
            let mut m = refined_part;
            let freq = scale / diag;
            {
                let data = m.mesh_mut();
                for (p, n) in data.positions.iter_mut().zip(normals.iter()) {
                    let nv = fbm3(*p * freq * 3.0, octaves, seed);
                    *p += *n * (nv * amplitude);
                }
            }
            let out = m.with_meta_from(part);
            let stats = serde_json::json!({
                "part": out.name,
                "mode": m_low,
                "amplitude": amplitude,
                "scale": scale,
                "octaves": octaves,
                "seed": seed,
                "vertices": out.vert_count(),
                "faces": out.face_count(),
                "watertight": is_watertight(&out),
            });
            return Ok((out, stats));
        }
        other => {
            return Err(format!(
                "unknown deform mode '{other}'; available: bend, twist, taper, displace_noise"
            ));
        }
    };

    let out = from_manifold(&deformed, part.name.clone())?.with_meta_from(part);
    let stats = serde_json::json!({
        "part": out.name,
        "mode": m_low,
        "vertices": out.vert_count(),
        "faces": out.face_count(),
        "watertight": is_watertight(&out),
    });
    Ok((out, stats))
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Real 3D Voronoi cell fracture via `Manifold::trim_by_plane` across bisector planes.
pub fn fracture_voronoi(
    part: &Part,
    chunks: usize,
    seed: u64,
    gap: f64,
) -> Result<Vec<Part>, String> {
    if !(2..=128).contains(&chunks) {
        return Err(format!("fracture chunks must be 2..=128, got {chunks}"));
    }
    if !(gap.is_finite() && gap >= 0.0) {
        return Err(format!("fracture gap must be finite and >= 0, got {gap:?}"));
    }
    let solid = to_manifold(part)?;
    let total_vol = solid.volume();
    let (lo, hi) = part.bounds();
    let span = hi - lo;
    let mut rng = SplitMix64(seed);

    let mut sites = Vec::with_capacity(chunks);
    let mut attempts = 0usize;
    while sites.len() < chunks && attempts < chunks * 40 {
        attempts += 1;
        let cand = DVec3::new(
            lo.x + span.x * rng.next_f64(),
            lo.y + span.y * rng.next_f64(),
            lo.z + span.z * rng.next_f64(),
        );
        if attempts < chunks * 25 && solid.winding_number(cand.to_array()) == 0 {
            continue;
        }
        sites.push(cand);
    }
    while sites.len() < chunks {
        sites.push(DVec3::new(
            lo.x + span.x * rng.next_f64(),
            lo.y + span.y * rng.next_f64(),
            lo.z + span.z * rng.next_f64(),
        ));
    }

    let mut out = Vec::new();
    for (i, &si) in sites.iter().enumerate() {
        let mut cell = solid.clone();
        for (j, &sj) in sites.iter().enumerate() {
            if i == j {
                continue;
            }
            let delta = sj - si;
            let len = delta.length();
            if len <= 1e-12 {
                continue;
            }
            // Keep half-space closer to si: (-n) · x >= -n · mid + gap/2.
            let n = delta / len;
            let mid = (si + sj) * 0.5;
            let d = n.dot(mid) - gap * 0.5;
            cell = cell.trim_by_plane((-n).to_array(), -d);
            if cell.is_empty() {
                break;
            }
        }
        if cell.is_empty() || cell.volume() <= total_vol * 1e-6 {
            continue;
        }
        let chunk_name = format!("{}_chunk_{}", part.name, out.len());
        let mut p = from_manifold(&cell, chunk_name)?.with_meta_from(part);
        if !p.tags.iter().any(|t| t == "fracture_chunk") {
            p.tags.push("fracture_chunk".to_string());
        }
        out.push(p);
    }

    if out.is_empty() {
        return Err(format!("fracture_voronoi produced no non-empty chunks for '{}'", part.name));
    }
    Ok(out)
}

/// Real SDF voxel-grid watertight remesh via `Manifold::from_sdf_seq` using `PartBvh` + `winding_number`.
pub fn remesh_voxel(
    part: &Part,
    voxel_size: Option<f64>,
    resolution: u32,
) -> Result<(Part, serde_json::Value), String> {
    if !(6..=96).contains(&resolution) {
        return Err(format!("remesh resolution must be 6..=96, got {resolution}"));
    }
    let (lo, hi) = part.bounds();
    let span = hi - lo;
    let max_dim = span.max_element().max(1e-6);
    let edge_len = match voxel_size {
        Some(v) => {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("voxel_size must be positive finite, got {v:?}"));
            }
            v.max(max_dim / 96.0)
        }
        None => max_dim / f64::from(resolution),
    };
    let bvh = PartBvh::build(part)
        .ok_or_else(|| format!("part '{}' has no valid triangles to remesh", part.name))?;
    let maybe_solid = to_manifold(part).ok();
    let pad = edge_len * 2.0;
    let bounds = ((lo - DVec3::splat(pad)).to_array(), (hi + DVec3::splat(pad)).to_array());
    let vol_before = mass(part).0;

    // `manifold3d::Manifold::from_sdf*` expects negative inside, positive outside.
    let sdf_solid = Manifold::from_sdf_seq(
        |x, y, z| {
            let p = DVec3::new(x, y, z);
            let (d2, _cp, _n) = bvh.closest_point(p);
            let d = d2.sqrt();
            let inside = if let Some(ref s) = maybe_solid {
                s.winding_number([x, y, z]) != 0
            } else {
                bvh.is_inside_ray_parity(p)
            };
            if inside { -d } else { d }
        },
        bounds,
        edge_len,
        0.0,
        edge_len * 0.1,
    );

    let out = from_manifold(&sdf_solid, part.name.clone())?.with_meta_from(part);
    let stats = serde_json::json!({
        "part": out.name,
        "voxel_size": edge_len,
        "resolution": resolution,
        "volume_before": vol_before,
        "volume_after": sdf_solid.volume(),
        "vertices_before": part.vert_count(),
        "vertices_after": out.vert_count(),
        "faces_before": part.face_count(),
        "faces_after": out.face_count(),
        "watertight": is_watertight(&out),
    });
    Ok((out, stats))
}

/// Real plane split via `Manifold::split_by_plane`.
pub fn slice_part_plane(
    part: &Part,
    normal: DVec3,
    offset: f64,
    name_pos: String,
    name_neg: String,
) -> Result<Vec<Part>, String> {
    bisect_mesh(part, normal, offset, true, false, false, name_pos, name_neg)
}

fn poly_signed_area(ring: &[[f64; 2]]) -> f64 {
    let mut s = 0.0;
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        s += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * s
}

/// Extrudes 2D polygon outlines with slices, twist, and top scale (centered on z = 0).
pub fn extrude_profile(
    name: String,
    outlines: &[Vec<[f64; 2]>],
    height: f64,
    slices: i32,
    twist_deg: f64,
    scale_top: (f64, f64),
) -> Result<Part, String> {
    if outlines.is_empty() || outlines.iter().all(|o| o.len() < 3) {
        return Err("extrude_profile requires at least one closed outline with >= 3 points".to_string());
    }
    if !(height.is_finite() && height > 0.0) {
        return Err(format!("extrude height must be positive finite, got {height:?}"));
    }
    if !(1..=512).contains(&slices) {
        return Err(format!("extrude slices must be 1..=512, got {slices}"));
    }
    if !twist_deg.is_finite() {
        return Err(format!("extrude twist_deg must be finite, got {twist_deg:?}"));
    }
    if !(scale_top.0.is_finite() && scale_top.0 >= 0.0 && scale_top.1.is_finite() && scale_top.1 >= 0.0) {
        return Err(format!("extrude scale_top must be finite non-negative, got {scale_top:?}"));
    }
    for &[x, y] in outlines.iter().flatten() {
        if !(x.is_finite() && y.is_finite()) {
            return Err("extrude outline contains non-finite coordinates".to_string());
        }
    }
    let mut normalized: Vec<Vec<[f64; 2]>> = outlines.to_vec();
    let total_area: f64 = normalized.iter().map(|r| poly_signed_area(r)).sum();
    if total_area < 0.0 {
        for r in &mut normalized {
            r.reverse();
        }
    }
    let cs = CrossSection::from_polygons(&normalized);
    if cs.is_empty() {
        return Err("extrude_profile produced an empty 2D cross-section".to_string());
    }
    let solid = Manifold::extrude_with_options(&cs, height, slices, twist_deg, scale_top.0, scale_top.1);
    from_manifold(&solid.translate(0.0, 0.0, -height * 0.5), name)
}

/// Revolves a 2D `(radius, z)` profile around the NullMesh `+Z` axis.
/// Despite `manifold3d`'s docstring mentioning Y, `Manifold::revolve` revolves around `+Z` directly.
pub fn revolve_profile(
    name: String,
    profile: &[[f64; 2]],
    angle_deg: f64,
    segments: u32,
) -> Result<Part, String> {
    if profile.len() < 3 {
        return Err(format!("revolve_profile needs >= 3 points, got {}", profile.len()));
    }
    if !(angle_deg.is_finite() && angle_deg.abs() > 1e-6 && angle_deg.abs() <= 360.0) {
        return Err(format!("revolve angle_deg must be non-zero in -360..=360, got {angle_deg:?}"));
    }
    if !(3..=512).contains(&segments) {
        return Err(format!("revolve segments must be 3..=512, got {segments}"));
    }
    if profile.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return Err("revolve profile contains non-finite coordinates".to_string());
    }
    if !profile.iter().any(|p| p[0] > 0.0) {
        return Err("revolve profile must have at least one point with radius (x) > 0".to_string());
    }
    let mut ring = profile.to_vec();
    if poly_signed_area(&ring) < 0.0 {
        ring.reverse();
    }
    let cs = CrossSection::from_simple_polygon(&ring);
    if cs.is_empty() {
        return Err("revolve_profile cross-section is empty".to_string());
    }
    let solid = Manifold::revolve(&cs, segments as i32, angle_deg);
    from_manifold(&solid, name)
}

/// Offsets 2D polygon contours using `manifold3d::CrossSection::offset`.
pub fn offset_profile(
    outlines: &[Vec<[f64; 2]>],
    delta: f64,
    join_type: &str,
    miter_limit: f64,
    segments: u32,
) -> Result<Vec<Vec<[f64; 2]>>, String> {
    use manifold3d::JoinType;

    if outlines.is_empty() || outlines.iter().all(|o| o.len() < 3) {
        return Err("offset_profile requires at least one closed outline with >= 3 points".to_string());
    }
    for ring in outlines {
        for &[x, y] in ring {
            if !(x.is_finite() && y.is_finite()) {
                return Err("offset_profile outline contains non-finite coordinates".to_string());
            }
        }
    }
    if !delta.is_finite() {
        return Err(format!("offset delta must be finite, got {delta:?}"));
    }
    if !(miter_limit.is_finite() && miter_limit > 0.0) {
        return Err(format!("miter_limit must be positive finite, got {miter_limit:?}"));
    }
    if !(1..=256).contains(&segments) {
        return Err(format!("offset segments must be 1..=256, got {segments}"));
    }
    let jt = match join_type.to_ascii_lowercase().as_str() {
        "round" => JoinType::Round,
        "square" => JoinType::Square,
        "miter" => JoinType::Miter,
        "bevel" => JoinType::Bevel,
        other => {
            return Err(format!(
                "unknown join_type '{other}'; available: round, square, miter, bevel"
            ));
        }
    };
    let mut normalized: Vec<Vec<[f64; 2]>> = outlines.to_vec();
    let total_area: f64 = normalized.iter().map(|r| poly_signed_area(r)).sum();
    if total_area < 0.0 {
        for r in &mut normalized {
            r.reverse();
        }
    }
    let cs = CrossSection::from_polygons(&normalized);
    if cs.is_empty() {
        return Err("offset_profile input contour is empty".to_string());
    }
    let out = cs.offset(delta, jt, miter_limit, segments as i32);
    let polys = out.to_polygons();
    if polys.is_empty() {
        return Err(format!("offset_profile(delta={delta}) collapsed contour to empty"));
    }
    Ok(polys)
}

#[derive(Clone, Copy)]
struct ClipVert {
    pos: DVec3,
    uv: [f32; 2],
    vc: [f32; 3],
    ao: f32,
    wear: f32,
}

fn lerp_clip_vert(a: ClipVert, b: ClipVert, t: f64) -> ClipVert {
    let tf = t as f32;
    ClipVert {
        pos: a.pos.lerp(b.pos, t),
        uv: [a.uv[0] + (b.uv[0] - a.uv[0]) * tf, a.uv[1] + (b.uv[1] - a.uv[1]) * tf],
        vc: [
            a.vc[0] + (b.vc[0] - a.vc[0]) * tf,
            a.vc[1] + (b.vc[1] - a.vc[1]) * tf,
            a.vc[2] + (b.vc[2] - a.vc[2]) * tf,
        ],
        ao: a.ao + (b.ao - a.ao) * tf,
        wear: a.wear + (b.wear - a.wear) * tf,
    }
}

fn clip_part_open_halfspace(part: &Part, normal: DVec3, offset: f64, keep_positive: bool, name: String) -> Option<Part> {
    let m = &part.mesh;
    let has_uv = m.uvs.len() == part.vert_count() && !m.uvs.is_empty();
    let has_vc = m.vertex_colors.len() == part.vert_count() && !m.vertex_colors.is_empty();
    let has_ao = m.vertex_ao.len() == part.vert_count() && !m.vertex_ao.is_empty();
    let has_wear = m.edge_wear.len() == part.vert_count() && !m.edge_wear.is_empty();
    let has_fm = m.face_materials.len() == part.face_count() && !m.face_materials.is_empty();
    let sign = if keep_positive { 1.0 } else { -1.0 };

    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut uvs = Vec::new();
    let mut vcols = Vec::new();
    let mut vao = Vec::new();
    let mut vwear = Vec::new();
    let mut fm = Vec::new();
    let mut vert_map: HashMap<[i64; 3], u32> = HashMap::new();

    let mut push_vert = |cv: ClipVert| -> u32 {
        let key = [
            (cv.pos.x * 1e7).round() as i64,
            (cv.pos.y * 1e7).round() as i64,
            (cv.pos.z * 1e7).round() as i64,
        ];
        if !has_uv && !has_vc && !has_ao && !has_wear {
            if let Some(&id) = vert_map.get(&key) {
                return id;
            }
        }
        let id = positions.len() as u32;
        positions.push(cv.pos);
        if has_uv { uvs.push(cv.uv); }
        if has_vc { vcols.push(cv.vc); }
        if has_ao { vao.push(cv.ao); }
        if has_wear { vwear.push(cv.wear); }
        if !has_uv && !has_vc && !has_ao && !has_wear {
            vert_map.insert(key, id);
        }
        id
    };

    for (fi, f) in m.faces.iter().enumerate() {
        let input: [ClipVert; 3] = [0, 1, 2].map(|k| {
            let vi = f[k] as usize;
            ClipVert {
                pos: part.pos(f[k]),
                uv: if has_uv { m.uvs[vi] } else { [0.0, 0.0] },
                vc: if has_vc { m.vertex_colors[vi] } else { [0.0; 3] },
                ao: if has_ao { m.vertex_ao[vi] } else { 1.0 },
                wear: if has_wear { m.edge_wear[vi] } else { 0.0 },
            }
        });
        let mut poly: Vec<ClipVert> = Vec::with_capacity(4);
        for e in 0..3 {
            let a = input[e];
            let b = input[(e + 1) % 3];
            let da = (normal.dot(a.pos) - offset) * sign;
            let db = (normal.dot(b.pos) - offset) * sign;
            let in_a = da >= -1e-9;
            let in_b = db >= -1e-9;
            if in_a {
                poly.push(a);
            }
            if in_a != in_b {
                let denom = da - db;
                if denom.abs() > 1e-15 {
                    let t = (da / denom).clamp(0.0, 1.0);
                    poly.push(lerp_clip_vert(a, b, t));
                }
            }
        }
        if poly.len() >= 3 {
            let slot = if has_fm { m.face_materials[fi] } else { 0 };
            for k in 1..(poly.len() - 1) {
                let a = push_vert(poly[0]);
                let b = push_vert(poly[k]);
                let c = push_vert(poly[k + 1]);
                if a != b && b != c && c != a {
                    faces.push([a, b, c]);
                    if has_fm { fm.push(slot); }
                }
            }
        }
    }

    if faces.is_empty() {
        return None;
    }
    let mut out = Part::from_mesh_data(
        name,
        crate::mesh::MeshData {
            positions,
            faces,
            uvs,
            vertex_colors: vcols,
            vertex_ao: vao,
            edge_wear: vwear,
            face_materials: fm,
        },
        part.material.clone(),
    )
    .with_meta_from(part);
    out.material_slots = part.material_slots.clone();
    Some(out)
}

/// Slices a part along plane `normal · x = offset` with optional Manifold capping (`cap=true`)
/// or open triangle-plane clipping (`cap=false`), plus `clear_inner` / `clear_outer`.
#[allow(clippy::too_many_arguments)]
pub fn bisect_mesh(
    part: &Part,
    normal: DVec3,
    offset: f64,
    cap: bool,
    clear_inner: bool,
    clear_outer: bool,
    name_pos: String,
    name_neg: String,
) -> Result<Vec<Part>, String> {
    let Some(n) = normal.try_normalize() else {
        return Err("bisect normal cannot be zero".to_string());
    };
    if !offset.is_finite() {
        return Err(format!("bisect offset must be finite, got {offset:?}"));
    }
    if clear_inner && clear_outer {
        return Err("cannot set both clear_inner=true and clear_outer=true".to_string());
    }
    let mut out = Vec::new();
    if cap {
        let solid = to_manifold(part)?;
        let total_vol = solid.volume();
        let (pos, neg) = solid.split_by_plane(n.to_array(), offset);
        if !clear_outer && !pos.is_empty() && pos.volume() > total_vol * NEGLIGIBLE {
            out.push(from_manifold(&pos, name_pos)?.with_meta_from(part));
        }
        if !clear_inner && !neg.is_empty() && neg.volume() > total_vol * NEGLIGIBLE {
            out.push(from_manifold(&neg, name_neg)?.with_meta_from(part));
        }
    } else {
        if !clear_outer {
            if let Some(p) = clip_part_open_halfspace(part, n, offset, true, name_pos) {
                out.push(p);
            }
        }
        if !clear_inner {
            if let Some(p) = clip_part_open_halfspace(part, n, offset, false, name_neg) {
                out.push(p);
            }
        }
    }
    if out.is_empty() {
        return Err(format!("bisect_mesh produced no non-empty geometry for '{}'", part.name));
    }
    Ok(out)
}

/// Rich mass/topology report for a single part.
pub fn part_mass_info(part: &Part) -> serde_json::Value {
    let (vol, centroid) = mass(part);
    let area = surface_area(part);
    let (open_edges, bodies, cavities, genus) = part_topology_details(part);
    let (lo, hi) = part.bounds();
    serde_json::json!({
        "name": part.name,
        "volume": vol,
        "surface_area": area,
        "centroid": centroid.to_array(),
        "genus": genus,
        "shells": bodies,
        "cavities": cavities,
        "open_edges": open_edges,
        "watertight": is_watertight(part),
        "vertex_count": part.vert_count(),
        "face_count": part.face_count(),
        "bounds": {
            "min": lo.to_array(),
            "max": hi.to_array(),
            "size": (hi - lo).to_array(),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::cuboid;

    #[test]
    fn bevel_edges_convex_and_multisegment_reduces_volume_and_is_watertight() {
        let b = cuboid("b".into(), 2.0, 2.0, 2.0);
        let (bev, stats) = bevel_edges(&b, 0.2, 1, 30.0).unwrap();
        assert!(is_watertight(&bev));
        assert!(stats["beveled_edges"].as_u64().unwrap() == 12);
        assert!(mass(&bev).0 < mass(&b).0);
        let (bev2, _) = bevel_edges(&b, 0.2, 3, 30.0).unwrap();
        assert!(is_watertight(&bev2));
        assert!(bev2.face_count() > bev.face_count());
    }

    #[test]
    fn decimate_mesh_simplifies_sphere() {
        let s = sphere("sp".into(), 1.0, 32).unwrap();
        let (dec, stats) = decimate_mesh(&s, 0.35, None).unwrap();
        assert!(is_watertight(&dec));
        assert!(dec.face_count() < s.face_count());
        assert!(stats["actual_ratio"].as_f64().unwrap() < 0.8);
    }

    #[test]
    fn deform_part_all_four_modes_modify_geometry() {
        let b = cuboid("col".into(), 0.5, 0.5, 2.0);
        let orig_bounds = b.bounds();

        let (bent, _) = deform_part(&b, "bend", &serde_json::json!({"angle_deg": 60.0, "axis": "z"})).unwrap();
        assert!(bent.bounds().1.x > orig_bounds.1.x + 0.05 || bent.bounds().0.x < orig_bounds.0.x - 0.05);

        let (tw, _) = deform_part(&b, "twist", &serde_json::json!({"angle_deg": 90.0, "axis": "z"})).unwrap();
        assert!(tw.face_count() > b.face_count());

        let (tap, _) = deform_part(&b, "taper", &serde_json::json!({"factor": 0.4, "axis": "z"})).unwrap();
        assert!(is_watertight(&tap));
        assert!(mass(&tap).0 < mass(&b).0);

        let (noisy, _) = deform_part(&b, "displace_noise", &serde_json::json!({"amplitude": 0.05, "scale": 2.0, "seed": 7})).unwrap();
        assert_ne!(noisy.bounds().0, orig_bounds.0);
    }

    #[test]
    fn fracture_voronoi_splits_into_watertight_chunks() {
        let b = cuboid("wall".into(), 2.0, 2.0, 2.0);
        let chunks = fracture_voronoi(&b, 6, 42, 0.0).unwrap();
        assert!(chunks.len() >= 3);
        let total: f64 = chunks.iter().map(|c| mass(c).0).sum();
        assert!((total - 8.0).abs() < 0.05, "sum={total}");
        assert!(chunks.iter().all(is_watertight));
    }

    #[test]
    fn remesh_voxel_and_slice_plane_produce_watertight_solids() {
        let b = cuboid("blk".into(), 2.0, 2.0, 2.0);
        let (rem, _) = remesh_voxel(&b, None, 16).unwrap();
        assert!(is_watertight(&rem));
        let v = mass(&rem).0;
        assert!(v > 5.0 && v < 10.0, "remesh volume={v}");

        let halves = slice_part_plane(&b, DVec3::Z, 0.25, "top".into(), "bot".into()).unwrap();
        assert_eq!(halves.len(), 2);
        let sum: f64 = halves.iter().map(|h| mass(h).0).sum();
        assert!((sum - 8.0).abs() < 1e-4);
    }

    #[test]
    fn to_manifold_welds_uv_split_box() {
        let mut b = cuboid("uvbox".into(), 2.0, 2.0, 2.0);
        crate::mesh::auto_uv_unwrap(&mut b, "box", 1.0).unwrap();
        assert_eq!(b.vert_count(), 36);
        assert!(is_watertight(&b));
        let (dec, _) = decimate_mesh(&b, 0.8, None).unwrap();
        assert!(is_watertight(&dec));
        assert!((mass(&dec).0 - 8.0).abs() < 1e-3);
    }

    #[test]
    fn extrude_revolve_offset_and_bisect_profile_ops() {
        let sq = vec![vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]];
        let ext = extrude_profile("tw".into(), &sq, 3.0, 8, 90.0, (0.5, 0.5)).unwrap();
        assert!(is_watertight(&ext));
        let (elo, ehi) = ext.bounds();
        assert!((ehi.z - elo.z - 3.0).abs() < 1e-4);

        let prof = vec![[1.0, -0.5], [2.0, -0.5], [2.0, 0.5], [1.0, 0.5]];
        let ring = revolve_profile("ring".into(), &prof, 360.0, 32).unwrap();
        assert!(is_watertight(&ring));
        let expected_vol = std::f64::consts::PI * (4.0 - 1.0) * 1.0;
        assert!((mass(&ring).0 - expected_vol).abs() < 0.25, "vol={}", mass(&ring).0);
        let (rlo, rhi) = ring.bounds();
        assert!((rhi.z - rlo.z - 1.0).abs() < 1e-4, "Z-up bounds={rlo:?}..{rhi:?}");

        let off = offset_profile(&sq, 0.5, "miter", 4.0, 8).unwrap();
        assert_eq!(off.len(), 1);
        let max_x = off[0].iter().map(|p| p[0].abs()).fold(0.0f64, f64::max);
        assert!((max_x - 1.5).abs() < 1e-4, "max_x={max_x}");

        let b = cuboid("b".into(), 2.0, 2.0, 2.0);
        let capped = bisect_mesh(&b, DVec3::Z, 0.0, true, true, false, "top".into(), "bot".into()).unwrap();
        assert_eq!(capped.len(), 1);
        assert_eq!(capped[0].name, "top");
        assert!(is_watertight(&capped[0]));
        assert!((mass(&capped[0]).0 - 4.0).abs() < 1e-3);

        let open = bisect_mesh(&b, DVec3::Z, 0.0, false, true, false, "top_open".into(), "bot_open".into()).unwrap();
        assert_eq!(open.len(), 1);
        assert!(!is_watertight(&open[0]));
        assert!((open[0].bounds().0.z - 0.0).abs() < 1e-6);
    }
}
