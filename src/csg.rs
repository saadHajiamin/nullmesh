//! Everything that goes through the Manifold kernel: solids, booleans and shells.

use crate::lookdev::Material;
use crate::mesh::Part;
use glam::DVec3;
use manifold3d::{CrossSection, Manifold};
use std::collections::HashSet;
use std::f64::consts::{FRAC_PI_2, TAU};

/// Volumes below this fraction of a part count as nothing.
const NEGLIGIBLE: f64 = 1e-9;

pub fn to_manifold(part: &Part) -> Result<Manifold, String> {
    let verts: Vec<f64> = part.positions.iter().flat_map(|p| p.to_array()).collect();
    let tris: Vec<u64> = part.faces.iter().flatten().map(|&i| u64::from(i)).collect();
    Manifold::from_mesh_f64(&verts, 3, &tris)
        .map_err(|e| format!("part '{}' is not a valid solid: {e}", part.name))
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
    Ok(Part { name, positions, faces, material: Material::default() })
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
    let mut points = Vec::with_capacity(ball.positions.len() * 8);
    for i in 0..8u32 {
        let sign = |bit: u32| if i & bit != 0 { 1.0 } else { -1.0 };
        let corner = inner * DVec3::new(sign(1), sign(2), sign(4));
        points.extend(ball.positions.iter().map(|&p| p + corner));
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
    let (lo, hi) = crate::mesh::bounds(parts.iter().flat_map(|p| p.positions.iter().copied()));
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
        let mut merged = from_manifold(&Manifold::batch_union(&all), name.to_string())?;
        merged.material = parts[targets[0]].material.clone();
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
            let mut updated = from_manifold(&result, part.name.clone())?;
            updated.material = part.material.clone();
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
    for face in &part.faces {
        let [a, b, c] = part.corners(face);
        let Some(n) = (b - a).cross(c - a).try_normalize() else { continue };
        let d = n.dot(a);
        if seen.insert([n.x, n.y, n.z, d].map(|v| (v * 1e6).round() as i64)) {
            out.push((n, d));
        }
    }
    out
}

/// The convex solid bounded by n.x <= d, built in one pass from the dual hull: each
/// face of the hull of n / (d - n.center) is one corner. `None` if `center` is not
/// strictly inside.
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
    let mut corners = Vec::with_capacity(dual.faces.len());
    for face in &dual.faces {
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
///
/// Convex parts are exact: each face plane moves inward by `t`. Other parts use a
/// Minkowski erosion, which is slower and cannot have open faces.
pub fn shell(part: &Part, t: f64, open: &[DVec3]) -> Result<Part, String> {
    let name = &part.name;
    let solid = to_manifold(part)?;
    let volume = solid.volume();
    let convex = solid.hull().volume() - volume <= volume * 1e-6;
    let too_thick = || format!("wall {t} is too thick for '{name}'");

    let cavity = if convex {
        let planes = planes(part);
        if open.iter().any(|o| !planes.iter().any(|(n, _)| n.dot(*o) > 1.0 - 1e-6)) {
            return Err(format!("'{name}' has no flat face on that side to open"));
        }
        let inner: Vec<(DVec3, f64)> = planes.iter().map(|&(n, d)| (n, d - t)).collect();
        let mut cavity = match from_half_spaces(&inner, crate::mesh::mass(part).1) {
            Some(cavity) => cavity,
            // Lopsided or too thick: trim plane by plane, which needs no interior point.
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
        // Push the cavity's face on each open side out through the wall.
        for &side in open {
            let mut points = from_manifold(&cavity, name.clone())?.positions;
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
    let mut out = from_manifold(&solid.difference(&cavity), name.clone())?;
    out.material = part.material.clone();
    Ok(out)
}
