//! Indexed triangle meshes, primitives, transforms and analysis.
//! Lengths are in scene units, Z is up, faces wind counter-clockwise seen from outside.

use crate::csg;
use crate::lookdev::Material;
use glam::{DQuat, DVec3, EulerRot};
use serde::Serialize;
use std::collections::HashMap;
use std::f64::consts::TAU;

#[derive(Clone)]
pub struct Part {
    pub name: String,
    pub positions: Vec<DVec3>,
    pub faces: Vec<[u32; 3]>,
    pub material: Material,
}

impl Part {
    pub fn corners(&self, f: &[u32; 3]) -> [DVec3; 3] {
        f.map(|i| self.positions[i as usize])
    }

    pub fn bounds(&self) -> (DVec3, DVec3) {
        bounds(self.positions.iter().copied())
    }
}

pub fn bounds(points: impl Iterator<Item = DVec3>) -> (DVec3, DVec3) {
    points.fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}

/// Box centered on the origin: width (X), depth (Y), height (Z).
pub fn cuboid(name: String, w: f64, d: f64, h: f64) -> Part {
    let half = DVec3::new(w, d, h) * 0.5;
    let positions = (0..8)
        .map(|i| {
            let sign = |bit: u32| if i & bit != 0 { 1.0 } else { -1.0 };
            half * DVec3::new(sign(1), sign(2), sign(4))
        })
        .collect();
    let quads: [[u32; 4]; 6] = [
        [0, 2, 3, 1], // -Z
        [4, 5, 7, 6], // +Z
        [0, 1, 5, 4], // -Y
        [2, 6, 7, 3], // +Y
        [0, 4, 6, 2], // -X
        [1, 3, 7, 5], // +X
    ];
    let faces = quads
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
        .collect();
    Part { name, positions, faces, material: Material::default() }
}

/// Capped cylinder centered on the origin, axis along Z.
pub fn cylinder(name: String, r: f64, h: f64, segments: u32) -> Part {
    let n = segments;
    let mut positions = Vec::with_capacity(2 * n as usize + 2);
    for z in [-h * 0.5, h * 0.5] {
        for i in 0..n {
            let a = TAU * f64::from(i) / f64::from(n);
            positions.push(DVec3::new(r * a.cos(), r * a.sin(), z));
        }
    }
    positions.push(DVec3::new(0.0, 0.0, -h * 0.5));
    positions.push(DVec3::new(0.0, 0.0, h * 0.5));

    let mut faces = Vec::with_capacity(4 * n as usize);
    for i in 0..n {
        let j = (i + 1) % n;
        faces.push([i, j, n + j]);
        faces.push([i, n + j, n + i]);
        faces.push([2 * n, j, i]);
        faces.push([2 * n + 1, n + i, n + j]);
    }
    Part { name, positions, faces, material: Material::default() }
}

/// Closed watertight heightfield slab centered on XY = (0, 0) with perimeter skirt and bottom cap.
/// `heights` must have `(res_x + 1) * (res_y + 1)` row-major (`j * (res_x + 1) + i`) elevations strictly above `base_z`.
pub fn terrain_slab(
    name: String,
    width: f64,
    depth: f64,
    res_x: usize,
    res_y: usize,
    heights: &[f64],
    base_z: f64,
) -> Result<Part, String> {
    if res_x < 1 || res_y < 1 {
        return Err(format!("terrain resolution must be >= 1, got {res_x}x{res_y}"));
    }
    if !(width.is_finite() && width > 0.0 && depth.is_finite() && depth > 0.0) {
        return Err("terrain width and depth must be finite positive numbers".to_string());
    }
    if !base_z.is_finite() {
        return Err("terrain base_z must be finite".to_string());
    }
    let cols = res_x + 1;
    let rows = res_y + 1;
    let expected = cols * rows;
    if heights.len() != expected {
        return Err(format!(
            "terrain heights length {} does not match grid {cols}x{rows} ({expected})",
            heights.len()
        ));
    }
    for &h in heights {
        if !h.is_finite() {
            return Err("terrain heights must all be finite".to_string());
        }
        if h <= base_z {
            return Err(format!("terrain height {h} must be strictly above base_z {base_z}"));
        }
    }

    let x0 = -width * 0.5;
    let y0 = -depth * 0.5;
    let dx = width / res_x as f64;
    let dy = depth / res_y as f64;

    let mut positions = Vec::with_capacity(expected + 2 * (res_x + res_y) + 1);
    for j in 0..rows {
        let y = y0 + dy * j as f64;
        for i in 0..cols {
            let x = x0 + dx * i as f64;
            positions.push(DVec3::new(x, y, heights[j * cols + i]));
        }
    }

    let top_idx = |i: usize, j: usize| -> u32 { (j * cols + i) as u32 };
    let mut faces = Vec::with_capacity(res_x * res_y * 2 + 6 * (res_x + res_y));
    for j in 0..res_y {
        for i in 0..res_x {
            let a = top_idx(i, j);
            let b = top_idx(i + 1, j);
            let c = top_idx(i + 1, j + 1);
            let d = top_idx(i, j + 1);
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }

    // Perimeter ring ordered CCW around boundary so top edges run t0 -> t1.
    let mut perim_top = Vec::with_capacity(2 * (res_x + res_y));
    for i in 0..res_x {
        perim_top.push(top_idx(i, 0));
    }
    for j in 0..res_y {
        perim_top.push(top_idx(res_x, j));
    }
    for i in (1..=res_x).rev() {
        perim_top.push(top_idx(i, res_y));
    }
    for j in (1..=res_y).rev() {
        perim_top.push(top_idx(0, j));
    }

    let mut perim_bot = Vec::with_capacity(perim_top.len());
    for &t in &perim_top {
        let p = positions[t as usize];
        perim_bot.push(positions.len() as u32);
        positions.push(DVec3::new(p.x, p.y, base_z));
    }
    let bot_center = positions.len() as u32;
    positions.push(DVec3::new(0.0, 0.0, base_z));

    let p_len = perim_top.len();
    for k in 0..p_len {
        let kn = (k + 1) % p_len;
        let (t0, b0) = (perim_top[k], perim_bot[k]);
        let (t1, b1) = (perim_top[kn], perim_bot[kn]);
        // Skirt quad closes top edge t0 -> t1 with twin t1 -> t0, outward normal.
        faces.push([t1, t0, b0]);
        faces.push([t1, b0, b1]);
        // Bottom cap closes skirt bottom edge b0 -> b1 with twin b1 -> b0, normal -Z.
        faces.push([bot_center, b1, b0]);
    }

    Ok(Part { name, positions, faces, material: Material::default() })
}

pub enum Transform {
    Translate(DVec3),
    /// Euler degrees, applied X then Y then Z about the pivot.
    Rotate(DVec3),
    Scale(DVec3),
}

/// Rotation and scale pivot on the combined bounding-box center of the targets.
pub fn transform(parts: &mut [Part], targets: &[usize], t: &Transform) {
    let (lo, hi) = bounds(targets.iter().flat_map(|&i| parts[i].positions.iter().copied()));
    let pivot = (lo + hi) * 0.5;
    for &i in targets {
        for p in &mut parts[i].positions {
            *p = match *t {
                Transform::Translate(v) => *p + v,
                Transform::Scale(s) => pivot + (*p - pivot) * s,
                Transform::Rotate(deg) => {
                    let q = DQuat::from_euler(
                        EulerRot::ZYX,
                        deg.z.to_radians(),
                        deg.y.to_radians(),
                        deg.x.to_radians(),
                    );
                    pivot + q * (*p - pivot)
                }
            };
        }
    }
}

/// Closed and consistently oriented: every directed edge occurs once and has one twin.
pub fn is_watertight(part: &Part) -> bool {
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for &[a, b, c] in &part.faces {
        for edge in [(a, b), (b, c), (c, a)] {
            *edges.entry(edge).or_default() += 1;
        }
    }
    !edges.is_empty()
        && edges
            .iter()
            .all(|(&(a, b), &count)| count == 1 && edges.get(&(b, a)) == Some(&1))
}

/// Signed volume and volume centroid (divergence theorem).
pub fn mass(part: &Part) -> (f64, DVec3) {
    let (lo, hi) = part.bounds();
    let origin = (lo + hi) * 0.5;
    let (mut volume, mut moment) = (0.0, DVec3::ZERO);
    for f in &part.faces {
        let [a, b, c] = part.corners(f).map(|p| p - origin);
        let v = a.dot(b.cross(c)) / 6.0;
        volume += v;
        moment += (a + b + c) * (v / 4.0);
    }
    let centroid = if volume.abs() > 1e-15 { origin + moment / volume } else { origin };
    (volume, centroid)
}

/// (separate bodies, sealed cavities), from the connected components of the faces.
fn shells(part: &Part) -> (usize, usize) {
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let mut parent: Vec<u32> = (0..part.positions.len() as u32).collect();
    for &[a, b, c] in &part.faces {
        let ra = root(&mut parent, a);
        for other in [b, c] {
            let r = root(&mut parent, other);
            parent[r as usize] = ra;
        }
    }
    let (lo, hi) = part.bounds();
    let origin = (lo + hi) * 0.5;
    let mut volumes: HashMap<u32, f64> = HashMap::new();
    for face in &part.faces {
        let [a, b, c] = part.corners(face).map(|p| p - origin);
        *volumes.entry(root(&mut parent, face[0])).or_default() += a.dot(b.cross(c)) / 6.0;
    }
    (
        volumes.values().filter(|v| **v > 0.0).count(),
        volumes.values().filter(|v| **v < 0.0).count(),
    )
}

#[derive(Serialize)]
pub struct Bbox {
    min: [f64; 3],
    max: [f64; 3],
    size: [f64; 3],
}

/// Nine significant digits: decimal places would round small volumes in meters to 0.
fn round_significant(v: f64) -> f64 {
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    format!("{v:.8e}").parse().unwrap_or(v)
}

#[derive(Serialize)]
pub struct Stats {
    parts: Vec<String>,
    bbox: Option<Bbox>,
    volume: f64,
    center_of_mass: Option<[f64; 3]>,
    vertex_count: usize,
    face_count: usize,
    watertight: bool,
    warnings: Vec<String>,
}

fn round(v: f64) -> f64 {
    (v * 1e6).round() / 1e6 + 0.0 // "+ 0.0" turns -0.0 into 0.0
}

fn round3(v: DVec3) -> [f64; 3] {
    v.to_array().map(round)
}

pub fn analyze(parts: &[Part]) -> Stats {
    let (mut volume, mut moment) = (0.0, DVec3::ZERO);
    for p in parts {
        let (v, c) = mass(p);
        volume += v;
        moment += c * v;
    }

    let mut warnings = Vec::new();
    for p in parts {
        let (bodies, cavities) = shells(p);
        if bodies > 1 {
            warnings.push(format!("'{}' is {bodies} separate bodies", p.name));
        }
        if cavities > 0 {
            warnings.push(format!(
                "'{}' has {cavities} sealed internal cavity(ies), invisible from outside",
                p.name
            ));
        }
    }
    let boxes: Vec<(DVec3, DVec3)> = parts.iter().map(Part::bounds).collect();
    let mut checked = 0;
    'pairs: for i in 0..parts.len() {
        for j in i + 1..parts.len() {
            let overlap = boxes[i].1.min(boxes[j].1) - boxes[i].0.max(boxes[j].0);
            if overlap.min_element() <= 1e-9 {
                continue;
            }
            let shared = csg::shared_volume(&parts[i], &parts[j]);
            if shared > mass(&parts[i]).0.min(mass(&parts[j]).0) * 1e-6 {
                warnings.push(format!(
                    "'{}' and '{}' intersect (shared volume {}); union() them or it counts twice",
                    parts[i].name,
                    parts[j].name,
                    round_significant(shared)
                ));
            }
            checked += 1;
            if checked >= 50 || warnings.len() >= 8 {
                break 'pairs;
            }
        }
    }
    warnings.truncate(8);

    let bbox = (!parts.is_empty()).then(|| {
        let (lo, hi) = bounds(parts.iter().flat_map(|p| p.positions.iter().copied()));
        Bbox { min: round3(lo), max: round3(hi), size: round3(hi - lo) }
    });

    Stats {
        parts: parts.iter().map(|p| p.name.clone()).collect(),
        bbox,
        volume: round_significant(volume),
        center_of_mass: (volume.abs() > 1e-15).then(|| round3(moment / volume)),
        vertex_count: parts.iter().map(|p| p.positions.len()).sum(),
        face_count: parts.iter().map(|p| p.faces.len()).sum(),
        watertight: !parts.is_empty() && parts.iter().all(is_watertight),
        warnings,
    }
}
