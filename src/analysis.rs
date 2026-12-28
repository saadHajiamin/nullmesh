//! Spatial analysis: uncapped solid collision checks and BVH inward ray-cast wall thickness.
//! All calculations operate in raw scene units (meters when `units == "m"`) and ignore `PartRole::Fx`.

use crate::csg;
use crate::lookdev::PartRole;
use crate::mesh::{mass, Part};
use glam::DVec3;
use serde::Serialize;
use std::collections::HashMap;

const BBOX_EPS: f64 = 1e-9;
const COLLISION_VOL_FRAC: f64 = 1e-6;
const EXIT_DOT_MIN: f64 = 0.05;
const BVH_LEAF_SIZE: usize = 4;
const EXTRA_SAMPLE_MAX_TRIS: usize = 4000;

fn round6(v: f64) -> f64 {
    if !v.is_finite() {
        return v;
    }
    (v * 1e6).round() / 1e6 + 0.0
}

fn round_significant(v: f64) -> f64 {
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    format!("{v:.8e}").parse().unwrap_or(v)
}

fn is_solid(part: &Part) -> bool {
    part.material.role == PartRole::Solid
}

/// Directed-edge twin check matching `mesh::is_watertight`.
fn is_watertight(part: &Part) -> bool {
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

#[derive(Clone, Debug, Serialize)]
pub struct CollisionPair {
    pub a: String,
    pub b: String,
    pub shared_volume: f64,
}

/// Checks every pair of `PartRole::Solid` parts with zero pair/warning caps.
pub fn check_collisions(parts: &[Part]) -> Vec<CollisionPair> {
    let solids: Vec<usize> = parts
        .iter()
        .enumerate()
        .filter(|(_, p)| is_solid(p) && !p.positions.is_empty() && !p.faces.is_empty())
        .map(|(i, _)| i)
        .collect();
    let boxes: Vec<(DVec3, DVec3)> = solids.iter().map(|&i| parts[i].bounds()).collect();
    let volumes: Vec<f64> = solids.iter().map(|&i| mass(&parts[i]).0).collect();

    let mut pairs = Vec::new();
    for a_idx in 0..solids.len() {
        let i = solids[a_idx];
        for b_idx in (a_idx + 1)..solids.len() {
            let overlap = boxes[a_idx].1.min(boxes[b_idx].1) - boxes[a_idx].0.max(boxes[b_idx].0);
            if overlap.min_element() <= BBOX_EPS {
                continue;
            }
            let j = solids[b_idx];
            let shared = csg::shared_volume(&parts[i], &parts[j]);
            let min_vol = volumes[a_idx].min(volumes[b_idx]).max(0.0);
            if shared > 0.0 && shared > min_vol * COLLISION_VOL_FRAC {
                pairs.push(CollisionPair {
                    a: parts[i].name.clone(),
                    b: parts[j].name.clone(),
                    shared_volume: round_significant(shared),
                });
            }
        }
    }
    pairs
}

pub fn check_collisions_json(parts: &[Part]) -> Result<String, String> {
    serde_json::to_string(&check_collisions(parts)).map_err(|e| e.to_string())
}

#[derive(Clone)]
struct Tri {
    a: DVec3,
    b: DVec3,
    c: DVec3,
    normal: DVec3,
    verts: [u32; 3],
    lo: DVec3,
    hi: DVec3,
    centroid: DVec3,
    area: f64,
}

#[derive(Clone)]
struct BvhNode {
    lo: DVec3,
    hi: DVec3,
    /// When `count > 0`, leaf covering `order[start..start + count]`.
    /// When `count == 0`, internal node with children at `start` (left) and `right` (right).
    start: usize,
    right: usize,
    count: usize,
}

pub(crate) struct PartBvh {
    tris: Vec<Tri>,
    order: Vec<usize>,
    nodes: Vec<BvhNode>,
    diag: f64,
}

impl PartBvh {
    pub(crate) fn build(part: &Part) -> Option<Self> {
        if part.positions.is_empty() || part.faces.is_empty() {
            return None;
        }
        let (p_lo, p_hi) = part.bounds();
        let diag = (p_hi - p_lo).length();
        if !diag.is_finite() || diag <= 0.0 {
            return None;
        }
        let area_eps = diag * diag * 1e-14;

        let mut tris = Vec::with_capacity(part.faces.len());
        for &verts in &part.faces {
            let a = part.positions[verts[0] as usize];
            let b = part.positions[verts[1] as usize];
            let c = part.positions[verts[2] as usize];
            let cross = (b - a).cross(c - a);
            let double_area = cross.length();
            if double_area <= area_eps {
                continue;
            }
            let normal = cross / double_area;
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            let centroid = (a + b + c) / 3.0;
            tris.push(Tri {
                a,
                b,
                c,
                normal,
                verts,
                lo,
                hi,
                centroid,
                area: 0.5 * double_area,
            });
        }
        if tris.is_empty() {
            return None;
        }

        let mut order: Vec<usize> = (0..tris.len()).collect();
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        let total = order.len();
        build_node(&tris, &mut order, &mut nodes, 0, total);
        Some(Self {
            tris,
            order,
            nodes,
            diag,
        })
    }

    /// Nearest inward exit hit from `origin` along `dir` skipping triangles sharing any vertex
    /// index with `skip_verts`. Returns `(t, hit_point)`.
    fn cast_exit(
        &self,
        origin: DVec3,
        dir: DVec3,
        eps: f64,
        skip_verts: [u32; 3],
    ) -> Option<(f64, DVec3)> {
        let det_eps = (self.diag * self.diag * 1e-14).max(1e-18);
        let mut best_t = f64::INFINITY;
        let mut stack = vec![0usize];

        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            if ray_aabb(origin, dir, node.lo, node.hi, best_t).is_none() {
                continue;
            }
            if node.count > 0 {
                let end = node.start + node.count;
                for &tri_idx in &self.order[node.start..end] {
                    let tri = &self.tris[tri_idx];
                    if shares_vertex(tri.verts, skip_verts) {
                        continue;
                    }
                    // Exit hit only: ray direction must align with outward normal of hit face.
                    if dir.dot(tri.normal) <= EXIT_DOT_MIN {
                        continue;
                    }
                    if let Some(t) = ray_triangle(origin, dir, tri.a, tri.b, tri.c, eps, best_t, det_eps) {
                        best_t = t;
                    }
                }
            } else {
                let left = node.start;
                let right = node.right;
                let tl = ray_aabb(origin, dir, self.nodes[left].lo, self.nodes[left].hi, best_t);
                let tr = ray_aabb(origin, dir, self.nodes[right].lo, self.nodes[right].hi, best_t);
                match (tl, tr) {
                    (Some(dl), Some(dr)) => {
                        if dl <= dr {
                            stack.push(right);
                            stack.push(left);
                        } else {
                            stack.push(left);
                            stack.push(right);
                        }
                    }
                    (Some(_), None) => stack.push(left),
                    (None, Some(_)) => stack.push(right),
                    (None, None) => {}
                }
            }
        }

        if best_t.is_finite() {
            Some((best_t, origin + dir * best_t))
        } else {
            None
        }
    }
}

fn shares_vertex(a: [u32; 3], b: [u32; 3]) -> bool {
    a[0] == b[0]
        || a[0] == b[1]
        || a[0] == b[2]
        || a[1] == b[0]
        || a[1] == b[1]
        || a[1] == b[2]
        || a[2] == b[0]
        || a[2] == b[1]
        || a[2] == b[2]
}

fn build_node(
    tris: &[Tri],
    order: &mut [usize],
    nodes: &mut Vec<BvhNode>,
    start: usize,
    count: usize,
) -> usize {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    let mut c_lo = DVec3::splat(f64::INFINITY);
    let mut c_hi = DVec3::splat(f64::NEG_INFINITY);
    for &idx in &order[start..start + count] {
        lo = lo.min(tris[idx].lo);
        hi = hi.max(tris[idx].hi);
        c_lo = c_lo.min(tris[idx].centroid);
        c_hi = c_hi.max(tris[idx].centroid);
    }

    let node_idx = nodes.len();
    nodes.push(BvhNode { lo, hi, start, right: 0, count });
    if count <= BVH_LEAF_SIZE {
        return node_idx;
    }

    let extent = c_hi - c_lo;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };
    if extent[axis] <= 1e-18 {
        return node_idx;
    }

    let mid = count / 2;
    order[start..start + count].select_nth_unstable_by(mid, |&i, &j| {
        tris[i].centroid[axis]
            .partial_cmp(&tris[j].centroid[axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let left_idx = build_node(tris, order, nodes, start, mid);
    let right_idx = build_node(tris, order, nodes, start + mid, count - mid);
    nodes[node_idx].start = left_idx;
    nodes[node_idx].right = right_idx;
    nodes[node_idx].count = 0;
    node_idx
}

fn ray_aabb(origin: DVec3, dir: DVec3, lo: DVec3, hi: DVec3, max_t: f64) -> Option<f64> {
    let mut tmin = 0.0_f64;
    let mut tmax = max_t;
    for k in 0..3 {
        let d = dir[k];
        let o = origin[k];
        if d.abs() < 1e-30 {
            if o < lo[k] || o > hi[k] {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (lo[k] - o) * inv;
            let mut t1 = (hi[k] - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

/// Möller–Trumbore ray-triangle intersection (un-culled; caller filters by normal dot).
#[allow(clippy::too_many_arguments)]
fn ray_triangle(
    origin: DVec3,
    dir: DVec3,
    a: DVec3,
    b: DVec3,
    c: DVec3,
    eps: f64,
    max_t: f64,
    det_eps: f64,
) -> Option<f64> {
    let e1 = b - a;
    let e2 = c - a;
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < det_eps {
        return None;
    }
    let inv = 1.0 / det;
    let s = origin - a;
    let u = inv * s.dot(h);
    if !(-1e-9..=1.0 + 1e-9).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = inv * dir.dot(q);
    if v < -1e-9 || u + v > 1.0 + 1e-9 {
        return None;
    }
    let t = inv * e2.dot(q);
    if t > eps && t < max_t {
        Some(t)
    } else {
        None
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct WallThicknessReport {
    /// Minimum measured thickness in scene units (meters when `units == "m"`), or `None`.
    pub min_wall_m: Option<f64>,
    pub part: Option<String>,
    pub location: Option<[f64; 3]>,
    pub parts_checked: Vec<String>,
    pub warnings: Vec<String>,
}

/// Measures minimum wall thickness across all `PartRole::Solid` parts using BVH inward ray-casts.
pub fn min_wall_thickness(parts: &[Part]) -> WallThicknessReport {
    let mut min_dist = f64::INFINITY;
    let mut min_part: Option<String> = None;
    let mut min_loc: Option<[f64; 3]> = None;
    let mut parts_checked = Vec::new();
    let mut warnings = Vec::new();

    for part in parts {
        if !is_solid(part) {
            continue;
        }
        parts_checked.push(part.name.clone());
        let closed = is_watertight(part);
        let Some(bvh) = PartBvh::build(part) else {
            warnings.push(format!("'{}' has no valid triangles to measure", part.name));
            continue;
        };
        let eps = (1e-6 * bvh.diag).max(1e-12);
        let large_area = bvh.diag * bvh.diag * 1e-3;
        let use_extra_samples = bvh.tris.len() <= EXTRA_SAMPLE_MAX_TRIS;
        let mut misses = 0usize;

        for tri in &bvh.tris {
            let dir = -tri.normal;
            let mut samples = [DVec3::ZERO; 4];
            let count = if use_extra_samples && tri.area > large_area {
                samples[0] = tri.centroid;
                samples[1] = tri.a * 0.6 + tri.b * 0.2 + tri.c * 0.2;
                samples[2] = tri.a * 0.2 + tri.b * 0.6 + tri.c * 0.2;
                samples[3] = tri.a * 0.2 + tri.b * 0.2 + tri.c * 0.6;
                4
            } else {
                samples[0] = tri.centroid;
                1
            };
            for &sample in &samples[..count] {
                let origin = sample + dir * eps;
                match bvh.cast_exit(origin, dir, eps, tri.verts) {
                    Some((t, hit)) => {
                        let thickness = t + eps;
                        if thickness < min_dist {
                            min_dist = thickness;
                            min_part = Some(part.name.clone());
                            min_loc = Some(hit.to_array().map(round6));
                        }
                    }
                    None => misses += 1,
                }
            }
        }

        if !closed {
            warnings.push(format!(
                "'{}' is not watertight; skipped {misses} ray miss(es)",
                part.name
            ));
        } else if misses > 0 {
            warnings.push(format!(
                "'{}' had {misses} ray miss(es) skipped during wall-thickness check",
                part.name
            ));
        }
    }

    WallThicknessReport {
        min_wall_m: min_dist.is_finite().then(|| round_significant(min_dist)),
        part: min_part,
        location: min_loc,
        parts_checked,
        warnings,
    }
}

pub fn min_wall_thickness_json(parts: &[Part]) -> Result<String, String> {
    serde_json::to_string(&min_wall_thickness(parts)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{cuboid, transform, Transform};

    fn hollow_box(name: &str, outer: f64, wall: f64) -> Part {
        let solid = cuboid(name.to_string(), outer, outer, outer);
        csg::shell(&solid, wall, &[]).expect("shell failed")
    }

    #[test]
    fn wall_thickness_distinguishes_thin_thick_and_solid_boxes() {
        let thin = hollow_box("thin", 0.02, 0.001);
        let thick = hollow_box("thick", 0.02, 0.002);
        let cube = cuboid("solid".to_string(), 0.02, 0.02, 0.02);

        let r_thin = min_wall_thickness(&[thin]);
        let r_thick = min_wall_thickness(&[thick]);
        let r_cube = min_wall_thickness(&[cube]);

        assert!((r_thin.min_wall_m.unwrap() - 0.001).abs() < 1e-6, "{r_thin:?}");
        assert_eq!(r_thin.part.as_deref(), Some("thin"));
        assert!(r_thin.location.is_some());
        assert!(r_thin.warnings.is_empty());

        assert!((r_thick.min_wall_m.unwrap() - 0.002).abs() < 1e-6, "{r_thick:?}");
        assert_eq!(r_thick.part.as_deref(), Some("thick"));
        assert!(r_thick.warnings.is_empty());

        assert!((r_cube.min_wall_m.unwrap() - 0.02).abs() < 1e-6, "{r_cube:?}");
        assert_eq!(r_cube.part.as_deref(), Some("solid"));
    }

    #[test]
    fn wall_thickness_handles_open_tray_and_sharp_edges() {
        let solid = cuboid("tray".to_string(), 40.0, 30.0, 20.0);
        let tray = csg::shell(&solid, 1.5, &[DVec3::Z]).expect("open shell failed");
        let report = min_wall_thickness(&[tray]);
        assert!((report.min_wall_m.unwrap() - 1.5).abs() < 1e-5, "{report:?}");
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn collisions_are_uncapped_over_60_overlapping_parts() {
        let mut parts = Vec::new();
        for i in 0..64 {
            let mut p = cuboid(format!("b{i}"), 1.0, 1.0, 1.0);
            // Stagger slightly so all 64 cubes mutually overlap -> 64 * 63 / 2 = 2016 pairs.
            let off = f64::from(i) * 0.001;
            transform(&mut std::slice::from_mut(&mut p)[..], &[0], &Transform::Translate(DVec3::new(off, 0.0, 0.0)));
            parts.push(p);
        }
        let pairs = check_collisions(&parts);
        let expected = 64 * 63 / 2;
        assert_eq!(pairs.len(), expected, "expected uncapped {expected} pairs, got {}", pairs.len());
    }

    #[test]
    fn fx_parts_ignored_by_collisions_and_wall_thickness() {
        let mut a = cuboid("solid_a".to_string(), 1.0, 1.0, 1.0);
        let mut b = cuboid("solid_b".to_string(), 1.0, 1.0, 1.0);
        transform(std::slice::from_mut(&mut a), &[0], &Transform::Translate(DVec3::new(-2.0, 0.0, 0.0)));
        transform(std::slice::from_mut(&mut b), &[0], &Transform::Translate(DVec3::new(2.0, 0.0, 0.0)));

        let mut fx = hollow_box("fx_dust", 6.0, 0.0005);
        fx.material.role = PartRole::Fx;

        let pairs = check_collisions(&[a.clone(), b.clone(), fx.clone()]);
        assert!(pairs.is_empty(), "fx part must not cause collisions: {pairs:?}");

        let wall = min_wall_thickness(&[a, b, fx]);
        assert!((wall.min_wall_m.unwrap() - 1.0).abs() < 1e-6, "{wall:?}");
        assert_eq!(wall.parts_checked, vec!["solid_a", "solid_b"]);
    }

    #[test]
    fn empty_scene_and_non_watertight_plane_are_safe() {
        let empty = min_wall_thickness(&[]);
        assert!(empty.min_wall_m.is_none());
        assert!(empty.part.is_none());
        assert!(empty.location.is_none());
        assert!(empty.parts_checked.is_empty());
        assert!(empty.warnings.is_empty());
        assert!(check_collisions(&[]).is_empty());

        let plane = Part {
            name: "open_plane".to_string(),
            positions: vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(1.0, 0.0, 0.0),
                DVec3::new(1.0, 1.0, 0.0),
                DVec3::new(0.0, 1.0, 0.0),
            ],
            faces: vec![[0, 1, 2], [0, 2, 3]],
            material: crate::lookdev::Material::default(),
        };
        let report = min_wall_thickness(&[plane.clone()]);
        assert!(report.min_wall_m.is_none(), "{report:?}");
        assert_eq!(report.parts_checked, vec!["open_plane"]);
        assert!(!report.warnings.is_empty(), "expected open-mesh warning");
        assert!(check_collisions(&[plane]).is_empty());
    }
}
