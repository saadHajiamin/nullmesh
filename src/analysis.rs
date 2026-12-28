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

    /// Nearest triangle hit from `origin` along `dir` within `(0, max_t]`.
    /// Returns `(t, hit_normal)`.
    fn cast_closest(&self, origin: DVec3, dir: DVec3, max_t: f64) -> Option<(f64, DVec3)> {
        let det_eps = (self.diag * self.diag * 1e-14).max(1e-18);
        let eps = 1e-12;
        let mut best_t = max_t;
        let mut best_n = DVec3::ZERO;
        let mut hit = false;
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
                    if let Some(t) = ray_triangle(origin, dir, tri.a, tri.b, tri.c, eps, best_t, det_eps) {
                        best_t = t;
                        best_n = tri.normal;
                        hit = true;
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

        hit.then_some((best_t, best_n))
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

/// Downward BVH raycast at `(x, y)` across `target_indices`, returning highest hit `(z, [nx, ny, nz])`.
pub fn raycast_surface_points(
    parts: &[Part],
    target_indices: &[usize],
    points: &[(f64, f64)],
) -> Vec<Option<(f64, [f64; 3])>> {
    if target_indices.is_empty() || points.is_empty() {
        return vec![None; points.len()];
    }
    let mut lo_z = f64::INFINITY;
    let mut hi_z = f64::NEG_INFINITY;
    let mut bvhs = Vec::with_capacity(target_indices.len());
    for &i in target_indices {
        let part = &parts[i];
        if part.positions.is_empty() || part.faces.is_empty() {
            continue;
        }
        let (p_lo, p_hi) = part.bounds();
        lo_z = lo_z.min(p_lo.z);
        hi_z = hi_z.max(p_hi.z);
        if let Some(bvh) = PartBvh::build(part) {
            bvhs.push(bvh);
        }
    }
    if bvhs.is_empty() || !lo_z.is_finite() || !hi_z.is_finite() {
        return vec![None; points.len()];
    }
    let pad = (hi_z - lo_z).abs().max(1.0);
    let start_z = hi_z + pad;
    let max_t = (hi_z - lo_z).abs() + pad * 2.0;

    points
        .iter()
        .map(|&(x, y)| {
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            let origin = DVec3::new(x, y, start_z);
            let mut best_t = max_t;
            let mut best_hit: Option<(f64, [f64; 3])> = None;
            for bvh in &bvhs {
                if let Some((t, n)) = bvh.cast_closest(origin, DVec3::NEG_Z, best_t) {
                    best_t = t;
                    let hit_z = start_z - t;
                    best_hit = Some((hit_z, n.to_array()));
                }
            }
            best_hit
        })
        .collect()
}

pub fn raycast_surface_z(
    parts: &[Part],
    target_indices: &[usize],
    x: f64,
    y: f64,
) -> Option<(f64, [f64; 3])> {
    raycast_surface_points(parts, target_indices, &[(x, y)])
        .into_iter()
        .next()
        .flatten()
}

#[inline]
fn aabb_dist_sq(lo_a: DVec3, hi_a: DVec3, lo_b: DVec3, hi_b: DVec3) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        if hi_a[k] < lo_b[k] {
            let g = lo_b[k] - hi_a[k];
            d2 += g * g;
        } else if hi_b[k] < lo_a[k] {
            let g = lo_a[k] - hi_b[k];
            d2 += g * g;
        }
    }
    d2
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson Voronoi-region algorithm).
fn closest_point_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Closest points between segments `p1..q1` and `p2..q2` (Ericson, Real-Time Collision Detection).
fn closest_points_segment_segment(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> (DVec3, DVec3) {
    let eps = 1e-18;
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= eps && e <= eps {
        (0.0, 0.0)
    } else if a <= eps {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= eps {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom != 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

fn segment_triangle_hit(p: DVec3, q: DVec3, a: DVec3, b: DVec3, c: DVec3) -> Option<DVec3> {
    let delta = q - p;
    let len = delta.length();
    if len <= 1e-15 {
        return None;
    }
    let dir = delta / len;
    let tri_scale = (b - a).cross(c - a).length();
    let det_eps = (tri_scale * 1e-14).max(1e-18);
    ray_triangle(p, dir, a, b, c, 0.0, len + 1e-12, det_eps).map(|t| p + dir * t)
}

fn closest_points_tri_tri(t1: &Tri, t2: &Tri) -> (f64, DVec3, DVec3) {
    let v1 = [t1.a, t1.b, t1.c];
    let v2 = [t2.a, t2.b, t2.c];
    let e1 = [(t1.a, t1.b), (t1.b, t1.c), (t1.c, t1.a)];
    let e2 = [(t2.a, t2.b), (t2.b, t2.c), (t2.c, t2.a)];

    // Exact piercing check handles crossing open-mesh triangles with distance 0.
    for &(p, q) in &e1 {
        if let Some(hit) = segment_triangle_hit(p, q, t2.a, t2.b, t2.c) {
            return (0.0, hit, hit);
        }
    }
    for &(p, q) in &e2 {
        if let Some(hit) = segment_triangle_hit(p, q, t1.a, t1.b, t1.c) {
            return (0.0, hit, hit);
        }
    }

    let mut best_d2 = f64::INFINITY;
    let mut best_a = t1.a;
    let mut best_b = t2.a;

    for &(p1, q1) in &e1 {
        for &(p2, q2) in &e2 {
            let (ca, cb) = closest_points_segment_segment(p1, q1, p2, q2);
            let d2 = ca.distance_squared(cb);
            if d2 < best_d2 {
                best_d2 = d2;
                best_a = ca;
                best_b = cb;
            }
        }
    }
    for &p in &v1 {
        let cb = closest_point_on_triangle(p, t2.a, t2.b, t2.c);
        let d2 = p.distance_squared(cb);
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = cb;
        }
    }
    for &p in &v2 {
        let ca = closest_point_on_triangle(p, t1.a, t1.b, t1.c);
        let d2 = ca.distance_squared(p);
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = ca;
            best_b = p;
        }
    }
    (best_d2, best_a, best_b)
}

#[derive(Clone, Copy)]
struct BvhPair {
    dist_sq: f64,
    a_node: usize,
    b_node: usize,
}

impl PartialEq for BvhPair {
    fn eq(&self, other: &Self) -> bool {
        self.dist_sq == other.dist_sq
    }
}
impl Eq for BvhPair {}
impl PartialOrd for BvhPair {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BvhPair {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Reverse order so BinaryHeap acts as a min-heap by squared distance.
        other.dist_sq.total_cmp(&self.dist_sq)
    }
}

fn bvh_min_distance(bvh_a: &PartBvh, bvh_b: &PartBvh, global_best_sq: f64) -> (f64, DVec3, DVec3) {
    let mut best_sq = global_best_sq;
    let mut best_a = DVec3::ZERO;
    let mut best_b = DVec3::ZERO;
    let root_d2 = aabb_dist_sq(bvh_a.nodes[0].lo, bvh_a.nodes[0].hi, bvh_b.nodes[0].lo, bvh_b.nodes[0].hi);
    if root_d2 >= best_sq {
        return (f64::INFINITY, best_a, best_b);
    }

    let mut heap = std::collections::BinaryHeap::new();
    heap.push(BvhPair { dist_sq: root_d2, a_node: 0, b_node: 0 });

    while let Some(pair) = heap.pop() {
        if pair.dist_sq >= best_sq {
            break;
        }
        let na = &bvh_a.nodes[pair.a_node];
        let nb = &bvh_b.nodes[pair.b_node];
        if na.count > 0 && nb.count > 0 {
            for &ia in &bvh_a.order[na.start..na.start + na.count] {
                let ta = &bvh_a.tris[ia];
                for &ib in &bvh_b.order[nb.start..nb.start + nb.count] {
                    let tb = &bvh_b.tris[ib];
                    if aabb_dist_sq(ta.lo, ta.hi, tb.lo, tb.hi) >= best_sq {
                        continue;
                    }
                    let (d2, pa, pb) = closest_points_tri_tri(ta, tb);
                    if d2 < best_sq {
                        best_sq = d2;
                        best_a = pa;
                        best_b = pb;
                        if best_sq <= 1e-18 {
                            return (0.0, best_a, best_b);
                        }
                    }
                }
            }
        } else if na.count == 0
            && (nb.count > 0 || (na.hi - na.lo).length_squared() >= (nb.hi - nb.lo).length_squared())
        {
            for child in [na.start, na.right] {
                let ca = &bvh_a.nodes[child];
                let d2 = aabb_dist_sq(ca.lo, ca.hi, nb.lo, nb.hi);
                if d2 < best_sq {
                    heap.push(BvhPair { dist_sq: d2, a_node: child, b_node: pair.b_node });
                }
            }
        } else {
            for child in [nb.start, nb.right] {
                let cb = &bvh_b.nodes[child];
                let d2 = aabb_dist_sq(na.lo, na.hi, cb.lo, cb.hi);
                if d2 < best_sq {
                    heap.push(BvhPair { dist_sq: d2, a_node: pair.a_node, b_node: child });
                }
            }
        }
    }
    (best_sq, best_a, best_b)
}

#[derive(Clone, Debug, Serialize)]
pub struct ClearanceReport {
    pub a: String,
    pub b: String,
    pub distance: f64,
    pub point_a: [f64; 3],
    pub point_b: [f64; 3],
    pub colliding: bool,
}

/// Computes minimum Euclidean distance between part sets `a_idx` and `b_idx`.
/// Checks volumetric overlap first (`distance: 0.0, colliding: true`).
pub fn measure_clearance(
    parts: &[Part],
    a_name: &str,
    a_idx: &[usize],
    b_name: &str,
    b_idx: &[usize],
) -> Result<ClearanceReport, String> {
    if a_idx.is_empty() || b_idx.is_empty() {
        return Err("measure_clearance requires non-empty targets a and b".to_string());
    }

    // Shared part index means exact self-overlap.
    for &i in a_idx {
        if b_idx.contains(&i) {
            let (lo, hi) = parts[i].bounds();
            let c = ((lo + hi) * 0.5).to_array().map(round6);
            return Ok(ClearanceReport {
                a: a_name.to_string(),
                b: b_name.to_string(),
                distance: 0.0,
                point_a: c,
                point_b: c,
                colliding: true,
            });
        }
    }

    // First check overlapping / enclosed solid volumes via Manifold.
    for &i in a_idx {
        let (loa, hia) = parts[i].bounds();
        let va = mass(&parts[i]).0;
        for &j in b_idx {
            let (lob, hib) = parts[j].bounds();
            let overlap = hia.min(hib) - loa.max(lob);
            if overlap.min_element() > BBOX_EPS {
                let shared = csg::shared_volume(&parts[i], &parts[j]);
                let min_vol = va.min(mass(&parts[j]).0).max(0.0);
                if shared > 0.0 && shared > min_vol * COLLISION_VOL_FRAC {
                    let mid = ((loa.max(lob) + hia.min(hib)) * 0.5).to_array().map(round6);
                    return Ok(ClearanceReport {
                        a: a_name.to_string(),
                        b: b_name.to_string(),
                        distance: 0.0,
                        point_a: mid,
                        point_b: mid,
                        colliding: true,
                    });
                }
            }
        }
    }

    // Exact BVH triangle-pair minimum distance.
    let bvhs_a: Vec<PartBvh> = a_idx.iter().filter_map(|&i| PartBvh::build(&parts[i])).collect();
    let bvhs_b: Vec<PartBvh> = b_idx.iter().filter_map(|&j| PartBvh::build(&parts[j])).collect();
    if bvhs_a.is_empty() || bvhs_b.is_empty() {
        return Err("measure_clearance targets have no valid triangles".to_string());
    }

    let mut best_sq = f64::INFINITY;
    let mut best_a = DVec3::ZERO;
    let mut best_b = DVec3::ZERO;
    for ba in &bvhs_a {
        for bb in &bvhs_b {
            let (d2, pa, pb) = bvh_min_distance(ba, bb, best_sq);
            if d2 < best_sq {
                best_sq = d2;
                best_a = pa;
                best_b = pb;
            }
        }
    }
    let dist = if best_sq <= 1e-18 { 0.0 } else { best_sq.sqrt() };
    Ok(ClearanceReport {
        a: a_name.to_string(),
        b: b_name.to_string(),
        distance: round6(dist),
        point_a: best_a.to_array().map(round6),
        point_b: best_b.to_array().map(round6),
        colliding: false,
    })
}

pub fn measure_clearance_json(
    parts: &[Part],
    a_name: &str,
    a_idx: &[usize],
    b_name: &str,
    b_idx: &[usize],
) -> Result<String, String> {
    serde_json::to_string(&measure_clearance(parts, a_name, a_idx, b_name, b_idx)?)
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{cuboid, is_watertight, terrain_slab, transform, Transform};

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

    #[test]
    fn measure_clearance_separated_touching_overlapping_and_diagonal() {
        let mut a = cuboid("a".to_string(), 1.0, 1.0, 1.0);
        let mut b = cuboid("b".to_string(), 1.0, 1.0, 1.0);
        transform(std::slice::from_mut(&mut b), &[0], &Transform::Translate(DVec3::new(3.0, 0.0, 0.0)));
        let sep = measure_clearance(&[a.clone(), b], "a", &[0], "b", &[1]).unwrap();
        assert!(!sep.colliding);
        assert!((sep.distance - 2.0).abs() < 1e-6, "{sep:?}");
        assert!((sep.point_a[0] - 0.5).abs() < 1e-6);
        assert!((sep.point_b[0] - 2.5).abs() < 1e-6);

        // Touching face-to-face: distance 0, not colliding.
        let mut touch = cuboid("touch".to_string(), 1.0, 1.0, 1.0);
        transform(std::slice::from_mut(&mut touch), &[0], &Transform::Translate(DVec3::new(1.0, 0.0, 0.0)));
        let tch = measure_clearance(&[a.clone(), touch], "a", &[0], "touch", &[1]).unwrap();
        assert!(!tch.colliding);
        assert_eq!(tch.distance, 0.0);

        // Overlapping volume: distance 0, colliding true.
        let mut ov = cuboid("ov".to_string(), 1.0, 1.0, 1.0);
        transform(std::slice::from_mut(&mut ov), &[0], &Transform::Translate(DVec3::new(0.5, 0.0, 0.0)));
        let hit = measure_clearance(&[a.clone(), ov], "a", &[0], "ov", &[1]).unwrap();
        assert!(hit.colliding);
        assert_eq!(hit.distance, 0.0);

        // Nested enclosed hollow shell catches volumetric overlap.
        let outer = hollow_box("outer", 4.0, 0.2);
        let solid_inner = cuboid("inner".to_string(), 4.0, 4.0, 4.0);
        let enc = measure_clearance(&[outer, solid_inner], "outer", &[0], "inner", &[1]).unwrap();
        assert!(enc.colliding);
        assert_eq!(enc.distance, 0.0);

        // Diagonal corner-to-corner distance = sqrt(2^2 + 2^2) = 2*sqrt(2).
        let mut diag = cuboid("diag".to_string(), 1.0, 1.0, 1.0);
        transform(std::slice::from_mut(&mut diag), &[0], &Transform::Translate(DVec3::new(3.0, 3.0, 0.0)));
        transform(std::slice::from_mut(&mut a), &[0], &Transform::Translate(DVec3::ZERO));
        let dg = measure_clearance(&[a, diag], "a", &[0], "diag", &[1]).unwrap();
        assert!(!dg.colliding);
        assert!((dg.distance - (8.0_f64).sqrt()).abs() < 1e-5, "{dg:?}");
    }

    #[test]
    fn terrain_slab_is_watertight_manifold_and_raycastable() {
        let res = 8usize;
        let cols = res + 1;
        let mut heights = Vec::with_capacity(cols * cols);
        for j in 0..cols {
            for i in 0..cols {
                let x = i as f64 / res as f64;
                let y = j as f64 / res as f64;
                heights.push(0.5 + 0.8 * x + 0.4 * y);
            }
        }
        let terrain = terrain_slab("terrain".to_string(), 10.0, 10.0, res, res, &heights, 0.0).unwrap();
        assert!(is_watertight(&terrain), "terrain slab must be watertight");
        let (vol, _) = mass(&terrain);
        assert!(vol > 100.0 && vol < 120.0, "unexpected terrain volume {vol}");
        assert!(csg::to_manifold(&terrain).is_ok(), "terrain must be valid Manifold");

        // Center (0, 0) corresponds to x=0.5, y=0.5 -> z = 0.5 + 0.4 + 0.2 = 1.1.
        let (hz, n) = raycast_surface_z(&[terrain.clone()], &[0], 0.0, 0.0).expect("should hit center");
        assert!((hz - 1.1).abs() < 1e-5, "expected ~1.1, got {hz}");
        assert!(n[2] > 0.9, "normal should face upward: {n:?}");
        // Slope normal matches (-dh/dx, -dh/dy, 1) = (-0.08, -0.04, 1) normalized.
        let expected_n = DVec3::new(-0.08, -0.04, 1.0).normalize();
        assert!((DVec3::from_array(n) - expected_n).length() < 1e-4, "{n:?} vs {expected_n:?}");
        // Miss outside footprint.
        assert!(raycast_surface_z(&[terrain], &[0], 9.0, 0.0).is_none());
    }
}
