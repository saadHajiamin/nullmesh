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

/// Directed-edge twin check matching `mesh::is_watertight` (handles UV-split seams).
fn is_watertight(part: &Part) -> bool {
    crate::mesh::is_watertight(part)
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
        .filter(|(_, p)| is_solid(p) && !p.mesh.positions.is_empty() && !p.mesh.faces.is_empty())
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
            let min_vol = volumes[a_idx].abs().min(volumes[b_idx].abs());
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
    face_idx: u32,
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
        if part.mesh.positions.is_empty() || part.mesh.faces.is_empty() {
            return None;
        }
        let (p_lo, p_hi) = part.bounds();
        let diag = (p_hi - p_lo).length();
        if !diag.is_finite() || diag <= 0.0 {
            return None;
        }
        let area_eps = diag * diag * 1e-14;

        let mut tris = Vec::with_capacity(part.mesh.faces.len());
        for (fi, &verts) in part.mesh.faces.iter().enumerate() {
            let a = part.pos(verts[0]);
            let b = part.pos(verts[1]);
            let c = part.pos(verts[2]);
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
                face_idx: fi as u32,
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

    /// Nearest triangle hit within `(eps, max_t]`, returning `(t, tri_normal, face_idx, [w0, w1, w2])`.
    pub(crate) fn cast_closest_full(
        &self,
        origin: DVec3,
        dir: DVec3,
        eps: f64,
        max_t: f64,
    ) -> Option<(f64, DVec3, u32, [f64; 3])> {
        let det_eps = (self.diag * self.diag * 1e-14).max(1e-18);
        let mut best_t = max_t;
        let mut best_n = DVec3::ZERO;
        let mut best_fi = 0u32;
        let mut best_bary = [1.0, 0.0, 0.0];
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
                    if let Some((t, u, v)) =
                        ray_triangle_bary(origin, dir, tri.a, tri.b, tri.c, eps, best_t, det_eps)
                    {
                        best_t = t;
                        best_n = tri.normal;
                        best_fi = tri.face_idx;
                        best_bary = [1.0 - u - v, u, v];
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

        hit.then_some((best_t, best_n, best_fi, best_bary))
    }

    /// Returns true if any triangle is hit along `(eps, max_t)`.
    pub(crate) fn is_occluded(&self, origin: DVec3, dir: DVec3, eps: f64, max_t: f64) -> bool {
        let det_eps = (self.diag * self.diag * 1e-14).max(1e-18);
        let mut stack = vec![0usize];
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            if ray_aabb(origin, dir, node.lo, node.hi, max_t).is_none() {
                continue;
            }
            if node.count > 0 {
                let end = node.start + node.count;
                for &tri_idx in &self.order[node.start..end] {
                    let tri = &self.tris[tri_idx];
                    if ray_triangle(origin, dir, tri.a, tri.b, tri.c, eps, max_t, det_eps).is_some()
                    {
                        return true;
                    }
                }
            } else {
                stack.push(node.start);
                stack.push(node.right);
            }
        }
        false
    }

    /// Exact closest point on mesh surface to `point`. Returns `(dist_sq, closest_pt, normal)`.
    pub(crate) fn closest_point(&self, point: DVec3) -> (f64, DVec3, DVec3) {
        let mut best_d2 = f64::INFINITY;
        let mut best_pt = DVec3::ZERO;
        let mut best_n = DVec3::Z;
        let mut stack = vec![(0usize, point_aabb_dist_sq(point, self.nodes[0].lo, self.nodes[0].hi))];
        while let Some((node_idx, nd2)) = stack.pop() {
            if nd2 >= best_d2 {
                continue;
            }
            let node = &self.nodes[node_idx];
            if node.count > 0 {
                let end = node.start + node.count;
                for &tri_idx in &self.order[node.start..end] {
                    let tri = &self.tris[tri_idx];
                    if point_aabb_dist_sq(point, tri.lo, tri.hi) >= best_d2 {
                        continue;
                    }
                    let cp = closest_point_on_triangle(point, tri.a, tri.b, tri.c);
                    let d2 = point.distance_squared(cp);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = cp;
                        best_n = tri.normal;
                    }
                }
            } else {
                let l = node.start;
                let r = node.right;
                let dl = point_aabb_dist_sq(point, self.nodes[l].lo, self.nodes[l].hi);
                let dr = point_aabb_dist_sq(point, self.nodes[r].lo, self.nodes[r].hi);
                if dl <= dr {
                    if dr < best_d2 {
                        stack.push((r, dr));
                    }
                    if dl < best_d2 {
                        stack.push((l, dl));
                    }
                } else {
                    if dl < best_d2 {
                        stack.push((l, dl));
                    }
                    if dr < best_d2 {
                        stack.push((r, dr));
                    }
                }
            }
        }
        (best_d2, best_pt, best_n)
    }

    /// Fallback inside/outside test using majority vote of 3 slightly tilted ray-parity counts.
    pub(crate) fn is_inside_ray_parity(&self, point: DVec3) -> bool {
        let dirs = [
            DVec3::new(0.997, 0.053, 0.056).normalize(),
            DVec3::new(-0.049, 0.996, 0.075).normalize(),
            DVec3::new(0.061, -0.041, 0.997).normalize(),
        ];
        let det_eps = (self.diag * self.diag * 1e-14).max(1e-18);
        let max_t = self.diag * 2.0 + 1.0;
        let mut inside_votes = 0;
        for dir in dirs {
            let mut hits = 0usize;
            let mut stack = vec![0usize];
            while let Some(node_idx) = stack.pop() {
                let node = &self.nodes[node_idx];
                if ray_aabb(point, dir, node.lo, node.hi, max_t).is_none() {
                    continue;
                }
                if node.count > 0 {
                    for &tri_idx in &self.order[node.start..node.start + node.count] {
                        let tri = &self.tris[tri_idx];
                        if ray_triangle(point, dir, tri.a, tri.b, tri.c, 1e-9, max_t, det_eps)
                            .is_some()
                        {
                            hits += 1;
                        }
                    }
                } else {
                    stack.push(node.start);
                    stack.push(node.right);
                }
            }
            if hits % 2 == 1 {
                inside_votes += 1;
            }
        }
        inside_votes >= 2
    }
}

#[inline]
fn point_aabb_dist_sq(p: DVec3, lo: DVec3, hi: DVec3) -> f64 {
    let q = p.clamp(lo, hi);
    p.distance_squared(q)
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

#[allow(clippy::too_many_arguments)]
fn ray_triangle_bary(
    origin: DVec3,
    dir: DVec3,
    a: DVec3,
    b: DVec3,
    c: DVec3,
    eps: f64,
    max_t: f64,
    det_eps: f64,
) -> Option<(f64, f64, f64)> {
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
        Some((t, u, v))
    } else {
        None
    }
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
    ray_triangle_bary(origin, dir, a, b, c, eps, max_t, det_eps).map(|(t, _, _)| t)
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
        if part.mesh.positions.is_empty() || part.mesh.faces.is_empty() {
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

// --- Phase 6: Closest-point, watertight report, AO/lighting bake, frustum cull ---

pub fn closest_point_on_target_json(
    parts: &[Part],
    target_indices: &[usize],
    point: DVec3,
) -> Result<String, String> {
    if !point.is_finite() {
        return Err("point coordinates must be finite".to_string());
    }
    let mut best_d2 = f64::INFINITY;
    let mut best_pt = DVec3::ZERO;
    let mut best_n = DVec3::Z;
    let mut best_part = String::new();
    for &i in target_indices {
        let part = &parts[i];
        let Some(bvh) = PartBvh::build(part) else { continue };
        let (d2, cp, n) = bvh.closest_point(point);
        if d2 < best_d2 {
            best_d2 = d2;
            best_pt = cp;
            best_n = n;
            best_part = part.name.clone();
        }
    }
    if !best_d2.is_finite() {
        return Err("target has no valid triangles".to_string());
    }
    serde_json::to_string(&serde_json::json!({
        "part": best_part,
        "point": best_pt.to_array().map(round6),
        "distance": round6(best_d2.sqrt()),
        "normal": best_n.to_array().map(round6),
    }))
    .map_err(|e| e.to_string())
}

pub fn check_watertight_json(parts: &[Part], target_indices: &[usize]) -> Result<String, String> {
    let mut details = Vec::with_capacity(target_indices.len());
    let mut all_ok = !target_indices.is_empty();
    let mut total_open = 0usize;
    for &i in target_indices {
        let p = &parts[i];
        let wt = crate::mesh::is_watertight(p);
        let (open_edges, bodies, cavities, genus) = crate::mesh::part_topology_details(p);
        let (vol, _) = mass(p);
        let area = crate::mesh::surface_area(p);
        if !wt {
            all_ok = false;
        }
        total_open += open_edges;
        details.push(serde_json::json!({
            "name": p.name,
            "watertight": wt,
            "open_edges": open_edges,
            "shells": bodies,
            "cavities": cavities,
            "genus": genus,
            "volume": round_significant(vol),
            "surface_area": round_significant(area),
            "vertex_count": p.vert_count(),
            "face_count": p.face_count(),
        }));
    }
    serde_json::to_string(&serde_json::json!({
        "watertight": all_ok,
        "open_edges_total": total_open,
        "parts_checked": details.len(),
        "parts": details,
    }))
    .map_err(|e| e.to_string())
}

fn radical_inverse_vdc(mut bits: u32) -> f64 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    f64::from(bits) * 2.328_306_436_538_696_3e-10
}

fn hemisphere_dir(normal: DVec3, sample_idx: u32, total_samples: u32, twist_angle: f64) -> DVec3 {
    let u1 = (f64::from(sample_idx) + 0.5) / f64::from(total_samples.max(1));
    let u2 = radical_inverse_vdc(sample_idx);
    let r = u1.sqrt();
    let phi = std::f64::consts::TAU * u2 + twist_angle;
    let lx = r * phi.cos();
    let ly = r * phi.sin();
    let lz = (1.0 - u1).max(0.0).sqrt();
    let ref_up = if normal.z.abs() > 0.9 { DVec3::X } else { DVec3::Z };
    let t = ref_up.cross(normal).normalize();
    let b = normal.cross(t).normalize();
    (t * lx + b * ly + normal * lz).normalize()
}

/// `rayon`-parallelized BVH hemisphere ambient occlusion baked into `vertex_ao`.
pub fn bake_ao(
    parts: &mut [Part],
    target_indices: &[usize],
    samples: u32,
    max_distance: Option<f64>,
    strength: f32,
    apply_to_color: bool,
) -> Result<serde_json::Value, String> {
    use rayon::prelude::*;

    if !(1..=256).contains(&samples) {
        return Err(format!("AO samples must be 1..=256, got {samples}"));
    }
    if !(strength.is_finite() && (0.0..=4.0).contains(&strength)) {
        return Err(format!("AO strength must be in 0..=4, got {strength:?}"));
    }
    let (lo, hi, _, radius) = crate::lookdev::scene_bounds(parts);
    let diag = (hi - lo).length().max(radius * 2.0).max(1e-5);
    let max_d = match max_distance {
        Some(d) => {
            if !(d.is_finite() && d > 0.0) {
                return Err(format!("AO max_distance must be positive finite, got {d:?}"));
            }
            d
        }
        None => diag * 0.5,
    };
    let eps = (diag * 2e-4).max(1e-6);

    let occluders: Vec<PartBvh> = parts
        .iter()
        .filter(|p| is_solid(p) && p.visibility.ray)
        .filter_map(PartBvh::build)
        .collect();

    let mut total_verts = 0usize;
    let mut sum_ao = 0.0f64;
    let mut min_ao = 1.0f32;
    let mut max_ao = 0.0f32;

    for &ti in target_indices {
        let positions: Vec<DVec3> = parts[ti].world_positions().collect();
        let normals = crate::mesh::compute_vertex_normals(&parts[ti]);
        let ao_vals: Vec<f32> = positions
            .par_iter()
            .zip(normals.par_iter())
            .enumerate()
            .map(|(vi, (&p, &n))| {
                let twist = (vi as f64 * std::f64::consts::GOLDEN_RATIO).fract() * std::f64::consts::TAU;
                let origin = p + n * eps;
                let mut occ = 0u32;
                for s in 0..samples {
                    let dir = hemisphere_dir(n, s, samples, twist);
                    if occluders.iter().any(|bvh| bvh.is_occluded(origin, dir, eps, max_d)) {
                        occ += 1;
                    }
                }
                let frac = occ as f32 / samples as f32;
                (1.0 - strength * frac).clamp(0.0, 1.0)
            })
            .collect();

        for &a in &ao_vals {
            sum_ao += f64::from(a);
            min_ao = min_ao.min(a);
            max_ao = max_ao.max(a);
        }
        total_verts += ao_vals.len();

        let base = parts[ti].material.base_color;
        let m = parts[ti].mesh_mut();
        if apply_to_color {
            m.vertex_colors = ao_vals
                .iter()
                .map(|&a| [base[0] * a, base[1] * a, base[2] * a])
                .collect();
        }
        m.vertex_ao = ao_vals;
    }

    let avg_ao = if total_verts > 0 { sum_ao / total_verts as f64 } else { 1.0 };
    Ok(serde_json::json!({
        "baked_parts": target_indices.len(),
        "vertices": total_verts,
        "samples": samples,
        "max_distance": max_d,
        "strength": strength,
        "apply_to_color": apply_to_color,
        "avg_ao": (avg_ao * 10000.0).round() / 10000.0,
        "min_ao": min_ao,
        "max_ao": max_ao,
    }))
}

/// `rayon`-parallelized BVH direct light + shadow visibility + ambient irradiance baked into `vertex_colors`.
pub fn bake_lighting(
    parts: &mut [Part],
    lookdev: &crate::lookdev::Lookdev,
    target_indices: &[usize],
    samples: u32,
) -> Result<serde_json::Value, String> {
    use crate::lookdev::LightKind;
    use rayon::prelude::*;

    if !(1..=128).contains(&samples) {
        return Err(format!("bake_lighting samples must be 1..=128, got {samples}"));
    }
    let lights = crate::lookdev::resolve_lights(lookdev, parts);
    let (lo, hi, _, radius) = crate::lookdev::scene_bounds(parts);
    let diag = (hi - lo).length().max(radius * 2.0).max(1e-5);
    let eps = (diag * 2e-4).max(1e-6);
    let ao_dist = diag * 0.5;
    let amb_c = lookdev.ambient_color;
    let amb_s = lookdev.ambient_strength;

    let occluders: Vec<(bool, PartBvh)> = parts
        .iter()
        .filter(|p| is_solid(p) && p.visibility.ray)
        .filter_map(|p| PartBvh::build(p).map(|b| (p.visibility.shadow, b)))
        .collect();

    let mut total_verts = 0usize;
    let mut sum_lum = 0.0f64;

    for &ti in target_indices {
        let positions: Vec<DVec3> = parts[ti].world_positions().collect();
        let normals = crate::mesh::compute_vertex_normals(&parts[ti]);
        let mat = parts[ti].material.clone();
        let colors: Vec<[f32; 3]> = positions
            .par_iter()
            .zip(normals.par_iter())
            .enumerate()
            .map(|(vi, (&p, &n))| {
                // AO-modulated hemisphere ambient.
                let twist = (vi as f64 * std::f64::consts::GOLDEN_RATIO).fract() * std::f64::consts::TAU;
                let origin = p + n * eps;
                let mut occ = 0u32;
                for s in 0..samples {
                    let dir = hemisphere_dir(n, s, samples, twist);
                    if occluders.iter().any(|(_, bvh)| bvh.is_occluded(origin, dir, eps, ao_dist)) {
                        occ += 1;
                    }
                }
                let ao = 1.0 - (occ as f32 / samples as f32) * 0.85;
                let hemi = (n.z as f32) * 0.5 + 0.5;
                let mut col = [
                    amb_c[0] * amb_s * (0.45 + 0.8 * hemi) * ao * mat.base_color[0],
                    amb_c[1] * amb_s * (0.45 + 0.8 * hemi) * ao * mat.base_color[1],
                    amb_c[2] * amb_s * (0.45 + 0.8 * hemi) * ao * mat.base_color[2],
                ];

                for l in &lights {
                    let (l_dir, max_t, atten) = match l.kind {
                        LightKind::Directional => {
                            let d = -DVec3::from_array(l.direction)
                                .try_normalize()
                                .unwrap_or(DVec3::NEG_Z);
                            (d, diag * 20.0, 1.0f32)
                        }
                        _ => {
                            let lp = DVec3::from_array(l.position);
                            let delta = lp - p;
                            let dist = delta.length().max(1e-4);
                            let d = delta / dist;
                            let soft = f64::from(l.size).max(radius * 0.5);
                            let mut a = ((radius * radius * 6.0) / (dist * dist + soft * soft)) as f32;
                            if l.kind == LightKind::Spot {
                                let ldir = DVec3::from_array(l.direction)
                                    .try_normalize()
                                    .unwrap_or(DVec3::NEG_Z);
                                let cos_ang = (-d).dot(ldir);
                                let cos_out = (f64::from(l.cone_angle_deg) * 0.5).to_radians().cos();
                                let cos_in = (f64::from(l.cone_angle_deg) * 0.5 * (1.0 - f64::from(l.spot_softness))).to_radians().cos();
                                let t = ((cos_ang - cos_out) / (cos_in - cos_out).max(1e-4)).clamp(0.0, 1.0);
                                a *= (t * t * (3.0 - 2.0 * t)) as f32;
                            }
                            (d, dist, a)
                        }
                    };
                    let ndl = n.dot(l_dir).max(0.0) as f32;
                    if ndl <= 0.0 || atten <= 1e-4 {
                        continue;
                    }
                    let shadowed = occluders
                        .iter()
                        .any(|(casts_shadow, bvh)| *casts_shadow && bvh.is_occluded(origin, l_dir, eps, max_t));
                    if !shadowed {
                        let scale = l.intensity * atten * ndl / std::f32::consts::PI;
                        for k in 0..3 {
                            col[k] += l.color[k] * mat.base_color[k] * scale;
                        }
                    }
                }
                for k in 0..3 {
                    col[k] += mat.emissive_color[k] * mat.emissive_strength;
                    // Soft Reinhard clamp so baked lightmaps stay in [0, 1] displayable range.
                    col[k] = (col[k] / (1.0 + col[k])).clamp(0.0, 1.0);
                }
                col
            })
            .collect();

        for c in &colors {
            sum_lum += 0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2]);
        }
        total_verts += colors.len();
        parts[ti].mesh_mut().vertex_colors = colors;
    }

    let avg_lum = if total_verts > 0 { sum_lum / total_verts as f64 } else { 0.0 };
    Ok(serde_json::json!({
        "baked_parts": target_indices.len(),
        "vertices": total_verts,
        "samples": samples,
        "lights": lights.len(),
        "avg_luminance": (avg_lum * 10000.0).round() / 10000.0,
    }))
}

fn camera_vp_matrix(
    parts: &[Part],
    lookdev: &crate::lookdev::Lookdev,
    aspect: f64,
) -> (crate::lookdev::ResolvedCamera, glam::Mat4) {
    let cam = crate::lookdev::resolve_camera(&lookdev.camera, parts, aspect);
    let eye = DVec3::from_array(cam.eye);
    let target = DVec3::from_array(cam.target);
    let up = DVec3::from_array(cam.up);
    let (_, _, scene_center, scene_radius) = crate::lookdev::scene_bounds(parts);
    let d_eye = (eye - scene_center).length().max(scene_radius);
    let view = glam::camera::rh::view::look_at_mat4(eye.as_vec3(), target.as_vec3(), up.as_vec3());
    let proj = if cam.ortho {
        let half_h = (d_eye * (cam.fov_y_rad * 0.5).tan()) as f32;
        let half_w = half_h * aspect as f32;
        glam::camera::rh::proj::directx::orthographic(
            -half_w,
            half_w,
            -half_h,
            half_h,
            cam.near as f32,
            cam.far as f32,
        )
    } else {
        glam::camera::rh::proj::directx::perspective(
            cam.fov_y_rad as f32,
            aspect as f32,
            cam.near as f32,
            cam.far as f32,
        )
    };
    (cam, proj * view)
}

/// Projects each target part's bbox corners through the active camera VP matrix.
/// Returns `(indices_to_cull, kept_names, culled_names)`.
pub fn cull_frustum(
    parts: &[Part],
    lookdev: &crate::lookdev::Lookdev,
    target_indices: &[usize],
    margin: f64,
) -> (Vec<usize>, Vec<String>, Vec<String>) {
    let (_, vp) = camera_vp_matrix(parts, lookdev, 16.0 / 9.0);
    let m = margin as f32;

    let mut cull_idx = Vec::new();
    let mut kept = Vec::new();
    let mut culled = Vec::new();

    for &i in target_indices {
        let part = &parts[i];
        let (lo, hi) = part.bounds();
        let mut all_left = true;
        let mut all_right = true;
        let mut all_bottom = true;
        let mut all_top = true;
        let mut all_near = true;
        let mut all_far = true;
        for sx in [lo.x, hi.x] {
            for sy in [lo.y, hi.y] {
                for sz in [lo.z, hi.z] {
                    let clip = vp * glam::Vec4::new(sx as f32, sy as f32, sz as f32, 1.0);
                    let w = clip.w;
                    let bound = (1.0 + m) * w;
                    if clip.x >= -bound { all_left = false; }
                    if clip.x <= bound { all_right = false; }
                    if clip.y >= -bound { all_bottom = false; }
                    if clip.y <= bound { all_top = false; }
                    if clip.z >= -m * w { all_near = false; }
                    if clip.z <= (1.0 + m) * w { all_far = false; }
                }
            }
        }
        if all_left || all_right || all_bottom || all_top || all_near || all_far {
            cull_idx.push(i);
            culled.push(part.name.clone());
        } else {
            kept.push(part.name.clone());
        }
    }
    (cull_idx, kept, culled)
}

// --- Phase 7: Arbitrary raycast, occlusion check, camera coverage, and normal map bake ---

/// Arbitrary BVH raycast across `target_indices`, respecting `PartVisibility.ray` unless `include_hidden`.
pub fn raycast_scene_json(
    parts: &[Part],
    target_indices: &[usize],
    origin: [f64; 3],
    direction: [f64; 3],
    max_distance: Option<f64>,
    include_hidden: bool,
) -> Result<String, String> {
    let orig = DVec3::from_array(origin);
    if !orig.is_finite() {
        return Err("raycast origin must be finite".to_string());
    }
    let dir_raw = DVec3::from_array(direction);
    if !dir_raw.is_finite() {
        return Err("raycast direction must be finite".to_string());
    }
    let Some(dir) = dir_raw.try_normalize() else {
        return Err("raycast direction cannot be zero".to_string());
    };
    let max_t = match max_distance {
        Some(d) => {
            if !(d.is_finite() && d > 0.0) {
                return Err(format!("max_distance must be positive finite, got {d:?}"));
            }
            d
        }
        None => f64::INFINITY,
    };

    let mut best_t = max_t;
    let mut best: Option<(usize, DVec3, u32)> = None;
    for &i in target_indices {
        let p = &parts[i];
        if !include_hidden && !p.visibility.ray {
            continue;
        }
        let Some(bvh) = PartBvh::build(p) else { continue };
        let eps = (bvh.diag * 1e-9).max(1e-12);
        if let Some((t, n, fi, _)) = bvh.cast_closest_full(orig, dir, eps, best_t) {
            best_t = t;
            best = Some((i, n, fi));
        }
    }

    let out = match best {
        Some((pi, n, fi)) => {
            let hit_pt = orig + dir * best_t;
            serde_json::json!({
                "hit": true,
                "object": parts[pi].name,
                "point": hit_pt.to_array().map(round6),
                "normal": n.to_array().map(round6),
                "distance": round6(best_t),
                "face_index": fi,
            })
        }
        None => serde_json::json!({ "hit": false }),
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

/// Checks whether `target_indices` are visible or blocked from `camera_pos` (or resolved camera).
pub fn check_occlusion_json(
    parts: &[Part],
    lookdev: &crate::lookdev::Lookdev,
    target_indices: &[usize],
    target_name: &str,
    camera_pos: Option<[f64; 3]>,
    samples: usize,
    ignore_fx: bool,
) -> Result<String, String> {
    if target_indices.is_empty() {
        return Err("check_occlusion requires non-empty target".to_string());
    }
    if !(1..=256).contains(&samples) {
        return Err(format!("occlusion samples must be 1..=256, got {samples}"));
    }
    let eye = match camera_pos {
        Some(p) => {
            let v = DVec3::from_array(p);
            if !v.is_finite() {
                return Err("camera_pos must be finite".to_string());
            }
            v
        }
        None => DVec3::from_array(crate::lookdev::resolve_camera(&lookdev.camera, parts, 16.0 / 9.0).eye),
    };

    let target_set: std::collections::HashSet<usize> = target_indices.iter().copied().collect();
    let blockers: Vec<(usize, PartBvh)> = parts
        .iter()
        .enumerate()
        .filter(|(i, p)| !target_set.contains(i) && p.visibility.ray && (!ignore_fx || is_solid(p)))
        .filter_map(|(i, p)| PartBvh::build(p).map(|b| (i, b)))
        .collect();

    let (lo, hi) = crate::mesh::bounds(
        target_indices.iter().flat_map(|&i| parts[i].world_positions()),
    );
    let center = (lo + hi) * 0.5;
    let diag = (hi - lo).length().max(1e-5);
    let mut pts: Vec<DVec3> = Vec::with_capacity(samples);
    pts.push(center);
    if samples > 1 {
        let inset = 0.85;
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    if pts.len() >= samples {
                        break;
                    }
                    let corner = DVec3::new(
                        if sx < 0.0 { lo.x } else { hi.x },
                        if sy < 0.0 { lo.y } else { hi.y },
                        if sz < 0.0 { lo.z } else { hi.z },
                    );
                    pts.push(center + (corner - center) * inset);
                }
            }
        }
    }
    if pts.len() < samples {
        let mut all_centroids = Vec::new();
        for &ti in target_indices {
            let p = &parts[ti];
            for f in &p.mesh.faces {
                let [a, b, c] = p.corners(f);
                all_centroids.push((a + b + c) / 3.0);
            }
        }
        if !all_centroids.is_empty() {
            let need = samples - pts.len();
            for k in 0..need {
                let idx = (k * all_centroids.len()) / need;
                pts.push(all_centroids[idx]);
            }
        }
    }

    let eps = (diag * 1e-4).max(1e-6);
    let mut occluded_count = 0usize;
    let mut blocker_hits: HashMap<String, usize> = HashMap::new();
    let used = pts.len();
    for sp in pts {
        let delta = sp - eye;
        let dist = delta.length();
        if dist <= eps * 2.0 {
            continue;
        }
        let dir = delta / dist;
        let max_t = dist - eps;
        let mut best_t = max_t;
        let mut hit_name: Option<&str> = None;
        for (bi, bvh) in &blockers {
            if let Some((t, _, _, _)) = bvh.cast_closest_full(eye, dir, eps, best_t) {
                if t > eps && t < best_t {
                    best_t = t;
                    hit_name = Some(parts[*bi].name.as_str());
                }
            }
        }
        if let Some(name) = hit_name {
            occluded_count += 1;
            *blocker_hits.entry(name.to_string()).or_default() += 1;
        }
    }
    let mut blocker_names: Vec<String> = blocker_hits.into_keys().collect();
    blocker_names.sort();
    let occ_ratio = occluded_count as f64 / used.max(1) as f64;
    let out = serde_json::json!({
        "target": target_name,
        "occluded": occluded_count == used,
        "partially_occluded": occluded_count > 0 && occluded_count < used,
        "occlusion_ratio": (occ_ratio * 10000.0).round() / 10000.0,
        "visible_ratio": ((1.0 - occ_ratio) * 10000.0).round() / 10000.0,
        "samples_total": used,
        "samples_visible": used - occluded_count,
        "samples_occluded": occluded_count,
        "blockers": blocker_names,
        "camera_position": eye.to_array().map(round6),
    });
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

fn clip_poly_plane(poly: &[glam::Vec4], plane_idx: usize) -> Vec<glam::Vec4> {
    if poly.is_empty() {
        return Vec::new();
    }
    let dist = |p: glam::Vec4| -> f32 {
        match plane_idx {
            0 => p.x + p.w, // x >= -w
            1 => p.w - p.x, // x <= w
            2 => p.y + p.w, // y >= -w
            3 => p.w - p.y, // y <= w
            4 => p.z,       // z >= 0 (DirectX/wgpu clip space)
            _ => p.w - p.z, // z <= w
        }
    };
    let mut out = Vec::with_capacity(poly.len() + 1);
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let da = dist(a);
        let db = dist(b);
        let in_a = da >= 0.0;
        let in_b = db >= 0.0;
        if in_a {
            out.push(a);
        }
        if in_a != in_b {
            let denom = da - db;
            if denom.abs() > 1e-8 {
                let t = (da / denom).clamp(0.0, 1.0);
                out.push(a + (b - a) * t);
            }
        }
    }
    out
}

fn raster_tri_coverage(
    grid: &mut [bool],
    gw: usize,
    gh: usize,
    a: [f32; 2],
    b: [f32; 2],
    c: [f32; 2],
) {
    let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if area.abs() < 1e-9 {
        return;
    }
    let x0 = a[0].min(b[0]).min(c[0]).floor().max(0.0) as usize;
    let x1 = (a[0].max(b[0]).max(c[0]).ceil().max(0.0) as usize).min(gw);
    let y0 = a[1].min(b[1]).min(c[1]).floor().max(0.0) as usize;
    let y1 = (a[1].max(b[1]).max(c[1]).ceil().max(0.0) as usize).min(gh);
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let w0 = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / area;
            let w1 = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                grid[y * gw + x] = true;
            }
        }
    }
}

/// Computes exact screen coverage percentage via Sutherland-Hodgman frustum clipping + 128×72 rasterization.
pub fn get_camera_coverage_json(
    parts: &[Part],
    lookdev: &crate::lookdev::Lookdev,
    target_indices: &[usize],
    target_name: &str,
    width: Option<u32>,
    height: Option<u32>,
    method: &str,
) -> Result<String, String> {
    if target_indices.is_empty() {
        return Err("get_camera_coverage requires non-empty target".to_string());
    }
    let m_low = method.to_ascii_lowercase();
    if m_low != "bbox" && m_low != "raster" {
        return Err(format!("coverage method must be 'bbox' or 'raster', got '{method}'"));
    }
    let rw = width.unwrap_or(1280);
    let rh = height.unwrap_or(720);
    if rw == 0 || rh == 0 {
        return Err("coverage width and height must be positive".to_string());
    }
    let aspect = f64::from(rw) / f64::from(rh);
    let (_, vp) = camera_vp_matrix(parts, lookdev, aspect);

    let gw = 128usize;
    let gh = 72usize;
    let mut grid = vec![false; gw * gh];
    let mut min_ndc = [f32::INFINITY; 2];
    let mut max_ndc = [f32::NEG_INFINITY; 2];
    let mut clipped = false;
    let mut visible_verts = 0usize;
    let mut total_verts = 0usize;

    let mut tris: Vec<[glam::Vec4; 3]> = Vec::new();
    if m_low == "bbox" {
        let (lo, hi) = crate::mesh::bounds(
            target_indices.iter().flat_map(|&i| parts[i].world_positions()),
        );
        let c = [
            DVec3::new(lo.x, lo.y, lo.z),
            DVec3::new(hi.x, lo.y, lo.z),
            DVec3::new(lo.x, hi.y, lo.z),
            DVec3::new(hi.x, hi.y, lo.z),
            DVec3::new(lo.x, lo.y, hi.z),
            DVec3::new(hi.x, lo.y, hi.z),
            DVec3::new(lo.x, hi.y, hi.z),
            DVec3::new(hi.x, hi.y, hi.z),
        ];
        total_verts = 8;
        let cv: [glam::Vec4; 8] = c.map(|p| vp * glam::Vec4::new(p.x as f32, p.y as f32, p.z as f32, 1.0));
        for v in &cv {
            if v.w > 0.0 && v.x >= -v.w && v.x <= v.w && v.y >= -v.w && v.y <= v.w && v.z >= 0.0 && v.z <= v.w {
                visible_verts += 1;
            } else {
                clipped = true;
            }
        }
        let quads = [[0,2,3,1],[4,5,7,6],[0,1,5,4],[2,6,7,3],[0,4,6,2],[1,3,7,5]];
        for q in quads {
            tris.push([cv[q[0]], cv[q[1]], cv[q[2]]]);
            tris.push([cv[q[0]], cv[q[2]], cv[q[3]]]);
        }
    } else {
        for &i in target_indices {
            let p = &parts[i];
            total_verts += p.vert_count();
            for wp in p.world_positions() {
                let v = vp * glam::Vec4::new(wp.x as f32, wp.y as f32, wp.z as f32, 1.0);
                if v.w > 0.0 && v.x >= -v.w && v.x <= v.w && v.y >= -v.w && v.y <= v.w && v.z >= 0.0 && v.z <= v.w {
                    visible_verts += 1;
                } else {
                    clipped = true;
                }
            }
            for f in &p.mesh.faces {
                let cs = p.corners(f).map(|wp| vp * glam::Vec4::new(wp.x as f32, wp.y as f32, wp.z as f32, 1.0));
                tris.push(cs);
            }
        }
    }

    for tri in tris {
        let mut poly = vec![tri[0], tri[1], tri[2]];
        for plane in 0..6 {
            poly = clip_poly_plane(&poly, plane);
            if poly.len() < 3 {
                break;
            }
        }
        if poly.len() < 3 {
            continue;
        }
        let screen: Vec<[f32; 2]> = poly
            .iter()
            .map(|c| {
                let inv_w = if c.w.abs() > 1e-8 { 1.0 / c.w } else { 1.0 };
                let nx = (c.x * inv_w).clamp(-1.0, 1.0);
                let ny = (c.y * inv_w).clamp(-1.0, 1.0);
                min_ndc[0] = min_ndc[0].min(nx);
                min_ndc[1] = min_ndc[1].min(ny);
                max_ndc[0] = max_ndc[0].max(nx);
                max_ndc[1] = max_ndc[1].max(ny);
                [(nx * 0.5 + 0.5) * gw as f32, (0.5 - ny * 0.5) * gh as f32]
            })
            .collect();
        for k in 1..(screen.len() - 1) {
            raster_tri_coverage(&mut grid, gw, gh, screen[0], screen[k], screen[k + 1]);
        }
    }

    let covered = grid.iter().filter(|&&b| b).count();
    let cov_pct = 100.0 * covered as f64 / (gw * gh) as f64;
    let in_frame = covered > 0 || (min_ndc[0].is_finite() && max_ndc[0].is_finite());
    let (bbox_ndc, screen_rect) = if min_ndc[0].is_finite() {
        let x0 = ((min_ndc[0] * 0.5 + 0.5) * rw as f32).round().clamp(0.0, rw as f32) as u32;
        let x1 = ((max_ndc[0] * 0.5 + 0.5) * rw as f32).round().clamp(0.0, rw as f32) as u32;
        let y0 = ((0.5 - max_ndc[1] * 0.5) * rh as f32).round().clamp(0.0, rh as f32) as u32;
        let y1 = ((0.5 - min_ndc[1] * 0.5) * rh as f32).round().clamp(0.0, rh as f32) as u32;
        (
            serde_json::json!({
                "min": [(min_ndc[0] * 10000.0).round() / 10000.0, (min_ndc[1] * 10000.0).round() / 10000.0],
                "max": [(max_ndc[0] * 10000.0).round() / 10000.0, (max_ndc[1] * 10000.0).round() / 10000.0],
            }),
            serde_json::json!([x0, y0, x1, y1]),
        )
    } else {
        (serde_json::Value::Null, serde_json::json!([0, 0, 0, 0]))
    };

    serde_json::to_string(&serde_json::json!({
        "target": target_name,
        "method": m_low,
        "coverage_pct": (cov_pct * 1000.0).round() / 1000.0,
        "in_frame": in_frame,
        "clipped": clipped,
        "bbox_ndc": bbox_ndc,
        "screen_rect_px": screen_rect,
        "width": rw,
        "height": rh,
        "visible_vertices": visible_verts,
        "total_vertices": total_verts,
    }))
    .map_err(|e| e.to_string())
}

/// `rayon`-parallelized UV rasterizer + `PartBvh` cage raycast normal map baker with gutter dilation.
#[allow(clippy::too_many_arguments)]
pub fn bake_normal_map(
    parts: &[Part],
    low_indices: &[usize],
    high_indices: &[usize],
    low_name: &str,
    high_name: &str,
    out_path: &str,
    width: u32,
    height: u32,
    max_ray_dist: Option<f64>,
    cage_dist: Option<f64>,
    space: &str,
) -> Result<String, String> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::{ExtendedColorType, ImageEncoder};
    use rayon::prelude::*;

    if !(16..=2048).contains(&width) || !(16..=2048).contains(&height) {
        return Err(format!("normal map resolution must be 16..=2048, got {width}x{height}"));
    }
    let sp_low = space.to_ascii_lowercase();
    if sp_low != "tangent" && sp_low != "world" {
        return Err(format!("bake space must be 'tangent' or 'world', got '{space}'"));
    }
    if low_indices.is_empty() || high_indices.is_empty() {
        return Err("bake_normal_map requires non-empty low_target and high_target".to_string());
    }
    for &li in low_indices {
        let lp = &parts[li];
        if lp.mesh.uvs.len() != lp.vert_count() || lp.mesh.uvs.is_empty() {
            return Err(format!(
                "low_target part '{}' has no UVs; run auto_uv_unwrap() first",
                lp.name
            ));
        }
    }

    let (lo, hi) = crate::mesh::bounds(
        low_indices
            .iter()
            .chain(high_indices.iter())
            .flat_map(|&i| parts[i].world_positions()),
    );
    let diag = (hi - lo).length().max(1e-5);
    let cage = match cage_dist {
        Some(c) if c.is_finite() && c >= 0.0 => c,
        Some(c) => return Err(format!("cage_dist must be finite non-negative, got {c:?}")),
        None => diag * 0.05,
    };
    let max_d = match max_ray_dist {
        Some(d) if d.is_finite() && d > 0.0 => d,
        Some(d) => return Err(format!("max_ray_dist must be positive finite, got {d:?}")),
        None => diag * 0.25,
    };

    // Build BVHs and interpolated smooth normals for high-poly targets.
    struct HighTarget {
        bvh: PartBvh,
        face_normals: Vec<[glam::Vec3; 3]>,
    }
    let highs: Vec<HighTarget> = high_indices
        .iter()
        .filter_map(|&hi_i| {
            let p = &parts[hi_i];
            let bvh = PartBvh::build(p)?;
            let face_normals = crate::mesh::compute_part_normals(p);
            Some(HighTarget { bvh, face_normals })
        })
        .collect();
    if highs.is_empty() {
        return Err("high_target has no valid triangles".to_string());
    }

    struct LowTri {
        p: [DVec3; 3],
        n: [DVec3; 3],
        uv_px: [[f64; 2]; 3],
        t: DVec3,
        b: DVec3,
        area: f64,
        y0: usize,
        y1: usize,
    }
    let wf = f64::from(width);
    let hf = f64::from(height);
    let mut low_tris = Vec::new();
    let mut row_buckets: Vec<Vec<usize>> = vec![Vec::new(); height as usize];

    for &li in low_indices {
        let lp = &parts[li];
        let l_nrms = crate::mesh::compute_part_normals(lp);
        for (fi, f) in lp.mesh.faces.iter().enumerate() {
            let p = lp.corners(f);
            let n = l_nrms[fi].map(|v| v.as_dvec3());
            let uv0 = lp.mesh.uvs[f[0] as usize];
            let uv1 = lp.mesh.uvs[f[1] as usize];
            let uv2 = lp.mesh.uvs[f[2] as usize];
            let uv_px = [
                [f64::from(uv0[0]) * wf, (1.0 - f64::from(uv0[1])) * hf],
                [f64::from(uv1[0]) * wf, (1.0 - f64::from(uv1[1])) * hf],
                [f64::from(uv2[0]) * wf, (1.0 - f64::from(uv2[1])) * hf],
            ];
            let area = (uv_px[1][0] - uv_px[0][0]) * (uv_px[2][1] - uv_px[0][1])
                - (uv_px[1][1] - uv_px[0][1]) * (uv_px[2][0] - uv_px[0][0]);
            if area.abs() < 1e-8 {
                continue;
            }
            let face_n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            let du1 = f64::from(uv1[0] - uv0[0]);
            let dv1 = f64::from(uv1[1] - uv0[1]);
            let du2 = f64::from(uv2[0] - uv0[0]);
            let dv2 = f64::from(uv2[1] - uv0[1]);
            let det = du1 * dv2 - du2 * dv1;
            let e1 = p[1] - p[0];
            let e2 = p[2] - p[0];
            let t = if det.abs() > 1e-8 {
                ((e1 * dv2 - e2 * dv1) / det).try_normalize()
            } else {
                None
            }
            .unwrap_or_else(|| {
                let ref_up = if face_n.z.abs() > 0.9 { DVec3::X } else { DVec3::Z };
                ref_up.cross(face_n).normalize_or_zero()
            });
            let handedness = if det < 0.0 { -1.0 } else { 1.0 };
            let t_ortho = (t - face_n * t.dot(face_n)).try_normalize().unwrap_or(DVec3::X);
            let b_ortho = (face_n.cross(t_ortho) * handedness).normalize_or_zero();

            let y0 = uv_px[0][1].min(uv_px[1][1]).min(uv_px[2][1]).floor().max(0.0) as usize;
            let y1 = (uv_px[0][1].max(uv_px[1][1]).max(uv_px[2][1]).ceil().max(0.0) as usize)
                .min(height as usize);
            if y0 >= y1 {
                continue;
            }
            let tid = low_tris.len();
            low_tris.push(LowTri { p, n, uv_px, t: t_ortho, b: b_ortho, area, y0, y1 });
            for bucket in &mut row_buckets[y0..y1] {
                bucket.push(tid);
            }
        }
    }

    let bg_rgb: [u8; 3] = if sp_low == "tangent" { [128, 128, 255] } else { [128, 128, 128] };
    let wi = width as usize;
    let hi_u = height as usize;
    let mut rgb = vec![0u8; wi * hi_u * 3];
    let mut valid = vec![false; wi * hi_u];
    let mut hit_flags = vec![false; wi * hi_u];

    let eps = (diag * 1e-7).max(1e-9);
    let ray_len = cage + max_d;

    rgb.par_chunks_mut(wi * 3)
        .zip(valid.par_chunks_mut(wi))
        .zip(hit_flags.par_chunks_mut(wi))
        .enumerate()
        .for_each(|(y, ((row_rgb, row_valid), row_hit))| {
            for px in row_rgb.as_chunks_mut::<3>().0 {
                px.copy_from_slice(&bg_rgb);
            }
            let py = y as f64 + 0.5;
            for &tid in &row_buckets[y] {
                let lt = &low_tris[tid];
                if y < lt.y0 || y >= lt.y1 {
                    continue;
                }
                let x0 = lt.uv_px[0][0].min(lt.uv_px[1][0]).min(lt.uv_px[2][0]).floor().max(0.0) as usize;
                let x1 = (lt.uv_px[0][0].max(lt.uv_px[1][0]).max(lt.uv_px[2][0]).ceil().max(0.0) as usize).min(wi);
                let [a, b, c] = lt.uv_px;
                for x in x0..x1 {
                    if row_valid[x] {
                        continue;
                    }
                    let px = x as f64 + 0.5;
                    let w0 = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / lt.area;
                    let w1 = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / lt.area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    let pos = lt.p[0] * w0 + lt.p[1] * w1 + lt.p[2] * w2;
                    let n_low = (lt.n[0] * w0 + lt.n[1] * w1 + lt.n[2] * w2)
                        .try_normalize()
                        .unwrap_or(DVec3::Z);
                    let ray_orig = pos + n_low * cage;
                    let ray_dir = -n_low;

                    let mut best_dist = f64::INFINITY;
                    let mut hit_n = n_low;
                    let mut got_hit = false;
                    for ht in &highs {
                        if let Some((t, _tn, fi, bw)) =
                            ht.bvh.cast_closest_full(ray_orig, ray_dir, eps, ray_len)
                        {
                            if t < best_dist {
                                best_dist = t;
                                let fnrms = ht.face_normals[fi as usize];
                                let interp = fnrms[0].as_dvec3() * bw[0]
                                    + fnrms[1].as_dvec3() * bw[1]
                                    + fnrms[2].as_dvec3() * bw[2];
                                hit_n = interp.try_normalize().unwrap_or(_tn);
                                got_hit = true;
                            }
                        }
                    }

                    let enc_n = if sp_low == "tangent" {
                        let t_o = (lt.t - n_low * lt.t.dot(n_low)).try_normalize().unwrap_or(lt.t);
                        let b_raw = n_low.cross(t_o);
                        let b_sign = if b_raw.dot(lt.b) < 0.0 { -1.0 } else { 1.0 };
                        let b_o = (b_raw * b_sign).try_normalize().unwrap_or(lt.b);
                        DVec3::new(hit_n.dot(t_o), hit_n.dot(b_o), hit_n.dot(n_low))
                            .try_normalize()
                            .unwrap_or(DVec3::Z)
                    } else {
                        hit_n
                    };

                    row_rgb[x * 3] = ((enc_n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    row_rgb[x * 3 + 1] = ((enc_n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    row_rgb[x * 3 + 2] = ((enc_n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    row_valid[x] = true;
                    row_hit[x] = got_hit;
                }
            }
        });

    let baked_pixels = valid.iter().filter(|&&v| v).count();
    let hit_pixels = hit_flags.iter().filter(|&&v| v).count();

    // 6-pass gutter dilation into empty UV seam margins.
    let mut cur_rgb = rgb;
    let mut cur_valid = valid;
    let mut next_rgb = cur_rgb.clone();
    let mut next_valid = cur_valid.clone();
    for _ in 0..6 {
        let mut expanded = false;
        for y in 0..hi_u {
            for x in 0..wi {
                let idx = y * wi + x;
                if cur_valid[idx] {
                    continue;
                }
                let mut sr = 0u32;
                let mut sg = 0u32;
                let mut sb = 0u32;
                let mut cnt = 0u32;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 { continue; }
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        if nx >= 0 && ny >= 0 && nx < wi as isize && ny < hi_u as isize {
                            let ni = ny as usize * wi + nx as usize;
                            if cur_valid[ni] {
                                sr += u32::from(cur_rgb[ni * 3]);
                                sg += u32::from(cur_rgb[ni * 3 + 1]);
                                sb += u32::from(cur_rgb[ni * 3 + 2]);
                                cnt += 1;
                            }
                        }
                    }
                }
                if let (Some(r), Some(g), Some(b)) = (
                    sr.checked_div(cnt),
                    sg.checked_div(cnt),
                    sb.checked_div(cnt),
                ) {
                    next_rgb[idx * 3] = r as u8;
                    next_rgb[idx * 3 + 1] = g as u8;
                    next_rgb[idx * 3 + 2] = b as u8;
                    next_valid[idx] = true;
                    expanded = true;
                }
            }
        }
        cur_rgb.copy_from_slice(&next_rgb);
        cur_valid.copy_from_slice(&next_valid);
        if !expanded {
            break;
        }
    }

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
    .write_image(&cur_rgb, width, height, ExtendedColorType::Rgb8)
    .map_err(|e| format!("cannot write '{out_path}': {e}"))?;

    let total_px = (wi * hi_u).max(1) as f64;
    let cov = 100.0 * baked_pixels as f64 / total_px;
    serde_json::to_string(&serde_json::json!({
        "type": "bake_normal_map",
        "path": out_path,
        "low_target": low_name,
        "high_target": high_name,
        "width": width,
        "height": height,
        "space": sp_low,
        "cage_dist": cage,
        "max_ray_dist": max_d,
        "baked_pixels": baked_pixels,
        "hit_pixels": hit_pixels,
        "coverage_pct": (cov * 1000.0).round() / 1000.0,
    }))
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

        let plane = Part::new(
            "open_plane".to_string(),
            vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(1.0, 0.0, 0.0),
                DVec3::new(1.0, 1.0, 0.0),
                DVec3::new(0.0, 1.0, 0.0),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        );
        let report = min_wall_thickness(std::slice::from_ref(&plane));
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

        let mut touch = cuboid("touch".to_string(), 1.0, 1.0, 1.0);
        transform(std::slice::from_mut(&mut touch), &[0], &Transform::Translate(DVec3::new(1.0, 0.0, 0.0)));
        let tch = measure_clearance(&[a.clone(), touch], "a", &[0], "touch", &[1]).unwrap();
        assert!(!tch.colliding);
        assert_eq!(tch.distance, 0.0);

        let mut ov = cuboid("ov".to_string(), 1.0, 1.0, 1.0);
        transform(std::slice::from_mut(&mut ov), &[0], &Transform::Translate(DVec3::new(0.5, 0.0, 0.0)));
        let hit = measure_clearance(&[a.clone(), ov], "a", &[0], "ov", &[1]).unwrap();
        assert!(hit.colliding);
        assert_eq!(hit.distance, 0.0);

        let outer = hollow_box("outer", 4.0, 0.2);
        let solid_inner = cuboid("inner".to_string(), 4.0, 4.0, 4.0);
        let enc = measure_clearance(&[outer, solid_inner], "outer", &[0], "inner", &[1]).unwrap();
        assert!(enc.colliding);
        assert_eq!(enc.distance, 0.0);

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

        let (hz, n) = raycast_surface_z(std::slice::from_ref(&terrain), &[0], 0.0, 0.0).expect("should hit center");
        assert!((hz - 1.1).abs() < 1e-5, "expected ~1.1, got {hz}");
        assert!(n[2] > 0.9, "normal should face upward: {n:?}");
        let expected_n = DVec3::new(-0.08, -0.04, 1.0).normalize();
        assert!((DVec3::from_array(n) - expected_n).length() < 1e-4, "{n:?} vs {expected_n:?}");
        assert!(raycast_surface_z(&[terrain], &[0], 9.0, 0.0).is_none());
    }

    #[test]
    fn closest_point_watertight_bake_ao_lighting_and_cull_frustum() {
        let b = cuboid("hero".into(), 2.0, 2.0, 2.0);
        let cp: serde_json::Value = serde_json::from_str(
            &closest_point_on_target_json(std::slice::from_ref(&b), &[0], DVec3::new(3.0, 0.0, 0.0)).unwrap(),
        )
        .unwrap();
        assert!((cp["distance"].as_f64().unwrap() - 2.0).abs() < 1e-5);
        assert!((cp["point"][0].as_f64().unwrap() - 1.0).abs() < 1e-5);

        let wt: serde_json::Value =
            serde_json::from_str(&check_watertight_json(std::slice::from_ref(&b), &[0]).unwrap()).unwrap();
        assert_eq!(wt["watertight"], true);
        assert_eq!(wt["open_edges_total"], 0);

        let mut parts = vec![b.clone(), cuboid("cap".into(), 2.0, 2.0, 0.5)];
        parts[1].translate_by(DVec3::new(0.0, 0.0, 1.25));
        let ao_res = bake_ao(&mut parts, &[0], 16, Some(2.0), 1.0, false).unwrap();
        assert!(ao_res["vertices"].as_u64().unwrap() == 8);
        assert_eq!(parts[0].mesh.vertex_ao.len(), 8);

        let ld = crate::lookdev::Lookdev::default();
        let lt_res = bake_lighting(&mut parts, &ld, &[0], 8).unwrap();
        assert_eq!(parts[0].mesh.vertex_colors.len(), 8);
        assert!(lt_res["avg_luminance"].as_f64().unwrap() > 0.0);

        let mut ld_cam = crate::lookdev::Lookdev::default();
        ld_cam.camera.position = Some([0.0, -5.0, 0.0]);
        ld_cam.camera.target = Some([0.0, 0.0, 0.0]);
        let mut far = cuboid("offcam".into(), 1.0, 1.0, 1.0);
        far.translate_by(DVec3::new(50.0, 0.0, 0.0));
        let (_, kept, culled) = cull_frustum(&[b, far], &ld_cam, &[0, 1], 0.0);
        assert!(kept.contains(&"hero".to_string()));
        assert!(culled.contains(&"offcam".to_string()));
    }

    #[test]
    fn raycast_occlusion_coverage_and_bake_normal_map() {
        let mut hero = cuboid("hero".into(), 2.0, 2.0, 2.0);
        let mut wall = cuboid("wall".into(), 4.0, 0.4, 4.0);
        wall.translate_by(DVec3::new(0.0, -3.0, 0.0));
        let mut ld = crate::lookdev::Lookdev::default();
        ld.camera.position = Some([0.0, -6.0, 0.0]);
        ld.camera.target = Some([0.0, 0.0, 0.0]);

        // Ray hits wall first; with wall visibility.ray = false, ray hits hero!
        let r1: serde_json::Value = serde_json::from_str(
            &raycast_scene_json(&[hero.clone(), wall.clone()], &[0, 1], [0.0, -6.0, 0.0], [0.0, 1.0, 0.0], None, false).unwrap(),
        )
        .unwrap();
        assert_eq!(r1["hit"], true);
        assert_eq!(r1["object"], "wall");
        assert!(r1["face_index"].is_u64());

        let occ1: serde_json::Value = serde_json::from_str(
            &check_occlusion_json(&[hero.clone(), wall.clone()], &ld, &[0], "hero", Some([0.0, -6.0, 0.0]), 9, true).unwrap(),
        )
        .unwrap();
        assert_eq!(occ1["occluded"], true);
        assert_eq!(occ1["blockers"], serde_json::json!(["wall"]));

        wall.visibility.ray = false;
        let r2: serde_json::Value = serde_json::from_str(
            &raycast_scene_json(&[hero.clone(), wall.clone()], &[0, 1], [0.0, -6.0, 0.0], [0.0, 1.0, 0.0], None, false).unwrap(),
        )
        .unwrap();
        assert_eq!(r2["object"], "hero");
        let occ2: serde_json::Value = serde_json::from_str(
            &check_occlusion_json(&[hero.clone(), wall], &ld, &[0], "hero", Some([0.0, -6.0, 0.0]), 9, true).unwrap(),
        )
        .unwrap();
        assert_eq!(occ2["occluded"], false);

        let cov_b: serde_json::Value = serde_json::from_str(
            &get_camera_coverage_json(&[hero.clone()], &ld, &[0], "hero", Some(320), Some(180), "bbox").unwrap(),
        )
        .unwrap();
        let cov_r: serde_json::Value = serde_json::from_str(
            &get_camera_coverage_json(&[hero.clone()], &ld, &[0], "hero", Some(320), Some(180), "raster").unwrap(),
        )
        .unwrap();
        assert!(cov_b["coverage_pct"].as_f64().unwrap() > 1.0 && cov_b["coverage_pct"].as_f64().unwrap() <= 100.0);
        assert!(cov_r["coverage_pct"].as_f64().unwrap() > 1.0 && cov_r["coverage_pct"].as_f64().unwrap() <= 100.0);
        assert_eq!(cov_b["in_frame"], true);

        // Bake tangent-space normal map from smoothed high-poly sphere/cube onto UV-unwrapped box.
        crate::mesh::auto_uv_unwrap(&mut hero, "box", 1.0).unwrap();
        let (high, _) = crate::mesh::subdivide_smooth(&cuboid("hi".into(), 2.2, 2.2, 2.2), 2).unwrap();
        let dir = std::env::temp_dir().join(format!("nullmesh_bnrm_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let out_png = dir.join("nrm.png");
        let bm: serde_json::Value = serde_json::from_str(
            &bake_normal_map(
                &[hero, high],
                &[0],
                &[1],
                "hero",
                "hi",
                out_png.to_str().unwrap(),
                64,
                64,
                Some(1.0),
                Some(0.3),
                "tangent",
            )
            .unwrap(),
        )
        .unwrap();
        assert!(bm["baked_pixels"].as_u64().unwrap() > 100);
        assert!(bm["hit_pixels"].as_u64().unwrap() > 50);
        let img = image::ImageReader::open(&out_png).unwrap().decode().unwrap().to_rgb8();
        let varied = img.pixels().any(|p| (p[0] as i32 - 128).abs() > 8 || (p[1] as i32 - 128).abs() > 8);
        assert!(varied, "expected baked tangent-space normals to vary across curved high-poly surface");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
