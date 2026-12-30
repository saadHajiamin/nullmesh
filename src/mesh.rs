//! Indexed triangle meshes, primitives, transforms and analysis.
//! Lengths are in scene units, Z is up, faces wind counter-clockwise seen from outside.

use crate::csg;
use crate::lookdev::{Lookdev, Material, PartRole};
use glam::{DQuat, DVec3, EulerRot};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;
use std::sync::Arc;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshData {
    pub positions: Vec<DVec3>,
    pub faces: Vec<[u32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub vertex_colors: Vec<[f32; 3]>,
    pub vertex_ao: Vec<f32>,
    pub edge_wear: Vec<f32>,
}

#[derive(Clone)]
pub struct Part {
    pub name: String,
    pub mesh: Arc<MeshData>,
    pub material: Material,
    pub pivot: Option<[f64; 3]>,
    pub parent: Option<String>,
    pub tags: Vec<String>,
    pub instance_of: Option<String>,
    pub instance_offset: [f64; 3],
}

impl Part {
    pub fn new(name: String, positions: Vec<DVec3>, faces: Vec<[u32; 3]>) -> Self {
        Self {
            name,
            mesh: Arc::new(MeshData {
                positions,
                faces,
                ..Default::default()
            }),
            material: Material::default(),
            pivot: None,
            parent: None,
            tags: Vec::new(),
            instance_of: None,
            instance_offset: [0.0; 3],
        }
    }

    pub fn from_mesh_data(name: String, mesh: MeshData, material: Material) -> Self {
        Self {
            name,
            mesh: Arc::new(mesh),
            material,
            pivot: None,
            parent: None,
            tags: Vec::new(),
            instance_of: None,
            instance_offset: [0.0; 3],
        }
    }

    #[inline]
    pub fn pos(&self, idx: u32) -> DVec3 {
        self.mesh.positions[idx as usize] + DVec3::from_array(self.instance_offset)
    }

    #[inline]
    pub fn corners(&self, f: &[u32; 3]) -> [DVec3; 3] {
        f.map(|i| self.pos(i))
    }

    pub fn world_positions(&self) -> impl Iterator<Item = DVec3> + '_ {
        let off = DVec3::from_array(self.instance_offset);
        self.mesh.positions.iter().map(move |&p| p + off)
    }

    pub fn bounds(&self) -> (DVec3, DVec3) {
        bounds(self.world_positions())
    }

    pub fn vert_count(&self) -> usize {
        self.mesh.positions.len()
    }

    pub fn face_count(&self) -> usize {
        self.mesh.faces.len()
    }

    #[cfg(test)]
    pub fn mesh_ptr(&self) -> *const MeshData {
        Arc::as_ptr(&self.mesh)
    }

    /// Copy-on-write mutable access; bakes `instance_offset` into vertices and detaches `instance_of`.
    pub fn mesh_mut(&mut self) -> &mut MeshData {
        let off = DVec3::from_array(self.instance_offset);
        let m = Arc::make_mut(&mut self.mesh);
        if off.length_squared() > 0.0 {
            for p in &mut m.positions {
                *p += off;
            }
            self.instance_offset = [0.0; 3];
        }
        self.instance_of = None;
        m
    }

    /// Copies material and metadata (pivot, parent, tags) from `src`.
    pub fn with_meta_from(mut self, src: &Part) -> Self {
        self.material = src.material.clone();
        self.pivot = src.pivot;
        self.parent = src.parent.clone();
        self.tags = src.tags.clone();
        self
    }

    /// Translates the part without breaking `Arc<MeshData>` sharing.
    pub fn translate_by(&mut self, delta: DVec3) {
        if self.instance_of.is_some() || Arc::strong_count(&self.mesh) > 1 {
            self.instance_offset[0] += delta.x;
            self.instance_offset[1] += delta.y;
            self.instance_offset[2] += delta.z;
            if let Some(ref mut piv) = self.pivot {
                piv[0] += delta.x;
                piv[1] += delta.y;
                piv[2] += delta.z;
            }
        } else {
            let m = Arc::make_mut(&mut self.mesh);
            for p in &mut m.positions {
                *p += delta;
            }
            if let Some(ref mut piv) = self.pivot {
                piv[0] += delta.x;
                piv[1] += delta.y;
                piv[2] += delta.z;
            }
        }
    }
}

pub fn bounds(points: impl Iterator<Item = DVec3>) -> (DVec3, DVec3) {
    points.fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}

/// Validates and builds a `MeshData` from raw Python-supplied arrays.
pub fn validate_raw_mesh(
    positions: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    uvs: Option<Vec<[f32; 2]>>,
    vertex_colors: Option<Vec<[f32; 3]>>,
    vertex_ao: Option<Vec<f32>>,
    edge_wear: Option<Vec<f32>>,
) -> Result<MeshData, String> {
    if positions.is_empty() {
        return Err("mesh positions cannot be empty".to_string());
    }
    if faces.is_empty() {
        return Err("mesh faces cannot be empty".to_string());
    }
    let mut pos = Vec::with_capacity(positions.len());
    for (i, p) in positions.into_iter().enumerate() {
        let v = DVec3::from_array(p);
        if !v.is_finite() {
            return Err(format!("non-finite position at vertex {i}: {p:?}"));
        }
        pos.push(v);
    }
    let n_verts = pos.len();
    for (fi, f) in faces.iter().enumerate() {
        for &idx in f {
            if idx as usize >= n_verts {
                return Err(format!(
                    "face {fi} index {idx} out of range for {n_verts} vertices"
                ));
            }
        }
    }
    let uvs_out = match uvs {
        Some(u) if !u.is_empty() => {
            if u.len() != n_verts {
                return Err(format!("uvs length {} != vertex count {n_verts}", u.len()));
            }
            if u.iter().any(|uv| !uv[0].is_finite() || !uv[1].is_finite()) {
                return Err("uvs contain non-finite values".to_string());
            }
            u
        }
        _ => Vec::new(),
    };
    let vcol_out = match vertex_colors {
        Some(c) if !c.is_empty() => {
            if c.len() != n_verts {
                return Err(format!(
                    "vertex_colors length {} != vertex count {n_verts}",
                    c.len()
                ));
            }
            if c.iter().any(|rgb| rgb.iter().any(|v| !v.is_finite())) {
                return Err("vertex_colors contain non-finite values".to_string());
            }
            c
        }
        _ => Vec::new(),
    };
    let ao_out = match vertex_ao {
        Some(a) if !a.is_empty() => {
            if a.len() != n_verts {
                return Err(format!("vertex_ao length {} != vertex count {n_verts}", a.len()));
            }
            if a.iter().any(|v| !v.is_finite()) {
                return Err("vertex_ao contains non-finite values".to_string());
            }
            a
        }
        _ => Vec::new(),
    };
    let wear_out = match edge_wear {
        Some(w) if !w.is_empty() => {
            if w.len() != n_verts {
                return Err(format!("edge_wear length {} != vertex count {n_verts}", w.len()));
            }
            if w.iter().any(|v| !v.is_finite()) {
                return Err("edge_wear contains non-finite values".to_string());
            }
            w
        }
        _ => Vec::new(),
    };
    Ok(MeshData {
        positions: pos,
        faces,
        uvs: uvs_out,
        vertex_colors: vcol_out,
        vertex_ao: ao_out,
        edge_wear: wear_out,
    })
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
    Part::new(name, positions, faces)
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
    Part::new(name, positions, faces)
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
        faces.push([t1, t0, b0]);
        faces.push([t1, b0, b1]);
        faces.push([bot_center, b1, b0]);
    }

    Ok(Part::new(name, positions, faces))
}

pub enum Transform {
    Translate(DVec3),
    /// Euler degrees, applied X then Y then Z about the pivot.
    Rotate(DVec3),
    Scale(DVec3),
}

/// Rotation and scale pivot on the combined bounding-box center of the targets.
pub fn transform(parts: &mut [Part], targets: &[usize], t: &Transform) {
    if let Transform::Translate(v) = *t {
        for &i in targets {
            parts[i].translate_by(v);
        }
        return;
    }
    let (lo, hi) = bounds(targets.iter().flat_map(|&i| parts[i].world_positions()));
    let pivot = (lo + hi) * 0.5;
    for &i in targets {
        let m = parts[i].mesh_mut();
        for p in &mut m.positions {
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

/// Count directed edges missing a unique twin or appearing more than once.
pub fn count_open_edges(part: &Part) -> usize {
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for &[a, b, c] in &part.mesh.faces {
        for edge in [(a, b), (b, c), (c, a)] {
            *edges.entry(edge).or_default() += 1;
        }
    }
    let raw_open = edges
        .iter()
        .filter(|&(&(a, b), &count)| count != 1 || edges.get(&(b, a)) != Some(&1))
        .count();
    if raw_open == 0 || part.mesh.uvs.is_empty() {
        return raw_open;
    }
    let (lo, hi) = part.bounds();
    let scale = 1.0 / ((hi - lo).length().max(1e-6) * 1e-8);
    let q = |idx: u32| -> [i64; 3] {
        let p = part.pos(idx);
        [
            (p.x * scale).round() as i64,
            (p.y * scale).round() as i64,
            (p.z * scale).round() as i64,
        ]
    };
    let mut q_edges: HashMap<([i64; 3], [i64; 3]), u32> = HashMap::new();
    for &[a, b, c] in &part.mesh.faces {
        let (qa, qb, qc) = (q(a), q(b), q(c));
        for e in [(qa, qb), (qb, qc), (qc, qa)] {
            if e.0 != e.1 {
                *q_edges.entry(e).or_default() += 1;
            }
        }
    }
    q_edges
        .iter()
        .filter(|&(&(a, b), &count)| count != 1 || q_edges.get(&(b, a)) != Some(&1))
        .count()
}

/// Closed and consistently oriented: every directed edge occurs once and has one twin.
pub fn is_watertight(part: &Part) -> bool {
    !part.mesh.faces.is_empty() && count_open_edges(part) == 0
}

/// Surface area sum of all triangles.
pub fn surface_area(part: &Part) -> f64 {
    part.mesh
        .faces
        .iter()
        .map(|f| {
            let [a, b, c] = part.corners(f);
            0.5 * (b - a).cross(c - a).length()
        })
        .sum()
}

/// Signed volume and volume centroid (divergence theorem).
pub fn mass(part: &Part) -> (f64, DVec3) {
    let (lo, hi) = part.bounds();
    let origin = (lo + hi) * 0.5;
    let (mut volume, mut moment) = (0.0, DVec3::ZERO);
    for f in &part.mesh.faces {
        let [a, b, c] = part.corners(f).map(|p| p - origin);
        let v = a.dot(b.cross(c)) / 6.0;
        volume += v;
        moment += (a + b + c) * (v / 4.0);
    }
    let centroid = if volume.abs() > 1e-15 { origin + moment / volume } else { origin };
    (volume, centroid)
}

/// (separate bodies, sealed cavities), from the connected components of the faces.
pub fn shells(part: &Part) -> (usize, usize) {
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let mut parent: Vec<u32> = (0..part.mesh.positions.len() as u32).collect();
    for &[a, b, c] in &part.mesh.faces {
        let ra = root(&mut parent, a);
        for other in [b, c] {
            let r = root(&mut parent, other);
            parent[r as usize] = ra;
        }
    }
    let (lo, hi) = part.bounds();
    let origin = (lo + hi) * 0.5;
    let mut volumes: HashMap<u32, f64> = HashMap::new();
    for face in &part.mesh.faces {
        let [a, b, c] = part.corners(face).map(|p| p - origin);
        *volumes.entry(root(&mut parent, face[0])).or_default() += a.dot(b.cross(c)) / 6.0;
    }
    (
        volumes.values().filter(|v| **v > 0.0).count(),
        volumes.values().filter(|v| **v < 0.0).count(),
    )
}

/// Returns `(open_edges, bodies, cavities, genus)`.
pub fn part_topology_details(part: &Part) -> (usize, usize, usize, i32) {
    let open = count_open_edges(part);
    let (bodies, cavities) = shells(part);
    let genus = match csg::to_manifold(part) {
        Ok(m) if !m.is_empty() => m.genus(),
        _ => {
            let mut edges = HashSet::new();
            let mut verts = HashSet::new();
            for &[a, b, c] in &part.mesh.faces {
                verts.insert(a);
                verts.insert(b);
                verts.insert(c);
                for (u, w) in [(a, b), (b, c), (c, a)] {
                    edges.insert(if u <= w { (u, w) } else { (w, u) });
                }
            }
            let chi = verts.len() as i32 - edges.len() as i32 + part.mesh.faces.len() as i32;
            let comps = (bodies + cavities).max(1) as i32;
            comps - chi / 2
        }
    };
    (open, bodies, cavities, genus)
}

/// Area-weighted smooth per-vertex normals.
pub fn compute_vertex_normals(part: &Part) -> Vec<DVec3> {
    let mut normals = vec![DVec3::ZERO; part.mesh.positions.len()];
    for f in &part.mesh.faces {
        let [a, b, c] = part.corners(f);
        let n = (b - a).cross(c - a);
        for &vi in f {
            normals[vi as usize] += n;
        }
    }
    for n in &mut normals {
        *n = n.try_normalize().unwrap_or(DVec3::Z);
    }
    normals
}

/// Computes dihedral-angle edge wear mask in `[0, 1]` per vertex (0 on flat, 1 on >= 90 deg creases).
pub fn compute_edge_wear_per_vertex(part: &Part) -> Vec<f32> {
    let mut wear = vec![0.0f32; part.mesh.positions.len()];
    let mut edge_normals: HashMap<(u32, u32), Vec<DVec3>> = HashMap::new();
    for f in &part.mesh.faces {
        let [a, b, c] = part.corners(f);
        let Some(n) = (b - a).cross(c - a).try_normalize() else { continue };
        for (u, w) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            let key = if u <= w { (u, w) } else { (w, u) };
            edge_normals.entry(key).or_default().push(n);
        }
    }
    let start_rad = 22.0_f64.to_radians();
    let full_rad = 88.0_f64.to_radians();
    for ((u, w), ns) in edge_normals {
        let mut val = 0.0f32;
        if ns.len() == 1 {
            val = 0.7;
        } else {
            let mut min_dot = 1.0f64;
            for i in 0..ns.len() {
                for j in (i + 1)..ns.len() {
                    min_dot = min_dot.min(ns[i].dot(ns[j]));
                }
            }
            let angle = min_dot.clamp(-1.0, 1.0).acos();
            if angle > start_rad {
                val = ((angle - start_rad) / (full_rad - start_rad)).clamp(0.0, 1.0) as f32;
            }
        }
        if val > 0.0 {
            wear[u as usize] = wear[u as usize].max(val);
            wear[w as usize] = wear[w as usize].max(val);
        }
    }
    wear
}

/// Real Loop smooth subdivision (`levels` in `1..=3`), preserving manifold watertightness.
pub fn subdivide_smooth(part: &Part, levels: u32) -> Result<(Part, serde_json::Value), String> {
    if !(1..=3).contains(&levels) {
        return Err(format!("subdivide levels must be 1..=3, got {levels}"));
    }
    let faces_before = part.face_count();
    let verts_before = part.vert_count();
    let max_faces = 250_000usize;
    let predicted = faces_before.saturating_mul(1usize << (levels * 2));
    if predicted > max_faces {
        return Err(format!(
            "subdivide_smooth({levels}) would produce ~{predicted} faces (limit {max_faces})"
        ));
    }

    let mut pos: Vec<DVec3> = part.world_positions().collect();
    let mut faces: Vec<[u32; 3]> = part.mesh.faces.clone();
    let has_uv = part.mesh.uvs.len() == part.mesh.positions.len() && !part.mesh.uvs.is_empty();
    let mut uvs: Vec<[f32; 2]> = if has_uv { part.mesh.uvs.clone() } else { Vec::new() };
    let has_vc =
        part.mesh.vertex_colors.len() == part.mesh.positions.len() && !part.mesh.vertex_colors.is_empty();
    let mut vcols: Vec<[f32; 3]> = if has_vc { part.mesh.vertex_colors.clone() } else { Vec::new() };
    let has_ao = part.mesh.vertex_ao.len() == part.mesh.positions.len() && !part.mesh.vertex_ao.is_empty();
    let mut vao: Vec<f32> = if has_ao { part.mesh.vertex_ao.clone() } else { Vec::new() };

    for _ in 0..levels {
        let n_orig = pos.len();
        let mut adj_verts: Vec<HashSet<u32>> = vec![HashSet::new(); n_orig];
        // edge -> list of opposite vertices (1 = boundary, 2 = interior)
        let mut edge_opps: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for &[a, b, c] in &faces {
            adj_verts[a as usize].insert(b);
            adj_verts[a as usize].insert(c);
            adj_verts[b as usize].insert(a);
            adj_verts[b as usize].insert(c);
            adj_verts[c as usize].insert(a);
            adj_verts[c as usize].insert(b);
            for (u, w, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                let key = if u <= w { (u, w) } else { (w, u) };
                edge_opps.entry(key).or_default().push(opp);
            }
        }

        // Collect boundary neighbors per vertex.
        let mut boundary_nbrs: Vec<Vec<u32>> = vec![Vec::new(); n_orig];
        for (&(u, w), opps) in &edge_opps {
            if opps.len() == 1 {
                boundary_nbrs[u as usize].push(w);
                boundary_nbrs[w as usize].push(u);
            }
        }

        // Loop/Warren updated positions for existing vertices.
        let mut new_pos: Vec<DVec3> = Vec::with_capacity(n_orig + edge_opps.len());
        for vi in 0..n_orig {
            let v = pos[vi];
            if boundary_nbrs[vi].len() == 2 {
                let p0 = pos[boundary_nbrs[vi][0] as usize];
                let p1 = pos[boundary_nbrs[vi][1] as usize];
                new_pos.push(v * 0.75 + (p0 + p1) * 0.125);
            } else {
                let n = adj_verts[vi].len();
                if n == 0 {
                    new_pos.push(v);
                } else {
                    let beta = if n == 3 { 3.0 / 16.0 } else { 3.0 / (8.0 * n as f64) };
                    let sum: DVec3 = adj_verts[vi].iter().map(|&nb| pos[nb as usize]).sum();
                    new_pos.push(v * (1.0 - n as f64 * beta) + sum * beta);
                }
            }
        }

        let mut new_uvs = uvs.clone();
        let mut new_vcols = vcols.clone();
        let mut new_vao = vao.clone();

        // Odd edge midpoint vertices.
        let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::with_capacity(edge_opps.len());
        for (&(u, w), opps) in &edge_opps {
            let p_u = pos[u as usize];
            let p_w = pos[w as usize];
            let mid_p = if opps.len() == 2 {
                (p_u + p_w) * 0.375 + (pos[opps[0] as usize] + pos[opps[1] as usize]) * 0.125
            } else {
                (p_u + p_w) * 0.5
            };
            let id = new_pos.len() as u32;
            new_pos.push(mid_p);
            if has_uv {
                let a = uvs[u as usize];
                let b = uvs[w as usize];
                new_uvs.push([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]);
            }
            if has_vc {
                let a = vcols[u as usize];
                let b = vcols[w as usize];
                new_vcols.push([
                    (a[0] + b[0]) * 0.5,
                    (a[1] + b[1]) * 0.5,
                    (a[2] + b[2]) * 0.5,
                ]);
            }
            if has_ao {
                new_vao.push((vao[u as usize] + vao[w as usize]) * 0.5);
            }
            edge_mid.insert((u, w), id);
        }

        let mid_of = |u: u32, w: u32| -> u32 {
            let key = if u <= w { (u, w) } else { (w, u) };
            edge_mid[&key]
        };

        let mut new_faces = Vec::with_capacity(faces.len() * 4);
        for &[a, b, c] in &faces {
            let ab = mid_of(a, b);
            let bc = mid_of(b, c);
            let ca = mid_of(c, a);
            new_faces.push([a, ab, ca]);
            new_faces.push([b, bc, ab]);
            new_faces.push([c, ca, bc]);
            new_faces.push([ab, bc, ca]);
        }

        pos = new_pos;
        faces = new_faces;
        uvs = new_uvs;
        vcols = new_vcols;
        vao = new_vao;
    }

    let out = Part::from_mesh_data(
        part.name.clone(),
        MeshData {
            positions: pos,
            faces,
            uvs,
            vertex_colors: vcols,
            vertex_ao: vao,
            edge_wear: Vec::new(),
        },
        part.material.clone(),
    )
    .with_meta_from(part);
    let stats = serde_json::json!({
        "part": out.name,
        "levels": levels,
        "vertices_before": verts_before,
        "vertices_after": out.vert_count(),
        "faces_before": faces_before,
        "faces_after": out.face_count(),
        "watertight": is_watertight(&out),
    });
    Ok((out, stats))
}

/// Converts unique edges of `part` into closed tubular solid struts.
pub fn add_wireframe_mesh(
    part: &Part,
    radius: f64,
    name: String,
    segments: u32,
) -> Result<Part, String> {
    if !(radius.is_finite() && radius > 0.0) {
        return Err(format!("wireframe radius must be positive and finite, got {radius:?}"));
    }
    if !(3..=32).contains(&segments) {
        return Err(format!("wireframe segments must be 3..=32, got {segments}"));
    }
    let mut edges: HashSet<(u32, u32)> = HashSet::new();
    for &[a, b, c] in &part.mesh.faces {
        for (u, w) in [(a, b), (b, c), (c, a)] {
            edges.insert(if u <= w { (u, w) } else { (w, u) });
        }
    }
    if edges.is_empty() {
        return Err(format!("part '{}' has no edges for wireframe", part.name));
    }
    if edges.len() > 8000 {
        return Err(format!(
            "wireframe edge count {} exceeds 8000 limit; decimate '{}' first",
            edges.len(),
            part.name
        ));
    }

    let n = segments as usize;
    let mut positions = Vec::with_capacity(edges.len() * (2 * n + 2));
    let mut faces = Vec::with_capacity(edges.len() * (4 * n));

    for (u, w) in edges {
        let a = part.pos(u);
        let b = part.pos(w);
        let delta = b - a;
        let len = delta.length();
        if len <= 1e-12 {
            continue;
        }
        let dir = delta / len;
        let up_ref = if dir.z.abs() > 0.9 { DVec3::X } else { DVec3::Z };
        let t = up_ref.cross(dir).normalize();
        let bit = dir.cross(t).normalize();

        let base = positions.len() as u32;
        for end in [a - dir * (radius * 0.2), b + dir * (radius * 0.2)] {
            for i in 0..segments {
                let ang = TAU * f64::from(i) / f64::from(segments);
                positions.push(end + (t * ang.cos() + bit * ang.sin()) * radius);
            }
        }
        positions.push(a - dir * (radius * 0.2));
        positions.push(b + dir * (radius * 0.2));

        let ns = segments;
        for i in 0..ns {
            let j = (i + 1) % ns;
            faces.push([base + i, base + j, base + ns + j]);
            faces.push([base + i, base + ns + j, base + ns + i]);
            faces.push([base + 2 * ns, base + j, base + i]);
            faces.push([base + 2 * ns + 1, base + ns + i, base + ns + j]);
        }
    }

    Ok(Part::new(name, positions, faces))
}

/// Auto UV unwrap: `"box"` (triplanar dominant-normal split), `"planar"` (XY), or `"cylindrical"`.
pub fn auto_uv_unwrap(part: &mut Part, method: &str, scale: f64) -> Result<serde_json::Value, String> {
    if !(scale.is_finite() && scale > 0.0) {
        return Err(format!("UV scale must be positive and finite, got {scale:?}"));
    }
    let m_low = method.to_ascii_lowercase();
    let (lo, hi) = part.bounds();
    let span = (hi - lo).max(DVec3::splat(1e-6));
    let center = (lo + hi) * 0.5;
    let s = scale as f32;

    match m_low.as_str() {
        "box" => {
            // Split vertices across triangles so orthogonal box faces never stretch or smear seams.
            let old = part.mesh_mut();
            let old_pos = std::mem::take(&mut old.positions);
            let old_faces = std::mem::take(&mut old.faces);
            let old_vc = std::mem::take(&mut old.vertex_colors);
            let old_ao = std::mem::take(&mut old.vertex_ao);
            let old_wear = std::mem::take(&mut old.edge_wear);
            let has_vc = old_vc.len() == old_pos.len() && !old_vc.is_empty();
            let has_ao = old_ao.len() == old_pos.len() && !old_ao.is_empty();
            let has_wear = old_wear.len() == old_pos.len() && !old_wear.is_empty();

            let mut new_pos = Vec::with_capacity(old_faces.len() * 3);
            let mut new_faces = Vec::with_capacity(old_faces.len());
            let mut new_uvs = Vec::with_capacity(old_faces.len() * 3);
            let mut new_vc = if has_vc { Vec::with_capacity(old_faces.len() * 3) } else { Vec::new() };
            let mut new_ao = if has_ao { Vec::with_capacity(old_faces.len() * 3) } else { Vec::new() };
            let mut new_wear = if has_wear { Vec::with_capacity(old_faces.len() * 3) } else { Vec::new() };

            for &[a, b, c] in &old_faces {
                let pa = old_pos[a as usize];
                let pb = old_pos[b as usize];
                let pc = old_pos[c as usize];
                let n = (pb - pa).cross(pc - pa).normalize_or_zero().abs();
                let base = new_pos.len() as u32;
                for &vi in &[a, b, c] {
                    let p = old_pos[vi as usize];
                    let q = p - lo;
                    let uv = if n.x >= n.y && n.x >= n.z {
                        [(q.y / span.y) as f32 * s, (q.z / span.z) as f32 * s]
                    } else if n.y >= n.z {
                        [(q.x / span.x) as f32 * s, (q.z / span.z) as f32 * s]
                    } else {
                        [(q.x / span.x) as f32 * s, (q.y / span.y) as f32 * s]
                    };
                    new_pos.push(p);
                    new_uvs.push(uv);
                    if has_vc {
                        new_vc.push(old_vc[vi as usize]);
                    }
                    if has_ao {
                        new_ao.push(old_ao[vi as usize]);
                    }
                    if has_wear {
                        new_wear.push(old_wear[vi as usize]);
                    }
                }
                new_faces.push([base, base + 1, base + 2]);
            }
            old.positions = new_pos;
            old.faces = new_faces;
            old.uvs = new_uvs;
            old.vertex_colors = new_vc;
            old.vertex_ao = new_ao;
            old.edge_wear = new_wear;
        }
        "planar" => {
            let m = part.mesh_mut();
            m.uvs = m
                .positions
                .iter()
                .map(|p| {
                    let q = *p - lo;
                    [(q.x / span.x) as f32 * s, (q.y / span.y) as f32 * s]
                })
                .collect();
        }
        "cylindrical" => {
            let m = part.mesh_mut();
            let old_pos = std::mem::take(&mut m.positions);
            let old_faces = std::mem::take(&mut m.faces);
            let old_vc = std::mem::take(&mut m.vertex_colors);
            let old_ao = std::mem::take(&mut m.vertex_ao);
            let old_wear = std::mem::take(&mut m.edge_wear);
            let has_vc = old_vc.len() == old_pos.len() && !old_vc.is_empty();
            let has_ao = old_ao.len() == old_pos.len() && !old_ao.is_empty();
            let has_wear = old_wear.len() == old_pos.len() && !old_wear.is_empty();

            let base_uv: Vec<[f32; 2]> = old_pos
                .iter()
                .map(|p| {
                    let u = ((p.y - center.y).atan2(p.x - center.x) / TAU + 0.5) as f32;
                    let v = ((p.z - lo.z) / span.z) as f32;
                    [u, v]
                })
                .collect();
            let mut new_pos = old_pos;
            let mut new_uvs: Vec<[f32; 2]> = base_uv.iter().map(|uv| [uv[0] * s, uv[1] * s]).collect();
            let mut new_vc = old_vc;
            let mut new_ao = old_ao;
            let mut new_wear = old_wear;
            let mut new_faces = Vec::with_capacity(old_faces.len());
            for &[a, b, c] in &old_faces {
                let ua = base_uv[a as usize][0];
                let ub = base_uv[b as usize][0];
                let uc = base_uv[c as usize][0];
                let max_u = ua.max(ub).max(uc);
                let min_u = ua.min(ub).min(uc);
                if max_u - min_u > 0.5 {
                    let mut tri = [a, b, c];
                    for v_idx in &mut tri {
                        let u0 = base_uv[*v_idx as usize][0];
                        if u0 < 0.5 {
                            let clone_idx = new_pos.len() as u32;
                            new_pos.push(new_pos[*v_idx as usize]);
                            new_uvs.push([(u0 + 1.0) * s, base_uv[*v_idx as usize][1] * s]);
                            if has_vc {
                                new_vc.push(new_vc[*v_idx as usize]);
                            }
                            if has_ao {
                                new_ao.push(new_ao[*v_idx as usize]);
                            }
                            if has_wear {
                                new_wear.push(new_wear[*v_idx as usize]);
                            }
                            *v_idx = clone_idx;
                        }
                    }
                    new_faces.push(tri);
                } else {
                    new_faces.push([a, b, c]);
                }
            }
            m.positions = new_pos;
            m.faces = new_faces;
            m.uvs = new_uvs;
            m.vertex_colors = new_vc;
            m.vertex_ao = new_ao;
            m.edge_wear = new_wear;
        }
        other => {
            return Err(format!(
                "unknown UV unwrap method '{other}'; available: box, planar, cylindrical"
            ));
        }
    }

    Ok(serde_json::json!({
        "part": part.name,
        "method": m_low,
        "scale": scale,
        "vertex_count": part.vert_count(),
        "face_count": part.face_count(),
    }))
}

#[derive(Serialize)]
pub struct Bbox {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub size: [f64; 3],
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
    let volumes: Vec<f64> = parts.iter().map(|p| mass(p).0).collect();
    let mut checked = 0;
    'pairs: for i in 0..parts.len() {
        if parts[i].material.role != PartRole::Solid {
            continue;
        }
        for j in i + 1..parts.len() {
            if parts[j].material.role != PartRole::Solid {
                continue;
            }
            let overlap = boxes[i].1.min(boxes[j].1) - boxes[i].0.max(boxes[j].0);
            if overlap.min_element() <= 1e-9 {
                continue;
            }
            let shared = csg::shared_volume(&parts[i], &parts[j]);
            let min_vol = volumes[i].min(volumes[j]).max(0.0);
            if shared > 0.0 && shared > min_vol * 1e-6 {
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
        let (lo, hi) = bounds(parts.iter().flat_map(|p| p.world_positions()));
        Bbox { min: round3(lo), max: round3(hi), size: round3(hi - lo) }
    });

    Stats {
        parts: parts.iter().map(|p| p.name.clone()).collect(),
        bbox,
        volume: round_significant(volume),
        center_of_mass: (volume.abs() > 1e-15).then(|| round3(moment / volume)),
        vertex_count: parts.iter().map(Part::vert_count).sum(),
        face_count: parts.iter().map(Part::face_count).sum(),
        watertight: !parts.is_empty() && parts.iter().all(is_watertight),
        warnings,
    }
}

// --- Full-fidelity JSON scene serialization preserving Arc<MeshData> sharing ---

#[derive(Serialize, Deserialize)]
struct SerMeshData {
    positions: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    #[serde(default)]
    uvs: Vec<[f32; 2]>,
    #[serde(default)]
    vertex_colors: Vec<[f32; 3]>,
    #[serde(default)]
    vertex_ao: Vec<f32>,
    #[serde(default)]
    edge_wear: Vec<f32>,
}

#[derive(Serialize, Deserialize)]
struct SerPart {
    name: String,
    mesh_id: usize,
    material: Material,
    #[serde(default)]
    pivot: Option<[f64; 3]>,
    #[serde(default)]
    parent: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    instance_of: Option<String>,
    #[serde(default)]
    instance_offset: [f64; 3],
}

#[derive(Serialize, Deserialize)]
struct SerScene {
    #[serde(default = "default_ser_version")]
    version: u32,
    meshes: Vec<SerMeshData>,
    parts: Vec<SerPart>,
    lookdev: Lookdev,
    #[serde(default = "default_extra_json")]
    extra_json: String,
}

fn default_ser_version() -> u32 {
    1
}
fn default_extra_json() -> String {
    "{}".to_string()
}

pub fn scene_to_json(parts: &[Part], lookdev: &Lookdev, extra_json: &str) -> Result<String, String> {
    let mut ptr_to_id: HashMap<usize, usize> = HashMap::new();
    let mut meshes: Vec<SerMeshData> = Vec::new();
    let mut ser_parts: Vec<SerPart> = Vec::with_capacity(parts.len());

    for p in parts {
        let ptr = Arc::as_ptr(&p.mesh) as usize;
        let mesh_id = match ptr_to_id.get(&ptr) {
            Some(&id) => id,
            None => {
                let id = meshes.len();
                meshes.push(SerMeshData {
                    positions: p.mesh.positions.iter().map(|v| v.to_array()).collect(),
                    faces: p.mesh.faces.clone(),
                    uvs: p.mesh.uvs.clone(),
                    vertex_colors: p.mesh.vertex_colors.clone(),
                    vertex_ao: p.mesh.vertex_ao.clone(),
                    edge_wear: p.mesh.edge_wear.clone(),
                });
                ptr_to_id.insert(ptr, id);
                id
            }
        };
        ser_parts.push(SerPart {
            name: p.name.clone(),
            mesh_id,
            material: p.material.clone(),
            pivot: p.pivot,
            parent: p.parent.clone(),
            tags: p.tags.clone(),
            instance_of: p.instance_of.clone(),
            instance_offset: p.instance_offset,
        });
    }

    let doc = SerScene {
        version: 1,
        meshes,
        parts: ser_parts,
        lookdev: lookdev.clone(),
        extra_json: if extra_json.trim().is_empty() {
            "{}".to_string()
        } else {
            extra_json.to_string()
        },
    };
    serde_json::to_string(&doc).map_err(|e| e.to_string())
}

pub fn scene_from_json(json_str: &str) -> Result<(Vec<Part>, Lookdev, String), String> {
    let doc: SerScene =
        serde_json::from_str(json_str).map_err(|e| format!("invalid scene JSON: {e}"))?;
    let mut arcs: Vec<Arc<MeshData>> = Vec::with_capacity(doc.meshes.len());
    for m in doc.meshes {
        let data = validate_raw_mesh(
            m.positions,
            m.faces,
            (!m.uvs.is_empty()).then_some(m.uvs),
            (!m.vertex_colors.is_empty()).then_some(m.vertex_colors),
            (!m.vertex_ao.is_empty()).then_some(m.vertex_ao),
            (!m.edge_wear.is_empty()).then_some(m.edge_wear),
        )?;
        arcs.push(Arc::new(data));
    }
    let mut parts = Vec::with_capacity(doc.parts.len());
    for sp in doc.parts {
        let mesh = arcs
            .get(sp.mesh_id)
            .ok_or_else(|| format!("part '{}' references missing mesh_id {}", sp.name, sp.mesh_id))?
            .clone();
        if !sp.instance_offset.iter().all(|v| v.is_finite()) {
            return Err(format!("part '{}' has non-finite instance_offset", sp.name));
        }
        parts.push(Part {
            name: sp.name,
            mesh,
            material: sp.material,
            pivot: sp.pivot,
            parent: sp.parent,
            tags: sp.tags,
            instance_of: sp.instance_of,
            instance_offset: sp.instance_offset,
        });
    }
    let extra_val: serde_json::Value = serde_json::from_str(&doc.extra_json)
        .map_err(|e| format!("invalid extra_json in scene JSON: {e}"))?;
    if !extra_val.is_object() {
        return Err("extra_json must be a JSON object".to_string());
    }
    Ok((parts, doc.lookdev, doc.extra_json))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyze_ignores_fx_overlap_but_warns_solid_overlap() {
        let solid_a = cuboid("a".into(), 2.0, 2.0, 2.0);
        let mut fx_part = cuboid("beam".into(), 2.0, 2.0, 2.0);
        fx_part.material.role = PartRole::Fx;
        let stats_fx = analyze(&[solid_a.clone(), fx_part]);
        assert!(
            stats_fx.warnings.iter().all(|w| !w.contains("intersect")),
            "FX overlap should not warn: {:?}",
            stats_fx.warnings
        );

        let mut solid_b = cuboid("b".into(), 2.0, 2.0, 2.0);
        solid_b.translate_by(DVec3::new(0.5, 0.0, 0.0));
        let stats_solid = analyze(&[solid_a, solid_b]);
        assert!(
            stats_solid.warnings.iter().any(|w| w.contains("intersect")),
            "Solid overlap should warn: {:?}",
            stats_solid.warnings
        );
    }

    #[test]
    fn instance_clone_shares_arc_and_cow_separates() {
        let a = cuboid("src".into(), 1.0, 1.0, 1.0);
        let mut b = a.clone();
        b.name = "inst".into();
        b.instance_of = Some("src".into());
        b.translate_by(DVec3::new(3.0, 0.0, 0.0));
        assert!(std::ptr::eq(a.mesh_ptr(), b.mesh_ptr()));
        assert!((b.bounds().0.x - 2.5).abs() < 1e-9);

        // Mutating b triggers copy-on-write and preserves world offset.
        b.mesh_mut().positions[0].z -= 1.0;
        assert!(!std::ptr::eq(a.mesh_ptr(), b.mesh_ptr()));
        assert!((b.bounds().0.x - 2.5).abs() < 1e-9);
        assert!(b.instance_of.is_none());
    }

    #[test]
    fn subdivide_smooth_increases_faces_and_stays_watertight() {
        let b = cuboid("cube".into(), 2.0, 2.0, 2.0);
        let (sub, stats) = subdivide_smooth(&b, 2).unwrap();
        assert_eq!(sub.face_count(), 12 * 16);
        assert!(is_watertight(&sub));
        assert_eq!(stats["watertight"], true);
        // Smoothed cube shrinks slightly inside original corners.
        let (lo, hi) = sub.bounds();
        assert!(hi.x < 1.0 && lo.x > -1.0);
    }

    #[test]
    fn auto_uv_unwrap_box_planar_cylindrical() {
        let mut b = cuboid("u".into(), 2.0, 2.0, 2.0);
        auto_uv_unwrap(&mut b, "box", 1.0).unwrap();
        assert_eq!(b.mesh.uvs.len(), b.mesh.positions.len());
        assert_eq!(b.vert_count(), 36); // split per triangle for crisp seams

        let mut p = cuboid("p".into(), 2.0, 2.0, 2.0);
        auto_uv_unwrap(&mut p, "planar", 2.0).unwrap();
        assert_eq!(p.mesh.uvs.len(), 8);

        let mut c = cylinder("c".into(), 1.0, 2.0, 16);
        auto_uv_unwrap(&mut c, "cylindrical", 1.0).unwrap();
        assert_eq!(c.mesh.uvs.len(), c.mesh.positions.len());
        assert!(auto_uv_unwrap(&mut c, "magic", 1.0).is_err());
    }

    #[test]
    fn wireframe_mesh_builds_solid_struts() {
        let b = cuboid("frame_src".into(), 2.0, 2.0, 2.0);
        let wf = add_wireframe_mesh(&b, 0.05, "wf".into(), 6).unwrap();
        assert!(wf.face_count() > 100);
        assert!(is_watertight(&wf));
    }

    #[test]
    fn scene_json_roundtrip_preserves_shared_arc_and_attrs() {
        let mut a = cuboid("a".into(), 1.0, 2.0, 3.0);
        auto_uv_unwrap(&mut a, "box", 1.0).unwrap();
        a.tags = vec!["hero".into()];
        let mut b = a.clone();
        b.name = "b".into();
        b.instance_of = Some("a".into());
        b.parent = Some("a".into());
        b.translate_by(DVec3::new(5.0, 0.0, 0.0));
        let ld = Lookdev::default();
        let js = scene_to_json(&[a, b], &ld, r#"{"rig":{"bones":[]}}"#).unwrap();
        let (parts, ld2, extra) = scene_from_json(&js).unwrap();
        assert_eq!(parts.len(), 2);
        assert!(std::ptr::eq(parts[0].mesh_ptr(), parts[1].mesh_ptr()));
        assert_eq!(parts[0].mesh.uvs.len(), parts[0].vert_count());
        assert_eq!(parts[1].parent.as_deref(), Some("a"));
        assert_eq!(parts[1].instance_of.as_deref(), Some("a"));
        assert!((parts[1].bounds().0.x - 4.5).abs() < 1e-9);
        assert_eq!(ld2.lights.len(), ld.lights.len());
        assert!(extra.contains("rig"));
    }
}
