//! Indexed triangle meshes, primitives, transforms and analysis.
//! Lengths are in scene units, Z is up, faces wind counter-clockwise seen from outside.

use crate::csg;
use crate::lookdev::{Lookdev, Material, PartRole};
use glam::{DQuat, DVec3, EulerRot};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;
use std::sync::Arc;

fn default_vis_true() -> bool {
    true
}
fn default_shading_mode() -> String {
    "auto".to_string()
}
fn default_auto_smooth_deg() -> f32 {
    35.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartVisibility {
    #[serde(default = "default_vis_true")]
    pub viewport: bool,
    #[serde(default = "default_vis_true")]
    pub render: bool,
    #[serde(default = "default_vis_true")]
    pub shadow: bool,
    #[serde(default = "default_vis_true")]
    pub ray: bool,
}

impl Default for PartVisibility {
    fn default() -> Self {
        Self {
            viewport: true,
            render: true,
            shadow: true,
            ray: true,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshData {
    pub positions: Vec<DVec3>,
    pub faces: Vec<[u32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub vertex_colors: Vec<[f32; 3]>,
    pub vertex_ao: Vec<f32>,
    pub edge_wear: Vec<f32>,
    pub face_materials: Vec<u16>,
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
    pub material_slots: Vec<Material>,
    pub shading_mode: String,
    pub auto_smooth_angle_deg: f32,
    pub visibility: PartVisibility,
    pub shadow_catcher: bool,
    pub holdout: bool,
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
            material_slots: Vec::new(),
            shading_mode: default_shading_mode(),
            auto_smooth_angle_deg: default_auto_smooth_deg(),
            visibility: PartVisibility::default(),
            shadow_catcher: false,
            holdout: false,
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
            material_slots: Vec::new(),
            shading_mode: default_shading_mode(),
            auto_smooth_angle_deg: default_auto_smooth_deg(),
            visibility: PartVisibility::default(),
            shadow_catcher: false,
            holdout: false,
        }
    }

    /// Returns the material bound to `slot` (0 = primary `self.material`, k >= 1 = `self.material_slots[k - 1]`).
    pub fn slot_material(&self, slot: u16) -> &Material {
        if slot == 0 {
            &self.material
        } else {
            self.material_slots
                .get(slot as usize - 1)
                .unwrap_or(&self.material)
        }
    }

    /// Assigns `mat` to `face_indices` in a material slot, returning the slot index (`>= 1`).
    pub fn assign_material_slot(&mut self, face_indices: &[usize], mat: Material) -> Result<u16, String> {
        if face_indices.is_empty() {
            return Err("assign_material_slot requires at least one face index".to_string());
        }
        let n_faces = self.face_count();
        for &fi in face_indices {
            if fi >= n_faces {
                return Err(format!(
                    "face index {fi} out of range for part '{}' ({n_faces} faces)",
                    self.name
                ));
            }
        }
        let slot = if let Some(pos) = self.material_slots.iter().position(|m| *m == mat) {
            (pos + 1) as u16
        } else {
            if self.material_slots.len() >= u16::MAX as usize {
                return Err("part exceeds maximum material slot count (65535)".to_string());
            }
            self.material_slots.push(mat);
            self.material_slots.len() as u16
        };
        let m = self.mesh_mut();
        if m.face_materials.len() != n_faces {
            m.face_materials = vec![0u16; n_faces];
        }
        for &fi in face_indices {
            m.face_materials[fi] = slot;
        }
        Ok(slot)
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

    /// Copies material and metadata (pivot, parent, tags, shading, visibility) from `src`.
    pub fn with_meta_from(mut self, src: &Part) -> Self {
        self.material = src.material.clone();
        self.pivot = src.pivot;
        self.parent = src.parent.clone();
        self.tags = src.tags.clone();
        self.shading_mode = src.shading_mode.clone();
        self.auto_smooth_angle_deg = src.auto_smooth_angle_deg;
        self.visibility = src.visibility;
        self.shadow_catcher = src.shadow_catcher;
        self.holdout = src.holdout;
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
    face_materials: Option<Vec<u16>>,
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
    let n_faces = faces.len();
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
    let fm_out = match face_materials {
        Some(fm) if !fm.is_empty() => {
            if fm.len() != n_faces {
                return Err(format!(
                    "face_materials length {} != face count {n_faces}",
                    fm.len()
                ));
            }
            fm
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
        face_materials: fm_out,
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
    let cols = res_x
        .checked_add(1)
        .ok_or_else(|| "terrain res_x overflow".to_string())?;
    let rows = res_y
        .checked_add(1)
        .ok_or_else(|| "terrain res_y overflow".to_string())?;
    let expected = cols
        .checked_mul(rows)
        .ok_or_else(|| "terrain grid size overflow".to_string())?;
    if heights.len() != expected {
        return Err(format!(
            "terrain heights length {} does not match grid {cols}x{rows} ({expected})",
            heights.len()
        ));
    }
    let vert_cap = res_x
        .checked_add(res_y)
        .and_then(|s| s.checked_mul(2))
        .and_then(|s| expected.checked_add(s))
        .and_then(|s| s.checked_add(1))
        .ok_or_else(|| "terrain vertex count overflow".to_string())?;
    if vert_cap > u32::MAX as usize {
        return Err(format!("terrain vertex count {vert_cap} exceeds u32::MAX"));
    }
    let face_cap = res_x
        .checked_mul(res_y)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| {
            res_x
                .checked_add(res_y)
                .and_then(|s| s.checked_mul(6))
                .and_then(|s| n.checked_add(s))
        })
        .ok_or_else(|| "terrain face count overflow".to_string())?;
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

    let mut positions = Vec::with_capacity(vert_cap);
    for j in 0..rows {
        let y = y0 + dy * j as f64;
        for i in 0..cols {
            let x = x0 + dx * i as f64;
            positions.push(DVec3::new(x, y, heights[j * cols + i]));
        }
    }

    let top_idx = |i: usize, j: usize| -> u32 { (j * cols + i) as u32 };
    let mut faces = Vec::with_capacity(face_cap);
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

/// Rotation and scale pivot on `part.pivot` when transforming a single target,
/// or on the combined bounding-box center for multi-target transforms (updating stored pivots).
pub fn transform(parts: &mut [Part], targets: &[usize], t: &Transform) {
    if let Transform::Translate(v) = *t {
        for &i in targets {
            parts[i].translate_by(v);
        }
        return;
    }
    let (lo, hi) = bounds(targets.iter().flat_map(|&i| parts[i].world_positions()));
    let pivot = if targets.len() == 1 {
        parts[targets[0]]
            .pivot
            .map(DVec3::from_array)
            .unwrap_or((lo + hi) * 0.5)
    } else {
        (lo + hi) * 0.5
    };
    let map_pt = |p: DVec3| -> DVec3 {
        match *t {
            Transform::Translate(v) => p + v,
            Transform::Scale(s) => pivot + (p - pivot) * s,
            Transform::Rotate(deg) => {
                let q = DQuat::from_euler(
                    EulerRot::ZYX,
                    deg.z.to_radians(),
                    deg.y.to_radians(),
                    deg.x.to_radians(),
                );
                pivot + q * (p - pivot)
            }
        }
    };
    for &i in targets {
        let m = parts[i].mesh_mut();
        for p in &mut m.positions {
            *p = map_pt(*p);
        }
        if let Some(ref mut piv) = parts[i].pivot {
            *piv = map_pt(DVec3::from_array(*piv)).to_array();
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
        let p = part.pos(idx) - lo;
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
    let has_fm = part.mesh.face_materials.len() == part.mesh.faces.len() && !part.mesh.face_materials.is_empty();
    let mut fms: Vec<u16> = if has_fm { part.mesh.face_materials.clone() } else { Vec::new() };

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
        let mut new_fms = if has_fm { Vec::with_capacity(faces.len() * 4) } else { Vec::new() };
        for (fi, &[a, b, c]) in faces.iter().enumerate() {
            let ab = mid_of(a, b);
            let bc = mid_of(b, c);
            let ca = mid_of(c, a);
            new_faces.push([a, ab, ca]);
            new_faces.push([b, bc, ab]);
            new_faces.push([c, ca, bc]);
            new_faces.push([ab, bc, ca]);
            if has_fm {
                let slot = fms[fi];
                new_fms.extend_from_slice(&[slot, slot, slot, slot]);
            }
        }

        pos = new_pos;
        faces = new_faces;
        uvs = new_uvs;
        vcols = new_vcols;
        vao = new_vao;
        fms = new_fms;
    }

    let mut out = Part::from_mesh_data(
        part.name.clone(),
        MeshData {
            positions: pos,
            faces,
            uvs,
            vertex_colors: vcols,
            vertex_ao: vao,
            edge_wear: Vec::new(),
            face_materials: fms,
        },
        part.material.clone(),
    )
    .with_meta_from(part);
    out.material_slots = part.material_slots.clone();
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

/// Computes per-face-corner shading normals honoring `part.shading_mode`:
/// `"flat"`, `"smooth"`, `"auto"` (crease-angle split using `auto_smooth_angle_deg`),
/// or `"weighted"` (interior-angle × face-area weighted normals).
pub fn compute_part_normals(part: &Part) -> Vec<[glam::Vec3; 3]> {
    use glam::Vec3;
    let n_faces = part.face_count();
    let mode = part.shading_mode.to_ascii_lowercase();
    let mut face_raw: Vec<DVec3> = Vec::with_capacity(n_faces);
    let mut face_unit: Vec<DVec3> = Vec::with_capacity(n_faces);
    let mut face_area: Vec<f64> = Vec::with_capacity(n_faces);
    let mut adj: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();

    for (fi, f) in part.mesh.faces.iter().enumerate() {
        let [a, b, c] = part.corners(f);
        let raw = (b - a).cross(c - a);
        let double_a = raw.length();
        let unit = if double_a > 1e-18 { raw / double_a } else { DVec3::ZERO };
        face_raw.push(raw);
        face_unit.push(unit);
        face_area.push(0.5 * double_a);
        if unit.length_squared() > 0.0 {
            for (k, &vi) in f.iter().enumerate() {
                adj.entry(vi).or_default().push((fi, k));
            }
        }
    }

    if mode == "flat" {
        return face_unit
            .into_iter()
            .map(|u| {
                let n = if u.length_squared() > 0.0 { u.as_vec3() } else { Vec3::Z };
                [n; 3]
            })
            .collect();
    }

    if mode == "weighted" {
        let mut vert_n = vec![DVec3::ZERO; part.vert_count()];
        for (fi, f) in part.mesh.faces.iter().enumerate() {
            let nf = face_unit[fi];
            let area = face_area[fi];
            if nf.length_squared() == 0.0 || area <= 0.0 {
                continue;
            }
            let pts = part.corners(f);
            for k in 0..3 {
                let p = pts[k];
                let e1 = (pts[(k + 1) % 3] - p).normalize_or_zero();
                let e2 = (pts[(k + 2) % 3] - p).normalize_or_zero();
                let angle = e1.dot(e2).clamp(-1.0, 1.0).acos();
                vert_n[f[k] as usize] += nf * (angle * area);
            }
        }
        return part
            .mesh
            .faces
            .iter()
            .enumerate()
            .map(|(fi, f)| {
                let nf = face_unit[fi];
                [0, 1, 2].map(|k| {
                    vert_n[f[k] as usize]
                        .try_normalize()
                        .or_else(|| nf.try_normalize())
                        .unwrap_or(DVec3::Z)
                        .as_vec3()
                })
            })
            .collect();
    }

    if mode == "smooth" {
        let mut vert_n = vec![DVec3::ZERO; part.vert_count()];
        for (fi, f) in part.mesh.faces.iter().enumerate() {
            for &vi in f {
                vert_n[vi as usize] += face_raw[fi];
            }
        }
        return part
            .mesh
            .faces
            .iter()
            .enumerate()
            .map(|(fi, f)| {
                let nf = face_unit[fi];
                [0, 1, 2].map(|k| {
                    vert_n[f[k] as usize]
                        .try_normalize()
                        .or_else(|| nf.try_normalize())
                        .unwrap_or(DVec3::Z)
                        .as_vec3()
                })
            })
            .collect();
    }

    // Default: "auto" crease-angle split normals using part.auto_smooth_angle_deg.
    let cos_crease = f64::from(part.auto_smooth_angle_deg.clamp(0.0, 180.0))
        .to_radians()
        .cos();
    part.mesh
        .faces
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            let nf = face_unit[fi];
            if nf.length_squared() == 0.0 {
                return [Vec3::Z; 3];
            }
            let mut corner_n = [Vec3::Z; 3];
            for (k, &vi) in f.iter().enumerate() {
                let mut sum = DVec3::ZERO;
                if let Some(list) = adj.get(&vi) {
                    for &(other, _) in list {
                        if nf.dot(face_unit[other]) >= cos_crease {
                            sum += face_raw[other];
                        }
                    }
                }
                corner_n[k] = sum.try_normalize().unwrap_or(nf).as_vec3();
            }
            corner_n
        })
        .collect()
}

/// Fixes inconsistent and inside-out face winding via BFS propagation + signed-volume/radial check.
pub fn recalculate_normals(part: &mut Part) -> Result<serde_json::Value, String> {
    use std::collections::VecDeque;

    let n_faces = part.face_count();
    if n_faces == 0 {
        return Err(format!("part '{}' has no faces", part.name));
    }
    let m = part.mesh_mut();
    type EdgeInc = Vec<(usize, u32, u32)>;
    let mut edge_faces: HashMap<(u32, u32), EdgeInc> = HashMap::new();
    for (fi, &[a, b, c]) in m.faces.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u <= v { (u, v) } else { (v, u) };
            edge_faces.entry(key).or_default().push((fi, u, v));
        }
    }

    let mut visited = vec![false; n_faces];
    let mut flipped_faces = 0usize;
    let mut components = 0usize;

    for start in 0..n_faces {
        if visited[start] {
            continue;
        }
        components += 1;
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        visited[start] = true;
        q.push_back(start);
        while let Some(fi) = q.pop_front() {
            comp.push(fi);
            let [a, b, c] = m.faces[fi];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u <= v { (u, v) } else { (v, u) };
                if let Some(inc) = edge_faces.get(&key) {
                    if inc.len() == 2 {
                        let (other, ou, ov) = if inc[0].0 == fi { inc[1] } else { inc[0] };
                        if !visited[other] {
                            // If adjacent face traverses shared edge in same direction, flip it.
                            if ou == u && ov == v {
                                m.faces[other].swap(1, 2);
                                flipped_faces += 1;
                            }
                            visited[other] = true;
                            q.push_back(other);
                        }
                    }
                }
            }
        }

        // Check orientation of connected component (closed: signed volume; open: radial outward test).
        let mut comp_edges: HashMap<(u32, u32), u32> = HashMap::new();
        let mut center = DVec3::ZERO;
        for &fi in &comp {
            let [a, b, c] = m.faces[fi];
            center += m.positions[a as usize] + m.positions[b as usize] + m.positions[c as usize];
            for e in [(a, b), (b, c), (c, a)] {
                *comp_edges.entry(e).or_default() += 1;
            }
        }
        center /= (comp.len() * 3) as f64;
        let comp_closed = comp_edges
            .iter()
            .all(|(&(u, v), &cnt)| cnt == 1 && comp_edges.get(&(v, u)) == Some(&1));

        let should_flip = if comp_closed {
            let mut vol = 0.0;
            for &fi in &comp {
                let [a, b, c] = m.faces[fi].map(|i| m.positions[i as usize] - center);
                vol += a.dot(b.cross(c)) / 6.0;
            }
            vol < 0.0
        } else {
            let mut radial = 0.0;
            for &fi in &comp {
                let [a, b, c] = m.faces[fi].map(|i| m.positions[i as usize]);
                let raw = (b - a).cross(c - a);
                let fc = (a + b + c) / 3.0;
                radial += (fc - center).dot(raw);
            }
            radial < 0.0
        };
        if should_flip {
            for &fi in &comp {
                m.faces[fi].swap(1, 2);
                flipped_faces += 1;
            }
        }
    }

    Ok(serde_json::json!({
        "part": part.name,
        "flipped_faces": flipped_faces,
        "components": components,
        "watertight": is_watertight(part),
    }))
}

/// Welds vertices within Euclidean `distance`, preserving attributes and `face_materials`.
pub fn merge_by_distance(part: &mut Part, distance: f64) -> Result<serde_json::Value, String> {
    if !(distance.is_finite() && distance >= 0.0) {
        return Err(format!("merge distance must be finite non-negative, got {distance:?}"));
    }
    let verts_before = part.vert_count();
    let faces_before = part.face_count();
    if verts_before == 0 || faces_before == 0 {
        return Err(format!("part '{}' is empty", part.name));
    }

    let (lo, _) = part.bounds();
    let origin = if lo.is_finite() { lo } else { DVec3::ZERO };
    let m = part.mesh_mut();
    let cell = distance.max(1e-12);
    let dist_sq = distance * distance;
    let inv = 1.0 / cell;
    let cell_of = |p: DVec3| -> [i64; 3] {
        let rel = p - origin;
        [
            (rel.x * inv).floor() as i64,
            (rel.y * inv).floor() as i64,
            (rel.z * inv).floor() as i64,
        ]
    };

    let has_uv = m.uvs.len() == verts_before && !m.uvs.is_empty();
    let has_vc = m.vertex_colors.len() == verts_before && !m.vertex_colors.is_empty();
    let has_ao = m.vertex_ao.len() == verts_before && !m.vertex_ao.is_empty();
    let has_wear = m.edge_wear.len() == verts_before && !m.edge_wear.is_empty();
    let has_fm = m.face_materials.len() == faces_before && !m.face_materials.is_empty();

    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    let mut remap: Vec<u32> = Vec::with_capacity(verts_before);
    let mut sum_pos: Vec<DVec3> = Vec::new();
    let mut sum_uv: Vec<[f64; 2]> = Vec::new();
    let mut sum_vc: Vec<[f64; 3]> = Vec::new();
    let mut sum_ao: Vec<f64> = Vec::new();
    let mut sum_wear: Vec<f64> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();

    for vi in 0..verts_before {
        let p = m.positions[vi];
        let ck = cell_of(p);
        let mut found: Option<u32> = None;
        'search: for dx in -1..=1 {
            let Some(nx) = ck[0].checked_add(dx) else { continue };
            for dy in -1..=1 {
                let Some(ny) = ck[1].checked_add(dy) else { continue };
                for dz in -1..=1 {
                    let Some(nz) = ck[2].checked_add(dz) else { continue };
                    let nk = [nx, ny, nz];
                    if let Some(bucket) = grid.get(&nk) {
                        for &rep in bucket {
                            let rp = sum_pos[rep as usize] / f64::from(counts[rep as usize]);
                            if p.distance_squared(rp) <= dist_sq {
                                found = Some(rep);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let id = match found {
            Some(rep) => {
                let ri = rep as usize;
                sum_pos[ri] += p;
                counts[ri] += 1;
                if has_uv {
                    sum_uv[ri][0] += f64::from(m.uvs[vi][0]);
                    sum_uv[ri][1] += f64::from(m.uvs[vi][1]);
                }
                if has_vc {
                    sum_vc[ri][0] += f64::from(m.vertex_colors[vi][0]);
                    sum_vc[ri][1] += f64::from(m.vertex_colors[vi][1]);
                    sum_vc[ri][2] += f64::from(m.vertex_colors[vi][2]);
                }
                if has_ao { sum_ao[ri] += f64::from(m.vertex_ao[vi]); }
                if has_wear { sum_wear[ri] += f64::from(m.edge_wear[vi]); }
                rep
            }
            None => {
                let nid = sum_pos.len() as u32;
                sum_pos.push(p);
                counts.push(1);
                if has_uv {
                    sum_uv.push([f64::from(m.uvs[vi][0]), f64::from(m.uvs[vi][1])]);
                }
                if has_vc {
                    sum_vc.push([
                        f64::from(m.vertex_colors[vi][0]),
                        f64::from(m.vertex_colors[vi][1]),
                        f64::from(m.vertex_colors[vi][2]),
                    ]);
                }
                if has_ao { sum_ao.push(f64::from(m.vertex_ao[vi])); }
                if has_wear { sum_wear.push(f64::from(m.edge_wear[vi])); }
                grid.entry(ck).or_default().push(nid);
                nid
            }
        };
        remap.push(id);
    }

    let mut new_faces = Vec::with_capacity(faces_before);
    let mut new_fm = if has_fm { Vec::with_capacity(faces_before) } else { Vec::new() };
    for (fi, &[a, b, c]) in m.faces.iter().enumerate() {
        let ra = remap[a as usize];
        let rb = remap[b as usize];
        let rc = remap[c as usize];
        if ra != rb && rb != rc && rc != ra {
            new_faces.push([ra, rb, rc]);
            if has_fm {
                new_fm.push(m.face_materials[fi]);
            }
        }
    }
    if new_faces.is_empty() {
        return Err(format!(
            "merge_by_distance({distance}) collapsed all faces of '{}'",
            part.name
        ));
    }

    let n_new = sum_pos.len();
    m.positions = sum_pos
        .into_iter()
        .zip(&counts)
        .map(|(s, &c)| s / f64::from(c))
        .collect();
    if has_uv {
        m.uvs = sum_uv
            .into_iter()
            .zip(&counts)
            .map(|(s, &c)| [(s[0] / f64::from(c)) as f32, (s[1] / f64::from(c)) as f32])
            .collect();
    }
    if has_vc {
        m.vertex_colors = sum_vc
            .into_iter()
            .zip(&counts)
            .map(|(s, &c)| [
                (s[0] / f64::from(c)) as f32,
                (s[1] / f64::from(c)) as f32,
                (s[2] / f64::from(c)) as f32,
            ])
            .collect();
    }
    if has_ao {
        m.vertex_ao = sum_ao
            .into_iter()
            .zip(&counts)
            .map(|(s, &c)| (s / f64::from(c)) as f32)
            .collect();
    }
    if has_wear {
        m.edge_wear = sum_wear
            .into_iter()
            .zip(&counts)
            .map(|(s, &c)| (s / f64::from(c)) as f32)
            .collect();
    }
    let faces_after = new_faces.len();
    m.faces = new_faces;
    if has_fm {
        m.face_materials = new_fm;
    }

    Ok(serde_json::json!({
        "part": part.name,
        "vertices_before": verts_before,
        "vertices_after": n_new,
        "merged_vertices": verts_before.saturating_sub(n_new),
        "faces_before": faces_before,
        "faces_after": faces_after,
        "removed_faces": faces_before.saturating_sub(faces_after),
        "watertight": is_watertight(part),
    }))
}

/// Caps open boundary loops (up to `max_hole_edges`) via `triangulate_polygons` + centroid-fan fallback.
pub fn fill_holes(part: &mut Part, max_hole_edges: usize) -> Result<serde_json::Value, String> {
    if max_hole_edges < 3 {
        return Err(format!("max_hole_edges must be >= 3, got {max_hole_edges}"));
    }
    let open_before = count_open_edges(part);
    if open_before == 0 {
        return Ok(serde_json::json!({
            "part": part.name,
            "holes_filled": 0,
            "faces_added": 0,
            "open_edges_before": 0,
            "open_edges_after": 0,
            "watertight": true,
        }));
    }

    let m = part.mesh_mut();
    let n_verts_orig = m.positions.len();
    let n_faces_orig = m.faces.len();
    let has_uv = m.uvs.len() == n_verts_orig && !m.uvs.is_empty();
    let has_vc = m.vertex_colors.len() == n_verts_orig && !m.vertex_colors.is_empty();
    let has_ao = m.vertex_ao.len() == n_verts_orig && !m.vertex_ao.is_empty();
    let has_wear = m.edge_wear.len() == n_verts_orig && !m.edge_wear.is_empty();
    let has_fm = m.face_materials.len() == n_faces_orig && !m.face_materials.is_empty();

    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
    for &[a, b, c] in &m.faces {
        for e in [(a, b), (b, c), (c, a)] {
            *edge_counts.entry(e).or_default() += 1;
        }
    }
    // Boundary edges reversed (b -> a) so cap triangles wind coherently with the existing mesh.
    let mut outgoing: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(a, b), &cnt) in &edge_counts {
        if cnt == 1 && !edge_counts.contains_key(&(b, a)) {
            outgoing.entry(b).or_default().push(a);
        }
    }

    let mut used_edges: HashSet<(u32, u32)> = HashSet::new();
    let mut loops: Vec<Vec<u32>> = Vec::new();
    let mut starts: Vec<(u32, u32)> = outgoing
        .iter()
        .flat_map(|(&u, vs)| vs.iter().map(move |&v| (u, v)))
        .collect();
    starts.sort_unstable();

    for (su, sv) in starts {
        if used_edges.contains(&(su, sv)) {
            continue;
        }
        let mut ring = vec![su];
        let mut cur_u = su;
        let mut cur_v = sv;
        let mut closed = false;
        let mut guard = 0usize;
        while guard <= max_hole_edges + 4 {
            guard += 1;
            used_edges.insert((cur_u, cur_v));
            if cur_v == su {
                closed = true;
                break;
            }
            ring.push(cur_v);
            let next = outgoing
                .get(&cur_v)
                .and_then(|vs| vs.iter().copied().find(|&nv| !used_edges.contains(&(cur_v, nv))));
            let Some(nv) = next else { break };
            cur_u = cur_v;
            cur_v = nv;
        }
        if closed && ring.len() >= 3 && ring.len() <= max_hole_edges {
            loops.push(ring);
        }
    }

    let mut holes_filled = 0usize;
    let mut faces_added = 0usize;

    for ring in loops {
        if ring.len() == 3 {
            m.faces.push([ring[0], ring[1], ring[2]]);
            if has_fm { m.face_materials.push(0); }
            holes_filled += 1;
            faces_added += 1;
            continue;
        }
        let pts3: Vec<DVec3> = ring.iter().map(|&vi| m.positions[vi as usize]).collect();
        let mut n = DVec3::ZERO;
        let k = pts3.len();
        for i in 0..k {
            let a = pts3[i];
            let b = pts3[(i + 1) % k];
            n.x += (a.y - b.y) * (a.z + b.z);
            n.y += (a.z - b.z) * (a.x + b.x);
            n.z += (a.x - b.x) * (a.y + b.y);
        }
        let mut added_here = 0usize;
        if let Some(normal) = n.try_normalize() {
            let ref_up = if normal.z.abs() > 0.9 { DVec3::X } else { DVec3::Z };
            let u_ax = ref_up.cross(normal).normalize();
            let v_ax = normal.cross(u_ax).normalize();
            let origin = pts3[0];
            let mut r2: Vec<[f64; 2]> = pts3
                .iter()
                .map(|&p| {
                    let d = p - origin;
                    [d.dot(u_ax), d.dot(v_ax)]
                })
                .collect();
            let mut area2 = 0.0;
            for i in 0..k {
                let a = r2[i];
                let b = r2[(i + 1) % k];
                area2 += a[0] * b[1] - b[0] * a[1];
            }
            let mut flipped = false;
            if area2 < 0.0 {
                r2.reverse();
                flipped = true;
            }
            if let Some(tris) = manifold3d::triangulate_polygons(&[r2], 1e-8) {
                for [t0, t1, t2] in tris {
                    let map_idx = |ti: u32| -> usize {
                        if flipped { k - 1 - ti as usize } else { ti as usize }
                    };
                    let a = ring[map_idx(t0)];
                    let b = ring[map_idx(t1)];
                    let c = ring[map_idx(t2)];
                    let (a, b, c) = if flipped { (a, c, b) } else { (a, b, c) };
                    if a != b && b != c && c != a {
                        m.faces.push([a, b, c]);
                        if has_fm { m.face_materials.push(0); }
                        added_here += 1;
                    }
                }
            }
        }
        if added_here == 0 {
            // Centroid-fan fallback preserving winding and vertex attributes.
            let c_pos: DVec3 = pts3.iter().copied().sum::<DVec3>() / (k as f64);
            let cid = m.positions.len() as u32;
            m.positions.push(c_pos);
            if has_uv {
                let mut u = 0.0f64;
                let mut v = 0.0f64;
                for &vi in &ring {
                    u += f64::from(m.uvs[vi as usize][0]);
                    v += f64::from(m.uvs[vi as usize][1]);
                }
                m.uvs.push([(u / k as f64) as f32, (v / k as f64) as f32]);
            }
            if has_vc {
                let mut s = [0.0f64; 3];
                for &vi in &ring {
                    let c = m.vertex_colors[vi as usize];
                    s[0] += f64::from(c[0]);
                    s[1] += f64::from(c[1]);
                    s[2] += f64::from(c[2]);
                }
                m.vertex_colors.push([
                    (s[0] / k as f64) as f32,
                    (s[1] / k as f64) as f32,
                    (s[2] / k as f64) as f32,
                ]);
            }
            if has_ao {
                let s: f64 = ring.iter().map(|&vi| f64::from(m.vertex_ao[vi as usize])).sum();
                m.vertex_ao.push((s / k as f64) as f32);
            }
            if has_wear {
                let s: f64 = ring.iter().map(|&vi| f64::from(m.edge_wear[vi as usize])).sum();
                m.edge_wear.push((s / k as f64) as f32);
            }
            for i in 0..k {
                m.faces.push([ring[i], ring[(i + 1) % k], cid]);
                if has_fm { m.face_materials.push(0); }
                added_here += 1;
            }
        }
        if added_here > 0 {
            holes_filled += 1;
            faces_added += added_here;
        }
    }

    let open_after = count_open_edges(part);
    Ok(serde_json::json!({
        "part": part.name,
        "holes_filled": holes_filled,
        "faces_added": faces_added,
        "open_edges_before": open_before,
        "open_edges_after": open_after,
        "watertight": is_watertight(part),
    }))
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
    #[serde(default)]
    face_materials: Vec<u16>,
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
    #[serde(default)]
    material_slots: Vec<Material>,
    #[serde(default = "default_shading_mode")]
    shading_mode: String,
    #[serde(default = "default_auto_smooth_deg")]
    auto_smooth_angle_deg: f32,
    #[serde(default)]
    visibility: PartVisibility,
    #[serde(default)]
    shadow_catcher: bool,
    #[serde(default)]
    holdout: bool,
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
                    face_materials: p.mesh.face_materials.clone(),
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
            material_slots: p.material_slots.clone(),
            shading_mode: p.shading_mode.clone(),
            auto_smooth_angle_deg: p.auto_smooth_angle_deg,
            visibility: p.visibility,
            shadow_catcher: p.shadow_catcher,
            holdout: p.holdout,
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
            (!m.face_materials.is_empty()).then_some(m.face_materials),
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
            material_slots: sp.material_slots,
            shading_mode: sp.shading_mode,
            auto_smooth_angle_deg: sp.auto_smooth_angle_deg,
            visibility: sp.visibility,
            shadow_catcher: sp.shadow_catcher,
            holdout: sp.holdout,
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

    #[test]
    fn transform_rotates_single_target_around_custom_pivot() {
        let mut b = cuboid("arm".into(), 2.0, 1.0, 1.0);
        b.pivot = Some([-1.0, 0.0, 0.0]);
        let mut parts = vec![b];
        transform(&mut parts, &[0], &Transform::Rotate(DVec3::new(0.0, 0.0, 90.0)));
        let (lo, hi) = parts[0].bounds();
        // Original x in [-1, 1] rotated +90 deg around (-1, 0, 0) lands in x in [-1.5, -0.5], y in [0, 2].
        assert!((lo.x - -1.5).abs() < 1e-6 && (hi.x - -0.5).abs() < 1e-6, "x={lo:?}..{hi:?}");
        assert!((lo.y - 0.0).abs() < 1e-6 && (hi.y - 2.0).abs() < 1e-6, "y={lo:?}..{hi:?}");
    }

    #[test]
    fn recalculate_normals_merge_fill_holes_and_shading_modes() {
        let mut b = cuboid("inv".into(), 2.0, 2.0, 2.0);
        for f in &mut b.mesh_mut().faces {
            f.swap(1, 2);
        }
        assert!(mass(&b).0 < 0.0);
        let rn = recalculate_normals(&mut b).unwrap();
        assert!(rn["flipped_faces"].as_u64().unwrap() >= 12);
        assert!(mass(&b).0 > 7.99);

        // Split vertices (UV box unwrap) -> merge_by_distance welds back to 8 verts and stays watertight.
        auto_uv_unwrap(&mut b, "box", 1.0).unwrap();
        assert_eq!(b.vert_count(), 36);
        let mg = merge_by_distance(&mut b, 1e-4).unwrap();
        assert_eq!(mg["vertices_after"], 8);
        assert!(is_watertight(&b));

        // Remove top two faces to create an open hole -> fill_holes seals it back watertight!
        {
            let positions = b.mesh.positions.clone();
            b.mesh_mut().faces.retain(|f| {
                let [p0, p1, p2] = [
                    positions[f[0] as usize],
                    positions[f[1] as usize],
                    positions[f[2] as usize],
                ];
                !(p0.z > 0.99 && p1.z > 0.99 && p2.z > 0.99)
            });
        }
        assert!(!is_watertight(&b));
        let fh = fill_holes(&mut b, 64).unwrap();
        assert_eq!(fh["holes_filled"], 1);
        assert_eq!(fh["watertight"], true);
        assert!(is_watertight(&b));

        // Shading modes produce distinct normals on a cylinder.
        let mut c = cylinder("cyl".into(), 1.0, 2.0, 16);
        c.shading_mode = "flat".into();
        let n_flat = compute_part_normals(&c);
        assert!(n_flat[0][0].dot(n_flat[0][1]) > 0.9999);
        c.shading_mode = "smooth".into();
        let n_smooth = compute_part_normals(&c);
        assert!(n_smooth[0][0].dot(n_smooth[0][1]) < 0.999);
        c.shading_mode = "weighted".into();
        let n_wt = compute_part_normals(&c);
        assert!(n_wt[0][0].length() > 0.99);
    }

    #[test]
    fn material_slots_visibility_and_subdivide_roundtrip() {
        let mut b = cuboid("multi".into(), 1.0, 1.0, 1.0);
        let m2 = Material { base_color: [1.0, 0.0, 0.0], ..Default::default() };
        let slot = b.assign_material_slot(&[0, 1], m2).unwrap();
        assert_eq!(slot, 1);
        let (sub, _) = subdivide_smooth(&b, 1).unwrap();
        assert_eq!(sub.mesh.face_materials.len(), sub.face_count());
        assert_eq!(sub.material_slots.len(), 1);
        assert_eq!(sub.mesh.face_materials.iter().filter(|&&s| s == 1).count(), 8);

        let mut p = sub;
        p.visibility.shadow = false;
        p.shadow_catcher = true;
        p.shading_mode = "weighted".into();
        let js = scene_to_json(&[p], &Lookdev::default(), "{}").unwrap();
        let (back, _, _) = scene_from_json(&js).unwrap();
        assert!(!back[0].visibility.shadow);
        assert!(back[0].shadow_catcher);
        assert_eq!(back[0].shading_mode, "weighted");
        assert_eq!(back[0].material_slots.len(), 1);
    }
}
