mod analysis;
mod csg;
mod exr;
mod import_io;
mod io;
mod lookdev;
mod mesh;
mod render;
mod wgpu_render;

use glam::DVec3;
use lookdev::{
    camera_view_direction, validate_color, LightKind, Lookdev, Material, CAMERA_PRESETS,
};
use mesh::{Part, Transform};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Largest accepted size or offset; keeps the math finite.
const LIMIT: f64 = 1e6;
const MAX_COPIES: usize = 2000;
type RayHit = Option<(f64, [f64; 3])>;

fn err(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

fn positive(values: &[(&str, f64)]) -> PyResult<()> {
    for &(label, v) in values {
        if !(v > 0.0 && v <= LIMIT) {
            return Err(err(format!("{label} must be a positive number up to {LIMIT}, got {v:?}")));
        }
    }
    Ok(())
}

fn finite(v: DVec3) -> PyResult<()> {
    if v.is_finite() && v.abs().max_element() <= LIMIT {
        Ok(())
    } else {
        Err(err(format!("values must be within {LIMIT}")))
    }
}

fn check_segments(segments: u32) -> PyResult<()> {
    if (3..=512).contains(&segments) {
        Ok(())
    } else {
        Err(err(format!("segments must be between 3 and 512, got {segments}")))
    }
}

/// True when `target` names this part or the group it belongs to.
fn matches(part: &str, target: &str) -> bool {
    part.strip_prefix(target)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

fn legal_name(n: &str) -> PyResult<()> {
    let legal = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    if n.is_empty() || n == "all" || !n.chars().all(legal) {
        return Err(err(format!(
            "invalid name '{n}': use letters, digits, _ or -, and not \"all\""
        )));
    }
    Ok(())
}

/// Validates existing/renamed group-member names (`group.member` segments).
/// Keeps `legal_name` strict (no `.`) for standalone user-created parts.
fn legal_group_member_name(n: &str) -> PyResult<()> {
    if !n.contains('.') {
        return legal_name(n);
    }
    if n.split('.').all(|seg| legal_name(seg).is_ok()) {
        return Ok(());
    }
    Err(err(format!(
        "invalid name '{n}': use dot-separated segments of letters, digits, _ or -, and not \"all\""
    )))
}

fn resolve_wh(res: u32, width: Option<u32>, height: Option<u32>) -> PyResult<(u32, u32)> {
    let h = height.unwrap_or(res);
    let w = width.unwrap_or_else(|| ((f64::from(res) * 16.0 / 9.0).round() as u32).max(16));
    if !(16..=4096).contains(&w) || !(16..=4096).contains(&h) {
        return Err(err(format!("render dimensions must be 16..=4096, got {w}x{h}")));
    }
    Ok((w, h))
}

fn parse_material_arg(ms: &str) -> PyResult<Material> {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(ms) {
        let obj = val
            .as_object()
            .ok_or_else(|| err("material JSON must be an object"))?;
        let mut mat = Material::default();
        mat.apply_ext_json(obj).map_err(err)?;
        Ok(mat)
    } else {
        Material::from_preset(ms).map_err(err)
    }
}

fn part_meta_dict(py: Python<'_>, part: &Part) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &part.name)?;
    d.set_item("pivot", part.pivot)?;
    d.set_item("parent", &part.parent)?;
    d.set_item("tags", &part.tags)?;
    d.set_item("instance_of", &part.instance_of)?;
    d.set_item("instance_offset", part.instance_offset)?;
    d.set_item("vertex_count", part.vert_count())?;
    d.set_item("face_count", part.face_count())?;
    d.set_item("shared_refs", Arc::strong_count(&part.mesh))?;
    d.set_item("shading_mode", &part.shading_mode)?;
    d.set_item("auto_smooth_angle_deg", part.auto_smooth_angle_deg)?;
    let vis = PyDict::new(py);
    vis.set_item("viewport", part.visibility.viewport)?;
    vis.set_item("render", part.visibility.render)?;
    vis.set_item("shadow", part.visibility.shadow)?;
    vis.set_item("ray", part.visibility.ray)?;
    d.set_item("visibility", vis)?;
    d.set_item("shadow_catcher", part.shadow_catcher)?;
    d.set_item("holdout", part.holdout)?;
    d.set_item("material_slot_count", part.material_slots.len() + 1)?;
    Ok(d.unbind())
}

#[pyclass]
struct Scene {
    parts: Vec<Part>,
    lookdev: Lookdev,
    extra_json: String,
}

impl Scene {
    fn new_name(&self, requested: Option<String>, kind: &str) -> PyResult<String> {
        let taken = |n: &str| self.parts.iter().any(|p| matches(&p.name, n));
        let Some(n) = requested else {
            return Ok((1..)
                .map(|i| format!("{kind}{i}"))
                .find(|n| !taken(n))
                .expect("unbounded range"));
        };
        legal_name(&n)?;
        if taken(&n) {
            return Err(err(format!("name '{n}' is already used")));
        }
        Ok(n)
    }

    fn require_parts(&self) -> PyResult<()> {
        if self.parts.is_empty() {
            return Err(err("nothing to export: the scene is empty"));
        }
        Ok(())
    }

    fn find_exact(&self, name: &str) -> PyResult<usize> {
        self.parts
            .iter()
            .position(|p| p.name == name)
            .ok_or_else(|| {
                let names: Vec<&str> = self.parts.iter().map(|p| p.name.as_str()).collect();
                err(format!("no part named '{name}'; available: {}", names.join(", ")))
            })
    }

    /// Indices of the parts `target` refers to; never empty.
    fn targets(&self, target: &str) -> PyResult<Vec<usize>> {
        if self.parts.is_empty() {
            return Err(err("scene is empty; add a shape first"));
        }
        let found: Vec<usize> = (0..self.parts.len())
            .filter(|&i| target == "all" || matches(&self.parts[i].name, target))
            .collect();
        if found.is_empty() {
            let names: Vec<&str> = self.parts.iter().map(|p| p.name.as_str()).collect();
            return Err(err(format!(
                "no part named '{target}'; available: {}, all",
                names.join(", ")
            )));
        }
        Ok(found)
    }

    fn apply(&mut self, target: &str, t: Transform) -> PyResult<()> {
        let v = match t {
            Transform::Translate(v) | Transform::Rotate(v) | Transform::Scale(v) => v,
        };
        finite(v)?;
        let targets = self.targets(target)?;
        mesh::transform(&mut self.parts, &targets, &t);
        Ok(())
    }

    fn replicate(&mut self, target: &str, maps: &[(DVec3, DVec3)]) -> PyResult<()> {
        let targets = self.targets(target)?;
        if targets.len().saturating_mul(maps.len()) > MAX_COPIES {
            return Err(err(format!("that would make more than {MAX_COPIES} parts")));
        }
        let originals: Vec<Part> = targets.iter().map(|&i| self.parts[i].clone()).collect();
        for &i in targets.iter().rev() {
            self.parts.remove(i);
        }
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut made = Vec::new();
        for &(scale, offset) in maps {
            for part in &originals {
                let prefix = if target == "all" { &part.name } else { target };
                let n = counts.entry(prefix.to_string()).or_default();
                *n += 1;
                let mut copy = part.clone();
                copy.name = format!("{prefix}.{n}");
                if scale == DVec3::ONE {
                    copy.translate_by(offset);
                } else {
                    let m = copy.mesh_mut();
                    for p in &mut m.positions {
                        *p = *p * scale + offset;
                    }
                    if scale.element_product() < 0.0 {
                        m.faces.iter_mut().for_each(|f| f.swap(1, 2));
                    }
                    if let Some(ref mut piv) = copy.pivot {
                        let pv = DVec3::from_array(*piv) * scale + offset;
                        *piv = pv.to_array();
                    }
                }
                made.push(copy);
            }
        }
        let at = targets[0];
        self.parts.splice(at..at, made);
        Ok(())
    }

    fn push(&mut self, part: Result<Part, String>) -> PyResult<()> {
        self.parts.push(part.map_err(err)?);
        Ok(())
    }
}

#[pymethods]
impl Scene {
    #[new]
    fn new() -> Self {
        Scene {
            parts: Vec::new(),
            lookdev: Lookdev::default(),
            extra_json: "{}".to_string(),
        }
    }

    fn copy(&self) -> Self {
        Scene {
            parts: self.parts.clone(),
            lookdev: self.lookdev.clone(),
            extra_json: self.extra_json.clone(),
        }
    }

    fn __len__(&self) -> usize {
        self.parts.len()
    }

    fn names(&self, target: &str) -> PyResult<Vec<String>> {
        Ok(self.targets(target)?.into_iter().map(|i| self.parts[i].name.clone()).collect())
    }

    fn bounds(&self, target: &str) -> PyResult<([f64; 3], [f64; 3])> {
        let targets = self.targets(target)?;
        let (lo, hi) = mesh::bounds(
            targets.iter().flat_map(|&i| self.parts[i].world_positions()),
        );
        Ok((lo.to_array(), hi.to_array()))
    }

    fn take(&mut self, target: &str) -> PyResult<Scene> {
        let targets = self.targets(target)?;
        let mut taken: Vec<Part> = targets.iter().rev().map(|&i| self.parts.remove(i)).collect();
        taken.reverse();
        Ok(Scene {
            parts: taken,
            lookdev: Lookdev::default(),
            extra_json: "{}".to_string(),
        })
    }

    fn absorb(&mut self, other: PyRef<'_, Scene>) {
        self.parts.extend(other.parts.iter().cloned());
    }

    #[pyo3(signature = (shape, name=None, kind="part"))]
    fn add_part(&mut self, shape: PyRef<'_, Scene>, name: Option<String>, kind: &str) -> PyResult<()> {
        let [part] = shape.parts.as_slice() else {
            return Err(err("expected exactly one part"));
        };
        let mut part = part.clone();
        part.name = self.new_name(name, kind)?;
        self.parts.push(part);
        Ok(())
    }

    #[pyo3(signature = (shapes, name=None, labels=None, kind="group"))]
    fn add_group(
        &mut self,
        shapes: Vec<PyRef<'_, Scene>>,
        name: Option<String>,
        labels: Option<Vec<String>>,
        kind: &str,
    ) -> PyResult<()> {
        if shapes.is_empty() {
            return Err(err("group() needs at least one shape"));
        }
        let name = self.new_name(name, kind)?;
        for (i, part) in shapes.iter().flat_map(|s| &s.parts).enumerate() {
            let label = labels
                .as_ref()
                .and_then(|l| l.get(i).cloned())
                .unwrap_or_else(|| (i + 1).to_string());
            legal_name(&label)?;
            let mut part = part.clone();
            part.name = format!("{name}.{label}");
            self.parts.push(part);
        }
        Ok(())
    }

    // --- Phase 6 Raw Mesh, Metadata, Instancing & Scene JSON ---

    fn get_mesh(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyDict>> {
        let idx = self.find_exact(name)?;
        let p = &self.parts[idx];
        let d = PyDict::new(py);
        let pos: Vec<[f64; 3]> = p.world_positions().map(|v| v.to_array()).collect();
        d.set_item("name", &p.name)?;
        d.set_item("positions", pos)?;
        d.set_item("faces", &p.mesh.faces)?;
        d.set_item("uvs", &p.mesh.uvs)?;
        d.set_item("vertex_colors", &p.mesh.vertex_colors)?;
        d.set_item("vertex_ao", &p.mesh.vertex_ao)?;
        d.set_item("edge_wear", &p.mesh.edge_wear)?;
        d.set_item("face_materials", &p.mesh.face_materials)?;
        d.set_item("pivot", p.pivot)?;
        d.set_item("parent", &p.parent)?;
        d.set_item("tags", &p.tags)?;
        d.set_item("instance_of", &p.instance_of)?;
        d.set_item("instance_offset", p.instance_offset)?;
        d.set_item("shading_mode", &p.shading_mode)?;
        d.set_item("auto_smooth_angle_deg", p.auto_smooth_angle_deg)?;
        let vis = PyDict::new(py);
        vis.set_item("viewport", p.visibility.viewport)?;
        vis.set_item("render", p.visibility.render)?;
        vis.set_item("shadow", p.visibility.shadow)?;
        vis.set_item("ray", p.visibility.ray)?;
        d.set_item("visibility", vis)?;
        d.set_item("shadow_catcher", p.shadow_catcher)?;
        d.set_item("holdout", p.holdout)?;
        let json_mod = py.import("json")?;
        let mat_json = serde_json::to_string(&p.material).map_err(|e| err(e.to_string()))?;
        let mat_obj = json_mod.call_method1("loads", (mat_json,))?;
        d.set_item("material", mat_obj)?;
        let slots_json = serde_json::to_string(&p.material_slots).map_err(|e| err(e.to_string()))?;
        let slots_obj = json_mod.call_method1("loads", (slots_json,))?;
        d.set_item("material_slots", slots_obj)?;
        Ok(d.unbind())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (name, positions, faces, uvs=None, vertex_colors=None, vertex_ao=None, edge_wear=None, pivot=None, parent=None, tags=None, material=None, face_materials=None, material_slots=None))]
    fn add_mesh(
        &mut self,
        name: &str,
        positions: Vec<[f64; 3]>,
        faces: Vec<[u32; 3]>,
        uvs: Option<Vec<[f32; 2]>>,
        vertex_colors: Option<Vec<[f32; 3]>>,
        vertex_ao: Option<Vec<f32>>,
        edge_wear: Option<Vec<f32>>,
        pivot: Option<[f64; 3]>,
        parent: Option<String>,
        tags: Option<Vec<String>>,
        material: Option<&str>,
        face_materials: Option<Vec<u16>>,
        material_slots: Option<Vec<String>>,
    ) -> PyResult<()> {
        let final_name = self.new_name(Some(name.to_string()), "mesh")?;
        let data = mesh::validate_raw_mesh(
            positions,
            faces,
            uvs,
            vertex_colors,
            vertex_ao,
            edge_wear,
            face_materials,
        )
        .map_err(err)?;
        let mat = match material {
            Some(ms) => parse_material_arg(ms)?,
            None => Material::default(),
        };
        let mut slots = Vec::new();
        if let Some(slot_strs) = material_slots {
            for s in &slot_strs {
                slots.push(parse_material_arg(s)?);
            }
        }
        if let Some(piv) = pivot {
            finite(DVec3::from_array(piv))?;
        }
        let mut part = Part::from_mesh_data(final_name, data, mat);
        part.pivot = pivot;
        part.parent = parent;
        part.tags = tags.unwrap_or_default();
        part.material_slots = slots;
        self.parts.push(part);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (name, positions, faces, uvs=None, vertex_colors=None, vertex_ao=None, edge_wear=None, face_materials=None))]
    fn set_mesh(
        &mut self,
        name: &str,
        positions: Vec<[f64; 3]>,
        faces: Vec<[u32; 3]>,
        uvs: Option<Vec<[f32; 2]>>,
        vertex_colors: Option<Vec<[f32; 3]>>,
        vertex_ao: Option<Vec<f32>>,
        edge_wear: Option<Vec<f32>>,
        face_materials: Option<Vec<u16>>,
    ) -> PyResult<()> {
        let idx = self.find_exact(name)?;
        let data = mesh::validate_raw_mesh(
            positions,
            faces,
            uvs,
            vertex_colors,
            vertex_ao,
            edge_wear,
            face_materials,
        )
        .map_err(err)?;
        let p = &mut self.parts[idx];
        p.mesh = Arc::new(data);
        p.instance_of = None;
        p.instance_offset = [0.0; 3];
        Ok(())
    }

    fn remove_part(&mut self, name: &str) -> PyResult<()> {
        let idx = self.find_exact(name)?;
        self.parts.remove(idx);
        Ok(())
    }

    fn rename_part(&mut self, old_name: &str, new_name: &str) -> PyResult<()> {
        let idx = self.find_exact(old_name)?;
        if old_name == new_name {
            return Ok(());
        }
        legal_group_member_name(new_name)?;
        if self.parts.iter().any(|p| p.name == new_name) {
            return Err(err(format!("name '{new_name}' is already used")));
        }
        self.parts[idx].name = new_name.to_string();
        for p in &mut self.parts {
            if p.parent.as_deref() == Some(old_name) {
                p.parent = Some(new_name.to_string());
            }
            if p.instance_of.as_deref() == Some(old_name) {
                p.instance_of = Some(new_name.to_string());
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (name, pivot=None, parent=None, tags=None, clear_pivot=false, clear_parent=false))]
    fn set_part_meta(
        &mut self,
        name: &str,
        pivot: Option<[f64; 3]>,
        parent: Option<String>,
        tags: Option<Vec<String>>,
        clear_pivot: bool,
        clear_parent: bool,
    ) -> PyResult<()> {
        let idx = self.find_exact(name)?;
        if let Some(piv) = pivot {
            finite(DVec3::from_array(piv))?;
            self.parts[idx].pivot = Some(piv);
        } else if clear_pivot {
            self.parts[idx].pivot = None;
        }
        if let Some(par) = parent {
            if par == self.parts[idx].name {
                return Err(err(format!("part '{}' cannot be its own parent", self.parts[idx].name)));
            }
            let mut cursor = par.as_str();
            let mut visited: HashSet<&str> = HashSet::new();
            visited.insert(self.parts[idx].name.as_str());
            while let Some(p) = self.parts.iter().find(|p| p.name == cursor) {
                if !visited.insert(p.name.as_str()) {
                    return Err(err(format!(
                        "parenting '{}' to '{par}' would create a cycle",
                        self.parts[idx].name
                    )));
                }
                match p.parent.as_deref() {
                    Some(next) => cursor = next,
                    None => break,
                }
            }
            self.parts[idx].parent = Some(par);
        } else if clear_parent {
            self.parts[idx].parent = None;
        }
        if let Some(t) = tags {
            self.parts[idx].tags = t;
        }
        Ok(())
    }

    fn get_part_meta(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyDict>> {
        let idx = self.find_exact(name)?;
        part_meta_dict(py, &self.parts[idx])
    }

    #[pyo3(signature = (source, new_name, offset=None))]
    fn instance_clone(
        &mut self,
        py: Python<'_>,
        source: &str,
        new_name: &str,
        offset: Option<[f64; 3]>,
    ) -> PyResult<Py<PyDict>> {
        let src_idx = self.find_exact(source)?;
        let final_name = self.new_name(Some(new_name.to_string()), "inst")?;
        let mut copy = self.parts[src_idx].clone();
        copy.name = final_name;
        copy.instance_of = Some(self.parts[src_idx].name.clone());
        if let Some(off) = offset {
            let v = DVec3::from_array(off);
            finite(v)?;
            copy.instance_offset[0] += v.x;
            copy.instance_offset[1] += v.y;
            copy.instance_offset[2] += v.z;
            if let Some(ref mut piv) = copy.pivot {
                piv[0] += v.x;
                piv[1] += v.y;
                piv[2] += v.z;
            }
        }
        let meta = part_meta_dict(py, &copy)?;
        self.parts.push(copy);
        Ok(meta)
    }

    fn get_extra_json(&self) -> String {
        self.extra_json.clone()
    }

    fn set_extra_json(&mut self, json_str: &str) -> PyResult<()> {
        let val: serde_json::Value =
            serde_json::from_str(json_str).map_err(|e| err(format!("invalid extra_json: {e}")))?;
        if !val.is_object() {
            return Err(err("extra_json must be a JSON object"));
        }
        self.extra_json = json_str.to_string();
        Ok(())
    }

    fn get_lookdev_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.lookdev).map_err(|e| err(e.to_string()))
    }

    fn to_json(&self) -> PyResult<String> {
        mesh::scene_to_json(&self.parts, &self.lookdev, &self.extra_json).map_err(err)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Scene> {
        let (parts, lookdev, extra_json) = mesh::scene_from_json(json_str).map_err(err)?;
        Ok(Scene { parts, lookdev, extra_json })
    }

    // --- Existing Primitives ---

    #[pyo3(signature = (w, d, h, name=None))]
    fn add_box(&mut self, w: f64, d: f64, h: f64, name: Option<String>) -> PyResult<()> {
        positive(&[("w", w), ("d", d), ("h", h)])?;
        let name = self.new_name(name, "box")?;
        self.parts.push(mesh::cuboid(name, w, d, h));
        Ok(())
    }

    #[pyo3(signature = (r, h, segments=64, name=None))]
    fn add_cylinder(&mut self, r: f64, h: f64, segments: u32, name: Option<String>) -> PyResult<()> {
        positive(&[("r", r), ("h", h)])?;
        check_segments(segments)?;
        let name = self.new_name(name, "cylinder")?;
        self.parts.push(mesh::cylinder(name, r, h, segments));
        Ok(())
    }

    #[pyo3(signature = (r, segments=48, name=None))]
    fn add_sphere(&mut self, r: f64, segments: u32, name: Option<String>) -> PyResult<()> {
        positive(&[("r", r)])?;
        check_segments(segments)?;
        let name = self.new_name(name, "sphere")?;
        self.push(csg::sphere(name, r, segments))
    }

    #[pyo3(signature = (r, h, top=0.0, segments=64, name=None))]
    fn add_cone(&mut self, r: f64, h: f64, top: f64, segments: u32, name: Option<String>) -> PyResult<()> {
        positive(&[("r", r), ("h", h)])?;
        if !(0.0..=LIMIT).contains(&top) {
            return Err(err(format!("top radius must be 0 or more, got {top:?}")));
        }
        check_segments(segments)?;
        let name = self.new_name(name, "cone")?;
        self.push(csg::cone(name, r, h, top, segments))
    }

    #[pyo3(signature = (w, d, h, r, name=None, segments=32))]
    fn add_rounded_box(
        &mut self,
        w: f64,
        d: f64,
        h: f64,
        r: f64,
        name: Option<String>,
        segments: u32,
    ) -> PyResult<()> {
        positive(&[("w", w), ("d", d), ("h", h), ("r", r)])?;
        if r > w.min(d).min(h) * 0.5 {
            return Err(err(format!("r {r:?} is more than half the smallest side")));
        }
        check_segments(segments)?;
        let name = self.new_name(name, "rounded_box")?;
        self.push(csg::rounded_box(name, DVec3::new(w, d, h), r, segments))
    }

    #[pyo3(signature = (r, h, fillet, name=None, segments=64))]
    fn add_rounded_cylinder(
        &mut self,
        r: f64,
        h: f64,
        fillet: f64,
        name: Option<String>,
        segments: u32,
    ) -> PyResult<()> {
        positive(&[("r", r), ("h", h), ("fillet", fillet)])?;
        if fillet > r.min(h * 0.5) {
            return Err(err(format!("fillet {fillet:?} is more than r or half of h")));
        }
        check_segments(segments)?;
        let name = self.new_name(name, "rounded_cylinder")?;
        self.push(csg::rounded_cylinder(name, r, h, fillet, segments))
    }

    #[pyo3(signature = (outlines, height, name=None))]
    fn add_prism(
        &mut self,
        outlines: Vec<Vec<(f64, f64)>>,
        height: f64,
        name: Option<String>,
    ) -> PyResult<()> {
        positive(&[("height", height)])?;
        let outlines: Vec<Vec<[f64; 2]>> = outlines
            .iter()
            .map(|o| o.iter().map(|&(x, y)| [x, y]).collect())
            .collect();
        for &[x, y] in outlines.iter().flatten() {
            finite(DVec3::new(x, y, 0.0))?;
        }
        let name = self.new_name(name, "prism")?;
        self.push(csg::prism(name, &outlines, height))
    }

    // --- Transforms & CSG ---

    fn translate(&mut self, x: f64, y: f64, z: f64, target: &str) -> PyResult<()> {
        self.apply(target, Transform::Translate(DVec3::new(x, y, z)))
    }

    fn rotate(&mut self, x: f64, y: f64, z: f64, target: &str) -> PyResult<()> {
        self.apply(target, Transform::Rotate(DVec3::new(x, y, z)))
    }

    fn scale(&mut self, x: f64, y: f64, z: f64, target: &str) -> PyResult<()> {
        positive(&[("x", x), ("y", y), ("z", z)])?;
        self.apply(target, Transform::Scale(DVec3::new(x, y, z)))
    }

    fn array(&mut self, target: &str, counts: (u32, u32, u32), gap: f64) -> PyResult<()> {
        let (nx, ny, nz) = counts;
        let total = [nx, ny, nz].iter().fold(1usize, |a, &n| a.saturating_mul(n as usize));
        if !(2..=MAX_COPIES).contains(&total) {
            return Err(err(format!("x*y*z must be between 2 and {MAX_COPIES}, got {total}")));
        }
        let (lo, hi) = self.bounds(target)?;
        let pitch = DVec3::from_array(hi) - DVec3::from_array(lo) + DVec3::splat(gap);
        finite(pitch * DVec3::new(f64::from(nx), f64::from(ny), f64::from(nz)))?;
        for (n, p) in [(nx, pitch.x), (ny, pitch.y), (nz, pitch.z)] {
            if n > 1 && p <= 0.0 {
                return Err(err(format!("gap {gap:?} stacks every copy on the same spot")));
            }
        }
        let mut maps = Vec::with_capacity(total);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let step = DVec3::new(f64::from(i), f64::from(j), f64::from(k));
                    maps.push((DVec3::ONE, pitch * step));
                }
            }
        }
        self.replicate(target, &maps)
    }

    fn mirror(&mut self, target: &str, axis: usize, at: f64, keep: bool) -> PyResult<()> {
        if axis > 2 {
            return Err(err("axis must be x, y or z"));
        }
        let (mut scale, mut offset) = (DVec3::ONE, DVec3::ZERO);
        scale[axis] = -1.0;
        offset[axis] = 2.0 * at;
        finite(offset)?;
        if keep {
            return self.replicate(target, &[(DVec3::ONE, DVec3::ZERO), (scale, offset)]);
        }
        for i in self.targets(target)? {
            let m = self.parts[i].mesh_mut();
            m.positions.iter_mut().for_each(|p| *p = *p * scale + offset);
            m.faces.iter_mut().for_each(|f| f.swap(1, 2));
            if let Some(ref mut piv) = self.parts[i].pivot {
                let pv = DVec3::from_array(*piv) * scale + offset;
                *piv = pv.to_array();
            }
        }
        Ok(())
    }

    fn boolean(
        &mut self,
        py: Python<'_>,
        op: &str,
        target: &str,
        tool: PyRef<'_, Scene>,
    ) -> PyResult<(f64, f64)> {
        let targets = self.targets(target)?;
        let name = match target {
            "all" => self.parts[targets[0]].name.clone(),
            other => other.to_string(),
        };
        let (parts, tool_parts) = (&mut self.parts, &tool.parts);
        py.detach(|| csg::boolean(parts, &targets, tool_parts, op, &name)).map_err(err)
    }

    fn shell(&mut self, py: Python<'_>, target: &str, t: f64, open: Vec<[f64; 3]>) -> PyResult<()> {
        positive(&[("t", t)])?;
        let open: Vec<DVec3> = open.into_iter().map(DVec3::from_array).collect();
        for i in self.targets(target)? {
            let part = &self.parts[i];
            self.parts[i] = py.detach(|| csg::shell(part, t, &open)).map_err(err)?;
        }
        Ok(())
    }

    // --- Phase 6 Geometry, Deform, Fracture, Remesh & Analysis ---

    #[pyo3(signature = (target, width=0.01, segments=1, angle_deg=30.0))]
    fn bevel_edges(
        &mut self,
        py: Python<'_>,
        target: &str,
        width: f64,
        segments: u32,
        angle_deg: f64,
    ) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let mut results = Vec::with_capacity(idxs.len());
        for i in idxs {
            let part = &self.parts[i];
            let (updated, stats) = py
                .detach(|| csg::bevel_edges(part, width, segments, angle_deg))
                .map_err(err)?;
            self.parts[i] = updated;
            results.push(stats);
        }
        let out = if results.len() == 1 {
            results.into_iter().next().unwrap()
        } else {
            serde_json::json!({ "parts": results })
        };
        serde_json::to_string(&out).map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target, levels=1))]
    fn subdivide_smooth(&mut self, py: Python<'_>, target: &str, levels: u32) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let mut results = Vec::with_capacity(idxs.len());
        for i in idxs {
            let part = &self.parts[i];
            let (updated, stats) =
                py.detach(|| mesh::subdivide_smooth(part, levels)).map_err(err)?;
            self.parts[i] = updated;
            results.push(stats);
        }
        let out = if results.len() == 1 {
            results.into_iter().next().unwrap()
        } else {
            serde_json::json!({ "parts": results })
        };
        serde_json::to_string(&out).map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target, ratio=0.5, tolerance=None))]
    fn decimate_mesh(
        &mut self,
        py: Python<'_>,
        target: &str,
        ratio: f64,
        tolerance: Option<f64>,
    ) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let mut results = Vec::with_capacity(idxs.len());
        for i in idxs {
            let part = &self.parts[i];
            let (updated, stats) = py
                .detach(|| csg::decimate_mesh(part, ratio, tolerance))
                .map_err(err)?;
            self.parts[i] = updated;
            results.push(stats);
        }
        let out = if results.len() == 1 {
            results.into_iter().next().unwrap()
        } else {
            serde_json::json!({ "parts": results })
        };
        serde_json::to_string(&out).map_err(|e| err(e.to_string()))
    }

    fn deform_part(
        &mut self,
        py: Python<'_>,
        target: &str,
        mode: &str,
        params_json: &str,
    ) -> PyResult<String> {
        let params: serde_json::Value = serde_json::from_str(params_json)
            .map_err(|e| err(format!("invalid params_json: {e}")))?;
        let idxs = self.targets(target)?;
        let mut results = Vec::with_capacity(idxs.len());
        for i in idxs {
            let part = &self.parts[i];
            let (updated, stats) = py
                .detach(|| csg::deform_part(part, mode, &params))
                .map_err(err)?;
            self.parts[i] = updated;
            results.push(stats);
        }
        let out = if results.len() == 1 {
            results.into_iter().next().unwrap()
        } else {
            serde_json::json!({ "parts": results })
        };
        serde_json::to_string(&out).map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target, chunks=8, seed=42, gap=0.0, keep_original=false))]
    fn fracture_voronoi(
        &mut self,
        py: Python<'_>,
        target: &str,
        chunks: usize,
        seed: u64,
        gap: f64,
        keep_original: bool,
    ) -> PyResult<Vec<String>> {
        let idx = self.find_exact(target)?;
        let part = self.parts[idx].clone();
        let mut made = py
            .detach(|| csg::fracture_voronoi(&part, chunks, seed, gap))
            .map_err(err)?;
        let mut names = Vec::with_capacity(made.len());
        for (ci, p) in made.iter_mut().enumerate() {
            let desired = format!("{}_chunk_{ci}", part.name);
            let unique = if !names.contains(&desired) {
                self.new_name(Some(desired), "chunk").ok()
            } else {
                None
            }
            .unwrap_or_else(|| {
                (1..)
                    .map(|k| format!("{}_chunk_{k}", part.name))
                    .find(|n| !self.parts.iter().any(|x| x.name == *n) && !names.contains(n))
                    .unwrap()
            });
            p.name = unique.clone();
            names.push(unique);
        }
        if !keep_original {
            self.parts.remove(idx);
        }
        self.parts.extend(made);
        Ok(names)
    }

    #[pyo3(signature = (target, voxel_size=None, resolution=24))]
    fn remesh_voxel(
        &mut self,
        py: Python<'_>,
        target: &str,
        voxel_size: Option<f64>,
        resolution: u32,
    ) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let mut results = Vec::with_capacity(idxs.len());
        for i in idxs {
            let part = &self.parts[i];
            let (updated, stats) = py
                .detach(|| csg::remesh_voxel(part, voxel_size, resolution))
                .map_err(err)?;
            self.parts[i] = updated;
            results.push(stats);
        }
        let out = if results.len() == 1 {
            results.into_iter().next().unwrap()
        } else {
            serde_json::json!({ "parts": results })
        };
        serde_json::to_string(&out).map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target, radius=0.005, name=None, segments=6))]
    fn add_wireframe_mesh(
        &mut self,
        py: Python<'_>,
        target: &str,
        radius: f64,
        name: Option<String>,
        segments: u32,
    ) -> PyResult<String> {
        let idx = self.find_exact(target)?;
        let src_name = self.parts[idx].name.clone();
        let final_name = match name {
            Some(n) => self.new_name(Some(n), "wireframe")?,
            None => self.new_name(Some(format!("{src_name}_wireframe")), "wireframe")?,
        };
        let src = &self.parts[idx];
        let wf = py
            .detach(|| mesh::add_wireframe_mesh(src, radius, final_name.clone(), segments))
            .map_err(err)?;
        self.parts.push(wf);
        Ok(final_name)
    }

    #[pyo3(signature = (target, normal, offset, name_pos=None, name_neg=None))]
    fn slice_part_plane(
        &mut self,
        py: Python<'_>,
        target: &str,
        normal: [f64; 3],
        offset: f64,
        name_pos: Option<String>,
        name_neg: Option<String>,
    ) -> PyResult<Vec<String>> {
        let idx = self.find_exact(target)?;
        let part = self.parts[idx].clone();
        let np = name_pos.unwrap_or_else(|| format!("{}_pos", part.name));
        let nn = name_neg.unwrap_or_else(|| format!("{}_neg", part.name));
        let halves = py
            .detach(|| csg::slice_part_plane(&part, DVec3::from_array(normal), offset, np, nn))
            .map_err(err)?;
        let names: Vec<String> = halves.iter().map(|h| h.name.clone()).collect();
        self.parts.remove(idx);
        self.parts.extend(halves);
        Ok(names)
    }

    fn part_mass_json(&self, py: Python<'_>, target: &str) -> PyResult<String> {
        let idx = self.find_exact(target)?;
        let p = &self.parts[idx];
        let info = py.detach(|| csg::part_mass_info(p));
        serde_json::to_string(&info).map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target="all"))]
    fn check_watertight_json(&self, py: Python<'_>, target: &str) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let parts = &self.parts;
        py.detach(|| analysis::check_watertight_json(parts, &idxs)).map_err(err)
    }

    #[pyo3(signature = (target="all", method="box", scale=1.0))]
    fn auto_uv_unwrap(&mut self, target: &str, method: &str, scale: f64) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let mut results = Vec::with_capacity(idxs.len());
        for i in idxs {
            results.push(mesh::auto_uv_unwrap(&mut self.parts[i], method, scale).map_err(err)?);
        }
        serde_json::to_string(&serde_json::json!({ "parts": results }))
            .map_err(|e| err(e.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (target="all", samples=32, max_distance=None, strength=1.0, apply_to_color=false))]
    fn bake_ao(
        &mut self,
        py: Python<'_>,
        target: &str,
        samples: u32,
        max_distance: Option<f64>,
        strength: f32,
        apply_to_color: bool,
    ) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let parts = &mut self.parts;
        let stats = py
            .detach(|| analysis::bake_ao(parts, &idxs, samples, max_distance, strength, apply_to_color))
            .map_err(err)?;
        serde_json::to_string(&stats).map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target="all", samples=16))]
    fn bake_lighting(&mut self, py: Python<'_>, target: &str, samples: u32) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let (parts, lookdev) = (&mut self.parts, &self.lookdev);
        let stats = py
            .detach(|| analysis::bake_lighting(parts, lookdev, &idxs, samples))
            .map_err(err)?;
        serde_json::to_string(&stats).map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target="all", ratios=vec![1.0, 0.5, 0.2], out_prefix=None))]
    fn auto_lod(
        &mut self,
        py: Python<'_>,
        target: &str,
        ratios: Vec<f64>,
        out_prefix: Option<String>,
    ) -> PyResult<String> {
        if ratios.is_empty() {
            return Err(err("auto_lod ratios cannot be empty"));
        }
        let idxs = self.targets(target)?;
        let originals: Vec<Part> = idxs.iter().map(|&i| self.parts[i].clone()).collect();
        let mut levels_out = Vec::with_capacity(ratios.len());
        let mut new_parts = Vec::new();

        for (li, &ratio) in ratios.iter().enumerate() {
            if !(ratio.is_finite() && ratio > 0.0 && ratio <= 1.0) {
                return Err(err(format!("LOD ratio must be in (0, 1], got {ratio:?}")));
            }
            let mut total_faces = 0usize;
            let mut total_verts = 0usize;
            let mut lod_names = Vec::new();
            for orig in &originals {
                let mut lod_part = if ratio >= 0.999 {
                    orig.clone()
                } else {
                    py.detach(|| csg::decimate_mesh(orig, ratio, None))
                        .map_err(err)?
                        .0
                };
                total_faces += lod_part.face_count();
                total_verts += lod_part.vert_count();
                if let Some(ref prefix) = out_prefix {
                    let pname = if originals.len() == 1 {
                        format!("{prefix}_lod{li}")
                    } else {
                        format!("{prefix}_{}_lod{li}", orig.name)
                    };
                    lod_part.name = pname.clone();
                    lod_part.tags.push("lod".to_string());
                    lod_part.tags.push(format!("lod_{li}"));
                    lod_names.push(pname);
                    new_parts.push(lod_part);
                } else {
                    lod_names.push(orig.name.clone());
                }
            }
            levels_out.push(serde_json::json!({
                "level": li,
                "ratio": ratio,
                "parts": lod_names,
                "vertices": total_verts,
                "faces": total_faces,
            }));
        }
        self.parts.extend(new_parts);
        serde_json::to_string(&serde_json::json!({
            "target": target,
            "created": out_prefix.is_some(),
            "levels": levels_out,
        }))
        .map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target="all", margin=0.0))]
    fn cull_frustum(&mut self, target: &str, margin: f64) -> PyResult<String> {
        if !margin.is_finite() {
            return Err(err(format!("margin must be finite, got {margin:?}")));
        }
        let idxs = self.targets(target)?;
        let (mut cull_idx, kept, culled) =
            analysis::cull_frustum(&self.parts, &self.lookdev, &idxs, margin);
        cull_idx.sort_unstable();
        for i in cull_idx.into_iter().rev() {
            self.parts.remove(i);
        }
        serde_json::to_string(&serde_json::json!({
            "kept": kept,
            "culled": culled,
        }))
        .map_err(|e| err(e.to_string()))
    }

    fn closest_point_on_target(&self, target: &str, point: [f64; 3]) -> PyResult<String> {
        let idxs = self.targets(target)?;
        analysis::closest_point_on_target_json(&self.parts, &idxs, DVec3::from_array(point))
            .map_err(err)
    }

    // --- Lookdev methods ---

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (target, material, color=None, roughness=None, metallic=None, ior=None, transmission=None, opacity=None))]
    fn apply_material(
        &mut self,
        target: &str,
        material: &str,
        color: Option<[f32; 3]>,
        roughness: Option<f32>,
        metallic: Option<f32>,
        ior: Option<f32>,
        transmission: Option<f32>,
        opacity: Option<f32>,
    ) -> PyResult<()> {
        let targets = self.targets(target)?;
        let mat = Material::from_preset(material)
            .and_then(|m| m.with_overrides(color, roughness, metallic, ior, transmission, opacity))
            .map_err(err)?;
        for i in targets {
            self.parts[i].material = mat.clone();
        }
        Ok(())
    }

    fn set_material_ext(&mut self, target: &str, params_json: &str) -> PyResult<()> {
        let val: serde_json::Value = serde_json::from_str(params_json)
            .map_err(|e| err(format!("invalid params_json: {e}")))?;
        let obj = val.as_object().ok_or_else(|| err("params_json must be a JSON object"))?;
        let idxs = self.targets(target)?;
        for i in idxs {
            let mut m = self.parts[i].material.clone();
            m.apply_ext_json(obj).map_err(err)?;
            self.parts[i].material = m;
        }
        Ok(())
    }

    fn add_custom_light(&mut self, light_json: &str) -> PyResult<()> {
        let val: serde_json::Value = serde_json::from_str(light_json)
            .map_err(|e| err(format!("invalid light_json: {e}")))?;
        let obj = val.as_object().ok_or_else(|| err("light_json must be a JSON object"))?;
        self.lookdev.add_custom_light_json(obj).map_err(err)
    }

    fn set_lookdev_ext(&mut self, params_json: &str) -> PyResult<()> {
        let val: serde_json::Value = serde_json::from_str(params_json)
            .map_err(|e| err(format!("invalid params_json: {e}")))?;
        let obj = val.as_object().ok_or_else(|| err("params_json must be a JSON object"))?;
        let mut ld = self.lookdev.clone();
        ld.apply_ext_json(obj).map_err(err)?;
        self.lookdev = ld;
        Ok(())
    }

    fn set_camera_ext(&mut self, params_json: &str) -> PyResult<()> {
        let val: serde_json::Value = serde_json::from_str(params_json)
            .map_err(|e| err(format!("invalid params_json: {e}")))?;
        let obj = val.as_object().ok_or_else(|| err("params_json must be a JSON object"))?;
        let mut cam = self.lookdev.camera.clone();
        cam.apply_ext_json(obj).map_err(err)?;
        self.lookdev.camera = cam;
        Ok(())
    }

    fn add_emission(&mut self, target: &str, color: [f32; 3], strength: f32) -> PyResult<()> {
        let targets = self.targets(target)?;
        validate_color(color, "emission color").map_err(err)?;
        if !(strength.is_finite() && (0.0..=1000.0).contains(&strength)) {
            return Err(err(format!("emission strength must be in 0..=1000, got {strength:?}")));
        }
        for i in targets {
            self.parts[i].material.emissive_color = color;
            self.parts[i].material.emissive_strength = strength;
        }
        Ok(())
    }

    #[pyo3(signature = (preset, intensity=None, color=None, position=None, target=None, kind=None))]
    fn add_studio_light(
        &mut self,
        preset: &str,
        intensity: Option<f32>,
        color: Option<[f32; 3]>,
        position: Option<[f64; 3]>,
        target: Option<[f64; 3]>,
        kind: Option<&str>,
    ) -> PyResult<()> {
        if position.is_some() || kind.is_some() {
            let light_kind = match kind {
                Some(k) => LightKind::parse(k).map_err(err)?,
                None => LightKind::Point,
            };
            self.lookdev
                .add_custom_light(light_kind, intensity, color, position, target)
                .map_err(err)
        } else {
            self.lookdev
                .apply_light_preset(preset, intensity, color)
                .map_err(err)
        }
    }

    #[pyo3(signature = (density, color, height_falloff, start, max_distance=None, anisotropy=0.3))]
    fn add_volumetric_fog(
        &mut self,
        density: f32,
        color: [f32; 3],
        height_falloff: f32,
        start: f32,
        max_distance: Option<f32>,
        anisotropy: f32,
    ) -> PyResult<()> {
        if !(density.is_finite() && (0.0..=100.0).contains(&density)) {
            return Err(err(format!("fog density must be in 0..=100, got {density:?}")));
        }
        validate_color(color, "fog color").map_err(err)?;
        if !(height_falloff.is_finite() && (0.0..=100.0).contains(&height_falloff)) {
            return Err(err(format!(
                "fog height_falloff must be in 0..=100, got {height_falloff:?}"
            )));
        }
        if !(start.is_finite() && start >= 0.0) {
            return Err(err(format!("fog start must be >= 0, got {start:?}")));
        }
        if let Some(m) = max_distance {
            if !(m.is_finite() && m > start) {
                return Err(err(format!("fog max_distance must be > start ({start}), got {m:?}")));
            }
        }
        if !(anisotropy.is_finite() && (-0.95..=0.95).contains(&anisotropy)) {
            return Err(err(format!("fog anisotropy must be in -0.95..=0.95, got {anisotropy:?}")));
        }
        self.lookdev.fog.enabled = density > 0.0;
        self.lookdev.fog.density = density;
        self.lookdev.fog.color = color;
        self.lookdev.fog.height_falloff = height_falloff;
        self.lookdev.fog.start_distance = start;
        self.lookdev.fog.max_distance = max_distance;
        self.lookdev.fog.anisotropy = anisotropy;
        Ok(())
    }

    #[pyo3(signature = (z=None, size=None, material="studio_floor", color=None, roughness=None))]
    fn add_ground(
        &mut self,
        z: Option<f64>,
        size: Option<f64>,
        material: &str,
        color: Option<[f32; 3]>,
        roughness: Option<f32>,
    ) -> PyResult<()> {
        if let Some(zv) = z {
            finite(DVec3::new(0.0, 0.0, zv))?;
        }
        if let Some(s) = size {
            positive(&[("size", s)])?;
        }
        let mat = Material::from_preset(material)
            .and_then(|m| m.with_overrides(color, roughness, None, None, None, None))
            .map_err(err)?;
        self.lookdev.ground.enabled = true;
        self.lookdev.ground.z = z;
        self.lookdev.ground.size = size;
        self.lookdev.ground.material = mat;
        Ok(())
    }

    #[pyo3(signature = (preset="3/4_hero", target="all", position=None, look_at=None, fill=0.68))]
    fn frame_camera(
        &mut self,
        preset: &str,
        target: &str,
        position: Option<[f64; 3]>,
        look_at: Option<[f64; 3]>,
        fill: f64,
    ) -> PyResult<()> {
        if !CAMERA_PRESETS.contains(&preset) {
            let _ = camera_view_direction(preset).map_err(err)?;
        }
        if target != "all" {
            let _ = self.targets(target)?;
        }
        if !(fill.is_finite() && (0.1..=0.98).contains(&fill)) {
            return Err(err(format!("fill must be between 0.1 and 0.98, got {fill:?}")));
        }
        if let Some(p) = position {
            finite(DVec3::from_array(p))?;
        }
        if let Some(t) = look_at {
            finite(DVec3::from_array(t))?;
        }
        self.lookdev.camera.preset = preset.to_string();
        self.lookdev.camera.target_part = target.to_string();
        self.lookdev.camera.position = position;
        self.lookdev.camera.target = look_at;
        self.lookdev.camera.fill = fill;
        self.lookdev.camera.frame_focal_mm = self.lookdev.camera.focal_length_mm;
        Ok(())
    }

    fn set_focal_length(&mut self, mm: f64) -> PyResult<()> {
        if !(mm.is_finite() && (8.0..=400.0).contains(&mm)) {
            return Err(err(format!("focal length mm must be between 8 and 400, got {mm:?}")));
        }
        self.lookdev.camera.focal_length_mm = mm;
        Ok(())
    }

    fn export_render_payload_json(&self) -> PyResult<String> {
        lookdev::export_render_payload_json(&self.parts, &self.lookdev).map_err(err)
    }

    #[pyo3(signature = (path, width, height, opts_json="{}"))]
    fn render_realtime(
        &self,
        py: Python<'_>,
        path: &str,
        width: u32,
        height: u32,
        opts_json: &str,
    ) -> PyResult<String> {
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| wgpu_render::render_realtime(parts, lookdev, path, width, height, opts_json))
            .map_err(err)
    }

    #[pyo3(signature = (width, height, opts_json="{}"))]
    fn render_realtime_rgb24(
        &self,
        py: Python<'_>,
        width: u32,
        height: u32,
        opts_json: &str,
    ) -> PyResult<(Py<PyBytes>, String)> {
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        let (rgb, meta) = py
            .detach(|| wgpu_render::render_realtime_rgb24(parts, lookdev, width, height, opts_json))
            .map_err(err)?;
        Ok((PyBytes::new(py, &rgb).unbind(), meta))
    }

    #[pyo3(signature = (dir, factor=1.0))]
    fn export_part_plys(&self, py: Python<'_>, dir: &str, factor: f64) -> PyResult<String> {
        py.detach(|| io::export_part_plys(&self.parts, dir, factor)).map_err(err)
    }

    fn analyze(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| serde_json::to_string(&mesh::analyze(&self.parts)))
            .map_err(|e| err(e.to_string()))
    }

    fn check_collisions_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| analysis::check_collisions_json(&self.parts)).map_err(err)
    }

    fn min_wall_thickness_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| analysis::min_wall_thickness_json(&self.parts)).map_err(err)
    }

    fn snapshot(&self, py: Python<'_>, path: &str, tile: usize) -> PyResult<f64> {
        if !(128..=2048).contains(&tile) {
            return Err(err(format!("res must be between 128 and 2048, got {tile}")));
        }
        py.detach(|| render::snapshot(&self.parts, tile, path)).map_err(err)
    }

    fn write_glb(&self, py: Python<'_>, path: &str, factor: f64) -> PyResult<()> {
        self.require_parts()?;
        py.detach(|| io::write_glb(&self.parts, path, factor)).map_err(err)
    }

    #[pyo3(signature = (path, factor=1.0, quantize_bits=14, simplify_tolerance=None))]
    fn write_compressed_glb(
        &self,
        py: Python<'_>,
        path: &str,
        factor: f64,
        quantize_bits: u32,
        simplify_tolerance: Option<f64>,
    ) -> PyResult<String> {
        self.require_parts()?;
        let parts = &self.parts;
        py.detach(|| io::write_compressed_glb(parts, path, factor, quantize_bits, simplify_tolerance))
            .map_err(err)
    }

    #[pyo3(signature = (path, factor=1.0))]
    fn write_usd(&self, py: Python<'_>, path: &str, factor: f64) -> PyResult<String> {
        self.require_parts()?;
        let parts = &self.parts;
        py.detach(|| io::write_usd(parts, path, factor)).map_err(err)
    }

    #[pyo3(signature = (path, factor=1.0))]
    fn write_fbx(&self, py: Python<'_>, path: &str, factor: f64) -> PyResult<String> {
        self.require_parts()?;
        let parts = &self.parts;
        py.detach(|| io::write_fbx(parts, path, factor)).map_err(err)
    }

    fn write_stl(&self, py: Python<'_>, path: &str, factor: f64) -> PyResult<()> {
        self.require_parts()?;
        py.detach(|| io::write_stl(&self.parts, path, factor)).map_err(err)
    }

    // --- Milestone 5 + 6: Role/blend, terrain/hull, layout, vision passes, blueprint SVG ---

    fn set_role(&mut self, target: &str, role: &str) -> PyResult<()> {
        let parsed = match role.to_ascii_lowercase().as_str() {
            "solid" => lookdev::PartRole::Solid,
            "fx" => lookdev::PartRole::Fx,
            other => return Err(err(format!("role must be 'solid' or 'fx', got '{other}'"))),
        };
        for i in self.targets(target)? {
            self.parts[i].material.role = parsed;
        }
        Ok(())
    }

    fn set_additive(&mut self, target: &str, additive: bool) -> PyResult<()> {
        for i in self.targets(target)? {
            self.parts[i].material.additive = additive;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (width, depth, res_x, res_y, heights, base_z=0.0, name=None))]
    fn add_terrain_mesh(
        &mut self,
        width: f64,
        depth: f64,
        res_x: usize,
        res_y: usize,
        heights: Vec<f64>,
        base_z: f64,
        name: Option<String>,
    ) -> PyResult<()> {
        positive(&[("width", width), ("depth", depth)])?;
        let name = self.new_name(name, "terrain")?;
        let part = mesh::terrain_slab(name, width, depth, res_x, res_y, &heights, base_z)
            .map_err(err)?;
        self.parts.push(part);
        Ok(())
    }

    #[pyo3(signature = (points, name=None))]
    fn add_convex_hull(&mut self, points: Vec<[f64; 3]>, name: Option<String>) -> PyResult<()> {
        let pts: Vec<DVec3> = points.into_iter().map(DVec3::from_array).collect();
        for &p in &pts {
            finite(p)?;
        }
        let name = self.new_name(name, "hull")?;
        self.push(csg::hull(name, &pts))
    }

    #[pyo3(signature = (target="all", fill=0.68))]
    fn auto_reframe(&mut self, target: &str, fill: f64) -> PyResult<()> {
        if target != "all" {
            let _ = self.targets(target)?;
        }
        if !(fill.is_finite() && (0.1..=0.98).contains(&fill)) {
            return Err(err(format!("fill must be between 0.1 and 0.98, got {fill:?}")));
        }
        self.lookdev.camera.target_part = target.to_string();
        self.lookdev.camera.position = None;
        self.lookdev.camera.target = None;
        self.lookdev.camera.fill = fill;
        self.lookdev.camera.frame_focal_mm = self.lookdev.camera.focal_length_mm;
        Ok(())
    }

    fn measure_clearance_json(&self, py: Python<'_>, a: &str, b: &str) -> PyResult<String> {
        let a_idx = self.targets(a)?;
        let b_idx = self.targets(b)?;
        let parts = &self.parts;
        py.detach(|| analysis::measure_clearance_json(parts, a, &a_idx, b, &b_idx))
            .map_err(err)
    }

    fn solid_bounds(&self) -> PyResult<([f64; 3], [f64; 3])> {
        if self.parts.is_empty() {
            return Err(err("scene is empty; add a shape first"));
        }
        let has_solid = self.parts.iter().any(|p| p.material.role == lookdev::PartRole::Solid);
        let (lo, hi) = mesh::bounds(
            self.parts
                .iter()
                .filter(|p| !has_solid || p.material.role == lookdev::PartRole::Solid)
                .flat_map(|p| p.world_positions()),
        );
        Ok((lo.to_array(), hi.to_array()))
    }

    fn raycast_surface_z(&self, target: &str, x: f64, y: f64) -> PyResult<RayHit> {
        let idxs = self.targets(target)?;
        Ok(analysis::raycast_surface_z(&self.parts, &idxs, x, y))
    }

    fn raycast_surface_points(
        &self,
        py: Python<'_>,
        target: &str,
        points: Vec<(f64, f64)>,
    ) -> PyResult<Vec<RayHit>> {
        let idxs = self.targets(target)?;
        let parts = &self.parts;
        Ok(py.detach(|| analysis::raycast_surface_points(parts, &idxs, &points)))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path, width, height, near=None, far=None, invert=true, bit_depth=8))]
    fn render_depth_map(
        &self,
        py: Python<'_>,
        path: &str,
        width: u32,
        height: u32,
        near: Option<f64>,
        far: Option<f64>,
        invert: bool,
        bit_depth: u8,
    ) -> PyResult<String> {
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| {
            wgpu_render::render_depth_map(parts, lookdev, path, width, height, near, far, invert, bit_depth)
        })
        .map_err(err)
    }

    #[pyo3(signature = (path, width, height, space="camera"))]
    fn render_normal_map(
        &self,
        py: Python<'_>,
        path: &str,
        width: u32,
        height: u32,
        space: &str,
    ) -> PyResult<String> {
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| wgpu_render::render_normal_map(parts, lookdev, path, width, height, space))
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (out, res=512, width=None, height=None, line_color=(0.05, 0.95, 1.0), line_width=1.2, shaded=true))]
    fn render_wireframe_pass(
        &self,
        py: Python<'_>,
        out: &str,
        res: u32,
        width: Option<u32>,
        height: Option<u32>,
        line_color: (f32, f32, f32),
        line_width: f32,
        shaded: bool,
    ) -> PyResult<String> {
        let (w, h) = resolve_wh(res, width, height)?;
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| {
            wgpu_render::render_wireframe_pass(
                parts,
                lookdev,
                out,
                w,
                h,
                [line_color.0, line_color.1, line_color.2],
                line_width,
                shaded,
            )
        })
        .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (out, res=512, width=None, height=None, padding_px=12, autocrop=true))]
    fn render_alpha_sticker(
        &self,
        py: Python<'_>,
        out: &str,
        res: u32,
        width: Option<u32>,
        height: Option<u32>,
        padding_px: u32,
        autocrop: bool,
    ) -> PyResult<String> {
        let (w, h) = resolve_wh(res, width, height)?;
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| wgpu_render::render_alpha_sticker(parts, lookdev, out, w, h, padding_px, autocrop))
            .map_err(err)
    }

    fn render_id_mask(
        &self,
        py: Python<'_>,
        path: &str,
        width: u32,
        height: u32,
    ) -> PyResult<String> {
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| wgpu_render::render_id_mask(parts, lookdev, path, width, height))
            .map_err(err)
    }

    fn render_clay_pass(
        &self,
        py: Python<'_>,
        path: &str,
        width: u32,
        height: u32,
    ) -> PyResult<String> {
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| wgpu_render::render_clay_pass(parts, lookdev, path, width, height))
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path, cols, rows, tile_w, tile_h, elevation_deg=25.0))]
    fn render_contact_sheet(
        &self,
        py: Python<'_>,
        path: &str,
        cols: u32,
        rows: u32,
        tile_w: u32,
        tile_h: u32,
        elevation_deg: f64,
    ) -> PyResult<String> {
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| {
            wgpu_render::render_contact_sheet(
                parts,
                lookdev,
                path,
                cols,
                rows,
                tile_w,
                tile_h,
                elevation_deg,
            )
        })
        .map_err(err)
    }

    #[pyo3(signature = (path, units_str="m", scale=None, views=None))]
    fn export_blueprint_svg(
        &self,
        py: Python<'_>,
        path: &str,
        units_str: &str,
        scale: Option<f64>,
        views: Option<Vec<String>>,
    ) -> PyResult<String> {
        self.require_parts()?;
        let parts = &self.parts;
        py.detach(|| io::export_blueprint_svg(parts, path, units_str, scale, views.as_deref()))
            .map_err(err)
    }
    // --- Phase 7: CAD Profiles, Repair/Shading, Importers, Normal Bake, Slots, Visibility, EXR, OBJ ---

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (outlines, height, slices=1, twist_deg=0.0, scale_top=(1.0, 1.0), name=None))]
    fn extrude_profile(
        &mut self,
        py: Python<'_>,
        outlines: Vec<Vec<(f64, f64)>>,
        height: f64,
        slices: i32,
        twist_deg: f64,
        scale_top: (f64, f64),
        name: Option<String>,
    ) -> PyResult<String> {
        let rings: Vec<Vec<[f64; 2]>> = outlines
            .iter()
            .map(|o| o.iter().map(|&(x, y)| [x, y]).collect())
            .collect();
        let final_name = self.new_name(name, "extrude")?;
        let fname_c = final_name.clone();
        let part = py
            .detach(|| csg::extrude_profile(fname_c, &rings, height, slices, twist_deg, scale_top))
            .map_err(err)?;
        self.parts.push(part);
        Ok(final_name)
    }

    #[pyo3(signature = (profile, angle_deg=360.0, segments=32, name=None))]
    fn revolve_profile(
        &mut self,
        py: Python<'_>,
        profile: Vec<(f64, f64)>,
        angle_deg: f64,
        segments: u32,
        name: Option<String>,
    ) -> PyResult<String> {
        let pts: Vec<[f64; 2]> = profile.into_iter().map(|(x, y)| [x, y]).collect();
        let final_name = self.new_name(name, "lathe")?;
        let fname_c = final_name.clone();
        let part = py
            .detach(|| csg::revolve_profile(fname_c, &pts, angle_deg, segments))
            .map_err(err)?;
        self.parts.push(part);
        Ok(final_name)
    }

    #[pyo3(signature = (outlines, delta, join_type="round", miter_limit=2.0, segments=16))]
    fn offset_profile_json(
        &self,
        py: Python<'_>,
        outlines: Vec<Vec<(f64, f64)>>,
        delta: f64,
        join_type: &str,
        miter_limit: f64,
        segments: u32,
    ) -> PyResult<String> {
        let rings: Vec<Vec<[f64; 2]>> = outlines
            .iter()
            .map(|o| o.iter().map(|&(x, y)| [x, y]).collect())
            .collect();
        let jt = join_type.to_string();
        let polys = py
            .detach(|| csg::offset_profile(&rings, delta, &jt, miter_limit, segments))
            .map_err(err)?;
        serde_json::to_string(&serde_json::json!({
            "outlines": polys,
            "count": polys.len(),
            "delta": delta,
            "join_type": join_type,
        }))
        .map_err(|e| err(e.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (target, normal, offset, cap=true, clear_inner=false, clear_outer=false, name_pos=None, name_neg=None))]
    fn bisect_mesh(
        &mut self,
        py: Python<'_>,
        target: &str,
        normal: [f64; 3],
        offset: f64,
        cap: bool,
        clear_inner: bool,
        clear_outer: bool,
        name_pos: Option<String>,
        name_neg: Option<String>,
    ) -> PyResult<String> {
        let idx = self.find_exact(target)?;
        let part = self.parts[idx].clone();
        let np = name_pos.unwrap_or_else(|| format!("{}_pos", part.name));
        let nn = name_neg.unwrap_or_else(|| format!("{}_neg", part.name));
        if !clear_outer {
            legal_name(&np)?;
        }
        if !clear_inner {
            legal_name(&nn)?;
        }
        let halves = py
            .detach(|| {
                csg::bisect_mesh(
                    &part,
                    DVec3::from_array(normal),
                    offset,
                    cap,
                    clear_inner,
                    clear_outer,
                    np,
                    nn,
                )
            })
            .map_err(err)?;
        let names: Vec<String> = halves.iter().map(|h| h.name.clone()).collect();
        self.parts.remove(idx);
        self.parts.extend(halves);
        serde_json::to_string(&serde_json::json!({
            "target": target,
            "parts": names,
            "cap": cap,
            "clear_inner": clear_inner,
            "clear_outer": clear_outer,
        }))
        .map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target="all"))]
    fn recalculate_normals(&mut self, py: Python<'_>, target: &str) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let mut results = Vec::with_capacity(idxs.len());
        for i in idxs {
            let p = &mut self.parts[i];
            let stats = py.detach(|| mesh::recalculate_normals(p)).map_err(err)?;
            results.push(stats);
        }
        let out = if results.len() == 1 {
            results.into_iter().next().unwrap_or(serde_json::Value::Null)
        } else {
            serde_json::json!({ "parts": results })
        };
        serde_json::to_string(&out).map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target="all", distance=1e-5))]
    fn merge_by_distance(
        &mut self,
        py: Python<'_>,
        target: &str,
        distance: f64,
    ) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let mut results = Vec::with_capacity(idxs.len());
        for i in idxs {
            let p = &mut self.parts[i];
            let stats = py
                .detach(|| mesh::merge_by_distance(p, distance))
                .map_err(err)?;
            results.push(stats);
        }
        let out = if results.len() == 1 {
            results.into_iter().next().unwrap_or(serde_json::Value::Null)
        } else {
            serde_json::json!({ "parts": results })
        };
        serde_json::to_string(&out).map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target="all", max_hole_edges=256))]
    fn fill_holes(
        &mut self,
        py: Python<'_>,
        target: &str,
        max_hole_edges: usize,
    ) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let mut results = Vec::with_capacity(idxs.len());
        for i in idxs {
            let p = &mut self.parts[i];
            let stats = py
                .detach(|| mesh::fill_holes(p, max_hole_edges))
                .map_err(err)?;
            results.push(stats);
        }
        let out = if results.len() == 1 {
            results.into_iter().next().unwrap_or(serde_json::Value::Null)
        } else {
            serde_json::json!({ "parts": results })
        };
        serde_json::to_string(&out).map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (target, mode="auto", angle_deg=35.0))]
    fn set_shading(&mut self, target: &str, mode: &str, angle_deg: f32) -> PyResult<()> {
        let m_low = mode.to_ascii_lowercase();
        if !matches!(m_low.as_str(), "flat" | "smooth" | "auto" | "weighted") {
            return Err(err(format!(
                "shading mode must be 'flat', 'smooth', 'auto', or 'weighted', got '{mode}'"
            )));
        }
        if !(angle_deg.is_finite() && (0.0..=180.0).contains(&angle_deg)) {
            return Err(err(format!(
                "angle_deg must be in 0..=180, got {angle_deg:?}"
            )));
        }
        for i in self.targets(target)? {
            self.parts[i].shading_mode = m_low.clone();
            self.parts[i].auto_smooth_angle_deg = angle_deg;
        }
        Ok(())
    }

    #[pyo3(signature = (path, scale=1.0, name=None))]
    fn import_mesh(
        &mut self,
        py: Python<'_>,
        path: &str,
        scale: f64,
        name: Option<String>,
    ) -> PyResult<String> {
        let path_s = path.to_string();
        let (mut imported, stats_str) = py
            .detach(|| import_io::import_mesh(&path_s, scale, name.as_deref()))
            .map_err(err)?;
        let mut rename_map: HashMap<String, String> = HashMap::new();
        let mut final_names = Vec::with_capacity(imported.len());
        for p in &mut imported {
            let orig = p.name.clone();
            let unique = if self.parts.iter().any(|x| matches(&x.name, &orig))
                || final_names.iter().any(|n| n == &orig)
            {
                let mut cand = orig.clone();
                let mut k = 1usize;
                while self.parts.iter().any(|x| matches(&x.name, &cand))
                    || final_names.iter().any(|n| n == &cand)
                {
                    cand = format!("{orig}_{k}");
                    k += 1;
                }
                cand
            } else {
                orig.clone()
            };
            rename_map.insert(orig, unique.clone());
            p.name = unique.clone();
            final_names.push(unique);
        }
        for p in &mut imported {
            if let Some(ref par) = p.parent {
                if let Some(mapped) = rename_map.get(par) {
                    p.parent = Some(mapped.clone());
                }
            }
        }
        self.parts.extend(imported);
        let mut stats: serde_json::Value =
            serde_json::from_str(&stats_str).map_err(|e| err(e.to_string()))?;
        stats["parts"] = serde_json::json!(final_names);
        serde_json::to_string(&stats).map_err(|e| err(e.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (low_target, high_target, out_path, width=512, height=512, max_ray_dist=None, cage_dist=None, space="tangent"))]
    fn bake_normal_map(
        &self,
        py: Python<'_>,
        low_target: &str,
        high_target: &str,
        out_path: &str,
        width: u32,
        height: u32,
        max_ray_dist: Option<f64>,
        cage_dist: Option<f64>,
        space: &str,
    ) -> PyResult<String> {
        let low_idx = self.targets(low_target)?;
        let high_idx = self.targets(high_target)?;
        let parts = &self.parts;
        py.detach(|| {
            analysis::bake_normal_map(
                parts,
                &low_idx,
                &high_idx,
                low_target,
                high_target,
                out_path,
                width,
                height,
                max_ray_dist,
                cage_dist,
                space,
            )
        })
        .map_err(err)
    }

    fn assign_material_slot(
        &mut self,
        target: &str,
        face_indices: Vec<usize>,
        mat_json: &str,
    ) -> PyResult<String> {
        let mat = parse_material_arg(mat_json)?;
        let idx = self.find_exact(target)?;
        let slot = self.parts[idx]
            .assign_material_slot(&face_indices, mat)
            .map_err(err)?;
        let slot_count = self.parts[idx].material_slots.len() + 1;
        serde_json::to_string(&serde_json::json!({
            "target": target,
            "slot": slot,
            "faces": face_indices.len(),
            "slot_count": slot_count,
        }))
        .map_err(|e| err(e.to_string()))
    }

    #[pyo3(signature = (origin, direction, target="all", max_distance=None, include_hidden=false))]
    fn raycast_json(
        &self,
        py: Python<'_>,
        origin: [f64; 3],
        direction: [f64; 3],
        target: &str,
        max_distance: Option<f64>,
        include_hidden: bool,
    ) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let parts = &self.parts;
        py.detach(|| {
            analysis::raycast_scene_json(parts, &idxs, origin, direction, max_distance, include_hidden)
        })
        .map_err(err)
    }

    #[pyo3(signature = (target, camera_pos=None, samples=9, ignore_fx=true))]
    fn check_occlusion_json(
        &self,
        py: Python<'_>,
        target: &str,
        camera_pos: Option<[f64; 3]>,
        samples: usize,
        ignore_fx: bool,
    ) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| {
            analysis::check_occlusion_json(parts, lookdev, &idxs, target, camera_pos, samples, ignore_fx)
        })
        .map_err(err)
    }

    #[pyo3(signature = (target="all", width=None, height=None, method="bbox"))]
    fn get_camera_coverage_json(
        &self,
        py: Python<'_>,
        target: &str,
        width: Option<u32>,
        height: Option<u32>,
        method: &str,
    ) -> PyResult<String> {
        let idxs = self.targets(target)?;
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| {
            analysis::get_camera_coverage_json(parts, lookdev, &idxs, target, width, height, method)
        })
        .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (target, viewport=None, render=None, shadow=None, ray=None, shadow_catcher=None, holdout=None))]
    fn set_visibility(
        &mut self,
        target: &str,
        viewport: Option<bool>,
        render: Option<bool>,
        shadow: Option<bool>,
        ray: Option<bool>,
        shadow_catcher: Option<bool>,
        holdout: Option<bool>,
    ) -> PyResult<()> {
        for i in self.targets(target)? {
            let p = &mut self.parts[i];
            if let Some(v) = viewport { p.visibility.viewport = v; }
            if let Some(v) = render { p.visibility.render = v; }
            if let Some(v) = shadow { p.visibility.shadow = v; }
            if let Some(v) = ray { p.visibility.ray = v; }
            if let Some(v) = shadow_catcher { p.shadow_catcher = v; }
            if let Some(v) = holdout { p.holdout = v; }
        }
        Ok(())
    }

    #[pyo3(signature = (out_path, width, height, passes, opts_json="{}"))]
    fn render_passes_exr(
        &self,
        py: Python<'_>,
        out_path: &str,
        width: u32,
        height: u32,
        passes: Vec<String>,
        opts_json: &str,
    ) -> PyResult<String> {
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| {
            wgpu_render::render_passes_exr(parts, lookdev, out_path, width, height, &passes, opts_json)
        })
        .map_err(err)
    }

    #[pyo3(signature = (path, factor=1.0, write_mtl=true))]
    fn write_obj(
        &self,
        py: Python<'_>,
        path: &str,
        factor: f64,
        write_mtl: bool,
    ) -> PyResult<String> {
        self.require_parts()?;
        let parts = &self.parts;
        py.detach(|| io::write_obj(parts, path, factor, write_mtl)).map_err(err)
    }
}

#[pyfunction]
#[pyo3(signature = (data, channels=4))]
fn linear_rgba_to_srgb_rgb24(
    py: Python<'_>,
    data: Vec<f32>,
    channels: usize,
) -> PyResult<Py<PyBytes>> {
    let rgb = py
        .detach(|| io::linear_to_srgb_rgb24(&data, channels))
        .map_err(err)?;
    Ok(PyBytes::new(py, &rgb).unbind())
}

#[pyfunction]
#[pyo3(signature = (path_a, path_b, diff_out=None))]
fn compare_render(
    py: Python<'_>,
    path_a: &str,
    path_b: &str,
    diff_out: Option<&str>,
) -> PyResult<String> {
    py.detach(|| io::compare_render(path_a, path_b, diff_out)).map_err(err)
}

#[pyfunction]
fn blend_rgb24_frames(py: Python<'_>, frames: Vec<Vec<u8>>) -> PyResult<Py<PyBytes>> {
    let out = py.detach(|| io::blend_rgb24_frames(&frames)).map_err(err)?;
    Ok(PyBytes::new(py, &out).unbind())
}

#[pymodule]
fn _nullmesh(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Scene>()?;
    m.add_function(wrap_pyfunction!(linear_rgba_to_srgb_rgb24, m)?)?;
    m.add_function(wrap_pyfunction!(compare_render, m)?)?;
    m.add_function(wrap_pyfunction!(blend_rgb24_frames, m)?)?;
    Ok(())
}
