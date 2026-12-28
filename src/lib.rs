mod analysis;
mod csg;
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
use pyo3::types::PyBytes;
use std::collections::HashMap;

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

#[pyclass]
struct Scene {
    parts: Vec<Part>,
    lookdev: Lookdev,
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

    /// Replaces the targets with one copy per (scale, offset). Members are numbered
    /// under the target's name, or under each part's own name for "all".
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
                for p in &mut copy.positions {
                    *p = *p * scale + offset;
                }
                if scale.element_product() < 0.0 {
                    copy.faces.iter_mut().for_each(|f| f.swap(1, 2));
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
        }
    }

    fn copy(&self) -> Self {
        Scene {
            parts: self.parts.clone(),
            lookdev: self.lookdev.clone(),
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
            targets.iter().flat_map(|&i| self.parts[i].positions.iter().copied()),
        );
        Ok((lo.to_array(), hi.to_array()))
    }

    /// Removes the named parts and returns them as their own scene.
    fn take(&mut self, target: &str) -> PyResult<Scene> {
        let targets = self.targets(target)?;
        let mut taken: Vec<Part> = targets.iter().rev().map(|&i| self.parts.remove(i)).collect();
        taken.reverse();
        Ok(Scene {
            parts: taken,
            lookdev: Lookdev::default(),
        })
    }

    /// Adds another scene's parts as they are (used to collect boolean tools).
    fn absorb(&mut self, other: PyRef<'_, Scene>) {
        self.parts.extend(other.parts.iter().cloned());
    }

    /// Adds a one-part shape under a name of its own.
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

    /// Adds several shapes as one named group; members are `name.1`, `name.2`...
    /// or `name.<label>`.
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

    fn translate(&mut self, x: f64, y: f64, z: f64, target: &str) -> PyResult<()> {
        self.apply(target, Transform::Translate(DVec3::new(x, y, z)))
    }

    fn rotate(&mut self, x: f64, y: f64, z: f64, target: &str) -> PyResult<()> {
        self.apply(target, Transform::Rotate(DVec3::new(x, y, z)))
    }

    fn scale(&mut self, x: f64, y: f64, z: f64, target: &str) -> PyResult<()> {
        positive(&[("x", x), ("y", y), ("z", z)])?; // negative scale would flip winding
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
            let part = &mut self.parts[i];
            part.positions.iter_mut().for_each(|p| *p = *p * scale + offset);
            part.faces.iter_mut().for_each(|f| f.swap(1, 2));
        }
        Ok(())
    }

    /// Returns (volume before, volume after) of the target parts.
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

    /// Scene statistics as a JSON string.
    fn analyze(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| serde_json::to_string(&mesh::analyze(&self.parts)))
            .map_err(|e| err(e.to_string()))
    }

    /// Uncapped list of colliding `PartRole::Solid` pairs as a JSON string.
    fn check_collisions_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| analysis::check_collisions_json(&self.parts))
            .map_err(err)
    }

    /// BVH inward ray-cast minimum wall thickness (in raw scene units) as a JSON string.
    fn min_wall_thickness_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| analysis::min_wall_thickness_json(&self.parts))
            .map_err(err)
    }

    /// Returns alpha coverage in percent.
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

    fn write_stl(&self, py: Python<'_>, path: &str, factor: f64) -> PyResult<()> {
        self.require_parts()?;
        py.detach(|| io::write_stl(&self.parts, path, factor)).map_err(err)
    }

    // --- Milestone 5: Role/blend, terrain/hull, layout analysis, vision passes, blueprint SVG ---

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
                .flat_map(|p| p.positions.iter().copied()),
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
    #[pyo3(signature = (path, width, height, near=None, far=None, invert=true))]
    fn render_depth_map(
        &self,
        py: Python<'_>,
        path: &str,
        width: u32,
        height: u32,
        near: Option<f64>,
        far: Option<f64>,
        invert: bool,
    ) -> PyResult<String> {
        let (parts, lookdev) = (&self.parts, &self.lookdev);
        py.detach(|| wgpu_render::render_depth_map(parts, lookdev, path, width, height, near, far, invert))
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

    #[pyo3(signature = (path, units_str="m", scale=None))]
    fn export_blueprint_svg(
        &self,
        py: Python<'_>,
        path: &str,
        units_str: &str,
        scale: Option<f64>,
    ) -> PyResult<String> {
        self.require_parts()?;
        let parts = &self.parts;
        py.detach(|| io::export_blueprint_svg(parts, path, units_str, scale))
            .map_err(err)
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

#[pymodule]
fn _nullmesh(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Scene>()?;
    m.add_function(wrap_pyfunction!(linear_rgba_to_srgb_rgb24, m)?)?;
    m.add_function(wrap_pyfunction!(compare_render, m)?)?;
    Ok(())
}
