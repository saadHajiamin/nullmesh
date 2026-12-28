//! Scene lookdev state: materials, lights, volumetric fog, ground plane, and camera framing.
//! Serde-serializable so Phase 4 (Mitsuba 3 pathtrace) can consume the same contract.

use crate::mesh::{bounds, Part};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

pub const MATERIAL_PRESETS: &[&str] = &[
    "matte_obsidian",
    "matte_clay",
    "brushed_metal",
    "anodized_dark",
    "ceramic_white",
    "studio_floor",
    "glass",
    "plastic",
];

pub const LIGHT_PRESETS: &[&str] = &["dramatic_rim", "soft_studio", "three_point", "top_spot"];

pub const CAMERA_PRESETS: &[&str] = &["3/4_hero", "front", "side", "right", "left", "back", "top", "iso"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartRole {
    #[default]
    Solid,
    Fx,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub preset: String,
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive_color: [f32; 3],
    pub emissive_strength: f32,
    pub ior: f32,
    pub transmission: f32,
    pub opacity: f32,
    #[serde(default)]
    pub additive: bool,
    pub role: PartRole,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            preset: "default".to_string(),
            base_color: [0.68, 0.70, 0.74],
            metallic: 0.0,
            roughness: 0.52,
            emissive_color: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            ior: 1.5,
            transmission: 0.0,
            opacity: 1.0,
            additive: false,
            role: PartRole::Solid,
        }
    }
}

impl Material {
    pub fn from_preset(name: &str) -> Result<Self, String> {
        let m = match name {
            "matte_obsidian" => Self {
                preset: name.to_string(),
                base_color: [0.028, 0.031, 0.038],
                metallic: 0.22,
                roughness: 0.40,
                ior: 1.52,
                ..Self::default()
            },
            "matte_clay" => Self {
                preset: name.to_string(),
                base_color: [0.58, 0.54, 0.50],
                metallic: 0.0,
                roughness: 0.85,
                ..Self::default()
            },
            "brushed_metal" => Self {
                preset: name.to_string(),
                base_color: [0.76, 0.78, 0.82],
                metallic: 0.92,
                roughness: 0.28,
                ..Self::default()
            },
            "anodized_dark" => Self {
                preset: name.to_string(),
                base_color: [0.10, 0.11, 0.13],
                metallic: 0.85,
                roughness: 0.34,
                ..Self::default()
            },
            "ceramic_white" => Self {
                preset: name.to_string(),
                base_color: [0.86, 0.85, 0.82],
                metallic: 0.0,
                roughness: 0.22,
                ior: 1.52,
                ..Self::default()
            },
            "studio_floor" => Self {
                preset: name.to_string(),
                base_color: [0.055, 0.062, 0.075],
                metallic: 0.06,
                roughness: 0.58,
                ..Self::default()
            },
            "glass" => Self {
                preset: name.to_string(),
                base_color: [0.88, 0.94, 0.99],
                metallic: 0.0,
                roughness: 0.06,
                ior: 1.5,
                transmission: 0.95,
                opacity: 0.35,
                ..Self::default()
            },
            "plastic" => Self {
                preset: name.to_string(),
                base_color: [0.22, 0.48, 0.80],
                metallic: 0.0,
                roughness: 0.38,
                ior: 1.49,
                ..Self::default()
            },
            other => {
                return Err(format!(
                    "unknown material preset '{other}'; available: {}",
                    MATERIAL_PRESETS.join(", ")
                ));
            }
        };
        Ok(m)
    }

    pub fn with_overrides(
        mut self,
        color: Option<[f32; 3]>,
        roughness: Option<f32>,
        metallic: Option<f32>,
        ior: Option<f32>,
        transmission: Option<f32>,
        opacity: Option<f32>,
    ) -> Result<Self, String> {
        if let Some(c) = color {
            validate_color(c, "color")?;
            self.base_color = c;
        }
        if let Some(r) = roughness {
            validate_unit(r, "roughness")?;
            self.roughness = r.max(0.02);
        }
        if let Some(m) = metallic {
            validate_unit(m, "metallic")?;
            self.metallic = m;
        }
        if let Some(i) = ior {
            if !(i.is_finite() && (1.0..=3.0).contains(&i)) {
                return Err(format!("ior must be between 1.0 and 3.0, got {i:?}"));
            }
            self.ior = i;
        }
        if let Some(t) = transmission {
            validate_unit(t, "transmission")?;
            self.transmission = t;
        }
        if let Some(o) = opacity {
            validate_unit(o, "opacity")?;
            self.opacity = o;
        }
        Ok(self)
    }
}

pub fn validate_color(c: [f32; 3], label: &str) -> Result<(), String> {
    if c.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 100.0) {
        Ok(())
    } else {
        Err(format!("{label} components must be finite numbers in 0..=100, got {c:?}"))
    }
}

pub fn validate_unit(v: f32, label: &str) -> Result<(), String> {
    if v.is_finite() && (0.0..=1.0).contains(&v) {
        Ok(())
    } else {
        Err(format!("{label} must be between 0.0 and 1.0, got {v:?}"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightKind {
    Directional,
    Point,
    Spot,
    Area,
}

impl LightKind {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "directional" | "dir" | "sun" => Ok(Self::Directional),
            "point" => Ok(Self::Point),
            "spot" => Ok(Self::Spot),
            "area" => Ok(Self::Area),
            other => Err(format!(
                "unknown light kind '{other}'; available: directional, point, spot, area"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Light {
    pub kind: LightKind,
    pub position: Option<[f64; 3]>,
    pub target: Option<[f64; 3]>,
    /// When true, `position` is a unit-radius offset relative to the scene bbox center.
    #[serde(default)]
    pub position_is_relative: bool,
    pub color: [f32; 3],
    pub intensity: f32,
    pub size: f32,
    pub cast_shadows: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fog {
    pub enabled: bool,
    pub density: f32,
    pub color: [f32; 3],
    pub height_falloff: f32,
    pub base_height: Option<f32>,
    pub start_distance: f32,
    pub max_distance: Option<f32>,
    pub anisotropy: f32,
}

impl Default for Fog {
    fn default() -> Self {
        Self {
            enabled: false,
            density: 0.05,
            color: [0.70, 0.78, 0.90],
            height_falloff: 0.5,
            base_height: None,
            start_distance: 0.0,
            max_distance: None,
            anisotropy: 0.3,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ground {
    pub enabled: bool,
    pub z: Option<f64>,
    pub size: Option<f64>,
    pub material: Material,
}

impl Default for Ground {
    fn default() -> Self {
        Self {
            enabled: false,
            z: None,
            size: None,
            material: Material::from_preset("studio_floor").expect("valid preset"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub preset: String,
    pub position: Option<[f64; 3]>,
    pub target: Option<[f64; 3]>,
    pub target_part: String,
    pub up: [f64; 3],
    pub focal_length_mm: f64,
    /// Focal length active when framing distance is computed, so subsequent
    /// `set_focal_length()` calls visibly zoom in/out like a real lens swap.
    pub frame_focal_mm: f64,
    pub fill: f64,
    pub ortho: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            preset: "3/4_hero".to_string(),
            position: None,
            target: None,
            target_part: "all".to_string(),
            up: [0.0, 0.0, 1.0],
            focal_length_mm: 50.0,
            frame_focal_mm: 50.0,
            fill: 0.68,
            ortho: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lookdev {
    pub lights: Vec<Light>,
    pub ambient_color: [f32; 3],
    pub ambient_strength: f32,
    pub background_color: [f32; 3],
    pub fog: Fog,
    pub ground: Ground,
    pub camera: Camera,
}

impl Default for Lookdev {
    fn default() -> Self {
        let mut l = Self {
            lights: Vec::new(),
            ambient_color: [0.18, 0.22, 0.30],
            ambient_strength: 0.34,
            background_color: [0.032, 0.038, 0.052],
            fog: Fog::default(),
            ground: Ground::default(),
            camera: Camera::default(),
        };
        l.apply_light_preset("three_point", None, None).expect("default preset");
        l
    }
}

fn rel_light(
    kind: LightKind,
    offset: [f64; 3],
    color: [f32; 3],
    intensity: f32,
    size: f32,
    cast_shadows: bool,
) -> Light {
    Light {
        kind,
        position: Some(offset),
        target: None,
        position_is_relative: true,
        color,
        intensity,
        size,
        cast_shadows,
    }
}

impl Lookdev {
    pub fn apply_light_preset(
        &mut self,
        preset: &str,
        intensity: Option<f32>,
        color: Option<[f32; 3]>,
    ) -> Result<(), String> {
        let scale = match intensity {
            Some(v) if v.is_finite() && (0.0..=1000.0).contains(&v) => v,
            Some(v) => return Err(format!("light intensity must be in 0..=1000, got {v:?}")),
            None => 1.0,
        };
        let tint = match color {
            Some(c) => {
                validate_color(c, "light color")?;
                c
            }
            None => [1.0, 1.0, 1.0],
        };

        let (mut lights, amb_c, amb_s, bg) = match preset {
            "dramatic_rim" => (
                vec![
                    // Warm key front-left-high casting crisp studio shadow.
                    rel_light(LightKind::Directional, [-2.4, -2.0, 2.3], [1.0, 0.90, 0.78], 2.5, 0.6, true),
                    // Strong cool rear rim tracing upper/back silhouette edges.
                    rel_light(LightKind::Directional, [-0.5, 2.8, 1.4], [0.40, 0.70, 1.0], 5.2, 0.8, false),
                    // Secondary right-rear kicker separating the dark flank from backdrop.
                    rel_light(LightKind::Directional, [2.8, 1.2, 0.9], [0.58, 0.78, 1.0], 2.8, 0.7, false),
                    // Restrained fill so obsidian shadow planes retain form.
                    rel_light(LightKind::Directional, [2.2, -2.2, 0.6], [0.52, 0.62, 0.80], 0.52, 1.2, false),
                ],
                [0.14, 0.19, 0.28],
                0.28,
                [0.022, 0.028, 0.042],
            ),
            "soft_studio" => (
                vec![
                    rel_light(LightKind::Area, [-2.2, -2.4, 2.6], [1.0, 0.98, 0.95], 2.6, 2.4, true),
                    rel_light(LightKind::Area, [2.8, -1.6, 1.8], [0.85, 0.91, 1.0], 1.7, 2.8, false),
                    rel_light(LightKind::Directional, [0.0, 2.8, 1.8], [0.95, 0.96, 1.0], 1.4, 1.5, false),
                ],
                [0.36, 0.39, 0.44],
                0.55,
                [0.085, 0.092, 0.108],
            ),
            "three_point" => (
                vec![
                    rel_light(LightKind::Directional, [-2.2, -2.2, 2.4], [1.0, 0.94, 0.86], 3.0, 0.8, true),
                    rel_light(LightKind::Directional, [2.5, -1.8, 1.1], [0.68, 0.80, 1.0], 1.1, 1.4, false),
                    rel_light(LightKind::Directional, [0.4, 2.7, 1.6], [0.92, 0.95, 1.0], 2.8, 0.8, false),
                ],
                [0.20, 0.23, 0.30],
                0.34,
                [0.032, 0.038, 0.052],
            ),
            "top_spot" => (
                vec![
                    rel_light(LightKind::Spot, [0.2, -0.3, 3.8], [1.0, 0.95, 0.88], 4.8, 0.5, true),
                    rel_light(LightKind::Directional, [-1.2, 2.4, 0.9], [0.48, 0.65, 0.95], 1.4, 0.8, false),
                ],
                [0.10, 0.12, 0.18],
                0.18,
                [0.015, 0.018, 0.026],
            ),
            other => {
                return Err(format!(
                    "unknown light preset '{other}'; available: {}",
                    LIGHT_PRESETS.join(", ")
                ));
            }
        };

        for light in &mut lights {
            light.intensity *= scale;
            if color.is_some() {
                light.color = [
                    light.color[0] * tint[0],
                    light.color[1] * tint[1],
                    light.color[2] * tint[2],
                ];
            }
        }
        self.lights = lights;
        self.ambient_color = amb_c;
        self.ambient_strength = amb_s;
        self.background_color = bg;
        Ok(())
    }

    pub fn add_custom_light(
        &mut self,
        kind: LightKind,
        intensity: Option<f32>,
        color: Option<[f32; 3]>,
        position: Option<[f64; 3]>,
        target: Option<[f64; 3]>,
    ) -> Result<(), String> {
        let intens = intensity.unwrap_or(3.0);
        if !(intens.is_finite() && (0.0..=1000.0).contains(&intens)) {
            return Err(format!("light intensity must be in 0..=1000, got {intens:?}"));
        }
        let col = color.unwrap_or([1.0, 0.97, 0.92]);
        validate_color(col, "light color")?;
        if let Some(p) = position {
            if !p.iter().all(|v| v.is_finite()) {
                return Err(format!("light position must be finite, got {p:?}"));
            }
        }
        if let Some(t) = target {
            if !t.iter().all(|v| v.is_finite()) {
                return Err(format!("light target must be finite, got {t:?}"));
            }
        }
        let (pos, is_rel) = match position {
            Some(p) => (Some(p), false),
            None => (Some([-2.0, -1.8, 2.5]), true),
        };
        self.lights.push(Light {
            kind,
            position: pos,
            target,
            position_is_relative: is_rel,
            color: col,
            intensity: intens,
            size: 1.0,
            cast_shadows: self.lights.is_empty(),
        });
        Ok(())
    }
}

pub fn scene_bounds(parts: &[Part]) -> (DVec3, DVec3, DVec3, f64) {
    if parts.is_empty() {
        return (DVec3::splat(-0.5), DVec3::splat(0.5), DVec3::ZERO, 0.866_025_4);
    }
    let (lo, hi) = bounds(parts.iter().flat_map(|p| p.positions.iter().copied()));
    let center = (lo + hi) * 0.5;
    let radius = ((hi - lo).length() * 0.5).max(1e-5);
    (lo, hi, center, radius)
}

pub fn camera_view_direction(preset: &str) -> Result<(DVec3, DVec3), String> {
    let dir = match preset {
        "3/4_hero" => {
            let az = 38.0_f64.to_radians();
            let el = 26.0_f64.to_radians();
            (DVec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()), DVec3::Z)
        }
        "front" => (DVec3::new(0.0, -1.0, 0.0), DVec3::Z),
        "back" => (DVec3::new(0.0, 1.0, 0.0), DVec3::Z),
        "side" | "right" => (DVec3::new(1.0, 0.0, 0.0), DVec3::Z),
        "left" => (DVec3::new(-1.0, 0.0, 0.0), DVec3::Z),
        "top" => (DVec3::new(0.0, -1e-4, 1.0).normalize(), DVec3::Y),
        "iso" => (DVec3::new(1.0, -1.0, 1.0).normalize(), DVec3::Z),
        other => {
            return Err(format!(
                "unknown camera preset '{other}'; available: {}",
                CAMERA_PRESETS.join(", ")
            ));
        }
    };
    Ok(dir)
}

pub fn vertical_fov_rad(focal_length_mm: f64) -> f64 {
    2.0 * (24.0 / (2.0 * focal_length_mm)).atan()
}

#[derive(Clone, Debug, Serialize)]
pub struct ResolvedCamera {
    pub eye: [f64; 3],
    pub position: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub fov_y_rad: f64,
    pub fov_y_deg: f64,
    pub near: f64,
    pub far: f64,
    pub focal_length_mm: f64,
    pub ortho: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ResolvedLight {
    pub kind: LightKind,
    pub position: [f64; 3],
    pub target: [f64; 3],
    pub direction: [f64; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub size: f32,
    pub cast_shadows: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ResolvedGround {
    pub enabled: bool,
    pub z: f64,
    pub size: f64,
    pub material: Material,
}

pub fn resolve_camera(cam: &Camera, parts: &[Part], aspect: f64) -> ResolvedCamera {
    let (scene_lo, scene_hi, scene_center, scene_radius) = scene_bounds(parts);
    let focus_parts: Vec<&Part> = if cam.target_part == "all" || parts.is_empty() {
        let solids: Vec<&Part> = parts
            .iter()
            .filter(|p| p.material.role == PartRole::Solid && !p.positions.is_empty())
            .collect();
        if solids.is_empty() {
            parts.iter().collect()
        } else {
            solids
        }
    } else {
        let matched: Vec<&Part> = parts
            .iter()
            .filter(|p| {
                p.name
                    .strip_prefix(&cam.target_part)
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
            })
            .collect();
        if matched.is_empty() {
            parts.iter().collect()
        } else {
            matched
        }
    };
    let (lo, hi) = if focus_parts.is_empty() {
        (scene_lo, scene_hi)
    } else {
        bounds(focus_parts.iter().flat_map(|p| p.positions.iter().copied()))
    };
    let target = cam
        .target
        .map(DVec3::from_array)
        .unwrap_or_else(|| (lo + hi) * 0.5);

    let (default_back, default_up) =
        camera_view_direction(&cam.preset).unwrap_or_else(|_| camera_view_direction("3/4_hero").unwrap());

    let fov_y = vertical_fov_rad(cam.focal_length_mm);
    let frame_fov_y = vertical_fov_rad(cam.frame_focal_mm);

    let (eye, up) = if let Some(pos) = cam.position {
        let eye = DVec3::from_array(pos);
        let back = (eye - target).try_normalize().unwrap_or(default_back);
        let up_in = DVec3::from_array(cam.up).try_normalize().unwrap_or(DVec3::Z);
        let up = if back.dot(up_in).abs() > 0.999 {
            DVec3::Y
        } else {
            up_in
        };
        (eye, up)
    } else {
        let back = default_back.normalize();
        let up_ref = if back.dot(default_up).abs() > 0.999 {
            DVec3::Y
        } else {
            default_up.normalize()
        };
        let right = up_ref.cross(back).normalize();
        let cam_up = back.cross(right).normalize();
        let tan_y = (frame_fov_y * 0.5).tan();
        let tan_x = tan_y * aspect.max(0.1);
        let fill = cam.fill.clamp(0.1, 0.98);

        let mut dist = scene_radius * 0.5;
        for sx in [lo.x, hi.x] {
            for sy in [lo.y, hi.y] {
                for sz in [lo.z, hi.z] {
                    let q = DVec3::new(sx, sy, sz) - target;
                    let rx = q.dot(right).abs();
                    let ry = q.dot(cam_up).abs();
                    let rz = q.dot(back);
                    dist = dist.max(rx / (fill * tan_x) + rz);
                    dist = dist.max(ry / (fill * tan_y) + rz);
                }
            }
        }
        let focus_radius = ((hi - lo).length() * 0.5).max(1e-5);
        dist = dist.max(focus_radius * 1.15).max(1e-4);
        (target + back * dist, cam_up)
    };

    let d_center = (eye - scene_center).length().max(scene_radius);
    let near = (d_center - scene_radius * 2.2)
        .max(scene_radius * 0.01)
        .max(d_center * 0.005)
        .max(1e-6);
    let far = (d_center + scene_radius * 60.0).max(near * 2000.0);

    ResolvedCamera {
        eye: eye.to_array(),
        position: eye.to_array(),
        target: target.to_array(),
        up: up.to_array(),
        fov_y_rad: fov_y,
        fov_y_deg: fov_y * 180.0 / PI,
        near,
        far,
        focal_length_mm: cam.focal_length_mm,
        ortho: cam.ortho,
    }
}

pub fn resolve_lights(lookdev: &Lookdev, parts: &[Part]) -> Vec<ResolvedLight> {
    let (_lo, _hi, center, radius) = scene_bounds(parts);
    lookdev
        .lights
        .iter()
        .map(|l| {
            let tgt = l.target.map(DVec3::from_array).unwrap_or(center);
            let pos = match l.position {
                Some(p) if l.position_is_relative => center + DVec3::from_array(p) * radius,
                Some(p) => DVec3::from_array(p),
                None => center + DVec3::new(-2.0, -2.0, 2.5) * radius,
            };
            let dir = (tgt - pos).try_normalize().unwrap_or(DVec3::NEG_Z);
            ResolvedLight {
                kind: l.kind,
                position: pos.to_array(),
                target: tgt.to_array(),
                direction: dir.to_array(),
                color: l.color,
                intensity: l.intensity,
                size: if l.position_is_relative {
                    l.size * radius as f32
                } else {
                    l.size
                },
                cast_shadows: l.cast_shadows,
            }
        })
        .collect()
}

pub fn resolve_ground(ground: &Ground, parts: &[Part]) -> ResolvedGround {
    let (lo, _hi, _center, radius) = scene_bounds(parts);
    let z = ground.z.unwrap_or(lo.z);
    let size = ground.size.unwrap_or((radius * 40.0).max(1e-3));
    ResolvedGround {
        enabled: ground.enabled,
        z,
        size,
        material: ground.material.clone(),
    }
}

#[derive(Serialize)]
struct PartPayload<'a> {
    name: &'a str,
    vertex_count: usize,
    face_count: usize,
    bounds: Option<([f64; 3], [f64; 3])>,
    material: &'a Material,
}

#[derive(Serialize)]
struct RenderPayload<'a> {
    parts: Vec<PartPayload<'a>>,
    scene_center: [f64; 3],
    scene_radius: f64,
    background_color: [f32; 3],
    ambient_color: [f32; 3],
    ambient_strength: f32,
    camera: ResolvedCamera,
    lights: Vec<ResolvedLight>,
    fog: &'a Fog,
    ground: ResolvedGround,
}

pub fn export_render_payload_json(parts: &[Part], lookdev: &Lookdev) -> Result<String, String> {
    let (_lo, _hi, center, radius) = scene_bounds(parts);
    let payload = RenderPayload {
        parts: parts
            .iter()
            .map(|p| PartPayload {
                name: &p.name,
                vertex_count: p.positions.len(),
                face_count: p.faces.len(),
                bounds: (!p.positions.is_empty()).then(|| {
                    let (a, b) = p.bounds();
                    (a.to_array(), b.to_array())
                }),
                material: &p.material,
            })
            .collect(),
        scene_center: center.to_array(),
        scene_radius: radius,
        background_color: lookdev.background_color,
        ambient_color: lookdev.ambient_color,
        ambient_strength: lookdev.ambient_strength,
        camera: resolve_camera(&lookdev.camera, parts, 16.0 / 9.0),
        lights: resolve_lights(lookdev, parts),
        fog: &lookdev.fog,
        ground: resolve_ground(&lookdev.ground, parts),
    };
    serde_json::to_string(&payload).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::cuboid;

    #[test]
    fn material_presets_all_valid_and_distinct() {
        for name in MATERIAL_PRESETS {
            let m = Material::from_preset(name).unwrap();
            assert_eq!(m.preset, *name);
            assert!((0.0..=1.0).contains(&m.metallic));
            assert!((0.0..=1.0).contains(&m.roughness));
            assert!(m.ior >= 1.0);
        }
        assert!(Material::from_preset("unobtanium").is_err());
        let obs = Material::from_preset("matte_obsidian").unwrap();
        let wht = Material::from_preset("ceramic_white").unwrap();
        assert!(obs.base_color[0] < wht.base_color[0]);
    }

    #[test]
    fn material_override_validation() {
        let m = Material::from_preset("plastic")
            .unwrap()
            .with_overrides(Some([0.9, 0.1, 0.2]), Some(0.1), Some(0.5), Some(1.6), None, Some(0.8))
            .unwrap();
        assert_eq!(m.base_color, [0.9, 0.1, 0.2]);
        assert_eq!(m.roughness, 0.1);
        assert_eq!(m.metallic, 0.5);
        assert_eq!(m.ior, 1.6);
        assert_eq!(m.opacity, 0.8);
        assert!(Material::default()
            .with_overrides(None, Some(1.5), None, None, None, None)
            .is_err());
        assert!(Material::default()
            .with_overrides(None, None, None, Some(0.5), None, None)
            .is_err());
    }

    #[test]
    fn light_presets_and_relative_scaling() {
        let mut ld = Lookdev::default();
        for name in LIGHT_PRESETS {
            ld.apply_light_preset(name, None, None).unwrap();
            assert!(!ld.lights.is_empty());
        }
        assert!(ld.apply_light_preset("disco", None, None).is_err());
        ld.apply_light_preset("dramatic_rim", None, None).unwrap();
        let small = resolve_lights(&ld, &[cuboid("s".into(), 0.01, 0.01, 0.01)]);
        let big = resolve_lights(&ld, &[cuboid("b".into(), 10.0, 10.0, 10.0)]);
        let ds = DVec3::from_array(small[0].position).length();
        let db = DVec3::from_array(big[0].position).length();
        assert!((db / ds - 1000.0).abs() < 1e-3);
    }

    #[test]
    fn camera_fov_and_framing_scale_across_units() {
        let f50 = vertical_fov_rad(50.0);
        let expected = 2.0 * (24.0_f64 / 100.0).atan();
        assert!((f50 - expected).abs() < 1e-9);
        assert!(vertical_fov_rad(24.0) > vertical_fov_rad(85.0));

        let cam = Camera::default();
        let c_mm = resolve_camera(&cam, &[cuboid("b".into(), 100.0, 100.0, 100.0)], 16.0 / 9.0);
        let c_m = resolve_camera(&cam, &[cuboid("b".into(), 0.1, 0.1, 0.1)], 16.0 / 9.0);
        let d_mm = DVec3::from_array(c_mm.eye).length();
        let d_m = DVec3::from_array(c_m.eye).length();
        assert!((d_mm / d_m - 1000.0).abs() < 1e-3);
        assert!(c_mm.near > 0.0 && c_mm.far > c_mm.near);
        assert!(c_m.near > 0.0 && c_m.far > c_m.near);
    }

    #[test]
    fn ground_auto_seats_at_bbox_min_z() {
        let mut part = cuboid("b".into(), 2.0, 2.0, 1.0);
        for p in &mut part.positions {
            p.z += 3.0;
        }
        let g = resolve_ground(
            &Ground { enabled: true, ..Ground::default() },
            &[part],
        );
        assert!((g.z - 2.5).abs() < 1e-9);
        assert!(g.size >= 20.0);
    }

    #[test]
    fn empty_scene_payload_is_valid_json() {
        let json = export_render_payload_json(&[], &Lookdev::default()).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(val["parts"].as_array().unwrap().len(), 0);
        assert!(val["camera"]["near"].as_f64().unwrap() > 0.0);
    }
}
