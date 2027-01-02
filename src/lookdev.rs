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

pub const SHADER_MODES: &[&str] = &[
    "pbr",
    "glass",
    "subsurface",
    "anisotropic",
    "hologram",
    "toon",
    "carbon_fiber",
    "wood_grain",
    "concrete",
    "marble",
    "brick_wall",
    "iridescent",
    "chrome",
    "fabric_weave",
    "wet_asphalt",
    "circuit_board",
];

pub const GOBO_PATTERNS: &[&str] = &["none", "blinds", "leaves", "grid", "dots"];
pub const AREA_SHAPES: &[&str] = &["rect", "disc"];
pub const LUT_PRESETS: &[&str] = &["none", "noir", "matte", "teal_orange", "warm", "cool", "vintage"];
pub const BACKDROP_MODES: &[&str] = &["cyclorama", "gradient", "solid", "transparent", "starfield"];
pub const BLEND_MODES: &[&str] = &["none", "height", "slope", "noise", "ao"];
pub const VIEW_TRANSFORMS: &[&str] = &["Filmic", "ACES", "AgX", "Standard", "Raw"];
pub const COLOR_LOOKS: &[&str] = &[
    "None",
    "Very High Contrast",
    "High Contrast",
    "Medium High Contrast",
    "Base Contrast",
    "Medium Low Contrast",
    "Low Contrast",
    "Very Low Contrast",
    "Punchy",
];

pub fn shader_mode_id(mode: &str) -> u32 {
    SHADER_MODES
        .iter()
        .position(|&m| m == mode)
        .unwrap_or(0) as u32
}

pub fn gobo_pattern_id(pattern: &str) -> f32 {
    GOBO_PATTERNS
        .iter()
        .position(|&p| p == pattern)
        .unwrap_or(0) as f32
}

pub fn lut_preset_id(lut: &str) -> f32 {
    LUT_PRESETS
        .iter()
        .position(|&p| p == lut)
        .unwrap_or(0) as f32
}

pub fn backdrop_mode_id(mode: &str) -> f32 {
    BACKDROP_MODES
        .iter()
        .position(|&m| m == mode)
        .unwrap_or(0) as f32
}

pub fn blend_mode_id(mode: &str) -> f32 {
    BLEND_MODES
        .iter()
        .position(|&m| m == mode)
        .unwrap_or(0) as f32
}

pub fn view_transform_id(name: &str) -> f32 {
    match name.to_ascii_lowercase().as_str() {
        "agx" => 1.0,
        "standard" => 2.0,
        "raw" => 3.0,
        _ => 0.0, // Filmic / ACES
    }
}

pub fn color_look_params(name: &str) -> (f32, f32) {
    match name.to_ascii_lowercase().as_str() {
        "very high contrast" => (1.55, 1.08),
        "high contrast" => (1.32, 1.05),
        "medium high contrast" => (1.18, 1.02),
        "medium low contrast" => (0.88, 0.96),
        "low contrast" => (0.76, 0.92),
        "very low contrast" => (0.62, 0.85),
        "punchy" => (1.24, 1.28),
        _ => (1.0, 1.0), // None / Base Contrast
    }
}

fn default_clearcoat_roughness() -> f32 {
    0.1
}
fn default_subsurface_color() -> [f32; 3] {
    [1.0, 0.35, 0.25]
}
fn default_subsurface_radius() -> f32 {
    0.2
}
fn default_secondary_color() -> [f32; 3] {
    [0.25, 0.27, 0.30]
}
fn default_wear_color() -> [f32; 3] {
    [0.76, 0.78, 0.80]
}
fn default_rust_color() -> [f32; 3] {
    [0.43, 0.165, 0.045]
}
fn default_dust_color() -> [f32; 3] {
    [0.52, 0.48, 0.42]
}
fn default_outline_color() -> [f32; 3] {
    [0.02, 0.02, 0.03]
}
fn default_triplanar_blend() -> f32 {
    4.0
}
fn default_blend_mode() -> String {
    "none".to_string()
}
fn default_blend_params() -> [f32; 4] {
    [0.5, 0.15, 2.0, 1.0]
}
fn default_view_transform() -> String {
    "Filmic".to_string()
}
fn default_color_look() -> String {
    "None".to_string()
}
fn default_shader_mode() -> String {
    "pbr".to_string()
}
fn default_shader_scale() -> f32 {
    1.0
}
fn default_cone_angle_deg() -> f32 {
    45.0
}
fn default_spot_softness() -> f32 {
    0.25
}
fn default_area_shape() -> String {
    "rect".to_string()
}
fn default_one_f32() -> f32 {
    1.0
}
fn default_gobo_pattern() -> String {
    "none".to_string()
}
fn default_gobo_scale() -> f32 {
    2.0
}
fn default_aperture_fstop() -> f32 {
    2.8
}
fn default_white_balance_k() -> f32 {
    6500.0
}
fn default_sun_elevation() -> f32 {
    35.0
}
fn default_sun_azimuth() -> f32 {
    45.0
}
fn default_sun_turbidity() -> f32 {
    2.5
}
fn default_caustics_scale() -> f32 {
    3.0
}
fn default_caustics_color() -> [f32; 3] {
    [0.75, 0.92, 1.0]
}
fn default_true() -> bool {
    true
}
fn default_bloom_strength() -> f32 {
    0.35
}
fn default_vignette_radius() -> f32 {
    0.75
}
fn default_lut_preset() -> String {
    "none".to_string()
}
fn default_color_grade() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
fn default_backdrop_mode() -> String {
    "cyclorama".to_string()
}
fn default_backdrop_color_a() -> [f32; 3] {
    [0.02, 0.025, 0.035]
}
fn default_backdrop_color_b() -> [f32; 3] {
    [0.08, 0.11, 0.16]
}
fn default_backdrop_seed() -> u64 {
    42
}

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
    // Phase 6 extended PBR, procedural shader & weathering parameters
    #[serde(default)]
    pub clearcoat: f32,
    #[serde(default = "default_clearcoat_roughness")]
    pub clearcoat_roughness: f32,
    #[serde(default)]
    pub subsurface: f32,
    #[serde(default = "default_subsurface_color")]
    pub subsurface_color: [f32; 3],
    #[serde(default = "default_subsurface_radius")]
    pub subsurface_radius: f32,
    #[serde(default)]
    pub anisotropy: f32,
    #[serde(default)]
    pub anisotropy_rotation: f32,
    #[serde(default)]
    pub sheen: f32,
    #[serde(default = "default_secondary_color")]
    pub secondary_color: [f32; 3],
    #[serde(default = "default_shader_mode")]
    pub shader_mode: String,
    #[serde(default = "default_shader_scale")]
    pub shader_scale: f32,
    #[serde(default)]
    pub shader_params: [f32; 4],
    #[serde(default)]
    pub edge_wear: f32,
    #[serde(default)]
    pub grime: f32,
    #[serde(default)]
    pub rust: f32,
    #[serde(default)]
    pub dust_amount: f32,
    #[serde(default)]
    pub snow_amount: f32,
    #[serde(default)]
    pub wetness: f32,
    // P6-V dedicated overlay/outline color slots (preserving secondary_color for procedural shaders)
    #[serde(default = "default_wear_color")]
    pub wear_color: [f32; 3],
    #[serde(default = "default_rust_color")]
    pub rust_color: [f32; 3],
    #[serde(default = "default_dust_color")]
    pub dust_color: [f32; 3],
    #[serde(default = "default_outline_color")]
    pub outline_color: [f32; 3],
    // Phase 7 textures, decals, triplanar mapping, and single-level material blending
    #[serde(default)]
    pub albedo_tex_path: Option<String>,
    #[serde(default)]
    pub roughness_tex_path: Option<String>,
    #[serde(default)]
    pub metallic_tex_path: Option<String>,
    #[serde(default)]
    pub normal_tex_path: Option<String>,
    #[serde(default = "default_one_f32")]
    pub normal_strength: f32,
    #[serde(default)]
    pub tex_alpha_cutout: bool,
    #[serde(default)]
    pub triplanar_enabled: bool,
    #[serde(default = "default_one_f32")]
    pub triplanar_scale: f32,
    #[serde(default = "default_triplanar_blend")]
    pub triplanar_blend: f32,
    #[serde(default = "default_blend_mode")]
    pub blend_mode: String,
    #[serde(default = "default_blend_params")]
    pub blend_params: [f32; 4],
    #[serde(default)]
    pub blend_material: Option<Box<Material>>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMaterial {
    pub base_color_metallic: [f32; 4], // [0]
    pub emissive_roughness: [f32; 4],  // [1]
    pub opt_params: [f32; 4],          // [2]
    pub clear_sss: [f32; 4],           // [3]
    pub sss_color_aniso: [f32; 4],     // [4]
    pub secondary_aniso_rot: [f32; 4], // [5]
    pub shader_info: [f32; 4],         // [6]
    pub shader_params: [f32; 4],       // [7]
    pub weather_a: [f32; 4],           // [8]
    pub weather_b: [f32; 4],           // [9]  snow, wetness, is_shadow_catcher, is_holdout
    pub wear_color_pad: [f32; 4],      // [10]
    pub rust_color_pad: [f32; 4],      // [11]
    pub dust_color_pad: [f32; 4],      // [12]
    pub outline_color_pad: [f32; 4],   // [13]
    pub tex_indices: [f32; 4],         // [14] albedo, roughness, metallic, normal (-1 = none)
    pub triplanar_params: [f32; 4],    // [15] enabled, scale, blend, normal_strength
    pub blend_info: [f32; 4],          // [16] blend_mode_id, blend_mat_idx, threshold, softness
    pub blend_extra: [f32; 4],         // [17] scale, strength, tex_alpha_cutout, 0.0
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
            clearcoat: 0.0,
            clearcoat_roughness: default_clearcoat_roughness(),
            subsurface: 0.0,
            subsurface_color: default_subsurface_color(),
            subsurface_radius: default_subsurface_radius(),
            anisotropy: 0.0,
            anisotropy_rotation: 0.0,
            sheen: 0.0,
            secondary_color: default_secondary_color(),
            shader_mode: default_shader_mode(),
            shader_scale: default_shader_scale(),
            shader_params: [0.0; 4],
            edge_wear: 0.0,
            grime: 0.0,
            rust: 0.0,
            dust_amount: 0.0,
            snow_amount: 0.0,
            wetness: 0.0,
            wear_color: default_wear_color(),
            rust_color: default_rust_color(),
            dust_color: default_dust_color(),
            outline_color: default_outline_color(),
            albedo_tex_path: None,
            roughness_tex_path: None,
            metallic_tex_path: None,
            normal_tex_path: None,
            normal_strength: 1.0,
            tex_alpha_cutout: false,
            triplanar_enabled: false,
            triplanar_scale: 1.0,
            triplanar_blend: default_triplanar_blend(),
            blend_mode: default_blend_mode(),
            blend_params: default_blend_params(),
            blend_material: None,
        }
    }
}

impl Material {
    pub fn to_gpu(&self) -> GpuMaterial {
        GpuMaterial {
            base_color_metallic: [
                self.base_color[0],
                self.base_color[1],
                self.base_color[2],
                self.metallic,
            ],
            emissive_roughness: [
                self.emissive_color[0] * self.emissive_strength,
                self.emissive_color[1] * self.emissive_strength,
                self.emissive_color[2] * self.emissive_strength,
                self.roughness,
            ],
            opt_params: [self.ior, self.transmission, self.opacity, self.clearcoat],
            clear_sss: [
                self.clearcoat_roughness,
                self.subsurface,
                self.subsurface_radius,
                self.sheen,
            ],
            sss_color_aniso: [
                self.subsurface_color[0],
                self.subsurface_color[1],
                self.subsurface_color[2],
                self.anisotropy,
            ],
            secondary_aniso_rot: [
                self.secondary_color[0],
                self.secondary_color[1],
                self.secondary_color[2],
                self.anisotropy_rotation.to_radians(),
            ],
            shader_info: [
                shader_mode_id(&self.shader_mode) as f32,
                self.shader_scale,
                if self.role == PartRole::Fx { 1.0 } else { 0.0 },
                if self.additive { 1.0 } else { 0.0 },
            ],
            shader_params: self.shader_params,
            weather_a: [self.edge_wear, self.grime, self.rust, self.dust_amount],
            weather_b: [self.snow_amount, self.wetness, 0.0, 0.0],
            wear_color_pad: [self.wear_color[0], self.wear_color[1], self.wear_color[2], 0.0],
            rust_color_pad: [self.rust_color[0], self.rust_color[1], self.rust_color[2], 0.0],
            dust_color_pad: [self.dust_color[0], self.dust_color[1], self.dust_color[2], 0.0],
            outline_color_pad: [
                self.outline_color[0],
                self.outline_color[1],
                self.outline_color[2],
                0.0,
            ],
            tex_indices: [-1.0, -1.0, -1.0, -1.0],
            triplanar_params: [
                if self.triplanar_enabled { 1.0 } else { 0.0 },
                self.triplanar_scale,
                self.triplanar_blend,
                self.normal_strength,
            ],
            blend_info: [
                blend_mode_id(&self.blend_mode),
                -1.0,
                self.blend_params[0],
                self.blend_params[1],
            ],
            blend_extra: [
                self.blend_params[2],
                self.blend_params[3],
                if self.tex_alpha_cutout { 1.0 } else { 0.0 },
                0.0,
            ],
        }
    }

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

    pub fn apply_ext_json(&mut self, obj: &serde_json::Map<String, serde_json::Value>) -> Result<(), String> {
        if let Some(v) = obj.get("preset") {
            let p = v.as_str().ok_or("preset must be a string")?;
            let role = self.role;
            let add = self.additive;
            *self = Self::from_preset(p)?;
            self.role = role;
            self.additive = add;
        }
        if let Some(v) = obj.get("base_color").or_else(|| obj.get("color")) {
            let c = parse_vec3_f32(v, "base_color")?;
            validate_color(c, "base_color")?;
            self.base_color = c;
        }
        if let Some(v) = obj.get("secondary_color") {
            let c = parse_vec3_f32(v, "secondary_color")?;
            validate_color(c, "secondary_color")?;
            self.secondary_color = c;
        }
        if let Some(v) = obj.get("emissive_color") {
            let c = parse_vec3_f32(v, "emissive_color")?;
            validate_color(c, "emissive_color")?;
            self.emissive_color = c;
        }
        if let Some(v) = obj.get("emissive_strength") {
            let s = parse_f32(v, "emissive_strength")?;
            if !(s.is_finite() && (0.0..=1000.0).contains(&s)) {
                return Err(format!("emissive_strength must be in 0..=1000, got {s:?}"));
            }
            self.emissive_strength = s;
        }
        if let Some(v) = obj.get("metallic") {
            let m = parse_f32(v, "metallic")?;
            validate_unit(m, "metallic")?;
            self.metallic = m;
        }
        if let Some(v) = obj.get("roughness") {
            let r = parse_f32(v, "roughness")?;
            validate_unit(r, "roughness")?;
            self.roughness = r.max(0.02);
        }
        if let Some(v) = obj.get("ior") {
            let i = parse_f32(v, "ior")?;
            if !(i.is_finite() && (1.0..=3.0).contains(&i)) {
                return Err(format!("ior must be in 1.0..=3.0, got {i:?}"));
            }
            self.ior = i;
        }
        if let Some(v) = obj.get("transmission") {
            let t = parse_f32(v, "transmission")?;
            validate_unit(t, "transmission")?;
            self.transmission = t;
        }
        if let Some(v) = obj.get("opacity") {
            let o = parse_f32(v, "opacity")?;
            validate_unit(o, "opacity")?;
            self.opacity = o;
        }
        if let Some(v) = obj.get("additive") {
            self.additive = v.as_bool().ok_or("additive must be a bool")?;
        }
        if let Some(v) = obj.get("role") {
            let s = v.as_str().ok_or("role must be a string")?;
            self.role = match s.to_ascii_lowercase().as_str() {
                "solid" => PartRole::Solid,
                "fx" => PartRole::Fx,
                other => return Err(format!("role must be 'solid' or 'fx', got '{other}'")),
            };
        }
        if let Some(v) = obj.get("clearcoat") {
            let x = parse_f32(v, "clearcoat")?;
            validate_unit(x, "clearcoat")?;
            self.clearcoat = x;
        }
        if let Some(v) = obj.get("clearcoat_roughness") {
            let x = parse_f32(v, "clearcoat_roughness")?;
            validate_unit(x, "clearcoat_roughness")?;
            self.clearcoat_roughness = x.max(0.02);
        }
        if let Some(v) = obj.get("subsurface") {
            let x = parse_f32(v, "subsurface")?;
            validate_unit(x, "subsurface")?;
            self.subsurface = x;
        }
        if let Some(v) = obj.get("subsurface_color") {
            let c = parse_vec3_f32(v, "subsurface_color")?;
            validate_color(c, "subsurface_color")?;
            self.subsurface_color = c;
        }
        if let Some(v) = obj.get("subsurface_radius") {
            let x = parse_f32(v, "subsurface_radius")?;
            if !(x.is_finite() && (0.0..=10.0).contains(&x)) {
                return Err(format!("subsurface_radius must be in 0..=10, got {x:?}"));
            }
            self.subsurface_radius = x;
        }
        if let Some(v) = obj.get("anisotropy") {
            let x = parse_f32(v, "anisotropy")?;
            if !(x.is_finite() && (-1.0..=1.0).contains(&x)) {
                return Err(format!("anisotropy must be in -1..=1, got {x:?}"));
            }
            self.anisotropy = x;
        }
        if let Some(v) = obj.get("anisotropy_rotation") {
            let x = parse_f32(v, "anisotropy_rotation")?;
            if !x.is_finite() {
                return Err("anisotropy_rotation must be finite".to_string());
            }
            self.anisotropy_rotation = x;
        }
        if let Some(v) = obj.get("sheen") {
            let x = parse_f32(v, "sheen")?;
            validate_unit(x, "sheen")?;
            self.sheen = x;
        }
        if let Some(v) = obj.get("shader_mode") {
            let s = v.as_str().ok_or("shader_mode must be a string")?.to_ascii_lowercase();
            if !SHADER_MODES.contains(&s.as_str()) {
                return Err(format!(
                    "unknown shader_mode '{s}'; available: {}",
                    SHADER_MODES.join(", ")
                ));
            }
            self.shader_mode = s;
        }
        if let Some(v) = obj.get("shader_scale") {
            let x = parse_f32(v, "shader_scale")?;
            if !(x.is_finite() && x > 0.0 && x <= 1000.0) {
                return Err(format!("shader_scale must be in (0, 1000], got {x:?}"));
            }
            self.shader_scale = x;
        }
        if let Some(v) = obj.get("shader_params") {
            let arr = v.as_array().ok_or("shader_params must be a 4-number array")?;
            if arr.len() != 4 {
                return Err(format!("shader_params must have 4 elements, got {}", arr.len()));
            }
            let mut out = [0.0f32; 4];
            for (i, item) in arr.iter().enumerate() {
                let f = parse_f32(item, "shader_params")?;
                if !f.is_finite() {
                    return Err("shader_params values must be finite".to_string());
                }
                out[i] = f;
            }
            self.shader_params = out;
        }
        for (key, dst) in [
            ("edge_wear", &mut self.edge_wear),
            ("grime", &mut self.grime),
            ("rust", &mut self.rust),
            ("dust_amount", &mut self.dust_amount),
            ("snow_amount", &mut self.snow_amount),
            ("wetness", &mut self.wetness),
        ] {
            if let Some(v) = obj.get(key) {
                let x = parse_f32(v, key)?;
                validate_unit(x, key)?;
                *dst = x;
            }
        }
        for (key, dst) in [
            ("wear_color", &mut self.wear_color),
            ("rust_color", &mut self.rust_color),
            ("dust_color", &mut self.dust_color),
            ("outline_color", &mut self.outline_color),
        ] {
            if let Some(v) = obj.get(key) {
                let c = parse_vec3_f32(v, key)?;
                validate_color(c, key)?;
                *dst = c;
            }
        }
        for (key, dst) in [
            ("albedo_tex_path", &mut self.albedo_tex_path),
            ("roughness_tex_path", &mut self.roughness_tex_path),
            ("metallic_tex_path", &mut self.metallic_tex_path),
            ("normal_tex_path", &mut self.normal_tex_path),
        ] {
            if let Some(v) = obj.get(key) {
                if v.is_null() {
                    *dst = None;
                } else {
                    let p = v.as_str().ok_or_else(|| format!("{key} must be a string or null"))?;
                    if p.is_empty() {
                        *dst = None;
                    } else {
                        crate::wgpu_render::validate_material_texture(p)?;
                        *dst = Some(p.to_string());
                    }
                }
            }
        }
        if let Some(v) = obj.get("normal_strength") {
            let x = parse_f32(v, "normal_strength")?;
            if !(x.is_finite() && (0.0..=10.0).contains(&x)) {
                return Err(format!("normal_strength must be in 0..=10, got {x:?}"));
            }
            self.normal_strength = x;
        }
        if let Some(v) = obj.get("tex_alpha_cutout") {
            self.tex_alpha_cutout = v.as_bool().ok_or("tex_alpha_cutout must be a bool")?;
        }
        if let Some(v) = obj.get("triplanar_enabled") {
            self.triplanar_enabled = v.as_bool().ok_or("triplanar_enabled must be a bool")?;
        }
        if let Some(v) = obj.get("triplanar_scale") {
            let x = parse_f32(v, "triplanar_scale")?;
            if !(x.is_finite() && x > 0.0 && x <= 1000.0) {
                return Err(format!("triplanar_scale must be in (0, 1000], got {x:?}"));
            }
            self.triplanar_scale = x;
        }
        if let Some(v) = obj.get("triplanar_blend") {
            let x = parse_f32(v, "triplanar_blend")?;
            if !(x.is_finite() && (0.1..=64.0).contains(&x)) {
                return Err(format!("triplanar_blend must be in 0.1..=64, got {x:?}"));
            }
            self.triplanar_blend = x;
        }
        if let Some(v) = obj.get("blend_mode") {
            let s = v.as_str().ok_or("blend_mode must be a string")?.to_ascii_lowercase();
            if !BLEND_MODES.contains(&s.as_str()) {
                return Err(format!(
                    "unknown blend_mode '{s}'; available: {}",
                    BLEND_MODES.join(", ")
                ));
            }
            self.blend_mode = s;
        }
        if let Some(v) = obj.get("blend_params") {
            let arr = v.as_array().ok_or("blend_params must be a 4-number array")?;
            if arr.len() != 4 {
                return Err(format!("blend_params must have 4 elements, got {}", arr.len()));
            }
            let mut out = [0.0f32; 4];
            for (i, item) in arr.iter().enumerate() {
                let f = parse_f32(item, "blend_params")?;
                out[i] = f;
            }
            self.blend_params = out;
        }
        if let Some(v) = obj.get("blend_material") {
            if v.is_null() {
                self.blend_material = None;
            } else if let Some(preset) = v.as_str() {
                let mut child = Self::from_preset(preset)?;
                child.blend_material = None;
                self.blend_material = Some(Box::new(child));
            } else if let Some(mobj) = v.as_object() {
                let mut child = Self::default();
                child.apply_ext_json(mobj)?;
                // Single-level blending only: drop nested blend_material.
                child.blend_material = None;
                self.blend_material = Some(Box::new(child));
            } else {
                return Err("blend_material must be a preset string, material object, or null".to_string());
            }
        }
        Ok(())
    }
}

pub fn parse_f32(v: &serde_json::Value, label: &str) -> Result<f32, String> {
    let f = v
        .as_f64()
        .ok_or_else(|| format!("{label} must be a number"))? as f32;
    if !f.is_finite() {
        return Err(format!("{label} must be finite"));
    }
    Ok(f)
}

pub fn parse_f64(v: &serde_json::Value, label: &str) -> Result<f64, String> {
    let f = v
        .as_f64()
        .ok_or_else(|| format!("{label} must be a number"))?;
    if !f.is_finite() {
        return Err(format!("{label} must be finite"));
    }
    Ok(f)
}

pub fn parse_vec3_f32(v: &serde_json::Value, label: &str) -> Result<[f32; 3], String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{label} must be a 3-number array"))?;
    if arr.len() != 3 {
        return Err(format!("{label} must have 3 elements, got {}", arr.len()));
    }
    Ok([
        parse_f32(&arr[0], label)?,
        parse_f32(&arr[1], label)?,
        parse_f32(&arr[2], label)?,
    ])
}

pub fn parse_vec3_f64(v: &serde_json::Value, label: &str) -> Result<[f64; 3], String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{label} must be a 3-number array"))?;
    if arr.len() != 3 {
        return Err(format!("{label} must have 3 elements, got {}", arr.len()));
    }
    Ok([
        parse_f64(&arr[0], label)?,
        parse_f64(&arr[1], label)?,
        parse_f64(&arr[2], label)?,
    ])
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
    #[serde(default = "default_cone_angle_deg")]
    pub cone_angle_deg: f32,
    #[serde(default = "default_spot_softness")]
    pub spot_softness: f32,
    #[serde(default = "default_area_shape")]
    pub area_shape: String,
    #[serde(default = "default_one_f32")]
    pub area_width: f32,
    #[serde(default = "default_one_f32")]
    pub area_height: f32,
    #[serde(default = "default_gobo_pattern")]
    pub gobo_pattern: String,
    #[serde(default = "default_gobo_scale")]
    pub gobo_scale: f32,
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
    #[serde(default)]
    pub dof_enabled: bool,
    #[serde(default)]
    pub focus_distance: Option<f64>,
    #[serde(default)]
    pub focus_target: Option<String>,
    #[serde(default = "default_aperture_fstop")]
    pub aperture_fstop: f32,
    #[serde(default)]
    pub shake_amp: f32,
    #[serde(default = "default_one_f32")]
    pub shake_freq: f32,
    #[serde(default)]
    pub shake_seed: u64,
    #[serde(default)]
    pub shake_offset: [f64; 3],
    #[serde(default)]
    pub shake_rot_deg: [f64; 3],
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
            dof_enabled: false,
            focus_distance: None,
            focus_target: None,
            aperture_fstop: default_aperture_fstop(),
            shake_amp: 0.0,
            shake_freq: 1.0,
            shake_seed: 0,
            shake_offset: [0.0; 3],
            shake_rot_deg: [0.0; 3],
        }
    }
}

impl Camera {
    pub fn apply_ext_json(&mut self, obj: &serde_json::Map<String, serde_json::Value>) -> Result<(), String> {
        if let Some(v) = obj.get("preset") {
            let p = v.as_str().ok_or("preset must be a string")?;
            let _ = camera_view_direction(p)?;
            self.preset = p.to_string();
        }
        if let Some(v) = obj.get("position") {
            if v.is_null() {
                self.position = None;
            } else {
                self.position = Some(parse_vec3_f64(v, "position")?);
            }
        }
        if let Some(v) = obj.get("target") {
            if v.is_null() {
                self.target = None;
            } else {
                self.target = Some(parse_vec3_f64(v, "target")?);
            }
        }
        if let Some(v) = obj.get("target_part") {
            self.target_part = v.as_str().ok_or("target_part must be a string")?.to_string();
        }
        if let Some(v) = obj.get("up") {
            let u = parse_vec3_f64(v, "up")?;
            if DVec3::from_array(u).length_squared() < 1e-12 {
                return Err("camera up vector cannot be zero".to_string());
            }
            self.up = u;
        }
        if let Some(v) = obj.get("focal_length_mm") {
            let mm = parse_f64(v, "focal_length_mm")?;
            if !(8.0..=400.0).contains(&mm) {
                return Err(format!("focal_length_mm must be in 8..=400, got {mm:?}"));
            }
            self.focal_length_mm = mm;
        }
        if let Some(v) = obj.get("frame_focal_mm") {
            let mm = parse_f64(v, "frame_focal_mm")?;
            if !(8.0..=400.0).contains(&mm) {
                return Err(format!("frame_focal_mm must be in 8..=400, got {mm:?}"));
            }
            self.frame_focal_mm = mm;
        }
        if let Some(v) = obj.get("fill") {
            let f = parse_f64(v, "fill")?;
            if !(0.1..=0.98).contains(&f) {
                return Err(format!("fill must be in 0.1..=0.98, got {f:?}"));
            }
            self.fill = f;
        }
        if let Some(v) = obj.get("ortho") {
            self.ortho = v.as_bool().ok_or("ortho must be a bool")?;
        }
        if let Some(v) = obj.get("dof_enabled") {
            self.dof_enabled = v.as_bool().ok_or("dof_enabled must be a bool")?;
        }
        if let Some(v) = obj.get("focus_distance") {
            if v.is_null() {
                self.focus_distance = None;
            } else {
                let d = parse_f64(v, "focus_distance")?;
                if d <= 0.0 {
                    return Err(format!("focus_distance must be > 0, got {d:?}"));
                }
                self.focus_distance = Some(d);
            }
        }
        if let Some(v) = obj.get("focus_target") {
            if v.is_null() {
                self.focus_target = None;
            } else {
                self.focus_target = Some(v.as_str().ok_or("focus_target must be a string")?.to_string());
            }
        }
        if let Some(v) = obj.get("aperture_fstop") {
            let f = parse_f32(v, "aperture_fstop")?;
            if !(0.7..=32.0).contains(&f) {
                return Err(format!("aperture_fstop must be in 0.7..=32.0, got {f:?}"));
            }
            self.aperture_fstop = f;
        }
        if let Some(v) = obj.get("shake_amp") {
            let x = parse_f32(v, "shake_amp")?;
            if !(0.0..=10.0).contains(&x) {
                return Err(format!("shake_amp must be in 0..=10, got {x:?}"));
            }
            self.shake_amp = x;
        }
        if let Some(v) = obj.get("shake_freq") {
            let x = parse_f32(v, "shake_freq")?;
            if !(0.0..=100.0).contains(&x) {
                return Err(format!("shake_freq must be in 0..=100, got {x:?}"));
            }
            self.shake_freq = x;
        }
        if let Some(v) = obj.get("shake_seed") {
            self.shake_seed = v.as_u64().ok_or("shake_seed must be a non-negative integer")?;
        }
        if let Some(v) = obj.get("shake_offset") {
            self.shake_offset = parse_vec3_f64(v, "shake_offset")?;
        }
        if let Some(v) = obj.get("shake_rot_deg") {
            self.shake_rot_deg = parse_vec3_f64(v, "shake_rot_deg")?;
        }
        Ok(())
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
    // Phase 6 extended lighting, atmosphere, post-FX & backdrop state
    #[serde(default = "default_one_f32")]
    pub exposure: f32,
    #[serde(default = "default_white_balance_k")]
    pub white_balance_k: f32,
    #[serde(default)]
    pub hdri_path: Option<String>,
    #[serde(default = "default_one_f32")]
    pub hdri_strength: f32,
    #[serde(default)]
    pub hdri_rotation_deg: f32,
    #[serde(default)]
    pub sun_enabled: bool,
    #[serde(default = "default_sun_elevation")]
    pub sun_elevation_deg: f32,
    #[serde(default = "default_sun_azimuth")]
    pub sun_azimuth_deg: f32,
    #[serde(default = "default_sun_turbidity")]
    pub sun_turbidity: f32,
    #[serde(default)]
    pub caustics_strength: f32,
    #[serde(default = "default_caustics_scale")]
    pub caustics_scale: f32,
    #[serde(default = "default_caustics_color")]
    pub caustics_color: [f32; 3],
    #[serde(default = "default_true")]
    pub bloom_enabled: bool,
    #[serde(default = "default_one_f32")]
    pub bloom_threshold: f32,
    #[serde(default = "default_bloom_strength")]
    pub bloom_strength: f32,
    #[serde(default)]
    pub vignette_strength: f32,
    #[serde(default = "default_vignette_radius")]
    pub vignette_radius: f32,
    #[serde(default)]
    pub chromatic_aberration: f32,
    #[serde(default)]
    pub film_grain: f32,
    #[serde(default = "default_lut_preset")]
    pub lut_preset: String,
    #[serde(default = "default_color_grade")]
    pub color_grade: [f32; 3],
    #[serde(default = "default_backdrop_mode")]
    pub backdrop_mode: String,
    #[serde(default = "default_backdrop_color_a")]
    pub backdrop_color_a: [f32; 3],
    #[serde(default = "default_backdrop_color_b")]
    pub backdrop_color_b: [f32; 3],
    #[serde(default = "default_backdrop_seed")]
    pub backdrop_seed: u64,
    // Phase 7 world sky strength & color management
    #[serde(default = "default_one_f32")]
    pub sky_strength: f32,
    #[serde(default = "default_view_transform")]
    pub view_transform: String,
    #[serde(default = "default_color_look")]
    pub color_look: String,
    #[serde(default = "default_one_f32")]
    pub gamma: f32,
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
            exposure: 1.0,
            white_balance_k: default_white_balance_k(),
            hdri_path: None,
            hdri_strength: 1.0,
            hdri_rotation_deg: 0.0,
            sun_enabled: false,
            sun_elevation_deg: default_sun_elevation(),
            sun_azimuth_deg: default_sun_azimuth(),
            sun_turbidity: default_sun_turbidity(),
            caustics_strength: 0.0,
            caustics_scale: default_caustics_scale(),
            caustics_color: default_caustics_color(),
            bloom_enabled: true,
            bloom_threshold: 1.0,
            bloom_strength: default_bloom_strength(),
            vignette_strength: 0.0,
            vignette_radius: default_vignette_radius(),
            chromatic_aberration: 0.0,
            film_grain: 0.0,
            lut_preset: default_lut_preset(),
            color_grade: default_color_grade(),
            backdrop_mode: default_backdrop_mode(),
            backdrop_color_a: default_backdrop_color_a(),
            backdrop_color_b: default_backdrop_color_b(),
            backdrop_seed: default_backdrop_seed(),
            sky_strength: 1.0,
            view_transform: default_view_transform(),
            color_look: default_color_look(),
            gamma: 1.0,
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
        cone_angle_deg: default_cone_angle_deg(),
        spot_softness: default_spot_softness(),
        area_shape: default_area_shape(),
        area_width: 1.0,
        area_height: 1.0,
        gobo_pattern: default_gobo_pattern(),
        gobo_scale: default_gobo_scale(),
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
            cone_angle_deg: default_cone_angle_deg(),
            spot_softness: default_spot_softness(),
            area_shape: default_area_shape(),
            area_width: 1.0,
            area_height: 1.0,
            gobo_pattern: default_gobo_pattern(),
            gobo_scale: default_gobo_scale(),
        });
        Ok(())
    }

    pub fn add_custom_light_json(&mut self, obj: &serde_json::Map<String, serde_json::Value>) -> Result<(), String> {
        let kind = match obj.get("kind") {
            Some(v) => LightKind::parse(v.as_str().ok_or("light kind must be a string")?)?,
            None => LightKind::Point,
        };
        let intensity = match obj.get("intensity") {
            Some(v) => {
                let f = parse_f32(v, "intensity")?;
                if !(0.0..=1000.0).contains(&f) {
                    return Err(format!("light intensity must be in 0..=1000, got {f:?}"));
                }
                f
            }
            None => 3.0,
        };
        let color = match obj.get("color") {
            Some(v) => {
                let c = parse_vec3_f32(v, "color")?;
                validate_color(c, "light color")?;
                c
            }
            None => [1.0, 0.97, 0.92],
        };
        let position = match obj.get("position") {
            Some(v) if !v.is_null() => Some(parse_vec3_f64(v, "position")?),
            _ => None,
        };
        let target = match obj.get("target") {
            Some(v) if !v.is_null() => Some(parse_vec3_f64(v, "target")?),
            _ => None,
        };
        let position_is_relative = match obj.get("position_is_relative") {
            Some(v) => v.as_bool().ok_or("position_is_relative must be a bool")?,
            None => position.is_none(),
        };
        let size = match obj.get("size") {
            Some(v) => {
                let s = parse_f32(v, "size")?;
                if !(s > 0.0 && s <= 1000.0) {
                    return Err(format!("light size must be in (0, 1000], got {s:?}"));
                }
                s
            }
            None => 1.0,
        };
        let cast_shadows = match obj.get("cast_shadows") {
            Some(v) => v.as_bool().ok_or("cast_shadows must be a bool")?,
            None => self.lights.is_empty(),
        };
        let cone_angle_deg = match obj.get("cone_angle_deg") {
            Some(v) => {
                let a = parse_f32(v, "cone_angle_deg")?;
                if !(1.0..=179.0).contains(&a) {
                    return Err(format!("cone_angle_deg must be in 1..=179, got {a:?}"));
                }
                a
            }
            None => default_cone_angle_deg(),
        };
        let spot_softness = match obj.get("spot_softness") {
            Some(v) => {
                let s = parse_f32(v, "spot_softness")?;
                validate_unit(s, "spot_softness")?;
                s
            }
            None => default_spot_softness(),
        };
        let area_shape = match obj.get("area_shape") {
            Some(v) => {
                let s = v.as_str().ok_or("area_shape must be a string")?.to_ascii_lowercase();
                if !AREA_SHAPES.contains(&s.as_str()) {
                    return Err(format!(
                        "unknown area_shape '{s}'; available: {}",
                        AREA_SHAPES.join(", ")
                    ));
                }
                s
            }
            None => default_area_shape(),
        };
        let area_width = match obj.get("area_width") {
            Some(v) => {
                let w = parse_f32(v, "area_width")?;
                if !(w > 0.0 && w <= 1000.0) {
                    return Err(format!("area_width must be in (0, 1000], got {w:?}"));
                }
                w
            }
            None => 1.0,
        };
        let area_height = match obj.get("area_height") {
            Some(v) => {
                let h = parse_f32(v, "area_height")?;
                if !(h > 0.0 && h <= 1000.0) {
                    return Err(format!("area_height must be in (0, 1000], got {h:?}"));
                }
                h
            }
            None => 1.0,
        };
        let gobo_pattern = match obj.get("gobo_pattern") {
            Some(v) => {
                let s = v.as_str().ok_or("gobo_pattern must be a string")?.to_ascii_lowercase();
                if !GOBO_PATTERNS.contains(&s.as_str()) {
                    return Err(format!(
                        "unknown gobo_pattern '{s}'; available: {}",
                        GOBO_PATTERNS.join(", ")
                    ));
                }
                s
            }
            None => default_gobo_pattern(),
        };
        let gobo_scale = match obj.get("gobo_scale") {
            Some(v) => {
                let s = parse_f32(v, "gobo_scale")?;
                if !(s > 0.0 && s <= 1000.0) {
                    return Err(format!("gobo_scale must be in (0, 1000], got {s:?}"));
                }
                s
            }
            None => default_gobo_scale(),
        };
        let final_pos = position.unwrap_or([-2.0, -1.8, 2.5]);
        self.lights.push(Light {
            kind,
            position: Some(final_pos),
            target,
            position_is_relative,
            color,
            intensity,
            size,
            cast_shadows,
            cone_angle_deg,
            spot_softness,
            area_shape,
            area_width,
            area_height,
            gobo_pattern,
            gobo_scale,
        });
        Ok(())
    }

    pub fn apply_ext_json(&mut self, obj: &serde_json::Map<String, serde_json::Value>) -> Result<(), String> {
        if let Some(v) = obj.get("clear_lights") {
            if v.as_bool().unwrap_or(false) {
                self.lights.clear();
            }
        }
        if let Some(v) = obj.get("ambient_color") {
            let c = parse_vec3_f32(v, "ambient_color")?;
            validate_color(c, "ambient_color")?;
            self.ambient_color = c;
        }
        if let Some(v) = obj.get("ambient_strength") {
            let s = parse_f32(v, "ambient_strength")?;
            if !(0.0..=100.0).contains(&s) {
                return Err(format!("ambient_strength must be in 0..=100, got {s:?}"));
            }
            self.ambient_strength = s;
        }
        if let Some(v) = obj.get("background_color") {
            let c = parse_vec3_f32(v, "background_color")?;
            validate_color(c, "background_color")?;
            self.background_color = c;
        }
        if let Some(v) = obj.get("exposure") {
            let e = parse_f32(v, "exposure")?;
            if !(0.01..=100.0).contains(&e) {
                return Err(format!("exposure must be in 0.01..=100.0, got {e:?}"));
            }
            self.exposure = e;
        }
        if let Some(v) = obj.get("white_balance_k") {
            let k = parse_f32(v, "white_balance_k")?;
            if !(1500.0..=20000.0).contains(&k) {
                return Err(format!("white_balance_k must be in 1500..=20000, got {k:?}"));
            }
            self.white_balance_k = k;
        }
        if let Some(v) = obj.get("hdri_path") {
            if v.is_null() {
                self.hdri_path = None;
            } else {
                let p = v.as_str().ok_or("hdri_path must be a string or null")?;
                if p.is_empty() {
                    self.hdri_path = None;
                } else {
                    // Validate existence & parseability immediately.
                    crate::wgpu_render::validate_env_image(p)?;
                    self.hdri_path = Some(p.to_string());
                }
            }
        }
        if let Some(v) = obj.get("hdri_strength") {
            let s = parse_f32(v, "hdri_strength")?;
            if !(0.0..=100.0).contains(&s) {
                return Err(format!("hdri_strength must be in 0..=100, got {s:?}"));
            }
            self.hdri_strength = s;
        }
        if let Some(v) = obj.get("hdri_rotation_deg") {
            self.hdri_rotation_deg = parse_f32(v, "hdri_rotation_deg")?;
        }
        if let Some(v) = obj.get("sun_enabled") {
            self.sun_enabled = v.as_bool().ok_or("sun_enabled must be a bool")?;
        }
        if let Some(v) = obj.get("sun_elevation_deg") {
            let e = parse_f32(v, "sun_elevation_deg")?;
            if !(-10.0..=90.0).contains(&e) {
                return Err(format!("sun_elevation_deg must be in -10..=90, got {e:?}"));
            }
            self.sun_elevation_deg = e;
        }
        if let Some(v) = obj.get("sun_azimuth_deg") {
            self.sun_azimuth_deg = parse_f32(v, "sun_azimuth_deg")?;
        }
        if let Some(v) = obj.get("sun_turbidity") {
            let t = parse_f32(v, "sun_turbidity")?;
            if !(1.0..=10.0).contains(&t) {
                return Err(format!("sun_turbidity must be in 1..=10, got {t:?}"));
            }
            self.sun_turbidity = t;
        }
        if let Some(v) = obj.get("caustics_strength") {
            let s = parse_f32(v, "caustics_strength")?;
            if !(0.0..=20.0).contains(&s) {
                return Err(format!("caustics_strength must be in 0..=20, got {s:?}"));
            }
            self.caustics_strength = s;
        }
        if let Some(v) = obj.get("caustics_scale") {
            let s = parse_f32(v, "caustics_scale")?;
            if !(s > 0.0 && s <= 100.0) {
                return Err(format!("caustics_scale must be in (0, 100], got {s:?}"));
            }
            self.caustics_scale = s;
        }
        if let Some(v) = obj.get("caustics_color") {
            let c = parse_vec3_f32(v, "caustics_color")?;
            validate_color(c, "caustics_color")?;
            self.caustics_color = c;
        }
        if let Some(v) = obj.get("bloom_enabled") {
            self.bloom_enabled = v.as_bool().ok_or("bloom_enabled must be a bool")?;
        }
        if let Some(v) = obj.get("bloom_threshold") {
            let t = parse_f32(v, "bloom_threshold")?;
            if !(0.0..=100.0).contains(&t) {
                return Err(format!("bloom_threshold must be in 0..=100, got {t:?}"));
            }
            self.bloom_threshold = t;
        }
        if let Some(v) = obj.get("bloom_strength") {
            let s = parse_f32(v, "bloom_strength")?;
            if !(0.0..=10.0).contains(&s) {
                return Err(format!("bloom_strength must be in 0..=10, got {s:?}"));
            }
            self.bloom_strength = s;
        }
        if let Some(v) = obj.get("vignette_strength") {
            let s = parse_f32(v, "vignette_strength")?;
            validate_unit(s, "vignette_strength")?;
            self.vignette_strength = s;
        }
        if let Some(v) = obj.get("vignette_radius") {
            let r = parse_f32(v, "vignette_radius")?;
            if !(0.05..=2.0).contains(&r) {
                return Err(format!("vignette_radius must be in 0.05..=2.0, got {r:?}"));
            }
            self.vignette_radius = r;
        }
        if let Some(v) = obj.get("chromatic_aberration") {
            let ca = parse_f32(v, "chromatic_aberration")?;
            if !(0.0..=0.1).contains(&ca) {
                return Err(format!("chromatic_aberration must be in 0..=0.1, got {ca:?}"));
            }
            self.chromatic_aberration = ca;
        }
        if let Some(v) = obj.get("film_grain") {
            let g = parse_f32(v, "film_grain")?;
            validate_unit(g, "film_grain")?;
            self.film_grain = g;
        }
        if let Some(v) = obj.get("lut_preset") {
            let s = v.as_str().ok_or("lut_preset must be a string")?.to_ascii_lowercase();
            if !LUT_PRESETS.contains(&s.as_str()) {
                return Err(format!(
                    "unknown lut_preset '{s}'; available: {}",
                    LUT_PRESETS.join(", ")
                ));
            }
            self.lut_preset = s;
        }
        if let Some(v) = obj.get("color_grade") {
            let c = parse_vec3_f32(v, "color_grade")?;
            validate_color(c, "color_grade")?;
            self.color_grade = c;
        }
        if let Some(v) = obj.get("backdrop_mode") {
            let s = v.as_str().ok_or("backdrop_mode must be a string")?.to_ascii_lowercase();
            if !BACKDROP_MODES.contains(&s.as_str()) {
                return Err(format!(
                    "unknown backdrop_mode '{s}'; available: {}",
                    BACKDROP_MODES.join(", ")
                ));
            }
            self.backdrop_mode = s;
        }
        if let Some(v) = obj.get("backdrop_color_a") {
            let c = parse_vec3_f32(v, "backdrop_color_a")?;
            validate_color(c, "backdrop_color_a")?;
            self.backdrop_color_a = c;
        }
        if let Some(v) = obj.get("backdrop_color_b") {
            let c = parse_vec3_f32(v, "backdrop_color_b")?;
            validate_color(c, "backdrop_color_b")?;
            self.backdrop_color_b = c;
        }
        if let Some(v) = obj.get("backdrop_seed") {
            self.backdrop_seed = v.as_u64().ok_or("backdrop_seed must be a non-negative integer")?;
        }
        if let Some(v) = obj.get("fog_enabled") {
            self.fog.enabled = v.as_bool().ok_or("fog_enabled must be a bool")?;
        }
        if let Some(v) = obj.get("sky_strength") {
            let s = parse_f32(v, "sky_strength")?;
            if !(s.is_finite() && (0.0..=100.0).contains(&s)) {
                return Err(format!("sky_strength must be in 0..=100, got {s:?}"));
            }
            self.sky_strength = s;
        }
        if let Some(v) = obj.get("view_transform") {
            let raw = v.as_str().ok_or("view_transform must be a string")?;
            let matched = VIEW_TRANSFORMS
                .iter()
                .find(|&&t| t.eq_ignore_ascii_case(raw))
                .ok_or_else(|| {
                    format!(
                        "unknown view_transform '{raw}'; available: {}",
                        VIEW_TRANSFORMS.join(", ")
                    )
                })?;
            self.view_transform = (*matched).to_string();
        }
        if let Some(v) = obj.get("color_look") {
            let raw = v.as_str().ok_or("color_look must be a string")?;
            let matched = COLOR_LOOKS
                .iter()
                .find(|&&t| t.eq_ignore_ascii_case(raw))
                .ok_or_else(|| {
                    format!(
                        "unknown color_look '{raw}'; available: {}",
                        COLOR_LOOKS.join(", ")
                    )
                })?;
            self.color_look = (*matched).to_string();
        }
        if let Some(v) = obj.get("gamma") {
            let g = parse_f32(v, "gamma")?;
            if !(g.is_finite() && (0.1..=5.0).contains(&g)) {
                return Err(format!("gamma must be in 0.1..=5.0, got {g:?}"));
            }
            self.gamma = g;
        }
        Ok(())
    }
}

pub fn scene_bounds(parts: &[Part]) -> (DVec3, DVec3, DVec3, f64) {
    let any_visible = parts.iter().any(|p| p.visibility.render && !p.mesh.positions.is_empty());
    let (lo, hi) = if any_visible {
        bounds(
            parts
                .iter()
                .filter(|p| p.visibility.render)
                .flat_map(|p| p.world_positions()),
        )
    } else {
        bounds(parts.iter().flat_map(|p| p.world_positions()))
    };
    if !lo.is_finite() || !hi.is_finite() {
        return (DVec3::splat(-0.5), DVec3::splat(0.5), DVec3::ZERO, 0.866_025_4);
    }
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
    pub dof_enabled: bool,
    pub focus_distance: f64,
    pub aperture_fstop: f32,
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
    pub cone_angle_deg: f32,
    pub spot_softness: f32,
    pub area_shape: String,
    pub area_width: f32,
    pub area_height: f32,
    pub gobo_pattern: String,
    pub gobo_scale: f32,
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
            .filter(|p| p.material.role == PartRole::Solid && !p.mesh.positions.is_empty())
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
        let (flo, fhi) = bounds(focus_parts.iter().flat_map(|p| p.world_positions()));
        if flo.is_finite() && fhi.is_finite() {
            (flo, fhi)
        } else {
            (scene_lo, scene_hi)
        }
    };
    let mut target = cam
        .target
        .map(DVec3::from_array)
        .unwrap_or_else(|| (lo + hi) * 0.5);

    let (default_back, default_up) =
        camera_view_direction(&cam.preset).unwrap_or_else(|_| camera_view_direction("3/4_hero").unwrap());

    let fov_y = vertical_fov_rad(cam.focal_length_mm);
    let frame_fov_y = vertical_fov_rad(cam.frame_focal_mm);

    let (mut eye, mut up) = if let Some(pos) = cam.position {
        let eye = DVec3::from_array(pos);
        let back = (eye - target).try_normalize().unwrap_or(default_back);
        let up_in = DVec3::from_array(cam.up).try_normalize().unwrap_or(DVec3::Z);
        let up = if back.dot(up_in).abs() > 0.999 {
            if back.y.abs() > 0.9 { DVec3::Z } else { DVec3::Y }
        } else {
            up_in
        };
        (eye, up)
    } else {
        let back = default_back.normalize();
        let up_ref = if back.dot(default_up).abs() > 0.999 {
            if back.y.abs() > 0.9 { DVec3::Z } else { DVec3::Y }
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

    // Apply optional handheld camera shake offset/rotation.
    let shake_off = DVec3::from_array(cam.shake_offset);
    let shake_rot = DVec3::from_array(cam.shake_rot_deg);
    if shake_off.length_squared() > 0.0 {
        eye += shake_off;
        target += shake_off * 0.35;
    }
    if shake_rot.length_squared() > 0.0 {
        let q = glam::DQuat::from_euler(
            glam::EulerRot::ZYX,
            shake_rot.z.to_radians(),
            shake_rot.y.to_radians(),
            shake_rot.x.to_radians(),
        );
        target = eye + q * (target - eye);
        let new_back = (eye - target).try_normalize().unwrap_or(default_back);
        let rot_up = (q * up).try_normalize().unwrap_or(up);
        up = if new_back.dot(rot_up).abs() > 0.999 {
            if new_back.y.abs() > 0.9 { DVec3::Z } else { DVec3::Y }
        } else {
            rot_up
        };
    }

    let focus_distance = if let Some(d) = cam.focus_distance {
        d
    } else if let Some(ref ft) = cam.focus_target {
        let matched: Vec<&Part> = parts
            .iter()
            .filter(|p| {
                p.name
                    .strip_prefix(ft.as_str())
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
            })
            .collect();
        if !matched.is_empty() {
            let (flo, fhi) = bounds(matched.iter().flat_map(|p| p.world_positions()));
            if flo.is_finite() && fhi.is_finite() {
                let fc = (flo + fhi) * 0.5;
                (fc - eye).length().max(1e-4)
            } else {
                (target - eye).length().max(1e-4)
            }
        } else {
            (target - eye).length().max(1e-4)
        }
    } else {
        (target - eye).length().max(1e-4)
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
        dof_enabled: cam.dof_enabled,
        focus_distance,
        aperture_fstop: cam.aperture_fstop,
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
                cone_angle_deg: l.cone_angle_deg,
                spot_softness: l.spot_softness,
                area_shape: l.area_shape.clone(),
                area_width: l.area_width,
                area_height: l.area_height,
                gobo_pattern: l.gobo_pattern.clone(),
                gobo_scale: l.gobo_scale,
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
    visibility: crate::mesh::PartVisibility,
    shadow_catcher: bool,
    holdout: bool,
    shading_mode: &'a str,
    auto_smooth_angle_deg: f32,
    material_slots: &'a [Material],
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
    exposure: f32,
    white_balance_k: f32,
    hdri_path: &'a Option<String>,
    hdri_strength: f32,
    hdri_rotation_deg: f32,
    sun_enabled: bool,
    sun_elevation_deg: f32,
    sun_azimuth_deg: f32,
    sun_turbidity: f32,
    caustics_strength: f32,
    caustics_scale: f32,
    caustics_color: [f32; 3],
    bloom_enabled: bool,
    bloom_threshold: f32,
    bloom_strength: f32,
    vignette_strength: f32,
    vignette_radius: f32,
    chromatic_aberration: f32,
    film_grain: f32,
    lut_preset: &'a str,
    color_grade: [f32; 3],
    backdrop_mode: &'a str,
    backdrop_color_a: [f32; 3],
    backdrop_color_b: [f32; 3],
    backdrop_seed: u64,
    sky_strength: f32,
    view_transform: &'a str,
    color_look: &'a str,
    gamma: f32,
}

pub fn export_render_payload_json(parts: &[Part], lookdev: &Lookdev) -> Result<String, String> {
    let (_lo, _hi, center, radius) = scene_bounds(parts);
    let payload = RenderPayload {
        parts: parts
            .iter()
            .map(|p| PartPayload {
                name: &p.name,
                vertex_count: p.mesh.positions.len(),
                face_count: p.mesh.faces.len(),
                bounds: (!p.mesh.positions.is_empty()).then(|| {
                    let (a, b) = p.bounds();
                    (a.to_array(), b.to_array())
                }),
                material: &p.material,
                visibility: p.visibility,
                shadow_catcher: p.shadow_catcher,
                holdout: p.holdout,
                shading_mode: &p.shading_mode,
                auto_smooth_angle_deg: p.auto_smooth_angle_deg,
                material_slots: &p.material_slots,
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
        exposure: lookdev.exposure,
        white_balance_k: lookdev.white_balance_k,
        hdri_path: &lookdev.hdri_path,
        hdri_strength: lookdev.hdri_strength,
        hdri_rotation_deg: lookdev.hdri_rotation_deg,
        sun_enabled: lookdev.sun_enabled,
        sun_elevation_deg: lookdev.sun_elevation_deg,
        sun_azimuth_deg: lookdev.sun_azimuth_deg,
        sun_turbidity: lookdev.sun_turbidity,
        caustics_strength: lookdev.caustics_strength,
        caustics_scale: lookdev.caustics_scale,
        caustics_color: lookdev.caustics_color,
        bloom_enabled: lookdev.bloom_enabled,
        bloom_threshold: lookdev.bloom_threshold,
        bloom_strength: lookdev.bloom_strength,
        vignette_strength: lookdev.vignette_strength,
        vignette_radius: lookdev.vignette_radius,
        chromatic_aberration: lookdev.chromatic_aberration,
        film_grain: lookdev.film_grain,
        lut_preset: &lookdev.lut_preset,
        color_grade: lookdev.color_grade,
        backdrop_mode: &lookdev.backdrop_mode,
        backdrop_color_a: lookdev.backdrop_color_a,
        backdrop_color_b: lookdev.backdrop_color_b,
        backdrop_seed: lookdev.backdrop_seed,
        sky_strength: lookdev.sky_strength,
        view_transform: &lookdev.view_transform,
        color_look: &lookdev.color_look,
        gamma: lookdev.gamma,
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
        for p in &mut part.mesh_mut().positions {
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

    #[test]
    fn legacy_material_serde_defaults_and_ext_validation() {
        let legacy = r#"{"preset":"plastic","base_color":[0.2,0.4,0.8],"metallic":0.0,"roughness":0.4,"emissive_color":[0,0,0],"emissive_strength":0.0,"ior":1.5,"transmission":0.0,"opacity":1.0,"role":"Solid"}"#;
        let mut mat: Material = serde_json::from_str(legacy).unwrap();
        assert_eq!(mat.shader_mode, "pbr");
        assert_eq!(mat.shader_scale, 1.0);
        assert_eq!(mat.clearcoat_roughness, 0.1);
        let ok: serde_json::Value =
            serde_json::from_str(r#"{"shader_mode":"carbon_fiber","clearcoat":0.9,"edge_wear":0.5}"#)
                .unwrap();
        mat.apply_ext_json(ok.as_object().unwrap()).unwrap();
        assert_eq!(mat.shader_mode, "carbon_fiber");
        assert_eq!(mat.clearcoat, 0.9);
        let gpu = mat.to_gpu();
        assert_eq!(gpu.shader_info[0], shader_mode_id("carbon_fiber") as f32);
        let bad: serde_json::Value =
            serde_json::from_str(r#"{"shader_mode":"invalid_shader"}"#).unwrap();
        assert!(mat.apply_ext_json(bad.as_object().unwrap()).is_err());

        let mut ld = Lookdev::default();
        let bad_lut: serde_json::Value = serde_json::from_str(r#"{"lut_preset":"sepia99"}"#).unwrap();
        assert!(ld.apply_ext_json(bad_lut.as_object().unwrap()).is_err());
        let good_light: serde_json::Value = serde_json::from_str(
            r#"{"kind":"spot","position":[1,2,3],"intensity":5.0,"cone_angle_deg":30,"gobo_pattern":"blinds"}"#,
        )
        .unwrap();
        ld.add_custom_light_json(good_light.as_object().unwrap()).unwrap();
        assert_eq!(ld.lights.last().unwrap().gobo_pattern, "blinds");
    }
}
