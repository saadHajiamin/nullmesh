//! Headless Rust `wgpu 31` multi-pass PBR renderer (Tier 2 realtime backend).
//! Zero windowing/GUI dependencies; selects hardware GPU first, then CPU (`llvmpipe`).

use crate::lookdev::{
    backdrop_mode_id, color_look_params, gobo_pattern_id, lut_preset_id, resolve_camera,
    resolve_ground, resolve_lights, scene_bounds, view_transform_id, GpuMaterial, LightKind,
    Lookdev, PartRole, ResolvedGround,
};
use crate::mesh::{compute_edge_wear_per_vertex, compute_part_normals, Part};
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, GenericImageView, ImageEncoder};
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufWriter;
use std::sync::{mpsc, Mutex, OnceLock};
use std::time::Instant;
use wgpu::util::DeviceExt;

#[cfg(test)]
pub(crate) const CREASE_ANGLE_DEG: f64 = 35.0;
const MAX_LIGHTS: usize = 8;
const MAX_DIM: u32 = 4096;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Vertex {
    pub pos: [f32; 3],     // loc 0
    pub is_fg: f32,        // loc 1
    pub normal: [f32; 3],  // loc 2
    pub mat_idx: u32,      // loc 3
    pub uv: [f32; 2],      // loc 4
    pub ao_wear: [f32; 2], // loc 5 (x=ao, y=edge_wear)
    pub vcolor: [f32; 3],  // loc 6
    pub has_vcolor: f32,   // loc 7
}

impl Vertex {
    const ATTRS_FULL: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32,
        2 => Float32x3,
        3 => Uint32,
        4 => Float32x2,
        5 => Float32x2,
        6 => Float32x3,
        7 => Float32,
    ];

    const ATTRS_POS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![
        0 => Float32x3,
    ];

    fn layout_full() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRS_FULL,
        }
    }

    fn layout_pos_only() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRS_POS,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GpuLight {
    pos_kind: [f32; 4],
    dir_size: [f32; 4],
    color_intensity: [f32; 4],
    spot_area_gobo: [f32; 4],
    extra: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SceneUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_vp: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    ambient: [f32; 4],
    bg_color: [f32; 4],
    shadow_params: [f32; 4],
    fog_params: [f32; 4],
    fog_color: [f32; 4],
    fog_range: [f32; 4],
    lights: [GpuLight; MAX_LIGHTS],
    env_params: [f32; 4],
    sun_params: [f32; 4],
    caustics_params: [f32; 4],
    caustics_extra: [f32; 4],
    backdrop_a: [f32; 4],
    backdrop_b: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadowUniform {
    light_vp: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BloomParams {
    direction: [f32; 2],
    inv_size: [f32; 2],
    params: [f32; 4], // x=threshold, y=enabled
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DofParams {
    inv_proj: [[f32; 4]; 4],
    params: [f32; 4],   // x=enabled, y=focus_distance, z=aperture_fstop, w=max_blur_px
    inv_size: [f32; 4], // x=1/w, y=1/h, z=w, w=h
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ToneParams {
    exposure: f32,
    bloom_strength: f32,
    white_balance_k: f32,
    vignette_strength: f32,
    vignette_radius: f32,
    chromatic_aberration: f32,
    film_grain: f32,
    lut_id: f32,
    color_grade: [f32; 4],
    resolution: [f32; 4],
    cm_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VisionUniform {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WireUniform {
    view_proj: [[f32; 4]; 4],
    line_color: [f32; 4],
    params: [f32; 4],
}

#[derive(Serialize)]
struct RenderMeta {
    #[serde(rename = "type")]
    kind: &'static str,
    mode: &'static str,
    path: String,
    width: u32,
    height: u32,
    is_blank: bool,
    alpha_coverage_pct: f64,
    ms: f64,
    backend: &'static str,
    adapter: String,
}

struct CachedEnv {
    path: String,
    file_len: u64,
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
}

struct CachedTex {
    file_len: u64,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    shadow_res: u32,
    linear_sampler: wgpu::Sampler,
    env_sampler: wgpu::Sampler,
    tex_sampler: wgpu::Sampler,
    dummy_env_view: wgpu::TextureView,
    dummy_color_array_view: wgpu::TextureView,
    dummy_data_array_view: wgpu::TextureView,
    cached_env: Option<CachedEnv>,
    tex_cache: HashMap<String, CachedTex>,
    shadow_bgl: wgpu::BindGroupLayout,
    shadow_pipeline: wgpu::RenderPipeline,
    pbr_bgl: wgpu::BindGroupLayout,
    bg_pipeline: wgpu::RenderPipeline,
    pbr_opaque_pipeline: wgpu::RenderPipeline,
    pbr_fx_pipeline: wgpu::RenderPipeline,
    pbr_additive_pipeline: wgpu::RenderPipeline,
    fog_bgl: wgpu::BindGroupLayout,
    fog_pipeline: wgpu::RenderPipeline,
    dof_bgl: wgpu::BindGroupLayout,
    dof_pipeline: wgpu::RenderPipeline,
    bloom_bgl: wgpu::BindGroupLayout,
    bloom_bright_pipeline: wgpu::RenderPipeline,
    bloom_blur_pipeline: wgpu::RenderPipeline,
    tone_bgl: wgpu::BindGroupLayout,
    tone_pipeline: wgpu::RenderPipeline,
    vision_bgl: wgpu::BindGroupLayout,
    vision_pipeline: wgpu::RenderPipeline,
    wire_bgl: wgpu::BindGroupLayout,
    wire_pipeline: wgpu::RenderPipeline,
}

static GPU_CTX: OnceLock<Result<Mutex<GpuContext>, String>> = OnceLock::new();

// --- Pure-Rust IEEE-754 f32 -> f16 & Radiance RGBE .hdr / PNG environment loader ---

fn f32_to_f16(val: f32) -> u16 {
    if !val.is_finite() {
        return if val.is_sign_positive() { 0x7bff } else { 0x0000 };
    }
    crate::exr::f32_to_half_bits(val.clamp(0.0, 65504.0))
}

fn rgbe_to_linear_rgb(r: u8, g: u8, b: u8, e: u8) -> [f32; 3] {
    if e == 0 {
        return [0.0, 0.0, 0.0];
    }
    let f = 2.0_f32.powi(i32::from(e) - 128 - 8);
    [
        (f32::from(r) * f).clamp(0.0, 65504.0),
        (f32::from(g) * f).clamp(0.0, 65504.0),
        (f32::from(b) * f).clamp(0.0, 65504.0),
    ]
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = f32::from(v) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Pure-Rust Radiance RGBE `.hdr` parser supporting flat and RLE scanlines.
pub(crate) fn parse_radiance_hdr(bytes: &[u8]) -> Result<(u32, u32, Vec<u16>), String> {
    if !bytes.starts_with(b"#?RADIANCE") && !bytes.starts_with(b"#?RGBE") {
        return Err("not a Radiance RGBE .hdr file".to_string());
    }
    // Find blank line ending header.
    let mut pos = 0usize;
    let mut found_blank = false;
    while pos < bytes.len() {
        let line_end = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .ok_or("truncated HDR header")?
            + pos;
        let line = &bytes[pos..line_end];
        pos = line_end + 1;
        if line.is_empty() || line == b"\r" {
            found_blank = true;
            break;
        }
    }
    if !found_blank {
        return Err("missing blank line in HDR header".to_string());
    }

    // Parse resolution line: e.g. "-Y 512 +X 1024".
    let res_end = bytes[pos..]
        .iter()
        .position(|&b| b == b'\n')
        .ok_or("missing HDR resolution line")?
        + pos;
    let res_str = std::str::from_utf8(&bytes[pos..res_end])
        .map_err(|_| "invalid UTF-8 in HDR resolution line")?
        .trim();
    pos = res_end + 1;
    let tokens: Vec<&str> = res_str.split_whitespace().collect();
    if tokens.len() != 4 {
        return Err(format!("invalid HDR resolution line: '{res_str}'"));
    }
    let (height, width) = if tokens[0].ends_with('Y') && tokens[2].ends_with('X') {
        (
            tokens[1].parse::<usize>().map_err(|_| "bad HDR height")?,
            tokens[3].parse::<usize>().map_err(|_| "bad HDR width")?,
        )
    } else if tokens[0].ends_with('X') && tokens[2].ends_with('Y') {
        (
            tokens[3].parse::<usize>().map_err(|_| "bad HDR height")?,
            tokens[1].parse::<usize>().map_err(|_| "bad HDR width")?,
        )
    } else {
        return Err(format!("unsupported HDR orientation: '{res_str}'"));
    };
    if width == 0 || height == 0 || width > 8192 || height > 4096 {
        return Err(format!("unsupported HDR dimensions {width}x{height}"));
    }

    let mut out = vec![0u16; width * height * 4];
    let mut scanline = vec![[0u8; 4]; width];
    let mut channel_buf = vec![0u8; width * 4];

    for y in 0..height {
        if pos + 4 > bytes.len() {
            return Err("truncated HDR scanline data".to_string());
        }
        let b0 = bytes[pos];
        let b1 = bytes[pos + 1];
        let b2 = bytes[pos + 2];
        let b3 = bytes[pos + 3];
        let expected_w = (usize::from(b2) << 8) | usize::from(b3);
        if b0 == 2 && b1 == 2 && (b2 & 0x80) == 0 && expected_w == width && (8..=0x7fff).contains(&width) {
            pos += 4;
            for ch in 0..4 {
                let mut x = 0usize;
                while x < width {
                    if pos >= bytes.len() {
                        return Err("truncated HDR RLE stream".to_string());
                    }
                    let count = bytes[pos] as usize;
                    pos += 1;
                    if count > 128 {
                        let run = count - 128;
                        if pos >= bytes.len() || x + run > width {
                            return Err("corrupt HDR RLE run".to_string());
                        }
                        let val = bytes[pos];
                        pos += 1;
                        for k in 0..run {
                            channel_buf[ch * width + x + k] = val;
                        }
                        x += run;
                    } else {
                        if count == 0 || pos + count > bytes.len() || x + count > width {
                            return Err("corrupt HDR RLE literal".to_string());
                        }
                        channel_buf[ch * width + x..ch * width + x + count]
                            .copy_from_slice(&bytes[pos..pos + count]);
                        pos += count;
                        x += count;
                    }
                }
            }
            for (x, px) in scanline.iter_mut().enumerate() {
                *px = [
                    channel_buf[x],
                    channel_buf[width + x],
                    channel_buf[2 * width + x],
                    channel_buf[3 * width + x],
                ];
            }
        } else {
            let need = width * 4;
            if pos + need > bytes.len() {
                return Err("truncated uncompressed HDR scanline".to_string());
            }
            for (x, px) in scanline.iter_mut().enumerate() {
                let idx = pos + x * 4;
                *px = [bytes[idx], bytes[idx + 1], bytes[idx + 2], bytes[idx + 3]];
            }
            pos += need;
        }

        let dst_y = if tokens[0] == "+Y" { height - 1 - y } else { y };
        for (x, &[r, g, b, e]) in scanline.iter().enumerate() {
            let lin = rgbe_to_linear_rgb(r, g, b, e);
            let dst = (dst_y * width + x) * 4;
            out[dst] = f32_to_f16(lin[0]);
            out[dst + 1] = f32_to_f16(lin[1]);
            out[dst + 2] = f32_to_f16(lin[2]);
            out[dst + 3] = f32_to_f16(1.0);
        }
    }
    Ok((width as u32, height as u32, out))
}

fn load_env_image_f16(path: &str) -> Result<(u32, u32, Vec<u16>, u64), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read HDRI '{path}': {e}"))?;
    let file_len = bytes.len() as u64;
    if bytes.starts_with(b"#?RADIANCE")
        || bytes.starts_with(b"#?RGBE")
        || path.to_ascii_lowercase().ends_with(".hdr")
    {
        let (w, h, data) = parse_radiance_hdr(&bytes)?;
        return Ok((w, h, data, file_len));
    }
    let img = image::ImageReader::open(path)
        .map_err(|e| format!("cannot open environment image '{path}': {e}"))?
        .decode()
        .map_err(|e| format!("cannot decode environment image '{path}': {e}"))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || w > 8192 || h > 8192 {
        return Err(format!("environment image '{path}' dimensions {w}x{h} out of supported 1..=8192 range"));
    }
    let raw = img.as_raw();
    let cap = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| format!("environment image '{path}' dimensions overflow"))?;
    let mut out = Vec::with_capacity(cap);
    for px in raw.as_chunks::<3>().0 {
        out.push(f32_to_f16(srgb_u8_to_linear(px[0])));
        out.push(f32_to_f16(srgb_u8_to_linear(px[1])));
        out.push(f32_to_f16(srgb_u8_to_linear(px[2])));
        out.push(f32_to_f16(1.0));
    }
    Ok((w, h, out, file_len))
}

pub(crate) fn validate_env_image(path: &str) -> Result<(), String> {
    let _ = load_env_image_f16(path)?;
    Ok(())
}

pub(crate) fn validate_material_texture(path: &str) -> Result<(), String> {
    let img = image::ImageReader::open(path)
        .map_err(|e| format!("cannot open texture '{path}': {e}"))?
        .decode()
        .map_err(|e| format!("cannot decode texture '{path}': {e}"))?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err(format!("texture '{path}' has zero dimension"));
    }
    Ok(())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x03ff;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = u32::from(mant);
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (u32::from(mant) << 13)
    } else {
        sign | ((u32::from(exp) + (127 - 15)) << 23) | (u32::from(mant) << 13)
    };
    f32::from_bits(out_bits)
}

fn upload_rgba_tex_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    format: wgpu::TextureFormat,
    layers: &[(&str, u32, u32, &[u8])],
) -> (wgpu::Texture, wgpu::TextureView) {
    use image::imageops::{resize, FilterType};
    use image::RgbaImage;

    let layer_count = layers.len().max(2) as u32;
    let mut target_w = 1u32;
    let mut target_h = 1u32;
    for &(_, w, h, _) in layers {
        target_w = target_w.max(w);
        target_h = target_h.max(h);
    }
    let max_dim = if layers.len() == 1 { 1024 } else { 512 };
    target_w = target_w.clamp(1, max_dim);
    target_h = target_h.clamp(1, max_dim);

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: target_w,
            height: target_h,
            depth_or_array_layers: layer_count,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    });

    let zero_buf = vec![0u8; (target_w * target_h * 4) as usize];
    for li in 0..layer_count {
        let pixels_owned;
        let slice = if let Some(&(_, w, h, raw)) = layers.get(li as usize) {
            if w == target_w && h == target_h {
                raw
            } else if let Some(img) = RgbaImage::from_raw(w, h, raw.to_vec()) {
                pixels_owned = resize(&img, target_w, target_h, FilterType::Triangle).into_raw();
                &pixels_owned
            } else {
                &zero_buf
            }
        } else {
            &zero_buf
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: li },
                aspect: wgpu::TextureAspect::All,
            },
            slice,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(target_w * 4),
                rows_per_image: Some(target_h),
            },
            wgpu::Extent3d { width: target_w, height: target_h, depth_or_array_layers: 1 },
        );
    }

    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (tex, view)
}

fn load_cached_rgba(
    cache: &mut HashMap<String, CachedTex>,
    path: &str,
) -> Result<(u32, u32, Vec<u8>), String> {
    let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if let Some(hit) = cache.get(path) {
        if hit.file_len == file_len {
            return Ok((hit.width, hit.height, hit.rgba.clone()));
        }
    }
    let img = image::ImageReader::open(path)
        .map_err(|e| format!("cannot open texture '{path}': {e}"))?
        .decode()
        .map_err(|e| format!("cannot decode texture '{path}': {e}"))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    let rgba = img.into_raw();
    cache.insert(
        path.to_string(),
        CachedTex { file_len, width: w, height: h, rgba: rgba.clone() },
    );
    Ok((w, h, rgba))
}

fn upload_f16_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    data: &[u16],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 8),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&Default::default());
    (tex, view)
}

fn adapter_rank(ty: wgpu::DeviceType) -> u8 {
    match ty {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        wgpu::DeviceType::Other => 4,
    }
}

fn init_gpu() -> Result<Mutex<GpuContext>, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let mut adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    adapters.sort_by_key(|a| adapter_rank(a.get_info().device_type));
    if adapters.is_empty() {
        return Err("no wgpu adapter found (need Vulkan/Metal/DX12 or llvmpipe)".to_string());
    }

    let mut chosen: Option<(wgpu::Device, wgpu::Queue, String, bool)> = None;
    let mut last_err = String::new();
    for adapter in adapters {
        let info = adapter.get_info();
        let is_cpu = info.device_type == wgpu::DeviceType::Cpu;
        let adapter_name = if info.driver_info.is_empty() {
            info.name.clone()
        } else {
            format!("{} ({})", info.name, info.driver_info)
        };
        match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("nullmesh_wgpu"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            default_queue: Default::default(),
            memory_hints: wgpu::MemoryHints::default(),
            experimental_features: wgpu::ExperimentalFeatures::default(),
            trace: wgpu::Trace::Off,
        })) {
            Ok((device, queue)) => {
                chosen = Some((device, queue, adapter_name, is_cpu));
                break;
            }
            Err(e) => {
                last_err = format!("failed to create wgpu device on '{adapter_name}': {e}");
            }
        }
    }
    let (device, queue, adapter_name, is_cpu) = chosen.ok_or(last_err)?;
    let shadow_res = if is_cpu { 1024 } else { 2048 };

    let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("nullmesh_linear"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("nullmesh_env_sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    let tex_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("nullmesh_tex_sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    let (_dummy_tex, dummy_env_view) =
        upload_f16_texture(&device, &queue, "dummy_env", 1, 1, &[0, 0, 0, 0]);
    let (_dummy_col_arr, dummy_color_array_view) = upload_rgba_tex_array(
        &device,
        &queue,
        "dummy_color_arr",
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &[],
    );
    let (_dummy_data_arr, dummy_data_array_view) = upload_rgba_tex_array(
        &device,
        &queue,
        "dummy_data_arr",
        wgpu::TextureFormat::Rgba8Unorm,
        &[],
    );

    // --- Shadow pipeline ---
    let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shadow_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shadow.wgsl").into()),
    });
    let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("shadow_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("shadow_layout"),
        bind_group_layouts: &[Some(&shadow_bgl)],
        immediate_size: 0,
    });
    let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("shadow_pipeline"),
        layout: Some(&shadow_layout),
        vertex: wgpu::VertexState {
            module: &shadow_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::layout_pos_only())],
            compilation_options: Default::default(),
        },
        fragment: None,
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    // --- Main PBR & background pipelines ---
    let pbr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("pbr_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pbr.wgsl").into()),
    });
    let pbr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pbr_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let pbr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pbr_layout"),
        bind_group_layouts: &[Some(&pbr_bgl)],
        immediate_size: 0,
    });

    let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bg_pipeline"),
        layout: Some(&pbr_layout),
        vertex: wgpu::VertexState {
            module: &pbr_shader,
            entry_point: Some("vs_bg"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &pbr_shader,
            entry_point: Some("fs_bg"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let pbr_opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("pbr_opaque_pipeline"),
        layout: Some(&pbr_layout),
        vertex: wgpu::VertexState {
            module: &pbr_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::layout_full())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &pbr_shader,
            entry_point: Some("fs_main"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let pbr_fx_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("pbr_fx_pipeline"),
        layout: Some(&pbr_layout),
        vertex: wgpu::VertexState {
            module: &pbr_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::layout_full())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &pbr_shader,
            entry_point: Some("fs_main"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let pbr_additive_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("pbr_additive_pipeline"),
        layout: Some(&pbr_layout),
        vertex: wgpu::VertexState {
            module: &pbr_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::layout_full())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &pbr_shader,
            entry_point: Some("fs_additive"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    // --- Volumetric fog pipeline ---
    let fog_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fog_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/fog.wgsl").into()),
    });
    let fog_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("fog_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    });
    let fog_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("fog_layout"),
        bind_group_layouts: &[Some(&fog_bgl)],
        immediate_size: 0,
    });
    let fog_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("fog_pipeline"),
        layout: Some(&fog_layout),
        vertex: wgpu::VertexState {
            module: &fog_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &fog_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    // --- DOF pipeline ---
    let dof_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dof_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/dof.wgsl").into()),
    });
    let dof_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dof_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let dof_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dof_layout"),
        bind_group_layouts: &[Some(&dof_bgl)],
        immediate_size: 0,
    });
    let dof_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dof_pipeline"),
        layout: Some(&dof_layout),
        vertex: wgpu::VertexState {
            module: &dof_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &dof_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    // --- Bloom pipelines ---
    let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bloom_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/bloom.wgsl").into()),
    });
    let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bloom_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let bloom_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bloom_layout"),
        bind_group_layouts: &[Some(&bloom_bgl)],
        immediate_size: 0,
    });
    let bloom_bright_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bloom_bright_pipeline"),
        layout: Some(&bloom_layout),
        vertex: wgpu::VertexState {
            module: &bloom_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &bloom_shader,
            entry_point: Some("fs_bright"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let bloom_blur_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bloom_blur_pipeline"),
        layout: Some(&bloom_layout),
        vertex: wgpu::VertexState {
            module: &bloom_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &bloom_shader,
            entry_point: Some("fs_blur"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    // --- Tonemap pipeline ---
    let tone_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("tonemap_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/tonemap.wgsl").into()),
    });
    let tone_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tone_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let tone_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tone_layout"),
        bind_group_layouts: &[Some(&tone_bgl)],
        immediate_size: 0,
    });
    let tone_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("tone_pipeline"),
        layout: Some(&tone_layout),
        vertex: wgpu::VertexState {
            module: &tone_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &tone_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    // --- Vision passes pipeline (depth8, depth16, normal cam/world/tangent, id_mask) ---
    let vision_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vision_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/vision.wgsl").into()),
    });
    let vision_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("vision_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let vision_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vision_layout"),
        bind_group_layouts: &[Some(&vision_bgl)],
        immediate_size: 0,
    });
    let vision_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vision_pipeline"),
        layout: Some(&vision_layout),
        vertex: wgpu::VertexState {
            module: &vision_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::layout_full())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &vision_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    // --- Wireframe overlay pipeline ---
    let wire_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("wireframe_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/wireframe.wgsl").into()),
    });
    let wire_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wire_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let wire_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("wire_layout"),
        bind_group_layouts: &[Some(&wire_bgl)],
        immediate_size: 0,
    });
    let wire_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("wire_pipeline"),
        layout: Some(&wire_layout),
        vertex: wgpu::VertexState {
            module: &wire_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::layout_full())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &wire_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    Ok(Mutex::new(GpuContext {
        device,
        queue,
        adapter_name,
        shadow_res,
        linear_sampler,
        env_sampler,
        tex_sampler,
        dummy_env_view,
        dummy_color_array_view,
        dummy_data_array_view,
        cached_env: None,
        tex_cache: HashMap::new(),
        shadow_bgl,
        shadow_pipeline,
        pbr_bgl,
        bg_pipeline,
        pbr_opaque_pipeline,
        pbr_fx_pipeline,
        pbr_additive_pipeline,
        fog_bgl,
        fog_pipeline,
        dof_bgl,
        dof_pipeline,
        bloom_bgl,
        bloom_bright_pipeline,
        bloom_blur_pipeline,
        tone_bgl,
        tone_pipeline,
        vision_bgl,
        vision_pipeline,
        wire_bgl,
        wire_pipeline,
    }))
}

fn gpu() -> Result<&'static Mutex<GpuContext>, String> {
    GPU_CTX
        .get_or_init(init_gpu)
        .as_ref()
        .map_err(Clone::clone)
}

pub(crate) fn aligned_bytes_per_row(width: u32, bpp: u32) -> u32 {
    (width * bpp).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
}

#[cfg(test)]
/// Computes per-corner crease-angle split normals.
pub(crate) fn compute_split_normals(part: &Part, crease_deg: f64) -> Vec<[Vec3; 3]> {
    let cos_crease = crease_deg.to_radians().cos();
    let mut face_raw: Vec<DVec3> = Vec::with_capacity(part.face_count());
    let mut face_unit: Vec<DVec3> = Vec::with_capacity(part.face_count());
    let mut adj: HashMap<u32, Vec<usize>> = HashMap::new();

    for (fi, f) in part.mesh.faces.iter().enumerate() {
        let [a, b, c] = part.corners(f);
        let raw = (b - a).cross(c - a);
        let unit = raw.normalize_or_zero();
        face_raw.push(raw);
        face_unit.push(unit);
        if unit.length_squared() > 0.0 {
            for &vi in f {
                adj.entry(vi).or_default().push(fi);
            }
        }
    }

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
                    for &other in list {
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

pub(crate) struct SceneGeometry {
    pub opaque: Vec<Vertex>,
    pub shadow: Vec<Vertex>,
    pub fx_alpha: Vec<Vertex>,
    pub fx_add: Vec<Vertex>,
    pub materials: Vec<GpuMaterial>,
    pub color_tex_paths: Vec<String>,
    pub data_tex_paths: Vec<String>,
}

pub(crate) fn build_scene_geometry(
    parts: &[Part],
    ground: &ResolvedGround,
    scene_center: DVec3,
    cam_eye: DVec3,
) -> Result<SceneGeometry, String> {
    let mut color_tex_map: HashMap<String, f32> = HashMap::new();
    let mut color_tex_paths: Vec<String> = Vec::new();
    let mut data_tex_map: HashMap<String, f32> = HashMap::new();
    let mut data_tex_paths: Vec<String> = Vec::new();

    let mut intern_color = |path: &Option<String>| -> Result<f32, String> {
        let Some(p) = path.as_deref() else { return Ok(-1.0) };
        if p.is_empty() { return Ok(-1.0); }
        if let Some(&idx) = color_tex_map.get(p) {
            return Ok(idx);
        }
        if color_tex_paths.len() >= 256 {
            return Err("scene exceeds 256 unique albedo texture layer limit".to_string());
        }
        let idx = color_tex_paths.len() as f32;
        color_tex_paths.push(p.to_string());
        color_tex_map.insert(p.to_string(), idx);
        Ok(idx)
    };
    let mut intern_data = |path: &Option<String>| -> Result<f32, String> {
        let Some(p) = path.as_deref() else { return Ok(-1.0) };
        if p.is_empty() { return Ok(-1.0); }
        if let Some(&idx) = data_tex_map.get(p) {
            return Ok(idx);
        }
        if data_tex_paths.len() >= 256 {
            return Err("scene exceeds 256 unique data texture layer limit".to_string());
        }
        let idx = data_tex_paths.len() as f32;
        data_tex_paths.push(p.to_string());
        data_tex_map.insert(p.to_string(), idx);
        Ok(idx)
    };

    let mut opaque = Vec::new();
    let mut shadow = Vec::new();
    let mut fx_alpha_tris: Vec<(f64, [Vertex; 3])> = Vec::new();
    let mut fx_add_tris: Vec<(f64, [Vertex; 3])> = Vec::new();
    let mut materials: Vec<GpuMaterial> = Vec::with_capacity(parts.len() + 1);

    let mut push_mat = |m: &crate::lookdev::Material, is_sc: bool, is_ho: bool, allow_blend: bool| -> Result<u32, String> {
        let mut gm = m.to_gpu();
        gm.tex_indices = [
            intern_color(&m.albedo_tex_path)?,
            intern_data(&m.roughness_tex_path)?,
            intern_data(&m.metallic_tex_path)?,
            intern_data(&m.normal_tex_path)?,
        ];
        gm.weather_b[2] = if is_sc { 1.0 } else { 0.0 };
        gm.weather_b[3] = if is_ho { 1.0 } else { 0.0 };
        let my_idx = materials.len() as u32;
        materials.push(gm);
        if allow_blend && m.blend_mode != "none" {
            if let Some(ref bm) = m.blend_material {
                let mut bgm = bm.to_gpu();
                bgm.tex_indices = [
                    intern_color(&bm.albedo_tex_path)?,
                    intern_data(&bm.roughness_tex_path)?,
                    intern_data(&bm.metallic_tex_path)?,
                    intern_data(&bm.normal_tex_path)?,
                ];
                bgm.blend_info[0] = 0.0;
                bgm.blend_info[1] = -1.0;
                let b_idx = materials.len() as u32;
                materials.push(bgm);
                materials[my_idx as usize].blend_info[1] = b_idx as f32;
            }
        }
        Ok(my_idx)
    };

    for part in parts {
        if !part.visibility.render {
            continue;
        }
        let primary_idx = push_mat(&part.material, part.shadow_catcher, part.holdout, true)?;
        let mut slot_gpu_idxs = vec![primary_idx];
        for sm in &part.material_slots {
            slot_gpu_idxs.push(push_mat(sm, part.shadow_catcher, part.holdout, true)?);
        }
        let has_slots = !part.material_slots.is_empty()
            && part.mesh.face_materials.len() == part.face_count();

        let normals = compute_part_normals(part);
        let has_uv = part.mesh.uvs.len() == part.vert_count() && !part.mesh.uvs.is_empty();
        let has_vc =
            part.mesh.vertex_colors.len() == part.vert_count() && !part.mesh.vertex_colors.is_empty();
        let has_ao = part.mesh.vertex_ao.len() == part.vert_count() && !part.mesh.vertex_ao.is_empty();
        let any_edge_wear = part.material.edge_wear > 0.001
            || part.material_slots.iter().any(|sm| sm.edge_wear > 0.001)
            || part.material.blend_material.as_ref().is_some_and(|bm| bm.edge_wear > 0.001);
        let computed_wear = if any_edge_wear && part.mesh.edge_wear.len() != part.vert_count() {
            Some(compute_edge_wear_per_vertex(part))
        } else {
            None
        };
        let has_stored_wear =
            part.mesh.edge_wear.len() == part.vert_count() && !part.mesh.edge_wear.is_empty();

        for (fi, f) in part.mesh.faces.iter().enumerate() {
            let slot = if has_slots {
                (part.mesh.face_materials[fi] as usize).min(slot_gpu_idxs.len() - 1)
            } else {
                0
            };
            let mat = part.slot_material(slot as u16);
            let mat_idx = slot_gpu_idxs[slot];
            let is_add = mat.additive && !part.holdout && !part.shadow_catcher;
            let is_fx = !part.holdout
                && (part.shadow_catcher
                    || is_add
                    || mat.role == PartRole::Fx
                    || mat.opacity < 0.999
                    || mat.transmission > 0.05
                    || mat.shader_mode == "hologram"
                    || mat.shader_mode == "glass"
                    || mat.tex_alpha_cutout);

            let corners = part.corners(f);
            let nrms = normals[fi];
            let tri = [0, 1, 2].map(|k| {
                let vi = f[k] as usize;
                let uv = if has_uv { part.mesh.uvs[vi] } else { [0.0, 0.0] };
                let ao = if has_ao { part.mesh.vertex_ao[vi] } else { 1.0 };
                let wear = if has_stored_wear {
                    part.mesh.edge_wear[vi]
                } else if let Some(ref cw) = computed_wear {
                    cw[vi]
                } else {
                    0.0
                };
                let vc = if has_vc {
                    part.mesh.vertex_colors[vi]
                } else {
                    [0.0, 0.0, 0.0]
                };
                Vertex {
                    pos: corners[k].as_vec3().to_array(),
                    is_fg: 1.0,
                    normal: nrms[k].to_array(),
                    mat_idx,
                    uv,
                    ao_wear: [ao, wear],
                    vcolor: vc,
                    has_vcolor: if has_vc { 1.0 } else { 0.0 },
                }
            });
            if part.visibility.shadow && !part.shadow_catcher && !part.holdout && !is_fx {
                shadow.extend_from_slice(&tri);
            }
            if is_add {
                let centroid = (corners[0] + corners[1] + corners[2]) / 3.0;
                fx_add_tris.push((centroid.distance_squared(cam_eye), tri));
            } else if is_fx {
                let centroid = (corners[0] + corners[1] + corners[2]) / 3.0;
                fx_alpha_tris.push((centroid.distance_squared(cam_eye), tri));
            } else {
                opaque.extend_from_slice(&tri);
            }
        }
    }

    fx_alpha_tris.sort_by(|a, b| b.0.total_cmp(&a.0));
    fx_add_tris.sort_by(|a, b| b.0.total_cmp(&a.0));
    let fx_alpha: Vec<Vertex> = fx_alpha_tris.into_iter().flat_map(|(_, t)| t).collect();
    let fx_add: Vec<Vertex> = fx_add_tris.into_iter().flat_map(|(_, t)| t).collect();

    if ground.enabled {
        let half = ground.size * 0.5;
        let (cx, cy, z) = (scene_center.x as f32, scene_center.y as f32, ground.z as f32);
        let h = half as f32;
        let g_idx = push_mat(&ground.material, false, false, true)?;
        let v = |x: f32, y: f32| Vertex {
            pos: [x, y, z],
            is_fg: 0.0,
            normal: [0.0, 0.0, 1.0],
            mat_idx: g_idx,
            uv: [x, y],
            ao_wear: [1.0, 0.0],
            vcolor: [0.0; 3],
            has_vcolor: 0.0,
        };
        let p0 = v(cx - h, cy - h);
        let p1 = v(cx + h, cy - h);
        let p2 = v(cx + h, cy + h);
        let p3 = v(cx - h, cy + h);
        opaque.extend_from_slice(&[p0, p1, p2, p0, p2, p3]);
    }

    if materials.is_empty() {
        materials.push(GpuMaterial::default());
    }
    Ok(SceneGeometry {
        opaque,
        shadow,
        fx_alpha,
        fx_add,
        materials,
        color_tex_paths,
        data_tex_paths,
    })
}

#[cfg(test)]
pub(crate) fn build_vertices(
    parts: &[Part],
    ground: &ResolvedGround,
    scene_center: DVec3,
    cam_eye: DVec3,
) -> (Vec<Vertex>, Vec<Vertex>) {
    let geom = build_scene_geometry(parts, ground, scene_center, cam_eye).expect("build_scene_geometry");
    (geom.opaque, geom.fx_alpha)
}

fn create_tex(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn read_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<Vec<u8>, String> {
    let slice = buffer.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("wgpu device poll failed: {e}"))?;
    rx.recv()
        .map_err(|_| "wgpu readback channel closed".to_string())?
        .map_err(|e| format!("wgpu buffer map failed: {e}"))?;
    let data = slice
        .get_mapped_range()
        .map_err(|e| format!("wgpu get_mapped_range failed: {e}"))?
        .to_vec();
    buffer.unmap();
    Ok(data)
}

type RgbaFrame = (Vec<u8>, Vec<u8>, usize, f64, String);

struct PbrFrame {
    rgb: Vec<u8>,
    mask_alpha: Vec<u8>,
    hdr_rgba_f32: Option<Vec<f32>>,
    fg_count: usize,
    ms: f64,
    adapter: String,
}

fn render_realtime_rgba_inner(
    parts: &[Part],
    lookdev: &Lookdev,
    width: u32,
    height: u32,
    opts_json: &str,
) -> Result<RgbaFrame, String> {
    let f = render_pbr_core(parts, lookdev, width, height, opts_json, 0.0, false)?;
    Ok((f.rgb, f.mask_alpha, f.fg_count, f.ms, f.adapter))
}

fn render_pbr_core(
    parts: &[Part],
    lookdev: &Lookdev,
    width: u32,
    height: u32,
    opts_json: &str,
    aov_mode: f32,
    want_hdr_f32: bool,
) -> Result<PbrFrame, String> {
    if width < 16 || height < 16 || width > MAX_DIM || height > MAX_DIM {
        return Err(format!(
            "render dimensions must be between 16 and {MAX_DIM}, got {width}x{height}"
        ));
    }
    let opts: serde_json::Value = if opts_json.trim().is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_str(opts_json).map_err(|e| format!("invalid opts_json: {e}"))?
    };
    let exposure = if let Some(v) = opts.get("exposure").and_then(|v| v.as_f64()) {
        if !(v.is_finite() && (0.01..=100.0).contains(&v)) {
            return Err(format!("opts exposure must be finite in 0.01..=100.0, got {v:?}"));
        }
        v as f32
    } else {
        lookdev.exposure
    };
    let bloom_strength = if let Some(v) = opts.get("bloom_strength").and_then(|v| v.as_f64()) {
        if !(v.is_finite() && (0.0..=10.0).contains(&v)) {
            return Err(format!("opts bloom_strength must be finite in 0.0..=10.0, got {v:?}"));
        }
        v as f32
    } else if lookdev.bloom_enabled {
        lookdev.bloom_strength
    } else {
        0.0
    };
    let bloom_enabled_f = if bloom_strength > 0.0001 {
        1.0
    } else {
        0.0
    };
    let transparent_bg = lookdev.backdrop_mode == "transparent";

    let started = Instant::now();
    let mut ctx = gpu()?.lock().map_err(|_| "wgpu context mutex poisoned".to_string())?;

    // Load/cache HDRI environment texture if requested.
    let has_hdri = if let Some(ref hp) = lookdev.hdri_path {
        let meta_len = std::fs::metadata(hp).map(|m| m.len()).unwrap_or(0);
        let need_reload = ctx
            .cached_env
            .as_ref()
            .is_none_or(|c| c.path != *hp || c.file_len != meta_len);
        if need_reload {
            let (ew, eh, data, flen) = load_env_image_f16(hp)?;
            let (tex, view) =
                upload_f16_texture(&ctx.device, &ctx.queue, "hdri_env", ew, eh, &data);
            ctx.cached_env = Some(CachedEnv {
                path: hp.clone(),
                file_len: flen,
                _tex: tex,
                view,
            });
        }
        true
    } else {
        false
    };

    let (scene_lo, _scene_hi, scene_center, scene_radius) = scene_bounds(parts);
    let aspect = f64::from(width) / f64::from(height);
    let cam = resolve_camera(&lookdev.camera, parts, aspect);
    let ground = resolve_ground(&lookdev.ground, parts);
    let lights = resolve_lights(lookdev, parts);

    let eye = DVec3::from_array(cam.eye);
    let target = DVec3::from_array(cam.target);
    let up = DVec3::from_array(cam.up);
    let d_eye = (eye - scene_center).length().max(scene_radius);
    let far = if ground.enabled {
        cam.far.max(d_eye + ground.size * 2.0)
    } else {
        cam.far
    };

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
            far as f32,
        )
    } else {
        glam::camera::rh::proj::directx::perspective(
            cam.fov_y_rad as f32,
            aspect as f32,
            cam.near as f32,
            far as f32,
        )
    };
    let view_proj = proj * view;
    let inv_view_proj = view_proj.inverse();
    let inv_proj = proj.inverse();

    let shadow_light_idx = lights.iter().take(MAX_LIGHTS).position(|l| l.cast_shadows);
    let (has_shadow, light_vp) = if let Some(idx) = shadow_light_idx {
        let l = &lights[idx];
        let ldir = DVec3::from_array(l.direction).try_normalize().unwrap_or(DVec3::NEG_Z);
        let l_eye = scene_center - ldir * (scene_radius * 4.5);
        let l_up = if ldir.z.abs() > 0.99 { DVec3::Y } else { DVec3::Z };
        let l_view = glam::camera::rh::view::look_at_mat4(
            l_eye.as_vec3(),
            scene_center.as_vec3(),
            l_up.as_vec3(),
        );
        let span = (scene_radius * 2.6) as f32;
        let l_proj = glam::camera::rh::proj::directx::orthographic(
            -span,
            span,
            -span,
            span,
            (scene_radius * 0.1) as f32,
            (scene_radius * 12.0) as f32,
        );
        (1.0f32, l_proj * l_view)
    } else {
        (0.0f32, Mat4::IDENTITY)
    };

    let geom = build_scene_geometry(parts, &ground, scene_center, eye)?;
    let opaque_verts = geom.opaque;
    let shadow_verts = geom.shadow;
    let fx_verts = geom.fx_alpha;
    let fx_add_verts = geom.fx_add;
    let gpu_materials = geom.materials;

    // Upload color & data texture arrays (falling back to 1x1x2 dummy arrays when empty).
    let mut color_loaded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(geom.color_tex_paths.len());
    for p in &geom.color_tex_paths {
        color_loaded.push(load_cached_rgba(&mut ctx.tex_cache, p)?);
    }
    let mut data_loaded: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(geom.data_tex_paths.len());
    for p in &geom.data_tex_paths {
        data_loaded.push(load_cached_rgba(&mut ctx.tex_cache, p)?);
    }
    let device = &ctx.device;
    let queue = &ctx.queue;
    let env_view = if has_hdri {
        if let Some(ref env) = ctx.cached_env {
            &env.view
        } else {
            &ctx.dummy_env_view
        }
    } else {
        &ctx.dummy_env_view
    };
    let uploaded_col_arr = (!color_loaded.is_empty()).then(|| {
        let refs: Vec<(&str, u32, u32, &[u8])> = geom
            .color_tex_paths
            .iter()
            .zip(&color_loaded)
            .map(|(p, (w, h, b))| (p.as_str(), *w, *h, b.as_slice()))
            .collect();
        upload_rgba_tex_array(
            device,
            queue,
            "color_tex_array",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &refs,
        )
    });
    let uploaded_data_arr = (!data_loaded.is_empty()).then(|| {
        let refs: Vec<(&str, u32, u32, &[u8])> = geom
            .data_tex_paths
            .iter()
            .zip(&data_loaded)
            .map(|(p, (w, h, b))| (p.as_str(), *w, *h, b.as_slice()))
            .collect();
        upload_rgba_tex_array(
            device,
            queue,
            "data_tex_array",
            wgpu::TextureFormat::Rgba8Unorm,
            &refs,
        )
    });
    let color_arr_view = uploaded_col_arr
        .as_ref()
        .map(|x| &x.1)
        .unwrap_or(&ctx.dummy_color_array_view);
    let data_arr_view = uploaded_data_arr
        .as_ref()
        .map(|x| &x.1)
        .unwrap_or(&ctx.dummy_data_array_view);

    let opaque_vbuf = (!opaque_verts.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("opaque_vbuf"),
            contents: bytemuck::cast_slice(&opaque_verts),
            usage: wgpu::BufferUsages::VERTEX,
        })
    });
    let shadow_vbuf = (!shadow_verts.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow_vbuf"),
            contents: bytemuck::cast_slice(&shadow_verts),
            usage: wgpu::BufferUsages::VERTEX,
        })
    });
    let fx_vbuf = (!fx_verts.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fx_vbuf"),
            contents: bytemuck::cast_slice(&fx_verts),
            usage: wgpu::BufferUsages::VERTEX,
        })
    });
    let fx_add_vbuf = (!fx_add_verts.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fx_add_vbuf"),
            contents: bytemuck::cast_slice(&fx_add_verts),
            usage: wgpu::BufferUsages::VERTEX,
        })
    });
    let mat_sbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("materials_sbuf"),
        contents: bytemuck::cast_slice(&gpu_materials),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let mut gpu_lights = [GpuLight::default(); MAX_LIGHTS];
    let light_count = lights.len().min(MAX_LIGHTS);
    for (i, l) in lights.iter().take(light_count).enumerate() {
        let kind_f = match l.kind {
            LightKind::Directional => 0.0,
            LightKind::Point => 1.0,
            LightKind::Spot => 2.0,
            LightKind::Area => 3.0,
        };
        let half_ang = (l.cone_angle_deg * 0.5).clamp(0.5, 89.5);
        let cos_outer = half_ang.to_radians().cos();
        let cos_inner = (half_ang * (1.0 - l.spot_softness.clamp(0.0, 0.99)))
            .to_radians()
            .cos()
            .max(cos_outer + 0.001);
        gpu_lights[i] = GpuLight {
            pos_kind: [l.position[0] as f32, l.position[1] as f32, l.position[2] as f32, kind_f],
            dir_size: [l.direction[0] as f32, l.direction[1] as f32, l.direction[2] as f32, l.size],
            color_intensity: [l.color[0], l.color[1], l.color[2], l.intensity],
            spot_area_gobo: [cos_outer, cos_inner, l.area_width, gobo_pattern_id(&l.gobo_pattern)],
            extra: [
                l.area_height,
                if l.area_shape == "disc" { 1.0 } else { 0.0 },
                l.gobo_scale,
                0.0,
            ],
        };
    }

    let fog_base_z = lookdev.fog.base_height.unwrap_or(scene_lo.z as f32);
    let fog_max_d = lookdev
        .fog
        .max_distance
        .unwrap_or((scene_radius * 28.0).max(d_eye * 3.5) as f32);

    let sun_el = lookdev.sun_elevation_deg.to_radians();
    let sun_az = lookdev.sun_azimuth_deg.to_radians();
    let sun_dir = [
        sun_az.sin() * sun_el.cos(),
        -sun_az.cos() * sun_el.cos(),
        sun_el.sin(),
    ];

    let scene_u = SceneUniform {
        view_proj: view_proj.to_cols_array_2d(),
        inv_view_proj: inv_view_proj.to_cols_array_2d(),
        light_vp: light_vp.to_cols_array_2d(),
        cam_pos: [cam.eye[0] as f32, cam.eye[1] as f32, cam.eye[2] as f32, exposure],
        ambient: [
            lookdev.ambient_color[0],
            lookdev.ambient_color[1],
            lookdev.ambient_color[2],
            lookdev.ambient_strength,
        ],
        bg_color: [
            lookdev.background_color[0],
            lookdev.background_color[1],
            lookdev.background_color[2],
            light_count as f32,
        ],
        shadow_params: [
            has_shadow,
            ctx.shadow_res as f32,
            shadow_light_idx.unwrap_or(0) as f32,
            scene_radius as f32,
        ],
        fog_params: [
            if lookdev.fog.enabled { 1.0 } else { 0.0 },
            lookdev.fog.density,
            lookdev.fog.height_falloff,
            fog_base_z,
        ],
        fog_color: [
            lookdev.fog.color[0],
            lookdev.fog.color[1],
            lookdev.fog.color[2],
            lookdev.fog.anisotropy,
        ],
        fog_range: [lookdev.fog.start_distance, fog_max_d, width as f32, height as f32],
        lights: gpu_lights,
        env_params: [
            if has_hdri { 1.0 } else { 0.0 },
            lookdev.hdri_strength,
            lookdev.hdri_rotation_deg.to_radians(),
            if lookdev.sun_enabled { 1.0 } else { 0.0 },
        ],
        sun_params: [sun_dir[0], sun_dir[1], sun_dir[2], lookdev.sun_turbidity],
        caustics_params: [
            lookdev.caustics_color[0],
            lookdev.caustics_color[1],
            lookdev.caustics_color[2],
            lookdev.caustics_strength,
        ],
        caustics_extra: [
            lookdev.caustics_scale,
            backdrop_mode_id(&lookdev.backdrop_mode),
            (lookdev.backdrop_seed % 10000) as f32,
            if transparent_bg { 1.0 } else { 0.0 },
        ],
        backdrop_a: [
            lookdev.backdrop_color_a[0],
            lookdev.backdrop_color_a[1],
            lookdev.backdrop_color_a[2],
            lookdev.sky_strength,
        ],
        backdrop_b: [
            lookdev.backdrop_color_b[0],
            lookdev.backdrop_color_b[1],
            lookdev.backdrop_color_b[2],
            aov_mode,
        ],
    };

    let scene_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("scene_ubuf"),
        contents: bytemuck::bytes_of(&scene_u),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let shadow_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shadow_ubuf"),
        contents: bytemuck::bytes_of(&ShadowUniform { light_vp: light_vp.to_cols_array_2d() }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let dof_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dof_ubuf"),
        contents: bytemuck::bytes_of(&DofParams {
            inv_proj: inv_proj.to_cols_array_2d(),
            params: [
                if cam.dof_enabled { 1.0 } else { 0.0 },
                cam.focus_distance as f32,
                cam.aperture_fstop,
                10.0,
            ],
            inv_size: [1.0 / width as f32, 1.0 / height as f32, width as f32, height as f32],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bw = (width / 2).max(1);
    let bh = (height / 2).max(1);
    let bloom_h_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bloom_h_ubuf"),
        contents: bytemuck::bytes_of(&BloomParams {
            direction: [1.0, 0.0],
            inv_size: [1.0 / bw as f32, 1.0 / bh as f32],
            params: [lookdev.bloom_threshold, bloom_enabled_f, 0.0, 0.0],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bloom_v_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bloom_v_ubuf"),
        contents: bytemuck::bytes_of(&BloomParams {
            direction: [0.0, 1.0],
            inv_size: [1.0 / bw as f32, 1.0 / bh as f32],
            params: [lookdev.bloom_threshold, bloom_enabled_f, 0.0, 0.0],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let (look_contrast, look_sat) = color_look_params(&lookdev.color_look);
    let tone_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tone_ubuf"),
        contents: bytemuck::bytes_of(&ToneParams {
            exposure,
            bloom_strength,
            white_balance_k: lookdev.white_balance_k,
            vignette_strength: lookdev.vignette_strength,
            vignette_radius: lookdev.vignette_radius,
            chromatic_aberration: lookdev.chromatic_aberration,
            film_grain: lookdev.film_grain,
            lut_id: lut_preset_id(&lookdev.lut_preset),
            color_grade: [
                lookdev.color_grade[0],
                lookdev.color_grade[1],
                lookdev.color_grade[2],
                if transparent_bg { 1.0 } else { 0.0 },
            ],
            resolution: [
                width as f32,
                height as f32,
                (lookdev.backdrop_seed % 1000) as f32,
                0.0,
            ],
            cm_params: [
                view_transform_id(&lookdev.view_transform),
                look_contrast,
                lookdev.gamma,
                look_sat,
            ],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    // Render targets
    let shadow_tex = create_tex(
        device,
        "shadow_depth",
        ctx.shadow_res,
        ctx.shadow_res,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let hdr_main = create_tex(
        device,
        "hdr_main",
        width,
        height,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    );
    let hdr_fogged = create_tex(
        device,
        "hdr_fogged",
        width,
        height,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let hdr_dof = create_tex(
        device,
        "hdr_dof",
        width,
        height,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    );
    let depth_tex = create_tex(
        device,
        "depth_main",
        width,
        height,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let mask_tex = create_tex(
        device,
        "fg_mask",
        width,
        height,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let bloom_a = create_tex(
        device,
        "bloom_a",
        bw,
        bh,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let bloom_b = create_tex(
        device,
        "bloom_b",
        bw,
        bh,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let ldr_tex = create_tex(
        device,
        "ldr_out",
        width,
        height,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );

    let shadow_view = shadow_tex.create_view(&Default::default());
    let hdr_main_view = hdr_main.create_view(&Default::default());
    let hdr_fogged_view = hdr_fogged.create_view(&Default::default());
    let hdr_dof_view = hdr_dof.create_view(&Default::default());
    let depth_view = depth_tex.create_view(&Default::default());
    let mask_view = mask_tex.create_view(&Default::default());
    let bloom_a_view = bloom_a.create_view(&Default::default());
    let bloom_b_view = bloom_b.create_view(&Default::default());
    let ldr_view = ldr_tex.create_view(&Default::default());

    let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shadow_bg"),
        layout: &ctx.shadow_bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: shadow_ubuf.as_entire_binding() }],
    });
    let pbr_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pbr_bg"),
        layout: &ctx.pbr_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: scene_ubuf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&shadow_view),
            },
            wgpu::BindGroupEntry { binding: 2, resource: mat_sbuf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(env_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&ctx.env_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(color_arr_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(data_arr_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Sampler(&ctx.tex_sampler),
            },
        ],
    });
    let fog_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fog_bg"),
        layout: &ctx.fog_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: scene_ubuf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hdr_main_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&depth_view),
            },
        ],
    });
    let dof_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dof_bg"),
        layout: &ctx.dof_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: dof_ubuf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hdr_fogged_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(&ctx.linear_sampler),
            },
        ],
    });
    let bloom_bright_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bloom_bright_bg"),
        layout: &ctx.bloom_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: bloom_h_ubuf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hdr_dof_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&ctx.linear_sampler),
            },
        ],
    });
    let bloom_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bloom_h_bg"),
        layout: &ctx.bloom_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: bloom_h_ubuf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&bloom_a_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&ctx.linear_sampler),
            },
        ],
    });
    let bloom_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bloom_v_bg"),
        layout: &ctx.bloom_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: bloom_v_ubuf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&bloom_b_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&ctx.linear_sampler),
            },
        ],
    });
    let tone_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tone_bg"),
        layout: &ctx.tone_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: tone_ubuf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hdr_dof_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&bloom_a_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(&ctx.linear_sampler),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("nullmesh_render_encoder"),
    });

    // Pass 1: Shadow depth map
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &shadow_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        if has_shadow > 0.5 {
            if let Some(ref vb) = shadow_vbuf {
                pass.set_pipeline(&ctx.shadow_pipeline);
                pass.set_bind_group(0, &shadow_bg, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.draw(0..shadow_verts.len() as u32, 0..1);
            }
        }
    }

    // Pass 2: Backdrop + PBR + FX + additive + foreground mask
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("main_pbr_pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_main_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &mask_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&ctx.bg_pipeline);
        pass.set_bind_group(0, &pbr_bg, &[]);
        pass.draw(0..3, 0..1);
        if let Some(ref vb) = opaque_vbuf {
            pass.set_pipeline(&ctx.pbr_opaque_pipeline);
            pass.set_bind_group(0, &pbr_bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.draw(0..opaque_verts.len() as u32, 0..1);
        }
        if let Some(ref vb) = fx_vbuf {
            pass.set_pipeline(&ctx.pbr_fx_pipeline);
            pass.set_bind_group(0, &pbr_bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.draw(0..fx_verts.len() as u32, 0..1);
        }
        if let Some(ref vb) = fx_add_vbuf {
            pass.set_pipeline(&ctx.pbr_additive_pipeline);
            pass.set_bind_group(0, &pbr_bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.draw(0..fx_add_verts.len() as u32, 0..1);
        }
    }

    // Pass 3: Fog
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fog_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &hdr_fogged_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&ctx.fog_pipeline);
        pass.set_bind_group(0, &fog_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    // Pass 4: Depth of Field
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dof_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &hdr_dof_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&ctx.dof_pipeline);
        pass.set_bind_group(0, &dof_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    // Pass 5: Bloom bright + separable H/V blur
    for (label, target_view, pipeline, bg) in [
        ("bloom_bright", &bloom_a_view, &ctx.bloom_bright_pipeline, &bloom_bright_bg),
        ("bloom_blur_h", &bloom_b_view, &ctx.bloom_blur_pipeline, &bloom_h_bg),
        ("bloom_blur_v", &bloom_a_view, &ctx.bloom_blur_pipeline, &bloom_v_bg),
    ] {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }

    // Pass 6: Tonemap + WB + CA + LUT + Vignette + Film Grain
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tonemap_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &ldr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&ctx.tone_pipeline);
        pass.set_bind_group(0, &tone_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    let padded_row = aligned_bytes_per_row(width, 4);
    let read_size = u64::from(padded_row) * u64::from(height);
    let ldr_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ldr_readback"),
        size: read_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mask_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mask_readback"),
        size: read_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let layout = wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(padded_row),
        rows_per_image: Some(height),
    };
    let extent = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &ldr_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo { buffer: &ldr_buf, layout },
        extent,
    );
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &mask_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo { buffer: &mask_buf, layout },
        extent,
    );
    let hdr_read_opt = want_hdr_f32.then(|| {
        let padded_hdr = aligned_bytes_per_row(width, 8);
        let hdr_size = u64::from(padded_hdr) * u64::from(height);
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hdr_readback"),
            size: hdr_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let src_tex = if aov_mode > 0.5 { &hdr_main } else { &hdr_dof };
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_hdr),
                    rows_per_image: Some(height),
                },
            },
            extent,
        );
        (buf, padded_hdr)
    });
    queue.submit(Some(encoder.finish()));

    let ldr_raw = read_buffer(device, &ldr_buf)?;
    let mask_raw = read_buffer(device, &mask_buf)?;
    let hdr_rgba_f32 = match hdr_read_opt {
        Some((buf, padded_hdr)) => {
            let raw = read_buffer(device, &buf)?;
            let row_bytes = (width * 8) as usize;
            let p_usize = padded_hdr as usize;
            let mut f32_out = Vec::with_capacity((width * height * 4) as usize);
            for y in 0..height as usize {
                let base = y * p_usize;
                let row = &raw[base..base + row_bytes];
                for pair in row.as_chunks::<2>().0 {
                    f32_out.push(f16_to_f32(u16::from_le_bytes(*pair)));
                }
            }
            Some(f32_out)
        }
        None => None,
    };

    let row_len = (width * 4) as usize;
    let padded_usize = padded_row as usize;
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    let mut mask_alpha = Vec::with_capacity((width * height) as usize);
    let mut fg_count: usize = 0;

    for y in 0..height as usize {
        let base = y * padded_usize;
        let ldr_row = &ldr_raw[base..base + row_len];
        let mask_row = &mask_raw[base..base + row_len];
        for x in 0..width as usize {
            let p = x * 4;
            rgb.extend_from_slice(&ldr_row[p..p + 3]);
            let a = mask_row[p + 3];
            mask_alpha.push(a);
            if a >= 128 {
                fg_count += 1;
            }
        }
    }

    let ms = (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
    Ok(PbrFrame {
        rgb,
        mask_alpha,
        hdr_rgba_f32,
        fg_count,
        ms,
        adapter: ctx.adapter_name.clone(),
    })
}

fn render_realtime_inner(
    parts: &[Part],
    lookdev: &Lookdev,
    width: u32,
    height: u32,
    opts_json: &str,
) -> Result<(Vec<u8>, usize, f64, String), String> {
    let (rgb, _, fg_count, ms, adapter) =
        render_realtime_rgba_inner(parts, lookdev, width, height, opts_json)?;
    Ok((rgb, fg_count, ms, adapter))
}

fn format_meta(
    path: &str,
    width: u32,
    height: u32,
    fg_count: usize,
    ms: f64,
    adapter: String,
) -> Result<String, String> {
    let total_px = (u64::from(width) * u64::from(height)).max(1) as f64;
    let coverage = (100.0 * fg_count as f64 / total_px * 1000.0).round() / 1000.0;
    serde_json::to_string(&RenderMeta {
        kind: "render",
        mode: "realtime",
        path: path.to_string(),
        width,
        height,
        is_blank: fg_count == 0,
        alpha_coverage_pct: coverage,
        ms,
        backend: "wgpu",
        adapter,
    })
    .map_err(|e| e.to_string())
}

fn write_rgb8_png(path: &str, rgb: &[u8], width: u32, height: u32) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("cannot create '{path}': {e}"))?;
    PngEncoder::new_with_quality(BufWriter::new(file), CompressionType::Fast, FilterType::Up)
        .write_image(rgb, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| format!("cannot write '{path}': {e}"))
}

fn write_rgba8_png(path: &str, rgba: &[u8], width: u32, height: u32) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("cannot create '{path}': {e}"))?;
    PngEncoder::new_with_quality(BufWriter::new(file), CompressionType::Fast, FilterType::Up)
        .write_image(rgba, width, height, ExtendedColorType::Rgba8)
        .map_err(|e| format!("cannot write '{path}': {e}"))
}

fn write_l16_png(path: &str, vals: &[u16], width: u32, height: u32) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&v.to_be_bytes());
    }
    let file = File::create(path).map_err(|e| format!("cannot create '{path}': {e}"))?;
    PngEncoder::new_with_quality(BufWriter::new(file), CompressionType::Fast, FilterType::Up)
        .write_image(&bytes, width, height, ExtendedColorType::L16)
        .map_err(|e| format!("cannot write '{path}': {e}"))
}

pub fn render_realtime(
    parts: &[Part],
    lookdev: &Lookdev,
    path: &str,
    width: u32,
    height: u32,
    opts_json: &str,
) -> Result<String, String> {
    let (rgb, mask_a, fg_count, ms, adapter) =
        render_realtime_rgba_inner(parts, lookdev, width, height, opts_json)?;
    if lookdev.backdrop_mode == "transparent" {
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for (px, &a) in rgb.as_chunks::<3>().0.iter().zip(mask_a.iter()) {
            rgba.extend_from_slice(px);
            rgba.push(a);
        }
        write_rgba8_png(path, &rgba, width, height)?;
    } else {
        write_rgb8_png(path, &rgb, width, height)?;
    }
    format_meta(path, width, height, fg_count, ms, adapter)
}

pub fn render_realtime_rgb24(
    parts: &[Part],
    lookdev: &Lookdev,
    width: u32,
    height: u32,
    opts_json: &str,
) -> Result<(Vec<u8>, String), String> {
    let (rgb, fg_count, ms, adapter) =
        render_realtime_inner(parts, lookdev, width, height, opts_json)?;
    let meta = format_meta("", width, height, fg_count, ms, adapter)?;
    Ok((rgb, meta))
}

fn fnv1a_cryptomatte_f32(name: &str) -> (u32, f32) {
    let mut h: u32 = 0x811c_9dc5;
    for &b in name.as_bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    let exp = (h >> 23) & 0xff;
    if exp == 0 || exp == 0xff {
        h ^= 1 << 23;
    }
    (h, f32::from_bits(h))
}

/// Renders one or more linear HDR passes into a single multi-layer uncompressed scanline OpenEXR 2.0 file.
/// Supported passes: `beauty` (alias `combined`), `diffuse`, `glossy`, `mist`, `cryptomatte`, `normal`, `depth`.
pub fn render_passes_exr(
    parts: &[Part],
    lookdev: &Lookdev,
    out_path: &str,
    width: u32,
    height: u32,
    passes: &[String],
    opts_json: &str,
) -> Result<String, String> {
    use crate::exr::{write_scanline_exr, ExrChannel, ExrPixelType};

    if width < 16 || height < 16 || width > MAX_DIM || height > MAX_DIM {
        return Err(format!(
            "render dimensions must be between 16 and {MAX_DIM}, got {width}x{height}"
        ));
    }
    if passes.is_empty() {
        return Err("render_passes_exr requires at least one pass name".to_string());
    }
    let opts: serde_json::Value = if opts_json.trim().is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_str(opts_json)
            .map_err(|e| format!("invalid render_passes_exr opts_json: {e}"))?
    };
    if let Some(fmt_v) = opts.get("format") {
        if let Some(fmt_s) = fmt_v.as_str() {
            if !fmt_s.trim().eq_ignore_ascii_case("exr") {
                return Err(format!(
                    "render_passes_exr only supports format='exr', got '{fmt_s}'"
                ));
            }
        } else if !fmt_v.is_null() {
            return Err(format!(
                "render_passes_exr format must be 'exr', got {fmt_v}"
            ));
        }
    }
    let bit_depth: u64 = match opts.get("bit_depth") {
        None | Some(serde_json::Value::Null) => 32,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| format!("EXR bit_depth must be 16 or 32, got {v}"))?,
    };
    let exr_pt = match bit_depth {
        16 => ExrPixelType::Half,
        32 => ExrPixelType::Float,
        other => {
            return Err(format!("EXR bit_depth must be 16 or 32, got {other}"));
        }
    };
    let started = Instant::now();
    let px_count = (width as usize) * (height as usize);
    let mut owned_channels: Vec<(String, ExrPixelType, Vec<f32>)> = Vec::new();
    let mut seen_passes = std::collections::HashSet::new();
    let mut emitted_passes = Vec::new();
    let mut cryptomatte_manifest = serde_json::Map::new();
    let mut adapter_name = String::new();

    for raw in passes {
        let p = raw.trim().to_ascii_lowercase();
        let canonical = match p.as_str() {
            "beauty" | "combined" => "beauty",
            "diffuse" => "diffuse",
            "glossy" => "glossy",
            "mist" => "mist",
            "cryptomatte" => "cryptomatte",
            "normal" => "normal",
            "depth" => "depth",
            other => {
                return Err(format!(
                    "unknown EXR pass '{other}'; available: beauty, combined, diffuse, glossy, mist, cryptomatte, normal, depth"
                ));
            }
        };
        if !seen_passes.insert(canonical) {
            continue;
        }
        emitted_passes.push(canonical.to_string());

        match canonical {
            "beauty" => {
                let frame = render_pbr_core(parts, lookdev, width, height, opts_json, 0.0, true)?;
                adapter_name = frame.adapter;
                let hdr = frame.hdr_rgba_f32.ok_or("missing HDR beauty buffer")?;
                let mut r = Vec::with_capacity(px_count);
                let mut g = Vec::with_capacity(px_count);
                let mut b = Vec::with_capacity(px_count);
                let mut a = Vec::with_capacity(px_count);
                for (px, &ma) in hdr.as_chunks::<4>().0.iter().zip(&frame.mask_alpha) {
                    r.push(px[0]);
                    g.push(px[1]);
                    b.push(px[2]);
                    let alpha = if lookdev.backdrop_mode == "transparent" {
                        f32::from(ma) / 255.0
                    } else {
                        1.0
                    };
                    a.push(alpha);
                }
                owned_channels.push(("R".into(), exr_pt, r));
                owned_channels.push(("G".into(), exr_pt, g));
                owned_channels.push(("B".into(), exr_pt, b));
                owned_channels.push(("A".into(), exr_pt, a));
            }
            "diffuse" | "glossy" => {
                let mode_f = if canonical == "diffuse" { 1.0 } else { 2.0 };
                let frame = render_pbr_core(parts, lookdev, width, height, opts_json, mode_f, true)?;
                adapter_name = frame.adapter;
                let hdr = frame.hdr_rgba_f32.ok_or("missing HDR AOV buffer")?;
                let mut r = Vec::with_capacity(px_count);
                let mut g = Vec::with_capacity(px_count);
                let mut b = Vec::with_capacity(px_count);
                for px in hdr.as_chunks::<4>().0 {
                    r.push(px[0]);
                    g.push(px[1]);
                    b.push(px[2]);
                }
                owned_channels.push((format!("{canonical}.R"), exr_pt, r));
                owned_channels.push((format!("{canonical}.G"), exr_pt, g));
                owned_channels.push((format!("{canonical}.B"), exr_pt, b));
            }
            "mist" => {
                let frame = render_pbr_core(parts, lookdev, width, height, opts_json, 3.0, true)?;
                adapter_name = frame.adapter;
                let hdr = frame.hdr_rgba_f32.ok_or("missing HDR mist buffer")?;
                let z: Vec<f32> = hdr.as_chunks::<4>().0.iter().map(|px| px[0]).collect();
                owned_channels.push(("mist.Z".into(), exr_pt, z));
            }
            "cryptomatte" => {
                let (view, view_proj, _, _) = compute_camera_matrices(parts, lookdev, width, height);
                let verts = build_vision_vertices(parts, false, None, false);
                let (rgba, _, _, adapter) = run_vision_pass_rgba(
                    &verts,
                    view,
                    view_proj,
                    [0.0, 1.0, 0.0, 6.0],
                    wgpu::Color::TRANSPARENT,
                    width,
                    height,
                )?;
                adapter_name = adapter;
                let hashes: Vec<(u32, f32)> = parts
                    .iter()
                    .map(|pt| {
                        let (h, f) = fnv1a_cryptomatte_f32(&pt.name);
                        cryptomatte_manifest
                            .insert(pt.name.clone(), serde_json::Value::String(format!("{h:08x}")));
                        (h, f)
                    })
                    .collect();
                let mut cr = Vec::with_capacity(px_count);
                let mut cg = Vec::with_capacity(px_count);
                let cb = vec![0.0f32; px_count];
                let ca = vec![0.0f32; px_count];
                for px in rgba.as_chunks::<4>().0 {
                    if px[3] >= 128 {
                        let idx = usize::from(px[0])
                            | (usize::from(px[1]) << 8)
                            | (usize::from(px[2]) << 16);
                        if let Some(&(_, fid)) = hashes.get(idx) {
                            cr.push(fid);
                            cg.push(1.0);
                        } else {
                            cr.push(0.0);
                            cg.push(0.0);
                        }
                    } else {
                        cr.push(0.0);
                        cg.push(0.0);
                    }
                }
                // Cryptomatte FNV-1a IDs must stay exact IEEE-754 float32 per the Cryptomatte spec.
                owned_channels.push(("CryptoObject00.R".into(), ExrPixelType::Float, cr));
                owned_channels.push(("CryptoObject00.G".into(), ExrPixelType::Float, cg));
                owned_channels.push(("CryptoObject00.B".into(), ExrPixelType::Float, cb));
                owned_channels.push(("CryptoObject00.A".into(), ExrPixelType::Float, ca));
            }
            "normal" => {
                let (view, view_proj, _, _) = compute_camera_matrices(parts, lookdev, width, height);
                let verts = build_vision_vertices(parts, false, None, false);
                let (rgba, _, _, adapter) = run_vision_pass_rgba(
                    &verts,
                    view,
                    view_proj,
                    [0.0, 1.0, 0.0, 2.0],
                    wgpu::Color::TRANSPARENT,
                    width,
                    height,
                )?;
                adapter_name = adapter;
                let mut nx = Vec::with_capacity(px_count);
                let mut ny = Vec::with_capacity(px_count);
                let mut nz = Vec::with_capacity(px_count);
                for px in rgba.as_chunks::<4>().0 {
                    if px[3] >= 128 {
                        nx.push(f32::from(px[0]) / 255.0 * 2.0 - 1.0);
                        ny.push(f32::from(px[1]) / 255.0 * 2.0 - 1.0);
                        nz.push(f32::from(px[2]) / 255.0 * 2.0 - 1.0);
                    } else {
                        nx.push(0.0);
                        ny.push(0.0);
                        nz.push(0.0);
                    }
                }
                owned_channels.push(("normal.X".into(), exr_pt, nx));
                owned_channels.push(("normal.Y".into(), exr_pt, ny));
                owned_channels.push(("normal.Z".into(), exr_pt, nz));
            }
            "depth" => {
                let (view, view_proj, cam_near, cam_far) =
                    compute_camera_matrices(parts, lookdev, width, height);
                let verts = build_vision_vertices(parts, false, None, false);
                let (rgba, _, _, adapter) = run_vision_pass_rgba(
                    &verts,
                    view,
                    view_proj,
                    [cam_near as f32, cam_far as f32, 0.0, 5.0],
                    wgpu::Color { r: 1.0, g: 1.0, b: 0.0, a: 0.0 },
                    width,
                    height,
                )?;
                adapter_name = adapter;
                let span = (cam_far - cam_near).max(1e-5) as f32;
                let z: Vec<f32> = rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|px| {
                        let q = (u16::from(px[0]) << 8) | u16::from(px[1]);
                        cam_near as f32 + (f32::from(q) / 65535.0) * span
                    })
                    .collect();
                owned_channels.push(("depth.Z".into(), exr_pt, z));
            }
            _ => unreachable!(),
        }
    }

    let exr_channels: Vec<ExrChannel<'_>> = owned_channels
        .iter()
        .map(|(name, pt, data)| ExrChannel {
            name: name.clone(),
            pixel_type: *pt,
            data,
        })
        .collect();
    write_scanline_exr(out_path, width, height, &exr_channels)?;
    let bytes = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    let ch_names: Vec<&str> = owned_channels.iter().map(|(n, _, _)| n.as_str()).collect();
    let ms = (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;

    serde_json::to_string(&serde_json::json!({
        "type": "render_passes_exr",
        "path": out_path,
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "passes": emitted_passes,
        "channels": ch_names,
        "bytes": bytes,
        "cryptomatte_manifest": cryptomatte_manifest,
        "ms": ms,
        "backend": "wgpu",
        "adapter": adapter_name,
    }))
    .map_err(|e| e.to_string())
}

/// Transparent-background RGBA sticker PNG tightly cropped around foreground pixels + `padding_px`.
pub fn render_alpha_sticker(
    parts: &[Part],
    lookdev: &Lookdev,
    path: &str,
    width: u32,
    height: u32,
    padding_px: u32,
    autocrop: bool,
) -> Result<String, String> {
    let mut ld = lookdev.clone();
    ld.backdrop_mode = "transparent".to_string();
    let (rgb, mask_a, fg_count, ms, adapter) =
        render_realtime_rgba_inner(parts, &ld, width, height, "{}")?;

    let (x0, y0, x1, y1) = if autocrop && fg_count > 0 {
        let mut min_x = width;
        let mut min_y = height;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        for y in 0..height {
            let row = (y * width) as usize;
            for x in 0..width {
                if mask_a[row + x as usize] > 0 {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
        }
        (
            min_x.saturating_sub(padding_px),
            min_y.saturating_sub(padding_px),
            (max_x + 1 + padding_px).min(width),
            (max_y + 1 + padding_px).min(height),
        )
    } else {
        (0, 0, width, height)
    };

    let out_w = (x1 - x0).max(1);
    let out_h = (y1 - y0).max(1);
    let mut rgba = Vec::with_capacity((out_w * out_h * 4) as usize);
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = (y * width + x) as usize;
            let p = idx * 3;
            rgba.push(rgb[p]);
            rgba.push(rgb[p + 1]);
            rgba.push(rgb[p + 2]);
            rgba.push(mask_a[idx]);
        }
    }
    write_rgba8_png(path, &rgba, out_w, out_h)?;

    let total_px = (u64::from(out_w) * u64::from(out_h)).max(1) as f64;
    let coverage = (100.0 * fg_count as f64 / total_px * 1000.0).round() / 1000.0;
    serde_json::to_string(&serde_json::json!({
        "type": "alpha_sticker",
        "path": path,
        "width": out_w,
        "height": out_h,
        "orig_width": width,
        "orig_height": height,
        "crop_box": [x0, y0, x1, y1],
        "padding_px": padding_px,
        "autocrop": autocrop,
        "is_blank": fg_count == 0,
        "alpha_coverage_pct": coverage,
        "ms": ms,
        "backend": "wgpu",
        "adapter": adapter,
    }))
    .map_err(|e| e.to_string())
}

fn hsv_to_rgb8(h: f64, s: f64, v: f64) -> [u8; 3] {
    let h6 = (h.rem_euclid(1.0)) * 6.0;
    let sector = h6.floor() as i32;
    let f = h6 - f64::from(sector);
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    let (r, g, b) = match sector % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [
        (r * 255.0).round().clamp(1.0, 255.0) as u8,
        (g * 255.0).round().clamp(1.0, 255.0) as u8,
        (b * 255.0).round().clamp(1.0, 255.0) as u8,
    ]
}

fn compute_camera_matrices(
    parts: &[Part],
    lookdev: &Lookdev,
    width: u32,
    height: u32,
) -> (Mat4, Mat4, f64, f64) {
    let (_scene_lo, _scene_hi, scene_center, scene_radius) = scene_bounds(parts);
    let aspect = f64::from(width) / f64::from(height);
    let cam = resolve_camera(&lookdev.camera, parts, aspect);
    let eye = DVec3::from_array(cam.eye);
    let target = DVec3::from_array(cam.target);
    let up = DVec3::from_array(cam.up);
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
    (view, proj * view, cam.near, cam.far)
}

fn build_vision_vertices(
    parts: &[Part],
    include_fx: bool,
    id_colors: Option<&[[u8; 3]]>,
    tangent_mode: bool,
) -> Vec<Vertex> {
    let has_solid = parts.iter().any(|p| p.material.role == PartRole::Solid && p.visibility.render);
    let mut verts = Vec::new();
    for (pi, part) in parts.iter().enumerate() {
        if !part.visibility.render {
            continue;
        }
        if !include_fx && has_solid && part.material.role == PartRole::Fx {
            continue;
        }
        let color = if let Some(palette) = id_colors {
            let c = palette[pi];
            [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
        } else {
            part.material.base_color
        };
        let normals = compute_part_normals(part);
        let has_uv = part.mesh.uvs.len() == part.vert_count() && !part.mesh.uvs.is_empty();
        for (fi, f) in part.mesh.faces.iter().enumerate() {
            let corners = part.corners(f);
            let nrms = normals[fi];
            let face_n = (corners[1] - corners[0])
                .cross(corners[2] - corners[0])
                .normalize_or_zero();
            // Compute geometric tangent from UV gradients if present, else deterministic ortho vector.
            let tang = if tangent_mode {
                let mut t = None;
                if has_uv {
                    let uv0 = part.mesh.uvs[f[0] as usize];
                    let uv1 = part.mesh.uvs[f[1] as usize];
                    let uv2 = part.mesh.uvs[f[2] as usize];
                    let du1 = uv1[0] - uv0[0];
                    let dv1 = uv1[1] - uv0[1];
                    let du2 = uv2[0] - uv0[0];
                    let dv2 = uv2[1] - uv0[1];
                    let det = du1 * dv2 - du2 * dv1;
                    if det.abs() > 1e-6 {
                        let e1 = corners[1] - corners[0];
                        let e2 = corners[2] - corners[0];
                        let inv = 1.0 / f64::from(det);
                        t = (e1 * f64::from(dv2) - e2 * f64::from(dv1))
                            .mul_element_wise_or(inv)
                            .try_normalize();
                    }
                }
                t.unwrap_or_else(|| {
                    let ref_up = if face_n.z.abs() > 0.9 { DVec3::X } else { DVec3::Z };
                    ref_up.cross(face_n).normalize_or_zero()
                })
                .as_vec3()
            } else {
                Vec3::X
            };
            let fn_f = face_n.as_vec3();

            for k in 0..3 {
                let (uv, ao_wear, vcolor) = if tangent_mode {
                    // Pack geometric face normal into (uv.x, uv.y, ao_wear.x) and tangent into vcolor.
                    ([fn_f.x, fn_f.y], [fn_f.z, 0.0], tang.to_array())
                } else {
                    ([0.0, 0.0], [1.0, 0.0], color)
                };
                verts.push(Vertex {
                    pos: corners[k].as_vec3().to_array(),
                    is_fg: 1.0,
                    normal: nrms[k].to_array(),
                    mat_idx: pi as u32,
                    uv,
                    ao_wear,
                    vcolor,
                    has_vcolor: 0.0,
                });
            }
        }
    }
    verts
}

trait MulScalar {
    fn mul_element_wise_or(self, s: f64) -> DVec3;
}
impl MulScalar for DVec3 {
    fn mul_element_wise_or(self, s: f64) -> DVec3 {
        self * s
    }
}

#[allow(clippy::too_many_arguments)]
fn run_vision_pass(
    verts: &[Vertex],
    view: Mat4,
    view_proj: Mat4,
    params: [f32; 4],
    clear_color: wgpu::Color,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, usize, f64, String), String> {
    let (rgba, fg_count, ms, adapter) =
        run_vision_pass_rgba(verts, view, view_proj, params, clear_color, width, height)?;
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[0..3]);
    }
    Ok((rgb, fg_count, ms, adapter))
}

#[allow(clippy::too_many_arguments)]
fn run_vision_pass_rgba(
    verts: &[Vertex],
    view: Mat4,
    view_proj: Mat4,
    params: [f32; 4],
    clear_color: wgpu::Color,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, usize, f64, String), String> {
    if width < 16 || height < 16 || width > MAX_DIM || height > MAX_DIM {
        return Err(format!(
            "render dimensions must be between 16 and {MAX_DIM}, got {width}x{height}"
        ));
    }
    let started = Instant::now();
    let ctx = gpu()?.lock().map_err(|_| "wgpu context mutex poisoned".to_string())?;
    let device = &ctx.device;
    let queue = &ctx.queue;

    let vbuf = (!verts.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vision_vbuf"),
            contents: bytemuck::cast_slice(verts),
            usage: wgpu::BufferUsages::VERTEX,
        })
    });
    let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vision_ubuf"),
        contents: bytemuck::bytes_of(&VisionUniform {
            view_proj: view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            params,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vision_bg"),
        layout: &ctx.vision_bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }],
    });
    let color_tex = create_tex(
        device,
        "vision_color",
        width,
        height,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let depth_tex = create_tex(
        device,
        "vision_depth",
        width,
        height,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let color_view = color_tex.create_view(&Default::default());
    let depth_view = depth_tex.create_view(&Default::default());

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("vision_encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vision_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        if let Some(ref vb) = vbuf {
            pass.set_pipeline(&ctx.vision_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.draw(0..verts.len() as u32, 0..1);
        }
    }

    let padded_row = aligned_bytes_per_row(width, 4);
    let read_size = u64::from(padded_row) * u64::from(height);
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("vision_readback"),
        size: read_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &read_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    queue.submit(Some(encoder.finish()));

    let raw = read_buffer(device, &read_buf)?;
    let row_len = (width * 4) as usize;
    let padded_usize = padded_row as usize;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    let mut fg_count: usize = 0;
    for y in 0..height as usize {
        let base = y * padded_usize;
        let row = &raw[base..base + row_len];
        rgba.extend_from_slice(row);
        for x in 0..width as usize {
            if row[x * 4 + 3] >= 128 {
                fg_count += 1;
            }
        }
    }
    let ms = (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
    Ok((rgba, fg_count, ms, ctx.adapter_name.clone()))
}

#[allow(clippy::too_many_arguments)]
pub fn render_depth_map(
    parts: &[Part],
    lookdev: &Lookdev,
    path: &str,
    width: u32,
    height: u32,
    near: Option<f64>,
    far: Option<f64>,
    invert: bool,
    bit_depth: u8,
) -> Result<String, String> {
    if bit_depth != 8 && bit_depth != 16 {
        return Err(format!("depth bit_depth must be 8 or 16, got {bit_depth}"));
    }
    let (view, view_proj, cam_near, cam_far) = compute_camera_matrices(parts, lookdev, width, height);
    let verts = build_vision_vertices(parts, false, None, false);

    let (mut min_d, mut max_d) = (f32::INFINITY, f32::NEG_INFINITY);
    for v in &verts {
        let vp = view * glam::Vec4::new(v.pos[0], v.pos[1], v.pos[2], 1.0);
        let d = -vp.z;
        if d > 0.0 && d.is_finite() {
            min_d = min_d.min(d);
            max_d = max_d.max(d);
        }
    }
    let (near_d, far_d) = match (near, far) {
        (Some(n), Some(f)) => {
            if !(n.is_finite() && f.is_finite() && n >= 0.0 && f > n) {
                return Err(format!("depth near/far must satisfy 0 <= near < far, got {n}/{f}"));
            }
            (n as f32, f as f32)
        }
        (Some(n), None) => {
            if !(n.is_finite() && n >= 0.0) {
                return Err(format!("depth near must be finite and >= 0, got {n:?}"));
            }
            let f = if max_d.is_finite() && max_d as f64 > n {
                max_d as f64 * 1.02
            } else {
                cam_far.max(n + 1.0)
            };
            (n as f32, f as f32)
        }
        (None, Some(f)) => {
            if !(f.is_finite() && f > 0.0) {
                return Err(format!("depth far must be finite and > 0, got {f:?}"));
            }
            let n = if min_d.is_finite() && (min_d as f64) < f {
                min_d as f64 * 0.98
            } else {
                cam_near.min(f * 0.5).max(1e-5)
            };
            (n as f32, f as f32)
        }
        (None, None) => {
            if min_d.is_finite() && max_d.is_finite() {
                let span = (max_d - min_d).max(1e-4);
                ((min_d - span * 0.02).max(1e-5), max_d + span * 0.02)
            } else {
                (cam_near as f32, cam_far as f32)
            }
        }
    };

    let clear = if invert {
        wgpu::Color::TRANSPARENT
    } else if bit_depth == 16 {
        wgpu::Color { r: 1.0, g: 1.0, b: 0.0, a: 0.0 }
    } else {
        wgpu::Color { r: 1.0, g: 1.0, b: 1.0, a: 0.0 }
    };
    let mode_f = if bit_depth == 16 { 5.0 } else { 0.0 };
    let (rgb, fg_count, ms, adapter) = run_vision_pass(
        &verts,
        view,
        view_proj,
        [near_d, far_d, if invert { 1.0 } else { 0.0 }, mode_f],
        clear,
        width,
        height,
    )?;

    if bit_depth == 16 {
        let mut l16 = Vec::with_capacity((width * height) as usize);
        for px in rgb.as_chunks::<3>().0 {
            let hi = u16::from(px[0]);
            let lo = u16::from(px[1]);
            l16.push((hi << 8) | lo);
        }
        write_l16_png(path, &l16, width, height)?;
    } else {
        write_rgb8_png(path, &rgb, width, height)?;
    }

    let total_px = (u64::from(width) * u64::from(height)).max(1) as f64;
    let coverage = (100.0 * fg_count as f64 / total_px * 1000.0).round() / 1000.0;
    serde_json::to_string(&serde_json::json!({
        "type": "depth_map",
        "mode": "vision",
        "path": path,
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "near": (near_d as f64 * 1e6).round() / 1e6,
        "far": (far_d as f64 * 1e6).round() / 1e6,
        "invert": invert,
        "is_blank": fg_count == 0,
        "alpha_coverage_pct": coverage,
        "ms": ms,
        "backend": "wgpu",
        "adapter": adapter,
    }))
    .map_err(|e| e.to_string())
}

pub fn render_normal_map(
    parts: &[Part],
    lookdev: &Lookdev,
    path: &str,
    width: u32,
    height: u32,
    space: &str,
) -> Result<String, String> {
    let (mode_f, tangent) = match space {
        "camera" => (1.0, false),
        "world" => (2.0, false),
        "tangent" => (4.0, true),
        other => {
            return Err(format!(
                "normal map space must be 'camera', 'world', or 'tangent', got '{other}'"
            ))
        }
    };
    let (view, view_proj, _, _) = compute_camera_matrices(parts, lookdev, width, height);
    let verts = build_vision_vertices(parts, false, None, tangent);
    let clear = if tangent {
        wgpu::Color { r: 0.5, g: 0.5, b: 1.0, a: 0.0 }
    } else {
        wgpu::Color::TRANSPARENT
    };
    let (rgb, fg_count, ms, adapter) = run_vision_pass(
        &verts,
        view,
        view_proj,
        [0.0, 1.0, 0.0, mode_f],
        clear,
        width,
        height,
    )?;
    write_rgb8_png(path, &rgb, width, height)?;

    let total_px = (u64::from(width) * u64::from(height)).max(1) as f64;
    let coverage = (100.0 * fg_count as f64 / total_px * 1000.0).round() / 1000.0;
    serde_json::to_string(&serde_json::json!({
        "type": "normal_map",
        "mode": "vision",
        "space": space,
        "path": path,
        "width": width,
        "height": height,
        "is_blank": fg_count == 0,
        "alpha_coverage_pct": coverage,
        "ms": ms,
        "backend": "wgpu",
        "adapter": adapter,
    }))
    .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
pub fn render_wireframe_pass(
    parts: &[Part],
    lookdev: &Lookdev,
    path: &str,
    width: u32,
    height: u32,
    line_color: [f32; 3],
    line_width: f32,
    shaded: bool,
) -> Result<String, String> {
    if width < 16 || height < 16 || width > MAX_DIM || height > MAX_DIM {
        return Err(format!(
            "render dimensions must be between 16 and {MAX_DIM}, got {width}x{height}"
        ));
    }
    if !(line_width.is_finite() && (0.2..=20.0).contains(&line_width)) {
        return Err(format!("line_width must be in 0.2..=20.0, got {line_width:?}"));
    }
    let started = Instant::now();
    let (_, view_proj, _, _) = compute_camera_matrices(parts, lookdev, width, height);
    let verts = build_vision_vertices(parts, false, None, false);

    let ctx = gpu()?.lock().map_err(|_| "wgpu context mutex poisoned".to_string())?;
    let device = &ctx.device;
    let queue = &ctx.queue;

    let vbuf = (!verts.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wire_vbuf"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        })
    });
    let bg_rgb = lookdev.background_color;
    let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("wire_ubuf"),
        contents: bytemuck::bytes_of(&WireUniform {
            view_proj: view_proj.to_cols_array_2d(),
            line_color: [line_color[0], line_color[1], line_color[2], line_width],
            params: [if shaded { 1.0 } else { 0.0 }, bg_rgb[0], bg_rgb[1], bg_rgb[2]],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wire_bg"),
        layout: &ctx.wire_bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }],
    });
    let color_tex = create_tex(
        device,
        "wire_color",
        width,
        height,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let depth_tex = create_tex(
        device,
        "wire_depth",
        width,
        height,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let color_view = color_tex.create_view(&Default::default());
    let depth_view = depth_tex.create_view(&Default::default());
    let clear = wgpu::Color {
        r: f64::from(bg_rgb[0]),
        g: f64::from(bg_rgb[1]),
        b: f64::from(bg_rgb[2]),
        a: 0.0,
    };

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wire_encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("wire_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        if let Some(ref vb) = vbuf {
            pass.set_pipeline(&ctx.wire_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.draw(0..verts.len() as u32, 0..1);
        }
    }

    let padded_row = aligned_bytes_per_row(width, 4);
    let read_size = u64::from(padded_row) * u64::from(height);
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wire_readback"),
        size: read_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &read_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    queue.submit(Some(encoder.finish()));
    let raw = read_buffer(device, &read_buf)?;
    let row_len = (width * 4) as usize;
    let padded_usize = padded_row as usize;
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    let mut fg_count: usize = 0;
    for y in 0..height as usize {
        let base = y * padded_usize;
        let row = &raw[base..base + row_len];
        for x in 0..width as usize {
            let p = x * 4;
            rgb.extend_from_slice(&row[p..p + 3]);
            if row[p + 3] >= 128 {
                fg_count += 1;
            }
        }
    }
    write_rgb8_png(path, &rgb, width, height)?;

    let ms = (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
    let total_px = (u64::from(width) * u64::from(height)).max(1) as f64;
    let coverage = (100.0 * fg_count as f64 / total_px * 1000.0).round() / 1000.0;
    serde_json::to_string(&serde_json::json!({
        "type": "wireframe_pass",
        "mode": "vision",
        "path": path,
        "width": width,
        "height": height,
        "line_color": line_color,
        "line_width": line_width,
        "shaded": shaded,
        "is_blank": fg_count == 0,
        "alpha_coverage_pct": coverage,
        "ms": ms,
        "backend": "wgpu",
        "adapter": ctx.adapter_name,
    }))
    .map_err(|e| e.to_string())
}

pub fn render_id_mask(
    parts: &[Part],
    lookdev: &Lookdev,
    path: &str,
    width: u32,
    height: u32,
) -> Result<String, String> {
    let (view, view_proj, _, _) = compute_camera_matrices(parts, lookdev, width, height);
    let mut palette = Vec::with_capacity(parts.len());
    let mut used = std::collections::HashSet::new();
    let mut legend = serde_json::Map::new();
    const GOLDEN: f64 = 0.618_033_988_749_895;

    let has_solid = parts.iter().any(|p| p.visibility.render && p.material.role == PartRole::Solid);
    for (i, part) in parts.iter().enumerate() {
        let mut h = (i as f64 * GOLDEN).rem_euclid(1.0);
        let mut s = 0.78 - 0.14 * ((i / 12) % 3) as f64;
        let v = 0.92 - 0.12 * ((i / 36) % 3) as f64;
        let mut rgb = hsv_to_rgb8(h, s, v);
        let mut probes = 0u32;
        while !used.insert(rgb) {
            probes += 1;
            if probes <= 64 {
                h = (h + 0.037).rem_euclid(1.0);
                s = (s * 0.95).max(0.35);
                rgb = hsv_to_rgb8(h, s, v);
            } else {
                let id = ((i as u32).wrapping_add(probes).wrapping_mul(2_654_435_761)) & 0x00ff_ffff;
                let nz = if id == 0 { 1 } else { id };
                rgb = [((nz >> 16) & 0xff) as u8, ((nz >> 8) & 0xff) as u8, (nz & 0xff) as u8];
            }
        }
        palette.push(rgb);
        if part.visibility.render && (!has_solid || part.material.role == PartRole::Solid) {
            legend.insert(
                part.name.clone(),
                serde_json::Value::String(format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])),
            );
        }
    }

    let verts = build_vision_vertices(parts, false, Some(&palette), false);
    let (rgb, fg_count, ms, adapter) = run_vision_pass(
        &verts,
        view,
        view_proj,
        [0.0, 1.0, 0.0, 3.0],
        wgpu::Color::TRANSPARENT,
        width,
        height,
    )?;
    write_rgb8_png(path, &rgb, width, height)?;

    let total_px = (u64::from(width) * u64::from(height)).max(1) as f64;
    let coverage = (100.0 * fg_count as f64 / total_px * 1000.0).round() / 1000.0;
    serde_json::to_string(&serde_json::json!({
        "type": "id_mask",
        "mode": "vision",
        "path": path,
        "width": width,
        "height": height,
        "legend": legend,
        "is_blank": fg_count == 0,
        "alpha_coverage_pct": coverage,
        "ms": ms,
        "backend": "wgpu",
        "adapter": adapter,
    }))
    .map_err(|e| e.to_string())
}

pub fn render_clay_pass(
    parts: &[Part],
    lookdev: &Lookdev,
    path: &str,
    width: u32,
    height: u32,
) -> Result<String, String> {
    let clay_mat = crate::lookdev::Material::from_preset("matte_clay")?;
    let clay_parts: Vec<Part> = parts
        .iter()
        .cloned()
        .map(|mut p| {
            if p.material.role == PartRole::Solid {
                p.material = clay_mat.clone();
                p.material_slots.clear();
                p.mesh_mut().vertex_colors.clear();
            }
            p
        })
        .collect();
    let (rgb, fg_count, ms, adapter) =
        render_realtime_inner(&clay_parts, lookdev, width, height, "{}")?;
    write_rgb8_png(path, &rgb, width, height)?;
    let total_px = (u64::from(width) * u64::from(height)).max(1) as f64;
    let coverage = (100.0 * fg_count as f64 / total_px * 1000.0).round() / 1000.0;
    serde_json::to_string(&serde_json::json!({
        "type": "clay_pass",
        "mode": "vision",
        "path": path,
        "width": width,
        "height": height,
        "is_blank": fg_count == 0,
        "alpha_coverage_pct": coverage,
        "ms": ms,
        "backend": "wgpu",
        "adapter": adapter,
    }))
    .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
pub fn render_contact_sheet(
    parts: &[Part],
    lookdev: &Lookdev,
    path: &str,
    cols: u32,
    rows: u32,
    tile_w: u32,
    tile_h: u32,
    elevation_deg: f64,
) -> Result<String, String> {
    if !(1..=16).contains(&cols) || !(1..=16).contains(&rows) {
        return Err(format!("contact sheet cols/rows must be 1..=16, got {cols}x{rows}"));
    }
    if !(16..=1024).contains(&tile_w) || !(16..=1024).contains(&tile_h) {
        return Err(format!("contact sheet tile size must be 16..=1024, got {tile_w}x{tile_h}"));
    }
    if !(elevation_deg.is_finite() && (-89.0..=89.0).contains(&elevation_deg)) {
        return Err(format!("elevation_deg must be in -89..=89, got {elevation_deg:?}"));
    }
    let sheet_w = cols.saturating_mul(tile_w);
    let sheet_h = rows.saturating_mul(tile_h);
    if sheet_w > 8192 || sheet_h > 8192 {
        return Err(format!("contact sheet dimensions {sheet_w}x{sheet_h} exceed 8192 limit"));
    }

    let started = Instant::now();
    let total_views = (cols * rows) as usize;
    let aspect = f64::from(tile_w) / f64::from(tile_h);
    let base_cam = resolve_camera(&lookdev.camera, parts, aspect);
    let target = DVec3::from_array(base_cam.target);
    let dist = (DVec3::from_array(base_cam.eye) - target).length().max(1e-3);
    let el = elevation_deg.to_radians();

    let mut canvas = vec![24u8; (sheet_w * sheet_h * 3) as usize];
    let mut total_fg: usize = 0;
    let mut adapter_name = String::new();

    for k in 0..total_views {
        let az = std::f64::consts::TAU * k as f64 / total_views as f64;
        let eye = target + DVec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()) * dist;
        let mut view_ld = lookdev.clone();
        view_ld.camera.position = Some(eye.to_array());
        view_ld.camera.target = Some(target.to_array());
        view_ld.camera.shake_offset = [0.0, 0.0, 0.0];
        view_ld.camera.shake_rot_deg = [0.0, 0.0, 0.0];
        let (tile_rgb, fg, _, adapter) =
            render_realtime_inner(parts, &view_ld, tile_w, tile_h, "{}")?;
        total_fg += fg;
        adapter_name = adapter;

        let col = (k as u32) % cols;
        let row = (k as u32) / cols;
        let ox = (col * tile_w) as usize;
        let oy = (row * tile_h) as usize;
        let sw = sheet_w as usize;
        let tw = tile_w as usize;
        for y in 0..tile_h as usize {
            let src = y * tw * 3;
            let dst = ((oy + y) * sw + ox) * 3;
            canvas[dst..dst + tw * 3].copy_from_slice(&tile_rgb[src..src + tw * 3]);
        }
    }

    let divider = [42u8, 46, 56];
    let sw = sheet_w as usize;
    for c in 1..cols {
        let x = (c * tile_w) as usize;
        for y in 0..sheet_h as usize {
            let p = (y * sw + x) * 3;
            canvas[p..p + 3].copy_from_slice(&divider);
        }
    }
    for r in 1..rows {
        let y = (r * tile_h) as usize;
        for x in 0..sw {
            let p = (y * sw + x) * 3;
            canvas[p..p + 3].copy_from_slice(&divider);
        }
    }

    write_rgb8_png(path, &canvas, sheet_w, sheet_h)?;
    let ms = (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
    let total_px = (u64::from(sheet_w) * u64::from(sheet_h)).max(1) as f64;
    let coverage = (100.0 * total_fg as f64 / total_px * 1000.0).round() / 1000.0;
    serde_json::to_string(&serde_json::json!({
        "type": "contact_sheet",
        "mode": "vision",
        "path": path,
        "cols": cols,
        "rows": rows,
        "tile_width": tile_w,
        "tile_height": tile_h,
        "width": sheet_w,
        "height": sheet_h,
        "views": total_views,
        "elevation_deg": elevation_deg,
        "is_blank": total_fg == 0,
        "alpha_coverage_pct": coverage,
        "ms": ms,
        "backend": "wgpu",
        "adapter": adapter_name,
    }))
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lookdev::Material;
    use crate::mesh::{cuboid, cylinder};

    #[test]
    fn row_alignment_matches_wgpu_256() {
        assert_eq!(aligned_bytes_per_row(1, 4), 256);
        assert_eq!(aligned_bytes_per_row(64, 4), 256);
        assert_eq!(aligned_bytes_per_row(65, 4), 512);
        assert_eq!(aligned_bytes_per_row(320, 4), 1280);
        assert_eq!(aligned_bytes_per_row(1920, 4), 7680);
        assert_eq!(aligned_bytes_per_row(1920, 4) % 256, 0);
    }

    #[test]
    fn crease_split_normals_sharp_box_smooth_cylinder() {
        let b = cuboid("b".into(), 1.0, 1.0, 1.0);
        let bn = compute_split_normals(&b, CREASE_ANGLE_DEG);
        for tri in &bn {
            assert!(tri[0].dot(tri[1]) > 0.9999);
            assert!(tri[1].dot(tri[2]) > 0.9999);
            assert!(tri[0].x.abs() > 0.99 || tri[0].y.abs() > 0.99 || tri[0].z.abs() > 0.99);
        }
        let c = cylinder("c".into(), 1.0, 2.0, 32);
        let cn = compute_split_normals(&c, CREASE_ANGLE_DEG);
        let side_tri = cn[0];
        assert!(side_tri[0].dot(side_tri[1]) < 0.999);
        assert!(side_tri[0].dot(side_tri[1]) > 0.95);
        assert!(cn[2][0].z.abs() > 0.999);
    }

    #[test]
    fn build_vertices_separates_fx_and_ground() {
        let mut solid = cuboid("s".into(), 1.0, 1.0, 1.0);
        solid.material = Material::from_preset("matte_obsidian").unwrap();
        let mut glass = cuboid("g".into(), 0.5, 0.5, 0.5);
        glass.material = Material::from_preset("glass").unwrap();
        let ground = resolve_ground(
            &crate::lookdev::Ground { enabled: true, ..Default::default() },
            &[solid.clone()],
        );
        let (opaque, fx) =
            build_vertices(&[solid, glass], &ground, DVec3::ZERO, DVec3::new(0.0, -5.0, 2.0));
        assert_eq!(opaque.len(), 42);
        assert_eq!(fx.len(), 36);
        assert_eq!(opaque[0].is_fg, 1.0);
        assert_eq!(opaque[41].is_fg, 0.0);
    }

    #[test]
    fn radiance_hdr_parser_flat_and_rle() {
        // Minimal 2x1 flat HDR
        let mut flat = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n".to_vec();
        flat.extend_from_slice(&[128, 0, 0, 128, 0, 128, 0, 128]);
        let (w, h, data) = parse_radiance_hdr(&flat).unwrap();
        assert_eq!((w, h), (2, 1));
        assert_eq!(data.len(), 8);
        assert!(data[0] > 0 && data[1] == 0 && data[5] > 0);

        // Minimal 8x1 RLE HDR
        let mut rle = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n".to_vec();
        rle.extend_from_slice(&[2, 2, 0, 8]);
        rle.extend_from_slice(&[136, 128, 136, 64, 136, 32, 136, 128]);
        let (rw, rh, rdata) = parse_radiance_hdr(&rle).unwrap();
        assert_eq!((rw, rh), (8, 1));
        assert_eq!(rdata.len(), 32);
        assert!(rdata[0] > rdata[1] && rdata[1] > rdata[2]);
        assert!(parse_radiance_hdr(b"not an hdr").is_err());
    }

    #[test]
    fn vertex_and_gpu_structs_are_aligned() {
        assert_eq!(std::mem::size_of::<Vertex>(), 64);
        assert_eq!(std::mem::size_of::<GpuMaterial>(), 288);
        assert_eq!(std::mem::size_of::<SceneUniform>(), 1040);
        assert_eq!(std::mem::size_of::<ToneParams>(), 80);
    }

    #[test]
    fn vision_passes_depth16_tangent_normal_wireframe_and_alpha_sticker() {
        let dir = std::env::temp_dir().join(format!("nullmesh_vis_p6_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let box_p = cuboid("hero".into(), 1.2, 1.0, 0.8);
        let mut ld = Lookdev::default();
        ld.apply_light_preset("dramatic_rim", None, None).unwrap();

        let p_d16 = dir.join("d16.png");
        let meta_d16: serde_json::Value = serde_json::from_str(
            &render_depth_map(std::slice::from_ref(&box_p), &ld, p_d16.to_str().unwrap(), 96, 64, None, None, true, 16)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(meta_d16["bit_depth"], 16);
        let img_d16 = image::ImageReader::open(&p_d16).unwrap().decode().unwrap();
        assert!(matches!(img_d16, image::DynamicImage::ImageLuma16(_)));

        let p_tan = dir.join("tan.png");
        let meta_tan: serde_json::Value = serde_json::from_str(
            &render_normal_map(std::slice::from_ref(&box_p), &ld, p_tan.to_str().unwrap(), 96, 64, "tangent")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(meta_tan["space"], "tangent");
        assert_eq!(meta_tan["is_blank"], false);

        let p_wf = dir.join("wf.png");
        let meta_wf: serde_json::Value = serde_json::from_str(
            &render_wireframe_pass(std::slice::from_ref(&box_p), &ld, p_wf.to_str().unwrap(), 96, 64, [0.05, 0.95, 1.0], 1.5, true)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(meta_wf["type"], "wireframe_pass");
        assert_eq!(meta_wf["is_blank"], false);

        let p_stk = dir.join("sticker.png");
        let meta_stk: serde_json::Value = serde_json::from_str(
            &render_alpha_sticker(&[box_p], &ld, p_stk.to_str().unwrap(), 128, 96, 6, true).unwrap(),
        )
        .unwrap();
        assert_eq!(meta_stk["type"], "alpha_sticker");
        assert_eq!(meta_stk["is_blank"], false);
        assert!(meta_stk["width"].as_u64().unwrap() < 128 || meta_stk["height"].as_u64().unwrap() < 96);
        let img_stk = image::ImageReader::open(&p_stk).unwrap().decode().unwrap();
        assert!(matches!(img_stk, image::DynamicImage::ImageRgba8(_)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let sum: u64 = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u64).sum();
        sum as f64 / a.len().max(1) as f64
    }

    #[test]
    fn p6v_material_overrides_and_overlay_colors_change_rendered_pixels() {
        let mut ld = Lookdev::default();
        ld.apply_light_preset("dramatic_rim", None, None).unwrap();
        ld.camera.position = Some([2.4, -2.8, 1.8]);
        ld.camera.target = Some([0.0, 0.0, 0.0]);
        let sphere = crate::csg::sphere("s".into(), 1.0, 24).unwrap();

        let render_mat = |json: serde_json::Value| -> Vec<u8> {
            let mut p = sphere.clone();
            p.material.apply_ext_json(json.as_object().unwrap()).unwrap();
            render_realtime_rgb24(&[p], &ld, 64, 48, "{}").unwrap().0
        };

        // Chrome roughness override must change pixels (no forced clamp to 0.06).
        let ch_sharp = render_mat(serde_json::json!({"shader_mode": "chrome", "metallic": 1.0, "roughness": 0.05}));
        let ch_rough = render_mat(serde_json::json!({"shader_mode": "chrome", "metallic": 1.0, "roughness": 0.85}));
        assert!(mean_abs_diff(&ch_sharp, &ch_rough) > 2.0, "chrome roughness override ineffective");

        // Carbon fiber roughness override must change pixels.
        let cf_gloss = render_mat(serde_json::json!({"shader_mode": "carbon_fiber", "roughness": 0.1, "clearcoat": 0.0}));
        let cf_matte = render_mat(serde_json::json!({"shader_mode": "carbon_fiber", "roughness": 0.9, "clearcoat": 0.0}));
        assert!(mean_abs_diff(&cf_gloss, &cf_matte) > 1.0, "carbon_fiber roughness override ineffective");

        // Dedicated rust_color and outline_color slots must change pixels.
        let rust_a = render_mat(serde_json::json!({"rust": 0.9, "rust_color": [0.9, 0.05, 0.05]}));
        let rust_b = render_mat(serde_json::json!({"rust": 0.9, "rust_color": [0.05, 0.9, 0.05]}));
        assert!(mean_abs_diff(&rust_a, &rust_b) > 2.0, "rust_color override ineffective");

        let toon_r = render_mat(serde_json::json!({"shader_mode": "toon", "outline_color": [1.0, 0.0, 0.0], "shader_params": [2.0, 0.0, 0.0, 0.0]}));
        let toon_b = render_mat(serde_json::json!({"shader_mode": "toon", "outline_color": [0.0, 0.0, 1.0], "shader_params": [2.0, 0.0, 0.0, 0.0]}));
        assert!(mean_abs_diff(&toon_r, &toon_b) > 0.3, "toon outline_color override ineffective");
    }

    #[test]
    fn p7_textures_triplanar_blend_slots_visibility_cm_and_exr_passes() {
        let dir = std::env::temp_dir().join(format!("nullmesh_p7_gpu_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // Generate 16x16 checkerboard RGBA PNG + normal PNG.
        let checker_path = dir.join("checker.png");
        let nrm_path = dir.join("bump.png");
        let mut chk = image::RgbaImage::new(16, 16);
        let mut nrm = image::RgbImage::new(16, 16);
        for y in 0..16 {
            for x in 0..16 {
                let on = ((x / 4) + (y / 4)) % 2 == 0;
                chk.put_pixel(x, y, if on { image::Rgba([240, 40, 40, 255]) } else { image::Rgba([40, 220, 240, 255]) });
                nrm.put_pixel(x, y, if on { image::Rgb([200, 128, 220]) } else { image::Rgb([56, 128, 220]) });
            }
        }
        chk.save(&checker_path).unwrap();
        nrm.save(&nrm_path).unwrap();

        let mut ld = Lookdev::default();
        ld.apply_light_preset("three_point", None, None).unwrap();
        ld.camera.position = Some([2.6, -3.0, 1.8]);
        ld.camera.target = Some([0.0, 0.0, 0.0]);

        let mut base = cuboid("hero".into(), 2.0, 2.0, 2.0);
        crate::mesh::auto_uv_unwrap(&mut base, "box", 1.0).unwrap();
        let flat_rgb = render_realtime_rgb24(&[base.clone()], &ld, 64, 48, "{}").unwrap().0;

        let mut tex_part = base.clone();
        tex_part.material.apply_ext_json(serde_json::json!({
            "albedo_tex_path": checker_path.to_str().unwrap(),
            "normal_tex_path": nrm_path.to_str().unwrap(),
            "normal_strength": 1.5,
        }).as_object().unwrap()).unwrap();
        let tex_rgb = render_realtime_rgb24(&[tex_part.clone()], &ld, 64, 48, "{}").unwrap().0;
        assert!(mean_abs_diff(&flat_rgb, &tex_rgb) > 8.0, "texture sampling must alter pixels");

        // Triplanar mapping enabled without UVs.
        let mut tri_part = cuboid("tri".into(), 2.0, 2.0, 2.0);
        tri_part.material.apply_ext_json(serde_json::json!({
            "albedo_tex_path": checker_path.to_str().unwrap(),
            "triplanar_enabled": true,
            "triplanar_scale": 1.5,
        }).as_object().unwrap()).unwrap();
        let tri_rgb = render_realtime_rgb24(&[tri_part], &ld, 64, 48, "{}").unwrap().0;
        assert!(mean_abs_diff(&flat_rgb, &tri_rgb) > 6.0, "triplanar mapping must alter pixels");

        // Height-based material blend (red bottom -> blue top).
        let mut blend_p = cuboid("bl".into(), 2.0, 2.0, 2.0);
        blend_p.material.apply_ext_json(serde_json::json!({
            "base_color": [0.95, 0.08, 0.08],
            "blend_mode": "height",
            "blend_params": [0.0, 0.25, 1.0, 1.0],
            "blend_material": {"base_color": [0.08, 0.12, 0.95]},
        }).as_object().unwrap()).unwrap();
        let blend_rgb = render_realtime_rgb24(&[blend_p], &ld, 64, 48, "{}").unwrap().0;
        assert!(mean_abs_diff(&flat_rgb, &blend_rgb) > 5.0);

        // Visibility flags & holdout cutout.
        let mut hidden = base.clone();
        hidden.visibility.render = false;
        let (_, _, hid_fg, _, _) = render_realtime_rgba_inner(&[hidden], &ld, 64, 48, "{}").unwrap();
        assert_eq!(hid_fg, 0, "visibility.render=false must omit part pixels");

        let mut ho = base.clone();
        ho.holdout = true;
        let (_, ho_mask, ho_fg, _, _) = render_realtime_rgba_inner(&[ho], &ld, 64, 48, "{}").unwrap();
        assert_eq!(ho_fg, 0, "holdout must leave alpha mask 0");
        assert!(ho_mask.iter().all(|&a| a == 0));

        // Color management view transforms & sky_strength.
        let mut ld_agx = ld.clone();
        ld_agx.view_transform = "AgX".into();
        ld_agx.color_look = "Punchy".into();
        let agx_rgb = render_realtime_rgb24(&[base.clone()], &ld_agx, 64, 48, "{}").unwrap().0;
        assert!(mean_abs_diff(&flat_rgb, &agx_rgb) > 1.5, "AgX + Punchy must differ from Filmic");

        let mut ld_sky = ld.clone();
        ld_sky.sky_strength = 3.0;
        let sky_rgb = render_realtime_rgb24(&[base.clone()], &ld_sky, 64, 48, "{}").unwrap().0;
        assert!(mean_abs_diff(&flat_rgb, &sky_rgb) > 4.0, "sky_strength must affect render");

        // Multi-pass OpenEXR output with Cryptomatte FNV-1a manifest.
        let exr_path = dir.join("passes.exr");
        let passes = vec![
            "beauty".to_string(),
            "diffuse".to_string(),
            "glossy".to_string(),
            "mist".to_string(),
            "cryptomatte".to_string(),
        ];
        let exr_meta: serde_json::Value = serde_json::from_str(
            &render_passes_exr(&[base.clone()], &ld, exr_path.to_str().unwrap(), 64, 48, &passes, "{}").unwrap(),
        )
        .unwrap();
        assert_eq!(exr_meta["type"], "render_passes_exr");
        assert!(exr_meta["cryptomatte_manifest"]["hero"].is_string());
        let exr_bytes = std::fs::read(&exr_path).unwrap();
        assert_eq!(&exr_bytes[0..4], &20000630u32.to_le_bytes());
        assert!(exr_bytes.len() > 64 * 48 * 4 * 10);

        // Verify bit_depth=16 writes Half (2 B/sample) for non-cryptomatte passes and rejects invalid opts.
        let half_path = dir.join("passes_half.exr");
        let half_meta: serde_json::Value = serde_json::from_str(
            &render_passes_exr(
                &[base.clone()],
                &ld,
                half_path.to_str().unwrap(),
                64,
                48,
                &["diffuse".to_string()],
                r#"{"format":"exr","bit_depth":16}"#,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(half_meta["bit_depth"], 16);
        let float_path = dir.join("passes_float.exr");
        let float_meta: serde_json::Value = serde_json::from_str(
            &render_passes_exr(
                &[base.clone()],
                &ld,
                float_path.to_str().unwrap(),
                64,
                48,
                &["diffuse".to_string()],
                r#"{"format":"exr","bit_depth":32}"#,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(float_meta["bit_depth"], 32);
        let half_bytes = std::fs::read(&half_path).unwrap();
        let float_bytes = std::fs::read(&float_path).unwrap();
        // 64 * 48 * 3 channels * (4 - 2) bytes = 18432 byte exact payload delta.
        assert_eq!(float_bytes.len() - half_bytes.len(), 64 * 48 * 3 * 2);
        // Verify chlist records pixel_type=1 (Half) for diffuse.R in half_bytes.
        let needle = b"diffuse.R\0";
        let pos = half_bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("diffuse.R channel in EXR header");
        let pt_off = pos + needle.len();
        assert_eq!(
            i32::from_le_bytes(half_bytes[pt_off..pt_off + 4].try_into().unwrap()),
            1
        );
        // Verify invalid bit_depth and non-exr format are rejected.
        assert!(render_passes_exr(
            &[base.clone()],
            &ld,
            half_path.to_str().unwrap(),
            64,
            48,
            &["diffuse".to_string()],
            r#"{"bit_depth":8}"#,
        )
        .is_err());
        assert!(render_passes_exr(
            &[base.clone()],
            &ld,
            half_path.to_str().unwrap(),
            64,
            48,
            &["diffuse".to_string()],
            r#"{"format":"png","bit_depth":16}"#,
        )
        .is_err());
        // Verify cryptomatte stays Float (pixel_type=2) even at bit_depth=16.
        let cm_path = dir.join("passes_cm16.exr");
        let _ = render_passes_exr(
            &[base],
            &ld,
            cm_path.to_str().unwrap(),
            64,
            48,
            &["cryptomatte".to_string()],
            r#"{"format":"exr","bit_depth":16}"#,
        )
        .unwrap();
        let cm_bytes = std::fs::read(&cm_path).unwrap();
        let cm_needle = b"CryptoObject00.R\0";
        let cm_pos = cm_bytes
            .windows(cm_needle.len())
            .position(|w| w == cm_needle)
            .expect("CryptoObject00.R channel in EXR header");
        let cm_pt_off = cm_pos + cm_needle.len();
        assert_eq!(
            i32::from_le_bytes(cm_bytes[cm_pt_off..cm_pt_off + 4].try_into().unwrap()),
            2
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
