//! Headless Rust `wgpu 31` multi-pass PBR renderer (Tier 2 realtime backend).
//! Zero windowing/GUI dependencies; selects hardware GPU first, then CPU (`llvmpipe`).

use crate::lookdev::{
    resolve_camera, resolve_ground, resolve_lights, scene_bounds, LightKind, Lookdev, PartRole,
    ResolvedGround,
};
use crate::mesh::Part;
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufWriter;
use std::sync::{mpsc, Mutex, OnceLock};
use std::time::Instant;
use wgpu::util::DeviceExt;

pub(crate) const CREASE_ANGLE_DEG: f64 = 35.0;
const MAX_LIGHTS: usize = 8;
const MAX_DIM: u32 = 4096;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Vertex {
    pub pos: [f32; 3],
    pub is_fg: f32,
    pub normal: [f32; 3],
    pub roughness: f32,
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub emissive: [f32; 3],
    pub opacity: f32,
}

impl Vertex {
    const ATTRS_FULL: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32,
        2 => Float32x3,
        3 => Float32,
        4 => Float32x3,
        5 => Float32,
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
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ToneParams {
    exposure: f32,
    bloom_strength: f32,
    _pad0: f32,
    _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VisionUniform {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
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

struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    shadow_res: u32,
    linear_sampler: wgpu::Sampler,
    shadow_bgl: wgpu::BindGroupLayout,
    shadow_pipeline: wgpu::RenderPipeline,
    pbr_bgl: wgpu::BindGroupLayout,
    bg_pipeline: wgpu::RenderPipeline,
    pbr_opaque_pipeline: wgpu::RenderPipeline,
    pbr_fx_pipeline: wgpu::RenderPipeline,
    pbr_additive_pipeline: wgpu::RenderPipeline,
    fog_bgl: wgpu::BindGroupLayout,
    fog_pipeline: wgpu::RenderPipeline,
    bloom_bgl: wgpu::BindGroupLayout,
    bloom_bright_pipeline: wgpu::RenderPipeline,
    bloom_blur_pipeline: wgpu::RenderPipeline,
    tone_bgl: wgpu::BindGroupLayout,
    tone_pipeline: wgpu::RenderPipeline,
    vision_bgl: wgpu::BindGroupLayout,
    vision_pipeline: wgpu::RenderPipeline,
}

static GPU_CTX: OnceLock<Result<Mutex<GpuContext>, String>> = OnceLock::new();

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
    let adapter = adapters
        .into_iter()
        .next()
        .ok_or_else(|| "no wgpu adapter found (need Vulkan/Metal/DX12 or llvmpipe)".to_string())?;

    let info = adapter.get_info();
    let is_cpu = info.device_type == wgpu::DeviceType::Cpu;
    let adapter_name = if info.driver_info.is_empty() {
        info.name.clone()
    } else {
        format!("{} ({})", info.name, info.driver_info)
    };
    let shadow_res = if is_cpu { 1024 } else { 2048 };

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("nullmesh_wgpu"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        default_queue: Default::default(),
        memory_hints: wgpu::MemoryHints::default(),
        experimental_features: wgpu::ExperimentalFeatures::default(),
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| format!("failed to create wgpu device on '{adapter_name}': {e}"))?;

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
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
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

    // --- Vision passes pipeline (depth, normal, id_mask) ---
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

    Ok(Mutex::new(GpuContext {
        device,
        queue,
        adapter_name,
        shadow_res,
        linear_sampler,
        shadow_bgl,
        shadow_pipeline,
        pbr_bgl,
        bg_pipeline,
        pbr_opaque_pipeline,
        pbr_fx_pipeline,
        pbr_additive_pipeline,
        fog_bgl,
        fog_pipeline,
        bloom_bgl,
        bloom_bright_pipeline,
        bloom_blur_pipeline,
        tone_bgl,
        tone_pipeline,
        vision_bgl,
        vision_pipeline,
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

/// Computes per-corner crease-angle split normals: sharp edges remain flat while
/// curved surfaces (spheres, cylinders, rounded boxes) shade smoothly.
pub(crate) fn compute_split_normals(part: &Part, crease_deg: f64) -> Vec<[Vec3; 3]> {
    let cos_crease = crease_deg.to_radians().cos();
    let mut face_raw: Vec<DVec3> = Vec::with_capacity(part.faces.len());
    let mut face_unit: Vec<DVec3> = Vec::with_capacity(part.faces.len());
    let mut adj: HashMap<u32, Vec<usize>> = HashMap::new();

    for (fi, f) in part.faces.iter().enumerate() {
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

    part.faces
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

pub(crate) fn build_vertices_ex(
    parts: &[Part],
    ground: &ResolvedGround,
    scene_center: DVec3,
    cam_eye: DVec3,
) -> (Vec<Vertex>, Vec<Vertex>, Vec<Vertex>) {
    let mut opaque = Vec::new();
    let mut fx_alpha_tris: Vec<(f64, [Vertex; 3])> = Vec::new();
    let mut fx_add_tris: Vec<(f64, [Vertex; 3])> = Vec::new();

    for part in parts {
        let mat = &part.material;
        let is_add = mat.additive;
        let is_fx = is_add || mat.role == PartRole::Fx || mat.opacity < 0.999 || mat.transmission > 0.05;
        let emissive = [
            mat.emissive_color[0] * mat.emissive_strength,
            mat.emissive_color[1] * mat.emissive_strength,
            mat.emissive_color[2] * mat.emissive_strength,
        ];
        let normals = compute_split_normals(part, CREASE_ANGLE_DEG);
        for (fi, f) in part.faces.iter().enumerate() {
            let corners = part.corners(f);
            let nrms = normals[fi];
            let tri = [0, 1, 2].map(|k| Vertex {
                pos: corners[k].as_vec3().to_array(),
                is_fg: 1.0,
                normal: nrms[k].to_array(),
                roughness: mat.roughness,
                base_color: mat.base_color,
                metallic: mat.metallic,
                emissive,
                opacity: mat.opacity,
            });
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

    // Back-to-front ordering for translucent/FX triangles.
    fx_alpha_tris.sort_by(|a, b| b.0.total_cmp(&a.0));
    fx_add_tris.sort_by(|a, b| b.0.total_cmp(&a.0));
    let fx_alpha: Vec<Vertex> = fx_alpha_tris.into_iter().flat_map(|(_, t)| t).collect();
    let fx_add: Vec<Vertex> = fx_add_tris.into_iter().flat_map(|(_, t)| t).collect();

    if ground.enabled {
        let half = ground.size * 0.5;
        let (cx, cy, z) = (scene_center.x as f32, scene_center.y as f32, ground.z as f32);
        let h = half as f32;
        let m = &ground.material;
        let em = [
            m.emissive_color[0] * m.emissive_strength,
            m.emissive_color[1] * m.emissive_strength,
            m.emissive_color[2] * m.emissive_strength,
        ];
        let v = |x: f32, y: f32| Vertex {
            pos: [x, y, z],
            is_fg: 0.0,
            normal: [0.0, 0.0, 1.0],
            roughness: m.roughness,
            base_color: m.base_color,
            metallic: m.metallic,
            emissive: em,
            opacity: 1.0,
        };
        let p0 = v(cx - h, cy - h);
        let p1 = v(cx + h, cy - h);
        let p2 = v(cx + h, cy + h);
        let p3 = v(cx - h, cy + h);
        opaque.extend_from_slice(&[p0, p1, p2, p0, p2, p3]);
    }

    (opaque, fx_alpha, fx_add)
}

#[cfg(test)]
pub(crate) fn build_vertices(
    parts: &[Part],
    ground: &ResolvedGround,
    scene_center: DVec3,
    cam_eye: DVec3,
) -> (Vec<Vertex>, Vec<Vertex>) {
    let (opaque, fx_alpha, _) = build_vertices_ex(parts, ground, scene_center, cam_eye);
    (opaque, fx_alpha)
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

fn render_realtime_inner(
    parts: &[Part],
    lookdev: &Lookdev,
    width: u32,
    height: u32,
    opts_json: &str,
) -> Result<(Vec<u8>, usize, f64, String), String> {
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
    let exposure = opts.get("exposure").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let bloom_strength = opts
        .get("bloom_strength")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.35) as f32;

    let started = Instant::now();
    let ctx = gpu()?.lock().map_err(|_| "wgpu context mutex poisoned".to_string())?;
    let device = &ctx.device;
    let queue = &ctx.queue;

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

    // Primary shadow light (first light marked cast_shadows).
    let shadow_light_idx = lights.iter().position(|l| l.cast_shadows);
    let (has_shadow, light_vp) = if let Some(idx) = shadow_light_idx {
        let l = &lights[idx];
        let ldir = DVec3::from_array(l.direction).normalize();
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

    let (opaque_verts, fx_verts, fx_add_verts) =
        build_vertices_ex(parts, &ground, scene_center, eye);
    let opaque_vbuf = (!opaque_verts.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("opaque_vbuf"),
            contents: bytemuck::cast_slice(&opaque_verts),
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

    let mut gpu_lights = [GpuLight::default(); MAX_LIGHTS];
    let light_count = lights.len().min(MAX_LIGHTS);
    for (i, l) in lights.iter().take(light_count).enumerate() {
        let kind_f = match l.kind {
            LightKind::Directional => 0.0,
            LightKind::Point => 1.0,
            LightKind::Spot => 2.0,
            LightKind::Area => 3.0,
        };
        gpu_lights[i] = GpuLight {
            pos_kind: [l.position[0] as f32, l.position[1] as f32, l.position[2] as f32, kind_f],
            dir_size: [l.direction[0] as f32, l.direction[1] as f32, l.direction[2] as f32, l.size],
            color_intensity: [l.color[0], l.color[1], l.color[2], l.intensity],
        };
    }

    let fog_base_z = lookdev.fog.base_height.unwrap_or(scene_lo.z as f32);
    let fog_max_d = lookdev
        .fog
        .max_distance
        .unwrap_or((scene_radius * 28.0).max(d_eye * 3.5) as f32);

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
    };

    let scene_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("scene_ubuf"),
        contents: bytemuck::bytes_of(&scene_u),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let shadow_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shadow_ubuf"),
        contents: bytemuck::bytes_of(&ShadowUniform {
            light_vp: light_vp.to_cols_array_2d(),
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
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bloom_v_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bloom_v_ubuf"),
        contents: bytemuck::bytes_of(&BloomParams {
            direction: [0.0, 1.0],
            inv_size: [1.0 / bw as f32, 1.0 / bh as f32],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let tone_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tone_ubuf"),
        contents: bytemuck::bytes_of(&ToneParams {
            exposure,
            bloom_strength,
            _pad0: 0.0,
            _pad1: 0.0,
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
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let hdr_fogged = create_tex(
        device,
        "hdr_fogged",
        width,
        height,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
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
    let depth_view = depth_tex.create_view(&Default::default());
    let mask_view = mask_tex.create_view(&Default::default());
    let bloom_a_view = bloom_a.create_view(&Default::default());
    let bloom_b_view = bloom_b.create_view(&Default::default());
    let ldr_view = ldr_tex.create_view(&Default::default());

    let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shadow_bg"),
        layout: &ctx.shadow_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: shadow_ubuf.as_entire_binding(),
        }],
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
    let bloom_bright_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bloom_bright_bg"),
        layout: &ctx.bloom_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: bloom_h_ubuf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hdr_fogged_view),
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
                resource: wgpu::BindingResource::TextureView(&hdr_fogged_view),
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
            if let Some(ref vb) = opaque_vbuf {
                pass.set_pipeline(&ctx.shadow_pipeline);
                pass.set_bind_group(0, &shadow_bg, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.draw(0..opaque_verts.len() as u32, 0..1);
            }
        }
    }

    // Pass 2: Studio backdrop + opaque PBR + ground + foreground mask
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("main_pbr_pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_main_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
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

    // Pass 3: Volumetric height + distance fog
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

    // Pass 4: Bloom bright extract + separable H & V Gaussian blur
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

    // Pass 5: ACES Filmic tone-map + bloom composite + sRGB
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

    // 256-byte row-aligned readback buffers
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

    queue.submit(Some(encoder.finish()));

    let ldr_raw = read_buffer(device, &ldr_buf)?;
    let mask_raw = read_buffer(device, &mask_buf)?;

    let row_len = (width * 4) as usize;
    let padded_usize = padded_row as usize;
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    let mut fg_count: usize = 0;

    for y in 0..height as usize {
        let base = y * padded_usize;
        let ldr_row = &ldr_raw[base..base + row_len];
        let mask_row = &mask_raw[base..base + row_len];
        for x in 0..width as usize {
            let p = x * 4;
            rgb.extend_from_slice(&ldr_row[p..p + 3]);
            if mask_row[p + 3] >= 128 {
                fg_count += 1;
            }
        }
    }

    let ms = (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
    Ok((rgb, fg_count, ms, ctx.adapter_name.clone()))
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

pub fn render_realtime(
    parts: &[Part],
    lookdev: &Lookdev,
    path: &str,
    width: u32,
    height: u32,
    opts_json: &str,
) -> Result<String, String> {
    let (rgb, fg_count, ms, adapter) =
        render_realtime_inner(parts, lookdev, width, height, opts_json)?;
    let file = File::create(path).map_err(|e| format!("cannot create '{path}': {e}"))?;
    PngEncoder::new_with_quality(BufWriter::new(file), CompressionType::Fast, FilterType::Up)
        .write_image(&rgb, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| format!("cannot write '{path}': {e}"))?;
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

fn write_rgb8_png(path: &str, rgb: &[u8], width: u32, height: u32) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("cannot create '{path}': {e}"))?;
    PngEncoder::new_with_quality(BufWriter::new(file), CompressionType::Fast, FilterType::Up)
        .write_image(rgb, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| format!("cannot write '{path}': {e}"))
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
) -> Vec<Vertex> {
    let has_solid = parts.iter().any(|p| p.material.role == PartRole::Solid);
    let mut verts = Vec::new();
    for (pi, part) in parts.iter().enumerate() {
        if !include_fx && has_solid && part.material.role == PartRole::Fx {
            continue;
        }
        let color = if let Some(palette) = id_colors {
            let c = palette[pi];
            [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
        } else {
            part.material.base_color
        };
        let normals = compute_split_normals(part, CREASE_ANGLE_DEG);
        for (fi, f) in part.faces.iter().enumerate() {
            let corners = part.corners(f);
            let nrms = normals[fi];
            for k in 0..3 {
                verts.push(Vertex {
                    pos: corners[k].as_vec3().to_array(),
                    is_fg: 1.0,
                    normal: nrms[k].to_array(),
                    roughness: 1.0,
                    base_color: color,
                    metallic: 0.0,
                    emissive: [0.0; 3],
                    opacity: 1.0,
                });
            }
        }
    }
    verts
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
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ubuf.as_entire_binding(),
        }],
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
    let ms = (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
    Ok((rgb, fg_count, ms, ctx.adapter_name.clone()))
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
) -> Result<String, String> {
    let (view, view_proj, cam_near, cam_far) = compute_camera_matrices(parts, lookdev, width, height);
    let verts = build_vision_vertices(parts, false, None);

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
            let f = if max_d.is_finite() && max_d as f64 > n {
                max_d as f64 * 1.02
            } else {
                cam_far.max(n + 1.0)
            };
            (n as f32, f as f32)
        }
        (None, Some(f)) => {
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
    } else {
        wgpu::Color { r: 1.0, g: 1.0, b: 1.0, a: 0.0 }
    };
    let (rgb, fg_count, ms, adapter) = run_vision_pass(
        &verts,
        view,
        view_proj,
        [near_d, far_d, if invert { 1.0 } else { 0.0 }, 0.0],
        clear,
        width,
        height,
    )?;
    write_rgb8_png(path, &rgb, width, height)?;

    let total_px = (u64::from(width) * u64::from(height)).max(1) as f64;
    let coverage = (100.0 * fg_count as f64 / total_px * 1000.0).round() / 1000.0;
    serde_json::to_string(&serde_json::json!({
        "type": "depth_map",
        "mode": "vision",
        "path": path,
        "width": width,
        "height": height,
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
    let mode_f = match space {
        "camera" => 1.0,
        "world" => 2.0,
        other => return Err(format!("normal map space must be 'camera' or 'world', got '{other}'")),
    };
    let (view, view_proj, _, _) = compute_camera_matrices(parts, lookdev, width, height);
    let verts = build_vision_vertices(parts, false, None);
    let (rgb, fg_count, ms, adapter) = run_vision_pass(
        &verts,
        view,
        view_proj,
        [0.0, 1.0, 0.0, mode_f],
        wgpu::Color::TRANSPARENT,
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

    let has_solid = parts.iter().any(|p| p.material.role == PartRole::Solid);
    for (i, part) in parts.iter().enumerate() {
        let mut h = (i as f64 * GOLDEN).rem_euclid(1.0);
        let mut s = 0.78 - 0.14 * ((i / 12) % 3) as f64;
        let v = 0.92 - 0.12 * ((i / 36) % 3) as f64;
        let mut rgb = hsv_to_rgb8(h, s, v);
        while !used.insert(rgb) {
            h = (h + 0.037).rem_euclid(1.0);
            s = (s * 0.95).max(0.35);
            rgb = hsv_to_rgb8(h, s, v);
        }
        palette.push(rgb);
        if !has_solid || part.material.role == PartRole::Solid {
            legend.insert(
                part.name.clone(),
                serde_json::Value::String(format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])),
            );
        }
    }

    let verts = build_vision_vertices(parts, false, Some(&palette));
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
        let eye = target
            + DVec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()) * dist;
        let mut view_ld = lookdev.clone();
        view_ld.camera.position = Some(eye.to_array());
        view_ld.camera.target = Some(target.to_array());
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

    // Crisp 1-pixel divider grid between tiles.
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
            // Every corner on a flat box face keeps the exact same axis-aligned normal.
            assert!(tri[0].dot(tri[1]) > 0.9999);
            assert!(tri[1].dot(tri[2]) > 0.9999);
            assert!(tri[0].x.abs() > 0.99 || tri[0].y.abs() > 0.99 || tri[0].z.abs() > 0.99);
        }

        let c = cylinder("c".into(), 1.0, 2.0, 32);
        let cn = compute_split_normals(&c, CREASE_ANGLE_DEG);
        let side_tri = cn[0];
        // Adjacent ring vertices around a 32-segment cylinder smoothly diverge (~11.25 deg).
        assert!(side_tri[0].dot(side_tri[1]) < 0.999);
        assert!(side_tri[0].dot(side_tri[1]) > 0.95);
        // Cap faces remain strictly vertical (+Z / -Z) split from side wall.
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
        let (opaque, fx) = build_vertices(&[solid, glass], &ground, DVec3::ZERO, DVec3::new(0.0, -5.0, 2.0));
        // 12 tris solid + 2 tris ground = 14 * 3 = 42 opaque verts; 12 tris glass = 36 fx verts.
        assert_eq!(opaque.len(), 42);
        assert_eq!(fx.len(), 36);
        assert_eq!(opaque[0].is_fg, 1.0);
        assert_eq!(opaque[41].is_fg, 0.0);
    }
}
