const PI: f32 = 3.14159265359;

struct GpuLight {
    pos_kind: vec4<f32>,
    dir_size: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_area_gobo: vec4<f32>,
    extra: vec4<f32>,
};

struct SceneUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    cam_pos: vec4<f32>,
    ambient: vec4<f32>,
    bg_color: vec4<f32>,
    shadow_params: vec4<f32>,
    fog_params: vec4<f32>,   // x=enabled, y=density, z=height_falloff, w=base_height
    fog_color: vec4<f32>,    // rgb=color, w=anisotropy
    fog_range: vec4<f32>,    // x=start_distance, y=max_distance, z=width, w=height
    lights: array<GpuLight, 8>,
    env_params: vec4<f32>,
    sun_params: vec4<f32>,
    caustics_params: vec4<f32>,
    caustics_extra: vec4<f32>,
    backdrop_a: vec4<f32>,   // rgb, w=sky_strength
    backdrop_b: vec4<f32>,   // rgb, w=aov_mode
};

@group(0) @binding(0)
var<uniform> u: SceneUniform;

@group(0) @binding(1)
var hdr_tex: texture_2d<f32>;

@group(0) @binding(2)
var depth_tex: texture_depth_2d;

struct Out {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> Out {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    let p = pos[idx];
    var out: Out;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3), 1.5);
    return (1.0 - g2) / (4.0 * PI * denom);
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4<f32> {
    let w = i32(u.fog_range.z);
    let h = i32(u.fog_range.w);
    let px = clamp(vec2<i32>(i32(in.clip_pos.x), i32(in.clip_pos.y)), vec2<i32>(0), vec2<i32>(w - 1, h - 1));
    let src = textureLoad(hdr_tex, px, 0).rgb;

    if (u.fog_params.x < 0.5 || u.fog_params.y <= 0.0) {
        return vec4<f32>(src, 1.0);
    }

    let depth = textureLoad(depth_tex, px, 0);
    let ndc_far = vec4<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, 1.0, 1.0);
    let wp_far = u.inv_view_proj * ndc_far;
    let ray_dir = normalize(wp_far.xyz / wp_far.w - u.cam_pos.xyz);

    let max_dist = max(u.fog_range.y, 1e-3);
    var dist = max_dist;
    if (depth < 0.99999) {
        let ndc = vec4<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, depth, 1.0);
        let wp = u.inv_view_proj * ndc;
        dist = min(length(wp.xyz / wp.w - u.cam_pos.xyz), max_dist);
    }

    let start_d = max(u.fog_range.x, 0.0);
    let seg_len = max(dist - start_d, 0.0);
    if (seg_len <= 1e-5) {
        return vec4<f32>(src, 1.0);
    }

    let density = u.fog_params.y;
    let falloff = max(u.fog_params.z, 0.0);
    let base_z = u.fog_params.w;

    var accum: f32 = 0.0;
    for (var s: i32 = 0; s < 4; s = s + 1) {
        let t = start_d + seg_len * ((f32(s) + 0.5) * 0.25);
        let z = u.cam_pos.z + ray_dir.z * t;
        let height_above = max(z - base_z, 0.0);
        accum += exp(-falloff * height_above);
    }
    let optical_depth = density * seg_len * (accum * 0.25);
    let transmittance = exp(-clamp(optical_depth, 0.0, 8.0));

    let g = clamp(u.fog_color.w, -0.85, 0.85);
    let height_vis = exp(-falloff * max((u.cam_pos.z + ray_dir.z * (start_d + seg_len * 0.5)) - base_z, 0.0) * 0.35);
    var scatter = u.fog_color.rgb * (u.ambient.rgb * u.ambient.w * 0.16 + vec3<f32>(0.005));
    let light_count = u32(u.bg_color.w + 0.5);
    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let l = u.lights[i];
        let to_light = normalize(-l.dir_size.xyz);
        let cos_t = dot(ray_dir, to_light);
        let phase = hg_phase(cos_t, g);
        let forward_boost = 0.65 + 1.35 * pow(max(cos_t, 0.0), 3.0);
        scatter += u.fog_color.rgb * l.color_intensity.rgb * (l.color_intensity.w * phase * forward_boost * 0.055);
    }
    scatter *= (0.45 + 0.55 * height_vis);

    let fogged = src * transmittance + scatter * (1.0 - transmittance);
    return vec4<f32>(max(fogged, vec3<f32>(0.0)), 1.0);
}
