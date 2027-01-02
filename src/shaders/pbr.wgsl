const PI: f32 = 3.14159265359;

struct GpuLight {
    pos_kind: vec4<f32>,        // xyz = position, w = kind (0=dir, 1=point, 2=spot, 3=area)
    dir_size: vec4<f32>,        // xyz = aim direction (from light toward scene), w = size
    color_intensity: vec4<f32>, // rgb = color, w = intensity
    spot_area_gobo: vec4<f32>,  // x=cos_outer, y=cos_inner, z=area_width, w=gobo_id
    extra: vec4<f32>,           // x=area_height, y=area_is_disc, z=gobo_scale, w=0
};

struct GpuMaterial {
    base_color_metallic: vec4<f32>, // [0] rgb, metallic
    emissive_roughness: vec4<f32>,  // [1] rgb (premultiplied), roughness
    opt_params: vec4<f32>,          // [2] ior, transmission, opacity, clearcoat
    clear_sss: vec4<f32>,           // [3] clearcoat_roughness, subsurface, sss_radius, sheen
    sss_color_aniso: vec4<f32>,     // [4] sss_color.rgb, anisotropy
    secondary_aniso_rot: vec4<f32>, // [5] secondary_color.rgb, aniso_rot_rad
    shader_info: vec4<f32>,         // [6] shader_mode_id, shader_scale, role_is_fx, additive
    shader_params: vec4<f32>,       // [7] custom params[4]
    weather_a: vec4<f32>,           // [8] edge_wear, grime, rust, dust_amount
    weather_b: vec4<f32>,           // [9] snow_amount, wetness, is_shadow_catcher, is_holdout
    wear_color_pad: vec4<f32>,      // [10] wear_color.rgb, 0
    rust_color_pad: vec4<f32>,      // [11] rust_color.rgb, 0
    dust_color_pad: vec4<f32>,      // [12] dust_color.rgb, 0
    outline_color_pad: vec4<f32>,   // [13] outline_color.rgb, 0
    tex_indices: vec4<f32>,         // [14] albedo, roughness, metallic, normal (-1 = none)
    triplanar_params: vec4<f32>,    // [15] enabled, scale, blend, normal_strength
    blend_info: vec4<f32>,          // [16] blend_mode_id, blend_mat_idx, threshold, softness
    blend_extra: vec4<f32>,         // [17] scale, strength, tex_alpha_cutout, 0
};

struct SceneUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    cam_pos: vec4<f32>,         // xyz = eye, w = exposure
    ambient: vec4<f32>,         // rgb = ambient_color, w = ambient_strength
    bg_color: vec4<f32>,        // rgb = background_color, w = light_count
    shadow_params: vec4<f32>,   // x = has_shadow, y = shadow_res, z = shadow_light_idx, w = scene_radius
    fog_params: vec4<f32>,      // x = enabled, y = density, z = height_falloff, w = base_height
    fog_color: vec4<f32>,       // rgb = fog color, w = anisotropy
    fog_range: vec4<f32>,       // x = start_distance, y = max_distance, z = width, w = height
    lights: array<GpuLight, 8>,
    env_params: vec4<f32>,      // x=has_hdri, y=hdri_strength, z=hdri_rot_rad, w=sun_enabled
    sun_params: vec4<f32>,      // xyz=dir_to_sun, w=turbidity
    caustics_params: vec4<f32>, // rgb=color, w=strength
    caustics_extra: vec4<f32>,  // x=scale, y=backdrop_mode_id, z=backdrop_seed, w=transparent_bg
    backdrop_a: vec4<f32>,      // rgb, w=sky_strength
    backdrop_b: vec4<f32>,      // rgb, w=aov_mode (0=beauty, 1=diffuse, 2=glossy, 3=mist)
};

@group(0) @binding(0)
var<uniform> u: SceneUniform;

@group(0) @binding(1)
var shadow_map: texture_depth_2d;

@group(0) @binding(2)
var<storage, read> materials: array<GpuMaterial>;

@group(0) @binding(3)
var env_tex: texture_2d<f32>;

@group(0) @binding(4)
var env_sampler: sampler;

@group(0) @binding(5)
var color_tex_array: texture_2d_array<f32>;

@group(0) @binding(6)
var data_tex_array: texture_2d_array<f32>;

@group(0) @binding(7)
var tex_sampler: sampler;

// --- Deterministic procedural noise helpers ---
fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + vec3<f32>(33.33));
    return fract((q.x + q.y) * q.z);
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    q += dot(q, q.yzx + vec3<f32>(33.33));
    return fract((q.x + q.y) * q.z);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);
    let nxy0 = mix(nx00, nx10, s.y);
    let nxy1 = mix(nx01, nx11, s.y);
    return mix(nxy0, nxy1, s.z);
}

fn fbm3(p: vec3<f32>) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        acc += amp * noise3(q);
        q = q * 2.07 + vec3<f32>(13.1, 7.7, 5.3);
        amp *= 0.5;
    }
    return acc;
}

fn sample_equirect(dir: vec3<f32>) -> vec3<f32> {
    let rot = u.env_params.z;
    let sky_s = max(u.backdrop_a.w, 0.0);
    let phi = atan2(dir.y, dir.x) + rot;
    let uv_u = fract(phi / (2.0 * PI) + 0.5);
    let uv_v = acos(clamp(dir.z, -1.0, 1.0)) / PI;
    return textureSampleLevel(env_tex, env_sampler, vec2<f32>(uv_u, uv_v), 0.0).rgb * (u.env_params.y * sky_s);
}

fn physical_sky(dir: vec3<f32>) -> vec3<f32> {
    let sun_dir = normalize(u.sun_params.xyz);
    let turb = clamp(u.sun_params.w, 1.0, 10.0);
    let sky_s = max(u.backdrop_a.w, 0.0);
    let el = clamp(sun_dir.z, -0.15, 1.0);
    let zenith_t = clamp(dir.z, 0.0, 1.0);
    let sunset = clamp(1.0 - max(el, 0.0) * 2.5, 0.0, 1.0);
    let sky_top = mix(vec3<f32>(0.08, 0.22, 0.58), vec3<f32>(0.10, 0.09, 0.20), sunset);
    let sky_hor = mix(vec3<f32>(0.55, 0.70, 0.90), vec3<f32>(0.95, 0.42, 0.16), sunset);
    var col = mix(sky_hor, sky_top, pow(zenith_t, 0.55)) * (0.45 + 0.12 * turb);
    let cos_sun = max(dot(dir, sun_dir), 0.0);
    let sun_col = mix(vec3<f32>(1.0, 0.96, 0.88), vec3<f32>(1.0, 0.52, 0.22), sunset);
    col += sun_col * pow(cos_sun, 64.0) * 0.9;
    col += sun_col * smoothstep(0.9985, 0.9996, cos_sun) * 14.0;
    if (dir.z < 0.0) {
        col = mix(sky_hor * 0.22, vec3<f32>(0.04, 0.045, 0.05), clamp(-dir.z * 3.0, 0.0, 1.0));
    }
    return max(col * sky_s, vec3<f32>(0.0));
}

struct BgOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) idx: u32) -> BgOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    let p = pos[idx];
    var out: BgOut;
    out.clip_pos = vec4<f32>(p, 0.99999, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

struct FragOut {
    @location(0) hdr: vec4<f32>,
    @location(1) mask: vec4<f32>,
};

@fragment
fn fs_bg(in: BgOut) -> FragOut {
    var out: FragOut;
    let aov_mode = i32(u.backdrop_b.w + 0.5);
    if (aov_mode == 3) {
        out.hdr = vec4<f32>(1.0, 1.0, 1.0, 1.0);
        out.mask = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out;
    }
    if (aov_mode == 1 || aov_mode == 2) {
        out.hdr = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.mask = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out;
    }

    let mode = i32(u.caustics_extra.y + 0.5);
    if (mode == 3 || u.caustics_extra.w > 0.5) {
        out.hdr = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out.mask = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out;
    }

    let sky_s = max(u.backdrop_a.w, 0.0);
    let ndc = vec4<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, 1.0, 1.0);
    let wp = u.inv_view_proj * ndc;
    let dir = normalize(wp.xyz / wp.w - u.cam_pos.xyz);

    var col = vec3<f32>(0.0);
    if (mode == 2) {
        // Solid matte void.
        col = u.backdrop_a.rgb;
    } else if (mode == 1) {
        // Smooth vertical gradient.
        col = mix(u.backdrop_a.rgb, u.backdrop_b.rgb, clamp(1.0 - in.uv.y, 0.0, 1.0));
    } else if (mode == 4) {
        // Deep-space starfield with procedural nebula glow.
        let seed_off = u.caustics_extra.z * 0.137;
        let neb = fbm3(dir * 3.2 + vec3<f32>(seed_off, seed_off * 0.7, seed_off * 1.3));
        let neb2 = fbm3(dir * 6.5 - vec3<f32>(seed_off * 0.5, 2.1, 1.4));
        col = mix(u.backdrop_a.rgb, u.backdrop_b.rgb, smoothstep(0.32, 0.78, neb) * 0.85);
        col += vec3<f32>(0.18, 0.08, 0.28) * pow(max(neb2 - 0.35, 0.0), 2.0) * 1.2;
        let cell = floor(dir * 160.0 + vec3<f32>(seed_off * 3.0));
        let star_r = hash31(cell);
        if (star_r > 0.991) {
            let bright = pow((star_r - 0.991) / 0.009, 2.0) * 2.8;
            let tint = mix(vec3<f32>(0.75, 0.85, 1.0), vec3<f32>(1.0, 0.88, 0.72), fract(star_r * 97.3));
            col += tint * bright;
        }
    } else {
        // Default studio cyclorama gradient + subtle rim glow + vignette.
        let horizon = clamp(1.0 - abs(dir.z), 0.0, 1.0);
        let zenith = clamp(dir.z * 0.5 + 0.5, 0.0, 1.0);
        let base = u.bg_color.rgb;
        col = mix(base * 0.65, base * 1.45, zenith * 0.6 + 0.25);
        col += u.ambient.rgb * (u.ambient.w * 0.09) * pow(horizon, 3.0);

        let light_count = u32(u.bg_color.w + 0.5);
        for (var i: u32 = 0u; i < light_count; i = i + 1u) {
            let l = u.lights[i];
            let to_l = normalize(-l.dir_size.xyz);
            let align = max(dot(dir, to_l), 0.0);
            col += l.color_intensity.rgb * l.color_intensity.w * pow(align, 10.0) * 0.025;
        }

        let centered = (in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.4, 1.25);
        let vig = 1.0 - clamp(dot(centered, centered) * 0.35, 0.0, 0.45);
        col *= vig * sky_s;
    }

    if (mode != 2 && u.env_params.w > 0.5) {
        col = mix(col, physical_sky(dir), 0.92);
    }
    if (mode != 2 && u.env_params.x > 0.5) {
        col = sample_equirect(dir);
    }

    out.hdr = vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
    out.mask = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
}

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) is_fg: f32,
    @location(2) normal: vec3<f32>,
    @location(3) mat_idx: u32,
    @location(4) uv: vec2<f32>,
    @location(5) ao_wear: vec2<f32>,
    @location(6) vcolor: vec3<f32>,
    @location(7) has_vcolor: f32,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) ao_wear: vec2<f32>,
    @location(4) vcolor: vec3<f32>,
    @location(5) @interpolate(flat) mat_idx: u32,
    @location(6) misc: vec2<f32>, // x = is_fg, y = has_vcolor
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(v.pos, 1.0);
    out.world_pos = v.pos;
    out.world_normal = v.normal;
    out.uv = v.uv;
    out.ao_wear = v.ao_wear;
    out.vcolor = v.vcolor;
    out.mat_idx = v.mat_idx;
    out.misc = vec2<f32>(v.is_fg, v.has_vcolor);
    return out;
}

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}

fn distribution_ggx_aniso(n_dot_h: f32, t_dot_h: f32, b_dot_h: f32, ax: f32, ay: f32) -> f32 {
    let d = (t_dot_h * t_dot_h) / max(ax * ax, 1e-5)
          + (b_dot_h * b_dot_h) / max(ay * ay, 1e-5)
          + n_dot_h * n_dot_h;
    return 1.0 / max(PI * ax * ay * d * d, 1e-6);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-6);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn triplanar_uv(pos: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    let an = abs(n);
    if (an.x >= an.y && an.x >= an.z) {
        return pos.yz;
    } else if (an.y >= an.z) {
        return pos.xz;
    }
    return pos.xy;
}

fn sample_shadow(world_pos: vec3<f32>, n: vec3<f32>, l_dir: vec3<f32>) -> f32 {
    if (u.shadow_params.x < 0.5) {
        return 1.0;
    }
    let radius = max(u.shadow_params.w, 1e-4);
    let offset_pos = world_pos + n * (radius * 0.008);
    let sc = u.light_vp * vec4<f32>(offset_pos, 1.0);
    let proj = sc.xyz / sc.w;
    let suv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (suv.x <= 0.0 || suv.x >= 1.0 || suv.y <= 0.0 || suv.y >= 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    let res = i32(u.shadow_params.y);
    let base_coord = vec2<i32>(i32(suv.x * f32(res)), i32(suv.y * f32(res)));
    let slope = 1.0 - max(dot(n, l_dir), 0.0);
    let bias = 0.002 + slope * 0.006;
    let z = proj.z - bias;

    var lit: f32 = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let c = clamp(base_coord + vec2<i32>(dx, dy), vec2<i32>(0, 0), vec2<i32>(res - 1, res - 1));
            let map_z = textureLoad(shadow_map, c, 0);
            if (z <= map_z) {
                lit += 1.0;
            }
        }
    }
    return lit / 9.0;
}

fn eval_gobo(world_pos: vec3<f32>, light: GpuLight) -> f32 {
    let gid = i32(light.spot_area_gobo.w + 0.5);
    if (gid <= 0) {
        return 1.0;
    }
    let ldir = normalize(light.dir_size.xyz);
    let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(ldir.z) > 0.9);
    let right = normalize(cross(ref_up, ldir));
    let up = normalize(cross(ldir, right));
    let rel = world_pos - light.pos_kind.xyz;
    let dist = max(dot(rel, ldir), 0.25);
    let s = max(light.extra.z, 0.1);
    let uv = vec2<f32>(dot(rel, right), dot(rel, up)) / dist * s;

    if (gid == 1) {
        // Window blinds
        return smoothstep(0.32, 0.52, abs(sin(uv.y * PI * 3.0)));
    } else if (gid == 2) {
        // Leaf canopy breakup
        let n = fbm3(vec3<f32>(uv * 3.5, 1.7));
        return smoothstep(0.35, 0.65, n);
    } else if (gid == 3) {
        // Technical grid
        let g = min(abs(fract(uv.x * 2.0) - 0.5), abs(fract(uv.y * 2.0) - 0.5));
        return smoothstep(0.06, 0.14, g);
    } else if (gid == 4) {
        // Perforated dots
        let d = length(fract(uv * 2.5) - vec2<f32>(0.5));
        return 1.0 - smoothstep(0.24, 0.34, d);
    }
    return 1.0;
}

fn eval_caustics(world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let strength = u.caustics_params.w;
    if (strength <= 0.001) {
        return vec3<f32>(0.0);
    }
    let sc = max(u.caustics_extra.x, 0.05);
    let p = world_pos.xy * sc;
    let w1 = sin(p.x * 3.1 + sin(p.y * 2.3));
    let w2 = sin(p.y * 2.9 - cos(p.x * 2.7));
    let w3 = sin((p.x + p.y) * 2.2 + sin((p.x - p.y) * 1.9));
    let net = pow(clamp(1.0 - abs(w1 + w2 + w3) * 0.45, 0.0, 1.0), 4.0);
    let up_mask = smoothstep(-0.1, 0.75, n.z);
    return u.caustics_params.rgb * (net * strength * up_mask * 0.45);
}

fn studio_env(r: vec3<f32>, roughness: f32, light_count: u32) -> vec3<f32> {
    let sky_s = max(u.backdrop_a.w, 0.0);
    if (u.env_params.x > 0.5) {
        // Roughness-blurred equirectangular multi-tap approximation.
        let spread = roughness * 0.35;
        let t = normalize(cross(select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(r.z) > 0.9), r));
        let b = cross(r, t);
        var acc = sample_equirect(r) * 0.4;
        acc += sample_equirect(normalize(r + t * spread)) * 0.15;
        acc += sample_equirect(normalize(r - t * spread)) * 0.15;
        acc += sample_equirect(normalize(r + b * spread)) * 0.15;
        acc += sample_equirect(normalize(r - b * spread)) * 0.15;
        return acc;
    }

    var env = vec3<f32>(0.0);
    if (u.env_params.w > 0.5) {
        env = physical_sky(r) * mix(1.0, 0.45, roughness);
    } else {
        let up = clamp(r.z * 0.5 + 0.5, 0.0, 1.0);
        let floor_col = u.ambient.rgb * (u.ambient.w * 0.35 * sky_s);
        let horizon_col = mix(u.bg_color.rgb * (1.8 * sky_s), u.ambient.rgb * (u.ambient.w * 1.15 * sky_s), 0.65);
        let sky_col = u.ambient.rgb * (u.ambient.w * 2.2 * sky_s) + vec3<f32>(0.04, 0.05, 0.07) * sky_s;
        env = mix(floor_col, horizon_col, smoothstep(0.0, 0.52, up));
        env = mix(env, sky_col, smoothstep(0.48, 1.0, up));
    }

    let exp_pow = mix(48.0, 3.0, roughness * roughness);
    let soft_gain = mix(0.65, 0.14, roughness);
    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let l = u.lights[i];
        let to_l = normalize(-l.dir_size.xyz);
        let lobe = pow(max(dot(r, to_l), 0.0), exp_pow);
        env += l.color_intensity.rgb * (l.color_intensity.w * lobe * soft_gain);
    }
    return env;
}

struct SurfEval {
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    emissive: vec3<f32>,
    normal: vec3<f32>,
    ior: f32,
    transmission: f32,
    opacity: f32,
    clearcoat: f32,
    cc_rough: f32,
    sss: f32,
    sss_color: vec3<f32>,
    sss_radius: f32,
    anisotropy: f32,
    aniso_rot: f32,
    sheen: f32,
    shader_mode: i32,
    shader_scale: f32,
    shader_params: vec4<f32>,
    outline_color: vec3<f32>,
    alpha_cutout: f32,
};

fn sample_color_layer(layer: i32, world_pos: vec3<f32>, geom_n: vec3<f32>, uv: vec2<f32>, tri_on: bool, tri_scale: f32, tri_blend: f32) -> vec4<f32> {
    if (!tri_on) {
        return textureSampleLevel(color_tex_array, tex_sampler, vec2<f32>(uv.x, 1.0 - uv.y), layer, 0.0);
    }
    let bw = pow(max(abs(geom_n), vec3<f32>(1e-4)), vec3<f32>(tri_blend));
    let w = bw / max(bw.x + bw.y + bw.z, 1e-5);
    let cx = textureSampleLevel(color_tex_array, tex_sampler, world_pos.yz * tri_scale, layer, 0.0);
    let cy = textureSampleLevel(color_tex_array, tex_sampler, world_pos.xz * tri_scale, layer, 0.0);
    let cz = textureSampleLevel(color_tex_array, tex_sampler, world_pos.xy * tri_scale, layer, 0.0);
    return cx * w.x + cy * w.y + cz * w.z;
}

fn sample_data_layer(layer: i32, world_pos: vec3<f32>, geom_n: vec3<f32>, uv: vec2<f32>, tri_on: bool, tri_scale: f32, tri_blend: f32) -> vec4<f32> {
    if (!tri_on) {
        return textureSampleLevel(data_tex_array, tex_sampler, vec2<f32>(uv.x, 1.0 - uv.y), layer, 0.0);
    }
    let bw = pow(max(abs(geom_n), vec3<f32>(1e-4)), vec3<f32>(tri_blend));
    let w = bw / max(bw.x + bw.y + bw.z, 1e-5);
    let cx = textureSampleLevel(data_tex_array, tex_sampler, world_pos.yz * tri_scale, layer, 0.0);
    let cy = textureSampleLevel(data_tex_array, tex_sampler, world_pos.xz * tri_scale, layer, 0.0);
    let cz = textureSampleLevel(data_tex_array, tex_sampler, world_pos.xy * tri_scale, layer, 0.0);
    return cx * w.x + cy * w.y + cz * w.z;
}

fn perturb_normal_uv(
    geom_n: vec3<f32>,
    ts_rgb: vec3<f32>,
    strength: f32,
    dp_dx: vec3<f32>,
    dp_dy: vec3<f32>,
    duv_dx: vec2<f32>,
    duv_dy: vec2<f32>,
) -> vec3<f32> {
    var tn = ts_rgb * 2.0 - vec3<f32>(1.0);
    tn = vec3<f32>(tn.x * strength, tn.y * strength, max(tn.z, 0.01));
    let det = duv_dx.x * duv_dy.y - duv_dx.y * duv_dy.x;
    var t: vec3<f32>;
    var b: vec3<f32>;
    if (abs(det) > 1e-7) {
        let inv = 1.0 / det;
        let t_raw = (dp_dx * duv_dy.y - dp_dy * duv_dx.y) * inv;
        let b_raw = (dp_dy * duv_dx.x - dp_dx * duv_dy.x) * inv;
        let t_proj = t_raw - geom_n * dot(t_raw, geom_n);
        if (length(t_proj) > 1e-5) {
            t = normalize(t_proj);
            let sign_b = select(-1.0, 1.0, dot(cross(geom_n, t), b_raw) >= 0.0);
            b = normalize(cross(geom_n, t)) * sign_b;
        } else {
            let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(geom_n.z) > 0.9);
            t = normalize(cross(ref_up, geom_n));
            b = cross(geom_n, t);
        }
    } else {
        let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(geom_n.z) > 0.9);
        t = normalize(cross(ref_up, geom_n));
        b = cross(geom_n, t);
    }
    return normalize(t * tn.x + b * tn.y + geom_n * tn.z);
}

fn eval_surface(
    mat: GpuMaterial,
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    uv: vec2<f32>,
    baked_ao: f32,
    edge_val: f32,
    vcolor: vec3<f32>,
    has_vcolor: bool,
    n_dot_v: f32,
    dp_dx: vec3<f32>,
    dp_dy: vec3<f32>,
    duv_dx: vec2<f32>,
    duv_dy: vec2<f32>,
) -> SurfEval {
    let shader_mode = i32(mat.shader_info.x + 0.5);
    let shader_scale = max(mat.shader_info.y, 0.01);

    var n = geom_n;
    var albedo = select(mat.base_color_metallic.rgb, vcolor, has_vcolor);
    let secondary = mat.secondary_aniso_rot.rgb;
    var metallic = clamp(mat.base_color_metallic.w, 0.0, 1.0);
    var roughness = clamp(mat.emissive_roughness.w, 0.04, 1.0);
    let emissive = mat.emissive_roughness.rgb;
    let ior = clamp(mat.opt_params.x, 1.0, 3.0);
    let transmission = clamp(mat.opt_params.y, 0.0, 1.0);
    var opacity = clamp(mat.opt_params.z, 0.0, 1.0);
    var clearcoat = clamp(mat.opt_params.w, 0.0, 1.0);
    let cc_rough = clamp(mat.clear_sss.x, 0.04, 1.0);
    let sss = clamp(mat.clear_sss.y, 0.0, 1.0);
    let sss_radius = clamp(mat.clear_sss.z, 0.0, 10.0);
    let sss_color = mat.sss_color_aniso.rgb;
    var anisotropy = clamp(mat.sss_color_aniso.w, -1.0, 1.0);
    let aniso_rot = mat.secondary_aniso_rot.w;
    var sheen = clamp(mat.clear_sss.w, 0.0, 1.0);

    // Phase 7: texture & triplanar map sampling
    let tri_on = mat.triplanar_params.x > 0.5;
    let tri_scale = max(mat.triplanar_params.y, 0.001);
    let tri_blend = clamp(mat.triplanar_params.z, 0.1, 64.0);
    let nrm_strength = clamp(mat.triplanar_params.w, 0.0, 10.0);

    let alb_layer = i32(floor(mat.tex_indices.x + 0.5));
    let rgh_layer = i32(floor(mat.tex_indices.y + 0.5));
    let met_layer = i32(floor(mat.tex_indices.z + 0.5));
    let nrm_layer = i32(floor(mat.tex_indices.w + 0.5));

    if (alb_layer >= 0) {
        let ta = sample_color_layer(alb_layer, world_pos, geom_n, uv, tri_on, tri_scale, tri_blend);
        albedo = ta.rgb;
        if (mat.blend_extra.z > 0.5 || ta.a < 0.999) {
            opacity *= ta.a;
        }
    }
    if (rgh_layer >= 0) {
        let tr = sample_data_layer(rgh_layer, world_pos, geom_n, uv, tri_on, tri_scale, tri_blend);
        roughness = clamp(tr.r, 0.04, 1.0);
    }
    if (met_layer >= 0) {
        let tm = sample_data_layer(met_layer, world_pos, geom_n, uv, tri_on, tri_scale, tri_blend);
        metallic = clamp(tm.r, 0.0, 1.0);
    }
    if (nrm_layer >= 0) {
        if (tri_on) {
            let bw = pow(max(abs(geom_n), vec3<f32>(1e-4)), vec3<f32>(tri_blend));
            let w = bw / max(bw.x + bw.y + bw.z, 1e-5);
            let tx = (textureSampleLevel(data_tex_array, tex_sampler, world_pos.yz * tri_scale, nrm_layer, 0.0).rgb * 2.0 - vec3<f32>(1.0)) * vec3<f32>(nrm_strength, nrm_strength, 1.0);
            let ty = (textureSampleLevel(data_tex_array, tex_sampler, world_pos.xz * tri_scale, nrm_layer, 0.0).rgb * 2.0 - vec3<f32>(1.0)) * vec3<f32>(nrm_strength, nrm_strength, 1.0);
            let tz = (textureSampleLevel(data_tex_array, tex_sampler, world_pos.xy * tri_scale, nrm_layer, 0.0).rgb * 2.0 - vec3<f32>(1.0)) * vec3<f32>(nrm_strength, nrm_strength, 1.0);
            let nx = vec3<f32>(geom_n.x * tx.z, geom_n.y + tx.x, geom_n.z + tx.y);
            let ny = vec3<f32>(geom_n.x + ty.x, geom_n.y * ty.z, geom_n.z + ty.y);
            let nz = vec3<f32>(geom_n.x + tz.x, geom_n.y + tz.y, geom_n.z * tz.z);
            n = normalize(nx * w.x + ny * w.y + nz * w.z);
        } else {
            let tn = sample_data_layer(nrm_layer, world_pos, geom_n, uv, false, tri_scale, tri_blend).rgb;
            n = perturb_normal_uv(geom_n, tn, nrm_strength, dp_dx, dp_dy, duv_dx, duv_dy);
        }
    }

    let tri_uv = triplanar_uv(world_pos, n) * shader_scale;
    let p_scaled = world_pos * shader_scale;

    // --- Procedural surface shaders (modes 6..15) with P6-V override respect ---
    if (shader_mode == 6) {
        // Carbon fiber 2x2 diagonal twill weave
        let q = tri_uv * 16.0;
        let cell_x = floor(q.x);
        let cell_y = floor(q.y);
        let diag = (i32(cell_x) + i32(cell_y)) & 3;
        let fx = fract(q.x) - 0.5;
        let fy = fract(q.y) - 0.5;
        let warp = select(abs(fy), abs(fx), diag < 2);
        let ridge = 1.0 - smoothstep(0.0, 0.45, warp);
        let weave_col = mix(albedo * 0.45, mix(albedo, secondary, 0.55) * (0.7 + 0.5 * ridge), select(0.35, 1.0, diag < 2));
        albedo = weave_col;
        roughness = clamp(mix(roughness + 0.14, max(roughness - 0.06, 0.04), ridge), 0.04, 1.0);
        anisotropy = select(-0.5, 0.5, diag < 2);
    } else if (shader_mode == 7) {
        // Wood grain concentric rings + fine fiber streaks
        let w = p_scaled * vec3<f32>(3.0, 3.0, 0.6);
        let warp = fbm3(w * 2.0) * 1.4;
        let rings = sin((length(w.xy) * 14.0 + warp * 8.0));
        let fiber = noise3(p_scaled * vec3<f32>(40.0, 40.0, 3.0));
        let t = clamp(rings * 0.35 + 0.5 + fiber * 0.2, 0.0, 1.0);
        albedo = mix(secondary, albedo, t);
        roughness = mix(roughness + 0.15, roughness - 0.1, t);
    } else if (shader_mode == 8) {
        // Poured concrete with subtle aggregate pores
        let m = fbm3(p_scaled * 4.5);
        let pores = hash31(floor(p_scaled * 32.0));
        let pit = select(0.0, 0.22, pores > 0.93);
        albedo = mix(albedo * 0.82, albedo * 1.12, m) * (1.0 - pit);
        roughness = clamp(roughness + (0.5 - m) * 0.15 + pit * 0.3, 0.55, 0.98);
    } else if (shader_mode == 9) {
        // Veined polished marble
        let warp = fbm3(p_scaled * 3.0) * 4.2;
        let vein = pow(1.0 - abs(sin((p_scaled.x + p_scaled.y * 0.7 + p_scaled.z * 0.5) * 4.0 + warp)), 4.0);
        albedo = mix(albedo, secondary, clamp(vein, 0.0, 1.0));
        roughness = clamp(mix(roughness, 0.22, vein), 0.05, 0.6);
        clearcoat = max(clearcoat, 0.5);
    } else if (shader_mode == 10) {
        // Running-bond brick wall with recessed mortar
        let b_uv = tri_uv * vec2<f32>(2.2, 4.5);
        let row = floor(b_uv.y);
        let shifted_x = b_uv.x + (row - floor(row * 0.5) * 2.0) * 0.5;
        let f_uv = fract(vec2<f32>(shifted_x, b_uv.y));
        let mortar = step(f_uv.x, 0.055) + step(0.945, f_uv.x) + step(f_uv.y, 0.09) + step(0.91, f_uv.y);
        let id = hash21(vec2<f32>(floor(shifted_x), row));
        let brick_c = albedo * (0.78 + 0.38 * id) * (0.88 + 0.22 * noise3(p_scaled * 12.0));
        albedo = mix(brick_c, secondary, clamp(mortar, 0.0, 1.0));
        roughness = clamp(mix(roughness, min(roughness + 0.15, 0.99), clamp(mortar, 0.0, 1.0)), 0.04, 1.0);
    } else if (shader_mode == 11) {
        // Thin-film iridescent pearl / oil-slick sheen
        let film = max(mat.shader_params.x, 1.2) * (1.0 - n_dot_v) * 6.28318;
        let irid = vec3<f32>(
            0.5 + 0.5 * cos(film),
            0.5 + 0.5 * cos(film + 2.094),
            0.5 + 0.5 * cos(film + 4.188)
        );
        albedo = mix(albedo, irid, clamp(0.45 + 0.5 * (1.0 - n_dot_v), 0.0, 0.92));
    } else if (shader_mode == 12) {
        // Mirror chrome (respects user metallic & roughness overrides)
        metallic = clamp(metallic, 0.0, 1.0);
        roughness = clamp(roughness, 0.04, 1.0);
    } else if (shader_mode == 13) {
        // Micro-woven fabric (velvet / denim / canvas; respects roughness/sheen overrides)
        let q = tri_uv * 28.0;
        let wx = sin(q.x * PI) * 0.5 + 0.5;
        let wy = sin(q.y * PI) * 0.5 + 0.5;
        let cross_p = select(wy, wx, (i32(floor(q.x)) + i32(floor(q.y))) % 2 == 0);
        albedo = mix(albedo * 0.78, mix(albedo, secondary, 0.25) * 1.12, cross_p);
    } else if (shader_mode == 14) {
        // Wet asphalt with glossy puddles
        let grain = hash31(floor(p_scaled * 50.0));
        let patch_n = fbm3(p_scaled * 1.6);
        let puddle = smoothstep(0.50, 0.62, patch_n);
        albedo = mix(albedo * (0.85 + 0.3 * grain), albedo * 0.42, puddle);
        roughness = mix(clamp(roughness + (grain - 0.5) * 0.2, 0.04, 1.0), 0.05, puddle);
    } else if (shader_mode == 15) {
        // Solder-mask PCB with copper traces & via pads
        let q = tri_uv * 10.0;
        let cell = floor(q);
        let f = fract(q) - vec2<f32>(0.5);
        let rnd = hash21(cell);
        let trace_h = step(abs(f.y), 0.07) * step(0.35, rnd);
        let trace_v = step(abs(f.x), 0.07) * step(rnd, 0.65);
        let via = (1.0 - smoothstep(0.11, 0.15, length(f))) * step(0.78, rnd);
        let copper = clamp(max(max(trace_h, trace_v), via), 0.0, 1.0);
        albedo = mix(albedo, secondary, copper);
        metallic = mix(0.05, 0.92, copper);
        roughness = clamp(mix(roughness, max(roughness * 0.65, 0.04), copper), 0.04, 1.0);
    }

    // --- Weathering overlays with dedicated P6-V color slots ---
    let w_edge = mat.weather_a.x;
    let w_grime = mat.weather_a.y;
    let w_rust = mat.weather_a.z;
    let w_dust = mat.weather_a.w;
    let w_snow = mat.weather_b.x;
    let w_wet = mat.weather_b.y;

    if (w_edge > 0.001) {
        let scratch = noise3(p_scaled * 18.0);
        let mask = clamp(edge_val * w_edge * (0.55 + 0.75 * scratch), 0.0, 1.0);
        albedo = mix(albedo, mat.wear_color_pad.rgb, mask);
        metallic = mix(metallic, 0.90, mask);
        roughness = mix(roughness, 0.24, mask);
    }
    if (w_grime > 0.001) {
        let gn = fbm3(p_scaled * 6.0);
        let crevice = clamp((1.0 - baked_ao) * 1.6 + 0.35 * (1.0 - n.z) + 0.4 * gn, 0.0, 1.0);
        let mask = clamp(crevice * w_grime, 0.0, 1.0);
        albedo = mix(albedo, vec3<f32>(0.08, 0.07, 0.055), mask * 0.85);
        roughness = mix(roughness, 0.92, mask);
    }
    if (w_rust > 0.001) {
        let rn = fbm3(p_scaled * 7.5 + vec3<f32>(3.7, 1.2, 8.9));
        let mask = smoothstep(0.68 - w_rust * 0.55, 0.85 - w_rust * 0.4, rn);
        let rust_col = mat.rust_color_pad.rgb * (0.74 + 0.52 * rn);
        albedo = mix(albedo, rust_col, mask * w_rust);
        metallic = mix(metallic, 0.05, mask * w_rust);
        roughness = mix(roughness, 0.88, mask * w_rust);
    }
    if (w_dust > 0.001) {
        let up = smoothstep(0.25, 0.85, n.z);
        let dn = 0.7 + 0.3 * fbm3(p_scaled * 9.0);
        let mask = clamp(up * dn * w_dust, 0.0, 1.0);
        albedo = mix(albedo, mat.dust_color_pad.rgb, mask * 0.75);
        roughness = mix(roughness, 0.94, mask);
    }
    if (w_snow > 0.001) {
        let up = smoothstep(0.32, 0.75, n.z);
        let sn = fbm3(p_scaled * 6.5);
        let mask = clamp(up * smoothstep(0.2, 0.55, sn + w_snow * 0.4) * w_snow, 0.0, 1.0);
        albedo = mix(albedo, vec3<f32>(0.90, 0.94, 0.98), mask);
        metallic = mix(metallic, 0.0, mask);
        roughness = mix(roughness, 0.65, mask);
    }
    if (w_wet > 0.001) {
        albedo *= (1.0 - 0.35 * w_wet);
        roughness = mix(roughness, 0.06, w_wet * 0.85);
        clearcoat = max(clearcoat, w_wet * 0.65);
    }

    roughness = clamp(roughness, 0.04, 1.0);

    return SurfEval(
        albedo,
        metallic,
        roughness,
        emissive,
        n,
        ior,
        transmission,
        opacity,
        clearcoat,
        cc_rough,
        sss,
        sss_color,
        sss_radius,
        anisotropy,
        aniso_rot,
        sheen,
        shader_mode,
        shader_scale,
        mat.shader_params,
        mat.outline_color_pad.rgb,
        mat.blend_extra.z,
    );
}

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> FragOut {
    // Compute screen-space derivatives in uniform control flow before any non-uniform branch.
    let dp_dx = dpdx(in.world_pos);
    let dp_dy = dpdy(in.world_pos);
    let duv_dx = dpdx(in.uv);
    let duv_dy = dpdy(in.uv);

    var geom_n = normalize(in.world_normal);
    if (!front_facing) {
        geom_n = -geom_n;
    }
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let n_dot_v_geom = max(dot(geom_n, v), 1e-4);

    let mat = materials[in.mat_idx];
    let is_shadow_catcher = mat.weather_b.z > 0.5;
    let is_holdout = mat.weather_b.w > 0.5;
    let aov_mode = i32(u.backdrop_b.w + 0.5);
    let is_fg = in.misc.x;
    let has_vcolor = in.misc.y > 0.5;
    let baked_ao = clamp(in.ao_wear.x, 0.0, 1.0);
    let edge_val = clamp(in.ao_wear.y, 0.0, 1.0);

    if (is_holdout) {
        var out: FragOut;
        out.hdr = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.mask = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out;
    }

    if (aov_mode == 3) {
        let fog_start = u.fog_range.x;
        let fog_max = max(u.fog_range.y, fog_start + 1e-3);
        let dist = length(in.world_pos - u.cam_pos.xyz);
        let mist = clamp((dist - fog_start) / (fog_max - fog_start), 0.0, 1.0);
        var out: FragOut;
        out.hdr = vec4<f32>(mist, mist, mist, 1.0);
        out.mask = vec4<f32>(is_fg, is_fg, is_fg, is_fg);
        return out;
    }

    let light_count = u32(u.bg_color.w + 0.5);
    let shadow_idx = u32(u.shadow_params.z + 0.5);
    let radius = max(u.shadow_params.w, 1e-4);

    if (is_shadow_catcher) {
        if (aov_mode == 1 || aov_mode == 2) {
            var out: FragOut;
            out.hdr = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            out.mask = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            return out;
        }
        var lit = 1.0;
        if (u.shadow_params.x > 0.5 && shadow_idx < light_count) {
            let l = u.lights[shadow_idx];
            let kind = i32(l.pos_kind.w + 0.5);
            var l_dir = vec3<f32>(0.0, 0.0, 1.0);
            if (kind == 0) {
                l_dir = normalize(-l.dir_size.xyz);
            } else {
                l_dir = normalize(l.pos_kind.xyz - in.world_pos);
            }
            if (dot(geom_n, l_dir) > 0.0) {
                lit = sample_shadow(in.world_pos, geom_n, l_dir);
            }
        }
        let shadow_alpha = clamp((1.0 - lit) * 0.85, 0.0, 0.85);
        var out: FragOut;
        out.hdr = vec4<f32>(0.0, 0.0, 0.0, shadow_alpha);
        out.mask = vec4<f32>(0.0, 0.0, 0.0, shadow_alpha);
        return out;
    }

    var s = eval_surface(
        mat,
        in.world_pos,
        geom_n,
        in.uv,
        baked_ao,
        edge_val,
        in.vcolor,
        has_vcolor,
        n_dot_v_geom,
        dp_dx,
        dp_dy,
        duv_dx,
        duv_dy,
    );

    // Phase 7: Single-level procedural material blending (height, slope, noise, ao)
    let bmode = i32(mat.blend_info.x + 0.5);
    let bidx = i32(floor(mat.blend_info.y + 0.5));
    if (bmode > 0 && bidx >= 0) {
        let bm = materials[u32(bidx)];
        let sb = eval_surface(
            bm,
            in.world_pos,
            geom_n,
            in.uv,
            baked_ao,
            edge_val,
            in.vcolor,
            false,
            n_dot_v_geom,
            dp_dx,
            dp_dy,
            duv_dx,
            duv_dy,
        );
        let thr = mat.blend_info.z;
        let soft = max(mat.blend_info.w, 1e-4);
        let bscale = max(mat.blend_extra.x, 0.01);
        let bstr = clamp(mat.blend_extra.y, 0.0, 1.0);
        var signal = 0.0;
        if (bmode == 1) {
            signal = in.world_pos.z;
        } else if (bmode == 2) {
            signal = 1.0 - clamp(geom_n.z, 0.0, 1.0);
        } else if (bmode == 3) {
            signal = fbm3(in.world_pos * bscale);
        } else if (bmode == 4) {
            signal = 1.0 - baked_ao;
        }
        let f = clamp(smoothstep(thr - soft, thr + soft, signal) * bstr, 0.0, 1.0);
        s.albedo = mix(s.albedo, sb.albedo, f);
        s.metallic = mix(s.metallic, sb.metallic, f);
        s.roughness = mix(s.roughness, sb.roughness, f);
        s.emissive = mix(s.emissive, sb.emissive, f);
        let n_mix = mix(s.normal, sb.normal, f);
        s.normal = select(geom_n, normalize(n_mix), dot(n_mix, n_mix) > 1e-8);
        s.ior = mix(s.ior, sb.ior, f);
        s.transmission = mix(s.transmission, sb.transmission, f);
        s.clearcoat = mix(s.clearcoat, sb.clearcoat, f);
        s.cc_rough = mix(s.cc_rough, sb.cc_rough, f);
        s.sss = mix(s.sss, sb.sss, f);
        s.sss_color = mix(s.sss_color, sb.sss_color, f);
        s.sss_radius = mix(s.sss_radius, sb.sss_radius, f);
        s.anisotropy = mix(s.anisotropy, sb.anisotropy, f);
        s.aniso_rot = mix(s.aniso_rot, sb.aniso_rot, f);
        s.sheen = mix(s.sheen, sb.sheen, f);
        s.opacity = mix(s.opacity, sb.opacity, f);
    }

    if (s.alpha_cutout > 0.5 && s.opacity < 0.01) {
        discard;
    }

    let n = s.normal;
    let n_dot_v = clamp(dot(n, v), 1e-4, 1.0);
    let albedo = s.albedo;
    let metallic = s.metallic;
    let roughness = s.roughness;
    let emissive = s.emissive;
    let ior = s.ior;
    let transmission = s.transmission;
    var opacity = s.opacity;
    let clearcoat = s.clearcoat;
    let cc_rough = s.cc_rough;
    let sss = s.sss;
    let sss_color = s.sss_color;
    let sss_radius = s.sss_radius;
    let anisotropy = s.anisotropy;
    let aniso_rot = s.aniso_rot;
    let sheen = s.sheen;
    let shader_mode = s.shader_mode;
    let shader_scale = s.shader_scale;

    // Build tangent basis for anisotropic GGX in alpha = roughness^2 space.
    let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.9);
    let t0 = normalize(cross(ref_up, n));
    let b0 = cross(n, t0);
    let ca = cos(aniso_rot);
    let sa = sin(aniso_rot);
    let tang = t0 * ca + b0 * sa;
    let bitang = -t0 * sa + b0 * ca;
    let use_aniso = abs(anisotropy) > 0.01 || shader_mode == 3;
    let aniso_k = select(anisotropy, 0.65, shader_mode == 3 && abs(anisotropy) <= 0.01);
    let alpha_base = roughness * roughness;
    let ax = clamp(alpha_base * (1.0 + aniso_k), 0.0016, 1.0);
    let ay = clamp(alpha_base * (1.0 - aniso_k), 0.0016, 1.0);

    // Dielectric F0 respects physical IOR.
    let f0_dielectric = pow((ior - 1.0) / (ior + 1.0), 2.0);
    let f0 = mix(vec3<f32>(f0_dielectric), albedo, metallic);

    var lo_diff = vec3<f32>(0.0);
    var lo_spec = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let l = u.lights[i];
        let kind = i32(l.pos_kind.w + 0.5);
        var l_dir = vec3<f32>(0.0, 0.0, 1.0);
        var atten: f32 = 1.0;

        if (kind == 0) {
            l_dir = normalize(-l.dir_size.xyz);
        } else {
            let to_light = l.pos_kind.xyz - in.world_pos;
            let dist = length(to_light);
            l_dir = to_light / max(dist, 1e-4);
            let soft = max(l.dir_size.w, radius * 0.5);
            atten = (radius * radius * 6.0) / (dist * dist + soft * soft);
            if (kind == 2) {
                let cos_ang = dot(-l_dir, normalize(l.dir_size.xyz));
                atten *= smoothstep(l.spot_area_gobo.x, l.spot_area_gobo.y, cos_ang);
            } else if (kind == 3) {
                let area_scale = clamp(sqrt(l.spot_area_gobo.z * l.extra.x), 0.25, 8.0);
                let disc_boost = select(1.0, 0.85, l.extra.y > 0.5);
                atten *= area_scale * disc_boost;
            }
        }
        atten *= eval_gobo(in.world_pos, l);

        let raw_ndl = dot(n, l_dir);
        let n_dot_l = max(raw_ndl, 0.0);
        var shadow: f32 = 1.0;
        if (i == shadow_idx && (n_dot_l > 0.0 || sss > 0.01 || shader_mode == 2)) {
            shadow = sample_shadow(in.world_pos, n, l_dir);
        }
        let radiance = l.color_intensity.rgb * (l.color_intensity.w * atten * shadow);

        // Subsurface wrap + backlight transmission honoring sss_radius (masked to dielectrics).
        if (sss > 0.01 || shader_mode == 2) {
            let sss_k = select(sss, max(sss, 0.65), shader_mode == 2) * (1.0 - metallic);
            let r_norm = clamp(sss_radius, 0.01, 10.0);
            let wrap = clamp((0.2 + 0.35 * r_norm) * sss_k, 0.05, 1.5);
            let wrap_ndl = max((raw_ndl + wrap) / (1.0 + wrap), 0.0);
            let back_pow = clamp(5.5 - r_norm * 0.45, 1.2, 6.0);
            let back_gain = clamp(0.45 + 0.45 * sqrt(r_norm), 0.35, 1.6);
            let back = pow(max(dot(v, -l_dir), 0.0), back_pow);
            lo_diff += sss_color * albedo * radiance * (wrap_ndl * (0.25 + 0.12 * sqrt(r_norm)) + back * back_gain) * sss_k;
        }

        if (n_dot_l <= 0.0) {
            continue;
        }

        let h_raw = v + l_dir;
        if (dot(h_raw, h_raw) < 1e-10) {
            continue;
        }
        let h = normalize(h_raw);
        let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
        let h_dot_v = clamp(dot(h, v), 0.0, 1.0);

        let d = select(
            distribution_ggx(n_dot_h, roughness),
            distribution_ggx_aniso(n_dot_h, dot(h, tang), dot(h, bitang), ax, ay),
            use_aniso
        );
        let g = geometry_smith(n_dot_v, n_dot_l, roughness);
        let f = fresnel_schlick(h_dot_v, f0);
        var spec = (d * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);

        var cc_atten: f32 = 1.0;
        if (clearcoat > 0.01) {
            let dc = distribution_ggx(n_dot_h, cc_rough);
            let gc = geometry_smith(n_dot_v, n_dot_l, cc_rough);
            let fc = fresnel_schlick(h_dot_v, vec3<f32>(0.04));
            cc_atten = 1.0 - clearcoat * fc.x;
            spec = spec * cc_atten + ((dc * gc * fc) / max(4.0 * n_dot_v * n_dot_l, 1e-4)) * clearcoat;
        }

        if (sheen > 0.01) {
            let inv = clamp(1.0 - n_dot_h, 0.0, 1.0);
            lo_diff += albedo * sheen * pow(inv, 4.0) * 0.65 * radiance * n_dot_l;
        }

        if (shader_mode == 5) {
            // Toon / cel-shaded stepped bands (P6-V: allows bands down to 2.0)
            let bands = select(clamp(s.shader_params.x, 2.0, 16.0), 3.0, s.shader_params.x < 0.5);
            let stepped = floor(n_dot_l * bands + 0.35) / bands;
            let spec_step = select(0.0, 0.55, n_dot_h > 0.94);
            lo_diff += albedo * stepped * radiance * 0.9;
            lo_spec += vec3<f32>(spec_step) * radiance * 0.9;
        } else {
            let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic) * cc_atten;
            lo_diff += (kd * albedo / PI) * radiance * n_dot_l;
            lo_spec += spec * radiance * n_dot_l;
        }
    }

    let hemi = n.z * 0.5 + 0.5;
    let sky_s = max(u.backdrop_a.w, 0.0);
    let r = reflect(-v, n);
    let f_env = fresnel_schlick_roughness(n_dot_v, f0, roughness);
    var amb_irrad = mix(u.ambient.rgb * 0.45, u.ambient.rgb * 1.25, hemi) * (u.ambient.w * sky_s);
    if (u.env_params.x > 0.5 || u.env_params.w > 0.5) {
        amb_irrad = max(amb_irrad, studio_env(n, 0.95, light_count) * 0.45 * sky_s);
    }
    let amb_diff = amb_irrad * (vec3<f32>(1.0) - f_env) * albedo * (1.0 - metallic) * baked_ao;
    let env_spec = studio_env(r, roughness, light_count) * f_env * (1.0 - roughness * 0.55) * baked_ao;
    var cc_env = vec3<f32>(0.0);
    if (clearcoat > 0.01) {
        let f_cc = fresnel_schlick_roughness(n_dot_v, vec3<f32>(0.04), cc_rough);
        cc_env = studio_env(r, cc_rough, light_count) * f_cc * clearcoat * 0.6;
    }

    if (aov_mode == 1) {
        var out: FragOut;
        out.hdr = vec4<f32>(max(amb_diff + lo_diff, vec3<f32>(0.0)), 1.0);
        out.mask = vec4<f32>(is_fg, is_fg, is_fg, is_fg);
        return out;
    }
    if (aov_mode == 2) {
        var out: FragOut;
        out.hdr = vec4<f32>(max(env_spec + lo_spec + cc_env, vec3<f32>(0.0)), 1.0);
        out.mask = vec4<f32>(is_fg, is_fg, is_fg, is_fg);
        return out;
    }

    let lo = lo_diff + lo_spec;
    var color = amb_diff + env_spec + cc_env + lo + emissive + eval_caustics(in.world_pos, n);

    // Specialized lookdev modes with P6-V parameter fixes.
    if (shader_mode == 4) {
        // Hologram scanlines + Fresnel glow honoring material opacity & scanline_freq
        let h_freq = select(s.shader_params.x, shader_scale * 60.0, s.shader_params.x < 0.01);
        let scan = 0.55 + 0.45 * sin(in.world_pos.z * h_freq);
        let fres = pow(1.0 - n_dot_v, 2.2);
        let holo = mix(albedo, vec3<f32>(0.35, 0.95, 1.0), 0.5) * (0.45 + fres * 2.2) * scan;
        color = holo + emissive;
        opacity = clamp(opacity * (0.35 + fres * 1.25 * scan), 0.0, 0.98);
    } else if (shader_mode == 5) {
        // Ink silhouette outline rim honoring outline_color
        if (n_dot_v < 0.24) {
            color = s.outline_color;
        }
    } else if (shader_mode == 1 || transmission > 0.05) {
        // Refractive dielectric glass Fresnel + tinted transmission highlight
        let t_k = select(transmission, max(transmission, 0.9), shader_mode == 1);
        let fres = fresnel_schlick(n_dot_v, vec3<f32>(f0_dielectric)).x;
        let refract_tint = studio_env(refract(-v, n, 1.0 / ior), roughness * 0.5, light_count) * albedo;
        let glass_col = mix(refract_tint, studio_env(r, roughness * 0.35, light_count), clamp(fres * 1.4, 0.08, 0.95))
            + lo_spec + lo_diff * (1.0 - t_k) + emissive;
        color = mix(color, glass_col, t_k);
        let glass_op = clamp(mix(min(opacity, 0.45), 0.95, pow(1.0 - n_dot_v, 3.5) + fres * 0.4), 0.08, 0.98);
        opacity = mix(opacity, glass_op, t_k);
    }

    var alpha = opacity;
    if (opacity < 0.999 && shader_mode != 4 && shader_mode != 1 && transmission <= 0.05 && s.alpha_cutout < 0.5) {
        alpha = clamp(mix(opacity, 0.92, pow(1.0 - n_dot_v, 4.0)), 0.05, 0.98);
    }

    var out: FragOut;
    out.hdr = vec4<f32>(max(color, vec3<f32>(0.0)), alpha);
    out.mask = vec4<f32>(is_fg, is_fg, is_fg, is_fg * alpha);
    return out;
}

@fragment
fn fs_additive(in: VertOut, @builtin(front_facing) front_facing: bool) -> FragOut {
    let aov_mode = i32(u.backdrop_b.w + 0.5);
    if (aov_mode == 1 || aov_mode == 2 || aov_mode == 3) {
        discard;
    }
    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let n_dot_v = clamp(dot(n, v), 0.0, 1.0);
    let mat = materials[in.mat_idx];
    let albedo = mat.base_color_metallic.rgb;
    let emissive = mat.emissive_roughness.rgb;
    let opacity = clamp(mat.opt_params.z, 0.0, 1.0);
    let is_fg = in.misc.x;

    let em_mag = length(emissive);
    let edge_falloff = select(pow(n_dot_v, 1.8), 1.0, em_mag > 2.0);
    let glow = select(albedo * 0.55 + emissive, albedo * 0.85 + emissive, em_mag > 2.0);

    var out: FragOut;
    out.hdr = vec4<f32>(max(glow, vec3<f32>(0.0)), clamp(opacity * edge_falloff, 0.0, 1.0));
    out.mask = vec4<f32>(is_fg, is_fg, is_fg, is_fg * clamp(opacity, 0.0, 1.0));
    return out;
}
