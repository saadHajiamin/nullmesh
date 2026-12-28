const PI: f32 = 3.14159265359;

struct GpuLight {
    pos_kind: vec4<f32>,        // xyz = position, w = kind (0=dir, 1=point, 2=spot, 3=area)
    dir_size: vec4<f32>,        // xyz = aim direction (from light toward scene), w = size
    color_intensity: vec4<f32>, // rgb = color, w = intensity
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
};

@group(0) @binding(0)
var<uniform> u: SceneUniform;

@group(0) @binding(1)
var shadow_map: texture_depth_2d;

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
    let ndc = vec4<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, 1.0, 1.0);
    let wp = u.inv_view_proj * ndc;
    let dir = normalize(wp.xyz / wp.w - u.cam_pos.xyz);

    // Subtle dark studio cyclorama gradient + vignette so rim lights pop cleanly.
    let horizon = clamp(1.0 - abs(dir.z), 0.0, 1.0);
    let zenith = clamp(dir.z * 0.5 + 0.5, 0.0, 1.0);
    let base = u.bg_color.rgb;
    var col = mix(base * 0.65, base * 1.45, zenith * 0.6 + 0.25);
    col += u.ambient.rgb * (u.ambient.w * 0.09) * pow(horizon, 3.0);

    // Subtle backlight atmospheric halo from non-shadow rim lights.
    let light_count = u32(u.bg_color.w + 0.5);
    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let l = u.lights[i];
        let to_l = normalize(-l.dir_size.xyz);
        let align = max(dot(dir, to_l), 0.0);
        col += l.color_intensity.rgb * l.color_intensity.w * pow(align, 10.0) * 0.025;
    }

    let centered = (in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.4, 1.25);
    let vig = 1.0 - clamp(dot(centered, centered) * 0.35, 0.0, 0.45);
    col *= vig;

    var out: FragOut;
    out.hdr = vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
    out.mask = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
}

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) is_fg: f32,
    @location(2) normal: vec3<f32>,
    @location(3) roughness: f32,
    @location(4) base_color: vec3<f32>,
    @location(5) metallic: f32,
    @location(6) emissive: vec3<f32>,
    @location(7) opacity: f32,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) base_color: vec3<f32>,
    @location(3) emissive: vec3<f32>,
    @location(4) params: vec4<f32>, // x=roughness, y=metallic, z=opacity, w=is_fg
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var out: VertOut;
    out.clip_pos = u.view_proj * vec4<f32>(v.pos, 1.0);
    out.world_pos = v.pos;
    out.world_normal = v.normal;
    out.base_color = v.base_color;
    out.emissive = v.emissive;
    out.params = vec4<f32>(v.roughness, v.metallic, v.opacity, v.is_fg);
    return out;
}

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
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

fn studio_env(r: vec3<f32>, roughness: f32, light_count: u32) -> vec3<f32> {
    let up = clamp(r.z * 0.5 + 0.5, 0.0, 1.0);
    let floor_col = u.ambient.rgb * (u.ambient.w * 0.35);
    let horizon_col = mix(u.bg_color.rgb * 1.8, u.ambient.rgb * (u.ambient.w * 1.15), 0.65);
    let sky_col = u.ambient.rgb * (u.ambient.w * 2.2) + vec3<f32>(0.04, 0.05, 0.07);
    var env = mix(floor_col, horizon_col, smoothstep(0.0, 0.52, up));
    env = mix(env, sky_col, smoothstep(0.48, 1.0, up));

    // Softbox strip reflection directly from the active studio lights.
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

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> FragOut {
    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let n_dot_v = max(dot(n, v), 1e-4);

    let roughness = clamp(in.params.x, 0.04, 1.0);
    let metallic = clamp(in.params.y, 0.0, 1.0);
    let opacity = clamp(in.params.z, 0.0, 1.0);
    let is_fg = in.params.w;

    let albedo = in.base_color;
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let light_count = u32(u.bg_color.w + 0.5);
    let shadow_idx = u32(u.shadow_params.z + 0.5);
    let radius = max(u.shadow_params.w, 1e-4);

    var lo = vec3<f32>(0.0);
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
                atten *= smoothstep(0.62, 0.90, cos_ang);
            }
        }

        let n_dot_l = max(dot(n, l_dir), 0.0);
        if (n_dot_l <= 0.0) {
            continue;
        }
        var shadow: f32 = 1.0;
        if (i == shadow_idx) {
            shadow = sample_shadow(in.world_pos, n, l_dir);
        }

        let h = normalize(v + l_dir);
        let n_dot_h = max(dot(n, h), 0.0);
        let h_dot_v = max(dot(h, v), 0.0);

        let d = distribution_ggx(n_dot_h, roughness);
        let g = geometry_smith(n_dot_v, n_dot_l, roughness);
        let f = fresnel_schlick(h_dot_v, f0);
        let spec = (d * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
        let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
        let radiance = l.color_intensity.rgb * (l.color_intensity.w * atten * shadow);
        lo += (kd * albedo / PI + spec) * radiance * n_dot_l;
    }

    // Hemisphere diffuse ambient + procedural studio softbox specular reflection.
    let hemi = n.z * 0.5 + 0.5;
    let amb_diff = mix(u.ambient.rgb * 0.45, u.ambient.rgb * 1.25, hemi)
        * u.ambient.w * albedo * (1.0 - metallic);
    let r = reflect(-v, n);
    let f_env = fresnel_schlick_roughness(n_dot_v, f0, roughness);
    let env_spec = studio_env(r, roughness, light_count) * f_env * (1.0 - roughness * 0.55);

    var color = amb_diff + env_spec + lo + in.emissive;

    // Ground plane gently fades into backdrop near its outer perimeter so no hard square edge shows.
    var alpha = opacity;
    if (opacity < 0.999) {
        // Glass / translucent Fresnel boost at grazing angles.
        alpha = clamp(mix(opacity, 0.92, pow(1.0 - n_dot_v, 4.0)), 0.05, 0.98);
    }

    var out: FragOut;
    out.hdr = vec4<f32>(max(color, vec3<f32>(0.0)), alpha);
    out.mask = vec4<f32>(is_fg, is_fg, is_fg, is_fg);
    return out;
}

@fragment
fn fs_additive(in: VertOut, @builtin(front_facing) front_facing: bool) -> FragOut {
    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let n_dot_v = max(dot(n, v), 0.0);
    let opacity = clamp(in.params.z, 0.0, 1.0);
    let is_fg = in.params.w;

    // Soft volumetric falloff on low-emission shafts/particles; crisp solid core on high-emission lasers.
    let em_mag = length(in.emissive);
    let edge_falloff = select(pow(n_dot_v, 1.8), 1.0, em_mag > 2.0);
    let glow = select(in.base_color * 0.55 + in.emissive, in.base_color * 0.85 + in.emissive, em_mag > 2.0);

    var out: FragOut;
    out.hdr = vec4<f32>(max(glow, vec3<f32>(0.0)), clamp(opacity * edge_falloff, 0.0, 1.0));
    out.mask = vec4<f32>(is_fg, is_fg, is_fg, is_fg * clamp(opacity, 0.0, 1.0));
    return out;
}
