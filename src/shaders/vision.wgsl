struct VisionUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    params: vec4<f32>, // x = near, y = far, z = invert (1/0), w = mode (0=depth, 1=cam_nrm, 2=world_nrm, 3=id_mask)
};

@group(0) @binding(0)
var<uniform> vu: VisionUniform;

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
    @location(0) view_depth: f32,
    @location(1) world_normal: vec3<f32>,
    @location(2) base_color: vec3<f32>,
    @location(3) is_fg: f32,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var out: VertOut;
    let wp = vec4<f32>(v.pos, 1.0);
    out.clip_pos = vu.view_proj * wp;
    let vp = vu.view * wp;
    out.view_depth = -vp.z;
    out.world_normal = v.normal;
    out.base_color = v.base_color;
    out.is_fg = v.is_fg;
    return out;
}

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let mode = i32(vu.params.w + 0.5);
    if (mode == 0) {
        let near_d = vu.params.x;
        let far_d = max(vu.params.y, near_d + 1e-5);
        let t = clamp((in.view_depth - near_d) / (far_d - near_d), 0.0, 1.0);
        let g = select(t, 1.0 - t, vu.params.z > 0.5);
        return vec4<f32>(g, g, g, in.is_fg);
    }

    if (mode == 3) {
        return vec4<f32>(clamp(in.base_color, vec3<f32>(0.0), vec3<f32>(1.0)), in.is_fg);
    }

    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }
    if (mode == 1) {
        n = normalize((vu.view * vec4<f32>(n, 0.0)).xyz);
    }
    let enc = clamp(n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(enc, in.is_fg);
}
