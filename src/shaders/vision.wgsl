struct VisionUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    params: vec4<f32>, // x = near, y = far, z = invert (1/0), w = mode (0=depth8, 1=cam_nrm, 2=world_nrm, 3=id_mask, 4=tangent_nrm, 5=depth16_packed, 6=cryptomatte_idx24)
};

@group(0) @binding(0)
var<uniform> vu: VisionUniform;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) is_fg: f32,
    @location(2) normal: vec3<f32>,
    @location(3) mat_idx: u32,
    @location(4) uv: vec2<f32>,
    @location(5) ao_wear: vec2<f32>,
    @location(6) vcolor: vec3<f32>,    // id_color (mode 3) or tangent T (mode 4)
    @location(7) has_vcolor: f32,      // unused here
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) view_depth: f32,
    @location(1) world_normal: vec3<f32>,
    @location(2) vcolor: vec3<f32>,
    @location(3) is_fg: f32,
    @location(4) uv: vec2<f32>,
    @location(5) ao_wear: vec2<f32>,
    @location(6) @interpolate(flat) mat_idx: u32,
};

@vertex
fn vs_main(v: VertIn) -> VertOut {
    var out: VertOut;
    let wp = vec4<f32>(v.pos, 1.0);
    out.clip_pos = vu.view_proj * wp;
    let vp = vu.view * wp;
    out.view_depth = -vp.z;
    out.world_normal = v.normal;
    out.vcolor = v.vcolor;
    out.is_fg = v.is_fg;
    out.uv = v.uv;
    out.ao_wear = v.ao_wear;
    out.mat_idx = v.mat_idx;
    return out;
}

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let mode = i32(vu.params.w + 0.5);
    if (mode == 6) {
        let idx = in.mat_idx;
        let r = f32(idx & 255u) / 255.0;
        let g = f32((idx >> 8u) & 255u) / 255.0;
        let b = f32((idx >> 16u) & 255u) / 255.0;
        return vec4<f32>(r, g, b, in.is_fg);
    }
    if (mode == 0 || mode == 5) {
        let near_d = vu.params.x;
        let far_d = max(vu.params.y, near_d + 1e-5);
        let t = clamp((in.view_depth - near_d) / (far_d - near_d), 0.0, 1.0);
        let g = select(t, 1.0 - t, vu.params.z > 0.5);
        if (mode == 5) {
            let q = u32(clamp(g, 0.0, 1.0) * 65535.0 + 0.5);
            let hi = f32((q >> 8u) & 255u) / 255.0;
            let lo = f32(q & 255u) / 255.0;
            return vec4<f32>(hi, lo, 0.0, in.is_fg);
        }
        return vec4<f32>(g, g, g, in.is_fg);
    }

    if (mode == 3) {
        return vec4<f32>(clamp(in.vcolor, vec3<f32>(0.0), vec3<f32>(1.0)), in.is_fg);
    }

    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }
    if (mode == 1) {
        n = normalize((vu.view * vec4<f32>(n, 0.0)).xyz);
    } else if (mode == 4) {
        // Tangent-space normal: reconstruct geometric face normal (encoded in ao_wear.xy + mat_idx_f sign)
        // or use packed tangent `in.vcolor` and perpendicular bitangent.
        let nf = normalize(vec3<f32>(in.uv.x, in.uv.y, in.ao_wear.x));
        let face_n = select(-nf, nf, front_facing);
        let t = normalize(in.vcolor - face_n * dot(in.vcolor, face_n));
        let b = normalize(cross(face_n, t));
        n = normalize(vec3<f32>(dot(n, t), dot(n, b), dot(n, face_n)));
    }
    let enc = clamp(n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(enc, in.is_fg);
}
