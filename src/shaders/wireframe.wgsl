struct WireUniform {
    view_proj: mat4x4<f32>,
    line_color: vec4<f32>, // rgb, w=line_width_px
    params: vec4<f32>,     // x=shaded (1/0), y=bg_r, z=bg_g, w=bg_b
};

@group(0) @binding(0)
var<uniform> wu: WireUniform;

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
    @location(0) world_normal: vec3<f32>,
    @location(1) bary: vec3<f32>,
    @location(2) is_fg: f32,
};

@vertex
fn vs_main(v: VertIn, @builtin(vertex_index) vid: u32) -> VertOut {
    var out: VertOut;
    out.clip_pos = wu.view_proj * vec4<f32>(v.pos, 1.0);
    out.world_normal = v.normal;
    let c = vid % 3u;
    out.bary = vec3<f32>(
        select(0.0, 1.0, c == 0u),
        select(0.0, 1.0, c == 1u),
        select(0.0, 1.0, c == 2u)
    );
    out.is_fg = v.is_fg;
    return out;
}

@fragment
fn fs_main(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let fw = max(fwidth(in.bary), vec3<f32>(1e-6));
    let lw = max(wu.line_color.w, 0.5);
    let d = smoothstep(vec3<f32>(0.0), fw * lw, in.bary);
    let edge = 1.0 - min(min(d.x, d.y), d.z);

    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }
    let key = normalize(vec3<f32>(-0.5, -0.6, 0.75));
    let shade = 0.24 + 0.62 * max(dot(n, key), 0.0) + 0.14 * (n.z * 0.5 + 0.5);
    let base_shaded = vec3<f32>(0.18, 0.20, 0.24) * shade;
    let base_flat = wu.params.yzw;
    let base = select(base_flat, base_shaded, wu.params.x > 0.5);
    let col = mix(base, wu.line_color.rgb, clamp(edge, 0.0, 1.0));
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), in.is_fg);
}
