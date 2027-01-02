struct DofParams {
    inv_proj: mat4x4<f32>,
    params: vec4<f32>,   // x=enabled, y=focus_distance, z=aperture_fstop, w=max_blur_px
    inv_size: vec4<f32>, // x=1/w, y=1/h, z=w, w=h
};

@group(0) @binding(0)
var<uniform> d: DofParams;

@group(0) @binding(1)
var hdr_tex: texture_2d<f32>;

@group(0) @binding(2)
var depth_tex: texture_depth_2d;

@group(0) @binding(3)
var lin_sampler: sampler;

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
    let q = pos[idx];
    var out: Out;
    out.clip_pos = vec4<f32>(q, 0.0, 1.0);
    out.uv = vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
    return out;
}

fn linear_depth(uv: vec2<f32>, px: vec2<i32>) -> f32 {
    let z = textureLoad(depth_tex, px, 0);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    let vp = d.inv_proj * ndc;
    return -vp.z / max(vp.w, 1e-6);
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(i32(d.inv_size.z), i32(d.inv_size.w));
    let px = clamp(vec2<i32>(i32(in.clip_pos.x), i32(in.clip_pos.y)), vec2<i32>(0), dims - vec2<i32>(1));
    let center = textureLoad(hdr_tex, px, 0).rgb;
    if (d.params.x < 0.5) {
        return vec4<f32>(center, 1.0);
    }

    let c_depth = linear_depth(in.uv, px);
    let focus_d = max(d.params.y, 0.05);
    let fstop = max(d.params.z, 0.7);
    let coc = clamp(abs(c_depth - focus_d) / max(c_depth, 1e-4) * (4.0 / fstop) * d.params.w * 0.35, 0.0, d.params.w);
    if (coc < 0.25) {
        return vec4<f32>(center, 1.0);
    }

    var taps = array<vec2<f32>, 12>(
        vec2<f32>(-0.326, -0.406),
        vec2<f32>(-0.840, -0.074),
        vec2<f32>(-0.696,  0.457),
        vec2<f32>(-0.203,  0.621),
        vec2<f32>( 0.962, -0.195),
        vec2<f32>( 0.473, -0.480),
        vec2<f32>( 0.519,  0.767),
        vec2<f32>( 0.185, -0.893),
        vec2<f32>( 0.507,  0.064),
        vec2<f32>( 0.896,  0.412),
        vec2<f32>(-0.322, -0.933),
        vec2<f32>(-0.792, -0.598)
    );
    var acc = center;
    var wsum: f32 = 1.0;
    for (var i = 0; i < 12; i = i + 1) {
        let suv = clamp(in.uv + taps[i] * coc * d.inv_size.xy, vec2<f32>(0.0), vec2<f32>(1.0));
        let spx = clamp(vec2<i32>(i32(suv.x * d.inv_size.z), i32(suv.y * d.inv_size.w)), vec2<i32>(0), dims - vec2<i32>(1));
        let s_depth = linear_depth(suv, spx);
        let s_coc = clamp(abs(s_depth - focus_d) / max(s_depth, 1e-4) * (4.0 / fstop) * d.params.w * 0.35, 0.0, d.params.w);
        let wt = select(clamp((s_coc + 0.5) / (coc + 0.5), 0.15, 1.0), 0.0, s_depth < c_depth && s_coc < 0.5);
        acc += textureSampleLevel(hdr_tex, lin_sampler, suv, 0.0).rgb * wt;
        wsum += wt;
    }
    return vec4<f32>(acc / wsum, 1.0);
}
