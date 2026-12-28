struct ToneParams {
    exposure: f32,
    bloom_strength: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0)
var<uniform> tp: ToneParams;

@group(0) @binding(1)
var hdr_tex: texture_2d<f32>;

@group(0) @binding(2)
var bloom_tex: texture_2d<f32>;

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

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn dither(pos: vec2<f32>) -> f32 {
    return (fract(52.9829189 * fract(dot(pos, vec2<f32>(0.06711056, 0.00583715)))) - 0.5) / 255.0;
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_tex, lin_sampler, in.uv).rgb;
    let bloom = textureSample(bloom_tex, lin_sampler, in.uv).rgb;
    let combined = (hdr + bloom * tp.bloom_strength) * tp.exposure;
    let mapped = aces_filmic(max(combined, vec3<f32>(0.0)));
    let srgb = clamp(linear_to_srgb(mapped) + vec3<f32>(dither(in.clip_pos.xy)), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(srgb, 1.0);
}
