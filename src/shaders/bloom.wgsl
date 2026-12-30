struct BloomParams {
    direction: vec2<f32>, // (1,0) horizontal or (0,1) vertical
    inv_size: vec2<f32>,
    params: vec4<f32>,    // x = threshold, y = enabled (1/0), z/w = reserved
};

@group(0) @binding(0)
var<uniform> p: BloomParams;

@group(0) @binding(1)
var src_tex: texture_2d<f32>;

@group(0) @binding(2)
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

@fragment
fn fs_bright(in: Out) -> @location(0) vec4<f32> {
    if (p.params.y < 0.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let col = textureSample(src_tex, lin_sampler, in.uv).rgb;
    let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let threshold = max(p.params.x, 0.0);
    let contrib = max(lum - threshold, 0.0) / max(lum, 1e-4);
    let bright = min(col * contrib, vec3<f32>(16.0));
    return vec4<f32>(bright, 1.0);
}

@fragment
fn fs_blur(in: Out) -> @location(0) vec4<f32> {
    if (p.params.y < 0.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let step_uv = p.direction * p.inv_size * 1.5;
    var weights = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    var acc = textureSample(src_tex, lin_sampler, in.uv).rgb * weights[0];
    for (var i: i32 = 1; i < 5; i = i + 1) {
        let off = step_uv * f32(i);
        acc += textureSample(src_tex, lin_sampler, in.uv + off).rgb * weights[i];
        acc += textureSample(src_tex, lin_sampler, in.uv - off).rgb * weights[i];
    }
    return vec4<f32>(acc, 1.0);
}
