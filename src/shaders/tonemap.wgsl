struct ToneParams {
    exposure: f32,
    bloom_strength: f32,
    white_balance_k: f32,
    vignette_strength: f32,
    vignette_radius: f32,
    chromatic_aberration: f32,
    film_grain: f32,
    lut_id: f32,            // 0=none, 1=noir, 2=matte, 3=teal_orange, 4=warm, 5=cool, 6=vintage
    color_grade: vec4<f32>, // rgb multiplier, w=transparent_bg (1.0 -> alpha composited on CPU readback via fg_mask in wgpu_render.rs)
    resolution: vec4<f32>,  // w, h, seed, 0
    cm_params: vec4<f32>,   // x=view_transform_id (0=filmic/aces, 1=agx, 2=standard, 3=raw), y=contrast_power, z=gamma, w=look_saturation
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

fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
         - 40.14 * x4 * x
         + 31.96 * x4
         - 6.868 * x2 * x
         + 0.4298 * x2
         + 0.1191 * x
         - 0.00232;
}

fn agx_tonemap(val_in: vec3<f32>) -> vec3<f32> {
    // Troy Sobotka's AgX Rec.709 inset matrix, log2 range, sigmoid curve, and outset matrix.
    let agx_inset = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297)
    );
    let agx_outset = mat3x3<f32>(
        vec3<f32>( 1.19687900, -0.05289685, -0.05297163),
        vec3<f32>(-0.09802088,  1.15190313, -0.09804345),
        vec3<f32>(-0.09902974, -0.09896118,  1.15107368)
    );
    let min_ev: f32 = -12.47393;
    let max_ev: f32 = 4.026069;
    var val = agx_inset * max(val_in, vec3<f32>(0.0));
    val = clamp(log2(max(val, vec3<f32>(1e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    val = (val - min_ev) / (max_ev - min_ev);
    val = clamp(agx_default_contrast_approx(val), vec3<f32>(0.0), vec3<f32>(1.0));
    val = max(agx_outset * val, vec3<f32>(0.0));
    return clamp(pow(val, vec3<f32>(2.2)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn dither(pos: vec2<f32>) -> f32 {
    return (fract(52.9829189 * fract(dot(pos, vec2<f32>(0.06711056, 0.00583715)))) - 0.5) / 255.0;
}

fn grain_hash(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + vec2<f32>(33.33));
    return fract((r.x + r.y) * r.x) * 2.0 - 1.0;
}

fn kelvin_rgb(k_in: f32) -> vec3<f32> {
    let t = clamp(k_in, 1500.0, 20000.0) / 100.0;
    var r = 1.0;
    var g = 1.0;
    var b = 1.0;
    if (t <= 66.0) {
        r = 1.0;
        g = clamp((99.4708 * log(max(t, 1.0)) - 161.1195) / 255.0, 0.0, 1.0);
        if (t <= 19.0) {
            b = 0.0;
        } else {
            b = clamp((138.5177 * log(max(t - 10.0, 1.0)) - 305.0448) / 255.0, 0.0, 1.0);
        }
    } else {
        r = clamp((329.6987 * pow(t - 60.0, -0.1332)) / 255.0, 0.0, 1.0);
        g = clamp((288.1222 * pow(t - 60.0, -0.0755)) / 255.0, 0.0, 1.0);
        b = 1.0;
    }
    return vec3<f32>(r, g, b);
}

fn apply_lut(c_in: vec3<f32>, id: i32) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (id == 1) {
        // Noir: high-contrast monochrome
        let m = clamp((luma - 0.5) * 1.38 + 0.48, 0.0, 1.0);
        return vec3<f32>(m, m * 0.99, m * 1.02);
    } else if (id == 2) {
        // Matte: lifted shadows & soft filmic rolloff
        return mix(vec3<f32>(0.06, 0.06, 0.07), c * 0.92 + vec3<f32>(0.04), 0.92);
    } else if (id == 3) {
        // Teal & orange split tone
        let shadows = vec3<f32>(0.02, 0.14, 0.22);
        let highlights = vec3<f32>(1.08, 0.86, 0.68);
        return mix(c * mix(vec3<f32>(0.78, 0.95, 1.12), vec3<f32>(1.12, 0.94, 0.76), smoothstep(0.2, 0.8, luma)),
                   mix(shadows, highlights, smoothstep(0.0, 1.0, luma)), 0.16);
    } else if (id == 4) {
        // Warm
        return c * vec3<f32>(1.08, 1.0, 0.88);
    } else if (id == 5) {
        // Cool
        return c * vec3<f32>(0.88, 0.97, 1.10);
    } else if (id == 6) {
        // Vintage sepia-fade
        let sep = vec3<f32>(
            dot(c, vec3<f32>(0.393, 0.769, 0.189)),
            dot(c, vec3<f32>(0.349, 0.686, 0.168)),
            dot(c, vec3<f32>(0.272, 0.534, 0.131))
        );
        return mix(c, sep, 0.55) * 0.94 + vec3<f32>(0.04, 0.03, 0.02);
    }
    return c;
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4<f32> {
    let dir = in.uv - vec2<f32>(0.5, 0.5);
    let dist = length(dir);
    let ca = tp.chromatic_aberration;

    var hdr: vec3<f32>;
    var bloom: vec3<f32>;
    if (ca > 0.0001) {
        let off = dir * ca * (0.4 + dist * 1.6);
        let uv_r = clamp(in.uv + off, vec2<f32>(0.0), vec2<f32>(1.0));
        let uv_b = clamp(in.uv - off, vec2<f32>(0.0), vec2<f32>(1.0));
        hdr = vec3<f32>(
            textureSample(hdr_tex, lin_sampler, uv_r).r,
            textureSample(hdr_tex, lin_sampler, in.uv).g,
            textureSample(hdr_tex, lin_sampler, uv_b).b
        );
        bloom = vec3<f32>(
            textureSample(bloom_tex, lin_sampler, uv_r).r,
            textureSample(bloom_tex, lin_sampler, in.uv).g,
            textureSample(bloom_tex, lin_sampler, uv_b).b
        );
    } else {
        hdr = textureSample(hdr_tex, lin_sampler, in.uv).rgb;
        bloom = textureSample(bloom_tex, lin_sampler, in.uv).rgb;
    }

    // White balance neutral at 6500 K (linearize sRGB Tanner-Helland approximation).
    var wb = vec3<f32>(1.0);
    if (abs(tp.white_balance_k - 6500.0) > 1.0) {
        let ref_lin = pow(max(kelvin_rgb(6500.0), vec3<f32>(0.001)), vec3<f32>(2.2));
        let cur_lin = pow(max(kelvin_rgb(tp.white_balance_k), vec3<f32>(0.05)), vec3<f32>(2.2));
        wb = ref_lin / cur_lin;
    }

    let combined = max((hdr + bloom * tp.bloom_strength) * tp.exposure * wb, vec3<f32>(0.0));
    let vt_id = i32(tp.cm_params.x + 0.5);
    var mapped: vec3<f32>;
    if (vt_id == 1) {
        mapped = agx_tonemap(combined);
    } else if (vt_id == 2) {
        mapped = clamp(combined, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (vt_id == 3) {
        mapped = clamp(combined, vec3<f32>(0.0), vec3<f32>(1.0));
    } else {
        mapped = aces_filmic(combined);
    }

    let contrast_p = max(tp.cm_params.y, 0.1);
    let gamma_v = max(tp.cm_params.z, 0.1);
    let look_sat = max(tp.cm_params.w, 0.0);
    if (abs(contrast_p - 1.0) > 0.001) {
        mapped = clamp(0.18 * pow(max(mapped / 0.18, vec3<f32>(0.0)), vec3<f32>(contrast_p)), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (abs(look_sat - 1.0) > 0.001) {
        let luma = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
        mapped = clamp(mix(vec3<f32>(luma), mapped, look_sat), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    mapped = mapped * tp.color_grade.rgb;

    if (tp.vignette_strength > 0.001) {
        let r = length((in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.35, 1.35));
        let vig = 1.0 - smoothstep(tp.vignette_radius * 0.45, tp.vignette_radius * 1.15, r) * tp.vignette_strength;
        mapped *= clamp(vig, 0.0, 1.0);
    }

    if (abs(gamma_v - 1.0) > 0.001) {
        mapped = pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / gamma_v));
    }

    var srgb = select(linear_to_srgb(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0))), clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vt_id == 3);
    if (vt_id != 3) {
        srgb = apply_lut(srgb, i32(tp.lut_id + 0.5));
    }
    if (tp.film_grain > 0.001) {
        let n = grain_hash(in.clip_pos.xy + vec2<f32>(tp.resolution.z * 1.7, tp.resolution.z * 3.1));
        srgb += vec3<f32>(n * tp.film_grain * 0.08);
    }
    srgb = clamp(srgb + vec3<f32>(dither(in.clip_pos.xy)), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(srgb, 1.0);
}
