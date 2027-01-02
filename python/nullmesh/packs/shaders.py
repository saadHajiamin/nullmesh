"""Shaders pack: advanced PBR, refractive, stylized, and weathering material modifiers."""

from __future__ import annotations

import json
import math

from ..registry import command

_SSS_PRESETS: dict[str, dict] = {
    "wax": {
        "base_color": [0.95, 0.86, 0.68],
        "sss_color": [1.0, 0.58, 0.25],
        "radius": 0.5,
        "roughness": 0.35,
    },
    "skin": {
        "base_color": [0.86, 0.64, 0.52],
        "sss_color": [0.95, 0.30, 0.20],
        "radius": 0.35,
        "roughness": 0.45,
    },
    "jade": {
        "base_color": [0.24, 0.62, 0.44],
        "sss_color": [0.30, 0.92, 0.52],
        "radius": 0.6,
        "roughness": 0.22,
    },
    "milk": {
        "base_color": [0.96, 0.95, 0.91],
        "sss_color": [1.0, 0.94, 0.82],
        "radius": 0.7,
        "roughness": 0.18,
    },
    "marble": {
        "base_color": [0.92, 0.90, 0.87],
        "sss_color": [0.95, 0.88, 0.78],
        "radius": 0.3,
        "roughness": 0.20,
    },
}


def _num(val, label: str, lo: float | None = None, hi: float | None = None, gt: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{label} must be finite, got {val!r}")
    if gt is not None and not (f > gt):
        raise ValueError(f"{label} must be > {gt}, got {val!r}")
    if lo is not None and f < lo:
        raise ValueError(f"{label} must be >= {lo}, got {val!r}")
    if hi is not None and f > hi:
        raise ValueError(f"{label} must be <= {hi}, got {val!r}")
    return f


def _bool(val, label: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{label} must be a boolean, got {val!r}")
    return val


def _vec3(val, label: str, lo: float = 0.0, hi: float = 100.0) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number tuple/list, got {val!r}")
    return [_num(c, f"{label}[{i}]", lo=lo, hi=hi) for i, c in enumerate(val)]


def _str_enum(val, label: str, choices: tuple[str, ...]) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{label} must be a string, got {val!r}")
    key = val.strip().lower()
    if key not in choices:
        raise ValueError(f"unknown {label} {val!r}; available: {', '.join(choices)}")
    return key


def _target(val) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"target must be a non-empty string, got {val!r}")
    return val


def _patch(ctx, target: str, payload: dict) -> None:
    ctx.scene.set_material_ext(target, json.dumps(payload))


def _merged_shader_params(ctx, target: str, index: int, value: float) -> list[float]:
    params = [0.0, 0.0, 0.0, 0.0]
    names = ctx.scene.names(target)
    if names:
        existing = ctx.scene.get_mesh(names[0])["material"].get("shader_params")
        if isinstance(existing, list) and len(existing) == 4:
            params = [float(x) for x in existing]
    params[index] = float(value)
    return params


@command("modifier")
def add_glass(
    ctx,
    target="all",
    ior=1.5,
    transmission=0.92,
    roughness=0.05,
    color=None,
    opacity=0.35,
    clearcoat=0.0,
):
    """Apply a physically based refractive glass shader without clobbering role or weathering."""
    tgt = _target(target)
    ior_f = _num(ior, "ior", lo=1.0, hi=3.0)
    trans_f = _num(transmission, "transmission", lo=0.0, hi=1.0)
    rough_f = _num(roughness, "roughness", lo=0.0, hi=1.0)
    op_f = _num(opacity, "opacity", lo=0.0, hi=1.0)
    cc_f = _num(clearcoat, "clearcoat", lo=0.0, hi=1.0)
    payload: dict = {
        "shader_mode": "glass",
        "ior": ior_f,
        "transmission": trans_f,
        "roughness": rough_f,
        "opacity": op_f,
        "metallic": 0.0,
        "clearcoat": cc_f,
        "subsurface": 0.0,
        "anisotropy": 0.0,
        "sheen": 0.0,
        "additive": False,
    }
    if color is not None:
        payload["base_color"] = _vec3(color, "color")
    _patch(ctx, tgt, payload)
    return {"type": "shader", "shader": "glass", "target": tgt, "ior": ior_f, "transmission": trans_f}


@command("modifier")
def add_subsurface(
    ctx,
    target="all",
    preset="wax",
    strength=0.75,
    color=None,
    sss_color=None,
    radius=None,
    roughness=None,
):
    """Apply translucent subsurface scattering (wax, skin, jade, milk, marble)."""
    tgt = _target(target)
    key = _str_enum(preset, "preset", tuple(_SSS_PRESETS.keys()))
    spec = _SSS_PRESETS[key]
    sss_f = _num(strength, "strength", lo=0.0, hi=1.0)
    rad_f = spec["radius"] if radius is None else _num(radius, "radius", lo=0.0, hi=10.0)
    rough_f = spec["roughness"] if roughness is None else _num(roughness, "roughness", lo=0.0, hi=1.0)
    base_c = list(spec["base_color"]) if color is None else _vec3(color, "color")
    scat_c = list(spec["sss_color"]) if sss_color is None else _vec3(sss_color, "sss_color")
    payload = {
        "shader_mode": "subsurface",
        "subsurface": sss_f,
        "subsurface_color": scat_c,
        "subsurface_radius": rad_f,
        "base_color": base_c,
        "roughness": rough_f,
        "metallic": 0.0,
        "transmission": 0.0,
        "opacity": 1.0,
        "clearcoat": 0.0,
        "anisotropy": 0.0,
        "sheen": 0.0,
        "additive": False,
    }
    _patch(ctx, tgt, payload)
    return {"type": "shader", "shader": "subsurface", "preset": key, "target": tgt, "strength": sss_f}


@command("modifier")
def add_anisotropic(
    ctx,
    target="all",
    anisotropy=0.75,
    rotation_deg=0.0,
    metallic=0.92,
    roughness=0.28,
    color=None,
):
    """Apply directional brushed anisotropic metallic sheen."""
    tgt = _target(target)
    aniso_f = _num(anisotropy, "anisotropy", lo=-1.0, hi=1.0)
    rot_f = _num(rotation_deg, "rotation_deg")
    metal_f = _num(metallic, "metallic", lo=0.0, hi=1.0)
    rough_f = _num(roughness, "roughness", lo=0.0, hi=1.0)
    payload: dict = {
        "shader_mode": "anisotropic",
        "anisotropy": aniso_f,
        "anisotropy_rotation": rot_f,
        "metallic": metal_f,
        "roughness": rough_f,
        "transmission": 0.0,
        "opacity": 1.0,
        "clearcoat": 0.0,
        "subsurface": 0.0,
        "sheen": 0.0,
        "additive": False,
    }
    if color is not None:
        payload["base_color"] = _vec3(color, "color")
    _patch(ctx, tgt, payload)
    return {
        "type": "shader",
        "shader": "anisotropic",
        "target": tgt,
        "anisotropy": aniso_f,
        "rotation_deg": rot_f,
    }


@command("modifier")
def add_hologram(
    ctx,
    target="all",
    color=(0.15, 0.90, 1.0),
    scanline_freq=60.0,
    emissive_strength=1.8,
    opacity=0.45,
    additive=False,
):
    """Apply a scanline Fresnel hologram shader (defaults to alpha path so WGSL scanlines run)."""
    tgt = _target(target)
    col = _vec3(color, "color")
    freq = _num(scanline_freq, "scanline_freq", gt=0.0, hi=60000.0)
    em_f = _num(emissive_strength, "emissive_strength", lo=0.0, hi=1000.0)
    op_f = _num(opacity, "opacity", lo=0.0, hi=1.0)
    add_b = _bool(additive, "additive")
    # pbr.wgsl computes scanlines using world_pos.z * shader_scale * 60.0.
    shader_scale = max(min(freq / 60.0, 1000.0), 1e-4)
    params = _merged_shader_params(ctx, tgt, 0, freq)
    payload = {
        "shader_mode": "hologram",
        "base_color": col,
        "emissive_color": col,
        "emissive_strength": em_f,
        "opacity": op_f,
        "additive": add_b,
        "transmission": 0.0,
        "clearcoat": 0.0,
        "subsurface": 0.0,
        "anisotropy": 0.0,
        "sheen": 0.0,
        "shader_scale": shader_scale,
        "shader_params": params,
    }
    _patch(ctx, tgt, payload)
    return {
        "type": "shader",
        "shader": "hologram",
        "target": tgt,
        "scanline_freq": freq,
        "emissive_strength": em_f,
    }


@command("modifier")
def add_toon_shader(
    ctx,
    target="all",
    bands=3.0,
    color=None,
    outline_color=(0.02, 0.02, 0.03),
    roughness=0.55,
):
    """Apply stepped cel shading with silhouette ink outlines."""
    tgt = _target(target)
    bands_f = _num(bands, "bands", lo=2.0, hi=16.0)
    outline_c = _vec3(outline_color, "outline_color")
    rough_f = _num(roughness, "roughness", lo=0.0, hi=1.0)
    params = _merged_shader_params(ctx, tgt, 0, bands_f)
    payload: dict = {
        "shader_mode": "toon",
        "shader_params": params,
        "outline_color": outline_c,
        "roughness": rough_f,
        "metallic": 0.0,
        "transmission": 0.0,
        "opacity": 1.0,
        "clearcoat": 0.0,
        "subsurface": 0.0,
        "anisotropy": 0.0,
        "sheen": 0.0,
        "additive": False,
    }
    if color is not None:
        payload["base_color"] = _vec3(color, "color")
    _patch(ctx, tgt, payload)
    return {"type": "shader", "shader": "toon", "target": tgt, "bands": bands_f}


@command("modifier")
def add_edge_wear(
    ctx,
    target="all",
    amount=0.65,
    wear_color=(0.76, 0.78, 0.80),
    roughness=None,
    scale=None,
):
    """Layer procedural scratched edge-wear masking onto sharp edges."""
    tgt = _target(target)
    amt = _num(amount, "amount", lo=0.0, hi=1.0)
    wc = _vec3(wear_color, "wear_color")
    payload: dict = {"edge_wear": amt, "wear_color": wc}
    if roughness is not None:
        payload["roughness"] = _num(roughness, "roughness", lo=0.0, hi=1.0)
    if scale is not None:
        payload["shader_scale"] = _num(scale, "scale", gt=0.0, hi=1000.0)
    _patch(ctx, tgt, payload)
    return {"type": "shader", "overlay": "edge_wear", "target": tgt, "amount": amt}


@command("modifier")
def add_grime(
    ctx,
    target="all",
    amount=0.65,
    ao=None,
    roughness=None,
    scale=None,
):
    """Layer ambient-occlusion crevice dirt onto the target material."""
    tgt = _target(target)
    amt = _num(amount, "amount", lo=0.0, hi=1.0)
    effective = amt
    ao_f = None
    if ao is not None:
        ao_f = _num(ao, "ao", lo=0.0, hi=1.0)
        effective = max(0.0, min(1.0, amt * ao_f))
    payload: dict = {"grime": effective}
    if roughness is not None:
        payload["roughness"] = _num(roughness, "roughness", lo=0.0, hi=1.0)
    if scale is not None:
        payload["shader_scale"] = _num(scale, "scale", gt=0.0, hi=1000.0)
    _patch(ctx, tgt, payload)
    out = {"type": "shader", "overlay": "grime", "target": tgt, "amount": effective}
    if ao_f is not None:
        out["ao"] = ao_f
    return out


@command("modifier")
def add_rust(
    ctx,
    target="all",
    amount=0.6,
    color=None,
    roughness=None,
    scale=None,
):
    """Layer procedural oxidation and rust patina onto metallic surfaces."""
    tgt = _target(target)
    amt = _num(amount, "amount", lo=0.0, hi=1.0)
    payload: dict = {"rust": amt}
    if color is not None:
        payload["rust_color"] = _vec3(color, "color")
    if roughness is not None:
        payload["roughness"] = _num(roughness, "roughness", lo=0.0, hi=1.0)
    if scale is not None:
        payload["shader_scale"] = _num(scale, "scale", gt=0.0, hi=1000.0)
    _patch(ctx, tgt, payload)
    return {"type": "shader", "overlay": "rust", "target": tgt, "amount": amt}
