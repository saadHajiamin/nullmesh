"""Materials pack: 10 procedural WGSL surface shaders with ergonomic presets."""

from __future__ import annotations

import json
import math

from ..registry import command

_WOOD_PRESETS: dict[str, dict] = {
    "walnut": {"base": [0.32, 0.20, 0.12], "secondary": [0.14, 0.08, 0.04], "roughness": 0.48},
    "oak": {"base": [0.62, 0.45, 0.26], "secondary": [0.36, 0.23, 0.11], "roughness": 0.54},
    "charred": {"base": [0.09, 0.08, 0.075], "secondary": [0.03, 0.025, 0.025], "roughness": 0.72},
    "cherry": {"base": [0.54, 0.25, 0.16], "secondary": [0.27, 0.11, 0.06], "roughness": 0.42},
    "birch": {"base": [0.80, 0.68, 0.50], "secondary": [0.58, 0.46, 0.30], "roughness": 0.50},
    "mahogany": {"base": [0.38, 0.13, 0.09], "secondary": [0.18, 0.05, 0.03], "roughness": 0.38},
}

_CONCRETE_PRESETS: dict[str, dict] = {
    "poured": {"base": [0.50, 0.50, 0.49], "roughness": 0.80},
    "raw": {"base": [0.42, 0.42, 0.40], "roughness": 0.88},
    "dark": {"base": [0.22, 0.23, 0.24], "roughness": 0.78},
    "architectural": {"base": [0.62, 0.62, 0.60], "roughness": 0.70},
}

_MARBLE_PRESETS: dict[str, dict] = {
    "carrara": {"base": [0.88, 0.87, 0.85], "vein": [0.42, 0.44, 0.48]},
    "nero": {"base": [0.07, 0.075, 0.08], "vein": [0.82, 0.76, 0.62]},
    "emerald": {"base": [0.10, 0.26, 0.19], "vein": [0.76, 0.82, 0.74]},
    "calacatta": {"base": [0.92, 0.90, 0.86], "vein": [0.66, 0.52, 0.30]},
}

_BRICK_PRESETS: dict[str, dict] = {
    "red": {"base": [0.52, 0.19, 0.13], "mortar": [0.68, 0.65, 0.60]},
    "aged": {"base": [0.42, 0.24, 0.18], "mortar": [0.48, 0.46, 0.42]},
    "whitewashed": {"base": [0.78, 0.76, 0.72], "mortar": [0.58, 0.56, 0.53]},
    "slate": {"base": [0.22, 0.24, 0.27], "mortar": [0.44, 0.44, 0.45]},
}

_IRIDESCENT_PRESETS: dict[str, dict] = {
    "oil_slick": {"base": [0.10, 0.12, 0.18], "thickness": 2.2},
    "pearl": {"base": [0.90, 0.88, 0.92], "thickness": 1.3},
    "beetle": {"base": [0.08, 0.32, 0.20], "thickness": 3.0},
    "soap": {"base": [0.65, 0.78, 0.92], "thickness": 1.7},
}

_CHROME_PRESETS: dict[str, dict] = {
    "mirror": {"base": [0.92, 0.93, 0.95], "roughness": 0.04},
    "smoked": {"base": [0.36, 0.38, 0.42], "roughness": 0.06},
    "gold": {"base": [0.96, 0.76, 0.32], "roughness": 0.05},
    "rose_gold": {"base": [0.92, 0.62, 0.52], "roughness": 0.05},
    "titanium": {"base": [0.60, 0.58, 0.56], "roughness": 0.06},
}

_FABRIC_PRESETS: dict[str, dict] = {
    "velvet": {"base": [0.34, 0.09, 0.18], "secondary": [0.56, 0.18, 0.30], "sheen": 0.92, "roughness": 0.88},
    "denim": {"base": [0.16, 0.26, 0.44], "secondary": [0.36, 0.44, 0.58], "sheen": 0.55, "roughness": 0.84},
    "canvas": {"base": [0.66, 0.60, 0.48], "secondary": [0.54, 0.48, 0.38], "sheen": 0.40, "roughness": 0.90},
    "linen": {"base": [0.78, 0.74, 0.66], "secondary": [0.65, 0.60, 0.52], "sheen": 0.45, "roughness": 0.86},
    "wool": {"base": [0.32, 0.34, 0.36], "secondary": [0.46, 0.47, 0.49], "sheen": 0.70, "roughness": 0.92},
}

_PCB_PRESETS: dict[str, dict] = {
    "green": {"mask": [0.06, 0.34, 0.15], "trace": [0.86, 0.66, 0.32]},
    "black": {"mask": [0.05, 0.055, 0.06], "trace": [0.84, 0.68, 0.36]},
    "blue": {"mask": [0.06, 0.18, 0.46], "trace": [0.86, 0.74, 0.44]},
    "red": {"mask": [0.46, 0.07, 0.07], "trace": [0.88, 0.70, 0.34]},
    "purple": {"mask": [0.24, 0.08, 0.38], "trace": [0.86, 0.72, 0.38]},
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


_OPAQUE_RESET: dict = {
    "transmission": 0.0,
    "opacity": 1.0,
    "clearcoat": 0.0,
    "subsurface": 0.0,
    "anisotropy": 0.0,
    "sheen": 0.0,
    "additive": False,
}


def _apply(ctx, target: str, payload: dict, name: str, preset: str | None = None) -> dict:
    full_payload = {**_OPAQUE_RESET, **payload}
    ctx.scene.set_material_ext(target, json.dumps(full_payload))
    out = {"type": "material", "material": name, "target": target}
    if preset is not None:
        out["preset"] = preset
    return out


@command("modifier")
def mat_carbon_fiber(
    ctx,
    target="all",
    scale=1.0,
    color=(0.08, 0.085, 0.095),
    secondary_color=(0.24, 0.25, 0.27),
    clearcoat=0.9,
    roughness=0.22,
    metallic=0.15,
):
    """Apply procedural 2x2 diagonal twill carbon fiber with clearcoat."""
    tgt = _target(target)
    payload = {
        "shader_mode": "carbon_fiber",
        "shader_scale": _num(scale, "scale", gt=0.0, hi=1000.0),
        "base_color": _vec3(color, "color"),
        "secondary_color": _vec3(secondary_color, "secondary_color"),
        "clearcoat": _num(clearcoat, "clearcoat", lo=0.0, hi=1.0),
        "roughness": _num(roughness, "roughness", lo=0.0, hi=1.0),
        "metallic": _num(metallic, "metallic", lo=0.0, hi=1.0),
    }
    return _apply(ctx, tgt, payload, "carbon_fiber")


@command("modifier")
def mat_wood_grain(
    ctx,
    target="all",
    preset="walnut",
    scale=1.0,
    color=None,
    secondary_color=None,
    roughness=None,
    clearcoat=0.15,
):
    """Apply procedural wood grain (walnut, oak, charred, cherry, birch, mahogany)."""
    tgt = _target(target)
    key = _str_enum(preset, "preset", tuple(_WOOD_PRESETS.keys()))
    spec = _WOOD_PRESETS[key]
    payload = {
        "shader_mode": "wood_grain",
        "shader_scale": _num(scale, "scale", gt=0.0, hi=1000.0),
        "base_color": list(spec["base"]) if color is None else _vec3(color, "color"),
        "secondary_color": list(spec["secondary"]) if secondary_color is None else _vec3(secondary_color, "secondary_color"),
        "roughness": spec["roughness"] if roughness is None else _num(roughness, "roughness", lo=0.0, hi=1.0),
        "clearcoat": _num(clearcoat, "clearcoat", lo=0.0, hi=1.0),
        "metallic": 0.0,
    }
    return _apply(ctx, tgt, payload, "wood_grain", key)


@command("modifier")
def mat_concrete(
    ctx,
    target="all",
    preset="poured",
    scale=1.0,
    color=None,
    roughness=None,
):
    """Apply procedural poured matte concrete with aggregate pores."""
    tgt = _target(target)
    key = _str_enum(preset, "preset", tuple(_CONCRETE_PRESETS.keys()))
    spec = _CONCRETE_PRESETS[key]
    payload = {
        "shader_mode": "concrete",
        "shader_scale": _num(scale, "scale", gt=0.0, hi=1000.0),
        "base_color": list(spec["base"]) if color is None else _vec3(color, "color"),
        "roughness": spec["roughness"] if roughness is None else _num(roughness, "roughness", lo=0.0, hi=1.0),
        "metallic": 0.0,
    }
    return _apply(ctx, tgt, payload, "concrete", key)


@command("modifier")
def mat_marble(
    ctx,
    target="all",
    preset="carrara",
    scale=1.0,
    color=None,
    vein_color=None,
    roughness=0.14,
    clearcoat=0.65,
):
    """Apply polished veined stone marble (carrara, nero, emerald, calacatta)."""
    tgt = _target(target)
    key = _str_enum(preset, "preset", tuple(_MARBLE_PRESETS.keys()))
    spec = _MARBLE_PRESETS[key]
    payload = {
        "shader_mode": "marble",
        "shader_scale": _num(scale, "scale", gt=0.0, hi=1000.0),
        "base_color": list(spec["base"]) if color is None else _vec3(color, "color"),
        "secondary_color": list(spec["vein"]) if vein_color is None else _vec3(vein_color, "vein_color"),
        "roughness": _num(roughness, "roughness", lo=0.0, hi=1.0),
        "clearcoat": _num(clearcoat, "clearcoat", lo=0.0, hi=1.0),
        "metallic": 0.0,
    }
    return _apply(ctx, tgt, payload, "marble", key)


@command("modifier")
def mat_brick_wall(
    ctx,
    target="all",
    preset="red",
    scale=1.0,
    color=None,
    mortar_color=None,
    roughness=0.82,
):
    """Apply running-bond masonry brick with recessed mortar lines."""
    tgt = _target(target)
    key = _str_enum(preset, "preset", tuple(_BRICK_PRESETS.keys()))
    spec = _BRICK_PRESETS[key]
    payload = {
        "shader_mode": "brick_wall",
        "shader_scale": _num(scale, "scale", gt=0.0, hi=1000.0),
        "base_color": list(spec["base"]) if color is None else _vec3(color, "color"),
        "secondary_color": list(spec["mortar"]) if mortar_color is None else _vec3(mortar_color, "mortar_color"),
        "roughness": _num(roughness, "roughness", lo=0.0, hi=1.0),
        "metallic": 0.0,
    }
    return _apply(ctx, tgt, payload, "brick_wall", key)


@command("modifier")
def mat_iridescent(
    ctx,
    target="all",
    preset="oil_slick",
    scale=1.0,
    thickness=None,
    color=None,
    roughness=0.14,
    clearcoat=0.85,
    metallic=0.65,
):
    """Apply angle-dependent thin-film iridescent oil-slick or pearl sheen."""
    tgt = _target(target)
    key = _str_enum(preset, "preset", tuple(_IRIDESCENT_PRESETS.keys()))
    spec = _IRIDESCENT_PRESETS[key]
    thick = spec["thickness"] if thickness is None else _num(thickness, "thickness", gt=0.0, hi=20.0)
    payload = {
        "shader_mode": "iridescent",
        "shader_scale": _num(scale, "scale", gt=0.0, hi=1000.0),
        "shader_params": [thick, 0.0, 0.0, 0.0],
        "base_color": list(spec["base"]) if color is None else _vec3(color, "color"),
        "roughness": _num(roughness, "roughness", lo=0.0, hi=1.0),
        "clearcoat": _num(clearcoat, "clearcoat", lo=0.0, hi=1.0),
        "metallic": _num(metallic, "metallic", lo=0.0, hi=1.0),
    }
    return _apply(ctx, tgt, payload, "iridescent", key)


@command("modifier")
def mat_chrome(
    ctx,
    target="all",
    preset="mirror",
    color=None,
    roughness=None,
    metallic=0.99,
):
    """Apply mirror-finish reflective chrome metal (mirror, smoked, gold, rose_gold, titanium)."""
    tgt = _target(target)
    key = _str_enum(preset, "preset", tuple(_CHROME_PRESETS.keys()))
    spec = _CHROME_PRESETS[key]
    payload = {
        "shader_mode": "chrome",
        "base_color": list(spec["base"]) if color is None else _vec3(color, "color"),
        "roughness": spec["roughness"] if roughness is None else _num(roughness, "roughness", lo=0.0, hi=1.0),
        "metallic": _num(metallic, "metallic", lo=0.0, hi=1.0),
    }
    return _apply(ctx, tgt, payload, "chrome", key)


@command("modifier")
def mat_fabric_weave(
    ctx,
    target="all",
    preset="velvet",
    scale=1.0,
    color=None,
    secondary_color=None,
    sheen=None,
    roughness=None,
):
    """Apply micro-woven fabric (velvet, denim, canvas, linen, wool)."""
    tgt = _target(target)
    key = _str_enum(preset, "preset", tuple(_FABRIC_PRESETS.keys()))
    spec = _FABRIC_PRESETS[key]
    payload = {
        "shader_mode": "fabric_weave",
        "shader_scale": _num(scale, "scale", gt=0.0, hi=1000.0),
        "base_color": list(spec["base"]) if color is None else _vec3(color, "color"),
        "secondary_color": list(spec["secondary"]) if secondary_color is None else _vec3(secondary_color, "secondary_color"),
        "sheen": spec["sheen"] if sheen is None else _num(sheen, "sheen", lo=0.0, hi=1.0),
        "roughness": spec["roughness"] if roughness is None else _num(roughness, "roughness", lo=0.0, hi=1.0),
        "metallic": 0.0,
    }
    return _apply(ctx, tgt, payload, "fabric_weave", key)


@command("modifier")
def mat_wet_asphalt(
    ctx,
    target="all",
    scale=1.0,
    wetness=0.7,
    color=(0.11, 0.11, 0.12),
    roughness=0.78,
):
    """Apply dark rough asphalt with procedural glossy wet puddles."""
    tgt = _target(target)
    payload = {
        "shader_mode": "wet_asphalt",
        "shader_scale": _num(scale, "scale", gt=0.0, hi=1000.0),
        "wetness": _num(wetness, "wetness", lo=0.0, hi=1.0),
        "base_color": _vec3(color, "color"),
        "roughness": _num(roughness, "roughness", lo=0.0, hi=1.0),
        "metallic": 0.0,
    }
    return _apply(ctx, tgt, payload, "wet_asphalt")


@command("modifier")
def mat_circuit_board(
    ctx,
    target="all",
    preset="green",
    scale=1.0,
    mask_color=None,
    trace_color=None,
    clearcoat=0.6,
    roughness=0.28,
):
    """Apply procedural solder-mask PCB shader with copper traces and via pads."""
    tgt = _target(target)
    key = _str_enum(preset, "preset", tuple(_PCB_PRESETS.keys()))
    spec = _PCB_PRESETS[key]
    payload = {
        "shader_mode": "circuit_board",
        "shader_scale": _num(scale, "scale", gt=0.0, hi=1000.0),
        "base_color": list(spec["mask"]) if mask_color is None else _vec3(mask_color, "mask_color"),
        "secondary_color": list(spec["trace"]) if trace_color is None else _vec3(trace_color, "trace_color"),
        "clearcoat": _num(clearcoat, "clearcoat", lo=0.0, hi=1.0),
        "roughness": _num(roughness, "roughness", lo=0.0, hi=1.0),
    }
    return _apply(ctx, tgt, payload, "circuit_board", key)
