"""Camera & Post-Processing pack: DOF, handheld shake, bloom, vignette, CA, grain, LUT, backdrop."""

from __future__ import annotations

import json
import math
import random

from ..registry import command

_LUTS = ("none", "noir", "matte", "teal_orange", "warm", "cool", "vintage")
_BACKDROPS = ("cyclorama", "gradient", "solid", "transparent", "starfield")
_BACKDROP_DEFAULTS: dict[str, tuple[list[float], list[float]]] = {
    "cyclorama": ([0.02, 0.025, 0.035], [0.08, 0.11, 0.16]),
    "gradient": ([0.03, 0.04, 0.06], [0.16, 0.22, 0.34]),
    "solid": ([0.02, 0.02, 0.025], [0.02, 0.02, 0.025]),
    "transparent": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
    "starfield": ([0.01, 0.012, 0.028], [0.06, 0.09, 0.22]),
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


def _int_nonneg(val, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {val!r}")
    return val


def _bool(val, label: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{label} must be a boolean, got {val!r}")
    return val


def _vec3(val, label: str, lo: float | None = None, hi: float | None = None) -> list[float]:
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


@command("lookdev")
def set_dof(ctx, focus_target=None, focus_distance=None, aperture_fstop=2.8, enabled=True):
    """Enable physical depth-of-field blur locked onto a part or explicit focus distance."""
    en = _bool(enabled, "enabled")
    fstop = _num(aperture_fstop, "aperture_fstop", lo=0.7, hi=32.0)
    payload: dict = {"dof_enabled": en, "aperture_fstop": fstop}
    if focus_target is not None:
        if not isinstance(focus_target, str) or not focus_target.strip():
            raise ValueError(f"focus_target must be a non-empty string, got {focus_target!r}")
        if len(ctx.scene) > 0:
            ctx.scene.names(focus_target)  # raises if missing
        payload["focus_target"] = focus_target
        if focus_distance is None:
            payload["focus_distance"] = None
    if focus_distance is not None:
        payload["focus_distance"] = _num(focus_distance, "focus_distance", gt=0.0)
        if focus_target is None:
            payload["focus_target"] = None
    ctx.scene.set_camera_ext(json.dumps(payload))


@command("lookdev")
def add_camera_shake(ctx, amplitude=0.04, frequency=6.0, seed=42, offset=None, rot_deg=None):
    """Apply subtle deterministic handheld micro-displacement and store motion track metadata."""
    amp = _num(amplitude, "amplitude", lo=0.0, hi=10.0)
    freq = _num(frequency, "frequency", lo=0.0, hi=100.0)
    sd = _int_nonneg(seed, "seed")
    rng = random.Random(sd)
    if offset is None:
        off = [rng.uniform(-amp, amp) for _ in range(3)]
    else:
        off = _vec3(offset, "offset")
    if rot_deg is None:
        rot = [rng.uniform(-amp * 12.0, amp * 12.0) for _ in range(3)]
    else:
        rot = _vec3(rot_deg, "rot_deg")

    ctx.scene.set_camera_ext(json.dumps({
        "shake_amp": amp,
        "shake_freq": freq,
        "shake_seed": sd,
        "shake_offset": off,
        "shake_rot_deg": rot,
    }))
    ctx.motion["camera_shake"] = {
        "amp": amp,
        "freq": freq,
        "seed": sd,
        "offset": off,
        "rot_deg": rot,
    }


@command("lookdev")
def add_bloom(ctx, strength=0.45, threshold=1.0, enabled=True):
    """Configure HDR optical bloom strength and luminance threshold."""
    st = _num(strength, "strength", lo=0.0, hi=10.0)
    th = _num(threshold, "threshold", lo=0.0, hi=100.0)
    en = _bool(enabled, "enabled")
    ctx.scene.set_lookdev_ext(json.dumps({
        "bloom_enabled": en,
        "bloom_strength": st,
        "bloom_threshold": th,
    }))


@command("lookdev")
def add_vignette(ctx, strength=0.45, radius=0.75):
    """Darken frame borders for cinematic focus."""
    st = _num(strength, "strength", lo=0.0, hi=1.0)
    rad = _num(radius, "radius", lo=0.05, hi=2.0)
    ctx.scene.set_lookdev_ext(json.dumps({
        "vignette_strength": st,
        "vignette_radius": rad,
    }))


@command("lookdev")
def add_chromatic_aberration(ctx, strength=0.008):
    """Add radial lens color fringing near frame borders."""
    st = _num(strength, "strength", lo=0.0, hi=0.1)
    ctx.scene.set_lookdev_ext(json.dumps({"chromatic_aberration": st}))


@command("lookdev")
def add_film_grain(ctx, strength=0.18):
    """Overlay organic analog film grain noise in the tonemap pass."""
    st = _num(strength, "strength", lo=0.0, hi=1.0)
    ctx.scene.set_lookdev_ext(json.dumps({"film_grain": st}))


@command("lookdev")
def apply_lut(ctx, preset="teal_orange", color_grade=None):
    """Apply a color grading LUT (`none`, `noir`, `matte`, `teal_orange`, `warm`, `cool`, `vintage`)."""
    lut = _str_enum(preset, "preset", _LUTS)
    payload: dict = {"lut_preset": lut}
    if color_grade is not None:
        payload["color_grade"] = _vec3(color_grade, "color_grade", lo=0.0, hi=100.0)
    ctx.scene.set_lookdev_ext(json.dumps(payload))


@command("lookdev")
def set_backdrop(ctx, mode="cyclorama", color_a=None, color_b=None, seed=42):
    """Set backdrop mode (`cyclorama`, `gradient`, `solid`, `transparent`, `starfield`)."""
    key = _str_enum(mode, "mode", _BACKDROPS)
    sd = _int_nonneg(seed, "seed")
    def_a, def_b = _BACKDROP_DEFAULTS[key]
    ca = list(def_a) if color_a is None else _vec3(color_a, "color_a", lo=0.0, hi=100.0)
    cb = list(def_b) if color_b is None else _vec3(color_b, "color_b", lo=0.0, hi=100.0)
    ctx.scene.set_lookdev_ext(json.dumps({
        "backdrop_mode": key,
        "backdrop_color_a": ca,
        "backdrop_color_b": cb,
        "backdrop_seed": sd,
    }))
