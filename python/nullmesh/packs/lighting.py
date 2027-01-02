"""Lighting pack: physical sun/sky, HDRI, area/spot/gobo lights, neon signs, caustics, rim, exposure."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .._nullmesh import Scene
from ..registry import command

# Normalized stroke polylines in [0, 1] x [0, 1] (x right, z up) for 3D neon tube signs.
_GLYPHS: dict[str, list[list[tuple[float, float]]]] = {
    "A": [[(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)], [(0.2, 0.38), (0.8, 0.38)]],
    "B": [[(0.0, 0.0), (0.0, 1.0), (0.72, 1.0), (0.95, 0.80), (0.72, 0.52), (0.0, 0.52)],
          [(0.72, 0.52), (1.0, 0.28), (0.75, 0.0), (0.0, 0.0)]],
    "C": [[(1.0, 0.85), (0.65, 1.0), (0.25, 0.90), (0.0, 0.50), (0.25, 0.10), (0.65, 0.0), (1.0, 0.15)]],
    "D": [[(0.0, 0.0), (0.0, 1.0), (0.62, 1.0), (0.96, 0.72), (0.96, 0.28), (0.62, 0.0), (0.0, 0.0)]],
    "E": [[(1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (1.0, 0.0)], [(0.0, 0.52), (0.78, 0.52)]],
    "F": [[(1.0, 1.0), (0.0, 1.0), (0.0, 0.0)], [(0.0, 0.52), (0.76, 0.52)]],
    "G": [[(1.0, 0.85), (0.65, 1.0), (0.22, 0.90), (0.0, 0.50), (0.22, 0.10), (0.68, 0.0),
           (1.0, 0.18), (1.0, 0.48), (0.58, 0.48)]],
    "H": [[(0.0, 0.0), (0.0, 1.0)], [(1.0, 0.0), (1.0, 1.0)], [(0.0, 0.52), (1.0, 0.52)]],
    "I": [[(0.2, 1.0), (0.8, 1.0)], [(0.5, 1.0), (0.5, 0.0)], [(0.2, 0.0), (0.8, 0.0)]],
    "J": [[(0.2, 1.0), (0.95, 1.0)], [(0.75, 1.0), (0.75, 0.22), (0.50, 0.0), (0.18, 0.08), (0.05, 0.30)]],
    "K": [[(0.0, 0.0), (0.0, 1.0)], [(0.98, 1.0), (0.0, 0.48), (0.98, 0.0)]],
    "L": [[(0.0, 1.0), (0.0, 0.0), (0.98, 0.0)]],
    "M": [[(0.0, 0.0), (0.0, 1.0), (0.5, 0.38), (1.0, 1.0), (1.0, 0.0)]],
    "N": [[(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]],
    "O": [[(0.25, 0.0), (0.75, 0.0), (1.0, 0.28), (1.0, 0.72), (0.75, 1.0), (0.25, 1.0),
           (0.0, 0.72), (0.0, 0.28), (0.25, 0.0)]],
    "P": [[(0.0, 0.0), (0.0, 1.0), (0.72, 1.0), (1.0, 0.78), (0.72, 0.50), (0.0, 0.50)]],
    "Q": [[(0.25, 0.0), (0.75, 0.0), (1.0, 0.28), (1.0, 0.72), (0.75, 1.0), (0.25, 1.0),
           (0.0, 0.72), (0.0, 0.28), (0.25, 0.0)], [(0.58, 0.28), (1.02, -0.05)]],
    "R": [[(0.0, 0.0), (0.0, 1.0), (0.72, 1.0), (1.0, 0.78), (0.72, 0.50), (0.0, 0.50)],
          [(0.52, 0.50), (1.0, 0.0)]],
    "S": [[(0.95, 0.86), (0.68, 1.0), (0.25, 0.96), (0.05, 0.74), (0.25, 0.54),
           (0.75, 0.44), (0.98, 0.24), (0.72, 0.0), (0.25, 0.02), (0.04, 0.16)]],
    "T": [[(0.0, 1.0), (1.0, 1.0)], [(0.5, 1.0), (0.5, 0.0)]],
    "U": [[(0.0, 1.0), (0.0, 0.26), (0.28, 0.0), (0.72, 0.0), (1.0, 0.26), (1.0, 1.0)]],
    "V": [[(0.0, 1.0), (0.5, 0.0), (1.0, 1.0)]],
    "W": [[(0.0, 1.0), (0.22, 0.0), (0.5, 0.55), (0.78, 0.0), (1.0, 1.0)]],
    "X": [[(0.0, 1.0), (1.0, 0.0)], [(0.0, 0.0), (1.0, 1.0)]],
    "Y": [[(0.0, 1.0), (0.5, 0.48), (1.0, 1.0)], [(0.5, 0.48), (0.5, 0.0)]],
    "Z": [[(0.0, 1.0), (1.0, 1.0), (0.0, 0.0), (1.0, 0.0)]],
    "0": [[(0.25, 0.0), (0.75, 0.0), (1.0, 0.28), (1.0, 0.72), (0.75, 1.0), (0.25, 1.0),
           (0.0, 0.72), (0.0, 0.28), (0.25, 0.0)], [(0.18, 0.18), (0.82, 0.82)]],
    "1": [[(0.25, 0.78), (0.55, 1.0), (0.55, 0.0)], [(0.22, 0.0), (0.88, 0.0)]],
    "2": [[(0.08, 0.78), (0.35, 1.0), (0.78, 0.96), (0.96, 0.72), (0.05, 0.0), (0.98, 0.0)]],
    "3": [[(0.10, 0.86), (0.45, 1.0), (0.85, 0.88), (0.92, 0.65), (0.52, 0.52),
           (0.95, 0.34), (0.85, 0.08), (0.42, 0.0), (0.08, 0.14)]],
    "4": [[(0.78, 0.0), (0.78, 1.0), (0.06, 0.34), (1.0, 0.34)]],
    "5": [[(0.94, 1.0), (0.14, 1.0), (0.10, 0.56), (0.70, 0.58), (0.96, 0.36),
           (0.76, 0.04), (0.28, 0.0), (0.06, 0.14)]],
    "6": [[(0.86, 0.92), (0.45, 1.0), (0.12, 0.78), (0.06, 0.26), (0.32, 0.0),
           (0.76, 0.02), (0.96, 0.26), (0.76, 0.52), (0.28, 0.52), (0.08, 0.34)]],
    "7": [[(0.04, 1.0), (0.98, 1.0), (0.36, 0.0)]],
    "8": [[(0.5, 0.52), (0.16, 0.68), (0.22, 0.94), (0.78, 0.94), (0.84, 0.68), (0.5, 0.52),
           (0.10, 0.34), (0.22, 0.04), (0.78, 0.04), (0.90, 0.34), (0.5, 0.52)]],
    "9": [[(0.92, 0.68), (0.68, 0.48), (0.24, 0.48), (0.06, 0.72), (0.26, 0.98),
           (0.72, 0.98), (0.94, 0.72), (0.88, 0.22), (0.55, 0.0), (0.18, 0.08)]],
    "-": [[(0.16, 0.50), (0.84, 0.50)]],
    "+": [[(0.16, 0.50), (0.84, 0.50)], [(0.50, 0.16), (0.50, 0.84)]],
    "_": [[(0.05, 0.04), (0.95, 0.04)]],
    "/": [[(0.14, 0.0), (0.86, 1.0)]],
    "!": [[(0.50, 1.0), (0.50, 0.28)], [(0.50, 0.04), (0.50, 0.12)]],
    ".": [[(0.45, 0.04), (0.55, 0.04)]],
    ":": [[(0.50, 0.68), (0.50, 0.76)], [(0.50, 0.20), (0.50, 0.28)]],
    "?": [[(0.15, 0.78), (0.42, 1.0), (0.82, 0.92), (0.88, 0.66), (0.50, 0.44), (0.50, 0.26)],
          [(0.50, 0.04), (0.50, 0.12)]],
    "&": [[(0.94, 0.06), (0.20, 0.82), (0.48, 1.0), (0.76, 0.82), (0.12, 0.30),
           (0.32, 0.02), (0.70, 0.08), (0.94, 0.42)]],
    "#": [[(0.28, 0.0), (0.38, 1.0)], [(0.66, 0.0), (0.76, 1.0)],
          [(0.06, 0.34), (0.94, 0.34)], [(0.10, 0.68), (0.98, 0.68)]],
}

_PRESET_VIEW_DIRS: dict[str, tuple[float, float, float]] = {
    "3/4_hero": (1.0, -1.2, 0.72),
    "iso": (1.0, -1.0, 1.0),
    "front": (0.0, -1.0, 0.08),
    "back": (0.0, 1.0, 0.08),
    "side": (1.0, 0.0, 0.08),
    "right": (1.0, 0.0, 0.08),
    "left": (-1.0, 0.0, 0.08),
    "top": (0.0, -0.08, 1.0),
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


def _scene_center_and_radius(scene: Scene, target: str = "all") -> tuple[list[float], float]:
    if len(scene) == 0:
        return [0.0, 0.0, 0.0], 1.5
    lo, hi = scene.bounds(target)
    center = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
    dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    radius = max(math.sqrt(dx * dx + dy * dy + dz * dz) * 0.5, 0.25)
    return center, radius


def _normalize(v: list[float]) -> list[float]:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length <= 1e-12:
        return [0.0, -1.0, 0.0]
    return [v[0] / length, v[1] / length, v[2] / length]


def _cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _orient_cylinder_along(shape: Scene, dx: float, dy: float, dz: float) -> None:
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    theta = math.degrees(math.acos(max(-1.0, min(1.0, dz / length))))
    phi = math.degrees(math.atan2(dy, dx))
    shape.rotate(0.0, theta, phi, "all")


def _catmull_rom(points: list[list[float]], samples_per_seg: int = 6) -> list[list[float]]:
    if len(points) < 3:
        return points
    out: list[list[float]] = []
    n = len(points)
    for i in range(n - 1):
        p0 = points[max(0, i - 1)]
        p1 = points[i]
        p2 = points[i + 1]
        p3 = points[min(n - 1, i + 2)]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            pt = [
                0.5 * (
                    2.0 * p1[k]
                    + (-p0[k] + p2[k]) * t
                    + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                    + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3
                )
                for k in range(3)
            ]
            out.append(pt)
    out.append(points[-1])
    return out


@command("lookdev")
def add_sun_sky(
    ctx,
    time_of_day=None,
    elevation_deg=35.0,
    azimuth_deg=45.0,
    turbidity=2.5,
    intensity=3.5,
    clear_lights=False,
):
    """Enable physical sun/sky shading with optional `time_of_day` hour (0..24) solar angle."""
    if time_of_day is not None:
        hr = _num(time_of_day, "time_of_day", lo=0.0, hi=24.0)
        phase = (hr - 6.0) / 12.0
        el = max(-10.0, min(90.0, 70.0 * math.sin(phase * math.pi)))
        az = phase * 180.0 - 90.0
    else:
        el = _num(elevation_deg, "elevation_deg", lo=-10.0, hi=90.0)
        az = _num(azimuth_deg, "azimuth_deg")
    turb = _num(turbidity, "turbidity", lo=1.0, hi=10.0)
    inten = _num(intensity, "intensity", lo=0.0, hi=1000.0)
    clr = _bool(clear_lights, "clear_lights")

    el_rad = math.radians(el)
    az_rad = math.radians(az)
    sun_dir = [
        math.sin(az_rad) * math.cos(el_rad),
        -math.cos(az_rad) * math.cos(el_rad),
        math.sin(el_rad),
    ]
    # Warm sun at low elevation, neutral warm daylight overhead.
    sunset = max(0.0, min(1.0, 1.0 - max(el, 0.0) / 30.0))
    sun_color = [
        1.0,
        0.96 - 0.40 * sunset,
        0.88 - 0.62 * sunset,
    ]
    ld_patch = {
        "sun_enabled": True,
        "sun_elevation_deg": el,
        "sun_azimuth_deg": az,
        "sun_turbidity": turb,
    }
    if clr:
        ld_patch["clear_lights"] = True
    ctx.scene.set_lookdev_ext(json.dumps(ld_patch))

    center, radius = _scene_center_and_radius(ctx.scene)
    dist = max(radius * 6.0, 10.0)
    sun_pos = [center[i] + sun_dir[i] * dist for i in range(3)]
    # Smoothly fade direct sun to 0 below the horizon so night scenes don't light from underground.
    horizon_fade = max(0.0, min(1.0, (el + 2.0) / 6.0)) if el < 4.0 else 1.0
    eff_inten = inten * horizon_fade
    ctx.scene.add_custom_light(json.dumps({
        "kind": "directional",
        "position": sun_pos,
        "target": center,
        "position_is_relative": False,
        "intensity": eff_inten,
        "color": sun_color,
        "cast_shadows": el > 0.0,
    }))


@command("lookdev")
def add_hdri(ctx, path, strength=1.0, rotation_deg=0.0):
    """Load a 360-degree equirectangular HDRI environment map (`.hdr` RGBE or image)."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"path must be a non-empty file path string, got {path!r}")
    if not Path(path).is_file():
        raise ValueError(f"HDRI environment file not found: {path!r}")
    st = _num(strength, "strength", lo=0.0, hi=100.0)
    rot = _num(rotation_deg, "rotation_deg")
    ctx.scene.set_lookdev_ext(json.dumps({
        "hdri_path": str(path),
        "hdri_strength": st,
        "hdri_rotation_deg": rot,
    }))


@command("lookdev")
def add_area_light(
    ctx,
    shape="rect",
    width=2.0,
    height=1.5,
    position=None,
    target=(0.0, 0.0, 0.0),
    intensity=4.0,
    color=(1.0, 0.98, 0.95),
    cast_shadows=False,
    clear_lights=False,
):
    """Add a soft rectangular or circular disc area light panel."""
    sh = _str_enum(shape, "shape", ("rect", "disc"))
    w = _num(width, "width", gt=0.0, hi=1000.0)
    h = _num(height, "height", gt=0.0, hi=1000.0)
    inten = _num(intensity, "intensity", lo=0.0, hi=1000.0)
    col = _vec3(color, "color", lo=0.0, hi=100.0)
    pos = None if position is None else _vec3(position, "position")
    tgt = None if target is None else _vec3(target, "target")
    cs = _bool(cast_shadows, "cast_shadows")
    if _bool(clear_lights, "clear_lights"):
        ctx.scene.set_lookdev_ext(json.dumps({"clear_lights": True}))
    ctx.scene.add_custom_light(json.dumps({
        "kind": "area",
        "area_shape": sh,
        "area_width": w,
        "area_height": h,
        "position": pos,
        "target": tgt,
        "position_is_relative": pos is None,
        "intensity": inten,
        "color": col,
        "cast_shadows": cs,
    }))


@command("lookdev")
def add_spot_light(
    ctx,
    position=None,
    target=(0.0, 0.0, 0.0),
    cone_angle_deg=35.0,
    softness=0.25,
    intensity=6.0,
    color=(1.0, 0.96, 0.90),
    cast_shadows=True,
    clear_lights=False,
):
    """Add a focused spot light cone with configurable angle and edge softness."""
    ang = _num(cone_angle_deg, "cone_angle_deg", lo=1.0, hi=179.0)
    soft = _num(softness, "softness", lo=0.0, hi=1.0)
    inten = _num(intensity, "intensity", lo=0.0, hi=1000.0)
    col = _vec3(color, "color", lo=0.0, hi=100.0)
    pos = None if position is None else _vec3(position, "position")
    tgt = None if target is None else _vec3(target, "target")
    cs = _bool(cast_shadows, "cast_shadows")
    if _bool(clear_lights, "clear_lights"):
        ctx.scene.set_lookdev_ext(json.dumps({"clear_lights": True}))
    ctx.scene.add_custom_light(json.dumps({
        "kind": "spot",
        "cone_angle_deg": ang,
        "spot_softness": soft,
        "position": pos,
        "target": tgt,
        "position_is_relative": pos is None,
        "intensity": inten,
        "color": col,
        "cast_shadows": cs,
    }))


@command("shape")
def add_neon_sign(
    ctx,
    text="NULL",
    points=None,
    height=0.8,
    tube_radius=None,
    color=(1.0, 0.15, 0.65),
    strength=10.0,
    spacing=0.22,
    pos=(0.0, 0.0, 0.0),
    angle_deg=0.0,
    name="neon_sign",
):
    """Create glowing 3D neon tube geometry from text or a 3D spline polyline, tagged as Fx."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    h = _num(height, "height", gt=0.0, hi=1000.0)
    col = _vec3(color, "color", lo=0.0, hi=100.0)
    em = _num(strength, "strength", lo=0.0, hi=1000.0)
    sp = _num(spacing, "spacing", lo=0.0, hi=10.0)
    anchor = _vec3(pos, "pos")
    ang = _num(angle_deg, "angle_deg")
    rad = max(h * 0.045, 0.005) if tube_radius is None else _num(tube_radius, "tube_radius", gt=0.0, hi=100.0)

    polylines: list[list[list[float]]] = []
    if points is not None:
        if not isinstance(points, (list, tuple)) or len(points) < 2:
            raise ValueError(f"points must contain at least 2 3D coordinates, got {points!r}")
        raw_pts = [_vec3(p, f"points[{i}]") for i, p in enumerate(points)]
        smooth = _catmull_rom(raw_pts) if len(raw_pts) >= 3 else raw_pts
        polylines.append(smooth)
    else:
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"text must be a non-empty string, got {text!r}")
        if len(text) > 32:
            raise ValueError(f"text length must be <= 32 characters, got {len(text)}")
        upper = text.upper()
        char_w = h * 0.62
        step = char_w + h * sp
        total_w = len(upper) * step - h * sp
        x_start = -total_w * 0.5
        for idx, ch in enumerate(upper):
            if ch == " ":
                continue
            strokes = _GLYPHS.get(ch)
            if strokes is None:
                supported = "".join(sorted(_GLYPHS.keys()))
                raise ValueError(f"unsupported neon character {ch!r}; supported: {supported}")
            ox = x_start + idx * step
            for stroke in strokes:
                polylines.append([[ox + sx * char_w, 0.0, sz * h] for sx, sz in stroke])
        if not polylines:
            raise ValueError("neon sign produced no strokes")

    shapes: list[Scene] = []
    total_seg_len = 0.0
    for line in polylines:
        # Place elbow/end spheres so tube bends appear continuous.
        for pt in line:
            cap = Scene()
            cap.add_sphere(rad, 8)
            cap.translate(pt[0], pt[1], pt[2], "all")
            shapes.append(cap)
        for i in range(len(line) - 1):
            p0, p1 = line[i], line[i + 1]
            dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
            if seg_len <= 1e-7:
                continue
            total_seg_len += seg_len
            seg = Scene()
            seg.add_cylinder(rad, seg_len, 10)
            _orient_cylinder_along(seg, dx, dy, dz)
            seg.translate((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5, "all")
            shapes.append(seg)

    if not shapes or total_seg_len <= 1e-7:
        raise ValueError("neon sign points must span non-zero length")
    tmp = Scene()
    tmp.add_group(shapes, name, None, "neon")
    if abs(ang) > 1e-9:
        tmp.rotate(0.0, 0.0, ang, name)
    if any(abs(c) > 1e-12 for c in anchor):
        tmp.translate(anchor[0], anchor[1], anchor[2], name)
    tmp.apply_material(name, "plastic", col, 0.15, 0.0, None, None, 0.95)
    if em > 0.0:
        tmp.add_emission(name, col, em)
    tmp.set_role(name, "fx")
    tmp.set_additive(name, True)

    if len(ctx.scene) > 0:
        existing = set(ctx.scene.names("all"))
        if any(n == name or n.startswith(f"{name}.") for n in existing):
            raise ValueError(f"name '{name}' is already used")
    ctx.scene.absorb(tmp)


@command("lookdev")
def add_gobo_light(
    ctx,
    pattern="blinds",
    scale=2.0,
    position=None,
    target=(0.0, 0.0, 0.0),
    cone_angle_deg=55.0,
    softness=0.2,
    intensity=8.0,
    color=(1.0, 0.95, 0.85),
    cast_shadows=True,
    clear_lights=False,
):
    """Add a spot light projecting a procedural gobo mask (`blinds`, `leaves`, `grid`, `dots`, `none`)."""
    pat = _str_enum(pattern, "pattern", ("blinds", "leaves", "grid", "dots", "none"))
    sc = _num(scale, "scale", gt=0.0, hi=1000.0)
    ang = _num(cone_angle_deg, "cone_angle_deg", lo=1.0, hi=179.0)
    soft = _num(softness, "softness", lo=0.0, hi=1.0)
    inten = _num(intensity, "intensity", lo=0.0, hi=1000.0)
    col = _vec3(color, "color", lo=0.0, hi=100.0)
    pos = None if position is None else _vec3(position, "position")
    tgt = None if target is None else _vec3(target, "target")
    cs = _bool(cast_shadows, "cast_shadows")
    if _bool(clear_lights, "clear_lights"):
        ctx.scene.set_lookdev_ext(json.dumps({"clear_lights": True}))
    ctx.scene.add_custom_light(json.dumps({
        "kind": "spot",
        "gobo_pattern": pat,
        "gobo_scale": sc,
        "cone_angle_deg": ang,
        "spot_softness": soft,
        "position": pos,
        "target": tgt,
        "position_is_relative": pos is None,
        "intensity": inten,
        "color": col,
        "cast_shadows": cs,
    }))


@command("lookdev")
def add_caustics(ctx, strength=1.5, scale=3.0, color=(0.75, 0.92, 1.0)):
    """Enable animated/procedural refractive light caustics across upward-facing surfaces."""
    st = _num(strength, "strength", lo=0.0, hi=20.0)
    sc = _num(scale, "scale", gt=0.0, hi=100.0)
    col = _vec3(color, "color", lo=0.0, hi=100.0)
    ctx.scene.set_lookdev_ext(json.dumps({
        "caustics_strength": st,
        "caustics_scale": sc,
        "caustics_color": col,
    }))


@command("lookdev")
def add_rim_highlight(
    ctx,
    target="all",
    intensity=6.0,
    color=(0.70, 0.88, 1.0),
    side="right",
    elevation_deg=25.0,
    cone_angle_deg=55.0,
    distance_scale=2.2,
):
    """Auto-place a silhouette rim backlight relative to the active camera and target bounds."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"target must be a non-empty string, got {target!r}")
    side_key = _str_enum(side, "side", ("left", "right", "top", "back"))
    inten = _num(intensity, "intensity", lo=0.0, hi=1000.0)
    col = _vec3(color, "color", lo=0.0, hi=100.0)
    el_deg = _num(elevation_deg, "elevation_deg", lo=-45.0, hi=89.0)
    cone = _num(cone_angle_deg, "cone_angle_deg", lo=1.0, hi=179.0)
    dscale = _num(distance_scale, "distance_scale", gt=0.1, hi=50.0)

    center, radius = _scene_center_and_radius(ctx.scene, target)
    ld = json.loads(ctx.scene.get_lookdev_json())
    cam = ld.get("camera", {})
    if cam.get("position") is not None:
        cam_dir = _normalize([cam["position"][i] - center[i] for i in range(3)])
    else:
        preset = cam.get("preset", "3/4_hero")
        cam_dir = _normalize(list(_PRESET_VIEW_DIRS.get(preset, (1.0, -1.2, 0.72))))

    back = [-cam_dir[0], -cam_dir[1], 0.0]
    if math.hypot(back[0], back[1]) < 1e-4:
        back = [0.0, 1.0, 0.0]
    back = _normalize(back)
    world_up = [0.0, 0.0, 1.0]
    right = _normalize(_cross(back, world_up))

    if side_key == "right":
        horiz = _normalize([back[i] * 0.78 + right[i] * 0.62 for i in range(3)])
    elif side_key == "left":
        horiz = _normalize([back[i] * 0.78 - right[i] * 0.62 for i in range(3)])
    elif side_key == "top":
        horiz = back
        el_deg = max(el_deg, 62.0)
    else:
        horiz = back

    el_rad = math.radians(el_deg)
    light_dir = [
        horiz[0] * math.cos(el_rad),
        horiz[1] * math.cos(el_rad),
        math.sin(el_rad),
    ]
    dist = max(radius * dscale, 2.0)
    pos = [center[i] + light_dir[i] * dist for i in range(3)]
    ctx.scene.add_custom_light(json.dumps({
        "kind": "spot",
        "position": pos,
        "target": center,
        "position_is_relative": False,
        "intensity": inten,
        "color": col,
        "cone_angle_deg": cone,
        "spot_softness": 0.45,
        "cast_shadows": False,
    }))


@command("lookdev")
def set_exposure(ctx, exposure=1.0, white_balance_k=6500.0):
    """Set filmic exposure multiplier and correlated color temperature white balance (Kelvin)."""
    exp = _num(exposure, "exposure", lo=0.01, hi=100.0)
    wb = _num(white_balance_k, "white_balance_k", lo=1500.0, hi=20000.0)
    ctx.scene.set_lookdev_ext(json.dumps({
        "exposure": exp,
        "white_balance_k": wb,
    }))
