"""Motion-graphics pack: presentation layouts."""

from __future__ import annotations

import json
import math
import random

from .._nullmesh import Scene
from ..registry import command
from ..selectors import axis_index


@command("modifier")
def exploded_view(ctx, target="all", gap=None, axis="z"):
    """Spread parts along an axis with at least `gap` between them, keeping order.

    Parts centered at the same height move together.
    """
    gap = ctx.mm(10) if gap is None else gap
    if not gap >= 0:
        raise ValueError(f"gap cannot be negative, got {gap!r}")
    k = axis_index(axis)
    spans = []
    for part in ctx.scene.names(target):
        lo, hi = ctx.scene.bounds(part)
        spans.append((part, lo[k], hi[k]))
    spans.sort(key=lambda span: span[1] + span[2])

    levels = []  # (center, spans that share it)
    for span in spans:
        center = (span[1] + span[2]) / 2
        if levels and center - levels[-1][0] <= ctx.mm(0.01):
            levels[-1][1].append(span)
        else:
            levels.append((center, [span]))

    top = None
    for _, members in levels:
        low = min(m[1] for m in members)
        high = max(m[2] for m in members)
        shift = 0.0 if top is None else max(0.0, top + gap - low)
        for part, _, _ in members:
            offset = [shift if i == k else 0.0 for i in range(3)]
            ctx.scene.translate(*offset, part)
        top = high + shift


# --- Phase 6 helpers & built-in 3D vector stroke font ---

def _req_float(val, label: str, min_val=None, max_val=None, strict_min: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    f = float(val)
    if min_val is not None:
        if (strict_min and f <= min_val) or (not strict_min and f < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{label} must be {op} {min_val}, got {f!r}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{label} must be <= {max_val}, got {f!r}")
    return f


def _req_int(val, label: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"{label} must be an integer between {lo} and {hi}, got {val!r}")
    return val


def _req_vec3(val, label: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number sequence, got {val!r}")
    return [_req_float(v, f"{label}[{i}]") for i, v in enumerate(val)]


def _req_rgb(val, label: str = "color") -> list[float]:
    c = _req_vec3(val, label)
    return [_req_float(v, f"{label}[{i}]", 0.0, 100.0) for i, v in enumerate(c)]


def _check_name_free(scene: Scene, name: str) -> None:
    if len(scene) > 0:
        existing = set(scene.names("all"))
        if any(n == name or n.startswith(f"{name}.") for n in existing):
            raise ValueError(f"name '{name}' is already used")


def _unique_name(scene: Scene, base: str) -> str:
    existing = set(scene.names("all")) if len(scene) > 0 else set()
    if base not in existing and not any(n.startswith(f"{base}.") for n in existing):
        return base
    i = 2
    while f"{base}_{i}" in existing or any(n.startswith(f"{base}_{i}.") for n in existing):
        i += 1
    return f"{base}_{i}"


# Normalized glyph box x in [0, 0.6], y in [0, 1.0], list of ((x0, y0), (x1, y1)) strokes.
_GLYPHS: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]] = {
    "A": [((0.0, 0.0), (0.3, 1.0)), ((0.3, 1.0), (0.6, 0.0)), ((0.12, 0.4), (0.48, 0.4))],
    "B": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.45, 1.0)), ((0.45, 1.0), (0.58, 0.82)), ((0.58, 0.82), (0.45, 0.52)), ((0.0, 0.52), (0.48, 0.52)), ((0.48, 0.52), (0.6, 0.3)), ((0.6, 0.3), (0.48, 0.0)), ((0.48, 0.0), (0.0, 0.0))],
    "C": [((0.6, 0.85), (0.42, 1.0)), ((0.42, 1.0), (0.15, 1.0)), ((0.15, 1.0), (0.0, 0.78)), ((0.0, 0.78), (0.0, 0.22)), ((0.0, 0.22), (0.15, 0.0)), ((0.15, 0.0), (0.42, 0.0)), ((0.42, 0.0), (0.6, 0.15))],
    "D": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.38, 1.0)), ((0.38, 1.0), (0.6, 0.72)), ((0.6, 0.72), (0.6, 0.28)), ((0.6, 0.28), (0.38, 0.0)), ((0.38, 0.0), (0.0, 0.0))],
    "E": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.58, 1.0)), ((0.0, 0.52), (0.46, 0.52)), ((0.0, 0.0), (0.58, 0.0))],
    "F": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.58, 1.0)), ((0.0, 0.52), (0.46, 0.52))],
    "G": [((0.6, 0.85), (0.42, 1.0)), ((0.42, 1.0), (0.15, 1.0)), ((0.15, 1.0), (0.0, 0.75)), ((0.0, 0.75), (0.0, 0.25)), ((0.0, 0.25), (0.15, 0.0)), ((0.15, 0.0), (0.5, 0.0)), ((0.5, 0.0), (0.6, 0.22)), ((0.6, 0.22), (0.6, 0.48)), ((0.6, 0.48), (0.32, 0.48))],
    "H": [((0.0, 0.0), (0.0, 1.0)), ((0.6, 0.0), (0.6, 1.0)), ((0.0, 0.5), (0.6, 0.5))],
    "I": [((0.15, 1.0), (0.45, 1.0)), ((0.3, 1.0), (0.3, 0.0)), ((0.15, 0.0), (0.45, 0.0))],
    "J": [((0.2, 1.0), (0.58, 1.0)), ((0.48, 1.0), (0.48, 0.2)), ((0.48, 0.2), (0.3, 0.0)), ((0.3, 0.0), (0.1, 0.0)), ((0.1, 0.0), (0.0, 0.2))],
    "K": [((0.0, 0.0), (0.0, 1.0)), ((0.58, 1.0), (0.0, 0.48)), ((0.12, 0.56), (0.6, 0.0))],
    "L": [((0.0, 1.0), (0.0, 0.0)), ((0.0, 0.0), (0.58, 0.0))],
    "M": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.3, 0.45)), ((0.3, 0.45), (0.6, 1.0)), ((0.6, 1.0), (0.6, 0.0))],
    "N": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.6, 0.0)), ((0.6, 0.0), (0.6, 1.0))],
    "O": [((0.15, 0.0), (0.45, 0.0)), ((0.45, 0.0), (0.6, 0.2)), ((0.6, 0.2), (0.6, 0.8)), ((0.6, 0.8), (0.45, 1.0)), ((0.45, 1.0), (0.15, 1.0)), ((0.15, 1.0), (0.0, 0.8)), ((0.0, 0.8), (0.0, 0.2)), ((0.0, 0.2), (0.15, 0.0))],
    "P": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.45, 1.0)), ((0.45, 1.0), (0.6, 0.8)), ((0.6, 0.8), (0.45, 0.5)), ((0.45, 0.5), (0.0, 0.5))],
    "Q": [((0.15, 0.0), (0.45, 0.0)), ((0.45, 0.0), (0.6, 0.2)), ((0.6, 0.2), (0.6, 0.8)), ((0.6, 0.8), (0.45, 1.0)), ((0.45, 1.0), (0.15, 1.0)), ((0.15, 1.0), (0.0, 0.8)), ((0.0, 0.8), (0.0, 0.2)), ((0.0, 0.2), (0.15, 0.0)), ((0.35, 0.25), (0.62, -0.04))],
    "R": [((0.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (0.45, 1.0)), ((0.45, 1.0), (0.6, 0.8)), ((0.6, 0.8), (0.45, 0.5)), ((0.45, 0.5), (0.0, 0.5)), ((0.32, 0.5), (0.6, 0.0))],
    "S": [((0.58, 0.86), (0.42, 1.0)), ((0.42, 1.0), (0.14, 1.0)), ((0.14, 1.0), (0.0, 0.82)), ((0.0, 0.82), (0.12, 0.56)), ((0.12, 0.56), (0.48, 0.44)), ((0.48, 0.44), (0.6, 0.2)), ((0.6, 0.2), (0.46, 0.0)), ((0.46, 0.0), (0.14, 0.0)), ((0.14, 0.0), (0.0, 0.14))],
    "T": [((0.0, 1.0), (0.6, 1.0)), ((0.3, 1.0), (0.3, 0.0))],
    "U": [((0.0, 1.0), (0.0, 0.22)), ((0.0, 0.22), (0.16, 0.0)), ((0.16, 0.0), (0.44, 0.0)), ((0.44, 0.0), (0.6, 0.22)), ((0.6, 0.22), (0.6, 1.0))],
    "V": [((0.0, 1.0), (0.3, 0.0)), ((0.3, 0.0), (0.6, 1.0))],
    "W": [((0.0, 1.0), (0.14, 0.0)), ((0.14, 0.0), (0.3, 0.55)), ((0.3, 0.55), (0.46, 0.0)), ((0.46, 0.0), (0.6, 1.0))],
    "X": [((0.0, 1.0), (0.6, 0.0)), ((0.6, 1.0), (0.0, 0.0))],
    "Y": [((0.0, 1.0), (0.3, 0.52)), ((0.6, 1.0), (0.3, 0.52)), ((0.3, 0.52), (0.3, 0.0))],
    "Z": [((0.0, 1.0), (0.6, 1.0)), ((0.6, 1.0), (0.0, 0.0)), ((0.0, 0.0), (0.6, 0.0))],
    "0": [((0.15, 0.0), (0.45, 0.0)), ((0.45, 0.0), (0.6, 0.2)), ((0.6, 0.2), (0.6, 0.8)), ((0.6, 0.8), (0.45, 1.0)), ((0.45, 1.0), (0.15, 1.0)), ((0.15, 1.0), (0.0, 0.8)), ((0.0, 0.8), (0.0, 0.2)), ((0.0, 0.2), (0.15, 0.0)), ((0.1, 0.16), (0.5, 0.84))],
    "1": [((0.16, 0.82), (0.34, 1.0)), ((0.34, 1.0), (0.34, 0.0)), ((0.15, 0.0), (0.52, 0.0))],
    "2": [((0.0, 0.82), (0.16, 1.0)), ((0.16, 1.0), (0.46, 1.0)), ((0.46, 1.0), (0.6, 0.8)), ((0.6, 0.8), (0.0, 0.0)), ((0.0, 0.0), (0.6, 0.0))],
    "3": [((0.02, 0.86), (0.18, 1.0)), ((0.18, 1.0), (0.46, 1.0)), ((0.46, 1.0), (0.6, 0.8)), ((0.6, 0.8), (0.44, 0.54)), ((0.2, 0.54), (0.44, 0.54)), ((0.44, 0.54), (0.6, 0.28)), ((0.6, 0.28), (0.46, 0.0)), ((0.46, 0.0), (0.16, 0.0)), ((0.16, 0.0), (0.0, 0.16))],
    "4": [((0.46, 0.0), (0.46, 1.0)), ((0.46, 1.0), (0.0, 0.34)), ((0.0, 0.34), (0.6, 0.34))],
    "5": [((0.58, 1.0), (0.05, 1.0)), ((0.05, 1.0), (0.05, 0.56)), ((0.05, 0.56), (0.44, 0.56)), ((0.44, 0.56), (0.6, 0.34)), ((0.6, 0.34), (0.46, 0.0)), ((0.46, 0.0), (0.14, 0.0)), ((0.14, 0.0), (0.0, 0.14))],
    "6": [((0.54, 0.92), (0.38, 1.0)), ((0.38, 1.0), (0.15, 1.0)), ((0.15, 1.0), (0.0, 0.72)), ((0.0, 0.72), (0.0, 0.18)), ((0.0, 0.18), (0.18, 0.0)), ((0.18, 0.0), (0.46, 0.0)), ((0.46, 0.0), (0.6, 0.22)), ((0.6, 0.22), (0.46, 0.5)), ((0.46, 0.5), (0.0, 0.5))],
    "7": [((0.0, 1.0), (0.6, 1.0)), ((0.6, 1.0), (0.18, 0.0))],
    "8": [((0.16, 0.52), (0.44, 0.52)), ((0.16, 0.0), (0.44, 0.0)), ((0.16, 1.0), (0.44, 1.0)), ((0.16, 0.52), (0.02, 0.76)), ((0.02, 0.76), (0.16, 1.0)), ((0.44, 0.52), (0.58, 0.76)), ((0.58, 0.76), (0.44, 1.0)), ((0.16, 0.52), (0.0, 0.26)), ((0.0, 0.26), (0.16, 0.0)), ((0.44, 0.52), (0.6, 0.26)), ((0.6, 0.26), (0.44, 0.0))],
    "9": [((0.6, 0.52), (0.16, 0.52)), ((0.16, 0.52), (0.0, 0.76)), ((0.0, 0.76), (0.16, 1.0)), ((0.16, 1.0), (0.44, 1.0)), ((0.44, 1.0), (0.6, 0.78)), ((0.6, 0.78), (0.6, 0.22)), ((0.6, 0.22), (0.42, 0.0)), ((0.42, 0.0), (0.12, 0.0))],
    " ": [],
    ".": [((0.26, 0.02), (0.34, 0.02)), ((0.3, 0.0), (0.3, 0.08))],
    ",": [((0.32, 0.14), (0.24, -0.06))],
    ":": [((0.3, 0.2), (0.3, 0.3)), ((0.3, 0.65), (0.3, 0.75))],
    ";": [((0.3, 0.2), (0.22, -0.04)), ((0.3, 0.65), (0.3, 0.75))],
    "-": [((0.1, 0.5), (0.5, 0.5))],
    "_": [((0.0, 0.0), (0.6, 0.0))],
    "+": [((0.08, 0.5), (0.52, 0.5)), ((0.3, 0.28), (0.3, 0.72))],
    "=": [((0.08, 0.62), (0.52, 0.62)), ((0.08, 0.38), (0.52, 0.38))],
    "/": [((0.08, 0.0), (0.52, 1.0))],
    "\\": [((0.52, 0.0), (0.08, 1.0))],
    "(": [((0.42, 1.0), (0.22, 0.7)), ((0.22, 0.7), (0.22, 0.3)), ((0.22, 0.3), (0.42, 0.0))],
    ")": [((0.18, 1.0), (0.38, 0.7)), ((0.38, 0.7), (0.38, 0.3)), ((0.38, 0.3), (0.18, 0.0))],
    "[": [((0.42, 1.0), (0.22, 1.0)), ((0.22, 1.0), (0.22, 0.0)), ((0.22, 0.0), (0.42, 0.0))],
    "]": [((0.18, 1.0), (0.38, 1.0)), ((0.38, 1.0), (0.38, 0.0)), ((0.38, 0.0), (0.18, 0.0))],
    "!": [((0.3, 1.0), (0.3, 0.28)), ((0.3, 0.0), (0.3, 0.1))],
    "?": [((0.05, 0.8), (0.2, 1.0)), ((0.2, 1.0), (0.46, 1.0)), ((0.46, 1.0), (0.58, 0.78)), ((0.58, 0.78), (0.3, 0.48)), ((0.3, 0.48), (0.3, 0.28)), ((0.3, 0.0), (0.3, 0.1))],
    "%": [((0.06, 0.0), (0.54, 1.0)), ((0.12, 0.84), (0.22, 0.94)), ((0.42, 0.06), (0.52, 0.16))],
    "'": [((0.3, 1.0), (0.3, 0.72))],
    '"': [((0.2, 1.0), (0.2, 0.74)), ((0.4, 1.0), (0.4, 0.74))],
    "*": [((0.3, 0.26), (0.3, 0.74)), ((0.1, 0.36), (0.5, 0.64)), ((0.5, 0.36), (0.1, 0.64))],
    "#": [((0.18, 0.0), (0.26, 1.0)), ((0.42, 0.0), (0.5, 1.0)), ((0.04, 0.66), (0.6, 0.66)), ((0.0, 0.34), (0.56, 0.34))],
}


def _vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vnorm(a, fallback=(0.0, 0.0, 1.0)):
    ln = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if ln <= 1e-12:
        return fallback
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def _append_box_strut(positions: list, faces: list, p0, p1, half_w: float, half_d: float | None = None, up_hint=(0.0, 0.0, 1.0)) -> None:
    """Append a closed oriented rectangular prism connecting `p0` and `p1`."""
    hd = half_w if half_d is None else half_d
    dvec = _vsub(p1, p0)
    ln = math.sqrt(dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2])
    if ln <= 1e-7:
        return
    t = (dvec[0] / ln, dvec[1] / ln, dvec[2] / ln)
    uh = up_hint if abs(t[0] * up_hint[0] + t[1] * up_hint[1] + t[2] * up_hint[2]) < 0.92 else (0.0, 1.0, 0.0)
    if abs(t[0] * uh[0] + t[1] * uh[1] + t[2] * uh[2]) >= 0.92:
        uh = (1.0, 0.0, 0.0)
    s1 = _vnorm(_vcross(t, uh))
    s2 = _vnorm(_vcross(s1, t))
    idx = len(positions)
    for base in (p0, p1):
        for a, b in ((-half_w, -hd), (half_w, -hd), (half_w, hd), (-half_w, hd)):
            positions.append([
                base[0] + s1[0] * a + s2[0] * b,
                base[1] + s1[1] * a + s2[1] * b,
                base[2] + s1[2] * a + s2[2] * b,
            ])
    # Outward-checked winding.
    cx = sum(positions[idx + k][0] for k in range(8)) / 8.0
    cy = sum(positions[idx + k][1] for k in range(8)) / 8.0
    cz = sum(positions[idx + k][2] for k in range(8)) / 8.0
    quads = [
        (0, 1, 2, 3), (4, 7, 6, 5),
        (0, 4, 5, 1), (1, 5, 6, 2),
        (2, 6, 7, 3), (3, 7, 4, 0),
    ]
    for q0, q1, q2, q3 in quads:
        for a, b, c in ((q0, q1, q2), (q0, q2, q3)):
            va, vb, vc = positions[idx + a], positions[idx + b], positions[idx + c]
            n = _vcross(_vsub(vb, va), _vsub(vc, va))
            mid = ((va[0] + vb[0] + vc[0]) / 3.0 - cx, (va[1] + vb[1] + vc[1]) / 3.0 - cy, (va[2] + vb[2] + vc[2]) / 3.0 - cz)
            if n[0] * mid[0] + n[1] * mid[1] + n[2] * mid[2] >= 0.0:
                faces.append([idx + a, idx + b, idx + c])
            else:
                faces.append([idx + a, idx + c, idx + b])


def _append_text_strokes(
    positions: list,
    faces: list,
    text: str,
    origin,
    height: float,
    depth: float,
    stroke: float,
    spacing: float,
    plane: str = "xz",
    bevel: float = 0.0,
) -> float:
    """Emit 3D extruded glyph strokes centered horizontally at `origin`. Returns total width."""
    s_text = text.upper()
    if not s_text:
        return 0.0
    char_w = 0.6 * height
    adv = char_w + spacing * height
    total_w = max(0.0, len(s_text) * adv - spacing * height)
    ox, oy, oz = origin
    start_u = -total_w * 0.5
    half_s = max(stroke * 0.5, 0.002)
    half_d = max(depth * 0.5, 0.002)

    def to3(u: float, v: float):
        if plane == "xy":
            return (ox + u, oy + v, oz)
        return (ox + u, oy, oz + v)

    up_hint = (0.0, 0.0, 1.0) if plane == "xy" else (0.0, 1.0, 0.0)
    for ci, ch in enumerate(s_text):
        strokes = _GLYPHS.get(ch, _GLYPHS["-"])
        u_base = start_u + ci * adv
        for (x0, y0), (x1, y1) in strokes:
            p0 = to3(u_base + x0 * height, y0 * height)
            p1 = to3(u_base + x1 * height, y1 * height)
            _append_box_strut(positions, faces, p0, p1, half_s, half_d, up_hint)
            if bevel > 0.0:
                _append_box_strut(positions, faces, p0, p1, max(half_s - bevel * 0.35, half_s * 0.6), half_d + bevel * 0.5, up_hint)
    return total_w


def _append_ring_mesh(positions: list, faces: list, center, major_r: float, minor_r: float, segs: int = 36, sides: int = 8, tilt_x_deg: float = 0.0, tilt_y_deg: float = 0.0) -> None:
    cx_t, sx_t = math.cos(math.radians(tilt_x_deg)), math.sin(math.radians(tilt_x_deg))
    cy_t, sy_t = math.cos(math.radians(tilt_y_deg)), math.sin(math.radians(tilt_y_deg))
    rings = []
    for i in range(segs):
        th = (2.0 * math.pi * i) / segs
        ct, st = math.cos(th), math.sin(th)
        rstart = len(positions)
        for j in range(sides):
            ph = (2.0 * math.pi * j) / sides
            cp, sp = math.cos(ph), math.sin(ph)
            rr = major_r + minor_r * cp
            x, y, z = rr * ct, rr * st, minor_r * sp
            # Tilt X then Y
            y, z = y * cx_t - z * sx_t, y * sx_t + z * cx_t
            x, z = x * cy_t + z * sy_t, -x * sy_t + z * cy_t
            positions.append([center[0] + x, center[1] + y, center[2] + z])
        rings.append(rstart)
    for i in range(segs):
        r0, r1 = rings[i], rings[(i + 1) % segs]
        for j in range(sides):
            jn = (j + 1) % sides
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])


def _req_seed(val) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (-2147483648 <= val <= 2147483647):
        raise ValueError(f"seed must be an integer between -2147483648 and 2147483647, got {val!r}")
    return val


def _resolve_name(scene: Scene, name, default_base: str) -> str:
    if name is None:
        return _unique_name(scene, default_base)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    _check_name_free(scene, name)
    return name


@command("shape")
def add_text_3d(
    ctx,
    text="NULLMESH",
    height=0.5,
    depth=0.1,
    stroke=0.06,
    spacing=0.22,
    pos=(0, 0, 0),
    plane="xz",
    bevel=0.015,
    color=(0.92, 0.94, 0.98),
    emission=0.0,
    name=None,
):
    """Add extruded, beveled 3D typography from a built-in vector stroke font."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"text must be a non-empty string, got {text!r}")
    if plane not in ("xz", "xy"):
        raise ValueError(f"plane must be 'xz' or 'xy', got {plane!r}")
    h = _req_float(height, "height", 0.02, strict_min=True)
    d = _req_float(depth, "depth", 0.004, strict_min=True)
    st = _req_float(stroke, "stroke", 0.002, strict_min=True)
    sp = _req_float(spacing, "spacing", 0.0, 2.0)
    bv = _req_float(bevel, "bevel", 0.0, h * 0.25)
    ox, oy, oz = _req_vec3(pos, "pos")
    col = _req_rgb(color, "color")
    em = _req_float(emission, "emission", 0.0, 100.0)
    actual_name = _resolve_name(ctx.scene, name, "text_3d")

    positions: list = []
    faces: list = []
    _append_text_strokes(positions, faces, text, (ox, oy, oz), h, d, st, sp, plane=plane, bevel=bv)
    if not positions:
        raise ValueError(f"text {text!r} produced no renderable glyphs")
    tmp = Scene()
    tmp.add_mesh(actual_name, positions, faces, tags=["mograph", "text_3d"])
    mat_patch = {"preset": "ceramic_white", "base_color": col, "roughness": 0.28, "metallic": 0.15}
    if em > 0.0:
        mat_patch["emissive_color"] = col
        mat_patch["emissive_strength"] = em
    tmp.set_material_ext(actual_name, json.dumps(mat_patch))
    ctx.scene.absorb(tmp)


@command("shape")
def add_callout_label(
    ctx,
    text="SPEC",
    target=None,
    anchor=None,
    offset=(0.6, 0.0, 0.8),
    text_height=0.16,
    color=(0.15, 0.88, 1.0),
    name=None,
):
    """Add a floating HUD callout leader line, anchor dot, plaque, and 3D spec label."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"text must be a non-empty string, got {text!r}")
    off = _req_vec3(offset, "offset")
    th = _req_float(text_height, "text_height", 0.02, strict_min=True)
    col = _req_rgb(color, "color")
    actual_name = _resolve_name(ctx.scene, name, "callout")

    if anchor is not None:
        anc = _req_vec3(anchor, "anchor")
    elif target is not None:
        lo, hi = ctx.scene.bounds(target)
        anc = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, hi[2]]
    else:
        anc = [0.0, 0.0, 0.5]
    tip = [anc[k] + off[k] for k in range(3)]
    est_w = max(th * 0.8, len(text) * th * 0.82)
    elbow = [tip[0] + (est_w * 0.55 if off[0] >= 0 else -est_w * 0.55), tip[1], tip[2]]

    line_pos: list = []
    line_faces: list = []
    lw = max(th * 0.045, 0.006)
    _append_box_strut(line_pos, line_faces, anc, tip, lw)
    _append_box_strut(line_pos, line_faces, tip, elbow, lw)
    # Anchor dot octahedron.
    dr = lw * 3.0
    idx = len(line_pos)
    for vx, vy, vz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        line_pos.append([anc[0] + vx * dr, anc[1] + vy * dr, anc[2] + vz * dr])
    for a, b, c in ((0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)):
        line_faces.append([idx + a, idx + b, idx + c])

    txt_pos: list = []
    txt_faces: list = []
    label_cx = (tip[0] + elbow[0]) * 0.5
    label_origin = (label_cx, tip[1] - lw * 1.5, tip[2] + th * 0.25)
    actual_w = _append_text_strokes(txt_pos, txt_faces, text, label_origin, th, th * 0.14, th * 0.13, 0.22, plane="xz")

    tmp = Scene()
    parts: list[Scene] = []
    labels: list[str] = []
    ld_s = Scene()
    ld_s.add_mesh("leader", line_pos, line_faces, tags=["callout", "fx"])
    ld_s.set_material_ext(
        "leader",
        json.dumps({"preset": "ceramic_white", "base_color": col, "emissive_color": col, "emissive_strength": 3.5, "role": "fx"}),
    )
    parts.append(ld_s)
    labels.append("leader")
    plaque_w = max(actual_w + th * 0.55, th * 1.4)
    pq_s = Scene()
    pq_s.add_box(plaque_w, th * 0.08, th * 1.45, "plaque")
    pq_s.translate(label_cx, tip[1] + th * 0.06, tip[2] + th * 0.72, "plaque")
    pq_s.set_material_ext(
        "plaque",
        json.dumps({"preset": "matte_obsidian", "base_color": [0.05, 0.07, 0.10], "opacity": 0.78, "roughness": 0.35, "role": "fx"}),
    )
    parts.append(pq_s)
    labels.append("plaque")
    if txt_pos:
        lb_s = Scene()
        lb_s.add_mesh("label", txt_pos, txt_faces, tags=["callout", "text", "fx"])
        lb_s.set_material_ext(
            "label",
            json.dumps({"preset": "ceramic_white", "base_color": col, "emissive_color": col, "emissive_strength": 4.0, "role": "fx"}),
        )
        parts.append(lb_s)
        labels.append("label")
    tmp.add_group(parts, actual_name, labels, "callout")
    ctx.scene.absorb(tmp)


@command("shape")
def add_dimension_line(
    ctx,
    start=None,
    end=None,
    target=None,
    axis="x",
    offset=0.45,
    tick=0.12,
    text_height=0.14,
    color=(0.98, 0.82, 0.18),
    name=None,
):
    """Add CAD-style dimension extension ticks, arrowheads, and numeric measurement label in scene units."""
    ax = axis_index(axis)
    off = _req_float(offset, "offset")
    tk = _req_float(tick, "tick", 0.01, strict_min=True)
    th = _req_float(text_height, "text_height", 0.02, strict_min=True)
    col = _req_rgb(color, "color")
    actual_name = _resolve_name(ctx.scene, name, "dimension")

    if start is not None and end is not None:
        p0 = _req_vec3(start, "start")
        p1 = _req_vec3(end, "end")
    elif target is not None:
        lo, hi = ctx.scene.bounds(target)
        mid = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
        p0, p1 = list(mid), list(mid)
        p0[ax] = lo[ax]
        p1[ax] = hi[ax]
        off_ax = 2 if ax != 2 else 0
        p0[off_ax] = hi[off_ax]
        p1[off_ax] = hi[off_ax]
    else:
        raise ValueError("specify either both start/end or a target")

    dist = math.sqrt(sum((p1[k] - p0[k]) ** 2 for k in range(3)))
    if dist <= 1e-6:
        raise ValueError("dimension endpoints must be distinct")

    off_vec = [0.0, 0.0, 0.0]
    off_vec[2 if ax != 2 else 0] = off
    q0 = [p0[k] + off_vec[k] for k in range(3)]
    q1 = [p1[k] + off_vec[k] for k in range(3)]
    ext0 = [q0[k] + (off_vec[k] / max(abs(off), 1e-6)) * tk * 0.6 for k in range(3)]
    ext1 = [q1[k] + (off_vec[k] / max(abs(off), 1e-6)) * tk * 0.6 for k in range(3)]

    pos: list = []
    faces: list = []
    lw = max(tk * 0.12, 0.006)
    _append_box_strut(pos, faces, q0, q1, lw)
    _append_box_strut(pos, faces, p0, ext0, lw * 0.8)
    _append_box_strut(pos, faces, p1, ext1, lw * 0.8)

    # Arrowheads at both ends.
    dvec = [(q1[k] - q0[k]) / dist for k in range(3)]
    perp = [0.0, 0.0, 1.0] if abs(dvec[2]) < 0.8 else [1.0, 0.0, 0.0]
    side = _vnorm(_vcross(dvec, perp))
    arr_l = min(tk * 1.1, dist * 0.25)
    for base, sgn in ((q0, 1.0), (q1, -1.0)):
        tip_in = [base[k] + dvec[k] * arr_l * sgn for k in range(3)]
        wing_a = [tip_in[k] + side[k] * arr_l * 0.35 for k in range(3)]
        wing_b = [tip_in[k] - side[k] * arr_l * 0.35 for k in range(3)]
        _append_box_strut(pos, faces, base, wing_a, lw)
        _append_box_strut(pos, faces, base, wing_b, lw)

    unit = getattr(ctx, "units", "m")
    label_txt = f"{dist:.2f}{unit}" if unit == "m" else f"{dist:.1f}{unit}"
    mid_q = [(q0[k] + q1[k]) * 0.5 for k in range(3)]
    mid_q[2] += th * 0.35
    _append_text_strokes(pos, faces, label_txt, mid_q, th, th * 0.14, th * 0.13, 0.2, plane="xz")

    tmp = Scene()
    tmp.add_mesh(actual_name, pos, faces, tags=["dimension", "mograph", "fx"])
    tmp.set_material_ext(
        actual_name,
        json.dumps({"preset": "ceramic_white", "base_color": col, "emissive_color": col, "emissive_strength": 3.0, "role": "fx"}),
    )
    ctx.scene.absorb(tmp)


@command("shape")
def add_grid_floor(
    ctx,
    size=20.0,
    step=1.0,
    major_every=5,
    line_width=0.02,
    z=0.0,
    color=(0.24, 0.30, 0.38),
    major_color=(0.45, 0.62, 0.82),
    name=None,
):
    """Add a technical coordinate grid floor with minor lines, major ticks, and X/Y axis lines."""
    sz = _req_float(size, "size", 0.5, 500.0)
    st = _req_float(step, "step", 0.05, sz)
    maj = _req_int(major_every, "major_every", 1, 50)
    lw = _req_float(line_width, "line_width", 0.002, st * 0.45)
    z0 = _req_float(z, "z")
    col = _req_rgb(color, "color")
    mcol = _req_rgb(major_color, "major_color")
    actual_name = _resolve_name(ctx.scene, name, "grid_floor")

    half = sz * 0.5
    n_half = min(60, int(round(half / st)))
    minor_pos: list = []
    minor_faces: list = []
    major_pos: list = []
    major_faces: list = []
    for i in range(-n_half, n_half + 1):
        coord = i * st
        if abs(coord) > half + 1e-6:
            continue
        is_maj = (i % maj == 0)
        tgt_p = major_pos if is_maj else minor_pos
        tgt_f = major_faces if is_maj else minor_faces
        hw = lw * (0.9 if is_maj else 0.45)
        hd = max(lw * 0.25, 0.002)
        _append_box_strut(tgt_p, tgt_f, (coord, -half, z0), (coord, half, z0), hw, hd)
        _append_box_strut(tgt_p, tgt_f, (-half, coord, z0), (half, coord, z0), hw, hd)

    tmp = Scene()
    parts: list[Scene] = []
    labels: list[str] = []
    if minor_pos:
        mn_s = Scene()
        mn_s.add_mesh("minor", minor_pos, minor_faces, tags=["grid_floor", "fx"])
        mn_s.set_material_ext(
            "minor",
            json.dumps({"preset": "matte_clay", "base_color": col, "emissive_color": col, "emissive_strength": 0.4, "role": "fx"}),
        )
        parts.append(mn_s)
        labels.append("minor")
    if major_pos:
        mj_s = Scene()
        mj_s.add_mesh("major", major_pos, major_faces, tags=["grid_floor", "fx"])
        mj_s.set_material_ext(
            "major",
            json.dumps({"preset": "ceramic_white", "base_color": mcol, "emissive_color": mcol, "emissive_strength": 1.2, "role": "fx"}),
        )
        parts.append(mj_s)
        labels.append("major")
    tmp.add_group(parts, actual_name, labels, "grid_floor")
    ctx.scene.absorb(tmp)


def _parse_chart_data(data) -> list[tuple[str, float]]:
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError as e:
            raise ValueError(f"invalid JSON chart data: {e}") from None
    pairs: list[tuple[str, float]] = []
    if isinstance(data, dict):
        if "labels" in data and "values" in data and isinstance(data["labels"], list) and isinstance(data["values"], list):
            for lbl, val in zip(data["labels"], data["values"]):
                pairs.append((str(lbl), _req_float(val, f"value[{lbl!r}]")))
        else:
            for k, v in data.items():
                pairs.append((str(k), _req_float(v, f"data[{k!r}]")))
    elif isinstance(data, (list, tuple)):
        for idx, item in enumerate(data):
            if isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((str(item[0]), _req_float(item[1], f"data[{idx}][1]")))
            else:
                pairs.append((str(idx + 1), _req_float(item, f"data[{idx}]")))
    else:
        raise ValueError(f"chart data must be dict, list, or JSON string, got {type(data).__name__}")
    if not pairs:
        raise ValueError("chart data cannot be empty")
    return pairs


@command("shape")
def add_bar_chart_3d(
    ctx,
    data,
    bar_width=0.45,
    gap=0.25,
    max_height=2.5,
    depth=0.45,
    labels=True,
    color=(0.22, 0.68, 0.96),
    pos=(0, 0, 0),
    name=None,
):
    """Build a data-driven 3D bar chart from a dict, list, or JSON string."""
    pairs = _parse_chart_data(data)
    bw = _req_float(bar_width, "bar_width", 0.05, strict_min=True)
    gp = _req_float(gap, "gap", 0.0, 10.0)
    mh = _req_float(max_height, "max_height", 0.1, strict_min=True)
    dp = _req_float(depth, "depth", 0.05, strict_min=True)
    col = _req_rgb(color, "color")
    ox, oy, oz = _req_vec3(pos, "pos")
    actual_name = _resolve_name(ctx.scene, name, "bar_chart")

    max_abs = max(max(abs(v) for _, v in pairs), 1e-6)
    n = len(pairs)
    total_w = n * bw + (n - 1) * gp
    tmp = Scene()
    # Base plinth.
    base_h = max(mh * 0.03, 0.04)
    parts: list[Scene] = []
    part_labels: list[str] = []
    base_s = Scene()
    base_s.add_box(total_w + bw * 0.8, dp + bw * 0.8, base_h, "base")
    base_s.translate(ox, oy, oz + base_h * 0.5, "base")
    base_s.apply_material("base", "anodized_dark")
    parts.append(base_s)
    part_labels.append("base")

    lbl_pos: list = []
    lbl_faces: list = []
    for i, (lbl, val) in enumerate(pairs):
        bx = ox - total_w * 0.5 + bw * 0.5 + i * (bw + gp)
        bh = max(0.04, (abs(val) / max_abs) * mh)
        b_s = Scene()
        b_s.add_box(bw, dp, bh, f"bar_{i}")
        b_s.translate(bx, oy, oz + base_h + bh * 0.5, f"bar_{i}")
        frac = i / max(n - 1, 1)
        bcol = [
            min(1.0, col[0] * (0.7 + 0.55 * frac)),
            min(1.0, col[1] * (1.0 - 0.25 * frac)),
            min(1.0, col[2] * (1.1 - 0.35 * frac)),
        ]
        b_s.set_material_ext(f"bar_{i}", json.dumps({"preset": "plastic", "base_color": bcol, "roughness": 0.28}))
        parts.append(b_s)
        part_labels.append(f"bar_{i}")
        if labels:
            th = min(bw * 0.32, 0.16)
            _append_text_strokes(lbl_pos, lbl_faces, lbl[:6], (bx, oy - dp * 0.56, oz + base_h + bh + th * 0.35), th, th * 0.14, th * 0.14, 0.2, plane="xz")
    if lbl_pos:
        lb_s = Scene()
        lb_s.add_mesh("labels", lbl_pos, lbl_faces, tags=["bar_chart", "text", "fx"])
        lb_s.set_material_ext(
            "labels",
            json.dumps({"preset": "ceramic_white", "base_color": [0.95, 0.97, 1.0], "emissive_color": [0.95, 0.97, 1.0], "emissive_strength": 2.0, "role": "fx"}),
        )
        parts.append(lb_s)
        part_labels.append("labels")
    tmp.add_group(parts, actual_name, part_labels, "bar_chart")
    ctx.scene.absorb(tmp)


@command("shape")
def add_radar_sweep(
    ctx,
    radius=3.0,
    rings=4,
    ticks=16,
    z=0.02,
    color=(0.1, 0.95, 0.55),
    sweep_deg=42.0,
    angle_deg=0.0,
    name=None,
):
    """Add a glowing concentric scanner radar ring grid with an emissive sweep wedge."""
    rad = _req_float(radius, "radius", 0.2, strict_min=True)
    n_rings = _req_int(rings, "rings", 1, 16)
    n_ticks = _req_int(ticks, "ticks", 0, 72)
    z0 = _req_float(z, "z")
    col = _req_rgb(color, "color")
    sw = _req_float(sweep_deg, "sweep_deg", 2.0, 180.0)
    ang0 = _req_float(angle_deg, "angle_deg", -3600.0, 3600.0)
    actual_name = _resolve_name(ctx.scene, name, "radar")

    ring_pos: list = []
    ring_faces: list = []
    minor = max(rad * 0.008, 0.006)
    for ri in range(1, n_rings + 1):
        rr = rad * (ri / n_rings)
        _append_ring_mesh(ring_pos, ring_faces, (0.0, 0.0, z0), rr, minor, segs=40, sides=6)
    for ti in range(n_ticks):
        th = (2.0 * math.pi * ti) / n_ticks
        r0 = rad * (0.0 if ti % 4 == 0 else 0.85)
        _append_box_strut(
            ring_pos, ring_faces,
            (math.cos(th) * r0, math.sin(th) * r0, z0),
            (math.cos(th) * rad, math.sin(th) * rad, z0),
            minor * 0.65,
            minor * 0.35,
        )

    # Translucent glowing sweep wedge sector.
    wedge_pos: list = [[0.0, 0.0, z0], [0.0, 0.0, z0 + minor * 0.8]]
    wedge_faces: list = []
    segs = 14
    for si in range(segs + 1):
        a = math.radians(ang0 + sw * (si / segs))
        ca, sa = math.cos(a), math.sin(a)
        wedge_pos.append([ca * rad, sa * rad, z0])
        wedge_pos.append([ca * rad, sa * rad, z0 + minor * 0.8])
    for si in range(segs):
        b0 = 2 + si * 2
        b1 = b0 + 2
        wedge_faces.append([1, b0 + 1, b1 + 1])
        wedge_faces.append([0, b1, b0])
        wedge_faces.append([b0, b1, b1 + 1])
        wedge_faces.append([b0, b1 + 1, b0 + 1])

    tmp = Scene()
    rg_s = Scene()
    rg_s.add_mesh("rings", ring_pos, ring_faces, tags=["radar", "fx"])
    rg_s.set_material_ext(
        "rings",
        json.dumps({"preset": "ceramic_white", "base_color": col, "emissive_color": col, "emissive_strength": 4.5, "additive": True, "role": "fx"}),
    )
    sw_s = Scene()
    sw_s.add_mesh("sweep", wedge_pos, wedge_faces, tags=["radar", "fx"])
    sw_s.set_material_ext(
        "sweep",
        json.dumps({"preset": "ceramic_white", "base_color": col, "emissive_color": col, "emissive_strength": 2.8, "opacity": 0.35, "additive": True, "role": "fx"}),
    )
    tmp.add_group([rg_s, sw_s], actual_name, ["rings", "sweep"], "radar")
    ctx.scene.absorb(tmp)


@command("modifier")
def add_glitch_slice(
    ctx,
    target,
    slices=8,
    max_offset=0.25,
    axis="z",
    shift_axis="x",
    seed=42,
):
    """Slice `target` into parallel slabs via Rust plane slicing and offset slices for a cyber glitch look."""
    n = _req_int(slices, "slices", 2, 32)
    moff = _req_float(max_offset, "max_offset", 0.0, 20.0)
    ax = axis_index(axis)
    sax = axis_index(shift_axis)
    sd = _req_seed(seed)
    matched = ctx.scene.names(target)
    if len(matched) != 1:
        raise ValueError(f"add_glitch_slice expects a single part target, got {matched!r}")
    pname = matched[0]
    lo, hi = ctx.scene.bounds(pname)
    span = max(hi[ax] - lo[ax], 1e-4)
    normal = [1.0 if i == ax else 0.0 for i in range(3)]
    rng = random.Random(sd)

    created: list[str] = []
    current: str | None = pname
    for si in range(1, n):
        cut_val = lo[ax] + span * (si / n)
        neg_name = _unique_name(ctx.scene, f"{pname}_glitch_{si}")
        pos_name = _unique_name(ctx.scene, f"{pname}_glitch_rem_{si}")
        halves = ctx.scene.slice_part_plane(current, normal, cut_val, pos_name, neg_name)
        if neg_name in halves:
            created.append(neg_name)
        if pos_name in halves:
            current = pos_name
        else:
            current = None
            break
    if current is not None and current in set(ctx.scene.names("all")) and current not in created:
        created.append(current)

    offsets = []
    for i, sname in enumerate(created):
        shift = rng.uniform(-moff, moff) if i % 2 == 1 or rng.random() > 0.35 else 0.0
        delta = [shift if k == sax else 0.0 for k in range(3)]
        ctx.scene.translate(*delta, sname)
        offsets.append(round(shift, 5))
    return {"type": "glitch_slice", "target": pname, "slices": len(created), "parts": created, "offsets": offsets}


@command("shape")
def add_kinetic_wave(
    ctx,
    count_x=8,
    count_y=8,
    tile_size=0.42,
    gap=0.08,
    thickness=0.12,
    amplitude=0.25,
    wavelength=2.0,
    cycles=1.0,
    direction=(1.0, 0.0),
    color=(0.18, 0.72, 0.92),
    name=None,
):
    """Add a grid of tiles with a sinusoidal height ripple track registered in `ctx.motion`.

    Must be invoked at top level (not nested inside `group()`), because nested shape builders discard `ctx.motion`.
    """
    if not hasattr(ctx, "steps"):
        raise ValueError("add_kinetic_wave() cannot be nested inside group() because motion tracks would be discarded")
    nx = _req_int(count_x, "count_x", 2, 24)
    ny = _req_int(count_y, "count_y", 2, 24)
    ts = _req_float(tile_size, "tile_size", 0.02, strict_min=True)
    gp = _req_float(gap, "gap", 0.0, 5.0)
    th = _req_float(thickness, "thickness", 0.01, strict_min=True)
    amp = _req_float(amplitude, "amplitude", 0.0, 10.0)
    wl = _req_float(wavelength, "wavelength", 0.1, 100.0)
    cyc = _req_float(cycles, "cycles", 0.1, 50.0)
    if not isinstance(direction, (list, tuple)) or len(direction) != 2:
        raise ValueError(f"direction must be a 2-number sequence, got {direction!r}")
    dx_d, dy_d = _req_float(direction[0], "direction[0]"), _req_float(direction[1], "direction[1]")
    dl = math.sqrt(dx_d * dx_d + dy_d * dy_d)
    if dl <= 1e-9:
        raise ValueError("direction must be non-zero")
    dx_d /= dl
    dy_d /= dl
    col = _req_rgb(color, "color")
    actual_name = _resolve_name(ctx.scene, name, "kinetic_wave")

    pitch = ts + gp
    ox0 = -0.5 * (nx - 1) * pitch
    oy0 = -0.5 * (ny - 1) * pitch
    tmp = Scene()
    tiles: list[Scene] = []
    tile_labels: list[str] = []
    tile_names: list[str] = []
    for j in range(ny):
        y = oy0 + j * pitch
        for i in range(nx):
            x = ox0 + i * pitch
            tlabel = f"t_{i}_{j}"
            dz0 = amp * math.sin(((x * dx_d + y * dy_d) / wl) * 2.0 * math.pi)
            ts_scene = Scene()
            ts_scene.add_box(ts, ts, th, tlabel)
            ts_scene.translate(x, y, dz0 + th * 0.5, tlabel)
            ts_scene.set_material_ext(tlabel, json.dumps({"preset": "anodized_dark", "base_color": col, "roughness": 0.25, "metallic": 0.55}))
            tiles.append(ts_scene)
            tile_labels.append(tlabel)
            tile_names.append(f"{actual_name}.{tlabel}")
    tmp.add_group(tiles, actual_name, tile_labels, "kinetic_wave")
    ctx.scene.absorb(tmp)

    if hasattr(ctx, "motion") and ctx.motion is not None:
        ctx.motion.setdefault("kinetic_wave_tracks", []).append(
            {
                "target": actual_name,
                "tiles": tile_names,
                "amplitude": amp,
                "wavelength": wl,
                "cycles": cyc,
                "direction": [dx_d, dy_d],
                "start_t": 0.0,
                "end_t": 1.0,
            }
        )


@command("shape")
def add_bounding_box_hud(
    ctx,
    target="all",
    corner_frac=0.22,
    thickness=None,
    color=(0.15, 0.95, 1.0),
    name=None,
):
    """Add 12 corner-bracket wireframe HUD struts framing the bounding box of `target`."""
    cf = _req_float(corner_frac, "corner_frac", 0.05, 0.48)
    col = _req_rgb(color, "color")
    actual_name = _resolve_name(ctx.scene, name, "bbox_hud")
    lo, hi = ctx.scene.bounds(target)
    pad = max((hi[k] - lo[k]) for k in range(3)) * 0.025
    x0, y0, z0 = lo[0] - pad, lo[1] - pad, lo[2] - pad
    x1, y1, z1 = hi[0] + pad, hi[1] + pad, hi[2] + pad
    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
    diag = math.sqrt(sx * sx + sy * sy + sz * sz)
    hw = max(diag * 0.004, 0.004) if thickness is None else _req_float(thickness, "thickness", 0.001, strict_min=True) * 0.5

    pos: list = []
    faces: list = []
    for ix, x in enumerate((x0, x1)):
        dx = sx * cf * (1.0 if ix == 0 else -1.0)
        for iy, y in enumerate((y0, y1)):
            dy = sy * cf * (1.0 if iy == 0 else -1.0)
            for iz, z in enumerate((z0, z1)):
                dz = sz * cf * (1.0 if iz == 0 else -1.0)
                c = (x, y, z)
                _append_box_strut(pos, faces, c, (x + dx, y, z), hw)
                _append_box_strut(pos, faces, c, (x, y + dy, z), hw)
                _append_box_strut(pos, faces, c, (x, y, z + dz), hw)

    tmp = Scene()
    tmp.add_mesh(actual_name, pos, faces, tags=["bbox_hud", "mograph", "fx"])
    tmp.set_material_ext(
        actual_name,
        json.dumps({"preset": "ceramic_white", "base_color": col, "emissive_color": col, "emissive_strength": 5.0, "additive": True, "role": "fx"}),
    )
    ctx.scene.absorb(tmp)


@command("shape")
def add_orbit_rings(
    ctx,
    target=None,
    radius=None,
    count=3,
    thickness=None,
    tilt_deg=22.0,
    color=(0.45, 0.78, 1.0),
    name=None,
):
    """Add tilted concentric glowing planetary or UI orbit rings around `target` (or origin)."""
    n = _req_int(count, "count", 1, 12)
    tilt = _req_float(tilt_deg, "tilt_deg", -89.0, 89.0)
    col = _req_rgb(color, "color")
    actual_name = _resolve_name(ctx.scene, name, "orbit_rings")

    if target is not None:
        lo, hi = ctx.scene.bounds(target)
        center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
        span = math.sqrt(sum((hi[k] - lo[k]) ** 2 for k in range(3))) * 0.5
        base_r = max(span * 1.45, 0.8) if radius is None else _req_float(radius, "radius", 0.1, strict_min=True)
    else:
        center = [0.0, 0.0, 0.0]
        base_r = 1.6 if radius is None else _req_float(radius, "radius", 0.1, strict_min=True)
    minor_r = max(base_r * 0.012, 0.008) if thickness is None else _req_float(thickness, "thickness", 0.002, strict_min=True) * 0.5

    pos: list = []
    faces: list = []
    for i in range(n):
        rr = base_r * (1.0 + 0.34 * i)
        tx = tilt * (1.0 if i % 2 == 0 else -0.75) + i * 8.0
        ty = tilt * 0.45 * (1.0 if i % 2 == 1 else -1.0)
        _append_ring_mesh(pos, faces, center, rr, minor_r, segs=48, sides=8, tilt_x_deg=tx, tilt_y_deg=ty)

    tmp = Scene()
    tmp.add_mesh(actual_name, pos, faces, tags=["orbit_rings", "mograph", "fx"])
    tmp.set_material_ext(
        actual_name,
        json.dumps({"preset": "ceramic_white", "base_color": col, "emissive_color": col, "emissive_strength": 4.2, "additive": True, "role": "fx"}),
    )
    ctx.scene.absorb(tmp)
