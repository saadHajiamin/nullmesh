"""Asset import, SVG parsing, UVs, textures, decals, and shading pack (Category 23, #252-#261)."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .._nullmesh import Scene
from ..registry import METERS, command


# --- Internal helpers (strictly self-contained, zero cross-pack imports) ---

_SUPPORTED_TEX_EXTS = {".png", ".bmp", ".tga", ".pnm", ".ppm", ".pgm"}
_UNIT_METERS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}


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


def _int(val, label: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"{label} must be an integer between {lo} and {hi}, got {val!r}")
    return val


def _vec3(val, label: str) -> tuple[float, float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number sequence, got {val!r}")
    return (_num(val[0], f"{label}[0]"), _num(val[1], f"{label}[1]"), _num(val[2], f"{label}[2]"))


def _vec2(val, label: str) -> tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"{label} must be a 2-number sequence, got {val!r}")
    return (_num(val[0], f"{label}[0]"), _num(val[1], f"{label}[1]"))


def _rgb(val, label: str = "color") -> list[float]:
    x, y, z = _vec3(val, label)
    return [_num(x, f"{label}[0]", 0.0, 100.0), _num(y, f"{label}[1]", 0.0, 100.0), _num(z, f"{label}[2]", 0.0, 100.0)]


def _load_extra(scene: Scene) -> dict:
    raw = scene.get_extra_json()
    if not raw:
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _save_extra(scene: Scene, data: dict) -> None:
    scene.set_extra_json(json.dumps(data))


def _unique_name(scene: Scene, base: str, extra: dict | None = None) -> str:
    existing = set(scene.names("all")) if len(scene) > 0 else set()
    if extra is not None:
        existing.update(extra.get("curves", {}).keys())
    if base not in existing and not any(n.startswith(f"{base}.") for n in existing):
        return base
    i = 2
    while f"{base}_{i}" in existing or any(n.startswith(f"{base}_{i}.") for n in existing):
        i += 1
    return f"{base}_{i}"


def _resolve_tex_path(path_str: str, label: str) -> str:
    if not isinstance(path_str, str) or not path_str.strip():
        raise ValueError(f"{label} must be a non-empty file path string, got {path_str!r}")
    p = Path(path_str).expanduser().resolve()
    if not p.is_file():
        raise ValueError(f"{label} file not found: {p}")
    ext = p.suffix.lower()
    if ext not in _SUPPORTED_TEX_EXTS:
        raise ValueError(
            f"unsupported image format '{ext}' for {label}; supported: {', '.join(sorted(_SUPPORTED_TEX_EXTS))}"
        )
    return str(p)


def _vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vmul(a, s: float):
    return (a[0] * s, a[1] * s, a[2] * s)


def _vdot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vlen(a) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vnorm(a, fallback=(0.0, 0.0, 1.0)):
    ln = _vlen(a)
    if ln <= 1e-12:
        return fallback
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def _signed_area_2d(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    s = 0.0
    for i in range(len(pts)):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % len(pts)]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def _ensure_winding_2d(pts: list[tuple[float, float]], ccw: bool = True) -> list[tuple[float, float]]:
    area = _signed_area_2d(pts)
    if (ccw and area < 0.0) or (not ccw and area > 0.0):
        return list(reversed(pts))
    return list(pts)


def _point_in_poly_2d(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            ix = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < ix:
                inside = not inside
    return inside


# --- SVG 2D affine matrix & path parser ---

def _mat_mul(a: tuple, b: tuple) -> tuple:
    # 3x3 affine stored as (a, b, c, d, e, f) -> [[a,c,e],[b,d,f],[0,0,1]]
    return (
        a[0] * b[0] + a[2] * b[1],
        a[1] * b[0] + a[3] * b[1],
        a[0] * b[2] + a[2] * b[3],
        a[1] * b[2] + a[3] * b[3],
        a[0] * b[4] + a[2] * b[5] + a[4],
        a[1] * b[4] + a[3] * b[5] + a[5],
    )


def _mat_apply(m: tuple, x: float, y: float) -> tuple[float, float]:
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


_TRANSFORM_RE = re.compile(r"([A-Za-z]+)\s*\(([^)]*)\)")
_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_SVG_TOK_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _parse_svg_transform(attr: str | None) -> tuple:
    mat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if not attr:
        return mat
    for fn, args_str in _TRANSFORM_RE.findall(attr):
        vals = [float(v) for v in _NUM_RE.findall(args_str)]
        fn = fn.lower()
        if fn == "matrix" and len(vals) >= 6:
            cur = tuple(vals[:6])
        elif fn == "translate" and len(vals) >= 1:
            tx = vals[0]
            ty = vals[1] if len(vals) >= 2 else 0.0
            cur = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif fn == "scale" and len(vals) >= 1:
            sx = vals[0]
            sy = vals[1] if len(vals) >= 2 else sx
            cur = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif fn == "rotate" and len(vals) >= 1:
            rad = math.radians(vals[0])
            ca, sa = math.cos(rad), math.sin(rad)
            rot = (ca, sa, -sa, ca, 0.0, 0.0)
            if len(vals) >= 3:
                cx, cy = vals[1], vals[2]
                cur = _mat_mul(_mat_mul((1.0, 0.0, 0.0, 1.0, cx, cy), rot), (1.0, 0.0, 0.0, 1.0, -cx, -cy))
            else:
                cur = rot
        elif fn == "skewx" and len(vals) >= 1:
            cur = (1.0, 0.0, math.tan(math.radians(vals[0])), 1.0, 0.0, 0.0)
        elif fn == "skewy" and len(vals) >= 1:
            cur = (1.0, math.tan(math.radians(vals[0])), 0.0, 1.0, 0.0, 0.0)
        else:
            continue
        mat = _mat_mul(mat, cur)
    return mat


def _svg_len_px(raw: str | None) -> float | None:
    if not raw:
        return None
    m = _NUM_RE.match(raw.strip())
    if not m:
        return None
    val = float(m.group(0))
    unit = raw.strip()[m.end() :].strip().lower()
    factor = {
        "": 1.0,
        "px": 1.0,
        "mm": 96.0 / 25.4,
        "cm": 96.0 / 2.54,
        "in": 96.0,
        "pt": 96.0 / 72.0,
        "pc": 16.0,
    }.get(unit, 1.0)
    return val * factor


def _svg_arc_to_points(x1, y1, rx, ry, phi_deg, large_arc, sweep, x2, y2, segs: int) -> list[tuple[float, float]]:
    """W3C SVG endpoint-to-center elliptical arc sampling."""
    if abs(x1 - x2) < 1e-12 and abs(y1 - y2) < 1e-12:
        return [(x2, y2)]
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-9 or ry < 1e-9:
        return [(x2, y2)]
    phi = math.radians(phi_deg % 360.0)
    cp, sp = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x1 - x2) * 0.5, (y1 - y2) * 0.5
    x1p = cp * dx2 + sp * dy2
    y1p = -sp * dx2 + cp * dy2
    rx2, ry2 = rx * rx, ry * ry
    x1p2, y1p2 = x1p * x1p, y1p * y1p
    lam = x1p2 / rx2 + y1p2 / ry2
    if lam > 1.0:
        sr = math.sqrt(lam)
        rx *= sr
        ry *= sr
        rx2, ry2 = rx * rx, ry * ry
    num = max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
    den = max(rx2 * y1p2 + ry2 * x1p2, 1e-18)
    coeff = math.sqrt(num / den)
    if bool(large_arc) == bool(sweep):
        coeff = -coeff
    cxp = coeff * (rx * y1p / ry)
    cyp = coeff * (-ry * x1p / rx)
    cx = cp * cxp - sp * cyp + (x1 + x2) * 0.5
    cy = sp * cxp + cp * cyp + (y1 + y2) * 0.5

    def vec_ang(ux, uy, vx, vy):
        dot = max(-1.0, min(1.0, (ux * vx + uy * vy) / max(math.hypot(ux, uy) * math.hypot(vx, vy), 1e-18)))
        ang = math.acos(dot)
        if ux * vy - uy * vx < 0.0:
            ang = -ang
        return ang

    th1 = vec_ang(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dth = vec_ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and dth > 0.0:
        dth -= math.tau
    elif sweep and dth < 0.0:
        dth += math.tau

    steps = max(4, int(math.ceil(segs * abs(dth) / (math.pi * 0.5))))
    pts = []
    for k in range(1, steps + 1):
        th = th1 + dth * (k / steps)
        ex, ey = rx * math.cos(th), ry * math.sin(th)
        pts.append((cp * ex - sp * ey + cx, sp * ex + cp * ey + cy))
    return pts


def _parse_svg_path(d: str, segs: int) -> list[tuple[list[tuple[float, float]], bool]]:
    tokens = _SVG_TOK_RE.findall(d)
    subpaths: list[tuple[list[tuple[float, float]], bool]] = []
    cur_pts: list[tuple[float, float]] = []
    cx = cy = 0.0
    sx = sy = 0.0
    last_ctrl_c: tuple[float, float] | None = None
    last_ctrl_q: tuple[float, float] | None = None
    cmd = ""
    i = 0

    def is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    def next_f() -> float:
        nonlocal i
        if i >= len(tokens) or is_cmd(tokens[i]):
            raise ValueError(f"unexpected end of numeric arguments for SVG command '{cmd}'")
        v = float(tokens[i])
        i += 1
        return v

    def finish_sub(closed: bool):
        nonlocal cur_pts
        if len(cur_pts) >= 2:
            subpaths.append((cur_pts, closed))
        cur_pts = []

    while i < len(tokens):
        if is_cmd(tokens[i]):
            cmd = tokens[i]
            i += 1
        elif not cmd:
            break

        if cmd in ("M", "m"):
            x, y = next_f(), next_f()
            if cmd == "m":
                x += cx
                y += cy
            finish_sub(False)
            cur_pts = [(x, y)]
            cx, cy = x, y
            sx, sy = x, y
            last_ctrl_c = last_ctrl_q = None
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = next_f(), next_f()
            if cmd == "l":
                x += cx
                y += cy
            cur_pts.append((x, y))
            cx, cy = x, y
            last_ctrl_c = last_ctrl_q = None
        elif cmd in ("H", "h"):
            x = next_f() + (cx if cmd == "h" else 0.0)
            cur_pts.append((x, cy))
            cx = x
            last_ctrl_c = last_ctrl_q = None
        elif cmd in ("V", "v"):
            y = next_f() + (cy if cmd == "v" else 0.0)
            cur_pts.append((cx, y))
            cy = y
            last_ctrl_c = last_ctrl_q = None
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x += cx; y += cy
            for k in range(1, segs + 1):
                t = k / segs
                u = 1.0 - t
                cur_pts.append((
                    u**3 * cx + 3 * u**2 * t * x1 + 3 * u * t**2 * x2 + t**3 * x,
                    u**3 * cy + 3 * u**2 * t * y1 + 3 * u * t**2 * y2 + t**3 * y,
                ))
            last_ctrl_c = (x2, y2)
            last_ctrl_q = None
            cx, cy = x, y
        elif cmd in ("S", "s"):
            x2, y2, x, y = next_f(), next_f(), next_f(), next_f()
            if cmd == "s":
                x2 += cx; y2 += cy; x += cx; y += cy
            if last_ctrl_c is not None:
                x1, y1 = 2 * cx - last_ctrl_c[0], 2 * cy - last_ctrl_c[1]
            else:
                x1, y1 = cx, cy
            for k in range(1, segs + 1):
                t = k / segs
                u = 1.0 - t
                cur_pts.append((
                    u**3 * cx + 3 * u**2 * t * x1 + 3 * u * t**2 * x2 + t**3 * x,
                    u**3 * cy + 3 * u**2 * t * y1 + 3 * u * t**2 * y2 + t**3 * y,
                ))
            last_ctrl_c = (x2, y2)
            last_ctrl_q = None
            cx, cy = x, y
        elif cmd in ("Q", "q"):
            x1, y1, x, y = next_f(), next_f(), next_f(), next_f()
            if cmd == "q":
                x1 += cx; y1 += cy; x += cx; y += cy
            for k in range(1, segs + 1):
                t = k / segs
                u = 1.0 - t
                cur_pts.append((
                    u * u * cx + 2 * u * t * x1 + t * t * x,
                    u * u * cy + 2 * u * t * y1 + t * t * y,
                ))
            last_ctrl_q = (x1, y1)
            last_ctrl_c = None
            cx, cy = x, y
        elif cmd in ("T", "t"):
            x, y = next_f(), next_f()
            if cmd == "t":
                x += cx; y += cy
            if last_ctrl_q is not None:
                x1, y1 = 2 * cx - last_ctrl_q[0], 2 * cy - last_ctrl_q[1]
            else:
                x1, y1 = cx, cy
            for k in range(1, segs + 1):
                t = k / segs
                u = 1.0 - t
                cur_pts.append((
                    u * u * cx + 2 * u * t * x1 + t * t * x,
                    u * u * cy + 2 * u * t * y1 + t * t * y,
                ))
            last_ctrl_q = (x1, y1)
            last_ctrl_c = None
            cx, cy = x, y
        elif cmd in ("A", "a"):
            rx, ry, rot, large, sweep, x, y = (
                next_f(), next_f(), next_f(), int(round(next_f())), int(round(next_f())), next_f(), next_f()
            )
            if cmd == "a":
                x += cx; y += cy
            cur_pts.extend(_svg_arc_to_points(cx, cy, rx, ry, rot, large != 0, sweep != 0, x, y, segs))
            cx, cy = x, y
            last_ctrl_c = last_ctrl_q = None
        elif cmd in ("Z", "z"):
            finish_sub(True)
            cx, cy = sx, sy
            last_ctrl_c = last_ctrl_q = None
            cmd = ""
        else:
            break
    finish_sub(False)
    return subpaths


def _parse_svg_points_attr(raw: str) -> list[tuple[float, float]]:
    vals = [float(v) for v in _NUM_RE.findall(raw)]
    return [(vals[k], vals[k + 1]) for k in range(0, len(vals) - 1, 2)]


def _build_preview_tube_simple(pts: list[tuple[float, float, float]], radius: float, closed: bool, sides: int = 6):
    n = len(pts)
    if n < 2:
        return [], []
    seq = list(pts)
    if closed and _vlen(_vsub(seq[0], seq[-1])) <= 1e-9:
        seq.pop()
        n = len(seq)
    positions: list = []
    rings: list[int] = []
    prev_n = None
    for i, p in enumerate(seq):
        if closed:
            t = _vnorm(_vsub(seq[(i + 1) % n], seq[(i - 1) % n]))
        elif i == 0:
            t = _vnorm(_vsub(seq[1], seq[0]))
        elif i == n - 1:
            t = _vnorm(_vsub(seq[-1], seq[-2]))
        else:
            t = _vnorm(_vsub(seq[i + 1], seq[i - 1]))
        if prev_n is None:
            ref = (1.0, 0.0, 0.0) if abs(t[0]) < 0.85 else (0.0, 1.0, 0.0)
            nrm = _vnorm(_vcross(t, ref))
        else:
            dot = _vdot(prev_n, t)
            nrm = _vnorm(_vsub(prev_n, _vmul(t, dot)), prev_n)
        brm = _vnorm(_vcross(t, nrm))
        prev_n = nrm
        rstart = len(positions)
        for s in range(sides):
            a = math.tau * s / sides
            ca, sa = math.cos(a), math.sin(a)
            positions.append([
                p[0] + (nrm[0] * ca + brm[0] * sa) * radius,
                p[1] + (nrm[1] * ca + brm[1] * sa) * radius,
                p[2] + (nrm[2] * ca + brm[2] * sa) * radius,
            ])
        rings.append(rstart)
    faces: list = []
    segs = n if closed else n - 1
    for i in range(segs):
        r0, r1 = rings[i], rings[(i + 1) % n]
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([r0 + s, r0 + sn, r1 + sn])
            faces.append([r0 + s, r1 + sn, r1 + s])
    if not closed:
        c0 = len(positions)
        positions.append(list(seq[0]))
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([c0, rings[0] + sn, rings[0] + s])
        c1 = len(positions)
        positions.append(list(seq[-1]))
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([c1, rings[-1] + s, rings[-1] + sn])
    return positions, faces


# --- Category 23 Commands (10) ---

@command("shape")
def import_mesh(
    ctx,
    path,
    name=None,
    unit=None,
    scale=1.0,
    merge_distance=None,
    center=False,
):
    """Import an external `.glb`, `.obj`, `.stl`, or faceted `.step` model via the pure-Rust importer."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"path must be a non-empty string, got {path!r}")
    if not isinstance(center, bool):
        raise ValueError(f"center must be a bool, got {center!r}")
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise ValueError(f"mesh file not found: {p}")
    sc = _num(scale, "scale", gt=0.0)
    if unit is not None:
        u = str(unit).lower()
        if u not in _UNIT_METERS:
            raise ValueError(f"unknown unit {unit!r}; supported: {', '.join(sorted(_UNIT_METERS))}")
        sc *= _UNIT_METERS[u] / METERS[ctx.units]
    md = None if merge_distance is None else _num(merge_distance, "merge_distance", lo=0.0)

    info = json.loads(ctx.scene.import_mesh(str(p), scale=sc, name=name))
    parts = list(info.get("parts", []))
    if md is not None and md > 0.0:
        for pn in parts:
            ctx.scene.merge_by_distance(pn, distance=md)
    if center and parts:
        los, his = zip(*(ctx.scene.bounds(pn) for pn in parts))
        cx = (min(l[0] for l in los) + max(h[0] for h in his)) * 0.5
        cy = (min(l[1] for l in los) + max(h[1] for h in his)) * 0.5
        lz = min(l[2] for l in los)
        for pn in parts:
            ctx.scene.translate(-cx, -cy, -lz, pn)
    info["type"] = "import_mesh"
    info["path"] = str(p)
    info["scale"] = sc
    info["centered"] = center
    return info


@command("shape")
def import_svg(
    ctx,
    path,
    name=None,
    scale=None,
    plane="xy",
    curve_segments=12,
    extrude_depth=None,
    preview=True,
):
    """Import vector SVG shapes/paths as extrudable curves stored in `extra_json['curves']` (and optional extrusion)."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"path must be a non-empty string, got {path!r}")
    if plane not in ("xy", "xz", "yz"):
        raise ValueError(f"plane must be 'xy', 'xz', or 'yz', got {plane!r}")
    segs = _int(curve_segments, "curve_segments", 2, 64)
    ed = None if extrude_depth is None else _num(extrude_depth, "extrude_depth", gt=0.0)
    if not isinstance(preview, bool):
        raise ValueError("preview must be a bool")

    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise ValueError(f"SVG file not found: {p}")
    raw_xml = p.read_text(encoding="utf-8")
    upper_xml = raw_xml.upper()
    if "<!DOCTYPE" in upper_xml or "<!ENTITY" in upper_xml:
        raise ValueError("SVG files containing DOCTYPE or ENTITY declarations are rejected for security")
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError as e:
        raise ValueError(f"invalid SVG XML: {e}") from None

    vb_attr = root.attrib.get("viewBox")
    if vb_attr:
        vb_vals = [float(v) for v in _NUM_RE.findall(vb_attr)]
        vb_x, vb_y, vb_w, vb_h = vb_vals[:4] if len(vb_vals) >= 4 else (0.0, 0.0, 100.0, 100.0)
    else:
        vb_x, vb_y = 0.0, 0.0
        vb_w = _svg_len_px(root.attrib.get("width")) or 100.0
        vb_h = _svg_len_px(root.attrib.get("height")) or 100.0

    # Default scale maps 96 CSS px -> 1 inch -> scene units (or explicit scale multiplier).
    sc = (0.0254 / 96.0) / METERS[ctx.units] if scale is None else _num(scale, "scale", gt=0.0)

    raw_loops: list[tuple[list[tuple[float, float]], bool]] = []

    def local_tag(el) -> str:
        return el.tag.split("}", 1)[-1].lower()

    def walk(el, parent_mat: tuple):
        mat = _mat_mul(parent_mat, _parse_svg_transform(el.attrib.get("transform")))
        tag = local_tag(el)
        if tag == "g" or tag == "svg":
            for child in el:
                walk(child, mat)
            return
        if tag == "path":
            d = el.attrib.get("d", "")
            for pts, closed in _parse_svg_path(d, segs):
                raw_loops.append(([_mat_apply(mat, x, y) for x, y in pts], closed))
        elif tag == "rect":
            x = _svg_len_px(el.attrib.get("x")) or 0.0
            y = _svg_len_px(el.attrib.get("y")) or 0.0
            w = _svg_len_px(el.attrib.get("width")) or 0.0
            h = _svg_len_px(el.attrib.get("height")) or 0.0
            rx = min(_svg_len_px(el.attrib.get("rx")) or 0.0, w * 0.5)
            ry_raw = _svg_len_px(el.attrib.get("ry"))
            ry = min(rx if ry_raw is None else ry_raw, h * 0.5)
            if w > 0.0 and h > 0.0:
                if rx > 1e-6 and ry > 1e-6:
                    pts = []
                    corners = [
                        (x + w - rx, y + ry, -math.pi * 0.5, 0.0),
                        (x + w - rx, y + h - ry, 0.0, math.pi * 0.5),
                        (x + rx, y + h - ry, math.pi * 0.5, math.pi),
                        (x + rx, y + ry, math.pi, math.pi * 1.5),
                    ]
                    for ccx, ccy, a0, a1 in corners:
                        for k in range(max(2, segs // 2) + 1):
                            a = a0 + (a1 - a0) * (k / max(2, segs // 2))
                            pts.append((ccx + math.cos(a) * rx, ccy + math.sin(a) * ry))
                else:
                    pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                raw_loops.append(([_mat_apply(mat, px, py) for px, py in pts], True))
        elif tag == "circle":
            cx = _svg_len_px(el.attrib.get("cx")) or 0.0
            cy = _svg_len_px(el.attrib.get("cy")) or 0.0
            r = _svg_len_px(el.attrib.get("r")) or 0.0
            if r > 0.0:
                n = max(12, segs * 2)
                pts = [(cx + math.cos(math.tau * k / n) * r, cy + math.sin(math.tau * k / n) * r) for k in range(n)]
                raw_loops.append(([_mat_apply(mat, px, py) for px, py in pts], True))
        elif tag == "ellipse":
            cx = _svg_len_px(el.attrib.get("cx")) or 0.0
            cy = _svg_len_px(el.attrib.get("cy")) or 0.0
            rx = _svg_len_px(el.attrib.get("rx")) or 0.0
            ry = _svg_len_px(el.attrib.get("ry")) or 0.0
            if rx > 0.0 and ry > 0.0:
                n = max(12, segs * 2)
                pts = [(cx + math.cos(math.tau * k / n) * rx, cy + math.sin(math.tau * k / n) * ry) for k in range(n)]
                raw_loops.append(([_mat_apply(mat, px, py) for px, py in pts], True))
        elif tag == "polygon":
            pts = _parse_svg_points_attr(el.attrib.get("points", ""))
            if len(pts) >= 3:
                raw_loops.append(([_mat_apply(mat, px, py) for px, py in pts], True))
        elif tag == "polyline":
            pts = _parse_svg_points_attr(el.attrib.get("points", ""))
            if len(pts) >= 2:
                raw_loops.append(([_mat_apply(mat, px, py) for px, py in pts], False))
        elif tag == "line":
            x1 = _svg_len_px(el.attrib.get("x1")) or 0.0
            y1 = _svg_len_px(el.attrib.get("y1")) or 0.0
            x2 = _svg_len_px(el.attrib.get("x2")) or 0.0
            y2 = _svg_len_px(el.attrib.get("y2")) or 0.0
            raw_loops.append(([_mat_apply(mat, x1, y1), _mat_apply(mat, x2, y2)], False))

    walk(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))
    if not raw_loops:
        raise ValueError(f"no supported vector shapes found in SVG: {p}")

    # Convert SVG Y-down coordinates to Y-up centered on viewBox bottom-left.
    loops_2d: list[tuple[list[tuple[float, float]], bool]] = []
    for pts, closed in raw_loops:
        conv = [((x - vb_x) * sc, ((vb_y + vb_h) - y) * sc) for x, y in pts]
        cleaned: list[tuple[float, float]] = []
        for q in conv:
            if not cleaned or math.hypot(q[0] - cleaned[-1][0], q[1] - cleaned[-1][1]) > 1e-8:
                cleaned.append(q)
        if closed and len(cleaned) >= 2 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1e-8:
            cleaned.pop()
        if len(cleaned) >= (3 if closed else 2):
            loops_2d.append((cleaned, closed))

    if not loops_2d:
        raise ValueError("SVG shapes collapsed to zero valid segments")

    # Classify closed loops into outer contours + holes via nesting depth parity.
    closed_loops = [lp for lp, cl in loops_2d if cl]
    open_loops = [lp for lp, cl in loops_2d if not cl]
    closed_loops.sort(key=lambda lp: abs(_signed_area_2d(lp)), reverse=True)
    depths = [0] * len(closed_loops)
    parents = [-1] * len(closed_loops)
    for idx, lp in enumerate(closed_loops):
        test_pt = lp[0]
        for j in range(idx):
            if _point_in_poly_2d(test_pt, closed_loops[j]):
                depths[idx] += 1
                parents[idx] = j

    outers: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
    outer_idx_map: dict[int, int] = {}
    for idx, lp in enumerate(closed_loops):
        if depths[idx] % 2 == 0:
            outer_idx_map[idx] = len(outers)
            outers.append((_ensure_winding_2d(lp, ccw=True), []))
        else:
            par = parents[idx]
            while par >= 0 and par not in outer_idx_map:
                par = parents[par]
            if par >= 0:
                outers[outer_idx_map[par]][1].append(_ensure_winding_2d(lp, ccw=False))

    def to_plane3(x: float, y: float) -> tuple[float, float, float]:
        if plane == "xy":
            return (x, y, 0.0)
        if plane == "xz":
            return (x, 0.0, y)
        return (0.0, x, y)

    extra = _load_extra(ctx.scene)
    base_name = name if name is not None else p.stem.replace(" ", "_")
    base_name = _unique_name(ctx.scene, base_name or "svg_shape", extra)
    curves_dict = extra.setdefault("curves", {})
    curve_names: list[str] = []

    if outers:
        for oi, (outer, holes) in enumerate(outers):
            cname = base_name if len(outers) == 1 and not open_loops else _unique_name(ctx.scene, f"{base_name}_{oi + 1}", extra)
            curves_dict[cname] = {
                "kind": "svg",
                "closed": True,
                "plane": plane,
                "points": [[round(c, 9) for c in to_plane3(x, y)] for x, y in outer],
                "holes": [[[round(c, 9) for c in to_plane3(x, y)] for x, y in h] for h in holes],
            }
            curve_names.append(cname)
    for li, lp in enumerate(open_loops):
        cname = _unique_name(ctx.scene, f"{base_name}_line_{li + 1}", extra)
        curves_dict[cname] = {
            "kind": "svg",
            "closed": False,
            "plane": plane,
            "points": [[round(c, 9) for c in to_plane3(x, y)] for x, y in lp],
            "holes": [],
        }
        curve_names.append(cname)
    _save_extra(ctx.scene, extra)

    if ed is not None and outers:
        for oi, (outer, holes) in enumerate(outers):
            outlines = [list(outer)] + [list(h) for h in holes]
            tmp = Scene()
            pname = base_name if len(outers) == 1 else f"{base_name}_{oi + 1}"
            created = tmp.extrude_profile(outlines, ed, slices=1, twist_deg=0.0, scale_top=(1.0, 1.0), name=pname)
            if plane == "xz":
                tmp.set_part_meta(created, pivot=[0.0, 0.0, 0.0])
                tmp.rotate(90.0, 0.0, 0.0, created)
                tmp.set_part_meta(created, clear_pivot=True)
            elif plane == "yz":
                tmp.set_part_meta(created, pivot=[0.0, 0.0, 0.0])
                tmp.rotate(90.0, 0.0, 0.0, created)
                tmp.rotate(0.0, 0.0, 90.0, created)
                tmp.set_part_meta(created, clear_pivot=True)
            ctx.scene.absorb(tmp)
    elif preview:
        rad = max(max(vb_w, vb_h) * sc * 0.008, ctx.mm(1.5))
        mat_json = json.dumps({
            "preset": "ceramic_white",
            "base_color": [0.95, 0.65, 0.2],
            "emissive_color": [0.95, 0.65, 0.2],
            "emissive_strength": 1.4,
            "role": "fx",
        })
        for cname in curve_names:
            rec = curves_dict[cname]
            pts3 = [tuple(pt) for pt in rec["points"]]
            pv, pf = _build_preview_tube_simple(pts3, rad, closed=rec["closed"])
            if pv and pf:
                ctx.scene.add_mesh(cname, pv, pf, tags=["curve", "svg"], material=mat_json)


def _transform_uvs(uvs: list, su: float, sv: float, ou: float, ov: float, rot_deg: float) -> list[list[float]]:
    rad = math.radians(rot_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    out = []
    for u, v in uvs:
        du = (float(u) - 0.5) * su
        dv = (float(v) - 0.5) * sv
        ru = du * ca - dv * sa + 0.5 + ou
        rv = du * sa + dv * ca + 0.5 + ov
        out.append([ru, rv])
    return out


@command("modifier")
def apply_image_texture(
    ctx,
    target,
    albedo=None,
    roughness=None,
    metallic=None,
    normal=None,
    scale=(1.0, 1.0),
    strength=1.0,
):
    """Map external PNG/BMP/TGA/PNM albedo, roughness, metallic, or normal image textures onto `target`."""
    if albedo is None and roughness is None and metallic is None and normal is None:
        raise ValueError("specify at least one texture map (albedo, roughness, metallic, or normal)")
    if isinstance(scale, (list, tuple)) and len(scale) == 2:
        su, sv = _num(scale[0], "scale[0]", gt=0.0), _num(scale[1], "scale[1]", gt=0.0)
    else:
        sv = su = _num(scale, "scale", gt=0.0)
    n_str = _num(strength, "strength", lo=0.0, hi=10.0)

    patch: dict = {}
    if albedo is not None:
        patch["albedo_tex_path"] = _resolve_tex_path(albedo, "albedo")
    if roughness is not None:
        patch["roughness_tex_path"] = _resolve_tex_path(roughness, "roughness")
    if metallic is not None:
        patch["metallic_tex_path"] = _resolve_tex_path(metallic, "metallic")
    if normal is not None:
        patch["normal_tex_path"] = _resolve_tex_path(normal, "normal")
        patch["normal_strength"] = n_str

    parts = ctx.scene.names(target)
    for pn in parts:
        m = ctx.scene.get_mesh(pn)
        if not m["uvs"]:
            ctx.scene.auto_uv_unwrap(pn, "box", 1.0)
            m = ctx.scene.get_mesh(pn)
        if abs(su - 1.0) > 1e-9 or abs(sv - 1.0) > 1e-9:
            new_uvs = _transform_uvs(m["uvs"], su, sv, 0.0, 0.0, 0.0)
            fmats = list(m.get("face_materials", [])) if m.get("face_materials") else None
            ctx.scene.set_mesh(
                pn,
                m["positions"],
                m["faces"],
                uvs=new_uvs,
                vertex_colors=m["vertex_colors"] or None,
                vertex_ao=m["vertex_ao"] or None,
                edge_wear=m["edge_wear"] or None,
                face_materials=fmats,
            )
        ctx.scene.set_material_ext(pn, json.dumps(patch))
    return {"type": "apply_image_texture", "target": target, "parts": parts, "maps": list(patch.keys()), "scale": [su, sv]}


@command("modifier")
def add_decal(
    ctx,
    target,
    image_path,
    pos=(0.0, 0.0, 0.0),
    normal=None,
    size=(0.5, 0.5),
    rotation_deg=0.0,
    opacity=1.0,
    offset=0.001,
    name=None,
):
    """Project an image graphic/logo decal onto `target` as a conformal alpha-cutout `PartRole::Fx` quad."""
    tex_path = _resolve_tex_path(image_path, "image_path")
    px, py, pz = _vec3(pos, "pos")
    sx, sy = _vec2(size, "size")
    if sx <= 0.0 or sy <= 0.0:
        raise ValueError(f"size components must be positive, got {size!r}")
    rot = _num(rotation_deg, "rotation_deg", lo=-3600.0, hi=3600.0)
    op = _num(opacity, "opacity", lo=0.0, hi=1.0)
    off = _num(offset, "offset", lo=0.0)

    parts = ctx.scene.names(target)
    lo, hi = ctx.scene.bounds(target)
    diag = max(_vlen(_vsub(hi, lo)), 1.0)

    if normal is not None:
        n_hint = _vnorm(_vec3(normal, "normal"))
    else:
        n_hint = (0.0, 0.0, 1.0)
    ray_orig = [px + n_hint[0] * diag, py + n_hint[1] * diag, pz + n_hint[2] * diag]
    ray_dir = [-n_hint[0], -n_hint[1], -n_hint[2]]
    hit = json.loads(ctx.scene.raycast_json(ray_orig, ray_dir, target=target))
    if hit.get("hit"):
        hit_pt = tuple(hit["point"])
        hit_n = _vnorm(tuple(hit["normal"]), n_hint)
    else:
        hit_pt = (px, py, pz)
        hit_n = n_hint

    ref = (0.0, 1.0, 0.0) if abs(hit_n[1]) < 0.85 else (1.0, 0.0, 0.0)
    u_vec = _vnorm(_vcross(ref, hit_n))
    v_vec = _vnorm(_vcross(hit_n, u_vec))
    rad = math.radians(rot)
    ca, sa = math.cos(rad), math.sin(rad)
    ru = _vadd(_vmul(u_vec, ca), _vmul(v_vec, sa))
    rv = _vadd(_vmul(u_vec, -sa), _vmul(v_vec, ca))

    # Build conformal 4x4 grid projecting each point onto target surface.
    grid = 4
    d_pos: list = []
    d_uvs: list = []
    for j in range(grid + 1):
        tv = j / grid
        for i in range(grid + 1):
            tu = i / grid
            lu = (tu - 0.5) * sx
            lv = (tv - 0.5) * sy
            sample = _vadd(hit_pt, _vadd(_vmul(ru, lu), _vmul(rv, lv)))
            r_o = [sample[k] + hit_n[k] * diag * 0.25 for k in range(3)]
            r_d = [-hit_n[k] for k in range(3)]
            h_i = json.loads(ctx.scene.raycast_json(r_o, r_d, target=target))
            if h_i.get("hit"):
                hp = h_i["point"]
                hn = _vnorm(tuple(h_i["normal"]), hit_n)
                d_pos.append([hp[k] + hn[k] * off for k in range(3)])
            else:
                d_pos.append([sample[k] + hit_n[k] * off for k in range(3)])
            d_uvs.append([tu, 1.0 - tv])

    d_faces: list = []
    stride = grid + 1
    for j in range(grid):
        for i in range(grid):
            a = j * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            d_faces.append([a, b, c])
            d_faces.append([a, c, d])

    decal_name = _unique_name(ctx.scene, name if name is not None else f"{parts[0]}_decal")
    mat_json = json.dumps({
        "preset": "plastic",
        "base_color": [1.0, 1.0, 1.0],
        "roughness": 0.45,
        "opacity": op,
        "albedo_tex_path": tex_path,
        "tex_alpha_cutout": True,
        "role": "fx",
    })
    ctx.scene.add_mesh(
        decal_name,
        d_pos,
        d_faces,
        uvs=d_uvs,
        parent=parts[0],
        tags=["decal", "fx"],
        material=mat_json,
    )
    return {
        "type": "add_decal",
        "name": decal_name,
        "target": target,
        "image_path": tex_path,
        "hit": list(hit_pt),
        "normal": list(hit_n),
    }


@command("modifier")
def set_uv_scale(
    ctx,
    target,
    scale_u=1.0,
    scale_v=1.0,
    offset_u=0.0,
    offset_v=0.0,
    rotation_deg=0.0,
):
    """Tile, rotate, or offset UV texture coordinates on `target` (auto box-unwrapping if missing)."""
    su = _num(scale_u, "scale_u")
    sv = _num(scale_v, "scale_v")
    if abs(su) <= 1e-12 or abs(sv) <= 1e-12:
        raise ValueError("scale_u and scale_v must be non-zero")
    ou = _num(offset_u, "offset_u")
    ov = _num(offset_v, "offset_v")
    rot = _num(rotation_deg, "rotation_deg", lo=-3600.0, hi=3600.0)

    parts = ctx.scene.names(target)
    for pn in parts:
        m = ctx.scene.get_mesh(pn)
        if not m["uvs"]:
            ctx.scene.auto_uv_unwrap(pn, "box", 1.0)
            m = ctx.scene.get_mesh(pn)
        new_uvs = _transform_uvs(m["uvs"], su, sv, ou, ov, rot)
        fmats = list(m.get("face_materials", [])) if m.get("face_materials") else None
        ctx.scene.set_mesh(
            pn,
            m["positions"],
            m["faces"],
            uvs=new_uvs,
            vertex_colors=m["vertex_colors"] or None,
            vertex_ao=m["vertex_ao"] or None,
            edge_wear=m["edge_wear"] or None,
            face_materials=fmats,
        )
    return {
        "type": "set_uv_scale",
        "target": target,
        "parts": parts,
        "scale": [su, sv],
        "offset": [ou, ov],
        "rotation_deg": rot,
    }


@command("modifier")
def triplanar_map(ctx, target, scale=1.0, blend_sharpness=4.0, offset=(0.0, 0.0, 0.0)):
    """Enable seamless box-blended triplanar shader mapping and compute box UVs for DCC exports."""
    sc = _num(scale, "scale", gt=0.0)
    bs = _num(blend_sharpness, "blend_sharpness", lo=0.5, hi=64.0)
    ox, oy, oz = _vec3(offset, "offset")
    parts = ctx.scene.names(target)
    for pn in parts:
        ctx.scene.auto_uv_unwrap(pn, "box", sc)
        if abs(ox) > 1e-12 or abs(oy) > 1e-12 or abs(oz) > 1e-12:
            m = ctx.scene.get_mesh(pn)
            new_uvs = [[u + ox, v + oy] for (u, v) in m["uvs"]]
            fmats = list(m.get("face_materials", [])) if m.get("face_materials") else None
            ctx.scene.set_mesh(
                pn,
                m["positions"],
                m["faces"],
                uvs=new_uvs,
                vertex_colors=m["vertex_colors"] or None,
                vertex_ao=m["vertex_ao"] or None,
                edge_wear=m["edge_wear"] or None,
                face_materials=fmats,
            )
        ctx.scene.set_material_ext(
            pn,
            json.dumps({
                "triplanar_enabled": True,
                "triplanar_scale": sc,
                "triplanar_blend": bs,
            }),
        )
    return {"type": "triplanar_map", "target": target, "parts": parts, "scale": sc, "blend_sharpness": bs}


@command("state")
def bake_normal_map(
    state,
    high_poly,
    low_poly,
    out="normal_bake.png",
    res=512,
    cage_distance=None,
    space="tangent",
    auto_uv=True,
):
    """Bake high-poly geometric normals onto a low-poly target's UV space PNG via Rust BVH raycasting."""
    resolution = _int(res, "res", 16, 2048)
    if space not in ("tangent", "world"):
        raise ValueError(f"space must be 'tangent' or 'world', got {space!r}")
    cd = None if cage_distance is None else _num(cage_distance, "cage_distance", gt=0.0)
    if not isinstance(auto_uv, bool):
        raise ValueError("auto_uv must be a bool")
    out_p = Path(out).expanduser().resolve()

    # Work on a copy so state queries never mutate scene geometry.
    tmp = state.scene.copy()
    low_names = tmp.names(low_poly)
    high_names = tmp.names(high_poly)
    if not low_names or not high_names:
        raise ValueError("bake_normal_map requires non-empty low_poly and high_poly targets")
    if auto_uv:
        for pn in low_names:
            if not tmp.get_mesh(pn)["uvs"]:
                tmp.auto_uv_unwrap(pn, "box", 1.0)
    else:
        for pn in low_names:
            if not tmp.get_mesh(pn)["uvs"]:
                raise ValueError(f"low_target part '{pn}' has no UVs; run auto_uv_unwrap() first")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    result = json.loads(
        tmp.bake_normal_map(
            low_poly,
            high_poly,
            str(out_p),
            width=resolution,
            height=resolution,
            max_ray_dist=cd,
            cage_dist=cd,
            space=space,
        )
    )
    result.setdefault("type", "bake_normal_map")
    result.setdefault("path", str(out_p))
    return result


@command("modifier")
def assign_material_slot(
    ctx,
    target,
    material="matte_obsidian",
    slot=None,
    faces=None,
    color=None,
    roughness=None,
    metallic=None,
    use_selection=True,
):
    """Bind a material slot to explicit face indices or the active `select_faces()` selection on `target`."""
    if not isinstance(use_selection, bool):
        raise ValueError("use_selection must be a bool")
    mat_dict: dict = {"preset": str(material)}
    if color is not None:
        mat_dict["base_color"] = _rgb(color, "color")
    if roughness is not None:
        mat_dict["roughness"] = _num(roughness, "roughness", lo=0.0, hi=1.0)
    if metallic is not None:
        mat_dict["metallic"] = _num(metallic, "metallic", lo=0.0, hi=1.0)
    mat_json = json.dumps(mat_dict)

    parts = ctx.scene.names(target)
    extra = _load_extra(ctx.scene)
    sel_by_part = extra.get("selections", {}).get("by_part", {})
    slots_meta = extra.setdefault("material_slots", {})
    assigned: dict[str, dict] = {}

    for pn in parts:
        m = ctx.scene.get_mesh(pn)
        n_faces = len(m["faces"])
        if faces is not None:
            f_list = [_int(fi, "face index", 0, max(0, n_faces - 1)) for fi in faces]
        elif use_selection and pn in sel_by_part and sel_by_part[pn].get("faces"):
            f_list = [int(fi) for fi in sel_by_part[pn]["faces"] if 0 <= int(fi) < n_faces]
        else:
            raise ValueError(f"no faces supplied or selected on '{pn}' (run select_faces first or pass faces=[...])")
        if not f_list:
            raise ValueError(f"face selection for '{pn}' is empty")
        res_slot = json.loads(ctx.scene.assign_material_slot(pn, f_list, mat_json))
        slot_label = slot if slot is not None else f"{material}_{res_slot.get('slot', 1)}"
        slots_meta.setdefault(pn, []).append({"slot": slot_label, "material": mat_dict, "faces": f_list})
        assigned[pn] = {"slot": slot_label, "faces": len(f_list), "rust": res_slot}

    _save_extra(ctx.scene, extra)
    return {"type": "assign_material_slot", "target": target, "material": material, "assigned": assigned}


@command("modifier")
def blend_materials(
    ctx,
    target,
    material_a="matte_clay",
    material_b="brushed_metal",
    mode="height",
    factor=0.5,
    contrast=4.0,
    height=0.5,
    noise_scale=2.0,
    color_a=None,
    color_b=None,
):
    """Blend two shader materials by `height`, `slope`, `noise`, or `ao` mask using dedicated blend fields."""
    if mode not in ("height", "slope", "noise", "ao"):
        raise ValueError(f"mode must be 'height', 'slope', 'noise', or 'ao', got {mode!r}")
    fac = _num(factor, "factor", lo=0.0, hi=1.0)
    ctr = _num(contrast, "contrast", lo=0.1, hi=64.0)
    h_thr = _num(height, "height")
    ns = _num(noise_scale, "noise_scale", gt=0.0)

    mat_a: dict = {"preset": str(material_a)}
    if color_a is not None:
        mat_a["base_color"] = _rgb(color_a, "color_a")
    mat_b: dict = {"preset": str(material_b)}
    if color_b is not None:
        mat_b["base_color"] = _rgb(color_b, "color_b")

    threshold = h_thr if mode == "height" else 0.5
    softness = max(0.01, min(1.0, 1.0 / ctr))
    mat_a["blend_mode"] = mode
    mat_a["blend_params"] = [threshold, softness, ns, fac]
    mat_a["blend_material"] = mat_b

    parts = ctx.scene.names(target)
    payload = json.dumps(mat_a)
    for pn in parts:
        ctx.scene.set_material_ext(pn, payload)
    return {
        "type": "blend_materials",
        "target": target,
        "parts": parts,
        "mode": mode,
        "material_a": material_a,
        "material_b": material_b,
        "blend_params": mat_a["blend_params"],
    }


@command("modifier")
def set_vertex_color(
    ctx,
    target,
    color=(1.0, 0.2, 0.2),
    mode="solid",
    color_b=None,
    use_selection=False,
    axis="z",
):
    """Paint per-vertex color attributes (`solid`, `height`, `slope`, `ao`, or `selection`)."""
    if mode not in ("solid", "height", "slope", "ao", "selection"):
        raise ValueError(f"mode must be 'solid', 'height', 'slope', 'ao', or 'selection', got {mode!r}")
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
    if not isinstance(use_selection, bool):
        raise ValueError("use_selection must be a bool")
    col_a = _rgb(color, "color")
    col_b = [0.1, 0.1, 0.1] if color_b is None else _rgb(color_b, "color_b")
    ax_i = {"x": 0, "y": 1, "z": 2}[axis]

    parts = ctx.scene.names(target)
    extra = _load_extra(ctx.scene)
    sel_by_part = extra.get("selections", {}).get("by_part", {})

    def lerp_col(a, b, t: float) -> list[float]:
        u = max(0.0, min(1.0, t))
        return [a[k] + (b[k] - a[k]) * u for k in range(3)]

    for pn in parts:
        m = ctx.scene.get_mesh(pn)
        pos, faces = m["positions"], m["faces"]
        nv = len(pos)
        existing_vc = [list(c) for c in m["vertex_colors"]] if m["vertex_colors"] else [list(col_b) for _ in range(nv)]
        vcols: list[list[float]] = []

        if mode == "solid":
            vcols = [list(col_a) for _ in range(nv)]
        elif mode == "height":
            vals = [p[ax_i] for p in pos]
            lo_v, hi_v = min(vals), max(vals)
            span = max(hi_v - lo_v, 1e-9)
            vcols = [lerp_col(col_b, col_a, (p[ax_i] - lo_v) / span) for p in pos]
        elif mode == "slope":
            v_nrms = [[0.0, 0.0, 0.0] for _ in range(nv)]
            for f in faces:
                p0, p1, p2 = pos[f[0]], pos[f[1]], pos[f[2]]
                cr = _vcross(_vsub(p1, p0), _vsub(p2, p0))
                for vi in f:
                    v_nrms[vi][0] += cr[0]
                    v_nrms[vi][1] += cr[1]
                    v_nrms[vi][2] += cr[2]
            for vn in v_nrms:
                nz = _vnorm(tuple(vn), (0.0, 0.0, 1.0))[2]
                vcols.append(lerp_col(col_b, col_a, (nz + 1.0) * 0.5))
        elif mode == "ao":
            ao_vals = m["vertex_ao"] if m["vertex_ao"] else [1.0] * nv
            vcols = [lerp_col(col_b, col_a, float(a)) for a in ao_vals]
        else:
            vcols = [list(c) for c in existing_vc]

        if use_selection or mode == "selection":
            sel_faces = sel_by_part.get(pn, {}).get("faces", [])
            if not sel_faces:
                raise ValueError(f"no faces selected on '{pn}' for selection vertex coloring")
            sel_verts: set[int] = set()
            for fi in sel_faces:
                if 0 <= int(fi) < len(faces):
                    sel_verts.update(faces[int(fi)])
            out_vc = list(existing_vc)
            for vi in sel_verts:
                out_vc[vi] = list(col_a) if mode == "selection" else vcols[vi]
            vcols = out_vc

        fmats = list(m.get("face_materials", [])) if m.get("face_materials") else None
        ctx.scene.set_mesh(
            pn,
            pos,
            faces,
            uvs=m["uvs"] or None,
            vertex_colors=vcols,
            vertex_ao=m["vertex_ao"] or None,
            edge_wear=m["edge_wear"] or None,
            face_materials=fmats,
        )
    return {"type": "set_vertex_color", "target": target, "parts": parts, "mode": mode}


# --- Poly Haven CC0 Asset Fetcher (Photoreal Blender Cycles Handoff) ---

_PH_API_BASE = "https://api.polyhaven.com/files"
_PH_USER_AGENT = "NullMesh/0.1 (https://github.com/saadHajiamin/nullmesh)"
_PH_VALID_RES = ("1k", "2k", "4k", "8k")
_PH_RES_FALLBACK = ("2k", "1k", "4k", "8k")
_PH_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,96}$")
_PH_ALLOWED_HOSTS = ("api.polyhaven.com", "dl.polyhaven.org")
_PH_MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024


def _validate_ph_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"invalid Poly Haven URL: {url!r}")
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https":
        raise ValueError(f"only https:// URLs are allowed for Poly Haven downloads, got {url!r}")
    if parsed.username or parsed.password:
        raise ValueError(f"URL credentials are not allowed: {url!r}")
    host = (parsed.hostname or "").lower()
    if not (
        host in _PH_ALLOWED_HOSTS
        or host.endswith(".polyhaven.com")
        or host.endswith(".polyhaven.org")
    ):
        raise ValueError(f"URL host {host!r} is not an allowed Poly Haven host")
    return url.strip()


def _http_get_bytes(url: str) -> bytes:
    safe_url = _validate_ph_url(url)
    req = urllib.request.Request(safe_url, headers={"User-Agent": _PH_USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") and resp.headers else None
        if cl and cl.isdigit() and int(cl) > _PH_MAX_DOWNLOAD_BYTES:
            raise ValueError(f"download exceeds {_PH_MAX_DOWNLOAD_BYTES} byte safety limit: {safe_url}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > _PH_MAX_DOWNLOAD_BYTES:
                raise ValueError(f"download exceeds {_PH_MAX_DOWNLOAD_BYTES} byte safety limit: {safe_url}")
            chunks.append(chunk)
        return b"".join(chunks)


def _safe_cache_path(base_dir: Path, rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"invalid relative cache path: {rel_path!r}")
    norm = rel_path.replace("\\", "/")
    if norm.startswith("/") or ":" in norm.split("/")[0]:
        raise ValueError(f"absolute path rejected in Poly Haven include: {rel_path!r}")
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"path traversal rejected in Poly Haven include: {rel_path!r}")
    resolved_base = base_dir.resolve()
    dest = (resolved_base / Path(*parts)).resolve()
    if not dest.is_relative_to(resolved_base):
        raise ValueError(f"escaped cache directory in Poly Haven include: {rel_path!r}")
    return dest


def _pick_res(res_dict: dict, requested: str) -> str:
    if requested in res_dict:
        return requested
    for cand in _PH_RES_FALLBACK:
        if cand in res_dict:
            return cand
    if res_dict:
        return next(iter(res_dict))
    raise ValueError(f"no downloadable resolutions found (requested {requested!r})")


def _detect_ph_kind(data: dict) -> str:
    if "hdri" in data:
        return "hdri"
    for key in ("blend", "gltf", "Diffuse"):
        bucket = data.get(key)
        if isinstance(bucket, dict):
            for res_entry in bucket.values():
                if isinstance(res_entry, dict):
                    for fmt_entry in res_entry.values():
                        if isinstance(fmt_entry, dict):
                            url = str(fmt_entry.get("url") or "")
                            if "/Models/" in url:
                                return "model"
                            if "/Textures/" in url:
                                return "texture"
    if ("blend" in data or "gltf" in data) and "Diffuse" not in data:
        return "model"
    return "texture"


def _download_if_needed(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    payload = _http_get_bytes(url)
    if not payload:
        raise ValueError(f"empty response downloaded from {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(dest)
    return dest


@command("lookdev")
def fetch_polyhaven(
    ctx,
    asset_id,
    kind="auto",
    res="2k",
    target=None,
    name=None,
    scale=1.0,
    strength=1.0,
    rotation_deg=0.0,
    displacement_strength=0.08,
    apply=True,
    format="blend",
    cache_dir=None,
):
    """Fetch a CC0 HDRI, PBR texture set, or 3D model from Poly Haven's public API and cache locally (default `res='2k'`)."""
    if not isinstance(asset_id, str) or not _PH_ID_RE.match(asset_id.strip()):
        raise ValueError(f"asset_id must match [A-Za-z0-9_-]{{1,96}}, got {asset_id!r}")
    aid = asset_id.strip()
    k_req = str(kind).strip().lower()
    if k_req not in ("auto", "hdri", "texture", "model"):
        raise ValueError(f"kind must be 'auto', 'hdri', 'texture', or 'model', got {kind!r}")
    r_req = str(res).strip().lower()
    if r_req not in _PH_VALID_RES:
        raise ValueError(f"res must be one of {', '.join(_PH_VALID_RES)}, got {res!r}")
    m_fmt = str(format).strip().lower()
    if m_fmt not in ("blend", "gltf"):
        raise ValueError(f"format must be 'blend' or 'gltf', got {format!r}")
    if not isinstance(apply, bool):
        raise ValueError(f"apply must be a bool, got {apply!r}")
    sc = _num(scale, "scale", gt=0.0, hi=1000.0)
    st = _num(strength, "strength", lo=0.0, hi=100.0)
    rot = _num(rotation_deg, "rotation_deg", lo=-3600.0, hi=3600.0)
    disp = _num(displacement_strength, "displacement_strength", lo=0.0, hi=2.0)

    if cache_dir is not None:
        if not isinstance(cache_dir, str) or not cache_dir.strip():
            raise ValueError(f"cache_dir must be a non-empty path string, got {cache_dir!r}")
        root = Path(cache_dir).expanduser()
    else:
        env_home = os.environ.get("NULLMESH_HOME")
        root = (Path(env_home) if env_home else Path.home() / ".nullmesh") / "assets" / "polyhaven"

    asset_dir = root / aid / r_req
    manifest_file = asset_dir / "manifest.json"
    cached = False
    info: dict | None = None

    if manifest_file.is_file():
        try:
            cand = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            cand = None
        if isinstance(cand, dict):
            rec_files = cand.get("files") or []
            rec_kind = cand.get("kind")
            fmt_ok = rec_kind != "model" or cand.get("format") == m_fmt
            kind_ok = k_req == "auto" or rec_kind == k_req
            if (
                kind_ok
                and fmt_ok
                and rec_files
                and all(Path(fp).is_file() and Path(fp).stat().st_size > 0 for fp in rec_files)
            ):
                info = cand
                cached = True

    if info is None:
        meta_raw = _http_get_bytes(f"{_PH_API_BASE}/{aid}")
        data = json.loads(meta_raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"unexpected Poly Haven API payload for '{aid}'")
        resolved_kind = _detect_ph_kind(data) if k_req == "auto" else k_req
        files: list[str] = []

        if resolved_kind == "hdri":
            bucket = data.get("hdri")
            if not isinstance(bucket, dict) or not bucket:
                raise ValueError(f"Poly Haven asset '{aid}' has no HDRI files")
            chosen_res = _pick_res(bucket, r_req)
            entry = bucket[chosen_res].get("hdr") or bucket[chosen_res].get("exr")
            if not isinstance(entry, dict) or not entry.get("url"):
                raise ValueError(f"Poly Haven HDRI '{aid}' missing hdr/exr URL at {chosen_res}")
            ext = ".hdr" if bucket[chosen_res].get("hdr") else ".exr"
            dest = _safe_cache_path(asset_dir, f"{aid}_{chosen_res}{ext}")
            _download_if_needed(str(entry["url"]), dest)
            files.append(str(dest))
            info = {
                "asset_id": aid,
                "kind": "hdri",
                "res": chosen_res,
                "format": ext.lstrip("."),
                "path": str(dest),
                "files": files,
            }
        elif resolved_kind == "texture":
            map_specs = (
                ("albedo", "Diffuse"),
                ("roughness", "Rough"),
                ("normal", "nor_gl"),
                ("displacement", "Displacement"),
                ("ao", "AO"),
            )
            maps: dict[str, str] = {}
            chosen_res = r_req
            for out_key, ph_key in map_specs:
                bucket = data.get(ph_key)
                if not isinstance(bucket, dict) or not bucket:
                    continue
                chosen_res = _pick_res(bucket, r_req)
                res_entry = bucket[chosen_res]
                if not isinstance(res_entry, dict):
                    continue
                fmt_choice = next((f for f in ("jpg", "png", "exr") if isinstance(res_entry.get(f), dict) and res_entry[f].get("url")), None)
                if fmt_choice is None:
                    continue
                url = str(res_entry[fmt_choice]["url"])
                fname = Path(url.split("?")[0]).name or f"{aid}_{out_key}_{chosen_res}.{fmt_choice}"
                dest = _safe_cache_path(asset_dir, fname)
                _download_if_needed(url, dest)
                maps[out_key] = str(dest)
                files.append(str(dest))
            if not maps:
                raise ValueError(f"Poly Haven asset '{aid}' has no downloadable PBR texture maps")
            info = {
                "asset_id": aid,
                "kind": "texture",
                "res": chosen_res,
                "maps": maps,
                "files": files,
            }
        else:
            order = ("blend", "gltf") if m_fmt == "blend" else ("gltf", "blend")
            chosen_fmt = next((f for f in order if isinstance(data.get(f), dict) and data[f]), None)
            if chosen_fmt is None:
                raise ValueError(f"Poly Haven asset '{aid}' has no blend or gltf model files")
            bucket = data[chosen_fmt]
            chosen_res = _pick_res(bucket, r_req)
            entry = bucket[chosen_res].get(chosen_fmt)
            if not isinstance(entry, dict) or not entry.get("url"):
                raise ValueError(f"Poly Haven model '{aid}' missing {chosen_fmt} URL at {chosen_res}")
            main_url = str(entry["url"])
            main_name = Path(main_url.split("?")[0]).name or f"{aid}_{chosen_res}.{chosen_fmt}"
            main_dest = _safe_cache_path(asset_dir, main_name)
            _download_if_needed(main_url, main_dest)
            files.append(str(main_dest))
            includes = entry.get("include") or {}
            if isinstance(includes, dict):
                for rel_inc, inc_meta in includes.items():
                    if not isinstance(inc_meta, dict) or not inc_meta.get("url"):
                        continue
                    inc_dest = _safe_cache_path(asset_dir, str(rel_inc))
                    _download_if_needed(str(inc_meta["url"]), inc_dest)
                    files.append(str(inc_dest))
            info = {
                "asset_id": aid,
                "kind": "model",
                "res": chosen_res,
                "format": chosen_fmt,
                "path": str(main_dest),
                "files": files,
            }

        asset_dir.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text(json.dumps(info, indent=2), encoding="utf-8")

    applied: dict = {"status": False}
    extra = _load_extra(ctx.scene)
    resolved_kind = info["kind"]
    if apply:
        if resolved_kind == "hdri":
            hdr_path = str(info["path"])
            ctx.scene.set_lookdev_ext(json.dumps({
                "hdri_path": hdr_path,
                "hdri_strength": st,
                "hdri_rotation_deg": rot,
            }))
            world = dict(extra.get("world") or {})
            world["hdri_path"] = hdr_path
            world["hdri_strength"] = st
            world["hdri_rotation_deg"] = rot
            extra["world"] = world
            _save_extra(ctx.scene, extra)
            applied = {"status": True, "hdri_path": hdr_path, "strength": st, "rotation_deg": rot}
        elif resolved_kind == "texture" and target is not None:
            pbr_store = dict(extra.get("pbr_textures") or {})
            parts = ctx.scene.names(target)
            for pn in parts:
                m = ctx.scene.get_mesh(pn)
                meta = ctx.scene.get_part_meta(pn)
                if not m["uvs"]:
                    if "terrain" in (meta.get("tags") or []):
                        lo, hi = ctx.scene.bounds(pn)
                        sx = max(hi[0] - lo[0], 1e-6)
                        sy = max(hi[1] - lo[1], 1e-6)
                        uvs = [[(p[0] - lo[0]) / sx, (p[1] - lo[1]) / sy] for p in m["positions"]]
                        fmats = list(m.get("face_materials", [])) if m.get("face_materials") else None
                        ctx.scene.set_mesh(
                            pn,
                            m["positions"],
                            m["faces"],
                            uvs=uvs,
                            vertex_colors=m["vertex_colors"] or None,
                            vertex_ao=m["vertex_ao"] or None,
                            edge_wear=m["edge_wear"] or None,
                            face_materials=fmats,
                        )
                    else:
                        ctx.scene.auto_uv_unwrap(pn, "box", 1.0)
                pbr_store[pn] = {
                    "asset_id": aid,
                    "res": info["res"],
                    **info["maps"],
                    "uv_scale": [sc, sc],
                    "normal_strength": st,
                    "displacement_strength": disp,
                }
            extra["pbr_textures"] = pbr_store
            _save_extra(ctx.scene, extra)
            applied = {"status": True, "target": target, "parts": parts, "uv_scale": [sc, sc]}
        elif resolved_kind == "model":
            proto_key = str(name).strip() if name is not None else aid
            if not proto_key:
                raise ValueError(f"name must be non-empty when provided, got {name!r}")
            ext_assets = dict(extra.get("external_assets") or {})
            ext_assets[proto_key] = {
                "asset_id": aid,
                "res": info["res"],
                "format": info["format"],
                "path": str(info["path"]),
                "scale": sc,
            }
            extra["external_assets"] = ext_assets
            _save_extra(ctx.scene, extra)
            applied = {"status": True, "prototype": proto_key, "path": str(info["path"]), "format": info["format"]}

    out = {
        "type": "fetch_polyhaven",
        "asset_id": aid,
        "kind": resolved_kind,
        "res": info["res"],
        "cached": cached,
        "files": info["files"],
        "applied": applied,
    }
    if "path" in info:
        out["path"] = info["path"]
    if "maps" in info:
        out["maps"] = info["maps"]
    if resolved_kind == "model" and applied.get("status"):
        out["prototype"] = applied["prototype"]
    return out

