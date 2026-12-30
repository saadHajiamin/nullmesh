"""Primitives pack: parametric box, cylinder, UV/icosphere, torus, and subdivided plane."""

from __future__ import annotations

import math

from .._nullmesh import Scene
from ..registry import command


def _num(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def _pos_num(value, label: str) -> float:
    v = _num(value, label)
    if v <= 0.0:
        raise ValueError(f"{label} must be positive, got {value!r}")
    return v


def _int_range(value, label: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise ValueError(f"{label} must be an integer between {lo} and {hi}, got {value!r}")
    return value


def _place(shape: Scene, x: float, y: float, z: float) -> None:
    if x != 0.0 or y != 0.0 or z != 0.0:
        shape.translate(x, y, z, "all")


def _normalize(v: tuple[float, float, float]) -> list[float]:
    ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if ln <= 1e-12:
        return [0.0, 0.0, 1.0]
    return [v[0] / ln, v[1] / ln, v[2] / ln]


def _icosphere_mesh(radius: float, subdivisions: int):
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw_verts = [
        (-1.0, phi, 0.0), (1.0, phi, 0.0), (-1.0, -phi, 0.0), (1.0, -phi, 0.0),
        (0.0, -1.0, phi), (0.0, 1.0, phi), (0.0, -1.0, -phi), (0.0, 1.0, -phi),
        (phi, 0.0, -1.0), (phi, 0.0, 1.0), (-phi, 0.0, -1.0), (-phi, 0.0, 1.0),
    ]
    verts = [_normalize(v) for v in raw_verts]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]

    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            idx = mid_cache.get(key)
            if idx is None:
                va, vb = verts[a], verts[b]
                verts.append(_normalize((va[0] + vb[0], va[1] + vb[1], va[2] + vb[2])))
                idx = len(verts) - 1
                mid_cache[key] = idx
            return idx

        next_faces = []
        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            next_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = next_faces

    # Guarantee strictly outward CCW winding for every triangle.
    out_faces = []
    for a, b, c in faces:
        va, vb, vc = verts[a], verts[b], verts[c]
        e1 = (vb[0] - va[0], vb[1] - va[1], vb[2] - va[2])
        e2 = (vc[0] - va[0], vc[1] - va[1], vc[2] - va[2])
        n = (
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        )
        cx, cy, cz = va[0] + vb[0] + vc[0], va[1] + vb[1] + vc[1], va[2] + vb[2] + vc[2]
        if n[0] * cx + n[1] * cy + n[2] * cz < 0.0:
            out_faces.append([a, c, b])
        else:
            out_faces.append([a, b, c])

    positions = [[v[0] * radius, v[1] * radius, v[2] * radius] for v in verts]
    uvs = [
        [0.5 + math.atan2(v[1], v[0]) / math.tau, 0.5 + math.asin(max(-1.0, min(1.0, v[2]))) / math.pi]
        for v in verts
    ]
    return positions, out_faces, uvs


@command("shape")
def add_box(ctx, w=1.0, d=1.0, h=1.0, x=0.0, y=0.0, z=0.0, name=None):
    """Add a parametric rectangular prism centered at `(x, y, z)`."""
    w = _pos_num(w, "w")
    d = _pos_num(d, "d")
    h = _pos_num(h, "h")
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")
    shape = Scene()
    shape.add_box(w, d, h)
    _place(shape, x, y, z)
    ctx.scene.add_part(shape, name, "box")


@command("shape")
def add_cylinder(ctx, r=0.5, h=1.0, segments=None, x=0.0, y=0.0, z=0.0, smooth=True, name=None):
    """Add a smooth or faceted cylinder/tube centered at `(x, y, z)`."""
    r = _pos_num(r, "r")
    h = _pos_num(h, "h")
    if not isinstance(smooth, bool):
        raise ValueError(f"smooth must be a bool, got {smooth!r}")
    seg = (64 if smooth else 12) if segments is None else _int_range(segments, "segments", 3, 512)
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")
    shape = Scene()
    shape.add_cylinder(r, h, seg)
    _place(shape, x, y, z)
    ctx.scene.add_part(shape, name, "cylinder")


@command("shape")
def add_sphere(ctx, r=0.5, segments=48, kind="uv", subdivisions=2, x=0.0, y=0.0, z=0.0, name=None):
    """Add a UV sphere (`kind='uv'`) or subdivided icosphere (`kind='ico'`)."""
    r = _pos_num(r, "r")
    if kind not in ("uv", "ico"):
        raise ValueError(f"kind must be 'uv' or 'ico', got {kind!r}")
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")
    shape = Scene()
    if kind == "uv":
        seg = _int_range(segments, "segments", 6, 256)
        shape.add_sphere(r, seg)
    else:
        sub = _int_range(subdivisions, "subdivisions", 0, 5)
        positions, faces, uvs = _icosphere_mesh(r, sub)
        shape.add_mesh("sphere", positions, faces, uvs=uvs)
    _place(shape, x, y, z)
    ctx.scene.add_part(shape, name, "sphere")


@command("shape")
def add_torus(
    ctx,
    major_radius=1.0,
    minor_radius=0.25,
    major_segments=48,
    minor_segments=24,
    x=0.0,
    y=0.0,
    z=0.0,
    name=None,
):
    """Add a closed watertight torus (ring/donut) centered at `(x, y, z)` in the XY plane."""
    maj_r = _pos_num(major_radius, "major_radius")
    min_r = _pos_num(minor_radius, "minor_radius")
    if min_r >= maj_r:
        raise ValueError(
            f"minor_radius ({min_r}) must be smaller than major_radius ({maj_r}) to avoid self-intersection"
        )
    maj_s = _int_range(major_segments, "major_segments", 6, 256)
    min_s = _int_range(minor_segments, "minor_segments", 3, 128)
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")

    positions = []
    uvs = []
    for i in range(maj_s):
        u = math.tau * i / maj_s
        cu, su = math.cos(u), math.sin(u)
        for j in range(min_s):
            v = math.tau * j / min_s
            cv, sv = math.cos(v), math.sin(v)
            rr = maj_r + min_r * cv
            positions.append([rr * cu, rr * su, min_r * sv])
            uvs.append([i / maj_s, j / min_s])

    faces = []
    for i in range(maj_s):
        ni = (i + 1) % maj_s
        for j in range(min_s):
            nj = (j + 1) % min_s
            a = i * min_s + j
            b = ni * min_s + j
            c = ni * min_s + nj
            d = i * min_s + nj
            faces.append([a, b, c])
            faces.append([a, c, d])

    shape = Scene()
    shape.add_mesh("torus", positions, faces, uvs=uvs)
    _place(shape, x, y, z)
    ctx.scene.add_part(shape, name, "torus")


@command("shape")
def add_plane(
    ctx,
    width=10.0,
    depth=10.0,
    segments_x=10,
    segments_y=10,
    thickness=0.0,
    x=0.0,
    y=0.0,
    z=0.0,
    name=None,
):
    """Add a subdivided grid plane in the XY plane (`thickness > 0` builds a watertight slab)."""
    w = _pos_num(width, "width")
    d = _pos_num(depth, "depth")
    sx = _int_range(segments_x, "segments_x", 1, 256)
    sy = _int_range(segments_y, "segments_y", 1, 256)
    t = _num(thickness, "thickness")
    if t < 0.0:
        raise ValueError(f"thickness cannot be negative, got {thickness!r}")
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")

    cols = sx + 1
    rows = sy + 1
    positions = []
    uvs = []
    z_top = t * 0.5
    for iy in range(rows):
        vy = -d * 0.5 + d * iy / sy
        for ix in range(cols):
            vx = -w * 0.5 + w * ix / sx
            positions.append([vx, vy, z_top])
            uvs.append([ix / sx, iy / sy])

    faces = []
    for iy in range(sy):
        for ix in range(sx):
            a = iy * cols + ix
            b = a + 1
            c = a + cols + 1
            e = a + cols
            faces.append([a, b, c])
            faces.append([a, c, e])

    if t > 0.0:
        n_top = len(positions)
        z_bot = -t * 0.5
        for iy in range(rows):
            vy = -d * 0.5 + d * iy / sy
            for ix in range(cols):
                vx = -w * 0.5 + w * ix / sx
                positions.append([vx, vy, z_bot])
                uvs.append([ix / sx, iy / sy])
        for iy in range(sy):
            for ix in range(sx):
                a = n_top + iy * cols + ix
                b = a + 1
                c = a + cols + 1
                e = a + cols
                faces.append([a, c, b])
                faces.append([a, e, c])
        # Front (iy=0, normal -Y) & back (iy=sy, normal +Y) skirts
        for ix in range(sx):
            ta, tb = ix, ix + 1
            ba, bb = n_top + ta, n_top + tb
            faces.append([ta, ba, bb])
            faces.append([ta, bb, tb])
            row_off = sy * cols
            ta, tb = row_off + ix, row_off + ix + 1
            ba, bb = n_top + ta, n_top + tb
            faces.append([ta, bb, ba])
            faces.append([ta, tb, bb])
        # Left (ix=0, normal -X) & right (ix=sx, normal +X) skirts
        for iy in range(sy):
            ta, tb = iy * cols, (iy + 1) * cols
            ba, bb = n_top + ta, n_top + tb
            faces.append([ta, tb, bb])
            faces.append([ta, bb, ba])
            ta, tb = iy * cols + sx, (iy + 1) * cols + sx
            ba, bb = n_top + ta, n_top + tb
            faces.append([ta, bb, tb])
            faces.append([ta, ba, bb])

    shape = Scene()
    shape.add_mesh("plane", positions, faces, uvs=uvs)
    _place(shape, x, y, z)
    ctx.scene.add_part(shape, name, "plane")
