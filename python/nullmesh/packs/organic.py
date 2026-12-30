"""Organic pack: procedural trees, rocks, water, rivers, dunes, crystals, mushrooms, coral, ice, and starfields."""

from __future__ import annotations

import json
import math
import random

from .._nullmesh import Scene
from ..registry import command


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


def _req_vec3(val, label: str = "pos") -> tuple[float, float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number sequence, got {val!r}")
    return (
        _req_float(val[0], f"{label}[0]"),
        _req_float(val[1], f"{label}[1]"),
        _req_float(val[2], f"{label}[2]"),
    )


def _req_rgb(val, label: str = "color") -> list[float]:
    c = _req_vec3(val, label)
    return [_req_float(v, f"{label}[{i}]", 0.0, 100.0) for i, v in enumerate(c)]


def _req_seed(val) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (-2147483648 <= val <= 2147483647):
        raise ValueError(f"seed must be an integer between -2147483648 and 2147483647, got {val!r}")
    return val


def _unique_name(scene: Scene, base: str) -> str:
    existing = set(scene.names("all")) if len(scene) > 0 else set()
    if base not in existing and not any(n.startswith(f"{base}.") for n in existing):
        return base
    i = 2
    while f"{base}_{i}" in existing or any(n.startswith(f"{base}_{i}.") for n in existing):
        i += 1
    return f"{base}_{i}"


def _resolve_name(scene: Scene, name, default_base: str) -> str:
    if name is None:
        return _unique_name(scene, default_base)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    _check_name_free(scene, name)
    return name


def _check_name_free(scene: Scene, name: str) -> None:
    if len(scene) > 0:
        existing = set(scene.names("all"))
        if any(n == name or n.startswith(f"{name}.") for n in existing):
            raise ValueError(f"name '{name}' is already used")


def _smoothstep(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def _hash2(ix: int, iy: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def _hash3(ix: int, iy: int, iz: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def _noise2(x: float, y: float, seed: int) -> float:
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = _smoothstep(x - ix), _smoothstep(y - iy)
    a = _hash2(ix, iy, seed) + (_hash2(ix + 1, iy, seed) - _hash2(ix, iy, seed)) * fx
    b = _hash2(ix, iy + 1, seed) + (_hash2(ix + 1, iy + 1, seed) - _hash2(ix, iy + 1, seed)) * fx
    return a + (b - a) * fy


def _noise3(x: float, y: float, z: float, seed: int) -> float:
    ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = _smoothstep(x - ix), _smoothstep(y - iy), _smoothstep(z - iz)
    def lerp(a, b, t):
        return a + (b - a) * t
    c00 = lerp(_hash3(ix, iy, iz, seed), _hash3(ix + 1, iy, iz, seed), fx)
    c10 = lerp(_hash3(ix, iy + 1, iz, seed), _hash3(ix + 1, iy + 1, iz, seed), fx)
    c01 = lerp(_hash3(ix, iy, iz + 1, seed), _hash3(ix + 1, iy, iz + 1, seed), fx)
    c11 = lerp(_hash3(ix, iy + 1, iz + 1, seed), _hash3(ix + 1, iy + 1, iz + 1, seed), fx)
    return lerp(lerp(c00, c10, fy), lerp(c01, c11, fy), fz)


def _fbm2(x: float, y: float, seed: int, octaves: int = 3) -> float:
    amp, freq, total, norm = 0.5, 1.0, 0.0, 0.0
    for i in range(octaves):
        total += amp * _noise2(x * freq, y * freq, seed + i * 97)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / max(norm, 1e-9)


def _vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vmul(a, s: float):
    return (a[0] * s, a[1] * s, a[2] * s)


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


def _append_closed_tube(positions: list, faces: list, pts: list, radii: list, sides: int = 7) -> None:
    if len(pts) < 2:
        return
    rings = []
    prev_n = None
    for i, p in enumerate(pts):
        if i == 0:
            tang = _vnorm(_vsub(pts[1], pts[0]))
        elif i == len(pts) - 1:
            tang = _vnorm(_vsub(pts[-1], pts[-2]))
        else:
            tang = _vnorm(_vsub(pts[i + 1], pts[i - 1]))
        if prev_n is None:
            ref = (1.0, 0.0, 0.0) if abs(tang[0]) < 0.8 else (0.0, 1.0, 0.0)
            n = _vnorm(_vcross(tang, ref))
        else:
            dot = prev_n[0] * tang[0] + prev_n[1] * tang[1] + prev_n[2] * tang[2]
            proj = (prev_n[0] - tang[0] * dot, prev_n[1] - tang[1] * dot, prev_n[2] - tang[2] * dot)
            n = _vnorm(proj, _vnorm(_vcross(tang, (0.0, 0.0, 1.0) if abs(tang[2]) < 0.8 else (1.0, 0.0, 0.0))))
        b = _vnorm(_vcross(tang, n))
        prev_n = n
        r = max(float(radii[i]), 1e-5)
        rstart = len(positions)
        for s in range(sides):
            ang = (2.0 * math.pi * s) / sides
            ca, sa = math.cos(ang), math.sin(ang)
            positions.append([
                p[0] + (n[0] * ca + b[0] * sa) * r,
                p[1] + (n[1] * ca + b[1] * sa) * r,
                p[2] + (n[2] * ca + b[2] * sa) * r,
            ])
        rings.append(rstart)

    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([r0 + s, r0 + sn, r1 + sn])
            faces.append([r0 + s, r1 + sn, r1 + s])

    c0 = len(positions)
    positions.append([pts[0][0], pts[0][1], pts[0][2]])
    for s in range(sides):
        sn = (s + 1) % sides
        faces.append([c0, rings[0] + sn, rings[0] + s])
    c1 = len(positions)
    positions.append([pts[-1][0], pts[-1][1], pts[-1][2]])
    for s in range(sides):
        sn = (s + 1) % sides
        faces.append([c1, rings[-1] + s, rings[-1] + sn])


def _append_lathed_solid(positions: list, faces: list, origin, axis_z, profile: list[tuple[float, float]], sides: int = 12) -> None:
    """Append a closed solid of revolution around `axis_z` given `(r, z_offset)` profile pairs."""
    az = _vnorm(axis_z)
    ref = (1.0, 0.0, 0.0) if abs(az[0]) < 0.8 else (0.0, 1.0, 0.0)
    ax = _vnorm(_vcross(az, ref))
    ay = _vnorm(_vcross(az, ax))
    rings = []
    for r, zo in profile:
        r_safe = max(r, 1e-5)
        rstart = len(positions)
        for s in range(sides):
            ang = (2.0 * math.pi * s) / sides
            ca, sa = math.cos(ang), math.sin(ang)
            positions.append([
                origin[0] + az[0] * zo + (ax[0] * ca + ay[0] * sa) * r_safe,
                origin[1] + az[1] * zo + (ax[1] * ca + ay[1] * sa) * r_safe,
                origin[2] + az[2] * zo + (ax[2] * ca + ay[2] * sa) * r_safe,
            ])
        rings.append(rstart)
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([r0 + s, r0 + sn, r1 + sn])
            faces.append([r0 + s, r1 + sn, r1 + s])
    c0 = len(positions)
    positions.append([origin[0] + az[0] * profile[0][1], origin[1] + az[1] * profile[0][1], origin[2] + az[2] * profile[0][1]])
    for s in range(sides):
        sn = (s + 1) % sides
        faces.append([c0, rings[0] + sn, rings[0] + s])
    c1 = len(positions)
    positions.append([origin[0] + az[0] * profile[-1][1], origin[1] + az[1] * profile[-1][1], origin[2] + az[2] * profile[-1][1]])
    for s in range(sides):
        sn = (s + 1) % sides
        faces.append([c1, rings[-1] + s, rings[-1] + sn])


@command("shape")
def add_tree(
    ctx,
    style="oak",
    height=4.0,
    radius=None,
    levels=3,
    seed=42,
    pos=(0, 0, 0),
    name=None,
):
    """Add a procedural branching tree (`pine`, `oak`, or `dead`) anchored at `pos`."""
    if not isinstance(style, str) or style not in ("pine", "oak", "dead"):
        raise ValueError(f"style must be 'pine', 'oak', or 'dead', got {style!r}")
    h = _req_float(height, "height", 0.3, strict_min=False)
    lv = _req_int(levels, "levels", 1, 4)
    ox, oy, oz = _req_vec3(pos, "pos")
    trunk_r = h * 0.055 if radius is None else _req_float(radius, "radius", 0.01, strict_min=True)
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "tree")
    rng = random.Random(sd)

    wood_pos: list = []
    wood_faces: list = []
    leaf_pos: list = []
    leaf_faces: list = []

    if style == "pine":
        pts = [(ox, oy, oz), (ox + rng.uniform(-0.04, 0.04) * h, oy + rng.uniform(-0.04, 0.04) * h, oz + h * 0.5), (ox, oy, oz + h * 0.96)]
        _append_closed_tube(wood_pos, wood_faces, pts, [trunk_r, trunk_r * 0.65, trunk_r * 0.14], sides=8)
        tiers = max(3, lv + 2)
        for ti in range(tiers):
            u = ti / max(tiers - 1, 1)
            z_base = oz + h * (0.24 + 0.62 * u)
            tier_r = h * (0.34 * (1.0 - 0.68 * u))
            tier_h = h * (0.26 * (1.0 - 0.42 * u))
            profile = [(tier_r * 0.06, 0.0), (tier_r, tier_h * 0.14), (tier_r * 0.55, tier_h * 0.55), (0.01 * h, tier_h)]
            _append_lathed_solid(
                leaf_pos,
                leaf_faces,
                (ox + rng.uniform(-0.02, 0.02) * h, oy + rng.uniform(-0.02, 0.02) * h, z_base),
                (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 1.0),
                profile,
                sides=10,
            )
    else:
        tips: list[tuple[tuple[float, float, float], float]] = []

        def grow(start, direction, length, r0, depth):
            mid = _vadd(
                start,
                _vadd(
                    _vmul(direction, length * 0.52),
                    (rng.uniform(-0.12, 0.12) * length, rng.uniform(-0.12, 0.12) * length, rng.uniform(-0.04, 0.08) * length),
                ),
            )
            end = _vadd(start, _vmul(direction, length))
            r1 = r0 * 0.62
            _append_closed_tube(wood_pos, wood_faces, [start, mid, end], [r0, (r0 + r1) * 0.52, r1], sides=7 if depth == lv else 5)
            if depth <= 1:
                tips.append((end, r1))
                return
            n_children = rng.randint(2, 3) if style == "oak" else 2
            for ci in range(n_children):
                az = (2.0 * math.pi * ci) / n_children + rng.uniform(-0.55, 0.55)
                spread = rng.uniform(0.42, 0.82) if style == "oak" else rng.uniform(0.48, 0.95)
                child_dir = _vnorm((
                    direction[0] + math.cos(az) * spread,
                    direction[1] + math.sin(az) * spread,
                    max(0.18, direction[2] + rng.uniform(-0.12, 0.35)),
                ))
                grow(end, child_dir, length * rng.uniform(0.62, 0.80), r1, depth - 1)

        grow((ox, oy, oz), (rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), 1.0), h * 0.42, trunk_r, lv)

        if style == "oak":
            for tip_pt, tip_r in tips:
                cr = max(h * rng.uniform(0.13, 0.22), tip_r * 5.5)
                s = Scene()
                s.add_sphere(cr, 10)
                s.scale(rng.uniform(0.85, 1.25), rng.uniform(0.85, 1.25), rng.uniform(0.65, 0.95), "all")
                s.translate(tip_pt[0], tip_pt[1], tip_pt[2], "all")
                sm = s.get_mesh(s.names("all")[0])
                off = len(leaf_pos)
                leaf_pos.extend(sm["positions"])
                leaf_faces.extend([[f[0] + off, f[1] + off, f[2] + off] for f in sm["faces"]])

    tmp = Scene()
    parts: list[Scene] = []
    labels: list[str] = []
    t_part = Scene()
    t_part.add_mesh("trunk", wood_pos, wood_faces, tags=["tree", "organic"])
    bark_col = [0.24, 0.17, 0.12] if style != "dead" else [0.28, 0.25, 0.22]
    t_part.apply_material("trunk", "matte_clay", bark_col, 0.92, 0.0)
    parts.append(t_part)
    labels.append("trunk")
    if leaf_pos and leaf_faces:
        c_part = Scene()
        c_part.add_mesh("canopy", leaf_pos, leaf_faces, tags=["tree", "foliage"])
        fol_col = [0.10, 0.28, 0.12] if style == "pine" else [0.18, 0.38, 0.14]
        c_part.apply_material("canopy", "matte_clay", fol_col, 0.84, 0.0)
        parts.append(c_part)
        labels.append("canopy")
    tmp.add_group(parts, actual_name, labels, "tree")
    ctx.scene.absorb(tmp)


@command("shape")
def add_rock(
    ctx,
    size=1.0,
    detail=2,
    flatten=0.72,
    layered=False,
    seed=42,
    pos=(0, 0, 0),
    color=(0.44, 0.42, 0.39),
    name=None,
):
    """Add a faceted boulder or horizontally layered cliff stone seated at `pos`."""
    sz = _req_float(size, "size", 0.05, strict_min=True)
    det = _req_int(detail, "detail", 0, 3)
    flat = _req_float(flatten, "flatten", 0.2, 2.0)
    ox, oy, oz = _req_vec3(pos, "pos")
    col = _req_rgb(color, "color")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "rock")

    segs = {0: 8, 1: 12, 2: 20, 3: 32}[det]
    tmp = Scene()
    tmp.add_sphere(sz * 0.5, segs, actual_name)
    mesh = tmp.get_mesh(actual_name)
    new_pos = []
    min_z = float("inf")
    for p in mesh["positions"]:
        ln = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        nx, ny, nz = (p[0] / ln, p[1] / ln, p[2] / ln) if ln > 1e-9 else (0.0, 0.0, 1.0)
        n1 = _noise3(nx * 2.1 + 3.1, ny * 2.1 - 1.7, nz * 2.1 + 0.5, sd)
        n2 = _noise3(nx * 4.7, ny * 4.7, nz * 4.7, sd + 71)
        disp = 0.72 + 0.42 * n1 + 0.16 * n2
        if layered:
            strata = math.sin(nz * 11.0 + n1 * 2.0)
            disp *= 0.90 + 0.14 * (1.0 if strata > 0.0 else -0.6)
        x = p[0] * disp * 1.08
        y = p[1] * disp * 0.96
        z = p[2] * disp * flat
        if z < min_z:
            min_z = z
        new_pos.append([x, y, z])
    for p in new_pos:
        p[0] += ox
        p[1] += oy
        p[2] += oz - min_z
    tmp.set_mesh(actual_name, new_pos, mesh["faces"])
    tmp.set_part_meta(actual_name, tags=["rock", "organic"])
    tmp.apply_material(actual_name, "matte_clay", col, 0.89, 0.02)
    ctx.scene.absorb(tmp)


@command("shape")
def add_water_plane(
    ctx,
    size=10.0,
    depth=None,
    z=0.0,
    ripple_amp=0.05,
    ripple_freq=1.6,
    resolution=32,
    color=(0.08, 0.28, 0.38),
    seed=42,
    name=None,
):
    """Add a rippled refractive watertight water surface slab centered at elevation `z`."""
    w = _req_float(size, "size", 0.2, strict_min=True)
    d = w if depth is None else _req_float(depth, "depth", 0.2, strict_min=True)
    z0 = _req_float(z, "z")
    amp = _req_float(ripple_amp, "ripple_amp", 0.0, 2.0)
    freq = _req_float(ripple_freq, "ripple_freq", 0.05, 50.0)
    res = _req_int(resolution, "resolution", 4, 128)
    col = _req_rgb(color, "color")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "water")

    slab_t = max(0.12, amp * 3.0)
    base_z = z0 - slab_t
    cols = res + 1
    heights = []
    for j in range(cols):
        y = (j / res - 0.5) * d
        for i in range(cols):
            x = (i / res - 0.5) * w
            rip = (
                0.55 * math.sin(x * freq + y * freq * 0.45 + sd * 0.13)
                + 0.30 * math.cos(y * freq * 1.35 - x * freq * 0.3 + sd * 0.29)
                + 0.15 * (_noise2(x * freq * 0.8, y * freq * 0.8, sd) * 2.0 - 1.0)
            )
            heights.append(z0 + amp * rip)
    tmp = Scene()
    tmp.add_terrain_mesh(w, d, res, res, heights, base_z, actual_name)
    tmp.set_material_ext(
        actual_name,
        json.dumps(
            {
                "preset": "glass",
                "base_color": col,
                "roughness": 0.04,
                "metallic": 0.05,
                "ior": 1.333,
                "transmission": 0.65,
                "opacity": 0.85,
                "wetness": 1.0,
            }
        ),
    )
    ctx.scene.absorb(tmp)


@command("shape")
def add_river_path(
    ctx,
    width=10.0,
    depth=14.0,
    river_width=2.2,
    meander=2.4,
    carve_depth=0.65,
    resolution=32,
    seed=42,
    water=True,
    name=None,
):
    """Carve a meandering riverbed through a terrain slab, optionally adding a water surface."""
    w = _req_float(width, "width", 1.0, strict_min=False)
    d = _req_float(depth, "depth", 1.0, strict_min=False)
    rw = _req_float(river_width, "river_width", 0.2, w * 0.85)
    meand = _req_float(meander, "meander", 0.0, w * 0.6)
    cd = _req_float(carve_depth, "carve_depth", 0.05, 10.0)
    res = _req_int(resolution, "resolution", 6, 128)
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "river")

    base_h = cd + 0.55
    cols = res + 1
    heights = []
    phase = (sd % 97) * 0.17
    for j in range(cols):
        v = j / res
        y = (v - 0.5) * d
        center_x = math.sin(v * math.pi * 2.0 + phase) * meand * 0.5
        for i in range(cols):
            u = i / res
            x = (u - 0.5) * w
            dist = abs(x - center_x)
            bank_t = max(0.0, min(1.0, dist / max(rw * 0.65, 1e-4)))
            carve = (1.0 - _smoothstep(bank_t)) * cd
            hill = _fbm2(u * 2.8, v * 2.8, sd) * 0.45 * _smoothstep(bank_t)
            heights.append(base_h - carve + hill)

    tmp = Scene()
    if water:
        bed_s = Scene()
        bed_s.add_terrain_mesh(w, d, res, res, heights, 0.0, "bed")
        bed_s.apply_material("bed", "matte_clay", [0.32, 0.30, 0.24], 0.9, 0.0)
        water_z = base_h - cd * 0.42
        w_heights = [water_z + 0.02 * math.sin((i / res) * 14.0 + (j / res) * 9.0) for j in range(cols) for i in range(cols)]
        wat_s = Scene()
        wat_s.add_terrain_mesh(w * 0.98, d * 0.98, res, res, w_heights, 0.05, "water")
        wat_s.set_material_ext(
            "water",
            json.dumps(
                {
                    "preset": "glass",
                    "base_color": [0.09, 0.30, 0.40],
                    "roughness": 0.05,
                    "ior": 1.333,
                    "transmission": 0.6,
                    "opacity": 0.80,
                    "wetness": 1.0,
                }
            ),
        )
        tmp.add_group([bed_s, wat_s], actual_name, ["bed", "water"], "river")
    else:
        tmp.add_terrain_mesh(w, d, res, res, heights, 0.0, actual_name)
        tmp.apply_material(actual_name, "matte_clay", [0.32, 0.30, 0.24], 0.9, 0.0)
    ctx.scene.absorb(tmp)


@command("shape")
def add_sand_dunes(
    ctx,
    size=16.0,
    depth=None,
    height=2.2,
    resolution=32,
    wind_deg=25.0,
    ridge_sharpness=1.6,
    seed=42,
    name=None,
):
    """Add wind-sculpted desert sand dunes with sharp sinuous ridges."""
    w = _req_float(size, "size", 0.5, strict_min=False)
    d = w if depth is None else _req_float(depth, "depth", 0.5, strict_min=False)
    h = _req_float(height, "height", 0.05, strict_min=False)
    res = _req_int(resolution, "resolution", 6, 128)
    ang = math.radians(_req_float(wind_deg, "wind_deg", -360.0, 360.0))
    sharp = _req_float(ridge_sharpness, "ridge_sharpness", 0.5, 4.0)
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "dunes")

    ca, sa = math.cos(ang), math.sin(ang)
    cols = res + 1
    heights = []
    for j in range(cols):
        v = j / res - 0.5
        for i in range(cols):
            u = i / res - 0.5
            rx = u * ca - v * sa
            ry = u * sa + v * ca
            warp = (_fbm2(rx * 2.2 + 1.3, ry * 2.2 - 0.8, sd) - 0.5) * 0.65
            ridge = 1.0 - abs(math.sin((rx * 2.8 + warp) * math.pi))
            ridge = ridge ** sharp
            ripple = 0.08 * math.sin((rx * 22.0 + warp * 4.0) * math.pi)
            heights.append(0.45 + max(0.0, ridge + ripple * 0.4) * h)

    tmp = Scene()
    tmp.add_terrain_mesh(w, d, res, res, heights, 0.0, actual_name)
    tmp.apply_material(actual_name, "matte_clay", [0.80, 0.67, 0.46], 0.90, 0.0)
    ctx.scene.absorb(tmp)


@command("shape")
def add_crystals(
    ctx,
    count=7,
    height=1.2,
    radius=0.18,
    spread=0.5,
    color=(0.45, 0.78, 1.0),
    seed=42,
    pos=(0, 0, 0),
    name=None,
):
    """Add a cluster of tilted hexagonal mineral crystals with pointed terminations."""
    n = _req_int(count, "count", 1, 40)
    h = _req_float(height, "height", 0.05, strict_min=False)
    r = _req_float(radius, "radius", 0.01, strict_min=True)
    sp = _req_float(spread, "spread", 0.0, 20.0)
    col = _req_rgb(color, "color")
    ox, oy, oz = _req_vec3(pos, "pos")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "crystals")
    rng = random.Random(sd)

    c_pos: list = []
    c_faces: list = []
    for i in range(n):
        frac = 0.0 if i == 0 else rng.uniform(0.18, 1.0)
        az = rng.uniform(0.0, math.pi * 2.0)
        dist = sp * frac
        cx = ox + math.cos(az) * dist
        cy = oy + math.sin(az) * dist
        tilt = 0.08 if i == 0 else rng.uniform(0.18, 0.68)
        axis = _vnorm((math.cos(az) * math.sin(tilt), math.sin(az) * math.sin(tilt), math.cos(tilt)))
        h_i = h * (1.0 if i == 0 else rng.uniform(0.42, 0.92))
        r_i = r * (1.05 if i == 0 else rng.uniform(0.55, 1.0))
        profile = [
            (r_i * 0.92, 0.0),
            (r_i, h_i * 0.72),
            (r_i * 0.06, h_i),
        ]
        _append_lathed_solid(c_pos, c_faces, (cx, cy, oz - r_i * 0.15), axis, profile, sides=6)

    tmp = Scene()
    tmp.add_mesh(actual_name, c_pos, c_faces, tags=["crystals", "organic"])
    tmp.set_material_ext(
        actual_name,
        json.dumps(
            {
                "preset": "glass",
                "base_color": col,
                "roughness": 0.08,
                "ior": 1.56,
                "transmission": 0.58,
                "opacity": 0.88,
                "emissive_color": col,
                "emissive_strength": 0.25,
            }
        ),
    )
    ctx.scene.absorb(tmp)


@command("shape")
def add_mushrooms(
    ctx,
    count=6,
    height=0.45,
    cap_radius=0.18,
    spread=0.6,
    color=(0.76, 0.22, 0.16),
    seed=42,
    pos=(0, 0, 0),
    name=None,
):
    """Add a procedural cluster of organic mushrooms with curved stems and domed caps."""
    n = _req_int(count, "count", 1, 40)
    h = _req_float(height, "height", 0.05, strict_min=False)
    cr = _req_float(cap_radius, "cap_radius", 0.02, strict_min=True)
    sp = _req_float(spread, "spread", 0.0, 20.0)
    col = _req_rgb(color, "color")
    ox, oy, oz = _req_vec3(pos, "pos")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "mushrooms")
    rng = random.Random(sd)

    stem_pos: list = []
    stem_faces: list = []
    cap_pos: list = []
    cap_faces: list = []
    for i in range(n):
        az = (2.0 * math.pi * i) / max(n, 1) + rng.uniform(-0.35, 0.35)
        dist = 0.0 if i == 0 else sp * rng.uniform(0.3, 1.0)
        mx = ox + math.cos(az) * dist
        my = oy + math.sin(az) * dist
        sc = 1.0 if i == 0 else rng.uniform(0.55, 1.1)
        h_i = h * sc
        cr_i = cr * sc
        sr_i = cr_i * 0.22
        lean_x = math.cos(az) * h_i * rng.uniform(0.05, 0.22)
        lean_y = math.sin(az) * h_i * rng.uniform(0.05, 0.22)
        pts = [
            (mx, my, oz),
            (mx + lean_x * 0.45, my + lean_y * 0.45, oz + h_i * 0.45),
            (mx + lean_x, my + lean_y, oz + h_i * 0.85),
        ]
        _append_closed_tube(stem_pos, stem_faces, pts, [sr_i * 1.18, sr_i * 0.85, sr_i * 0.72], sides=8)
        top_pt = pts[-1]
        cap_profile = [
            (cr_i * 0.25, -cr_i * 0.05),
            (cr_i * 0.98, 0.0),
            (cr_i, cr_i * 0.14),
            (cr_i * 0.72, cr_i * 0.42),
            (cr_i * 0.32, cr_i * 0.56),
            (cr_i * 0.04, cr_i * 0.60),
        ]
        cap_axis = _vnorm((lean_x, lean_y, h_i))
        _append_lathed_solid(cap_pos, cap_faces, top_pt, cap_axis, cap_profile, sides=14)

    tmp = Scene()
    st_s = Scene()
    st_s.add_mesh("stems", stem_pos, stem_faces, tags=["mushrooms", "organic"])
    st_s.apply_material("stems", "matte_clay", [0.85, 0.79, 0.68], 0.82, 0.0)
    cp_s = Scene()
    cp_s.add_mesh("caps", cap_pos, cap_faces, tags=["mushrooms", "organic"])
    cp_s.set_material_ext(
        "caps",
        json.dumps(
            {
                "preset": "matte_clay",
                "base_color": col,
                "roughness": 0.48,
                "subsurface": 0.28,
                "subsurface_color": [min(1.0, col[0] * 1.2), col[1] * 0.7, col[2] * 0.6],
            }
        ),
    )
    tmp.add_group([st_s, cp_s], actual_name, ["stems", "caps"], "mushrooms")
    ctx.scene.absorb(tmp)


@command("shape")
def add_coral(
    ctx,
    style="branching",
    branches=10,
    height=1.0,
    radius=0.06,
    color=(0.92, 0.38, 0.32),
    seed=42,
    pos=(0, 0, 0),
    name=None,
):
    """Add organic branching reef coral or cellular brain-coral dome formations."""
    if not isinstance(style, str) or style not in ("branching", "lattice"):
        raise ValueError(f"style must be 'branching' or 'lattice', got {style!r}")
    n = _req_int(branches, "branches", 2, 40)
    h = _req_float(height, "height", 0.1, strict_min=False)
    r = _req_float(radius, "radius", 0.01, strict_min=True)
    col = _req_rgb(color, "color")
    ox, oy, oz = _req_vec3(pos, "pos")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "coral")
    rng = random.Random(sd)

    c_pos: list = []
    c_faces: list = []
    if style == "branching":
        def branch(pt, dvec, length, rad, depth):
            p1 = _vadd(pt, _vmul(_vnorm(_vadd(dvec, (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 0.1))), length * 0.52))
            p2 = _vadd(pt, _vmul(dvec, length))
            _append_closed_tube(c_pos, c_faces, [pt, p1, p2], [rad, rad * 0.85, rad * 0.66], sides=7)
            if depth <= 0:
                return
            for sgn in (-1.0, 1.0):
                az = rng.uniform(0.0, math.pi * 2.0)
                nd = _vnorm((dvec[0] + math.cos(az) * 0.55 * sgn, dvec[1] + math.sin(az) * 0.55, max(0.25, dvec[2] + rng.uniform(0.0, 0.35))))
                branch(p2, nd, length * rng.uniform(0.68, 0.84), rad * 0.72, depth - 1)

        roots = max(2, min(n, 6))
        for ri in range(roots):
            az = (2.0 * math.pi * ri) / roots + rng.uniform(-0.3, 0.3)
            dvec = _vnorm((math.cos(az) * 0.42, math.sin(az) * 0.42, 1.0))
            branch((ox + math.cos(az) * r * 0.8, oy + math.sin(az) * r * 0.8, oz), dvec, h * rng.uniform(0.35, 0.50), r, 2)
    else:
        # Cellular dome lattice of overlapping organic tubes/ribs.
        dome = Scene()
        dome.add_sphere(h * 0.55, 22, "d")
        dm = dome.get_mesh("d")
        new_pos = []
        min_z = float("inf")
        for p in dm["positions"]:
            x, y, z = p[0], p[1], p[2] * 0.72
            ridge = 0.88 + 0.16 * math.sin(x * 18.0 + math.sin(y * 14.0) * 1.8) * math.cos(z * 16.0)
            ridge += 0.08 * _noise3(x * 9.0, y * 9.0, z * 9.0, sd)
            np = [x * ridge, y * ridge, z * ridge]
            min_z = min(min_z, np[2])
            new_pos.append(np)
        for p in new_pos:
            p[0] += ox
            p[1] += oy
            p[2] += oz - min_z
        c_pos, c_faces = new_pos, dm["faces"]

    tmp = Scene()
    tmp.add_mesh(actual_name, c_pos, c_faces, tags=["coral", "organic"])
    tmp.set_material_ext(
        actual_name,
        json.dumps({"preset": "matte_clay", "base_color": col, "roughness": 0.76, "subsurface": 0.22, "subsurface_color": col}),
    )
    ctx.scene.absorb(tmp)


@command("shape")
def add_ice_sheet(
    ctx,
    size=8.0,
    depth=None,
    thickness=0.22,
    cracks=5,
    z=0.0,
    resolution=24,
    seed=42,
    name=None,
):
    """Add a cracked translucent frozen ice sheet slab at elevation `z`."""
    w = _req_float(size, "size", 0.2, strict_min=True)
    d = w if depth is None else _req_float(depth, "depth", 0.2, strict_min=True)
    th = _req_float(thickness, "thickness", 0.02, strict_min=True)
    n_cracks = _req_int(cracks, "cracks", 0, 32)
    z0 = _req_float(z, "z")
    res = _req_int(resolution, "resolution", 6, 128)
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "ice_sheet")

    cols = res + 1
    heights = []
    for j in range(cols):
        v = j / res
        for i in range(cols):
            u = i / res
            bump = (_fbm2(u * 4.5, v * 4.5, sd) - 0.5) * th * 0.25
            heights.append(z0 + bump)
    tmp = Scene()
    slab_s = Scene()
    slab_name = "slab" if n_cracks > 0 else actual_name
    slab_s.add_terrain_mesh(w, d, res, res, heights, z0 - th, slab_name)
    slab_s.set_material_ext(
        slab_name,
        json.dumps(
            {
                "preset": "glass",
                "base_color": [0.76, 0.90, 0.98],
                "roughness": 0.14,
                "ior": 1.31,
                "transmission": 0.55,
                "opacity": 0.88,
                "subsurface": 0.25,
                "subsurface_color": [0.55, 0.82, 0.98],
            }
        ),
    )

    if n_cracks > 0:
        rng = random.Random(sd + 19)
        cp: list = []
        cf: list = []
        for _ in range(n_cracks):
            ang = rng.uniform(0.0, math.pi * 2.0)
            cx = rng.uniform(-w * 0.35, w * 0.35)
            cy = rng.uniform(-d * 0.35, d * 0.35)
            pts = []
            rads = []
            for s in range(7):
                pts.append((cx, cy, z0 + th * 0.08))
                rads.append(max(w * 0.005 * (1.0 - s * 0.1), 0.004))
                ang += rng.uniform(-0.55, 0.55)
                cx += math.cos(ang) * min(w, d) * 0.08
                cy += math.sin(ang) * min(w, d) * 0.08
            _append_closed_tube(cp, cf, pts, rads, sides=4)
        cr_s = Scene()
        cr_s.add_mesh("cracks", cp, cf, tags=["ice_sheet", "fx"])
        cr_s.set_material_ext(
            "cracks",
            json.dumps({"preset": "ceramic_white", "base_color": [0.92, 0.97, 1.0], "roughness": 0.25, "role": "fx"}),
        )
        tmp.add_group([slab_s, cr_s], actual_name, ["slab", "cracks"], "ice_sheet")
        ctx.scene.absorb(tmp)
    else:
        ctx.scene.absorb(slab_s)


@command("lookdev")
def add_starfield(
    ctx,
    count=120,
    radius=45.0,
    color_a=(0.01, 0.015, 0.04),
    color_b=(0.10, 0.04, 0.18),
    seed=42,
    name="starfield",
):
    """Enable the deep-space procedural nebula starfield backdrop and add distant emissive FX star points."""
    n = _req_int(count, "count", 0, 500)
    rad = _req_float(radius, "radius", 2.0, 5000.0)
    ca = _req_rgb(color_a, "color_a")
    cb = _req_rgb(color_b, "color_b")
    sd = _req_seed(seed)
    ctx.scene.set_lookdev_ext(
        json.dumps(
            {
                "backdrop_mode": "starfield",
                "backdrop_color_a": ca,
                "backdrop_color_b": cb,
                "backdrop_seed": sd,
            }
        )
    )
    if n > 0:
        existing = set(ctx.scene.names("all")) if len(ctx.scene) > 0 else set()
        if name in existing:
            ctx.scene.remove_part(name)
        rng = random.Random(sd)
        golden = math.pi * (3.0 - math.sqrt(5.0))
        pos: list = []
        faces: list = []
        base_r = max(rad * 0.0045, 0.04)
        # Compact octahedron per star so even 200 stars stay fast and tiny.
        oct_v = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        oct_f = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
        for i in range(n):
            zz = 1.0 - 2.0 * (i + 0.5) / n
            rr = math.sqrt(max(0.0, 1.0 - zz * zz))
            th = golden * i + rng.uniform(-0.25, 0.25)
            d = rad * rng.uniform(0.88, 1.12)
            sx, sy, sz = d * rr * math.cos(th), d * rr * math.sin(th), d * zz
            sr = base_r * rng.uniform(0.5, 1.8)
            idx = len(pos)
            for vx, vy, vz in oct_v:
                pos.append([sx + vx * sr, sy + vy * sr, sz + vz * sr])
            for a, b, c in oct_f:
                faces.append([idx + a, idx + b, idx + c])
        tmp = Scene()
        tmp.add_mesh(name, pos, faces, tags=["starfield", "fx"])
        tmp.set_material_ext(
            name,
            json.dumps(
                {
                    "preset": "ceramic_white",
                    "base_color": [0.95, 0.97, 1.0],
                    "emissive_color": [0.92, 0.95, 1.0],
                    "emissive_strength": 6.0,
                    "additive": True,
                    "role": "fx",
                }
            ),
        )
        ctx.scene.absorb(tmp)
