"""Nature pack: watertight terrain slabs, BVH surface scattering, puddles, moss, and rubble."""

from __future__ import annotations

import json
import math
import random

from .._nullmesh import Scene
from ..registry import command


def _smoothstep(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def _hash2(ix: int, iy: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def _value_noise(x: float, y: float, seed: int) -> float:
    ix = math.floor(x)
    iy = math.floor(y)
    fx = _smoothstep(x - ix)
    fy = _smoothstep(y - iy)
    v00 = _hash2(ix, iy, seed)
    v10 = _hash2(ix + 1, iy, seed)
    v01 = _hash2(ix, iy + 1, seed)
    v11 = _hash2(ix + 1, iy + 1, seed)
    top = v00 + (v10 - v00) * fx
    bot = v01 + (v11 - v01) * fx
    return top + (bot - top) * fy


def _fbm(u: float, v: float, seed: int) -> float:
    amp = 0.5
    freq = 2.0
    total = 0.0
    norm = 0.0
    for oct_i in range(3):
        total += amp * _value_noise(u * freq, v * freq, seed + oct_i * 97)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm


def _sample_surface(ctx, target, count: int, max_slope_deg: float, rng: random.Random, margin: float = 0.08):
    if target is None:
        span = 3.0
        if len(ctx.scene) > 0:
            lo, hi = ctx.scene.bounds("all")
            cx, cy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
            span = max(hi[0] - lo[0], hi[1] - lo[1], 1.0) * 0.45
            z = lo[2]
        else:
            cx, cy, z = 0.0, 0.0, 0.0
        pts = []
        for _ in range(count):
            pts.append((cx + rng.uniform(-span, span), cy + rng.uniform(-span, span), z))
        return pts, span

    lo, hi = ctx.scene.bounds(target)
    sx, sy = hi[0] - lo[0], hi[1] - lo[1]
    mx = sx * min(max(float(margin), 0.0), 0.45)
    my = sy * min(max(float(margin), 0.0), 0.45)
    x0, x1 = lo[0] + mx, hi[0] - mx
    y0, y1 = lo[1] + my, hi[1] - my
    candidates = [(rng.uniform(x0, x1), rng.uniform(y0, y1)) for _ in range(max(count * 8, 24))]
    hits = ctx.scene.raycast_surface_points(target, candidates)
    placed = []
    for (x, y), hit in zip(candidates, hits):
        if hit is None:
            continue
        hz, n = hit
        nz = max(-1.0, min(1.0, n[2]))
        if nz <= 0.0:
            continue
        slope = math.degrees(math.acos(nz))
        if slope <= max_slope_deg:
            placed.append((x, y, hz))
            if len(placed) >= count:
                break
    return placed, max(sx, sy) * 0.5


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


def _tag_parts(scene: Scene, target_or_names, add_tags: tuple[str, ...]) -> None:
    pnames = scene.names(target_or_names) if isinstance(target_or_names, str) else list(target_or_names)
    for pn in pnames:
        meta = scene.get_part_meta(pn)
        tags = list(meta.get("tags", []))
        changed = False
        for t in add_tags:
            if t not in tags:
                tags.append(t)
                changed = True
        if changed:
            scene.set_part_meta(pn, tags=tags)


@command("shape")
def add_terrain(
    ctx,
    size=10.0,
    depth=None,
    height=1.5,
    resolution=24,
    seed=42,
    base_thickness=0.5,
    name=None,
):
    """Add a closed watertight heightfield terrain slab with skirt and bottom cap."""
    w = float(size)
    d = w if depth is None else float(depth)
    h = float(height)
    base_t = float(base_thickness)
    if not (math.isfinite(w) and math.isfinite(d) and math.isfinite(h) and math.isfinite(base_t)):
        raise ValueError("size, depth, height and base_thickness must be finite")
    if w <= 0 or d <= 0 or h < 0 or base_t <= 0:
        raise ValueError("size, depth and base_thickness must be positive, and height >= 0")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or not (2 <= resolution <= 128):
        raise ValueError(f"resolution must be an integer between 2 and 128, got {resolution!r}")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "terrain")

    cols = resolution + 1
    raw = [
        _fbm(i / resolution, j / resolution, sd)
        for j in range(cols)
        for i in range(cols)
    ]
    lo_r, hi_r = min(raw), max(raw)
    span_r = max(hi_r - lo_r, 1e-6)
    heights = [base_t + ((val - lo_r) / span_r) * h for val in raw]

    terrain = Scene()
    terrain.add_terrain_mesh(w, d, resolution, resolution, heights, 0.0, actual_name)
    terrain.set_part_meta(actual_name, tags=["terrain", "procedural"])
    terrain.apply_material(actual_name, "matte_clay", [0.30, 0.34, 0.24], 0.92, 0.0)
    ctx.scene.absorb(terrain)


@command("modifier", takes="tools")
def scatter_on_surface(
    ctx,
    target,
    shape,
    count=12,
    max_slope_deg=35.0,
    min_scale=0.8,
    max_scale=1.2,
    seed=42,
    margin=0.05,
    density=None,
):
    """Scatter copies of `shape` across `target` using downward BVH raycasts and slope filtering."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 300):
        raise ValueError(f"count must be an integer between 1 and 300, got {count!r}")
    if isinstance(max_slope_deg, bool) or not isinstance(max_slope_deg, (int, float)) or not math.isfinite(max_slope_deg) or not (0.0 <= float(max_slope_deg) <= 90.0):
        raise ValueError(f"max_slope_deg must be in 0..=90, got {max_slope_deg!r}")
    s_min = _req_float(min_scale, "min_scale", 0.0, strict_min=True)
    s_max = _req_float(max_scale, "max_scale", 0.0, strict_min=True)
    if s_max < s_min:
        raise ValueError(f"invalid scale range [{min_scale}, {max_scale}]")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin) or not (0.0 <= float(margin) < 0.49):
        raise ValueError(f"margin must be in [0, 0.49), got {margin!r}")
    if isinstance(shape, str):
        raise ValueError("scatter_on_surface expects a shape expression, e.g. cone(0.3, 1.0)")
    sd = _req_seed(seed)

    lo, hi = ctx.scene.bounds(target)
    mx = (hi[0] - lo[0]) * float(margin)
    my = (hi[1] - lo[1]) * float(margin)
    x0, x1 = lo[0] + mx, hi[0] - mx
    y0, y1 = lo[1] + my, hi[1] - my

    if density is not None:
        if isinstance(density, bool) or not isinstance(density, (int, float)) or not math.isfinite(density) or density <= 0:
            raise ValueError(f"density must be a positive finite number, got {density!r}")
        area = max(0.0, (x1 - x0) * (y1 - y0))
        count = max(1, min(300, int(round(area * float(density)))))

    rng = random.Random(sd)
    attempts = max(count * 10, 40)
    candidates = [(rng.uniform(x0, x1), rng.uniform(y0, y1)) for _ in range(attempts)]
    hits = ctx.scene.raycast_surface_points(target, candidates)

    placed_scenes: list[Scene] = []
    skipped_slope = 0
    for (x, y), hit in zip(candidates, hits):
        if len(placed_scenes) >= count:
            break
        if hit is None:
            continue
        hz, n = hit
        nz = max(-1.0, min(1.0, n[2]))
        if nz <= 0.0:
            skipped_slope += 1
            continue
        slope = math.degrees(math.acos(nz))
        if slope > float(max_slope_deg):
            skipped_slope += 1
            continue
        inst = shape.copy()
        sc = rng.uniform(s_min, s_max)
        inst.scale(sc, sc, sc, "all")
        inst.rotate(0.0, 0.0, rng.uniform(0.0, 360.0), "all")
        ilo, ihi = inst.bounds("all")
        inst.translate(x - (ilo[0] + ihi[0]) * 0.5, y - (ilo[1] + ihi[1]) * 0.5, hz - ilo[2], "all")
        _tag_parts(inst, "all", ("scatter",))
        placed_scenes.append(inst)

    if placed_scenes:
        ctx.scene.add_group(placed_scenes, None, None, "scatter")
    return {
        "type": "scatter",
        "target": target,
        "placed": len(placed_scenes),
        "skipped_slope": skipped_slope,
        "attempts": attempts,
    }


def _check_name_free(scene: Scene, name: str) -> None:
    if len(scene) > 0:
        existing = set(scene.names("all"))
        if any(n == name or n.startswith(f"{name}.") for n in existing):
            raise ValueError(f"name '{name}' is already used")


@command("shape")
def add_puddles(ctx, target=None, count=4, radius=None, thickness=None, seed=42, name=None):
    """Add glossy reflective thin water puddles seated on `target` (or floor z=0)."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 100):
        raise ValueError(f"count must be an integer between 1 and 100, got {count!r}")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "puddles")
    rng = random.Random(sd)
    pts, span = _sample_surface(ctx, target, count, max_slope_deg=18.0, rng=rng)
    if not pts and target is not None:
        pts, span = _sample_surface(ctx, target, count, max_slope_deg=45.0, rng=rng)
    if not pts:
        raise ValueError(f"could not find flat surface points for puddles on '{target}'")
    rad = max(span * 0.16, 0.15) if radius is None else _req_float(radius, "radius", 0.0, strict_min=True)
    th = max(rad * 0.03, 0.01) if thickness is None else _req_float(thickness, "thickness", 0.0, strict_min=True)

    discs: list[Scene] = []
    for x, y, hz in pts:
        p = Scene()
        r_i = rad * rng.uniform(0.7, 1.35)
        p.add_cylinder(r_i, th, 24)
        p.scale(rng.uniform(0.85, 1.25), rng.uniform(0.85, 1.25), 1.0, "all")
        p.rotate(0.0, 0.0, rng.uniform(0.0, 360.0), "all")
        p.translate(x, y, hz + th * 0.5, "all")
        discs.append(p)
    tmp = Scene()
    tmp.add_group(discs, actual_name, None, "puddles")
    tmp.apply_material(actual_name, "glass", [0.12, 0.28, 0.42], 0.04, 0.18, 1.333, 0.0, 0.78)
    ctx.scene.absorb(tmp)


@command("shape")
def add_moss(ctx, target=None, count=8, radius=None, height=None, seed=42, name=None):
    """Add low organic green matte moss clusters seated on `target` (or floor z=0)."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 150):
        raise ValueError(f"count must be an integer between 1 and 150, got {count!r}")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "moss")
    rng = random.Random(sd)
    pts, span = _sample_surface(ctx, target, count, max_slope_deg=45.0, rng=rng)
    if not pts:
        raise ValueError(f"could not find surface points for moss on '{target}'")
    rad = max(span * 0.075, 0.08) if radius is None else _req_float(radius, "radius", 0.0, strict_min=True)
    h = max(rad * 0.35, 0.03) if height is None else _req_float(height, "height", 0.0, strict_min=True)

    patches: list[Scene] = []
    for x, y, hz in pts:
        m = Scene()
        r_i = rad * rng.uniform(0.65, 1.35)
        m.add_sphere(r_i, 12)
        m.scale(rng.uniform(0.9, 1.3), rng.uniform(0.8, 1.25), h / r_i * rng.uniform(0.75, 1.2), "all")
        lo, _ = m.bounds("all")
        m.translate(x, y, hz - lo[2], "all")
        patches.append(m)
    tmp = Scene()
    tmp.add_group(patches, actual_name, None, "moss")
    _tag_parts(tmp, actual_name, ("moss", "organic"))
    tmp.apply_material(actual_name, "matte_clay", [0.16, 0.34, 0.12], 0.94, 0.0)
    ctx.scene.absorb(tmp)


@command("shape")
def add_rubble(ctx, target=None, count=10, min_size=None, max_size=None, seed=42, name=None):
    """Add irregular convex-hull rubble rocks seated on `target` (or floor z=0)."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 150):
        raise ValueError(f"count must be an integer between 1 and 150, got {count!r}")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "rubble")
    rng = random.Random(sd)
    pts, span = _sample_surface(ctx, target, count, max_slope_deg=45.0, rng=rng)
    if not pts:
        raise ValueError(f"could not find surface points for rubble on '{target}'")
    s_min = max(span * 0.04, 0.08) if min_size is None else _req_float(min_size, "min_size", 0.0, strict_min=True)
    s_max = max(s_min * 2.1, 0.18) if max_size is None else _req_float(max_size, "max_size", 0.0, strict_min=True)
    if s_max < s_min:
        raise ValueError(f"invalid rubble size range [{s_min}, {s_max}]")

    rocks: list[Scene] = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for x, y, hz in pts:
        base_r = rng.uniform(s_min, s_max) * 0.5
        sx = rng.uniform(0.75, 1.35)
        sy = rng.uniform(0.75, 1.35)
        sz = rng.uniform(0.55, 1.05)
        n_pts = rng.randint(14, 22)
        cloud = []
        for i in range(n_pts):
            zz = 1.0 - 2.0 * (i + 0.5) / n_pts
            rr = math.sqrt(max(0.0, 1.0 - zz * zz))
            th = golden * i + rng.uniform(-0.35, 0.35)
            jitter = base_r * rng.uniform(0.68, 1.18)
            cloud.append([
                jitter * rr * math.cos(th) * sx,
                jitter * rr * math.sin(th) * sy,
                jitter * zz * sz,
            ])
        rock = Scene()
        rock.add_convex_hull(cloud)
        rock.rotate(rng.uniform(0, 360), rng.uniform(0, 360), rng.uniform(0, 360), "all")
        lo, _ = rock.bounds("all")
        rock.translate(x, y, hz - lo[2], "all")
        rocks.append(rock)
    tmp = Scene()
    tmp.add_group(rocks, actual_name, None, "rubble")
    _tag_parts(tmp, actual_name, ("rubble", "procedural"))
    tmp.apply_material(actual_name, "matte_clay", [0.40, 0.37, 0.33], 0.88, 0.02)
    ctx.scene.absorb(tmp)


# --- Phase 6 helpers & new commands ---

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


def _req_rgb(val, label: str = "color") -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number RGB sequence, got {val!r}")
    return [_req_float(c, f"{label}[{i}]", 0.0, 100.0) for i, c in enumerate(val)]


def _unique_name(scene: Scene, base: str) -> str:
    existing = set(scene.names("all")) if len(scene) > 0 else set()
    if base not in existing and not any(n.startswith(f"{base}.") for n in existing):
        return base
    i = 2
    while f"{base}_{i}" in existing or any(n.startswith(f"{base}_{i}.") for n in existing):
        i += 1
    return f"{base}_{i}"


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


def _append_closed_tube(positions: list, faces: list, pts: list, radii: list, sides: int = 6) -> None:
    """Append a watertight closed tapered tube along `pts` with outward CCW winding."""
    if len(pts) < 2:
        return
    base_idx = len(positions)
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
        ring_start = len(positions)
        for s in range(sides):
            ang = (2.0 * math.pi * s) / sides
            ca, sa = math.cos(ang), math.sin(ang)
            v = (
                p[0] + (n[0] * ca + b[0] * sa) * r,
                p[1] + (n[1] * ca + b[1] * sa) * r,
                p[2] + (n[2] * ca + b[2] * sa) * r,
            )
            positions.append([v[0], v[1], v[2]])
        rings.append(ring_start)

    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([r0 + s, r0 + sn, r1 + sn])
            faces.append([r0 + s, r1 + sn, r1 + s])

    # End caps (outward facing).
    c_start = len(positions)
    positions.append([pts[0][0], pts[0][1], pts[0][2]])
    for s in range(sides):
        sn = (s + 1) % sides
        faces.append([c_start, rings[0] + sn, rings[0] + s])
    c_end = len(positions)
    positions.append([pts[-1][0], pts[-1][1], pts[-1][2]])
    for s in range(sides):
        sn = (s + 1) % sides
        faces.append([c_end, rings[-1] + s, rings[-1] + sn])
    _ = base_idx


def _append_prism_blade(positions: list, faces: list, origin, forward, side_vec, up_vec, length: float, width: float, thickness: float) -> None:
    """Append a closed 6-vertex diamond/wedge blade (watertight) for leaves or grass."""
    p0 = origin
    p_mid = _vadd(origin, _vmul(forward, length * 0.45))
    p_l = _vadd(p_mid, _vmul(side_vec, width * 0.5))
    p_r = _vadd(p_mid, _vmul(side_vec, -width * 0.5))
    p_tip = _vadd(origin, _vmul(forward, length))
    p_top = _vadd(p_mid, _vmul(up_vec, thickness * 0.5))
    p_bot = _vadd(p_mid, _vmul(up_vec, -thickness * 0.5))
    idx = len(positions)
    for pt in (p0, p_l, p_tip, p_r, p_top, p_bot):
        positions.append([pt[0], pt[1], pt[2]])
    # Top pyramid fan (CCW outward when forward x side = up -> check orientation: side x forward = -up).
    # Ensure outward winding via signed tetrahedron check using centroid.
    cx = sum(positions[idx + k][0] for k in range(6)) / 6.0
    cy = sum(positions[idx + k][1] for k in range(6)) / 6.0
    cz = sum(positions[idx + k][2] for k in range(6)) / 6.0
    tris = [
        (4, 0, 1), (4, 1, 2), (4, 2, 3), (4, 3, 0),
        (5, 1, 0), (5, 2, 1), (5, 3, 2), (5, 0, 3),
    ]
    for a, b, c in tris:
        va, vb, vc = positions[idx + a], positions[idx + b], positions[idx + c]
        n = _vcross(_vsub(vb, va), _vsub(vc, va))
        mid = ((va[0] + vb[0] + vc[0]) / 3.0 - cx, (va[1] + vb[1] + vc[1]) / 3.0 - cy, (va[2] + vb[2] + vc[2]) / 3.0 - cz)
        if n[0] * mid[0] + n[1] * mid[1] + n[2] * mid[2] >= 0.0:
            faces.append([idx + a, idx + b, idx + c])
        else:
            faces.append([idx + a, idx + c, idx + b])


@command("shape")
def add_vines(
    ctx,
    target=None,
    count=6,
    height=None,
    radius=None,
    leaves=14,
    turns=2.5,
    seed=42,
    color=(0.14, 0.36, 0.12),
    name=None,
):
    """Grow climbing tubular ivy vines with leaf blades wrapping around `target` (or a vertical post)."""
    n_vines = _req_int(count, "count", 1, 64)
    n_leaves = _req_int(leaves, "leaves", 0, 80)
    n_turns = _req_float(turns, "turns", 0.0, 20.0)
    col = _req_rgb(color, "color")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "vines")
    rng = random.Random(sd)

    if target is not None:
        lo, hi = ctx.scene.bounds(target)
        cx, cy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
        rx = max((hi[0] - lo[0]) * 0.5, 0.15)
        ry = max((hi[1] - lo[1]) * 0.5, 0.15)
        z0 = lo[2]
        h = max(hi[2] - lo[2], 0.5) if height is None else _req_float(height, "height", 0.05, strict_min=False)
    else:
        cx, cy, z0 = 0.0, 0.0, 0.0
        rx, ry = 0.35, 0.35
        h = 2.5 if height is None else _req_float(height, "height", 0.05, strict_min=False)
    stem_r = max(min(rx, ry) * 0.045, 0.012) if radius is None else _req_float(radius, "radius", 0.001, strict_min=True)

    stem_pos: list = []
    stem_faces: list = []
    leaf_pos: list = []
    leaf_faces: list = []
    segs = 22
    for vi in range(n_vines):
        ang0 = (2.0 * math.pi * vi) / n_vines + rng.uniform(-0.3, 0.3)
        dir_sgn = 1.0 if vi % 2 == 0 else -1.0
        local_turns = n_turns * rng.uniform(0.75, 1.25)
        pts = []
        rads = []
        for si in range(segs + 1):
            u = si / segs
            ang = ang0 + dir_sgn * local_turns * u * math.pi * 2.0 + math.sin(u * 9.0 + vi) * 0.18
            pad = stem_r * 1.15 + math.sin(u * 7.0 + vi * 2.1) * stem_r * 0.4
            px = cx + (rx + pad) * math.cos(ang)
            py = cy + (ry + pad) * math.sin(ang)
            pz = z0 + u * h * rng.uniform(0.98, 1.02) if si == segs else z0 + u * h
            pts.append((px, py, pz))
            rads.append(stem_r * (1.0 - 0.55 * u))
        _append_closed_tube(stem_pos, stem_faces, pts, rads, sides=6)

        for li in range(n_leaves):
            u = (li + 0.5) / max(n_leaves, 1)
            fidx = min(len(pts) - 2, int(u * (len(pts) - 1)))
            base = pts[fidx]
            out = _vnorm((base[0] - cx, base[1] - cy, 0.0), (1.0, 0.0, 0.0))
            side = _vnorm(_vcross((0.0, 0.0, 1.0), out), (0.0, 1.0, 0.0))
            leaf_len = stem_r * rng.uniform(4.2, 6.8)
            leaf_w = leaf_len * rng.uniform(0.55, 0.85)
            fwd = _vnorm(_vadd(_vmul(out, 0.85), _vmul(side, rng.uniform(-0.6, 0.6))))
            fwd = _vnorm(_vadd(fwd, (0.0, 0.0, rng.uniform(-0.25, 0.35))))
            l_side = _vnorm(_vcross(fwd, (0.0, 0.0, 1.0)), side)
            l_up = _vnorm(_vcross(l_side, fwd), (0.0, 0.0, 1.0))
            _append_prism_blade(leaf_pos, leaf_faces, base, fwd, l_side, l_up, leaf_len, leaf_w, stem_r * 0.45)

    tmp = Scene()
    parts: list[Scene] = []
    labels: list[str] = []
    s_part = Scene()
    s_part.add_mesh("stems", stem_pos, stem_faces, tags=["vines", "stems"])
    s_part.apply_material("stems", "matte_clay", [col[0] * 0.55, col[1] * 0.52, col[2] * 0.45], 0.9, 0.0)
    parts.append(s_part)
    labels.append("stems")
    if leaf_pos and leaf_faces:
        l_part = Scene()
        l_part.add_mesh("leaves", leaf_pos, leaf_faces, tags=["vines", "leaves"])
        l_part.apply_material("leaves", "matte_clay", col, 0.72, 0.0)
        parts.append(l_part)
        labels.append("leaves")
    tmp.add_group(parts, actual_name, labels, "vines")
    ctx.scene.absorb(tmp)


@command("shape")
def add_grass_cracks(
    ctx,
    target=None,
    count=40,
    lines=4,
    blade_height=None,
    blade_width=None,
    spread=None,
    seed=42,
    color=(0.20, 0.42, 0.14),
    name=None,
):
    """Spawn weed and grass blade clusters along procedural seams/joints on `target` (or floor z=0)."""
    n_tufts = _req_int(count, "count", 1, 200)
    n_lines = _req_int(lines, "lines", 1, 20)
    col = _req_rgb(color, "color")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "grass_cracks")
    rng = random.Random(sd)

    if target is not None:
        lo, hi = ctx.scene.bounds(target)
        cx, cy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
        sx = max(hi[0] - lo[0], 0.5)
        sy = max(hi[1] - lo[1], 0.5)
        base_z = hi[2]
    else:
        cx, cy, base_z = 0.0, 0.0, 0.0
        sx, sy = 4.0, 4.0
    span = max(sx, sy) if spread is None else _req_float(spread, "spread", 0.1, strict_min=True)
    bh = max(span * 0.045, 0.08) if blade_height is None else _req_float(blade_height, "blade_height", 0.01, strict_min=True)
    bw = max(bh * 0.2, 0.012) if blade_width is None else _req_float(blade_width, "blade_width", 0.002, strict_min=True)

    # Generate jagged seam paths in XY.
    sample_xy = []
    for li in range(n_lines):
        ang = rng.uniform(0.0, math.pi)
        dx, dy = math.cos(ang), math.sin(ang)
        ox = cx + rng.uniform(-sx * 0.3, sx * 0.3)
        oy = cy + rng.uniform(-sy * 0.3, sy * 0.3)
        per_line = max(1, n_tufts // n_lines)
        for ti in range(per_line):
            s = (ti / max(per_line - 1, 1) - 0.5) * min(sx, span) * 0.85
            jitter = rng.uniform(-bw * 2.5, bw * 2.5)
            sample_xy.append((ox + dx * s - dy * jitter, oy + dy * s + dx * jitter))
    sample_xy = sample_xy[:n_tufts]

    pts = []
    if target is not None:
        hits = ctx.scene.raycast_surface_points(target, sample_xy)
        for (x, y), hit in zip(sample_xy, hits):
            if hit is not None:
                pts.append((x, y, hit[0]))
    else:
        pts = [(x, y, base_z) for x, y in sample_xy]
    if not pts:
        raise ValueError(f"could not find surface points for grass_cracks on '{target}'")

    pos: list = []
    faces: list = []
    for x, y, hz in pts:
        blades = rng.randint(3, 5)
        for _ in range(blades):
            az = rng.uniform(0.0, math.pi * 2.0)
            tilt = rng.uniform(0.15, 0.55)
            fwd = _vnorm((math.cos(az) * tilt, math.sin(az) * tilt, 1.0))
            side = _vnorm((-math.sin(az), math.cos(az), 0.0))
            up = _vnorm(_vcross(side, fwd), (1.0, 0.0, 0.0))
            bl = bh * rng.uniform(0.65, 1.35)
            bwd = bw * rng.uniform(0.7, 1.2)
            ox = x + rng.uniform(-bwd, bwd)
            oy = y + rng.uniform(-bwd, bwd)
            _append_prism_blade(pos, faces, (ox, oy, hz - bl * 0.05), fwd, side, up, bl, bwd, bwd * 0.35)

    tmp = Scene()
    tmp.add_mesh(actual_name, pos, faces, tags=["grass_cracks", "foliage"])
    tmp.apply_material(actual_name, "matte_clay", col, 0.82, 0.0)
    ctx.scene.absorb(tmp)


@command("shape")
def add_rain_streaks(
    ctx,
    target=None,
    count=36,
    length=None,
    thickness=None,
    wetness=0.75,
    seed=42,
    name=None,
):
    """Add glossy water droplet streaks on a glass/metal surface and optionally increase surface wetness."""
    n = _req_int(count, "count", 1, 300)
    wet = None if wetness is None else _req_float(wetness, "wetness", 0.0, 1.0)
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "rain_streaks")
    rng = random.Random(sd)

    if target is not None:
        lo, hi = ctx.scene.bounds(target)
        cx, cz = (lo[0] + hi[0]) * 0.5, (lo[2] + hi[2]) * 0.5
        sx = max(hi[0] - lo[0], 0.2)
        sz = max(hi[2] - lo[2], 0.2)
        y_face = lo[1] - max(sx, sz) * 0.004
    else:
        cx, cz, y_face = 0.0, 1.0, 0.0
        sx, sz = 2.0, 2.0
    streak_len = max(sz * 0.14, 0.08) if length is None else _req_float(length, "length", 0.01, strict_min=True)
    thick = max(streak_len * 0.055, 0.006) if thickness is None else _req_float(thickness, "thickness", 0.001, strict_min=True)

    pos: list = []
    faces: list = []
    for _ in range(n):
        x = cx + rng.uniform(-sx * 0.44, sx * 0.44)
        z_top = cz + rng.uniform(-sz * 0.35, sz * 0.44)
        ll = streak_len * rng.uniform(0.45, 1.35)
        r = thick * rng.uniform(0.65, 1.3)
        z_bot = z_top - ll
        pts = [
            (x, y_face, z_top),
            (x + rng.uniform(-r * 0.6, r * 0.6), y_face - r * 0.2, z_top - ll * 0.5),
            (x, y_face - r * 0.35, z_bot),
        ]
        rads = [r * 0.3, r * 0.55, r * 1.15]
        _append_closed_tube(pos, faces, pts, rads, sides=6)

    tmp = Scene()
    tmp.add_mesh(actual_name, pos, faces, tags=["rain_streaks", "fx"])
    tmp.set_material_ext(
        actual_name,
        json.dumps(
            {
                "preset": "glass",
                "base_color": [0.76, 0.88, 0.98],
                "roughness": 0.03,
                "ior": 1.333,
                "transmission": 0.72,
                "opacity": 0.82,
                "wetness": 1.0,
                "role": "fx",
            }
        ),
    )
    ctx.scene.absorb(tmp)
    if target is not None and wet is not None:
        ctx.scene.set_material_ext(target, json.dumps({"wetness": wet}))


@command("modifier")
def add_snow_cover(
    ctx,
    target="all",
    thickness=None,
    amount=0.85,
    roughness=0.78,
    seed=42,
    name="snow_cap",
):
    """Apply shader snow weathering and generate top-facing snow cap geometry on `target`."""
    amt = _req_float(amount, "amount", 0.0, 1.0)
    rgh = _req_float(roughness, "roughness", 0.02, 1.0)
    sd = _req_seed(seed)
    matched = ctx.scene.names(target)
    lo, hi = ctx.scene.bounds(target)
    diag = math.sqrt(sum((hi[k] - lo[k]) ** 2 for k in range(3)))
    thick = max(diag * 0.025, 0.02) if thickness is None else _req_float(thickness, "thickness", 0.002, strict_min=True)
    rng = random.Random(sd)

    ctx.scene.set_material_ext(target, json.dumps({"snow_amount": amt}))

    cap_pos: list = []
    cap_faces: list = []
    up_tris = 0
    for pname in matched:
        mesh = ctx.scene.get_mesh(pname)
        verts = mesh["positions"]
        for f in mesh["faces"]:
            a, b, c = verts[f[0]], verts[f[1]], verts[f[2]]
            n = _vnorm(_vcross(_vsub(b, a), _vsub(c, a)), (0.0, 0.0, 0.0))
            if n[2] < 0.35:
                continue
            up_tris += 1
            if up_tris > 600:
                break
            lift = thick * (0.75 + 0.45 * rng.random()) * n[2]
            top_a = [a[0], a[1], a[2] + lift]
            top_b = [b[0], b[1], b[2] + lift]
            top_c = [c[0], c[1], c[2] + lift]
            bot_a = [a[0], a[1], a[2] + lift * 0.04]
            bot_b = [b[0], b[1], b[2] + lift * 0.04]
            bot_c = [c[0], c[1], c[2] + lift * 0.04]
            idx = len(cap_pos)
            cap_pos.extend([bot_a, bot_b, bot_c, top_a, top_b, top_c])
            # Closed extruded prism for this upward triangle.
            cap_faces.extend([
                [idx + 3, idx + 4, idx + 5],
                [idx + 0, idx + 2, idx + 1],
                [idx + 0, idx + 1, idx + 4], [idx + 0, idx + 4, idx + 3],
                [idx + 1, idx + 2, idx + 5], [idx + 1, idx + 5, idx + 4],
                [idx + 2, idx + 0, idx + 3], [idx + 2, idx + 3, idx + 5],
            ])
        if up_tris > 600:
            break

    cap_name = None
    if cap_pos and cap_faces:
        cap_name = _unique_name(ctx.scene, name)
        ctx.scene.add_mesh(cap_name, cap_pos, cap_faces, tags=["snow_cover", "fx"])
        ctx.scene.set_material_ext(
            cap_name,
            json.dumps(
                {
                    "preset": "ceramic_white",
                    "base_color": [0.93, 0.96, 1.0],
                    "roughness": rgh,
                    "metallic": 0.0,
                    "subsurface": 0.35,
                    "subsurface_color": [0.75, 0.88, 1.0],
                    "snow_amount": amt,
                    "role": "fx",
                }
            ),
        )
    return {
        "type": "snow_cover",
        "target": target,
        "snow_amount": amt,
        "cap_part": cap_name,
        "triangles_covered": up_tris,
    }


@command("modifier")
def add_dust_layer(
    ctx,
    target="all",
    amount=0.55,
    color=(0.68, 0.63, 0.54),
    roughness=0.95,
):
    """Apply a subtle matte dust coating mask on upward-facing surfaces via material shader uniforms."""
    amt = _req_float(amount, "amount", 0.0, 1.0)
    rgh = _req_float(roughness, "roughness", 0.02, 1.0)
    col = _req_rgb(color, "color")
    matched = ctx.scene.names(target)
    for pname in matched:
        meta = ctx.scene.get_mesh(pname)
        cur_r = float(meta["material"].get("roughness", 0.5))
        blended_r = max(0.02, min(1.0, cur_r + (rgh - cur_r) * amt * 0.6))
        ctx.scene.set_material_ext(
            pname,
            json.dumps(
                {
                    "dust_amount": amt,
                    "dust_color": col,
                    "roughness": blended_r,
                }
            ),
        )
    return {
        "type": "dust_layer",
        "target": target,
        "dust_amount": amt,
        "parts": matched,
    }


@command("modifier")
def add_cracks(
    ctx,
    target="all",
    count=5,
    depth=None,
    width=None,
    length=None,
    seed=42,
    color=(0.08, 0.075, 0.07),
    name="cracks",
):
    """Generate procedural branching fracture lines along the top surface of `target`."""
    n_cracks = _req_int(count, "count", 1, 64)
    col = _req_rgb(color, "color")
    sd = _req_seed(seed)
    matched = ctx.scene.names(target)
    lo, hi = ctx.scene.bounds(target)
    sx = max(hi[0] - lo[0], 0.2)
    sy = max(hi[1] - lo[1], 0.2)
    span = max(sx, sy)
    w = max(span * 0.012, 0.008) if width is None else _req_float(width, "width", 0.001, strict_min=True)
    d = max(w * 0.45, 0.004) if depth is None else _req_float(depth, "depth", 0.001, strict_min=True)
    crack_len = span * 0.45 if length is None else _req_float(length, "length", 0.01, strict_min=True)
    rng = random.Random(sd)

    pos: list = []
    faces: list = []
    total_branches = 0
    total_segs = 0

    def emit_chain(start_xy, ang: float, total_l: float, w0: float, steps: int):
        nonlocal total_segs
        cur_x, cur_y = start_xy
        seg_l = total_l / steps
        xy_pts = [(cur_x, cur_y)]
        cur_a = ang
        for _ in range(steps):
            cur_a += rng.uniform(-0.48, 0.48)
            cur_x += math.cos(cur_a) * seg_l
            cur_y += math.sin(cur_a) * seg_l
            xy_pts.append((cur_x, cur_y))
        hits = ctx.scene.raycast_surface_points(target, xy_pts)
        pts3 = []
        rads = []
        for si, ((px, py), hit) in enumerate(zip(xy_pts, hits)):
            z = hit[0] if hit is not None else hi[2]
            pts3.append((px, py, z + d * 0.15))
            rads.append(max(w0 * (1.0 - 0.72 * (si / max(steps, 1))), 0.001))
        _append_closed_tube(pos, faces, pts3, rads, sides=5)
        total_segs += steps
        return xy_pts, cur_a

    for _ in range(n_cracks):
        sx0 = rng.uniform(lo[0] + sx * 0.15, hi[0] - sx * 0.15)
        sy0 = rng.uniform(lo[1] + sy * 0.15, hi[1] - sy * 0.15)
        ang0 = rng.uniform(0.0, math.pi * 2.0)
        chain_xy, end_a = emit_chain((sx0, sy0), ang0, crack_len * rng.uniform(0.7, 1.2), w, 6)
        total_branches += 1
        if len(chain_xy) >= 4:
            fork_pt = chain_xy[rng.randint(1, len(chain_xy) - 2)]
            emit_chain(fork_pt, end_a + rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.05), crack_len * 0.45, w * 0.65, 4)
            total_branches += 1

    part_name = _unique_name(ctx.scene, name)
    ctx.scene.add_mesh(part_name, pos, faces, tags=["cracks", "fx"])
    ctx.scene.set_material_ext(
        part_name,
        json.dumps({"preset": "matte_clay", "base_color": col, "roughness": 0.96, "metallic": 0.0, "role": "fx"}),
    )
    # Slightly darken target crevices with grime.
    for pname in matched:
        cur_g = float(ctx.scene.get_mesh(pname)["material"].get("grime", 0.0))
        ctx.scene.set_material_ext(pname, json.dumps({"grime": min(1.0, max(cur_g, 0.35))}))
    return {
        "type": "cracks",
        "target": target,
        "part": part_name,
        "branches": total_branches,
        "segments": total_segs,
    }
