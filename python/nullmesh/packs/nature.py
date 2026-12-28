"""Nature pack: watertight terrain slabs, BVH surface scattering, puddles, moss, and rubble."""

from __future__ import annotations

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


@command("shape")
def add_terrain(
    ctx,
    size=10.0,
    depth=None,
    height=1.5,
    resolution=24,
    seed=42,
    base_thickness=0.5,
    name="terrain",
):
    """Add a closed watertight heightfield terrain slab with skirt and bottom cap."""
    w = float(size)
    d = w if depth is None else float(depth)
    h = float(height)
    base_t = float(base_thickness)
    if w <= 0 or d <= 0 or h < 0 or base_t <= 0:
        raise ValueError("size, depth and base_thickness must be positive, and height >= 0")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or not (2 <= resolution <= 128):
        raise ValueError(f"resolution must be an integer between 2 and 128, got {resolution!r}")

    cols = resolution + 1
    raw = [
        _fbm(i / resolution, j / resolution, int(seed))
        for j in range(cols)
        for i in range(cols)
    ]
    lo_r, hi_r = min(raw), max(raw)
    span_r = max(hi_r - lo_r, 1e-6)
    heights = [base_t + ((val - lo_r) / span_r) * h for val in raw]

    terrain = Scene()
    terrain.add_terrain_mesh(w, d, resolution, resolution, heights, 0.0, name)
    terrain.apply_material(name, "matte_clay", [0.30, 0.34, 0.24], 0.92, 0.0)
    if len(ctx.scene) > 0:
        existing = set(ctx.scene.names("all"))
        if name in existing:
            raise ValueError(f"name '{name}' is already used")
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
):
    """Scatter copies of `shape` across `target` using downward BVH raycasts and slope filtering."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 300):
        raise ValueError(f"count must be an integer between 1 and 300, got {count!r}")
    if not (0.0 <= float(max_slope_deg) <= 90.0):
        raise ValueError(f"max_slope_deg must be in 0..=90, got {max_slope_deg!r}")
    if float(min_scale) <= 0 or float(max_scale) < float(min_scale):
        raise ValueError(f"invalid scale range [{min_scale}, {max_scale}]")
    if not (0.0 <= float(margin) < 0.49):
        raise ValueError(f"margin must be in [0, 0.49), got {margin!r}")
    if isinstance(shape, str):
        raise ValueError("scatter_on_surface expects a shape expression, e.g. cone(0.3, 1.0)")

    lo, hi = ctx.scene.bounds(target)
    mx = (hi[0] - lo[0]) * float(margin)
    my = (hi[1] - lo[1]) * float(margin)
    x0, x1 = lo[0] + mx, hi[0] - mx
    y0, y1 = lo[1] + my, hi[1] - my

    rng = random.Random(int(seed))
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
        sc = rng.uniform(float(min_scale), float(max_scale))
        inst.scale(sc, sc, sc, "all")
        inst.rotate(0.0, 0.0, rng.uniform(0.0, 360.0), "all")
        ilo, ihi = inst.bounds("all")
        inst.translate(x - (ilo[0] + ihi[0]) * 0.5, y - (ilo[1] + ihi[1]) * 0.5, hz - ilo[2], "all")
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
def add_puddles(ctx, target=None, count=4, radius=None, thickness=None, seed=42, name="puddles"):
    """Add glossy reflective thin water puddles seated on `target` (or floor z=0)."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 100):
        raise ValueError(f"count must be an integer between 1 and 100, got {count!r}")
    _check_name_free(ctx.scene, name)
    rng = random.Random(int(seed))
    pts, span = _sample_surface(ctx, target, count, max_slope_deg=18.0, rng=rng)
    if not pts and target is not None:
        pts, span = _sample_surface(ctx, target, count, max_slope_deg=45.0, rng=rng)
    if not pts:
        raise ValueError(f"could not find flat surface points for puddles on '{target}'")
    rad = max(span * 0.16, 0.15) if radius is None else float(radius)
    th = max(rad * 0.03, 0.01) if thickness is None else float(thickness)
    if rad <= 0 or th <= 0:
        raise ValueError("radius and thickness must be positive")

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
    tmp.add_group(discs, name, None, "puddles")
    tmp.apply_material(name, "glass", [0.12, 0.28, 0.42], 0.04, 0.18, 1.333, 0.0, 0.78)
    ctx.scene.absorb(tmp)


@command("shape")
def add_moss(ctx, target=None, count=8, radius=None, height=None, seed=42, name="moss"):
    """Add low organic green matte moss clusters seated on `target` (or floor z=0)."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 150):
        raise ValueError(f"count must be an integer between 1 and 150, got {count!r}")
    _check_name_free(ctx.scene, name)
    rng = random.Random(int(seed))
    pts, span = _sample_surface(ctx, target, count, max_slope_deg=45.0, rng=rng)
    if not pts:
        raise ValueError(f"could not find surface points for moss on '{target}'")
    rad = max(span * 0.075, 0.08) if radius is None else float(radius)
    h = max(rad * 0.35, 0.03) if height is None else float(height)
    if rad <= 0 or h <= 0:
        raise ValueError("radius and height must be positive")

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
    tmp.add_group(patches, name, None, "moss")
    tmp.apply_material(name, "matte_clay", [0.16, 0.34, 0.12], 0.94, 0.0)
    ctx.scene.absorb(tmp)


@command("shape")
def add_rubble(ctx, target=None, count=10, min_size=None, max_size=None, seed=42, name="rubble"):
    """Add irregular convex-hull rubble rocks seated on `target` (or floor z=0)."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 150):
        raise ValueError(f"count must be an integer between 1 and 150, got {count!r}")
    _check_name_free(ctx.scene, name)
    rng = random.Random(int(seed))
    pts, span = _sample_surface(ctx, target, count, max_slope_deg=45.0, rng=rng)
    if not pts:
        raise ValueError(f"could not find surface points for rubble on '{target}'")
    s_min = max(span * 0.04, 0.08) if min_size is None else float(min_size)
    s_max = max(s_min * 2.1, 0.18) if max_size is None else float(max_size)
    if s_min <= 0 or s_max < s_min:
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
    tmp.add_group(rocks, name, None, "rubble")
    tmp.apply_material(name, "matte_clay", [0.40, 0.37, 0.33], 0.88, 0.02)
    ctx.scene.absorb(tmp)
