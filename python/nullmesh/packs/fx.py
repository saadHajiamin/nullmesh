"""FX pack: non-solid atmospheric and emissive visual effects tagged `PartRole::Fx`."""

from __future__ import annotations

import math
import random

from .._nullmesh import Scene
from ..registry import command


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


def _vec3(value, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-number tuple/list, got {value!r}")
    return [_num(c, f"{label}[{i}]") for i, c in enumerate(value)]


def _vec2(value, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must be a 2-number tuple/list, got {value!r}")
    return [_num(c, f"{label}[{i}]") for i, c in enumerate(value)]


def _scene_span(scene: Scene, ctx) -> tuple[list[float], float]:
    """Return `(center, characteristic_radius)` from solid geometry or unit-aware default."""
    if len(scene) == 0:
        return [0.0, 0.0, ctx.mm(500)], ctx.mm(1500)
    lo, hi = scene.solid_bounds()
    cx = (lo[0] + hi[0]) * 0.5
    cy = (lo[1] + hi[1]) * 0.5
    cz = (lo[2] + hi[2]) * 0.5
    dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    radius = max(math.sqrt(dx * dx + dy * dy + dz * dz) * 0.5, ctx.mm(100))
    return [cx, cy, cz], radius


def _req_seed(val) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (-2147483648 <= val <= 2147483647):
        raise ValueError(f"seed must be an integer between -2147483648 and 2147483647, got {val!r}")
    return val


def _unique_name(scene: Scene, base: str) -> str:
    existing = set(scene.names("all")) if len(scene) > 0 else set()
    if base not in existing and not any(n.startswith(f"{base}.") for n in existing):
        return base
    idx = 2
    while f"{base}_{idx}" in existing or any(n.startswith(f"{base}_{idx}.") for n in existing):
        idx += 1
    return f"{base}_{idx}"


def _resolve_name(scene: Scene, name, default_base: str) -> str:
    if name is None:
        return _unique_name(scene, default_base)
    _check_name_free(scene, name)
    return name


def _check_name_free(scene: Scene, name: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    if len(scene) > 0:
        existing = set(scene.names("all"))
        if any(n == name or n.startswith(f"{name}.") for n in existing):
            raise ValueError(f"name '{name}' is already used")


def _finalize_fx(
    ctx,
    shapes: list[Scene],
    name: str,
    color,
    opacity: float,
    emissive_strength: float,
    additive: bool = True,
    roughness: float = 0.3,
):
    op_f = _num(opacity, "opacity", gt=0.0, hi=1.0)
    em_f = _num(emissive_strength, "emissive_strength", lo=0.0, hi=1000.0)
    rough_f = _num(roughness, "roughness", lo=0.0, hi=1.0)
    col = _vec3(color, "color")
    _check_name_free(ctx.scene, name)
    tmp = Scene()
    tmp.add_group(shapes, name, None, "fx")
    tmp.apply_material(name, "plastic", col, rough_f, 0.0, None, None, op_f)
    if em_f > 0.0:
        tmp.add_emission(name, col, em_f)
    tmp.set_role(name, "fx")
    tmp.set_additive(name, bool(additive))
    ctx.scene.absorb(tmp)


def _orient_cylinder_along(shape: Scene, dx: float, dy: float, dz: float):
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length <= 1e-12:
        raise ValueError("direction vector length must be positive")
    theta = math.degrees(math.acos(max(-1.0, min(1.0, dz / length))))
    phi = math.degrees(math.atan2(dy, dx))
    # Scene::rotate applies Euler ZYX (X then Y then Z), mapping +Z -> (cos phi sin theta, sin phi sin theta, cos theta).
    shape.rotate(0.0, theta, phi, "all")


@command("shape")
def add_god_rays(
    ctx,
    count=4,
    height=None,
    radius=None,
    angle_deg=20.0,
    color=(1.0, 0.92, 0.72),
    opacity=0.18,
    seed=42,
    name=None,
):
    """Add soft additive volumetric light shafts tagged as Fx (ignored by CAD assertions)."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 64):
        raise ValueError(f"count must be an integer between 1 and 64, got {count!r}")
    sd = _req_seed(seed)
    ang_d = _num(angle_deg, "angle_deg", lo=-360.0, hi=360.0)
    center, span = _scene_span(ctx.scene, ctx)
    h = span * 1.9 if height is None else _num(height, "height", gt=0.0)
    r = span * 0.24 if radius is None else _num(radius, "radius", gt=0.0)
    actual_name = _resolve_name(ctx.scene, name, "god_rays")
    rng = random.Random(sd)
    rays: list[Scene] = []
    for i in range(count):
        cone = Scene()
        bot_r = r * rng.uniform(0.75, 1.25)
        top_r = bot_r * rng.uniform(0.18, 0.32)
        ray_h = h * rng.uniform(0.85, 1.15)
        cone.add_cone(bot_r, ray_h, top_r, 20)
        az = math.tau * i / count + rng.uniform(-0.25, 0.25)
        spread = span * rng.uniform(0.18, 0.62) if count > 1 else 0.0
        tilt = ang_d + rng.uniform(-4.0, 4.0)
        cone.rotate(rng.uniform(-3.0, 3.0), tilt, rng.uniform(-15.0, 15.0), "all")
        cone.translate(
            center[0] + math.cos(az) * spread,
            center[1] + math.sin(az) * spread,
            center[2] + ray_h * 0.28,
            "all",
        )
        rays.append(cone)
    _finalize_fx(ctx, rays, actual_name, color, opacity, emissive_strength=0.30)


@command("shape")
def add_dust_motes(
    ctx,
    count=60,
    radius=None,
    size=None,
    color=(1.0, 0.96, 0.85),
    opacity=0.45,
    seed=42,
    name=None,
):
    """Add deterministic floating dust mote particles tagged as Fx."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 500):
        raise ValueError(f"count must be an integer between 1 and 500, got {count!r}")
    sd = _req_seed(seed)
    center, span = _scene_span(ctx.scene, ctx)
    r_vol = span * 1.15 if radius is None else _num(radius, "radius", gt=0.0)
    p_size = max(r_vol * 0.010, ctx.mm(2)) if size is None else _num(size, "size", gt=0.0)
    actual_name = _resolve_name(ctx.scene, name, "dust_motes")
    rng = random.Random(sd)
    motes: list[Scene] = []
    for _ in range(count):
        m = Scene()
        sr = p_size * rng.uniform(0.55, 1.45)
        m.add_sphere(sr, 6)
        u = rng.uniform(-1.0, 1.0)
        phi = rng.uniform(0.0, math.tau)
        dist = r_vol * (rng.random() ** (1.0 / 3.0))
        xy = math.sqrt(max(0.0, 1.0 - u * u))
        m.translate(
            center[0] + dist * xy * math.cos(phi),
            center[1] + dist * xy * math.sin(phi),
            center[2] + dist * u,
            "all",
        )
        motes.append(m)
    _finalize_fx(ctx, motes, actual_name, color, opacity, emissive_strength=0.75)


@command("shape")
def add_rain_particles(
    ctx,
    count=80,
    radius=None,
    height=None,
    slant_deg=8.0,
    length=None,
    thickness=None,
    color=(0.75, 0.85, 1.0),
    opacity=0.22,
    seed=42,
    name=None,
):
    """Add thin translucent slanted rain streak particles tagged as Fx and rain."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 500):
        raise ValueError(f"count must be an integer between 1 and 500, got {count!r}")
    sd = _req_seed(seed)
    slant = _num(slant_deg, "slant_deg", lo=-89.0, hi=89.0)
    center, span = _scene_span(ctx.scene, ctx)
    r_vol = span * 1.25 if radius is None else _num(radius, "radius", gt=0.0)
    h_vol = span * 1.9 if height is None else _num(height, "height", gt=0.0)
    streak_len = max(min(h_vol * 0.045, ctx.mm(450)), ctx.mm(25)) if length is None else _num(length, "length", gt=0.0)
    streak_r = max(min(streak_len * 0.006, ctx.mm(2.5)), ctx.mm(0.4)) if thickness is None else _num(thickness, "thickness", gt=0.0)
    actual_name = _resolve_name(ctx.scene, name, "rain")
    rng = random.Random(sd)
    drops: list[Scene] = []
    for _ in range(count):
        drop = Scene()
        dl = streak_len * rng.uniform(0.7, 1.35)
        drop.add_cylinder(streak_r, dl, 6)
        drop.rotate(0.0, slant, 0.0, "all")
        ang = rng.uniform(0.0, math.tau)
        dist = r_vol * math.sqrt(rng.random())
        drop.translate(
            center[0] + dist * math.cos(ang),
            center[1] + dist * math.sin(ang),
            center[2] + rng.uniform(-h_vol * 0.3, h_vol * 0.7),
            "all",
        )
        drops.append(drop)
    _finalize_fx(ctx, drops, actual_name, color, opacity, emissive_strength=0.18, roughness=0.05)
    for pn in ctx.scene.names(actual_name):
        meta = ctx.scene.get_part_meta(pn)
        tags = list(meta.get("tags", []))
        for t in ("fx", "rain"):
            if t not in tags:
                tags.append(t)
        ctx.scene.set_part_meta(pn, tags=tags)


@command("shape")
def add_laser_beam(
    ctx,
    start=(0, 0, 0),
    end=(1, 0, 0),
    radius=None,
    color=(1.0, 0.15, 0.1),
    strength=12.0,
    name=None,
):
    """Add an emissive additive laser beam connecting `start` and `end`, tagged as Fx."""
    p0 = _vec3(start, "start")
    p1 = _vec3(end, "end")
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length <= 1e-9:
        raise ValueError("laser start and end must be distinct points")
    rad = max(length * 0.008, ctx.mm(2)) if radius is None else _num(radius, "radius", gt=0.0)
    em_s = _num(strength, "strength", lo=0.0, hi=1000.0)
    actual_name = _resolve_name(ctx.scene, name, "laser_beam")
    beam = Scene()
    beam.add_cylinder(rad, length, 16)
    _orient_cylinder_along(beam, dx, dy, dz)
    beam.translate((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5, "all")
    _finalize_fx(ctx, [beam], actual_name, color, opacity=0.95, emissive_strength=em_s)


def _sample_surface_points(scene: Scene, target: str, count: int, offset: float, rng: random.Random) -> list[list[float]]:
    part_names = scene.names(target)
    tris: list[tuple[list[float], list[float], list[float], list[float], float]] = []
    total_area = 0.0
    for pname in part_names:
        m = scene.get_mesh(pname)
        pos = m["positions"]
        for f in m["faces"]:
            a, b, c = pos[f[0]], pos[f[1]], pos[f[2]]
            ab = [b[k] - a[k] for k in range(3)]
            ac = [c[k] - a[k] for k in range(3)]
            cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ]
            area2 = math.sqrt(cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2])
            if area2 <= 1e-12:
                continue
            nrm = [cross[k] / area2 for k in range(3)]
            area = 0.5 * area2
            total_area += area
            tris.append((a, b, c, nrm, total_area))
    if not tris:
        raise ValueError(f"target {target!r} has no surface triangles to sample")

    pts: list[list[float]] = []
    for _ in range(count):
        pick = rng.random() * total_area
        lo_i, hi_i = 0, len(tris) - 1
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            if tris[mid][4] < pick:
                lo_i = mid + 1
            else:
                hi_i = mid
        a, b, c, nrm, _ = tris[lo_i]
        u = rng.random()
        v = rng.random()
        if u + v > 1.0:
            u = 1.0 - u
            v = 1.0 - v
        w = 1.0 - u - v
        pts.append([
            w * a[k] + u * b[k] + v * c[k] + nrm[k] * offset
            for k in range(3)
        ])
    return pts


@command("shape")
def add_particle_shell(
    ctx,
    target="all",
    count=80,
    offset=None,
    size=None,
    color=(0.4, 0.85, 1.0),
    opacity=0.55,
    seed=42,
    name=None,
    mode="sphere",
):
    """Add a spherical shell or surface point cloud (`mode="surface"`) of glowing FX particles."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 500):
        raise ValueError(f"count must be an integer between 1 and 500, got {count!r}")
    if not isinstance(mode, str) or mode.strip().lower() not in ("sphere", "surface"):
        raise ValueError(f"unknown mode {mode!r}; available: sphere, surface")
    sd = _req_seed(seed)
    shell_mode = mode.strip().lower()
    if len(ctx.scene) == 0:
        center, base_r = [0.0, 0.0, 0.0], ctx.mm(1000)
    else:
        lo, hi = ctx.scene.bounds(target)
        center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        base_r = max(math.sqrt(dx * dx + dy * dy + dz * dz) * 0.5, ctx.mm(50))

    default_off = base_r * 0.04 if shell_mode == "surface" else base_r * 0.35
    off = default_off if offset is None else _num(offset, "offset")
    shell_r = base_r + off
    p_size = max(max(shell_r, base_r) * 0.025, ctx.mm(3)) if size is None else _num(size, "size", gt=0.0)
    if p_size <= 0 or (shell_mode == "sphere" and shell_r <= 0):
        raise ValueError("offset and size must yield positive shell radius and particle size")
    actual_name = _resolve_name(ctx.scene, name, "particle_shell")
    rng = random.Random(sd)
    particles: list[Scene] = []
    if shell_mode == "surface":
        if len(ctx.scene) == 0:
            raise ValueError("mode='surface' requires at least one mesh in the scene")
        pts = _sample_surface_points(ctx.scene, target, count, off, rng)
        for pt in pts:
            p = Scene()
            p.add_sphere(p_size * rng.uniform(0.7, 1.3), 6)
            p.translate(pt[0], pt[1], pt[2], "all")
            particles.append(p)
    else:
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(count):
            z = 1.0 - (2.0 * (i + 0.5) / count)
            rr = math.sqrt(max(0.0, 1.0 - z * z))
            theta = golden * i + rng.uniform(-0.15, 0.15)
            jitter = shell_r * rng.uniform(0.92, 1.08)
            p = Scene()
            p.add_sphere(p_size * rng.uniform(0.7, 1.3), 6)
            p.translate(
                center[0] + jitter * rr * math.cos(theta),
                center[1] + jitter * rr * math.sin(theta),
                center[2] + jitter * z,
                "all",
            )
            particles.append(p)
    _finalize_fx(ctx, particles, actual_name, color, opacity, emissive_strength=1.45)


@command("shape")
def add_clouds(
    ctx,
    count=18,
    altitude=None,
    spread=None,
    radius=None,
    color=(0.94, 0.96, 1.0),
    opacity=0.38,
    seed=42,
    name=None,
):
    """Add a layered billowing cloud deck tagged as Fx (non-additive translucent shading)."""
    cnt = _int(count, "count", 1, 200)
    sd = _req_seed(seed)
    center, span = _scene_span(ctx.scene, ctx)
    alt = center[2] + span * 2.2 if altitude is None else _num(altitude, "altitude")
    spr = span * 3.0 if spread is None else _num(spread, "spread", gt=0.0)
    puff_r = max(span * 0.48, ctx.mm(100)) if radius is None else _num(radius, "radius", gt=0.0)
    actual_name = _resolve_name(ctx.scene, name, "clouds")
    rng = random.Random(sd)
    puffs: list[Scene] = []
    # Distribute puffs in soft horizontal bank clusters with flattened undersides.
    bank_count = max(1, min(6, cnt // 3))
    banks = [
        (
            center[0] + rng.uniform(-spr * 0.65, spr * 0.65),
            center[1] + rng.uniform(-spr * 0.65, spr * 0.65),
            alt + rng.uniform(-puff_r * 0.35, puff_r * 0.35),
        )
        for _ in range(bank_count)
    ]
    for i in range(cnt):
        bx, by, bz = banks[i % bank_count]
        s = puff_r * rng.uniform(0.6, 1.45)
        p = Scene()
        p.add_sphere(s, 10)
        p.scale(rng.uniform(1.15, 1.8), rng.uniform(0.9, 1.4), rng.uniform(0.42, 0.72), "all")
        p.translate(
            bx + rng.uniform(-puff_r * 1.4, puff_r * 1.4),
            by + rng.uniform(-puff_r * 1.2, puff_r * 1.2),
            bz + rng.uniform(-puff_r * 0.2, puff_r * 0.55),
            "all",
        )
        puffs.append(p)
    _finalize_fx(ctx, puffs, actual_name, color, opacity, emissive_strength=0.18, additive=False, roughness=0.95)


@command("shape")
def add_smoke_plume(
    ctx,
    origin=(0.0, 0.0, 0.0),
    height=3.0,
    puffs=18,
    start_radius=0.18,
    end_radius=0.85,
    drift=(0.6, 0.15),
    color=(0.55, 0.58, 0.62),
    opacity=0.34,
    seed=42,
    name=None,
):
    """Add a rising, expanding, drifting volumetric-look smoke plume tagged as Fx."""
    orig = _vec3(origin, "origin")
    h = _num(height, "height", gt=0.0)
    cnt = _int(puffs, "puffs", 2, 160)
    r0 = _num(start_radius, "start_radius", gt=0.0)
    r1 = _num(end_radius, "end_radius", gt=0.0)
    dr = _vec2(drift, "drift")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "smoke_plume")
    rng = random.Random(sd)
    shapes: list[Scene] = []
    for i in range(cnt):
        t = i / max(cnt - 1, 1)
        rad = r0 + (r1 - r0) * (t ** 0.85)
        rad *= rng.uniform(0.82, 1.22)
        p = Scene()
        p.add_sphere(rad, 9)
        p.scale(rng.uniform(0.9, 1.25), rng.uniform(0.9, 1.25), rng.uniform(0.75, 1.15), "all")
        swirl = rad * 0.32 * math.sin(t * math.tau * 1.5 + sd * 0.17)
        jitter = rad * 0.25
        p.translate(
            orig[0] + dr[0] * (t ** 1.35) + swirl + rng.uniform(-jitter, jitter),
            orig[1] + dr[1] * (t ** 1.35) + rng.uniform(-jitter, jitter),
            orig[2] + t * h + rad * 0.35,
            "all",
        )
        shapes.append(p)
    _finalize_fx(ctx, shapes, actual_name, color, opacity, emissive_strength=0.05, additive=False, roughness=0.96)


@command("shape")
def add_fire(
    ctx,
    origin=(0.0, 0.0, 0.0),
    height=1.2,
    radius=0.35,
    layers=16,
    intensity=6.0,
    color=(1.0, 0.42, 0.08),
    opacity=0.65,
    seed=42,
    name=None,
):
    """Add multi-layered emissive flames (hot inner core + outer flame tongues), tagged as Fx."""
    orig = _vec3(origin, "origin")
    h = _num(height, "height", gt=0.0)
    r = _num(radius, "radius", gt=0.0)
    cnt = _int(layers, "layers", 3, 120)
    em = _num(intensity, "intensity", lo=0.0, hi=1000.0)
    op = _num(opacity, "opacity", gt=0.0, hi=1.0)
    base_col = _vec3(color, "color")
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "fire")
    rng = random.Random(sd)

    core_col = [1.0, min(1.0, base_col[1] * 1.85 + 0.25), min(1.0, base_col[2] * 3.0 + 0.25)]
    outer_col = [min(1.0, base_col[0]), max(0.0, base_col[1] * 0.55), max(0.0, base_col[2] * 0.3)]

    tmp = Scene()
    tongues: list[Scene] = []
    tiers: list[tuple[list[float], float, float]] = []
    core_n = max(1, cnt // 4)
    for i in range(cnt):
        is_core = i < core_n
        is_mid = core_n <= i < (cnt * 2) // 3
        t = rng.random()
        if is_core:
            fr = r * rng.uniform(0.32, 0.52)
            fh = h * rng.uniform(0.42, 0.65)
            spread = r * rng.uniform(0.0, 0.16)
            col_i, em_i, op_i = core_col, em * 1.55, min(1.0, op * 1.2)
        elif is_mid:
            fr = r * rng.uniform(0.24, 0.44)
            fh = h * rng.uniform(0.65, 0.98)
            spread = r * rng.uniform(0.12, 0.45)
            col_i, em_i, op_i = base_col, em, op
        else:
            fr = r * rng.uniform(0.18, 0.34)
            fh = h * rng.uniform(0.72, 1.22)
            spread = r * rng.uniform(0.28, 0.68)
            col_i, em_i, op_i = outer_col, em * 0.72, max(0.12, op * 0.75)

        az = math.tau * i / max(cnt, 1) + rng.uniform(-0.35, 0.35)
        cone = Scene()
        cone.add_cone(fr, fh, fr * rng.uniform(0.04, 0.14), 10)
        cone.rotate(rng.uniform(-14.0, 14.0), rng.uniform(-14.0, 14.0), rng.uniform(0.0, 360.0), "all")
        cone.translate(
            orig[0] + math.cos(az) * spread,
            orig[1] + math.sin(az) * spread,
            orig[2] + fh * (0.46 + 0.08 * t),
            "all",
        )
        tongues.append(cone)
        tiers.append((col_i, em_i, op_i))

    tmp.add_group(tongues, actual_name, None, "fx")
    part_names = tmp.names(actual_name)
    for pname, (col_i, em_i, op_i) in zip(part_names, tiers):
        tmp.apply_material(pname, "plastic", col_i, 0.25, 0.0, None, None, op_i)
        if em_i > 0.0:
            tmp.add_emission(pname, col_i, em_i)
        tmp.set_role(pname, "fx")
        tmp.set_additive(pname, True)
    ctx.scene.absorb(tmp)


@command("shape")
def add_sparks(
    ctx,
    origin=(0.0, 0.0, 0.0),
    direction=(0.0, 0.0, 1.0),
    count=30,
    speed=1.4,
    spread_deg=35.0,
    length=None,
    thickness=None,
    color=(1.0, 0.72, 0.24),
    strength=9.0,
    opacity=0.85,
    seed=42,
    name=None,
):
    """Add a directional velocity-streaked glowing spark burst tagged as Fx."""
    orig = _vec3(origin, "origin")
    dvec = _vec3(direction, "direction")
    dlen = math.sqrt(dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2])
    if dlen <= 1e-9:
        raise ValueError("direction must be non-zero")
    axis = [dvec[k] / dlen for k in range(3)]
    cnt = _int(count, "count", 1, 500)
    spd = _num(speed, "speed", gt=0.0)
    spr_rad = math.radians(_num(spread_deg, "spread_deg", lo=0.0, hi=180.0))
    streak_l = max(spd * 0.16, ctx.mm(12)) if length is None else _num(length, "length", gt=0.0)
    streak_r = max(streak_l * 0.055, ctx.mm(1.5)) if thickness is None else _num(thickness, "thickness", gt=0.0)
    em = _num(strength, "strength", lo=0.0, hi=1000.0)
    sd = _req_seed(seed)
    actual_name = _resolve_name(ctx.scene, name, "sparks")

    # Orthonormal basis around burst axis.
    ref = [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0]
    u = [
        ref[1] * axis[2] - ref[2] * axis[1],
        ref[2] * axis[0] - ref[0] * axis[2],
        ref[0] * axis[1] - ref[1] * axis[0],
    ]
    ulen = math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
    u = [u[k] / ulen for k in range(3)]
    v = [
        axis[1] * u[2] - axis[2] * u[1],
        axis[2] * u[0] - axis[0] * u[2],
        axis[0] * u[1] - axis[1] * u[0],
    ]

    rng = random.Random(sd)
    sparks: list[Scene] = []
    for _ in range(cnt):
        ang = rng.uniform(0.0, spr_rad)
        phi = rng.uniform(0.0, math.tau)
        sa, ca = math.sin(ang), math.cos(ang)
        vel = [
            axis[k] * ca + (u[k] * math.cos(phi) + v[k] * math.sin(phi)) * sa
            for k in range(3)
        ]
        t = rng.uniform(0.15, 1.0)
        dist = spd * t
        # Slight gravity droop along -Z gives natural ballistic arc streaks.
        px = orig[0] + vel[0] * dist
        py = orig[1] + vel[1] * dist
        pz = orig[2] + vel[2] * dist - 0.18 * spd * (t * t)
        tan = [vel[0], vel[1], vel[2] - 0.36 * t]
        slen = streak_l * rng.uniform(0.65, 1.45)
        s = Scene()
        s.add_cylinder(streak_r * rng.uniform(0.7, 1.3), slen, 6)
        _orient_cylinder_along(s, tan[0], tan[1], tan[2])
        s.translate(px, py, pz, "all")
        sparks.append(s)
    _finalize_fx(ctx, sparks, actual_name, color, opacity, emissive_strength=em, additive=True, roughness=0.2)

