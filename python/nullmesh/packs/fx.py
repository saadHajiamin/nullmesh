"""FX pack: non-solid atmospheric and emissive visual effects tagged `PartRole::Fx`."""

from __future__ import annotations

import math
import random

from .._nullmesh import Scene
from ..registry import command


def _vec3(value, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) for v in value
    ):
        raise ValueError(f"{label} must be a 3-number tuple/list, got {value!r}")
    return [float(value[0]), float(value[1]), float(value[2])]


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


def _finalize_fx(ctx, shapes: list[Scene], name: str, color, opacity: float, emissive_strength: float):
    if not (0.0 < float(opacity) <= 1.0):
        raise ValueError(f"opacity must be in (0, 1], got {opacity!r}")
    col = _vec3(color, "color")
    tmp = Scene()
    tmp.add_group(shapes, name, None, "fx")
    tmp.apply_material(name, "plastic", col, 0.3, 0.0, None, None, float(opacity))
    if emissive_strength > 0.0:
        tmp.add_emission(name, col, float(emissive_strength))
    tmp.set_role(name, "fx")
    tmp.set_additive(name, True)
    # Ensure name uniqueness inside ctx.scene cleanly.
    if len(ctx.scene) > 0:
        existing = set(ctx.scene.names("all"))
        if any(n == name or n.startswith(f"{name}.") for n in existing):
            raise ValueError(f"name '{name}' is already used")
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
    name="god_rays",
):
    """Add soft additive volumetric light shafts tagged as Fx (ignored by CAD assertions)."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 64):
        raise ValueError(f"count must be an integer between 1 and 64, got {count!r}")
    center, span = _scene_span(ctx.scene, ctx)
    h = span * 1.9 if height is None else float(height)
    r = span * 0.24 if radius is None else float(radius)
    if h <= 0 or r <= 0:
        raise ValueError("height and radius must be positive")
    rng = random.Random(int(seed))
    rays: list[Scene] = []
    for i in range(count):
        cone = Scene()
        bot_r = r * rng.uniform(0.75, 1.25)
        top_r = bot_r * rng.uniform(0.18, 0.32)
        ray_h = h * rng.uniform(0.85, 1.15)
        cone.add_cone(bot_r, ray_h, top_r, 20)
        az = math.tau * i / count + rng.uniform(-0.25, 0.25)
        spread = span * rng.uniform(0.18, 0.62) if count > 1 else 0.0
        tilt = float(angle_deg) + rng.uniform(-4.0, 4.0)
        cone.rotate(rng.uniform(-3.0, 3.0), tilt, rng.uniform(-15.0, 15.0), "all")
        cone.translate(
            center[0] + math.cos(az) * spread,
            center[1] + math.sin(az) * spread,
            center[2] + ray_h * 0.28,
            "all",
        )
        rays.append(cone)
    _finalize_fx(ctx, rays, name, color, opacity, emissive_strength=0.30)


@command("shape")
def add_dust_motes(
    ctx,
    count=60,
    radius=None,
    size=None,
    color=(1.0, 0.96, 0.85),
    opacity=0.45,
    seed=42,
    name="dust_motes",
):
    """Add deterministic floating dust mote particles tagged as Fx."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 500):
        raise ValueError(f"count must be an integer between 1 and 500, got {count!r}")
    center, span = _scene_span(ctx.scene, ctx)
    r_vol = span * 1.15 if radius is None else float(radius)
    p_size = max(r_vol * 0.010, ctx.mm(2)) if size is None else float(size)
    if r_vol <= 0 or p_size <= 0:
        raise ValueError("radius and size must be positive")
    rng = random.Random(int(seed))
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
    _finalize_fx(ctx, motes, name, color, opacity, emissive_strength=0.75)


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
    opacity=0.45,
    seed=42,
    name="rain",
):
    """Add slanted rain streak particles tagged as Fx."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 500):
        raise ValueError(f"count must be an integer between 1 and 500, got {count!r}")
    center, span = _scene_span(ctx.scene, ctx)
    r_vol = span * 1.25 if radius is None else float(radius)
    h_vol = span * 1.9 if height is None else float(height)
    streak_len = max(h_vol * 0.08, ctx.mm(25)) if length is None else float(length)
    streak_r = max(streak_len * 0.025, ctx.mm(1)) if thickness is None else float(thickness)
    if r_vol <= 0 or h_vol <= 0 or streak_len <= 0 or streak_r <= 0:
        raise ValueError("radius, height, length and thickness must be positive")
    rng = random.Random(int(seed))
    drops: list[Scene] = []
    for _ in range(count):
        drop = Scene()
        dl = streak_len * rng.uniform(0.7, 1.35)
        drop.add_cylinder(streak_r, dl, 6)
        drop.rotate(0.0, float(slant_deg), 0.0, "all")
        ang = rng.uniform(0.0, math.tau)
        dist = r_vol * math.sqrt(rng.random())
        drop.translate(
            center[0] + dist * math.cos(ang),
            center[1] + dist * math.sin(ang),
            center[2] + rng.uniform(-h_vol * 0.3, h_vol * 0.7),
            "all",
        )
        drops.append(drop)
    _finalize_fx(ctx, drops, name, color, opacity, emissive_strength=0.55)


@command("shape")
def add_laser_beam(
    ctx,
    start=(0, 0, 0),
    end=(1, 0, 0),
    radius=None,
    color=(1.0, 0.15, 0.1),
    strength=12.0,
    name="laser_beam",
):
    """Add an emissive additive laser beam connecting `start` and `end`, tagged as Fx."""
    p0 = _vec3(start, "start")
    p1 = _vec3(end, "end")
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length <= 1e-9:
        raise ValueError("laser start and end must be distinct points")
    rad = max(length * 0.008, ctx.mm(2)) if radius is None else float(radius)
    if rad <= 0:
        raise ValueError(f"radius must be positive, got {radius!r}")
    if float(strength) < 0:
        raise ValueError(f"strength cannot be negative, got {strength!r}")
    beam = Scene()
    beam.add_cylinder(rad, length, 16)
    _orient_cylinder_along(beam, dx, dy, dz)
    beam.translate((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5, "all")
    _finalize_fx(ctx, [beam], name, color, opacity=0.95, emissive_strength=float(strength))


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
    name="particle_shell",
):
    """Add a spherical shell of glowing FX particles surrounding `target`."""
    if not isinstance(count, int) or isinstance(count, bool) or not (1 <= count <= 500):
        raise ValueError(f"count must be an integer between 1 and 500, got {count!r}")
    if len(ctx.scene) == 0:
        center, base_r = [0.0, 0.0, 0.0], ctx.mm(1000)
    else:
        lo, hi = ctx.scene.bounds(target)
        center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        base_r = max(math.sqrt(dx * dx + dy * dy + dz * dz) * 0.5, ctx.mm(50))
    off = base_r * 0.35 if offset is None else float(offset)
    shell_r = base_r + off
    p_size = max(shell_r * 0.025, ctx.mm(3)) if size is None else float(size)
    if shell_r <= 0 or p_size <= 0:
        raise ValueError("offset and size must yield positive shell radius and particle size")
    rng = random.Random(int(seed))
    particles: list[Scene] = []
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
    _finalize_fx(ctx, particles, name, color, opacity, emissive_strength=1.45)
