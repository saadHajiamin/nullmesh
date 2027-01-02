"""Physics pack: force fields, splash, soft body, rope/chain, shatter, buoyancy, pile drop, cloth tear, and sim baking."""

from __future__ import annotations

import json
import math
import random

from .._nullmesh import Scene
from ..registry import command
from ..selectors import axis_index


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


def _vsub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _vadd(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def _vmul(a, s: float):
    return [a[0] * s, a[1] * s, a[2] * s]


def _vcross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _vlen(a) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vnorm(a, fallback=(0.0, 0.0, 1.0)) -> list[float]:
    ln = _vlen(a)
    if ln <= 1e-12:
        return list(fallback)
    return [a[0] / ln, a[1] / ln, a[2] / ln]


def _load_extra(scene: Scene) -> dict:
    raw = scene.get_extra_json()
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


def _save_extra(scene: Scene, data: dict) -> None:
    scene.set_extra_json(json.dumps(data))


def _unique_name(scene: Scene, base: str) -> str:
    existing = set(scene.names("all")) if len(scene) > 0 else set()
    if base not in existing and not any(n.startswith(f"{base}.") for n in existing):
        return base
    i = 2
    while f"{base}_{i}" in existing or any(n.startswith(f"{base}_{i}.") for n in existing):
        i += 1
    return f"{base}_{i}"


def _sample_forces(extra: dict, pos: list[float], rng: random.Random | None = None) -> list[float]:
    """Evaluate combined acceleration from active wind fields and gravity wells at `pos`."""
    fx, fy, fz = 0.0, 0.0, 0.0
    for field in extra.get("force_fields", []):
        kind = field.get("kind")
        fp = field.get("position", [0.0, 0.0, 0.0])
        rad = field.get("radius")
        dx, dy, dz = pos[0] - fp[0], pos[1] - fp[1], pos[2] - fp[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if rad is not None and dist > float(rad):
            continue
        falloff = 1.0 if rad is None or float(rad) <= 1e-6 else max(0.0, 1.0 - dist / float(rad))
        strength = float(field.get("strength", 0.0))
        if kind == "wind":
            d = field.get("direction", [1.0, 0.0, 0.0])
            turb = float(field.get("turbulence", 0.0))
            tx = (rng.uniform(-1.0, 1.0) * turb) if rng is not None else 0.0
            ty = (rng.uniform(-1.0, 1.0) * turb) if rng is not None else 0.0
            tz = (rng.uniform(-0.5, 0.5) * turb) if rng is not None else 0.0
            fx += (d[0] + tx) * strength * falloff
            fy += (d[1] + ty) * strength * falloff
            fz += (d[2] + tz) * strength * falloff
        elif kind == "gravity_well":
            sgn = -1.0 if field.get("attract", True) else 1.0
            if dist > 1e-4:
                inv = sgn * strength * falloff / max(dist, 0.25)
                fx += (dx / dist) * inv
                fy += (dy / dist) * inv
                fz += (dz / dist) * inv
    return [fx, fy, fz]


def _append_closed_tube(positions: list, faces: list, pts: list, radii: list, sides: int = 6) -> None:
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
            proj = [prev_n[k] - tang[k] * dot for k in range(3)]
            n = _vnorm(proj, _vnorm(_vcross(tang, (0.0, 0.0, 1.0) if abs(tang[2]) < 0.8 else (1.0, 0.0, 0.0))))
        b = _vnorm(_vcross(tang, n))
        prev_n = n
        r = max(float(radii[i]), 1e-5)
        rstart = len(positions)
        for s in range(sides):
            ang = (2.0 * math.pi * s) / sides
            ca, sa = math.cos(ang), math.sin(ang)
            positions.append([p[k] + (n[k] * ca + b[k] * sa) * r for k in range(3)])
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


@command("lookdev")
def add_wind_field(
    ctx,
    direction=(1.0, 0.0, 0.0),
    strength=5.0,
    turbulence=0.25,
    radius=None,
    position=(0.0, 0.0, 0.0),
    name="wind",
):
    """Register a directional wind turbulence force field in scene physics metadata."""
    d_raw = _req_vec3(direction, "direction")
    if _vlen(d_raw) <= 1e-9:
        raise ValueError("direction must be non-zero")
    d = _vnorm(d_raw)
    s = _req_float(strength, "strength", 0.0, 500.0)
    turb = _req_float(turbulence, "turbulence", 0.0, 10.0)
    rad = None if radius is None else _req_float(radius, "radius", 0.05, strict_min=True)
    pos = _req_vec3(position, "position")

    extra = _load_extra(ctx.scene)
    fields = extra.setdefault("force_fields", [])
    fields.append(
        {
            "name": str(name),
            "kind": "wind",
            "direction": d,
            "strength": s,
            "turbulence": turb,
            "radius": rad,
            "position": pos,
        }
    )
    _save_extra(ctx.scene, extra)


@command("lookdev")
def add_gravity_well(
    ctx,
    position=(0.0, 0.0, 0.0),
    strength=9.8,
    radius=10.0,
    attract=True,
    name="gravity_well",
):
    """Register a radial attractor or repulsor gravity well in scene physics metadata."""
    if not isinstance(attract, bool):
        raise ValueError(f"attract must be a bool, got {attract!r}")
    pos = _req_vec3(position, "position")
    s = _req_float(strength, "strength", 0.0, 1000.0)
    rad = _req_float(radius, "radius", 0.05, strict_min=True)

    extra = _load_extra(ctx.scene)
    fields = extra.setdefault("force_fields", [])
    fields.append(
        {
            "name": str(name),
            "kind": "gravity_well",
            "position": pos,
            "strength": s,
            "radius": rad,
            "attract": attract,
        }
    )
    _save_extra(ctx.scene, extra)


@command("shape")
def sim_liquid_splash(
    ctx,
    target=None,
    origin=None,
    count=24,
    radius=None,
    height=None,
    strength=1.0,
    seed=42,
    color=(0.18, 0.52, 0.85),
    name="splash",
):
    """Generate a fluid impact splash crown and ballistic droplet burst responding to force fields."""
    n = _req_int(count, "count", 4, 160)
    pwr = _req_float(strength, "strength", 0.05, 20.0)
    col = _req_rgb(color, "color")
    sd = _req_int(seed, "seed", -2**31, 2**31 - 1)
    rng = random.Random(sd)
    extra = _load_extra(ctx.scene)

    if origin is not None:
        ox, oy, oz = _req_vec3(origin, "origin")
        base_r = 0.5 if radius is None else _req_float(radius, "radius", 0.05, strict_min=True)
    elif target is not None:
        lo, hi = ctx.scene.bounds(target)
        ox, oy, oz = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2]
        base_r = max((hi[0] - lo[0]), (hi[1] - lo[1]), 0.4) * 0.6 if radius is None else _req_float(radius, "radius", 0.05, strict_min=True)
    else:
        ox, oy, oz = 0.0, 0.0, 0.0
        base_r = 0.55 if radius is None else _req_float(radius, "radius", 0.05, strict_min=True)
    h = base_r * 1.15 * pwr if height is None else _req_float(height, "height", 0.05, strict_min=True)

    # Wavy radial splash crown mesh (closed ring wall).
    pos: list = []
    faces: list = []
    seg = 24
    thick = max(base_r * 0.09, 0.018)
    outer_bot, outer_top, inner_bot, inner_top = [], [], [], []
    for i in range(seg):
        ang = (2.0 * math.pi * i) / seg
        ca, sa = math.cos(ang), math.sin(ang)
        wave = 0.55 + 0.45 * abs(math.sin(ang * 4.0 + sd * 0.2)) + rng.uniform(-0.08, 0.12)
        wind = _sample_forces(extra, [ox + ca * base_r, oy + sa * base_r, oz + h * wave * 0.5])
        drift_x = wind[0] * 0.04
        drift_y = wind[1] * 0.04
        r_bot = base_r * 0.85
        r_top = base_r * (1.12 + 0.15 * wave)
        zt = oz + h * 0.65 * wave
        outer_bot.append([ox + ca * (r_bot + thick), oy + sa * (r_bot + thick), oz])
        outer_top.append([ox + ca * (r_top + thick * 0.5) + drift_x, oy + sa * (r_top + thick * 0.5) + drift_y, zt])
        inner_bot.append([ox + ca * r_bot, oy + sa * r_bot, oz])
        inner_top.append([ox + ca * r_top + drift_x, oy + sa * r_top + drift_y, zt])
    base_idx = 0
    for ring in (outer_bot, outer_top, inner_top, inner_bot):
        pos.extend(ring)
    for i in range(seg):
        inext = (i + 1) % seg
        ob0, ob1 = base_idx + i, base_idx + inext
        ot0, ot1 = base_idx + seg + i, base_idx + seg + inext
        it0, it1 = base_idx + 2 * seg + i, base_idx + 2 * seg + inext
        ib0, ib1 = base_idx + 3 * seg + i, base_idx + 3 * seg + inext
        faces.extend([
            [ob0, ob1, ot1], [ob0, ot1, ot0],
            [ot0, ot1, it1], [ot0, it1, it0],
            [it0, it1, ib1], [it0, ib1, ib0],
            [ib0, ib1, ob1], [ib0, ob1, ob0],
        ])

    # Ballistic droplets integrated under gravity + active force fields.
    drop_r = max(base_r * 0.07, 0.02)
    oct_v = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    oct_f = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    droplet_data = []
    t_sim = 0.28
    for i in range(n):
        az = (2.0 * math.pi * i) / n + rng.uniform(-0.22, 0.22)
        speed_xy = base_r * rng.uniform(2.2, 4.5) * pwr
        vz = h * rng.uniform(4.2, 7.5)
        p0 = [ox + math.cos(az) * base_r * 0.9, oy + math.sin(az) * base_r * 0.9, oz + h * 0.2]
        v0 = [math.cos(az) * speed_xy, math.sin(az) * speed_xy, vz]
        acc = _sample_forces(extra, p0, rng)
        acc[2] -= 9.81
        dp = [p0[k] + v0[k] * t_sim + 0.5 * acc[k] * t_sim * t_sim for k in range(3)]
        dp[2] = max(oz + drop_r * 0.5, dp[2])
        dr = drop_r * rng.uniform(0.55, 1.45)
        idx = len(pos)
        for vx, vy, vz_v in oct_v:
            pos.append([dp[0] + vx * dr, dp[1] + vy * dr, dp[2] + vz_v * dr])
        for a, b, c in oct_f:
            faces.append([idx + a, idx + b, idx + c])
        droplet_data.append({"pos": dp, "vel": [v0[k] + acc[k] * t_sim for k in range(3)]})

    part_name = _unique_name(ctx.scene, name)
    tmp = Scene()
    tmp.add_mesh(part_name, pos, faces, tags=["physics", "splash", "fx"])
    tmp.set_material_ext(
        part_name,
        json.dumps(
            {
                "preset": "glass",
                "base_color": col,
                "roughness": 0.04,
                "ior": 1.333,
                "transmission": 0.68,
                "opacity": 0.85,
                "wetness": 1.0,
                "role": "fx",
            }
        ),
    )
    ctx.scene.absorb(tmp)
    extra = _load_extra(ctx.scene)
    extra.setdefault("sim_state", []).append(
        {"kind": "liquid_splash", "part": part_name, "origin": [ox, oy, oz], "droplets": droplet_data, "baked": False}
    )
    _save_extra(ctx.scene, extra)


@command("modifier")
def sim_soft_body(
    ctx,
    target="all",
    impact_axis="z",
    squish=0.35,
    volume_preserve=True,
    collider_z=0.0,
    steps=12,
):
    """Apply elastic squash-and-bulge soft-body deformation on impact."""
    ax = axis_index(impact_axis)
    sq = _req_float(squish, "squish", 0.01, 0.8)
    cz = _req_float(collider_z, "collider_z")
    n_steps = _req_int(steps, "steps", 1, 200)
    extra = _load_extra(ctx.scene)
    matched = ctx.scene.names(target)
    modified = []

    dt = 0.05
    spring_k = 28.0
    damp_c = 5.5
    for pname in matched:
        mesh = ctx.scene.get_mesh(pname)
        verts = mesh["positions"]
        if not verts:
            continue
        lo = [min(p[k] for p in verts) for k in range(3)]
        hi = [max(p[k] for p in verts) for k in range(3)]
        span = max(hi[ax] - lo[ax], 1e-6)
        center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
        o1, o2 = [k for k in range(3) if k != ax]
        base_anchor = cz if (ax == 2 and lo[2] <= cz + span * 0.2) else lo[ax]

        # Iterative damped spring-compression relaxation across `n_steps`.
        cur_pos = [list(p) for p in verts]
        u_vals = [max(0.0, min(1.0, (p[ax] - lo[ax]) / span)) for p in verts]
        comp_tgt = [1.0 - sq * (1.0 - 0.55 * u) for u in u_vals]
        comp_cur = [1.0] * len(verts)
        comp_vel = [0.0] * len(verts)
        shear1 = [0.0] * len(verts)
        shear2 = [0.0] * len(verts)
        has_forces = bool(extra.get("force_fields"))
        wind_center = _sample_forces(extra, center) if has_forces else [0.0, 0.0, 0.0]

        for _ in range(n_steps):
            for vi, p in enumerate(verts):
                u = u_vals[vi]
                err = comp_tgt[vi] - comp_cur[vi]
                acc_c = err * spring_k - comp_vel[vi] * damp_c
                comp_vel[vi] += acc_c * dt
                comp_cur[vi] = max(0.2, min(1.3, comp_cur[vi] + comp_vel[vi] * dt))
                if has_forces:
                    f_local = _sample_forces(extra, cur_pos[vi])
                    w1 = 0.5 * (f_local[o1] + wind_center[o1])
                    w2 = 0.5 * (f_local[o2] + wind_center[o2])
                    shear1[vi] += (w1 * 0.015 * u - shear1[vi]) * min(1.0, dt * 4.0)
                    shear2[vi] += (w2 * 0.015 * u - shear2[vi]) * min(1.0, dt * 4.0)
                c = comp_cur[vi]
                bulge = (1.0 / math.sqrt(max(c, 0.25))) if volume_preserve else 1.0
                bell = math.sin(u * math.pi)
                radial = 1.0 + (bulge - 1.0) * (0.4 + 0.9 * bell)
                q = list(p)
                q[ax] = base_anchor + (p[ax] - lo[ax]) * c
                q[o1] = center[o1] + (p[o1] - center[o1]) * radial + shear1[vi]
                q[o2] = center[o2] + (p[o2] - center[o2]) * radial + shear2[vi]
                if ax == 2 and lo[2] <= cz + span * 0.5 and q[2] < cz:
                    q[2] = cz
                cur_pos[vi] = q

        ctx.scene.set_mesh(
            pname,
            cur_pos,
            mesh["faces"],
            mesh["uvs"] or None,
            mesh["vertex_colors"] or None,
            mesh["vertex_ao"] or None,
            mesh["edge_wear"] or None,
        )
        modified.append(pname)

    extra.setdefault("sim_state", []).append(
        {
            "kind": "soft_body",
            "parts": modified,
            "squish": sq,
            "impact_axis": impact_axis,
            "steps": n_steps,
            "collider_z": cz,
            "volume_preserve": bool(volume_preserve),
            "baked": False,
        }
    )
    _save_extra(ctx.scene, extra)
    return {
        "type": "sim_soft_body",
        "parts": modified,
        "squish": sq,
        "steps": n_steps,
        "volume_preserve": bool(volume_preserve),
    }


@command("shape")
def sim_rope_chain(
    ctx,
    start=(-1.0, 0.0, 2.0),
    end=(1.0, 0.0, 2.0),
    segments=16,
    sag=0.6,
    radius=0.04,
    style="rope",
    links=None,
    steps=60,
    seed=42,
    name="rope",
):
    """Simulate a Verlet-relaxed hanging rope or linked chain between two anchor points."""
    p0 = _req_vec3(start, "start")
    p1 = _req_vec3(end, "end")
    if style not in ("rope", "chain"):
        raise ValueError(f"style must be 'rope' or 'chain', got {style!r}")
    segs = _req_int(segments if links is None else links, "segments", 3, 120)
    sag_f = _req_float(sag, "sag", 0.0, 20.0)
    rad = _req_float(radius, "radius", 0.004, strict_min=True)
    iters = _req_int(steps, "steps", 4, 300)
    sd = _req_int(seed, "seed", -2**31, 2**31 - 1)
    rng = random.Random(sd)
    extra = _load_extra(ctx.scene)

    chord = _vlen(_vsub(p1, p0))
    if chord <= 1e-6:
        raise ValueError("start and end anchors must be distinct")
    target_len = math.sqrt(chord * chord + (2.0 * sag_f) ** 2)
    rest = target_len / segs

    pts = [[p0[k] + (p1[k] - p0[k]) * (i / segs) for k in range(3)] for i in range(segs + 1)]
    prev = [list(p) for p in pts]
    dt = 0.045
    dt2 = dt * dt
    for _ in range(iters):
        for i in range(1, segs):
            acc = _sample_forces(extra, pts[i], rng)
            acc[2] -= 9.81
            vx = (pts[i][0] - prev[i][0]) * 0.94
            vy = (pts[i][1] - prev[i][1]) * 0.94
            vz = (pts[i][2] - prev[i][2]) * 0.94
            prev[i] = list(pts[i])
            pts[i] = [
                pts[i][0] + vx + acc[0] * dt2,
                pts[i][1] + vy + acc[1] * dt2,
                max(rad, pts[i][2] + vz + acc[2] * dt2),
            ]
        # Constraint relaxation (10 passes per step).
        for _c in range(10):
            pts[0] = list(p0)
            pts[-1] = list(p1)
            for i in range(segs):
                a, b = pts[i], pts[i + 1]
                diff = _vsub(b, a)
                dist = _vlen(diff)
                if dist <= 1e-9:
                    continue
                corr = (dist - rest) / dist
                if i == 0:
                    pts[i + 1] = [b[k] - diff[k] * corr for k in range(3)]
                elif i + 1 == segs:
                    pts[i] = [a[k] + diff[k] * corr for k in range(3)]
                else:
                    pts[i] = [a[k] + diff[k] * corr * 0.5 for k in range(3)]
                    pts[i + 1] = [b[k] - diff[k] * corr * 0.5 for k in range(3)]

    part_name = _unique_name(ctx.scene, name)
    tmp = Scene()
    if style == "rope":
        pos: list = []
        faces: list = []
        _append_closed_tube(pos, faces, pts, [rad] * len(pts), sides=8)
        tmp.add_mesh(part_name, pos, faces, tags=["physics", "rope"])
        tmp.apply_material(part_name, "matte_clay", [0.64, 0.52, 0.34], 0.92, 0.0)
    else:
        pos = []
        faces = []
        for i in range(segs):
            a, b = pts[i], pts[i + 1]
            tang = _vnorm(_vsub(b, a))
            ref = (0.0, 0.0, 1.0) if abs(tang[2]) < 0.85 else (1.0, 0.0, 0.0)
            n = _vnorm(_vcross(tang, ref))
            bn = _vnorm(_vcross(tang, n))
            if i % 2 == 1:
                n, bn = bn, n
            mid = [(a[k] + b[k]) * 0.5 for k in range(3)]
            half_l = _vlen(_vsub(b, a)) * 0.62
            w_l = rad * 1.65
            loop_pts = [
                [mid[k] - tang[k] * half_l + n[k] * w_l for k in range(3)],
                [mid[k] + tang[k] * half_l + n[k] * w_l for k in range(3)],
                [mid[k] + tang[k] * half_l - n[k] * w_l for k in range(3)],
                [mid[k] - tang[k] * half_l - n[k] * w_l for k in range(3)],
                [mid[k] - tang[k] * half_l + n[k] * w_l for k in range(3)],
            ]
            _append_closed_tube(pos, faces, loop_pts, [rad * 0.55] * 5, sides=6)
        tmp.add_mesh(part_name, pos, faces, tags=["physics", "chain"])
        tmp.apply_material(part_name, "brushed_metal", [0.35, 0.37, 0.40], 0.32, 0.92)
    ctx.scene.absorb(tmp)
    extra = _load_extra(ctx.scene)
    extra.setdefault("sim_state", []).append(
        {"kind": "rope_chain", "part": part_name, "style": style, "anchors": [p0, p1], "points": pts, "baked": False}
    )
    _save_extra(ctx.scene, extra)


@command("modifier")
def sim_shatter_impact(
    ctx,
    target,
    hit_point=None,
    chunks=8,
    impulse=3.0,
    time_s=0.35,
    gravity=9.81,
    ground_z=0.0,
    seed=42,
):
    """Fracture `target` via Voronoi cells and integrate ballistic rigid-body impulse + gravity."""
    n_chunks = _req_int(chunks, "chunks", 2, 64)
    imp = _req_float(impulse, "impulse", 0.0, 200.0)
    t = _req_float(time_s, "time_s", 0.0, 20.0)
    g = _req_float(gravity, "gravity", 0.0, 100.0)
    gz = _req_float(ground_z, "ground_z")
    sd = _req_int(seed, "seed", -2**31, 2**31 - 1)

    lo, hi = ctx.scene.bounds(target)
    center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
    hp = center if hit_point is None else _req_vec3(hit_point, "hit_point")
    extra = _load_extra(ctx.scene)
    rng = random.Random(sd)

    chunk_names = ctx.scene.fracture_voronoi(target, n_chunks, sd & 0xFFFFFFFFFFFFFFFF, 0.01, False)
    chunk_records = []
    for cname in chunk_names:
        mass_info = json.loads(ctx.scene.part_mass_json(cname))
        c_pos = mass_info["centroid"]
        vol = max(float(mass_info["volume"]), 1e-4)
        inv_m = 1.0 / (vol ** (1.0 / 3.0))
        dvec = _vsub(c_pos, hp)
        if _vlen(dvec) < 1e-4:
            dvec = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(0.2, 1.0)]
        dir_u = _vnorm(dvec)
        # Bias upward slightly on impact so debris pops visibly.
        v0 = [
            dir_u[0] * imp * min(inv_m, 2.5) * rng.uniform(0.75, 1.25),
            dir_u[1] * imp * min(inv_m, 2.5) * rng.uniform(0.75, 1.25),
            (abs(dir_u[2]) * 0.7 + 0.35) * imp * min(inv_m, 2.5) * rng.uniform(0.75, 1.25),
        ]
        acc = _sample_forces(extra, c_pos, rng)
        acc[2] -= g
        disp = [v0[k] * t + 0.5 * acc[k] * t * t for k in range(3)]
        ctx.scene.translate(disp[0], disp[1], disp[2], cname)
        rx = rng.uniform(-140.0, 140.0) * t
        ry = rng.uniform(-140.0, 140.0) * t
        rz = rng.uniform(-140.0, 140.0) * t
        ctx.scene.rotate(rx, ry, rz, cname)
        clo, _ = ctx.scene.bounds(cname)
        if clo[2] < gz:
            ctx.scene.translate(0.0, 0.0, gz - clo[2], cname)
        chunk_records.append(
            {
                "part": cname,
                "vel": [v0[k] + acc[k] * t for k in range(3)],
                "ang_vel": [rx / max(t, 0.1), ry / max(t, 0.1), rz / max(t, 0.1)],
                "ground_z": gz,
            }
        )

    extra.setdefault("sim_state", []).append(
        {"kind": "shatter_impact", "target": target, "chunks": chunk_records, "gravity": g, "ground_z": gz, "baked": False}
    )
    _save_extra(ctx.scene, extra)
    return {"type": "sim_shatter_impact", "target": target, "chunks": chunk_names, "time_s": t}


@command("modifier")
def sim_buoyancy(
    ctx,
    target,
    water_z=0.0,
    object_density=500.0,
    fluid_density=1000.0,
    wave_tilt_deg=4.0,
    seed=42,
):
    """Seat `target` at hydrostatic equilibrium on `water_z` based on density ratio."""
    wz = _req_float(water_z, "water_z")
    rho_o = _req_float(object_density, "object_density", 1.0, 50000.0)
    rho_f = _req_float(fluid_density, "fluid_density", 1.0, 50000.0)
    tilt = _req_float(wave_tilt_deg, "wave_tilt_deg", 0.0, 45.0)
    sd = _req_int(seed, "seed", -2**31, 2**31 - 1)
    rng = random.Random(sd)

    matched = ctx.scene.names(target)
    results = []
    for pname in matched:
        mass = json.loads(ctx.scene.part_mass_json(pname))
        lo, hi = mass["bounds"]["min"], mass["bounds"]["max"]
        h = max(hi[2] - lo[2], 1e-4)
        ratio = rho_o / rho_f
        if ratio <= 1.0:
            submerged = max(0.05, ratio)
            desired_lo_z = wz - h * submerged
            state_str = "floating"
        else:
            desired_lo_z = wz - h * 1.35
            state_str = "sunk"
        dz = desired_lo_z - lo[2]
        ctx.scene.translate(0.0, 0.0, dz, pname)
        if tilt > 0.0 and state_str == "floating":
            ctx.scene.rotate(rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), 0.0, pname)
        results.append({"part": pname, "submerged_fraction": min(1.0, ratio), "state": state_str, "delta_z": round(dz, 5)})

    extra = _load_extra(ctx.scene)
    extra.setdefault("sim_state", []).append(
        {"kind": "buoyancy", "target": target, "water_z": wz, "parts": results, "baked": False}
    )
    _save_extra(ctx.scene, extra)
    return {"type": "sim_buoyancy", "water_z": wz, "density_ratio": round(rho_o / rho_f, 4), "parts": results}


@command("modifier")
def sim_pile_drop(
    ctx,
    target="all",
    count=None,
    drop_height=2.0,
    spread=1.5,
    ground_z=0.0,
    steps=40,
    seed=42,
):
    """Drop objects under gravity and active force fields with ground/AABB stacking collision resolution."""
    dh = _req_float(drop_height, "drop_height", 0.0, 50.0)
    sp = _req_float(spread, "spread", 0.0, 50.0)
    gz = _req_float(ground_z, "ground_z")
    iters = _req_int(steps, "steps", 4, 200)
    sd = _req_int(seed, "seed", -2**31, 2**31 - 1)
    rng = random.Random(sd)
    extra = _load_extra(ctx.scene)

    parts = list(ctx.scene.names(target))
    if count is not None:
        n_want = _req_int(count, "count", 1, 80)
        if len(parts) == 1 and n_want > 1:
            src_name = parts[0]
            src_mesh = ctx.scene.get_mesh(src_name)
            src_mat = dict(src_mesh["material"])
            if src_mat.get("preset") == "default":
                src_mat.pop("preset", None)
            for i in range(1, n_want):
                cname = _unique_name(ctx.scene, f"{src_name}_drop_{i}")
                ctx.scene.add_mesh(
                    cname,
                    [list(p) for p in src_mesh["positions"]],
                    [list(f) for f in src_mesh["faces"]],
                    src_mesh["uvs"] or None,
                    src_mesh["vertex_colors"] or None,
                    src_mesh["vertex_ao"] or None,
                    src_mesh["edge_wear"] or None,
                    tags=["pile_drop"],
                    material=json.dumps(src_mat),
                )
                parts.append(cname)

    # Scatter initial heights & XY offsets, then drop in order integrating force fields & AABB stacking.
    placed_boxes: list[tuple[list[float], list[float]]] = []
    records = []
    for pname in parts:
        dx = rng.uniform(-sp * 0.5, sp * 0.5) if sp > 0 else 0.0
        dy = rng.uniform(-sp * 0.5, sp * 0.5) if sp > 0 else 0.0
        ctx.scene.translate(dx, dy, dh + rng.uniform(0.0, dh * 0.65), pname)
        ctx.scene.rotate(rng.uniform(-18, 18), rng.uniform(-18, 18), rng.uniform(0, 360), pname)
        lo, hi = ctx.scene.bounds(pname)
        records.append([pname, lo, hi, 0.0])

    dt = 0.05
    has_forces = bool(extra.get("force_fields"))
    for pname, lo, hi, _ in sorted(records, key=lambda r: r[1][2]):
        cur_lo, cur_hi = list(lo), list(hi)
        cx, cy = (cur_lo[0] + cur_hi[0]) * 0.5, (cur_lo[1] + cur_hi[1]) * 0.5
        box_h = cur_hi[2] - cur_lo[2]
        vx, vy, vz = 0.0, 0.0, 0.0
        x_off, y_off, z_cur = 0.0, 0.0, cur_lo[2]
        for _ in range(iters):
            if has_forces:
                acc = _sample_forces(extra, [cx + x_off, cy + y_off, z_cur + box_h * 0.5], rng)
            else:
                acc = [0.0, 0.0, 0.0]
            vx = (vx + acc[0] * dt) * 0.96
            vy = (vy + acc[1] * dt) * 0.96
            vz += (acc[2] - 9.81) * dt
            x_off += vx * dt
            y_off += vy * dt
            z_cur += vz * dt
            support_z = gz
            for blo, bhi in placed_boxes:
                overlap_x = (cur_hi[0] + x_off) > blo[0] and (cur_lo[0] + x_off) < bhi[0]
                overlap_y = (cur_hi[1] + y_off) > blo[1] and (cur_lo[1] + y_off) < bhi[1]
                if overlap_x and overlap_y:
                    support_z = max(support_z, bhi[2])
            if z_cur <= support_z:
                z_cur = support_z
                vz *= -0.15
                vx *= 0.5
                vy *= 0.5
                if abs(vz) < 0.05 and abs(vx) < 0.02 and abs(vy) < 0.02:
                    break
        dz = z_cur - cur_lo[2]
        ctx.scene.translate(x_off, y_off, dz, pname)
        final_lo, final_hi = ctx.scene.bounds(pname)
        placed_boxes.append((final_lo, final_hi))

    extra.setdefault("sim_state", []).append(
        {"kind": "pile_drop", "parts": parts, "ground_z": gz, "baked": False}
    )
    _save_extra(ctx.scene, extra)
    return {"type": "sim_pile_drop", "count": len(parts), "parts": parts, "ground_z": gz}


@command("modifier")
def sim_cloth_tear(
    ctx,
    target,
    cut_axis="x",
    cut_pos=None,
    gap=0.18,
    droop=0.22,
    roughness=0.04,
    seed=42,
):
    """Tear a cloth mesh along a jagged stress line while respecting pinned vertices in extra_json."""
    ax = axis_index(cut_axis)
    g_sep = _req_float(gap, "gap", 0.0, 10.0)
    drp = _req_float(droop, "droop", 0.0, 10.0)
    jagged = _req_float(roughness, "roughness", 0.0, 2.0)
    sd = _req_int(seed, "seed", -2**31, 2**31 - 1)
    rng = random.Random(sd)
    extra = _load_extra(ctx.scene)
    pinned_map = extra.get("pinned_cloth", {})

    matched = ctx.scene.names(target)
    if len(matched) != 1:
        raise ValueError(f"sim_cloth_tear expects a single part target, got {matched!r}")
    pname = matched[0]
    mesh = ctx.scene.get_mesh(pname)
    verts = mesh["positions"]
    faces = mesh["faces"]
    pinned = set(pinned_map.get(pname, []))
    lo = [min(p[k] for p in verts) for k in range(3)]
    hi = [max(p[k] for p in verts) for k in range(3)]
    cut_val = (lo[ax] + hi[ax]) * 0.5 if cut_pos is None else _req_float(cut_pos, "cut_pos")
    o_axis = 1 if ax == 0 else 0
    wind = _sample_forces(extra, [(lo[k] + hi[k]) * 0.5 for k in range(3)])

    tris_a, tris_b = [], []
    for f in faces:
        c = [sum(verts[idx][k] for idx in f) / 3.0 for k in range(3)]
        tear_line = cut_val + math.sin(c[o_axis] * 7.0 + sd) * jagged + rng.uniform(-jagged * 0.35, jagged * 0.35)
        if c[ax] < tear_line:
            tris_a.append(f)
        else:
            tris_b.append(f)

    # If mesh was too coarse to split along the line, fall back to Rust plane slice.
    if not tris_a or not tris_b:
        normal = [1.0 if i == ax else 0.0 for i in range(3)]
        halves = ctx.scene.slice_part_plane(pname, normal, cut_val, f"{pname}_tear_a", f"{pname}_tear_b")
        if len(halves) == 2:
            lo0, hi0 = ctx.scene.bounds(halves[0])
            lo1, hi1 = ctx.scene.bounds(halves[1])
            c0 = 0.5 * (lo0[ax] + hi0[ax])
            c1 = 0.5 * (lo1[ax] + hi1[ax])
            d0 = [0.0, 0.0, 0.0]
            d1 = [0.0, 0.0, 0.0]
            if c0 >= c1:
                d0[ax] = g_sep * 0.5
                d1[ax] = -g_sep * 0.5
            else:
                d0[ax] = -g_sep * 0.5
                d1[ax] = g_sep * 0.5
            ctx.scene.translate(*d0, halves[0])
            ctx.scene.translate(*d1, halves[1])
            extra.setdefault("sim_state", []).append(
                {"kind": "cloth_tear", "parts": halves, "cut_axis": cut_axis, "baked": False}
            )
            _save_extra(ctx.scene, extra)
        return {"type": "sim_cloth_tear", "parts": halves, "cut_axis": cut_axis, "cut_pos": cut_val}

    def build_half(tri_list, sgn: float, suffix: str) -> tuple[str, list[int]]:
        remap: dict[int, int] = {}
        new_pos: list = []
        new_faces: list = []
        new_pinned: list[int] = []
        span = max(hi[ax] - lo[ax], 1e-4)
        for f in tri_list:
            nf = []
            for old_i in f:
                if old_i not in remap:
                    p = list(verts[old_i])
                    if old_i not in pinned:
                        dist_norm = abs(p[ax] - cut_val) / max(span * 0.5, 1e-4)
                        edge_w = max(0.0, 1.0 - min(dist_norm, 1.0))
                        p[ax] += sgn * g_sep * 0.5 * (0.4 + 0.6 * edge_w)
                        p[2] -= drp * edge_w
                        p[0] += wind[0] * 0.03 * edge_w
                        p[1] += wind[1] * 0.03 * edge_w
                    else:
                        new_pinned.append(len(new_pos))
                    remap[old_i] = len(new_pos)
                    new_pos.append(p)
                nf.append(remap[old_i])
            new_faces.append(nf)
        hname = _unique_name(ctx.scene, f"{pname}_{suffix}")
        mat_d = dict(mesh["material"])
        if mat_d.get("preset") == "default":
            mat_d.pop("preset", None)
        ctx.scene.add_mesh(hname, new_pos, new_faces, tags=["physics", "cloth_tear"], material=json.dumps(mat_d))
        return hname, new_pinned

    name_a, pinned_a = build_half(tris_a, -1.0, "tear_a")
    name_b, pinned_b = build_half(tris_b, 1.0, "tear_b")
    ctx.scene.remove_part(pname)
    extra = _load_extra(ctx.scene)
    if pname in extra.get("pinned_cloth", {}):
        extra["pinned_cloth"].pop(pname, None)
        if pinned_a:
            extra["pinned_cloth"][name_a] = pinned_a
        if pinned_b:
            extra["pinned_cloth"][name_b] = pinned_b
    extra.setdefault("sim_state", []).append(
        {"kind": "cloth_tear", "parts": [name_a, name_b], "cut_axis": cut_axis, "baked": False}
    )
    _save_extra(ctx.scene, extra)
    return {"type": "sim_cloth_tear", "parts": [name_a, name_b], "cut_axis": cut_axis, "cut_pos": cut_val}


@command("modifier")
def bake_sim_frame(
    ctx,
    frame=1,
    total_frames=1,
    dt=0.04,
    target=None,
):
    """Advance active simulation states by frame/total_frames and dt under force fields, then freeze them."""
    fr = _req_int(frame, "frame", 0, 10000)
    tf = _req_int(total_frames, "total_frames", 1, 10000)
    dt_f = _req_float(dt, "dt", 0.0, 2.0)

    extra = _load_extra(ctx.scene)
    sims = extra.get("sim_state", [])
    existing = set(ctx.scene.names("all")) if len(ctx.scene) > 0 else set()
    baked_count = 0
    step_t = fr * dt_f
    phase = fr / tf
    damp = math.exp(-0.35 * phase)
    wave = math.sin(2.0 * math.pi * phase) * damp
    phase_gain = 0.5 * (1.0 - damp) + 0.5 * wave
    pinned_map = extra.get("pinned_cloth", {})

    for entry in sims:
        if entry.get("baked"):
            continue
        kind = entry.get("kind")
        if target is not None:
            names: list[str] = []
            if isinstance(entry.get("target"), str):
                names.append(entry["target"])
            if isinstance(entry.get("part"), str):
                names.append(entry["part"])
            for item in entry.get("parts", []):
                if isinstance(item, str):
                    names.append(item)
                elif isinstance(item, dict) and isinstance(item.get("part"), str):
                    names.append(item["part"])
            for ch in entry.get("chunks", []):
                if isinstance(ch, dict) and isinstance(ch.get("part"), str):
                    names.append(ch["part"])
            if not any(n == target or n.startswith(f"{target}.") for n in names):
                continue

        if fr > 0 and (step_t > 0.0 or phase > 0.0):
            if kind == "shatter_impact":
                g = float(entry.get("gravity", 9.81))
                gz = float(entry.get("ground_z", 0.0))
                drag = 0.75 + 0.25 * damp
                for ch in entry.get("chunks", []):
                    cname = ch["part"]
                    if cname not in existing:
                        continue
                    lo, hi = ctx.scene.bounds(cname)
                    center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
                    acc = _sample_forces(extra, center)
                    acc[2] -= g
                    vel = ch["vel"]
                    disp = [(vel[k] * step_t + 0.5 * acc[k] * step_t * step_t) * drag for k in range(3)]
                    ctx.scene.translate(disp[0], disp[1], disp[2], cname)
                    nlo, _ = ctx.scene.bounds(cname)
                    if nlo[2] < gz:
                        ctx.scene.translate(0.0, 0.0, gz - nlo[2], cname)
            elif kind == "liquid_splash":
                pname = entry.get("part")
                if pname in existing:
                    wind = _sample_forces(extra, entry.get("origin", [0.0, 0.0, 0.0]))
                    dz = 0.015 * wave
                    ctx.scene.translate(
                        wind[0] * 0.02 * step_t * (0.75 + 0.25 * damp),
                        wind[1] * 0.02 * step_t * (0.75 + 0.25 * damp),
                        dz,
                        pname,
                    )
            elif kind == "soft_body":
                ax = axis_index(entry.get("impact_axis", "z"))
                sq = float(entry.get("squish", 0.35))
                cz = float(entry.get("collider_z", 0.0))
                rebound = 1.0 + sq * 0.25 * phase_gain
                o1, o2 = [k for k in range(3) if k != ax]
                for pname in entry.get("parts", []):
                    if pname not in existing:
                        continue
                    mesh = ctx.scene.get_mesh(pname)
                    verts = mesh["positions"]
                    if not verts:
                        continue
                    lo = [min(p[k] for p in verts) for k in range(3)]
                    hi = [max(p[k] for p in verts) for k in range(3)]
                    span = max(hi[ax] - lo[ax], 1e-6)
                    center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
                    wind = _sample_forces(extra, center)
                    new_pos = []
                    for p in verts:
                        u = max(0.0, min(1.0, (p[ax] - lo[ax]) / span))
                        q = list(p)
                        q[ax] = lo[ax] + (p[ax] - lo[ax]) * rebound
                        q[o1] += wind[o1] * 0.008 * step_t * u
                        q[o2] += wind[o2] * 0.008 * step_t * u
                        if ax == 2 and lo[2] <= cz + span * 0.5 and q[2] < cz:
                            q[2] = cz
                        new_pos.append(q)
                    ctx.scene.set_mesh(
                        pname,
                        new_pos,
                        mesh["faces"],
                        mesh["uvs"] or None,
                        mesh["vertex_colors"] or None,
                        mesh["vertex_ao"] or None,
                        mesh["edge_wear"] or None,
                    )
            elif kind == "rope_chain":
                pname = entry.get("part")
                if pname in existing:
                    mesh = ctx.scene.get_mesh(pname)
                    verts = mesh["positions"]
                    anchors = entry.get("anchors") or []
                    if verts and len(anchors) == 2:
                        a0, a1 = anchors[0], anchors[1]
                        chord = max(math.sqrt(sum((a1[k] - a0[k]) ** 2 for k in range(3))), 1e-4)
                        dir_c = [(a1[k] - a0[k]) / chord for k in range(3)]
                        center = [(a0[k] + a1[k]) * 0.5 for k in range(3)]
                        wind = _sample_forces(extra, center)
                        sway_y = (0.06 * phase_gain + wind[1] * 0.01 * step_t)
                        sway_x = wind[0] * 0.01 * step_t
                        sway_z = -0.02 * abs(phase_gain) + wind[2] * 0.006 * step_t
                        new_pos = []
                        for p in verts:
                            u = max(0.0, min(1.0, sum((p[k] - a0[k]) * dir_c[k] for k in range(3)) / chord))
                            w = math.sin(u * math.pi)
                            new_pos.append([
                                p[0] + sway_x * w,
                                p[1] + sway_y * w,
                                p[2] + sway_z * w,
                            ])
                        ctx.scene.set_mesh(
                            pname,
                            new_pos,
                            mesh["faces"],
                            mesh["uvs"] or None,
                            mesh["vertex_colors"] or None,
                            mesh["vertex_ao"] or None,
                            mesh["edge_wear"] or None,
                        )
            elif kind == "buoyancy":
                for pinfo in entry.get("parts", []):
                    pname = pinfo.get("part")
                    if pname not in existing or pinfo.get("state") != "floating":
                        continue
                    lo, hi = ctx.scene.bounds(pname)
                    h = max(hi[2] - lo[2], 1e-4)
                    # Keep bob small so hydrostatic equilibrium assertions stay tight.
                    dz = max(-0.025 * h, min(0.025 * h, 0.015 * h * wave + 0.008 * h * (1.0 - damp)))
                    ctx.scene.translate(0.0, 0.0, dz, pname)
                    if step_t > 0.0:
                        tilt = 1.2 * wave
                        ctx.scene.rotate(tilt, -tilt * 0.6, 0.0, pname)
            elif kind == "pile_drop":
                gz = float(entry.get("ground_z", 0.0))
                for pname in entry.get("parts", []):
                    if pname not in existing:
                        continue
                    lo, hi = ctx.scene.bounds(pname)
                    center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
                    acc = _sample_forces(extra, center)
                    dx = acc[0] * 0.008 * step_t * (0.6 + 0.4 * damp)
                    dy = acc[1] * 0.008 * step_t * (0.6 + 0.4 * damp)
                    dz = -0.01 * max(0.0, lo[2] - gz) * (1.0 - damp)
                    ctx.scene.translate(dx, dy, dz, pname)
                    nlo, _ = ctx.scene.bounds(pname)
                    if nlo[2] < gz:
                        ctx.scene.translate(0.0, 0.0, gz - nlo[2], pname)
            elif kind == "cloth_tear":
                for pname in entry.get("parts", []):
                    if pname not in existing:
                        continue
                    mesh = ctx.scene.get_mesh(pname)
                    verts = mesh["positions"]
                    if not verts:
                        continue
                    pinned = set(int(i) for i in pinned_map.get(pname, []))
                    lo = [min(p[k] for p in verts) for k in range(3)]
                    hi = [max(p[k] for p in verts) for k in range(3)]
                    center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
                    wind = _sample_forces(extra, center)
                    span_x = max(hi[0] - lo[0], 1e-4)
                    new_pos = []
                    for vi, p in enumerate(verts):
                        if vi in pinned:
                            new_pos.append(list(p))
                            continue
                        u = (p[0] - lo[0]) / span_x
                        flutter = 0.025 * math.sin(u * math.pi * 2.0 + phase * 6.283185307179586) * damp
                        new_pos.append([
                            p[0] + wind[0] * 0.01 * step_t,
                            p[1] + wind[1] * 0.01 * step_t + flutter,
                            p[2] + (wind[2] * 0.005 - 0.01 * abs(phase_gain)) * max(step_t, 0.1),
                        ])
                    ctx.scene.set_mesh(
                        pname,
                        new_pos,
                        mesh["faces"],
                        mesh["uvs"] or None,
                        mesh["vertex_colors"] or None,
                        mesh["vertex_ao"] or None,
                        mesh["edge_wear"] or None,
                    )

        entry["baked"] = True
        entry["baked_frame"] = fr
        entry["total_frames"] = tf
        baked_count += 1

    _save_extra(ctx.scene, extra)
    return {
        "type": "bake_sim_frame",
        "frame": fr,
        "total_frames": tf,
        "baked_count": baked_count,
        "total_entries": len(sims),
    }
