"""Animation pack: dolly zoom, sinusoidal hover, gravity drop settling, and PBD cloth draping."""

from __future__ import annotations

import json
import math
import random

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


def _req_window(start_t, end_t) -> tuple[float, float]:
    s = _req_float(start_t, "start_t", 0.0, 1.0)
    e = _req_float(end_t, "end_t", 0.0, 1.0)
    if not (0.0 <= s < e <= 1.0):
        raise ValueError(f"start_t/end_t must satisfy 0.0 <= start_t < end_t <= 1.0, got ({s}, {e})")
    return s, e


def _ensure_motion(ctx) -> dict:
    if not hasattr(ctx, "motion") or ctx.motion is None:
        ctx.motion = {"easing": "ease_in_out", "camera_track": None, "part_tracks": []}
    return ctx.motion


@command("lookdev")
def dolly_zoom(
    ctx,
    target="all",
    start_focal_mm=35.0,
    end_focal_mm=85.0,
    start_t=0.0,
    end_t=1.0,
    frames=36,
):
    """Add a vertigo dolly-zoom camera track keeping subject framing constant while sweeping focal length."""
    f0 = _req_float(start_focal_mm, "start_focal_mm", 8.0, 400.0)
    f1 = _req_float(end_focal_mm, "end_focal_mm", 8.0, 400.0)
    s, e = _req_window(start_t, end_t)
    n_frames = _req_int(frames, "frames", 1, 3600)

    lo, hi = ctx.scene.bounds(target)
    anchor = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
    radius = max(math.sqrt(sum((hi[k] - lo[k]) ** 2 for k in range(3))) * 0.5, 1e-3)

    payload = json.loads(ctx.scene.export_render_payload_json())
    cam = payload["camera"]
    eye = cam.get("position", cam["eye"])
    tgt = cam["target"]
    dv = [eye[k] - tgt[k] for k in range(3)]
    dlen = math.sqrt(sum(c * c for c in dv))
    if dlen <= 1e-6:
        direction = [0.55, -0.71, 0.44]
        nl = math.sqrt(sum(c * c for c in direction))
        direction = [c / nl for c in direction]
        start_dist = radius * 3.0
    else:
        direction = [c / dlen for c in dv]
        start_dist = max(dlen, radius * 2.2)

    dz_track = {
        "target": target,
        "anchor_target": anchor,
        "direction": direction,
        "start_dist": start_dist,
        "start_focal_mm": f0,
        "end_focal_mm": f1,
        "start_t": s,
        "end_t": e,
        "frames": n_frames,
    }
    motion = _ensure_motion(ctx)
    motion["dolly_zoom"] = dz_track
    motion["camera_track"] = {"type": "dolly_zoom", **dz_track}

    # Set initial camera state immediately so static renders reflect frame 0.
    start_eye = [anchor[k] + direction[k] * start_dist for k in range(3)]
    ctx.scene.frame_camera("3/4_hero", target, start_eye, anchor, 0.68)
    ctx.scene.set_focal_length(f0)


@command("lookdev")
def animate_float(
    ctx,
    target="all",
    amplitude=0.15,
    cycles=1.0,
    axis="z",
    phase_deg=0.0,
    start_t=0.0,
    end_t=1.0,
):
    """Add a gentle sinusoidal hover animation track on `target`."""
    ctx.scene.names(target)  # validates target exists
    amp = _req_float(amplitude, "amplitude", 0.0, 100.0)
    cyc = _req_float(cycles, "cycles", 0.05, 100.0)
    axis_index(axis)
    ph = _req_float(phase_deg, "phase_deg", -3600.0, 3600.0)
    s, e = _req_window(start_t, end_t)

    motion = _ensure_motion(ctx)
    motion.setdefault("float_tracks", []).append(
        {
            "target": target,
            "amplitude": amp,
            "cycles": cyc,
            "axis": axis,
            "phase_deg": ph,
            "start_t": s,
            "end_t": e,
        }
    )


@command("modifier")
def drop_physics(
    ctx,
    target="all",
    ground_z=0.0,
    gravity=9.81,
    steps=40,
    tilt_deg=0.0,
    support=None,
    seed=42,
):
    """Simulate gravity settling so `target` lands cleanly on `support` or `ground_z`."""
    gz = _req_float(ground_z, "ground_z")
    g = _req_float(gravity, "gravity", 0.01, 200.0)
    iters = _req_int(steps, "steps", 1, 500)
    tilt = _req_float(tilt_deg, "tilt_deg", 0.0, 45.0)
    sd = _req_int(seed, "seed", -2**31, 2**31 - 1)
    rng = random.Random(sd)

    matched = ctx.scene.names(target)
    matched_set = set(matched)
    all_parts = ctx.scene.names("all")
    if support is not None:
        support_candidates = ctx.scene.names(support)
    else:
        support_candidates = [p for p in all_parts if p not in matched_set]

    settled = []
    dt = 0.05
    for pname in sorted(matched, key=lambda n: ctx.scene.bounds(n)[0][2]):
        lo, hi = ctx.scene.bounds(pname)
        cx, cy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
        rest_z = gz
        hit_support = None
        for sname in support_candidates:
            if sname == pname:
                continue
            hit = ctx.scene.raycast_surface_z(sname, cx, cy)
            if hit is not None:
                hz, _ = hit
                if hz <= lo[2] + 1e-4 and hz > rest_z:
                    rest_z = hz
                    hit_support = sname

        z_cur = lo[2]
        vz = 0.0
        for _ in range(iters):
            vz -= g * dt
            z_cur += vz * dt
            if z_cur <= rest_z:
                z_cur = rest_z
                vz *= -0.18
                if abs(vz) < 0.04:
                    break
        if z_cur > rest_z:
            # Ensure even short step counts settle flush to support.
            z_cur = rest_z

        dz = z_cur - lo[2]
        ctx.scene.translate(0.0, 0.0, dz, pname)
        if tilt > 0.0:
            ctx.scene.rotate(rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), 0.0, pname)
            nlo, _ = ctx.scene.bounds(pname)
            ctx.scene.translate(0.0, 0.0, rest_z - nlo[2], pname)
        if support is None:
            support_candidates.append(pname)
        settled.append({"part": pname, "rest_z": round(rest_z, 5), "delta_z": round(dz, 5), "support": hit_support})

    return {"type": "drop_physics", "target": target, "ground_z": gz, "settled": settled}


@command("modifier")
def cloth_drape(
    ctx,
    target,
    over=None,
    stiffness=0.85,
    iterations=18,
    gravity=9.81,
    clearance=0.015,
    ground_z=0.0,
    pin_top=False,
):
    """Drape a fabric mesh over an underlying collider using PBD edge constraints and BVH projection."""
    stiff = _req_float(stiffness, "stiffness", 0.05, 1.0)
    iters = _req_int(iterations, "iterations", 1, 120)
    g = _req_float(gravity, "gravity", 0.0, 100.0)
    clr = _req_float(clearance, "clearance", 0.001, 1.0)
    gz = _req_float(ground_z, "ground_z")
    if not isinstance(pin_top, bool):
        raise ValueError(f"pin_top must be a bool, got {pin_top!r}")

    matched = ctx.scene.names(target)
    if len(matched) != 1:
        raise ValueError(f"cloth_drape expects a single part target, got {matched!r}")
    pname = matched[0]
    mesh = ctx.scene.get_mesh(pname)
    pos = [list(p) for p in mesh["positions"]]
    faces = mesh["faces"]
    if not pos or not faces:
        raise ValueError(f"part '{pname}' has no geometry to drape")

    raw_extra = ctx.scene.get_extra_json()
    try:
        extra = json.loads(raw_extra) if raw_extra else {}
    except ValueError:
        extra = {}
    pinned = set(int(i) for i in extra.get("pinned_cloth", {}).get(pname, []) if 0 <= int(i) < len(pos))
    if pin_top:
        max_z = max(p[2] for p in pos)
        max_y = max(p[1] for p in pos)
        span_z = max_z - min(p[2] for p in pos)
        span_y = max_y - min(p[1] for p in pos)
        if span_z >= span_y * 0.5:
            tol = max(span_z * 0.05, 1e-3)
            pinned.update(i for i, p in enumerate(pos) if p[2] >= max_z - tol)
        else:
            tol = max(span_y * 0.05, 1e-3)
            pinned.update(i for i, p in enumerate(pos) if p[1] >= max_y - tol)

    # Extract unique structural edges; refine coarse unpinned sheets so box primitives drape cleanly.
    if not pinned and len(pos) < 36:
        for _ in range(2):
            mid_cache: dict[tuple[int, int], int] = {}
            def get_mid(a: int, b: int) -> int:
                key = (a, b) if a < b else (b, a)
                if key not in mid_cache:
                    pa, pb = pos[a], pos[b]
                    mid_cache[key] = len(pos)
                    pos.append([(pa[k] + pb[k]) * 0.5 for k in range(3)])
                return mid_cache[key]
            new_faces = []
            for a, b, c in faces:
                ab = get_mid(a, b)
                bc = get_mid(b, c)
                ca = get_mid(c, a)
                new_faces.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
            faces = new_faces
        mesh["uvs"] = []
        mesh["vertex_colors"] = []
        mesh["vertex_ao"] = []
        mesh["edge_wear"] = []

    edge_map: dict[tuple[int, int], float] = {}
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            key = (a, b) if a < b else (b, a)
            if key not in edge_map:
                dx = pos[b][0] - pos[a][0]
                dy = pos[b][1] - pos[a][1]
                dz = pos[b][2] - pos[a][2]
                edge_map[key] = math.sqrt(dx * dx + dy * dy + dz * dz)
    edges = list(edge_map.items())

    over_lo = over_hi = None
    if over is not None:
        over_lo, over_hi = ctx.scene.bounds(over)

    def _sample_forces(pos_v: list[float]) -> list[float]:
        fx, fy, fz = 0.0, 0.0, 0.0
        for field in extra.get("force_fields", []):
            kind = field.get("kind")
            fp = field.get("position", [0.0, 0.0, 0.0])
            rad = field.get("radius")
            dx = pos_v[0] - float(fp[0])
            dy = pos_v[1] - float(fp[1])
            dz = pos_v[2] - float(fp[2])
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if rad is not None and dist > float(rad):
                continue
            falloff = 1.0 if rad is None or float(rad) <= 1e-6 else max(0.0, 1.0 - dist / float(rad))
            strength = float(field.get("strength", 0.0))
            if kind == "wind":
                d = field.get("direction", [1.0, 0.0, 0.0])
                fx += float(d[0]) * strength * falloff
                fy += float(d[1]) * strength * falloff
                fz += float(d[2]) * strength * falloff
            elif kind == "gravity_well":
                sgn = -1.0 if field.get("attract", True) else 1.0
                if dist > 1e-4:
                    inv = sgn * strength * falloff / max(dist, 0.25)
                    fx += (dx / dist) * inv
                    fy += (dy / dist) * inv
                    fz += (dz / dist) * inv
        return [fx, fy, fz]

    has_forces = bool(extra.get("force_fields"))
    step_dt = 0.008
    step_drop = g * step_dt
    for _ in range(iters):
        for i in range(len(pos)):
            if i not in pinned:
                pos[i][2] -= step_drop
                if has_forces:
                    acc = _sample_forces(pos[i])
                    pos[i][0] += acc[0] * step_dt
                    pos[i][1] += acc[1] * step_dt
                    pos[i][2] += acc[2] * step_dt

        # PBD distance constraint projection.
        for (a, b), rest in edges:
            pa, pb = pos[a], pos[b]
            dx, dy, dz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist <= 1e-9:
                continue
            corr = ((dist - rest) / dist) * stiff
            a_pin, b_pin = a in pinned, b in pinned
            if a_pin and b_pin:
                continue
            if a_pin:
                pb[0] -= dx * corr
                pb[1] -= dy * corr
                pb[2] -= dz * corr
            elif b_pin:
                pa[0] += dx * corr
                pa[1] += dy * corr
                pa[2] += dz * corr
            else:
                half = corr * 0.5
                pa[0] += dx * half
                pa[1] += dy * half
                pa[2] += dz * half
                pb[0] -= dx * half
                pb[1] -= dy * half
                pb[2] -= dz * half

        # Collider projection against `over` via batch BVH raycast + closest point.
        if over is not None and over_lo is not None and over_hi is not None:
            hits = ctx.scene.raycast_surface_points(over, [(p[0], p[1]) for p in pos])
            for i, hit in enumerate(hits):
                if i in pinned:
                    continue
                if hit is not None:
                    hz, _ = hit
                    if pos[i][2] < hz + clr:
                        # Only push up onto surface if above bottom half of collider.
                        if pos[i][2] >= over_lo[2] - 0.5:
                            pos[i][2] = hz + clr
                elif (
                    over_lo[0] <= pos[i][0] <= over_hi[0]
                    and over_lo[1] <= pos[i][1] <= over_hi[1]
                    and over_lo[2] <= pos[i][2] <= over_hi[2]
                ):
                    cp = json.loads(ctx.scene.closest_point_on_target(over, pos[i]))
                    pt, n = cp["point"], cp["normal"]
                    pos[i] = [pt[0] + n[0] * clr, pt[1] + n[1] * clr, pt[2] + n[2] * clr]

        for i in range(len(pos)):
            if i not in pinned and pos[i][2] < gz + clr * 0.5:
                pos[i][2] = gz + clr * 0.5

    ctx.scene.set_mesh(
        pname,
        pos,
        faces,
        mesh["uvs"] or None,
        mesh["vertex_colors"] or None,
        mesh["vertex_ao"] or None,
        mesh["edge_wear"] or None,
        face_materials=mesh.get("face_materials") or None,
    )
    return {
        "type": "cloth_drape",
        "target": pname,
        "over": over,
        "pinned_vertices": len(pinned),
        "iterations": iters,
    }
