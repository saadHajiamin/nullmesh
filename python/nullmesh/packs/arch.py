"""Architecture pack: watertight walls, openings, staircases, city blocks, and roads."""

from __future__ import annotations

import math
import random

from .._nullmesh import Scene
from ..registry import METERS, command


def _m_scale(ctx) -> float:
    return 1.0 / METERS[ctx.units]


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


def _check_name_free(scene: Scene, name: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    if len(scene) > 0:
        existing = set(scene.names("all"))
        if any(n == name or n.startswith(f"{name}.") for n in existing):
            raise ValueError(f"name '{name}' is already used")


def _require_pos(**values):
    for k, v in values.items():
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0):
            raise ValueError(f"{k} must be a positive finite number, got {v!r}")


def _vec3(value, label: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-number tuple/list, got {value!r}")
    out = []
    for i, c in enumerate(value):
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c):
            raise ValueError(f"{label}[{i}] must be a finite number, got {c!r}")
        out.append(float(c))
    return (out[0], out[1], out[2])


def _vec2(value, label: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must be a 2-number tuple/list, got {value!r}")
    out = []
    for i, c in enumerate(value):
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c):
            raise ValueError(f"{label}[{i}] must be a finite number, got {c!r}")
        out.append(float(c))
    return (out[0], out[1])


def _box_at(w: float, d: float, h: float, cx: float, cy: float, cz: float) -> Scene:
    s = Scene()
    s.add_box(w, d, h)
    s.translate(cx, cy, cz, "all")
    return s


@command("shape")
def add_wall(ctx, width=4.0, height=3.0, thickness=0.2, pos=(0, 0, 0), angle_deg=0.0, name=None):
    """Add a watertight wall anchored with its bottom face at `pos[2]`."""
    _require_pos(width=width, height=height, thickness=thickness)
    px, py, pz = _vec3(pos, "pos")
    wall = Scene()
    wall.add_box(float(width), float(thickness), float(height))
    if angle_deg:
        wall.rotate(0.0, 0.0, float(angle_deg), "all")
    wall.translate(px, py, pz + float(height) * 0.5, "all")
    ctx.scene.add_part(wall, name, "wall")


@command("modifier")
def cut_window(ctx, target, pos=(0, 0), width=1.2, height=1.2, sill=0.9, frame=False):
    """Cut a clean through-opening window in `target`, optionally adding a fitted surround frame."""
    _require_pos(width=width, height=height)
    if isinstance(sill, bool) or not isinstance(sill, (int, float)) or not math.isfinite(sill) or sill < 0:
        raise ValueError(f"sill must be a non-negative finite number, got {sill!r}")
    ox, oz = _vec2(pos, "pos")
    s = _m_scale(ctx)
    lo, hi = ctx.scene.bounds(target)
    sx, sy, sz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    cx, cy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
    win_bot = float(sill) + oz
    win_top = win_bot + float(height)
    if win_bot < 0.0:
        raise ValueError(f"window bottom ({win_bot:.3f}) falls below wall base")
    if win_top >= sz:
        raise ValueError(f"window top ({win_top:.3f}) exceeds wall height ({sz:.3f})")
    cz = lo[2] + win_bot + float(height) * 0.5

    pad = max(sx, sy) * 0.02 + 0.05 * s
    if sx >= sy:
        # Wall runs along X, thickness along Y.
        cutter = _box_at(float(width), sy + 2 * pad, float(height), cx + ox, cy, cz)
    else:
        # Wall runs along Y, thickness along X.
        cutter = _box_at(sx + 2 * pad, float(width), float(height), cx, cy + ox, cz)

    before, after = ctx.scene.boolean("cut", target, cutter)

    if frame:
        ft = min(0.06 * s, float(width) * 0.12, float(height) * 0.12)
        inner_w = float(width) - 2.0 * ft
        if sx >= sy:
            depth = sy
            bars = [
                _box_at(ft, depth, float(height), cx + ox - float(width) * 0.5 + ft * 0.5, cy, cz),
                _box_at(ft, depth, float(height), cx + ox + float(width) * 0.5 - ft * 0.5, cy, cz),
                _box_at(inner_w, depth, ft, cx + ox, cy, cz - float(height) * 0.5 + ft * 0.5),
                _box_at(inner_w, depth, ft, cx + ox, cy, cz + float(height) * 0.5 - ft * 0.5),
            ]
        else:
            depth = sx
            bars = [
                _box_at(depth, ft, float(height), cx, cy + ox - float(width) * 0.5 + ft * 0.5, cz),
                _box_at(depth, ft, float(height), cx, cy + ox + float(width) * 0.5 - ft * 0.5, cz),
                _box_at(depth, inner_w, ft, cx, cy + ox, cz - float(height) * 0.5 + ft * 0.5),
                _box_at(depth, inner_w, ft, cx, cy + ox, cz + float(height) * 0.5 - ft * 0.5),
            ]
        existing = set(ctx.scene.names("all")) if len(ctx.scene) else set()
        safe_target = str(target).replace(".", "_")
        base_name = f"{safe_target}_window_frame"
        frame_name = base_name
        idx = 2
        while any(n == frame_name or n.startswith(f"{frame_name}.") for n in existing):
            frame_name = f"{base_name}_{idx}"
            idx += 1
        # Keep frame bars non-overlapping and flush inside opening as a crisp named group.
        named = Scene()
        named.add_group([bars[0], bars[1], bars[2], bars[3]], frame_name, ["jamb_l", "jamb_r", "sill", "lintel"])
        named.apply_material("all", "anodized_dark")
        ctx.scene.absorb(named)

    return {
        "type": "cut_window",
        "target": target,
        "volume_before": float(f"{before:.9g}"),
        "volume_after": float(f"{after:.9g}"),
        "frame": bool(frame),
    }


@command("modifier")
def cut_doorway(
    ctx,
    target,
    pos=(0, 0),
    width=0.9,
    height=2.1,
    frame=False,
    door=False,
    door_angle_deg=0.0,
):
    """Cut a floor-anchored through-opening doorway in `target`, optionally adding frame and hinged door."""
    _require_pos(width=width, height=height)
    if not isinstance(frame, bool):
        raise ValueError(f"frame must be a bool, got {frame!r}")
    if not isinstance(door, bool):
        raise ValueError(f"door must be a bool, got {door!r}")
    if isinstance(door_angle_deg, bool) or not isinstance(door_angle_deg, (int, float)) or not math.isfinite(door_angle_deg):
        raise ValueError(f"door_angle_deg must be a finite number, got {door_angle_deg!r}")
    ox, oz = _vec2(pos, "pos")
    s = _m_scale(ctx)
    lo, hi = ctx.scene.bounds(target)
    sx, sy, sz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    cx, cy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
    if oz < 0.0:
        raise ValueError(f"doorway vertical offset oz ({oz}) cannot be negative")
    if oz + float(height) >= sz:
        raise ValueError(f"doorway top ({oz + float(height):.3f}) must be less than wall height ({sz:.3f})")
    cut_pad_z = max(sz * 0.02, 0.05 * s)
    cut_h = float(height) + cut_pad_z
    cz = lo[2] + oz + float(height) * 0.5 - cut_pad_z * 0.5
    pad = max(sx, sy) * 0.02 + 0.05 * s
    along_x = sx >= sy
    if along_x:
        cutter = _box_at(float(width), sy + 2 * pad, cut_h, cx + ox, cy, cz)
    else:
        cutter = _box_at(sx + 2 * pad, float(width), cut_h, cx, cy + ox, cz)
    before, after = ctx.scene.boolean("cut", target, cutter)

    def unique_group_name(base: str) -> str:
        existing = set(ctx.scene.names("all")) if len(ctx.scene) else set()
        cand = base
        idx = 2
        while any(n == cand or n.startswith(f"{cand}.") for n in existing):
            cand = f"{base}_{idx}"
            idx += 1
        return cand

    ft = min(0.06 * s, float(width) * 0.12, float(height) * 0.08)
    z0 = lo[2] + oz
    safe_target = str(target).replace(".", "_")
    if frame:
        inner_w = float(width) - 2.0 * ft
        if along_x:
            depth = sy
            bars = [
                _box_at(ft, depth, float(height), cx + ox - float(width) * 0.5 + ft * 0.5, cy, z0 + float(height) * 0.5),
                _box_at(ft, depth, float(height), cx + ox + float(width) * 0.5 - ft * 0.5, cy, z0 + float(height) * 0.5),
                _box_at(inner_w, depth, ft, cx + ox, cy, z0 + float(height) - ft * 0.5),
            ]
        else:
            depth = sx
            bars = [
                _box_at(depth, ft, float(height), cx, cy + ox - float(width) * 0.5 + ft * 0.5, z0 + float(height) * 0.5),
                _box_at(depth, ft, float(height), cx, cy + ox + float(width) * 0.5 - ft * 0.5, z0 + float(height) * 0.5),
                _box_at(depth, inner_w, ft, cx, cy + ox, z0 + float(height) - ft * 0.5),
            ]
        fname = unique_group_name(f"{safe_target}_door_frame")
        fg = Scene()
        fg.add_group(bars, fname, ["jamb_l", "jamb_r", "lintel"])
        fg.apply_material("all", "anodized_dark")
        ctx.scene.absorb(fg)

    if door:
        gap = 0.008 * s
        dw = float(width) - (2.0 * ft if frame else 0.0) - 2.0 * gap
        dh = float(height) - (ft if frame else 0.0) - gap
        dt = min(0.05 * s, (sy if along_x else sx) * 0.4)
        theta = float(door_angle_deg)
        wall_half = (sy if along_x else sx) * 0.5
        panel = Scene()
        if along_x:
            panel.add_box(dw, dt, dh)
            hinge_x = cx + ox - float(width) * 0.5 + (ft if frame else 0.0) + gap
            if theta > 0.0:
                hinge_y = cy + wall_half
                panel.translate(dw * 0.5, -dt * 0.5, dh * 0.5, "all")
            elif theta < 0.0:
                hinge_y = cy - wall_half
                panel.translate(dw * 0.5, dt * 0.5, dh * 0.5, "all")
            else:
                hinge_y = cy
                panel.translate(dw * 0.5, 0.0, dh * 0.5, "all")
        else:
            panel.add_box(dt, dw, dh)
            hinge_y = cy + ox - float(width) * 0.5 + (ft if frame else 0.0) + gap
            if theta > 0.0:
                hinge_x = cx - wall_half
                panel.translate(dt * 0.5, dw * 0.5, dh * 0.5, "all")
            elif theta < 0.0:
                hinge_x = cx + wall_half
                panel.translate(-dt * 0.5, dw * 0.5, dh * 0.5, "all")
            else:
                hinge_x = cx
                panel.translate(0.0, dw * 0.5, dh * 0.5, "all")
        if theta:
            # Rotate panel around hinge origin (0,0,0) before moving to doorway swing-side corner hinge.
            lo_p, hi_p = panel.bounds("all")
            pc = [(lo_p[i] + hi_p[i]) * 0.5 for i in range(3)]
            rad = math.radians(theta)
            nx = pc[0] * math.cos(rad) - pc[1] * math.sin(rad)
            ny = pc[0] * math.sin(rad) + pc[1] * math.cos(rad)
            panel.rotate(0.0, 0.0, theta, "all")
            panel.translate(nx - pc[0], ny - pc[1], 0.0, "all")
        panel.translate(hinge_x, hinge_y, z0, "all")
        panel.apply_material("all", "matte_clay", [0.42, 0.28, 0.16], 0.65, 0.02)
        dname = unique_group_name(f"{safe_target}_door")
        ctx.scene.add_part(panel, dname, "door")

    out = {
        "type": "cut_doorway",
        "target": target,
        "volume_before": float(f"{before:.9g}"),
        "volume_after": float(f"{after:.9g}"),
    }
    if frame or door:
        out["frame"] = frame
        out["door"] = door
        out["door_angle_deg"] = float(door_angle_deg)
    return out


@command("shape")
def add_staircase(
    ctx,
    steps=10,
    width=1.2,
    rise=0.18,
    run=0.28,
    pos=(0, 0, 0),
    name=None,
    style="straight",
    radius=1.2,
    total_angle_deg=360.0,
    center_pole=True,
):
    """Add a watertight straight or spiral parametric staircase anchored at `pos`."""
    if not isinstance(steps, int) or isinstance(steps, bool) or not (1 <= steps <= 200):
        raise ValueError(f"steps must be an integer between 1 and 200, got {steps!r}")
    _require_pos(width=width, rise=rise, run=run)
    if style not in ("straight", "spiral"):
        raise ValueError(f"style must be 'straight' or 'spiral', got {style!r}")
    px, py, pz = _vec3(pos, "pos")

    if style == "straight":
        total_run = steps * float(run)
        total_rise = steps * float(rise)
        outline: list[tuple[float, float]] = [(0.0, 0.0), (total_run, 0.0), (total_run, total_rise)]
        for i in range(steps - 1, 0, -1):
            outline.append((i * float(run), (i + 1) * float(rise)))
            outline.append((i * float(run), i * float(rise)))
        outline.append((0.0, float(rise)))

        stairs = Scene()
        stairs.add_prism([outline], float(width))
        stairs.rotate(90.0, 0.0, 0.0, "all")
        lo, hi = stairs.bounds("all")
        stairs.translate(px - lo[0], py - (lo[1] + hi[1]) * 0.5, pz - lo[2], "all")
        ctx.scene.add_part(stairs, name, "staircase")
        return

    _require_pos(radius=radius)
    if isinstance(total_angle_deg, bool) or not isinstance(total_angle_deg, (int, float)) or not math.isfinite(total_angle_deg) or total_angle_deg == 0:
        raise ValueError(f"total_angle_deg must be a non-zero finite number, got {total_angle_deg!r}")
    s = _m_scale(ctx)
    pole_r = min(0.14 * s, float(radius) * 0.16)
    inner_r = pole_r * 1.02 if center_pole else float(radius) * 0.18
    outer_r = float(radius)
    tread_t = min(float(rise) * 0.55, 0.08 * s)
    step_ang = math.radians(float(total_angle_deg)) / steps
    parts: list[Scene] = []
    labels: list[str] = []

    if center_pole:
        pole_h = steps * float(rise) + 1.0 * s
        pole = Scene()
        pole.add_cylinder(pole_r, pole_h, 24)
        pole.translate(px, py, pz + pole_h * 0.5, "all")
        parts.append(pole)
        labels.append("pole")

    for k in range(steps):
        a0 = k * step_ang
        a1 = (k + 1) * step_ang
        # Extend wedge slightly backward so angular span looks continuous without gaps.
        arcs = 4
        lo_a, hi_a = (a0, a1) if a1 >= a0 else (a1, a0)
        pad_a = min(abs(step_ang) * 0.08, 0.04)
        pts = []
        for s_i in range(arcs + 1):
            a = lo_a - pad_a + (hi_a - lo_a + 2 * pad_a) * s_i / arcs
            pts.append((outer_r * math.cos(a), outer_r * math.sin(a)))
        for s_i in range(arcs, -1, -1):
            a = lo_a - pad_a + (hi_a - lo_a + 2 * pad_a) * s_i / arcs
            pts.append((inner_r * math.cos(a), inner_r * math.sin(a)))
        tread = Scene()
        tread.add_prism([pts], tread_t)
        tread.translate(px, py, pz + (k + 1) * float(rise) - tread_t * 0.5, "all")
        parts.append(tread)
        labels.append(f"tread_{k + 1}")

    ctx.scene.add_group(parts, name, labels, "staircase")


@command("shape")
def add_city_block(
    ctx,
    width=20.0,
    depth=20.0,
    buildings=8,
    max_height=18.0,
    min_height=4.0,
    seed=42,
    name=None,
):
    """Add a deterministic multi-building city block seated on a watertight plinth."""
    _require_pos(width=width, depth=depth, max_height=max_height, min_height=min_height)
    if float(min_height) > float(max_height):
        raise ValueError(f"min_height ({min_height}) cannot exceed max_height ({max_height})")
    if not isinstance(buildings, int) or isinstance(buildings, bool) or not (1 <= buildings <= 64):
        raise ValueError(f"buildings must be an integer between 1 and 64, got {buildings!r}")
    sd = _req_seed(seed)
    if name is None:
        actual_name = _unique_name(ctx.scene, "city_block")
    else:
        _check_name_free(ctx.scene, name)
        actual_name = name

    s = _m_scale(ctx)
    w, d = float(width), float(depth)
    plinth_h = max(0.25 * s, min(w, d) * 0.02)
    parts: list[Scene] = [_box_at(w, d, plinth_h, 0.0, 0.0, plinth_h * 0.5)]
    labels = ["plinth"]

    rng = random.Random(sd)
    cols = max(1, math.ceil(math.sqrt(buildings * w / d)))
    rows = max(1, math.ceil(buildings / cols))
    while cols * rows < buildings:
        cols += 1

    cell_w = w / cols
    cell_d = d / rows
    slots = [(c, r) for r in range(rows) for c in range(cols)]
    rng.shuffle(slots)

    for idx, (c, r) in enumerate(slots[:buildings], 1):
        cx = -w * 0.5 + (c + 0.5) * cell_w
        cy = -d * 0.5 + (r + 0.5) * cell_d
        bw = cell_w * rng.uniform(0.56, 0.78)
        bd = cell_d * rng.uniform(0.56, 0.78)
        bh = rng.uniform(float(min_height), float(max_height))
        b = _box_at(bw, bd, bh, cx, cy, plinth_h + bh * 0.5)
        if bh > (float(min_height) + float(max_height)) * 0.55 and rng.random() > 0.35:
            cap_h = bh * rng.uniform(0.10, 0.22)
            cap = _box_at(bw * 0.65, bd * 0.65, cap_h, cx, cy, plinth_h + bh + cap_h * 0.5)
            b.boolean("union", "all", cap)
        parts.append(b)
        labels.append(f"bldg_{idx}")

    ctx.scene.add_group(parts, actual_name, labels, "city_block")
    ctx.scene.apply_material(f"{actual_name}.plinth", "anodized_dark", [0.22, 0.23, 0.25], 0.85, 0.05)
    for idx in range(1, buildings + 1):
        shade = 0.42 + 0.30 * rng.random()
        ctx.scene.apply_material(
            f"{actual_name}.bldg_{idx}",
            "matte_clay",
            [shade * 0.96, shade * 0.98, shade * 1.03],
            0.78,
            0.05,
        )


def _sweep_profile_arc(profile_yz: list[tuple[float, float]], length: float, curve_angle_deg: float, segments: int = 24):
    """Sweep a closed CCW `(across, z)` cross-section along an arc of length `length` and angle `curve_angle_deg`."""
    ang_tot = math.radians(curve_angle_deg)
    radius = length / abs(ang_tot)
    sign = 1.0 if ang_tot > 0 else -1.0
    n_p = len(profile_yz)
    positions = []
    for i in range(segments + 1):
        t = i / segments
        theta = t * ang_tot
        # Arc center at (0, sign * radius); sweep starting along +X at (0,0).
        cx = radius * math.sin(abs(theta))
        cy = sign * radius * (1.0 - math.cos(abs(theta)))
        nx = -sign * math.sin(abs(theta))
        ny = math.cos(abs(theta))
        for across, z in profile_yz:
            positions.append([cx + across * nx, cy + across * ny, z])

    faces = []
    for i in range(segments):
        r0 = i * n_p
        r1 = (i + 1) * n_p
        for j in range(n_p):
            nj = (j + 1) % n_p
            a, b, c, d = r0 + j, r1 + j, r1 + nj, r0 + nj
            # Outward CCW for CCW (across, z) profile swept along +X tangent.
            faces.append([a, c, b])
            faces.append([a, d, c])

    # Triangulate 2D (across, z) profile via ear clipping so concave profiles (e.g. curbed roads)
    # never produce overhanging centroid-fan caps.
    def _ear_clip_profile(poly: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
        m = len(poly)
        if m < 3:
            return []
        area2 = sum(
            poly[i][0] * poly[(i + 1) % m][1] - poly[(i + 1) % m][0] * poly[i][1]
            for i in range(m)
        )
        idxs = list(range(m)) if area2 >= 0.0 else list(reversed(range(m)))
        tris: list[tuple[int, int, int]] = []
        guard = m * m
        while len(idxs) > 3 and guard > 0:
            guard -= 1
            clipped = False
            k = len(idxs)
            for i in range(k):
                ia, ib, ic = idxs[(i - 1) % k], idxs[i], idxs[(i + 1) % k]
                ax, ay = poly[ia]
                bx, by = poly[ib]
                cx, cy = poly[ic]
                cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                if cross <= 1e-12:
                    continue
                inside = False
                for j in idxs:
                    if j in (ia, ib, ic):
                        continue
                    px, py = poly[j]
                    c1 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
                    c2 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
                    c3 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
                    if c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12:
                        inside = True
                        break
                if not inside:
                    tris.append((ia, ib, ic))
                    idxs.pop(i)
                    clipped = True
                    break
            if not clipped:
                break
        if len(idxs) == 3:
            tris.append((idxs[0], idxs[1], idxs[2]))
        if area2 < 0.0:
            tris = [(a, c, b) for (a, b, c) in tris]
        return tris

    cap_tris = _ear_clip_profile(profile_yz)
    for a, b, c in cap_tris:
        faces.append([a, c, b])
    last = segments * n_p
    for a, b, c in cap_tris:
        faces.append([last + a, last + b, last + c])
    return positions, faces


@command("shape")
def add_road(
    ctx,
    length=20.0,
    width=6.0,
    thickness=0.1,
    curb_height=0.15,
    pos=(0, 0, 0),
    angle_deg=0.0,
    name=None,
    curve_angle_deg=0.0,
    markings=False,
):
    """Add a watertight straight or curved road slab with raised side curbs and optional markings."""
    _require_pos(length=length, width=width, thickness=thickness)
    if isinstance(curb_height, bool) or not isinstance(curb_height, (int, float)) or not math.isfinite(curb_height) or curb_height < 0:
        raise ValueError(f"curb_height must be a non-negative finite number, got {curb_height!r}")
    if isinstance(curve_angle_deg, bool) or not isinstance(curve_angle_deg, (int, float)) or not math.isfinite(curve_angle_deg) or not (-180.0 <= curve_angle_deg <= 180.0):
        raise ValueError(f"curve_angle_deg must be in [-180, 180], got {curve_angle_deg!r}")
    if not isinstance(markings, bool):
        raise ValueError(f"markings must be a bool, got {markings!r}")
    px, py, pz = _vec3(pos, "pos")

    s = _m_scale(ctx)
    hw = float(width) * 0.5
    curb_w = min(0.35 * s, float(width) * 0.08)
    h_road = float(thickness)
    h_curb = h_road + float(curb_height)

    if curb_height > 0:
        profile = [
            (-hw, 0.0),
            (hw, 0.0),
            (hw, h_curb),
            (hw - curb_w, h_curb),
            (hw - curb_w, h_road),
            (-hw + curb_w, h_road),
            (-hw + curb_w, h_curb),
            (-hw, h_curb),
        ]
    else:
        profile = [(-hw, 0.0), (hw, 0.0), (hw, h_road), (-hw, h_road)]

    road = Scene()
    r_pre_cx = r_pre_cy = 0.0
    if abs(curve_angle_deg) > 1e-6:
        ang_rad = math.radians(float(curve_angle_deg))
        min_turn_r = hw * 1.15
        if float(length) / abs(ang_rad) < min_turn_r:
            raise ValueError(
                f"curve_angle_deg ({curve_angle_deg}) is too sharp for length={length} and width={width}"
            )
        r_pos, r_faces = _sweep_profile_arc(profile, float(length), float(curve_angle_deg), 28)
        road.add_mesh("road", r_pos, r_faces)
        pre_lo, pre_hi = road.bounds("all")
        r_pre_cx = (pre_lo[0] + pre_hi[0]) * 0.5
        r_pre_cy = (pre_lo[1] + pre_hi[1]) * 0.5
        if angle_deg:
            road.rotate(0.0, 0.0, float(angle_deg), "all")
    else:
        road.add_prism([profile], float(length))
        road.rotate(90.0, 0.0, 0.0, "all")
        road.rotate(0.0, 0.0, 90.0 + float(angle_deg), "all")

    lo, hi = road.bounds("all")
    dx = px - (lo[0] + hi[0]) * 0.5
    dy = py - (lo[1] + hi[1]) * 0.5
    dz = pz - lo[2]
    road.translate(dx, dy, dz, "all")
    road.apply_material("all", "anodized_dark", [0.16, 0.17, 0.19], 0.88, 0.02)

    if not markings:
        ctx.scene.add_part(road, name, "road")
        return

    parts = [road]
    labels = ["surface"]
    dash_count = max(2, int(float(length) // (3.0 * s)))
    dash_len = float(length) / (dash_count * 2.0)
    dash_w = min(0.18 * s, float(width) * 0.04)
    dash_h = 0.012 * s
    if abs(curve_angle_deg) > 1e-6:
        ang_tot = math.radians(float(curve_angle_deg))
        rad = float(length) / abs(ang_tot)
        sign = 1.0 if ang_tot > 0 else -1.0
        a_rad = math.radians(float(angle_deg))
        ca, sa = math.cos(a_rad), math.sin(a_rad)
        for i in range(dash_count):
            t = (i + 0.5) / dash_count
            th = t * ang_tot
            lx = rad * math.sin(abs(th)) - r_pre_cx
            ly = sign * rad * (1.0 - math.cos(abs(th))) - r_pre_cy
            # Rotate marking center around the road's pre-rotation bbox center (same pivot as road.rotate).
            wx = r_pre_cx + (lx * ca - ly * sa) + dx
            wy = r_pre_cy + (lx * sa + ly * ca) + dy
            m = Scene()
            m.add_box(dash_len, dash_w, dash_h)
            m.rotate(0.0, 0.0, math.degrees(th) + float(angle_deg), "all")
            m.translate(wx, wy, pz + h_road + dash_h * 0.5 + 0.001 * s, "all")
            m.apply_material("all", "ceramic_white", [0.92, 0.9, 0.78], 0.7, 0.0)
            parts.append(m)
            labels.append(f"mark_{i + 1}")
    else:
        a_rad = math.radians(float(angle_deg))
        ca, sa = math.cos(a_rad), math.sin(a_rad)
        for i in range(dash_count):
            u = -float(length) * 0.5 + (i + 0.5) * (float(length) / dash_count)
            m = Scene()
            m.add_box(dash_len, dash_w, dash_h)
            m.rotate(0.0, 0.0, float(angle_deg), "all")
            m.translate(px + u * ca, py + u * sa, pz + h_road + dash_h * 0.5 + 0.001 * s, "all")
            m.apply_material("all", "ceramic_white", [0.92, 0.9, 0.78], 0.7, 0.0)
            parts.append(m)
            labels.append(f"mark_{i + 1}")
    ctx.scene.add_group(parts, name, labels, "road")


# --- 6 new Phase 6 architecture commands ---

@command("shape")
def add_arch(
    ctx,
    width=3.0,
    height=4.0,
    thickness=0.5,
    style="classical",
    pier_width=0.6,
    spring_height=None,
    pos=(0, 0, 0),
    angle_deg=0.0,
    name=None,
):
    """Add a watertight classical (semicircular), gothic (pointed), or modern archway."""
    _require_pos(width=width, height=height, thickness=thickness, pier_width=pier_width)
    if style not in ("classical", "gothic", "modern"):
        raise ValueError(f"style must be 'classical', 'gothic', or 'modern', got {style!r}")
    w, h, t, pw = float(width), float(height), float(thickness), float(pier_width)
    if 2.0 * pw >= w * 0.9:
        raise ValueError(f"pier_width ({pw}) is too wide for arch width ({w})")
    px, py, pz = _vec3(pos, "pos")

    s = _m_scale(ctx)
    span = w - 2.0 * pw
    half_span = span * 0.5
    sh = max(0.2 * s, h - half_span - pw * 0.65) if spring_height is None else float(spring_height)
    if not (0.0 < sh < h * 0.92):
        raise ValueError(f"spring_height ({sh}) must be between 0 and {h * 0.92:.3f}")

    # Build arch wall via CSG cut of exact extruded opening profile (guaranteed watertight).
    outer = Scene()
    outer.add_box(w, t, h)
    outer.translate(0.0, 0.0, h * 0.5, "all")

    opening_pts: list[tuple[float, float]] = [(-half_span, -0.05 * s), (half_span, -0.05 * s), (half_span, sh)]
    if style == "classical":
        r = min(half_span, h - sh - pw * 0.15)
        for i in range(1, 20):
            a = math.pi * i / 20.0
            opening_pts.append((r * math.cos(a), sh + r * math.sin(a)))
    elif style == "gothic":
        apex_h = min(h - pw * 0.25, sh + half_span * 1.45)
        segs = 14
        # Pointed ogival arch: smooth symmetric circular-ish arcs rising to apex.
        for i in range(1, segs + 1):
            u = i / segs
            x = half_span * (1.0 - u)
            y = sh + (apex_h - sh) * math.sin(u * math.pi * 0.5) ** 0.85
            opening_pts.append((x, y))
        for i in range(segs - 1, 0, -1):
            u = i / segs
            x = -half_span * (1.0 - u)
            y = sh + (apex_h - sh) * math.sin(u * math.pi * 0.5) ** 0.85
            opening_pts.append((x, y))
    else:
        # Modern wide chamfered-haunch flat arch.
        head_y = min(h - pw * 0.3, sh + half_span * 0.48)
        chamf = min(half_span * 0.35, (head_y - sh) * 0.85)
        opening_pts.extend([(half_span - chamf, head_y), (-half_span + chamf, head_y)])

    opening_pts.append((-half_span, sh))
    cutter = Scene()
    cutter.add_prism([opening_pts], t + 0.2 * s)
    cutter.rotate(90.0, 0.0, 0.0, "all")
    c_lo, c_hi = cutter.bounds("all")
    cutter.translate(-(c_lo[0] + c_hi[0]) * 0.5, -(c_lo[1] + c_hi[1]) * 0.5, -0.05 * s - c_lo[2], "all")
    outer.boolean("cut", "all", cutter)
    if angle_deg:
        outer.rotate(0.0, 0.0, float(angle_deg), "all")
    lo, hi = outer.bounds("all")
    outer.translate(px - (lo[0] + hi[0]) * 0.5, py - (lo[1] + hi[1]) * 0.5, pz - lo[2], "all")
    outer.apply_material("all", "matte_clay", [0.76, 0.72, 0.65], 0.82, 0.02)
    ctx.scene.add_part(outer, name, "arch")


@command("shape")
def add_roof(
    ctx,
    width=6.0,
    depth=8.0,
    height=2.5,
    style="gable",
    overhang=None,
    thickness=0.2,
    pos=(0, 0, 0),
    angle_deg=0.0,
    name=None,
):
    """Add a watertight gable, hip, flat (with parapet), or domed roof structure."""
    _require_pos(width=width, depth=depth, height=height, thickness=thickness)
    if style not in ("gable", "hip", "flat", "dome"):
        raise ValueError(f"style must be 'gable', 'hip', 'flat', or 'dome', got {style!r}")
    s = _m_scale(ctx)
    if overhang is None:
        overhang_val = 0.35 * s
    else:
        if isinstance(overhang, bool) or not isinstance(overhang, (int, float)) or not math.isfinite(overhang) or overhang < 0:
            raise ValueError(f"overhang must be a non-negative finite number, got {overhang!r}")
        overhang_val = float(overhang)
    w = float(width) + 2.0 * overhang_val
    d = float(depth) + 2.0 * overhang_val
    h = float(height)
    t = float(thickness)
    px, py, pz = _vec3(pos, "pos")

    roof = Scene()
    if style == "gable":
        outline = [(-w * 0.5, 0.0), (w * 0.5, 0.0), (0.0, h)]
        roof.add_prism([outline], d)
        roof.rotate(90.0, 0.0, 0.0, "all")
    elif style == "hip":
        hw, hd = w * 0.5, d * 0.5
        if d >= w:
            ry = max(0.0, hd - hw)
            verts = [
                [-hw, -hd, 0.0], [hw, -hd, 0.0], [hw, hd, 0.0], [-hw, hd, 0.0],
                [0.0, -ry, h], [0.0, ry, h],
            ]
        else:
            rx = max(0.0, hw - hd)
            verts = [
                [-hw, -hd, 0.0], [hw, -hd, 0.0], [hw, hd, 0.0], [-hw, hd, 0.0],
                [-rx, 0.0, h], [rx, 0.0, h],
            ]
        if d >= w:
            faces = [
                [0, 2, 1], [0, 3, 2],  # bottom (-Z)
                [0, 1, 4],  # front hip
                [2, 3, 5],  # back hip
                [1, 2, 5], [1, 5, 4],  # right slope
                [3, 0, 4], [3, 4, 5],  # left slope
            ]
        else:
            faces = [
                [0, 2, 1], [0, 3, 2],
                [0, 1, 5], [0, 5, 4],
                [2, 3, 4], [2, 4, 5],
                [1, 2, 5],
                [3, 0, 4],
            ]
        if (d >= w and ry == 0.0) or (d < w and rx == 0.0):
            # Degenerate pyramid case: drop zero-area ridge quad cleanly.
            apex = [0.0, 0.0, h]
            verts = [[-hw, -hd, 0.0], [hw, -hd, 0.0], [hw, hd, 0.0], [-hw, hd, 0.0], apex]
            faces = [
                [0, 2, 1], [0, 3, 2],
                [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4],
            ]
        roof.add_mesh("roof", verts, faces)
    elif style == "flat":
        parapet_h = max(0.2 * s, min(h, 0.6 * s))
        pw = min(0.25 * s, min(w, d) * 0.08)
        roof.add_box(w, d, t + parapet_h)
        roof.translate(0.0, 0.0, (t + parapet_h) * 0.5, "all")
        recess = _box_at(w - 2.0 * pw, d - 2.0 * pw, parapet_h + 0.05 * s, 0.0, 0.0, t + (parapet_h + 0.05 * s) * 0.5)
        roof.boolean("cut", "all", recess)
    else:
        # Solid hemispherical dome seated on a low circular drum ring.
        r = min(w, d) * 0.5
        drum_h = min(h * 0.4, max(0.15 * s, h * 0.14))
        drum = Scene()
        drum.add_cylinder(r, drum_h, 40)
        drum.translate(0.0, 0.0, drum_h * 0.5, "all")
        dome_segs, rings = 32, 14
        d_pos = []
        for i in range(rings):
            phi = (math.pi * 0.5) * (i / rings)
            cp, sp = math.cos(phi), math.sin(phi)
            for j in range(dome_segs):
                th = math.tau * j / dome_segs
                d_pos.append([r * cp * math.cos(th), r * cp * math.sin(th), drum_h + (h - drum_h) * sp])
        apex_idx = len(d_pos)
        d_pos.append([0.0, 0.0, h])
        bot_idx = len(d_pos)
        d_pos.append([0.0, 0.0, max(0.0, drum_h - 0.01 * s)])
        d_faces = []
        for i in range(rings - 1):
            r0, r1 = i * dome_segs, (i + 1) * dome_segs
            for j in range(dome_segs):
                nj = (j + 1) % dome_segs
                d_faces.append([r0 + j, r0 + nj, r1 + nj])
                d_faces.append([r0 + j, r1 + nj, r1 + j])
        last_r = (rings - 1) * dome_segs
        for j in range(dome_segs):
            nj = (j + 1) % dome_segs
            d_faces.append([last_r + j, last_r + nj, apex_idx])
            d_faces.append([bot_idx, nj, j])
        cap = Scene()
        cap.add_mesh("dome", d_pos, d_faces)
        drum.boolean("union", "all", cap)
        roof = drum

    if angle_deg:
        roof.rotate(0.0, 0.0, float(angle_deg), "all")
    lo, hi = roof.bounds("all")
    roof.translate(px - (lo[0] + hi[0]) * 0.5, py - (lo[1] + hi[1]) * 0.5, pz - lo[2], "all")
    roof.apply_material("all", "anodized_dark", [0.36, 0.19, 0.15], 0.78, 0.05)
    ctx.scene.add_part(roof, name, "roof")


@command("shape")
def add_column(
    ctx,
    height=4.0,
    radius=0.3,
    style="fluted",
    flutes=16,
    base=True,
    capital=True,
    pos=(0, 0, 0),
    name=None,
):
    """Add a watertight fluted, cylindrical, or square structural column with optional base and capital."""
    _require_pos(height=height, radius=radius)
    if style not in ("fluted", "cylinder", "square"):
        raise ValueError(f"style must be 'fluted', 'cylinder', or 'square', got {style!r}")
    if not isinstance(flutes, int) or isinstance(flutes, bool) or not (6 <= flutes <= 48):
        raise ValueError(f"flutes must be an integer between 6 and 48, got {flutes!r}")
    if not isinstance(base, bool) or not isinstance(capital, bool):
        raise ValueError("base and capital must be bools")
    s = _m_scale(ctx)
    h, r = float(height), float(radius)
    px, py, pz = _vec3(pos, "pos")

    base_h = min(h * 0.12, r * 1.1) if base else 0.0
    cap_h = min(h * 0.12, r * 1.15) if capital else 0.0
    shaft_h = h - base_h - cap_h
    if shaft_h <= 0.05 * s:
        raise ValueError("column height is too small for base and capital")

    col = Scene()
    if style == "fluted":
        n_pts = flutes * 6
        flute_d = r * 0.09
        pts = []
        for i in range(n_pts):
            a = math.tau * i / n_pts
            groove = max(0.0, math.sin(a * flutes)) ** 1.6
            rad = r - flute_d * groove
            pts.append((rad * math.cos(a), rad * math.sin(a)))
        col.add_prism([pts], shaft_h)
    elif style == "cylinder":
        col.add_cylinder(r, shaft_h, 40)
    else:
        col.add_box(r * 1.8, r * 1.8, shaft_h)
    col.translate(0.0, 0.0, base_h + shaft_h * 0.5, "all")

    if base:
        plinth = _box_at(r * 2.55, r * 2.55, base_h * 0.65, 0.0, 0.0, base_h * 0.325)
        collar = Scene()
        collar.add_cylinder(r * 1.18, base_h * 0.45, 32)
        collar.translate(0.0, 0.0, base_h * 0.825, "all")
        plinth.boolean("union", "all", collar)
        col.boolean("union", "all", plinth)

    if capital:
        echinus = Scene()
        echinus.add_cone(r * 1.05, cap_h * 0.58, r * 1.38, 32)
        echinus.translate(0.0, 0.0, base_h + shaft_h + cap_h * 0.24, "all")
        abacus = _box_at(r * 2.75, r * 2.75, cap_h * 0.5, 0.0, 0.0, base_h + shaft_h + cap_h * 0.75)
        echinus.boolean("union", "all", abacus)
        col.boolean("union", "all", echinus)

    lo, hi = col.bounds("all")
    col.translate(px - (lo[0] + hi[0]) * 0.5, py - (lo[1] + hi[1]) * 0.5, pz - lo[2], "all")
    col.apply_material("all", "ceramic_white", [0.85, 0.83, 0.79], 0.72, 0.02)
    ctx.scene.add_part(col, name, "column")


@command("shape")
def add_balcony(
    ctx,
    width=3.5,
    depth=1.5,
    slab_thickness=0.2,
    rail_height=1.05,
    balusters=12,
    brackets=True,
    pos=(0, 0, 0),
    angle_deg=0.0,
    name=None,
):
    """Add a protruding balcony slab with support brackets, balusters, and top handrail."""
    _require_pos(width=width, depth=depth, slab_thickness=slab_thickness, rail_height=rail_height)
    if not isinstance(balusters, int) or isinstance(balusters, bool) or not (2 <= balusters <= 64):
        raise ValueError(f"balusters must be an integer between 2 and 64, got {balusters!r}")
    if not isinstance(brackets, bool):
        raise ValueError(f"brackets must be a bool, got {brackets!r}")
    s = _m_scale(ctx)
    w, d, st, rh = float(width), float(depth), float(slab_thickness), float(rail_height)
    px, py, pz = _vec3(pos, "pos")

    parts: list[Scene] = []
    labels: list[str] = []

    slab = _box_at(w, d, st, 0.0, d * 0.5, st * 0.5)
    parts.append(slab)
    labels.append("slab")

    post_w = 0.07 * s
    rail_h = 0.06 * s
    post_h = max(0.2 * s, rh - rail_h)
    rail_z = st + post_h + rail_h * 0.5
    front_y = d - post_w * 0.5

    # Corner posts + front/side handrails.
    for lbl, cx, cy in [
        ("post_fl", -w * 0.5 + post_w * 0.5, front_y),
        ("post_fr", w * 0.5 - post_w * 0.5, front_y),
    ]:
        parts.append(_box_at(post_w, post_w, post_h, cx, cy, st + post_h * 0.5))
        labels.append(lbl)

    parts.append(_box_at(w, post_w, rail_h, 0.0, front_y, rail_z))
    labels.append("rail_front")
    parts.append(_box_at(post_w, d - post_w, rail_h, -w * 0.5 + post_w * 0.5, (d - post_w) * 0.5, rail_z))
    labels.append("rail_left")
    parts.append(_box_at(post_w, d - post_w, rail_h, w * 0.5 - post_w * 0.5, (d - post_w) * 0.5, rail_z))
    labels.append("rail_right")

    bal_w = min(0.04 * s, (w - 2.0 * post_w) / (balusters * 2.0))
    span_x = w - 2.0 * post_w
    for i in range(balusters):
        bx = -span_x * 0.5 + (i + 0.5) * (span_x / balusters)
        parts.append(_box_at(bal_w, bal_w, post_h, bx, front_y, st + post_h * 0.5))
        labels.append(f"baluster_{i + 1}")

    if brackets:
        br_h = min(d * 0.6, 0.7 * s)
        br_t = 0.16 * s
        for lbl, bx in [("bracket_l", -w * 0.32), ("bracket_r", w * 0.32)]:
            br = Scene()
            br.add_prism([[(0.0, 0.0), (d * 0.8, br_h), (0.0, br_h)]], br_t)
            br.rotate(90.0, 0.0, 90.0, "all")
            lo_b, hi_b = br.bounds("all")
            br.translate(bx - (lo_b[0] + hi_b[0]) * 0.5, -lo_b[1], -hi_b[2], "all")
            parts.append(br)
            labels.append(lbl)

    grp = Scene()
    grp.add_group(parts, name, labels, "balcony")
    if angle_deg:
        grp.rotate(0.0, 0.0, float(angle_deg), "all")
    grp.translate(px, py, pz, "all")
    ctx.scene.absorb(grp)


@command("shape")
def add_room_shell(
    ctx,
    width=6.0,
    depth=5.0,
    height=3.0,
    wall_thickness=0.2,
    floor_thickness=0.2,
    ceiling=True,
    open_front=False,
    pos=(0, 0, 0),
    name=None,
):
    """Add an enclosed hollow room shell with non-overlapping floor, walls, and optional ceiling."""
    _require_pos(width=width, depth=depth, height=height, wall_thickness=wall_thickness, floor_thickness=floor_thickness)
    if not isinstance(ceiling, bool) or not isinstance(open_front, bool):
        raise ValueError("ceiling and open_front must be bools")
    w, d, h = float(width), float(depth), float(height)
    wt, ft = float(wall_thickness), float(floor_thickness)
    px, py, pz = _vec3(pos, "pos")

    parts = [_box_at(w + 2 * wt, d + 2 * wt, ft, 0.0, 0.0, ft * 0.5)]
    labels = ["floor"]

    wz = ft + h * 0.5
    parts.append(_box_at(w + 2 * wt, wt, h, 0.0, d * 0.5 + wt * 0.5, wz))
    labels.append("wall_back")
    parts.append(_box_at(wt, d, h, -w * 0.5 - wt * 0.5, 0.0, wz))
    labels.append("wall_left")
    parts.append(_box_at(wt, d, h, w * 0.5 + wt * 0.5, 0.0, wz))
    labels.append("wall_right")
    if not open_front:
        parts.append(_box_at(w + 2 * wt, wt, h, 0.0, -d * 0.5 - wt * 0.5, wz))
        labels.append("wall_front")
    if ceiling:
        parts.append(_box_at(w + 2 * wt, d + 2 * wt, ft, 0.0, 0.0, ft + h + ft * 0.5))
        labels.append("ceiling")

    grp = Scene()
    grp.add_group(parts, name, labels, "room_shell")
    grp.translate(px, py, pz, "all")
    ctx.scene.absorb(grp)


@command("shape")
def add_fence(
    ctx,
    length=8.0,
    height=1.2,
    style="picket",
    spacing=0.18,
    post_spacing=2.0,
    thickness=0.06,
    pos=(0, 0, 0),
    angle_deg=0.0,
    name=None,
):
    """Add a picket, chain-link, or concrete perimeter fence seated at `pos[2]`."""
    _require_pos(length=length, height=height, spacing=spacing, post_spacing=post_spacing, thickness=thickness)
    if style not in ("picket", "chain_link", "concrete"):
        raise ValueError(f"style must be 'picket', 'chain_link', or 'concrete', got {style!r}")
    s = _m_scale(ctx)
    ln, h, sp, psp, t = float(length), float(height), float(spacing), float(post_spacing), float(thickness)
    px, py, pz = _vec3(pos, "pos")

    n_bays = max(1, int(round(ln / psp)))
    bay_len = ln / n_bays
    parts: list[Scene] = []
    labels: list[str] = []

    if style == "picket":
        pw = max(t * 1.4, 0.08 * s)
        for i in range(n_bays + 1):
            x = -ln * 0.5 + i * bay_len
            parts.append(_box_at(pw, pw, h * 1.05, x, 0.0, h * 0.525))
            labels.append(f"post_{i + 1}")
        for r_idx, rz in enumerate((h * 0.28, h * 0.78), 1):
            for b in range(n_bays):
                bx = -ln * 0.5 + (b + 0.5) * bay_len
                parts.append(_box_at(bay_len - pw, t * 0.7, t * 1.1, bx, 0.0, rz))
                labels.append(f"rail_{r_idx}_{b + 1}")
        pick_w = min(sp * 0.55, 0.09 * s)
        pick_t = t * 0.45
        p_idx = 0
        for b in range(n_bays):
            x0 = -ln * 0.5 + b * bay_len + pw * 0.65
            x1 = -ln * 0.5 + (b + 1) * bay_len - pw * 0.65
            if x1 <= x0:
                continue
            count = max(1, int((x1 - x0) // sp))
            for k in range(count):
                p_idx += 1
                px_k = x0 + (k + 0.5) * ((x1 - x0) / count)
                pts = [(-pick_w * 0.5, 0.0), (pick_w * 0.5, 0.0), (pick_w * 0.5, h * 0.88), (0.0, h), (-pick_w * 0.5, h * 0.88)]
                pk = Scene()
                pk.add_prism([pts], pick_t)
                pk.rotate(90.0, 0.0, 0.0, "all")
                plo, phi = pk.bounds("all")
                pk.translate(
                    px_k - 0.5 * (plo[0] + phi[0]),
                    t * 0.6 - 0.5 * (plo[1] + phi[1]),
                    -plo[2],
                    "all",
                )
                parts.append(pk)
                labels.append(f"picket_{p_idx}")
    elif style == "chain_link":
        pr = max(t * 0.55, 0.035 * s)
        for i in range(n_bays + 1):
            x = -ln * 0.5 + i * bay_len
            post = Scene()
            post.add_cylinder(pr, h, 16)
            post.translate(x, 0.0, h * 0.5, "all")
            parts.append(post)
            labels.append(f"post_{i + 1}")
        for lbl, rz in [("top_rail", h - pr * 0.8), ("bot_rail", pr * 1.4)]:
            rail = Scene()
            rail.add_cylinder(pr * 0.55, ln, 16)
            rail.rotate(0.0, 90.0, 0.0, "all")
            rail.translate(0.0, 0.0, rz, "all")
            parts.append(rail)
            labels.append(lbl)
        # Diagonal wire diamond mesh inside each bay.
        wire_r = max(0.008 * s, pr * 0.16)
        w_idx = 0
        for b in range(n_bays):
            bx0 = -ln * 0.5 + b * bay_len + pr * 1.2
            bx1 = -ln * 0.5 + (b + 1) * bay_len - pr * 1.2
            steps = max(2, min(8, int((bx1 - bx0) / max(sp * 2.0, 0.35 * s))))
            seg_w = (bx1 - bx0) / steps
            diag_h = max(h - 0.1 * s, h * 0.5)
            diag_len = math.hypot(seg_w, diag_h)
            diag_ang = math.degrees(math.atan2(seg_w, diag_h))
            for k in range(steps):
                cx = bx0 + (k + 0.5) * seg_w
                for sgn in (1.0, -1.0):
                    w_idx += 1
                    wire = Scene()
                    wire.add_cylinder(wire_r, diag_len, 8)
                    wire.rotate(0.0, sgn * diag_ang, 0.0, "all")
                    wire.translate(cx, 0.0, h * 0.5, "all")
                    parts.append(wire)
                    labels.append(f"wire_{w_idx}")
    else:
        pw = max(t * 3.0, 0.22 * s)
        for i in range(n_bays + 1):
            x = -ln * 0.5 + i * bay_len
            pier = _box_at(pw, pw, h * 1.06, x, 0.0, h * 0.53)
            cap = _box_at(pw * 1.15, pw * 1.15, 0.07 * s, x, 0.0, h * 1.06 + 0.035 * s)
            pier.boolean("union", "all", cap)
            parts.append(pier)
            labels.append(f"pier_{i + 1}")
        panel_t = max(t * 1.5, 0.1 * s)
        for b in range(n_bays):
            bx = -ln * 0.5 + (b + 0.5) * bay_len
            parts.append(_box_at(bay_len - pw, panel_t, h * 0.96, bx, 0.0, h * 0.48))
            labels.append(f"panel_{b + 1}")

    grp = Scene()
    grp.add_group(parts, name, labels, "fence")
    if angle_deg:
        grp.rotate(0.0, 0.0, float(angle_deg), "all")
    grp.translate(px, py, pz, "all")
    ctx.scene.absorb(grp)

