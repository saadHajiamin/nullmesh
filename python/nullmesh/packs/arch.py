"""Architecture pack: watertight walls, openings, staircases, city blocks, and roads."""

from __future__ import annotations

import math
import random

from .._nullmesh import Scene
from ..registry import command


def _require_pos(**values):
    for k, v in values.items():
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0):
            raise ValueError(f"{k} must be positive, got {v!r}")


def _vec3(value, label: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-number tuple/list, got {value!r}")
    return (float(value[0]), float(value[1]), float(value[2]))


def _vec2(value, label: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must be a 2-number tuple/list, got {value!r}")
    return (float(value[0]), float(value[1]))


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
    if sill < 0:
        raise ValueError(f"sill cannot be negative, got {sill!r}")
    ox, oz = _vec2(pos, "pos")
    lo, hi = ctx.scene.bounds(target)
    sx, sy, sz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    cx, cy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
    cz = lo[2] + float(sill) + float(height) * 0.5 + oz
    if float(sill) + float(height) >= sz:
        raise ValueError(f"window height ({sill + height}) exceeds wall height ({sz:.3f})")

    pad = max(sx, sy) * 0.02 + 0.05
    if sx >= sy:
        # Wall runs along X, thickness along Y.
        cutter = _box_at(float(width), sy + 2 * pad, float(height), cx + ox, cy, cz)
    else:
        # Wall runs along Y, thickness along X.
        cutter = _box_at(sx + 2 * pad, float(width), float(height), cx, cy + ox, cz)

    before, after = ctx.scene.boolean("cut", target, cutter)

    if frame:
        ft = min(0.06, float(width) * 0.12, float(height) * 0.12)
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
        base_name = f"{target}_window_frame"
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
def cut_doorway(ctx, target, pos=(0, 0), width=0.9, height=2.1):
    """Cut a floor-anchored through-opening doorway in `target`."""
    _require_pos(width=width, height=height)
    ox, oz = _vec2(pos, "pos")
    lo, hi = ctx.scene.bounds(target)
    sx, sy, sz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    cx, cy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
    if float(height) >= sz:
        raise ValueError(f"doorway height ({height}) must be less than wall height ({sz:.3f})")
    cut_pad_z = max(sz * 0.02, 0.05)
    cut_h = float(height) + cut_pad_z
    cz = lo[2] + oz + float(height) * 0.5 - cut_pad_z * 0.5
    pad = max(sx, sy) * 0.02 + 0.05
    if sx >= sy:
        cutter = _box_at(float(width), sy + 2 * pad, cut_h, cx + ox, cy, cz)
    else:
        cutter = _box_at(sx + 2 * pad, float(width), cut_h, cx, cy + ox, cz)
    before, after = ctx.scene.boolean("cut", target, cutter)
    return {
        "type": "cut_doorway",
        "target": target,
        "volume_before": float(f"{before:.9g}"),
        "volume_after": float(f"{after:.9g}"),
    }


@command("shape")
def add_staircase(ctx, steps=10, width=1.2, rise=0.18, run=0.28, pos=(0, 0, 0), name=None):
    """Add a single watertight manifold stepped staircase anchored at `pos`."""
    if not isinstance(steps, int) or isinstance(steps, bool) or not (1 <= steps <= 200):
        raise ValueError(f"steps must be an integer between 1 and 200, got {steps!r}")
    _require_pos(width=width, rise=rise, run=run)
    px, py, pz = _vec3(pos, "pos")

    total_run = steps * float(run)
    total_rise = steps * float(rise)
    # CCW 2D profile in X (run) and Y (rise).
    outline: list[tuple[float, float]] = [(0.0, 0.0), (total_run, 0.0), (total_run, total_rise)]
    for i in range(steps - 1, 0, -1):
        outline.append((i * float(run), (i + 1) * float(rise)))
        outline.append((i * float(run), i * float(rise)))
    outline.append((0.0, float(rise)))

    stairs = Scene()
    stairs.add_prism([outline], float(width))
    # Rotate +90 about X so profile Y becomes Z-up and extrusion Z maps along Y.
    stairs.rotate(90.0, 0.0, 0.0, "all")
    lo, hi = stairs.bounds("all")
    stairs.translate(px - lo[0], py - (lo[1] + hi[1]) * 0.5, pz - lo[2], "all")
    ctx.scene.add_part(stairs, name, "staircase")


@command("shape")
def add_city_block(
    ctx,
    width=20.0,
    depth=20.0,
    buildings=8,
    max_height=18.0,
    min_height=4.0,
    seed=42,
    name="city_block",
):
    """Add a deterministic multi-building city block seated on a watertight plinth."""
    _require_pos(width=width, depth=depth, max_height=max_height, min_height=min_height)
    if float(min_height) > float(max_height):
        raise ValueError(f"min_height ({min_height}) cannot exceed max_height ({max_height})")
    if not isinstance(buildings, int) or isinstance(buildings, bool) or not (1 <= buildings <= 64):
        raise ValueError(f"buildings must be an integer between 1 and 64, got {buildings!r}")

    w, d = float(width), float(depth)
    plinth_h = max(0.25, min(w, d) * 0.02)
    parts: list[Scene] = [_box_at(w, d, plinth_h, 0.0, 0.0, plinth_h * 0.5)]
    labels = ["plinth"]

    rng = random.Random(int(seed))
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

    ctx.scene.add_group(parts, name, labels, "city_block")
    # Distinct architectural concrete tones without clobbering callers' materials.
    ctx.scene.apply_material(f"{name}.plinth", "anodized_dark", [0.22, 0.23, 0.25], 0.85, 0.05)
    for idx in range(1, buildings + 1):
        shade = 0.42 + 0.30 * rng.random()
        ctx.scene.apply_material(
            f"{name}.bldg_{idx}",
            "matte_clay",
            [shade * 0.96, shade * 0.98, shade * 1.03],
            0.78,
            0.05,
        )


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
):
    """Add a watertight road slab with raised side curbs."""
    _require_pos(length=length, width=width, thickness=thickness)
    if curb_height < 0:
        raise ValueError(f"curb_height cannot be negative, got {curb_height!r}")
    px, py, pz = _vec3(pos, "pos")

    hw = float(width) * 0.5
    curb_w = min(0.35, float(width) * 0.08)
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
    road.add_prism([profile], float(length))
    # Rotate +X about X so height is +Z, then rotate +90 about Z so road length runs along +X.
    road.rotate(90.0, 0.0, 0.0, "all")
    road.rotate(0.0, 0.0, 90.0 + float(angle_deg), "all")
    lo, hi = road.bounds("all")
    road.translate(
        px - (lo[0] + hi[0]) * 0.5,
        py - (lo[1] + hi[1]) * 0.5,
        pz - lo[2],
        "all",
    )
    road.apply_material("all", "anodized_dark", [0.16, 0.17, 0.19], 0.88, 0.02)
    ctx.scene.add_part(road, name, "road")
