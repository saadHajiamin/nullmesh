"""Modeling pack: bevel, shell, booleans, linear/radial arrays, mirror, subdivision, decimation."""

from __future__ import annotations

import json
import math

from .._nullmesh import Scene
from ..registry import command
from ..selectors import axis_index, direction, place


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


def _vec3(value, label: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-number tuple/list, got {value!r}")
    return (_num(value[0], label), _num(value[1], label), _num(value[2], label))


def _rotate_vec_axis(v: tuple[float, float, float], axis: int, angle_rad: float) -> tuple[float, float, float]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    x, y, z = v
    if axis == 0:
        return (x, y * c - z * s, y * s + z * c)
    if axis == 1:
        return (x * c + z * s, y, -x * s + z * c)
    return (x * c - y * s, x * s + y * c, z)


def _run_boolean(ctx, op: str, target: str, tools, face, pos) -> dict:
    scene = ctx.scene
    bounds = scene.bounds(target)
    combined = Scene()
    anchor = None
    for tool in tools:
        if isinstance(tool, str):
            if set(scene.names(tool)) & set(scene.names(target)):
                raise ValueError(f"'{tool}' cannot be both target and tool")
            tool = scene.take(tool)
        offset, anchor = place(face, pos, bounds, tool.bounds("all"), sits_on=(op == "union"))
        if offset:
            tool.translate(*offset, "all")
        combined.absorb(tool)
    before, after = scene.boolean(op, target, combined)
    record = {
        "type": op,
        "target": target,
        "volume_before": float(f"{before:.9g}"),
        "volume_after": float(f"{after:.9g}"),
    }
    if anchor:
        record["anchor"] = anchor
    return record


@command("modifier")
def bevel_edges(ctx, target, width=0.01, segments=1, angle_deg=30.0):
    """Chamfer or round sharp edges on `target` above `angle_deg`."""
    w = _pos_num(width, "width")
    seg = _int_range(segments, "segments", 1, 16)
    ang = _num(angle_deg, "angle_deg")
    if not (1.0 <= ang <= 179.0):
        raise ValueError(f"angle_deg must be between 1 and 179, got {angle_deg!r}")
    return json.loads(ctx.scene.bevel_edges(target, w, seg, ang))


@command("modifier")
def shell_mesh(ctx, target, thickness=0.05, open=None):
    """Hollow out `target` with wall `thickness`, optionally opening named faces."""
    t = _pos_num(thickness, "thickness")
    if open is None:
        faces = []
    elif isinstance(open, str):
        faces = [open]
    elif isinstance(open, (list, tuple)):
        faces = list(open)
    else:
        raise ValueError(f"open must be a face name or list of face names, got {open!r}")
    ctx.scene.shell(target, t, [direction(face) for face in faces])
    return {"type": "shell_mesh", "target": target, "thickness": t, "open": faces}


@command("modifier", takes="tools")
def boolean_cut(ctx, target, tool, face=None, pos=None):
    """Subtract `tool` mesh from `target`."""
    return _run_boolean(ctx, "cut", target, [tool], face, pos)


@command("modifier", takes="tools")
def boolean_union(ctx, target, *tools, face=None, pos=None):
    """Fuse one or more `tools` into `target`, or merge parts of a group target."""
    if not tools and (face is not None or pos is not None or len(ctx.scene.names(target)) < 2):
        raise ValueError("boolean_union needs a tool, or a target made of several parts")
    return _run_boolean(ctx, "union", target, tools, face, pos)


@command("modifier", takes="tools")
def boolean_intersect(ctx, target, tool, face=None, pos=None):
    """Keep only the overlapping volume between `target` and `tool`."""
    return _run_boolean(ctx, "intersect", target, [tool], face, pos)


@command("modifier")
def array_linear(ctx, target, axis="x", count=3, spacing=None):
    """Repeat `target` `count` times along `axis` with center-to-center `spacing`."""
    idx = axis_index(axis)
    n = _int_range(count, "count", 1, 500)
    lo, hi = ctx.scene.bounds(target)
    span = hi[idx] - lo[idx]
    step = (span * 1.5 if span > 0 else 1.0) if spacing is None else _num(spacing, "spacing")
    if step == 0.0:
        raise ValueError("spacing must be non-zero")

    if n == 1:
        names = ctx.scene.names(target)
        return {"type": "array_linear", "target": target, "axis": axis, "count": 1, "spacing": step, "parts": names}

    base_names = ctx.scene.names(target)
    base_scene = ctx.scene.take(target)
    existing = set(ctx.scene.names("all")) if len(ctx.scene) else set()
    group_name = target
    if any(nm == group_name or nm.startswith(f"{group_name}.") for nm in existing):
        idx_g = 2
        while any(nm == f"{target}_{idx_g}" or nm.startswith(f"{target}_{idx_g}.") for nm in existing):
            idx_g += 1
        group_name = f"{target}_{idx_g}"

    part_scenes = []
    labels = []
    created = []
    multi = len(base_names) > 1
    for i in range(n):
        offset = [0.0, 0.0, 0.0]
        offset[idx] = step * i
        copy_scene = base_scene.copy()
        if offset[idx] != 0.0:
            copy_scene.translate(offset[0], offset[1], offset[2], "all")
        for old_name in base_names:
            sub = old_name.split(".", 1)[1] if (multi and "." in old_name) else old_name
            lbl = f"{sub}_{i + 1}" if multi else str(i + 1)
            part_scenes.append(copy_scene.take(old_name))
            labels.append(lbl)
            created.append(f"{group_name}.{lbl}")
    ctx.scene.add_group(part_scenes, group_name, labels, "array")
    return {
        "type": "array_linear",
        "target": target,
        "axis": axis,
        "count": n,
        "spacing": step,
        "parts": created,
    }


@command("modifier")
def array_radial(
    ctx,
    target,
    count=6,
    radius=None,
    axis="z",
    center=(0.0, 0.0, 0.0),
    start_angle_deg=0.0,
    arc_deg=360.0,
    rotate_items=True,
):
    """Repeat `target` radially around `center` about `axis`."""
    n = _int_range(count, "count", 2, 500)
    idx = axis_index(axis)
    cx, cy, cz = _vec3(center, "center")
    start_deg = _num(start_angle_deg, "start_angle_deg")
    arc = _num(arc_deg, "arc_deg")
    if arc == 0.0 or abs(arc) > 360.0:
        raise ValueError(f"arc_deg must be non-zero within [-360, 360], got {arc_deg!r}")
    if not isinstance(rotate_items, bool):
        raise ValueError(f"rotate_items must be a bool, got {rotate_items!r}")

    lo, hi = ctx.scene.bounds(target)
    t_center = ((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5)
    rel = (t_center[0] - cx, t_center[1] - cy, t_center[2] - cz)
    # Axes perpendicular to rotation axis.
    u_ax, v_ax = [i for i in range(3) if i != idx]
    if radius is not None:
        r = _num(radius, "radius")
        if r < 0.0:
            raise ValueError(f"radius cannot be negative, got {radius!r}")
        base_vec = [0.0, 0.0, 0.0]
        base_vec[u_ax] = r
        base_vec[idx] = rel[idx]
        base_rel = (base_vec[0], base_vec[1], base_vec[2])
        radius_used = r
    else:
        base_rel = rel
        radius_used = math.hypot(rel[u_ax], rel[v_ax])

    full_circle = abs(abs(arc) - 360.0) < 1e-9
    step_deg = arc / n if full_circle else arc / (n - 1)

    base_names = ctx.scene.names(target)
    base_scene = ctx.scene.take(target)
    existing = set(ctx.scene.names("all")) if len(ctx.scene) else set()
    group_name = target
    if any(nm == group_name or nm.startswith(f"{group_name}.") for nm in existing):
        idx_g = 2
        while any(nm == f"{target}_{idx_g}" or nm.startswith(f"{target}_{idx_g}.") for nm in existing):
            idx_g += 1
        group_name = f"{target}_{idx_g}"

    part_scenes = []
    labels = []
    created = []
    multi = len(base_names) > 1

    for i in range(n):
        ang_deg = start_deg + i * step_deg
        ang_rad = math.radians(ang_deg)
        copy_scene = base_scene.copy()
        if rotate_items and ang_deg != 0.0:
            rot = [0.0, 0.0, 0.0]
            rot[idx] = ang_deg
            copy_scene.rotate(rot[0], rot[1], rot[2], "all")
        rot_rel = _rotate_vec_axis(base_rel, idx, ang_rad)
        goal = (cx + rot_rel[0], cy + rot_rel[1], cz + rot_rel[2])
        c_lo, c_hi = copy_scene.bounds("all")
        cur = ((c_lo[0] + c_hi[0]) * 0.5, (c_lo[1] + c_hi[1]) * 0.5, (c_lo[2] + c_hi[2]) * 0.5)
        copy_scene.translate(goal[0] - cur[0], goal[1] - cur[1], goal[2] - cur[2], "all")
        for old_name in base_names:
            sub = old_name.split(".", 1)[1] if (multi and "." in old_name) else old_name
            lbl = f"{sub}_{i + 1}" if multi else str(i + 1)
            part_scenes.append(copy_scene.take(old_name))
            labels.append(lbl)
            created.append(f"{group_name}.{lbl}")

    ctx.scene.add_group(part_scenes, group_name, labels, "array")
    return {
        "type": "array_radial",
        "target": target,
        "count": n,
        "radius": float(f"{radius_used:.9g}"),
        "axis": axis,
        "center": [cx, cy, cz],
        "parts": created,
    }


@command("modifier")
def mirror_mesh(ctx, target, axis="x", at=0.0, keep=True):
    """Mirror `target` symmetrically across plane `axis = at`."""
    idx = axis_index(axis)
    plane = _num(at, "at")
    if not isinstance(keep, bool):
        raise ValueError(f"keep must be a bool, got {keep!r}")
    ctx.scene.mirror(target, idx, plane, keep)
    return {"type": "mirror_mesh", "target": target, "axis": axis, "at": plane, "keep": keep}


@command("modifier")
def subdivide_smooth(ctx, target, levels=1):
    """Smoothly subdivide `target` using Loop subdivision."""
    lv = _int_range(levels, "levels", 1, 3)
    return json.loads(ctx.scene.subdivide_smooth(target, lv))


@command("modifier")
def decimate_mesh(ctx, target, ratio=0.5, tolerance=None):
    """Simplify `target` polygon count while preserving silhouette."""
    rt = _num(ratio, "ratio")
    if not (0.0 < rt <= 1.0):
        raise ValueError(f"ratio must be in (0, 1], got {ratio!r}")
    tol = None if tolerance is None else _pos_num(tolerance, "tolerance")
    return json.loads(ctx.scene.decimate_mesh(target, rt, tol))
