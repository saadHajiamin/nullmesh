"""Layout & inspection pack: floor snapping, stacking, collision/clearance, reframing, SVG blueprints."""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..registry import METERS, command
from ..selectors import axis_index


def _matches(part_name: str, target: str) -> bool:
    if target == "all":
        return True
    return part_name == target or part_name.startswith(f"{target}.")


def _num(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def _vec3(value, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-number tuple/list, got {value!r}")
    return [_num(value[0], label), _num(value[1], label), _num(value[2], label)]


def _resolve_targets(scene, targets) -> list[str]:
    if isinstance(targets, str):
        if targets == "all":
            names = scene.names("all")
            if not names:
                raise ValueError("scene has no parts")
            return names
        # If exact name or group prefix matches, keep exact item list per unique top name?
        names = scene.names(targets)
        return names
    if isinstance(targets, (list, tuple)) and targets:
        out = []
        seen = set()
        for t in targets:
            if not isinstance(t, str) or not t:
                raise ValueError(f"each target must be a non-empty part/group name, got {t!r}")
            scene.names(t)  # validates existence
            if t not in seen:
                out.append(t)
                seen.add(t)
        return out
    raise ValueError(f"targets must be a part/group name or non-empty list of names, got {targets!r}")


def _vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vscale(a, s: float):
    return (a[0] * s, a[1] * s, a[2] * s)


def _vdot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _vlen(a) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vnorm(a):
    ln = _vlen(a)
    if ln <= 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def _rodrigues(v, k, cos_t: float, sin_t: float):
    kv = _vcross(k, v)
    kd = _vdot(k, v)
    return (
        v[0] * cos_t + kv[0] * sin_t + k[0] * kd * (1.0 - cos_t),
        v[1] * cos_t + kv[1] * sin_t + k[1] * kd * (1.0 - cos_t),
        v[2] * cos_t + kv[2] * sin_t + k[2] * kd * (1.0 - cos_t),
    )


def _sample_catmull_rom(ctrl_pts: list[tuple[float, float, float]], samples: int):
    n = len(ctrl_pts)
    if n == 2:
        p0, p1 = ctrl_pts[0], ctrl_pts[1]
        return [
            (p0[0] + (p1[0] - p0[0]) * i / samples, p0[1] + (p1[1] - p0[1]) * i / samples, p0[2] + (p1[2] - p0[2]) * i / samples)
            for i in range(samples + 1)
        ]
    # Duplicate endpoints for clamped Catmull-Rom interpolation.
    ext = [ctrl_pts[0]] + list(ctrl_pts) + [ctrl_pts[-1]]
    segs = n - 1
    out = []
    for i in range(samples + 1):
        u_tot = (i / samples) * segs
        seg = min(segs - 1, int(u_tot))
        t = u_tot - seg
        t2, t3 = t * t, t * t * t
        p0, p1, p2, p3 = ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3]
        pt = tuple(
            0.5 * (
                (2.0 * p1[k])
                + (-p0[k] + p2[k]) * t
                + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3
            )
            for k in range(3)
        )
        out.append(pt)
    return out


@command("modifier")
def snap_to_floor(ctx, target, z=0.0):
    """Translate `target` vertically so its bounding box minimum Z rests on `z`."""
    lo, _ = ctx.scene.bounds(target)
    dz = _num(z, "z") - lo[2]
    ctx.scene.translate(0.0, 0.0, dz, target)


@command("modifier")
def stack_vertical(ctx, target, on, gap=0.0, align="center"):
    """Stack `target` vertically on top of `on` separated by `gap` (`align`: 'center', 'min', 'none', or 'keep')."""
    if not isinstance(on, str) or not on:
        raise ValueError(f"on must be a part or group name, got {on!r}")
    if set(ctx.scene.names(target)) & set(ctx.scene.names(on)):
        raise ValueError(f"'{target}' and '{on}' overlap as targets")
    if align not in ("center", "min", "none", "keep"):
        raise ValueError(f"align must be 'center', 'min', 'none', or 'keep', got {align!r}")
    t_lo, t_hi = ctx.scene.bounds(target)
    o_lo, o_hi = ctx.scene.bounds(on)
    dx = dy = 0.0
    if align == "center":
        dx = (o_lo[0] + o_hi[0] - t_lo[0] - t_hi[0]) * 0.5
        dy = (o_lo[1] + o_hi[1] - t_lo[1] - t_hi[1]) * 0.5
    elif align == "min":
        dx = o_lo[0] - t_lo[0]
        dy = o_lo[1] - t_lo[1]
    dz = (o_hi[2] + _num(gap, "gap")) - t_lo[2]
    ctx.scene.translate(dx, dy, dz, target)


@command("state")
def check_collision(state, target="all", other=None):
    """Run uncapped solid collision check filtered to `target` (and optional `other`)."""
    all_pairs = json.loads(state.scene.check_collisions_json())
    if target != "all":
        state.scene.names(target)
    if other is not None and other != "all":
        state.scene.names(other)
    filtered = []
    for pair in all_pairs:
        a, b = pair["a"], pair["b"]
        if other is None:
            if _matches(a, target) or _matches(b, target):
                filtered.append(pair)
        else:
            if (_matches(a, target) and _matches(b, other)) or (
                _matches(a, other) and _matches(b, target)
            ):
                filtered.append(pair)
    return {
        "type": "collision_check",
        "target": target,
        "other": other,
        "colliding": len(filtered) > 0,
        "count": len(filtered),
        "pairs": filtered,
    }


@command("state")
def measure_clearance(state, a, b):
    """Compute exact minimum Euclidean distance between `a` and `b` using Rust BVH."""
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("a and b must be part or group names")
    data = json.loads(state.scene.measure_clearance_json(a, b))
    distance_mm = float(data["distance"]) * METERS[state.units] * 1000.0
    return {"type": "clearance", **data, "distance_mm": float(f"{distance_mm:.9g}")}


@command("lookdev")
def auto_reframe(ctx, target="all", fill=0.68):
    """Re-center and fit the active camera onto `target` preserving the current view preset."""
    ctx.scene.auto_reframe(target, _num(fill, "fill"))


@command("state")
def export_blueprint(state, out="blueprint.svg", views=None, scale=None):
    """Export an orthographic vector SVG blueprint with dimensions, unit label, and selectable views."""
    if not isinstance(out, str) or Path(out).suffix.lower() != ".svg":
        raise ValueError(f"output path must end in .svg, got {out!r}")
    scale_val = None
    if scale is not None:
        scale_val = _num(scale, "scale")
        if scale_val <= 0.0:
            raise ValueError(f"scale must be positive, got {scale!r}")
    norm_views = None
    if views is not None:
        if isinstance(views, str):
            v = views.strip()
            if not v:
                raise ValueError(f"views cannot be empty, got {views!r}")
            norm_views = [v]
        elif isinstance(views, (list, tuple)):
            if not views:
                raise ValueError("views list cannot be empty")
            norm_views = []
            for item in views:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"each view must be a non-empty string, got {item!r}")
                norm_views.append(item.strip())
        else:
            raise ValueError(f"views must be None, a view name string, or a list/tuple of strings, got {views!r}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    return json.loads(
        state.scene.export_blueprint_svg(
            out,
            state.units,
            scale_val,
            norm_views,
        )
    )


# --- 8 new Phase 6 layout commands ---

@command("modifier")
def align_objects(ctx, targets, axis="x", align="min", reference=None):
    """Flush-align multiple objects along `axis` (`min`, `center`, or `max`)."""
    ax = axis_index(axis)
    if align not in ("min", "center", "max"):
        raise ValueError(f"align must be 'min', 'center', or 'max', got {align!r}")
    items = _resolve_targets(ctx.scene, targets)
    if len(items) < 2 and reference is None:
        raise ValueError("align_objects needs at least 2 targets (or a reference)")

    def anchor_of(bounds):
        lo, hi = bounds
        if align == "min":
            return lo[ax]
        if align == "max":
            return hi[ax]
        return (lo[ax] + hi[ax]) * 0.5

    all_bounds = {it: ctx.scene.bounds(it) for it in items}
    if reference is not None:
        if not isinstance(reference, str) or not reference:
            raise ValueError(f"reference must be a part/group name, got {reference!r}")
        goal = anchor_of(ctx.scene.bounds(reference))
    elif align == "min":
        goal = min(b[0][ax] for b in all_bounds.values())
    elif align == "max":
        goal = max(b[1][ax] for b in all_bounds.values())
    else:
        lo_all = min(b[0][ax] for b in all_bounds.values())
        hi_all = max(b[1][ax] for b in all_bounds.values())
        goal = (lo_all + hi_all) * 0.5

    moved = {}
    for it, b in all_bounds.items():
        delta = goal - anchor_of(b)
        if abs(delta) > 1e-12:
            vec = [0.0, 0.0, 0.0]
            vec[ax] = delta
            ctx.scene.translate(vec[0], vec[1], vec[2], it)
        moved[it] = float(f"{delta:.9g}")
    return {"type": "align_objects", "axis": axis, "align": align, "goal": float(f"{goal:.9g}"), "deltas": moved}


@command("modifier")
def distribute_evenly(ctx, targets, axis="x", mode="centers"):
    """Equalize spacing between three or more objects along `axis` (`centers` or `gaps`)."""
    ax = axis_index(axis)
    if mode not in ("centers", "gaps"):
        raise ValueError(f"mode must be 'centers' or 'gaps', got {mode!r}")
    items = _resolve_targets(ctx.scene, targets)
    if len(items) < 3:
        raise ValueError(f"distribute_evenly requires at least 3 objects, got {len(items)}")

    entries = []
    for it in items:
        lo, hi = ctx.scene.bounds(it)
        entries.append((it, lo[ax], hi[ax], (lo[ax] + hi[ax]) * 0.5, hi[ax] - lo[ax]))
    entries.sort(key=lambda e: e[3])

    deltas = {}
    if mode == "centers":
        c_first = entries[0][3]
        c_last = entries[-1][3]
        step = (c_last - c_first) / (len(entries) - 1)
        for i, (it, _, _, cur_c, _) in enumerate(entries):
            goal_c = c_first + i * step
            d = goal_c - cur_c
            if abs(d) > 1e-12:
                vec = [0.0, 0.0, 0.0]
                vec[ax] = d
                ctx.scene.translate(vec[0], vec[1], vec[2], it)
            deltas[it] = float(f"{d:.9g}")
    else:
        lo_first = entries[0][1]
        hi_last = entries[-1][2]
        total_span = hi_last - lo_first
        sum_sizes = sum(e[4] for e in entries)
        gap = (total_span - sum_sizes) / (len(entries) - 1)
        cursor = lo_first
        for it, cur_lo, _, _, sz in entries:
            d = cursor - cur_lo
            if abs(d) > 1e-12:
                vec = [0.0, 0.0, 0.0]
                vec[ax] = d
                ctx.scene.translate(vec[0], vec[1], vec[2], it)
            deltas[it] = float(f"{d:.9g}")
            cursor += sz + gap

    return {"type": "distribute_evenly", "axis": axis, "mode": mode, "order": [e[0] for e in entries], "deltas": deltas}


@command("modifier")
def wrap_on_curve(ctx, target, points=None, axis="x", scale_cross_section=1.0, samples=64):
    """Bend and conform `target` vertices smoothly along a 3D Catmull-Rom curve."""
    ax = axis_index(axis)
    sc = _num(scale_cross_section, "scale_cross_section")
    if sc <= 0.0:
        raise ValueError(f"scale_cross_section must be positive, got {scale_cross_section!r}")
    if isinstance(samples, bool) or not isinstance(samples, int) or not (4 <= samples <= 512):
        raise ValueError(f"samples must be an integer between 4 and 512, got {samples!r}")

    lo, hi = ctx.scene.bounds(target)
    span = hi[ax] - lo[ax]
    if span <= 1e-9:
        raise ValueError(f"target '{target}' has zero extent along axis '{axis}'")
    center = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
    u_ax, v_ax = [i for i in range(3) if i != ax]

    if points is None:
        # Default gentle S-curve matching target length along `axis`.
        ctrl = []
        for k, off in enumerate((0.0, 0.25, -0.25, 0.0)):
            p = list(center)
            p[ax] = lo[ax] + span * (k / 3.0)
            p[u_ax] += span * off
            ctrl.append((p[0], p[1], p[2]))
    else:
        if not isinstance(points, (list, tuple)) or len(points) < 2:
            raise ValueError(f"points must contain at least 2 3D control points, got {points!r}")
        ctrl = [tuple(_vec3(p, "curve_point")) for p in points]

    curve_pts = _sample_catmull_rom(ctrl, samples)
    arc = [0.0]
    for i in range(1, len(curve_pts)):
        arc.append(arc[-1] + _vlen(_vsub(curve_pts[i], curve_pts[i - 1])))
    total_len = arc[-1]
    if total_len <= 1e-9:
        raise ValueError("curve has zero length")

    # Build parallel-transport frames along sampled curve.
    tangents = []
    for i in range(len(curve_pts)):
        if i == 0:
            t = _vsub(curve_pts[1], curve_pts[0])
        elif i == len(curve_pts) - 1:
            t = _vsub(curve_pts[-1], curve_pts[-2])
        else:
            t = _vsub(curve_pts[i + 1], curve_pts[i - 1])
        tangents.append(_vnorm(t))

    ref_up = (0.0, 0.0, 1.0) if abs(tangents[0][2]) < 0.9 else (0.0, 1.0, 0.0)
    normals = [_vnorm(_vcross(tangents[0], ref_up))]
    for i in range(1, len(curve_pts)):
        tp, tc = tangents[i - 1], tangents[i]
        dot = max(-1.0, min(1.0, _vdot(tp, tc)))
        n = normals[-1]
        if dot < 1.0 - 1e-9:
            k_ax = _vcross(tp, tc)
            kl = _vlen(k_ax)
            if kl > 1e-9:
                n = _rodrigues(n, _vscale(k_ax, 1.0 / kl), dot, math.sqrt(max(0.0, 1.0 - dot * dot)))
        n = _vnorm(_vsub(n, _vscale(tc, _vdot(n, tc))))
        normals.append(n)
    binorms = [_vnorm(_vcross(tangents[i], normals[i])) for i in range(len(curve_pts))]

    def sample_frame(s_norm: float):
        s_val = max(0.0, min(1.0, s_norm)) * total_len
        idx = 0
        while idx < len(arc) - 2 and arc[idx + 1] < s_val:
            idx += 1
        denom = max(1e-12, arc[idx + 1] - arc[idx])
        f = (s_val - arc[idx]) / denom
        p = _vadd(_vscale(curve_pts[idx], 1.0 - f), _vscale(curve_pts[idx + 1], f))
        n = _vnorm(_vadd(_vscale(normals[idx], 1.0 - f), _vscale(normals[idx + 1], f)))
        b = _vnorm(_vadd(_vscale(binorms[idx], 1.0 - f), _vscale(binorms[idx + 1], f)))
        return p, n, b

    part_names = ctx.scene.names(target)
    total_verts = 0
    for pname in part_names:
        m = ctx.scene.get_mesh(pname)
        new_pos = []
        for p in m["positions"]:
            u_norm = (p[ax] - lo[ax]) / span
            du = (p[u_ax] - center[u_ax]) * sc
            dv = (p[v_ax] - center[v_ax]) * sc
            cp, cn, cb = sample_frame(u_norm)
            new_pos.append([
                cp[0] + du * cn[0] + dv * cb[0],
                cp[1] + du * cn[1] + dv * cb[1],
                cp[2] + du * cn[2] + dv * cb[2],
            ])
        total_verts += len(new_pos)
        ctx.scene.set_mesh(
            pname,
            new_pos,
            m["faces"],
            uvs=m["uvs"] or None,
            vertex_colors=m["vertex_colors"] or None,
            vertex_ao=m["vertex_ao"] or None,
            edge_wear=m["edge_wear"] or None,
        )

    return {
        "type": "wrap_on_curve",
        "target": target,
        "axis": axis,
        "curve_length": float(f"{total_len:.9g}"),
        "vertices_modified": total_verts,
    }


@command("modifier")
def place_on_surface(ctx, target, surface, x=None, y=None, offset=0.0, align_normal=True):
    """Raycast onto `surface` via BVH, orient `target` to the hit normal, and seat it flush."""
    if not isinstance(surface, str) or not surface:
        raise ValueError(f"surface must be a part/group name, got {surface!r}")
    if set(ctx.scene.names(target)) & set(ctx.scene.names(surface)):
        raise ValueError(f"'{target}' and '{surface}' overlap")
    if not isinstance(align_normal, bool):
        raise ValueError(f"align_normal must be a bool, got {align_normal!r}")
    off = _num(offset, "offset")

    t_lo, t_hi = ctx.scene.bounds(target)
    cx = (t_lo[0] + t_hi[0]) * 0.5
    cy = (t_lo[1] + t_hi[1]) * 0.5
    rx = cx if x is None else _num(x, "x")
    ry = cy if y is None else _num(y, "y")

    hit = ctx.scene.raycast_surface_z(surface, rx, ry)
    if hit is None:
        raise ValueError(f"no surface hit on '{surface}' at ({rx}, {ry})")
    hz, raw_n = hit
    n = _vnorm(raw_n)
    hit_pt = (rx, ry, float(hz))
    up = (0.0, 0.0, 1.0)
    dot = max(-1.0, min(1.0, _vdot(up, n)))

    # Orient mesh vertices cleanly around target base center (cx, cy, t_lo[2]) so bottom seats flush on hit normal.
    base_pivot = (cx, cy, t_lo[2])
    if align_normal and dot < 1.0 - 1e-6:
        rot_axis = _vcross(up, n)
        rl = _vlen(rot_axis)
        if rl <= 1e-9:
            k = (1.0, 0.0, 0.0)
            sin_t = 0.0
        else:
            k = _vscale(rot_axis, 1.0 / rl)
            sin_t = math.sqrt(max(0.0, 1.0 - dot * dot))
        for pname in ctx.scene.names(target):
            m = ctx.scene.get_mesh(pname)
            new_pos = []
            for p in m["positions"]:
                rel = _vsub(p, base_pivot)
                rrel = _rodrigues(rel, k, dot, sin_t)
                new_pos.append([
                    hit_pt[0] + rrel[0] + n[0] * off,
                    hit_pt[1] + rrel[1] + n[1] * off,
                    hit_pt[2] + rrel[2] + n[2] * off,
                ])
            ctx.scene.set_mesh(
                pname,
                new_pos,
                m["faces"],
                uvs=m["uvs"] or None,
                vertex_colors=m["vertex_colors"] or None,
                vertex_ao=m["vertex_ao"] or None,
                edge_wear=m["edge_wear"] or None,
            )
    else:
        ctx.scene.translate(
            hit_pt[0] + n[0] * off - base_pivot[0],
            hit_pt[1] + n[1] * off - base_pivot[1],
            hit_pt[2] + n[2] * off - base_pivot[2],
            target,
        )

    return {
        "type": "place_on_surface",
        "target": target,
        "surface": surface,
        "hit": [float(f"{v:.9g}") for v in hit_pt],
        "normal": [float(f"{v:.6g}") for v in n],
        "aligned": align_normal,
    }


@command("modifier")
def center_pivot(ctx, target, mode="center"):
    """Reset `meta["pivot"]` on matching parts to bounding-box `center`, `bottom`, or `top`.

    Used by single-target `rotate`/`scale`, rigging, and motion transforms (multi-target transforms pivot around combined bbox center).
    """
    if mode not in ("center", "bottom", "top"):
        raise ValueError(f"mode must be 'center', 'bottom', or 'top', got {mode!r}")
    pnames = ctx.scene.names(target)
    pivots = {}
    for pn in pnames:
        lo, hi = ctx.scene.bounds(pn)
        px = (lo[0] + hi[0]) * 0.5
        py = (lo[1] + hi[1]) * 0.5
        pz = (lo[2] + hi[2]) * 0.5 if mode == "center" else (lo[2] if mode == "bottom" else hi[2])
        piv = [px, py, pz]
        ctx.scene.set_part_meta(pn, pivot=piv)
        pivots[pn] = [float(f"{v:.9g}") for v in piv]
    return {"type": "center_pivot", "target": target, "mode": mode, "pivots": pivots}


@command("modifier")
def match_scale(ctx, target, reference, axis="max", uniform=True):
    """Resize `target` to match `reference` along `axis` (`x`, `y`, `z`, `max`, or `min`)."""
    if not isinstance(reference, str) or not reference:
        raise ValueError(f"reference must be a part/group name, got {reference!r}")
    if axis not in ("x", "y", "z", "max", "min"):
        raise ValueError(f"axis must be 'x', 'y', 'z', 'max', or 'min', got {axis!r}")
    if not isinstance(uniform, bool):
        raise ValueError(f"uniform must be a bool, got {uniform!r}")

    t_lo, t_hi = ctx.scene.bounds(target)
    r_lo, r_hi = ctx.scene.bounds(reference)
    t_sz = [t_hi[i] - t_lo[i] for i in range(3)]
    r_sz = [r_hi[i] - r_lo[i] for i in range(3)]

    if uniform:
        if axis in ("x", "y", "z"):
            idx = axis_index(axis)
            if t_sz[idx] <= 1e-12 or r_sz[idx] <= 1e-12:
                raise ValueError(f"zero extent along axis '{axis}'")
            f = r_sz[idx] / t_sz[idx]
        elif axis == "max":
            tm, rm = max(t_sz), max(r_sz)
            if tm <= 1e-12 or rm <= 1e-12:
                raise ValueError("zero bounding box extent")
            f = rm / tm
        else:
            tm, rm = min(t_sz), min(r_sz)
            if tm <= 1e-12 or rm <= 1e-12:
                raise ValueError("zero bounding box extent")
            f = rm / tm
        sx = sy = sz = f
    else:
        sx = r_sz[0] / t_sz[0] if t_sz[0] > 1e-12 and r_sz[0] > 1e-12 else 1.0
        sy = r_sz[1] / t_sz[1] if t_sz[1] > 1e-12 and r_sz[1] > 1e-12 else 1.0
        sz = r_sz[2] / t_sz[2] if t_sz[2] > 1e-12 and r_sz[2] > 1e-12 else 1.0
        if axis in ("x", "y", "z"):
            idx = axis_index(axis)
            vals = [1.0, 1.0, 1.0]
            vals[idx] = [sx, sy, sz][idx]
            sx, sy, sz = vals

    ctx.scene.scale(sx, sy, sz, target)
    return {
        "type": "match_scale",
        "target": target,
        "reference": reference,
        "scale": [float(f"{sx:.9g}"), float(f"{sy:.9g}"), float(f"{sz:.9g}")],
        "uniform": uniform,
    }


@command("modifier")
def group_objects(ctx, targets, name="group", origin=None):
    """Combine existing scene objects under a named parent transform in metadata."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"group name must be a non-empty string, got {name!r}")
    gname = name.strip()
    items = _resolve_targets(ctx.scene, targets)
    members = []
    for it in items:
        for pn in ctx.scene.names(it):
            if pn not in members:
                members.append(pn)
    lo, hi = ctx.scene.bounds(members[0])
    for pn in members[1:]:
        p_lo, p_hi = ctx.scene.bounds(pn)
        lo = [min(lo[i], p_lo[i]) for i in range(3)]
        hi = [max(hi[i], p_hi[i]) for i in range(3)]
    pivot = [(lo[i] + hi[i]) * 0.5 for i in range(3)] if origin is None else _vec3(origin, "origin")

    for pn in members:
        ctx.scene.set_part_meta(pn, parent=gname)

    extra = json.loads(ctx.scene.get_extra_json() or "{}")
    groups = extra.setdefault("groups", {})
    groups[gname] = {"members": members, "origin": pivot}
    ctx.scene.set_extra_json(json.dumps(extra))
    return {"type": "group_objects", "name": gname, "members": members, "origin": pivot}


@command("modifier")
def instance_clone(ctx, target, name=None, x=0.0, y=0.0, z=0.0, offset=None):
    """Create a zero-copy linked mesh instance sharing Rust `Arc<MeshData>` with `target`."""
    if not isinstance(target, str) or not target:
        raise ValueError(f"target must be an exact part name, got {target!r}")
    off = [_num(x, "x"), _num(y, "y"), _num(z, "z")] if offset is None else _vec3(offset, "offset")
    existing = set(ctx.scene.names("all"))
    if name is None:
        idx = 1
        while f"{target}_inst_{idx}" in existing:
            idx += 1
        new_name = f"{target}_inst_{idx}"
    else:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"name must be a non-empty string, got {name!r}")
        new_name = name.strip()
    meta = ctx.scene.instance_clone(target, new_name, off)
    return {"type": "instance_clone", **meta}

