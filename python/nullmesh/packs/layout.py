"""Layout & inspection pack: floor snapping, stacking, collision/clearance, reframing, SVG blueprints."""

from __future__ import annotations

import json
from pathlib import Path

from ..registry import command


def _matches(part_name: str, target: str) -> bool:
    if target == "all":
        return True
    return part_name == target or part_name.startswith(f"{target}.")


@command("modifier")
def snap_to_floor(ctx, target, z=0.0):
    """Translate `target` vertically so its bounding box minimum Z rests on `z`."""
    lo, _ = ctx.scene.bounds(target)
    dz = float(z) - lo[2]
    ctx.scene.translate(0.0, 0.0, dz, target)


@command("modifier")
def stack_vertical(ctx, target, on, gap=0.0, align="center"):
    """Stack `target` vertically on top of `on` separated by `gap`."""
    if not isinstance(on, str) or not on:
        raise ValueError(f"on must be a part or group name, got {on!r}")
    if set(ctx.scene.names(target)) & set(ctx.scene.names(on)):
        raise ValueError(f"'{target}' and '{on}' overlap as targets")
    if align not in ("center", "min", "none", "keep"):
        raise ValueError(f"align must be 'center', 'min' or 'none', got {align!r}")
    t_lo, t_hi = ctx.scene.bounds(target)
    o_lo, o_hi = ctx.scene.bounds(on)
    dx = dy = 0.0
    if align == "center":
        dx = (o_lo[0] + o_hi[0] - t_lo[0] - t_hi[0]) * 0.5
        dy = (o_lo[1] + o_hi[1] - t_lo[1] - t_hi[1]) * 0.5
    elif align == "min":
        dx = o_lo[0] - t_lo[0]
        dy = o_lo[1] - t_lo[1]
    dz = (o_hi[2] + float(gap)) - t_lo[2]
    ctx.scene.translate(dx, dy, dz, target)


@command("state")
def check_collision(state, target="all", other=None):
    """Run uncapped solid collision check filtered to `target` (and optional `other`)."""
    all_pairs = json.loads(state.scene.check_collisions_json())
    if target != "all":
        state.scene.names(target)  # validates target exists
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
    return {"type": "clearance", **data}


@command("lookdev")
def auto_reframe(ctx, target="all", fill=0.68):
    """Re-center and fit the active camera onto `target` preserving the current view preset."""
    ctx.scene.auto_reframe(target, float(fill))


@command("state")
def export_blueprint(state, out="blueprint.svg", views=None, scale=None):
    """Export a 4-panel orthographic vector SVG blueprint with dimensions and unit label."""
    if not isinstance(out, str) or Path(out).suffix.lower() != ".svg":
        raise ValueError(f"output path must end in .svg, got {out!r}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    return json.loads(
        state.scene.export_blueprint_svg(
            out,
            state.units,
            None if scale is None else float(scale),
        )
    )
