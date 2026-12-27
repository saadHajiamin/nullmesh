"""Core commands. Domain commands live in nullmesh/packs/."""

from __future__ import annotations

import time
from pathlib import Path

from ._nullmesh import Scene
from .registry import METERS, command
from .selectors import axis_index, direction, place


# Shapes add parts. Inside an argument they build a free-standing shape.

@command("shape")
def box(ctx, w, d, h, name=None):
    ctx.scene.add_box(w, d, h, name)


@command("shape")
def cylinder(ctx, r, h, segments=64, name=None):
    ctx.scene.add_cylinder(r, h, segments, name)


@command("shape")
def sphere(ctx, r, segments=48, name=None):
    ctx.scene.add_sphere(r, segments, name)


@command("shape")
def cone(ctx, r, h, top=0.0, segments=64, name=None):
    ctx.scene.add_cone(r, h, top, segments, name)


@command("shape")
def rounded_box(ctx, w, d, h, r, name=None, segments=32):
    ctx.scene.add_rounded_box(w, d, h, r, name, segments)


@command("shape")
def rounded_cylinder(ctx, r, h, fillet, name=None, segments=64):
    ctx.scene.add_rounded_cylinder(r, h, fillet, name, segments)


@command("shape", takes="shapes")
def group(ctx, *shapes, name=None):
    ctx.scene.add_group(list(shapes), name)


# Modifiers name their target, except inside a shape, where it is the shape.

@command("modifier")
def translate(ctx, target, x=0.0, y=0.0, z=0.0):
    ctx.scene.translate(x, y, z, target)


@command("modifier")
def rotate(ctx, target, x=0.0, y=0.0, z=0.0):
    ctx.scene.rotate(x, y, z, target)


@command("modifier")
def scale(ctx, target, x=1.0, y=1.0, z=1.0):
    ctx.scene.scale(x, y, z, target)


@command("modifier")
def array(ctx, target, x=1, y=1, z=1, gap=0.0):
    ctx.scene.array(target, (x, y, z), gap)


@command("modifier")
def mirror(ctx, target, axis="x", at=0.0, keep=True):
    ctx.scene.mirror(target, axis_index(axis), at, bool(keep))


@command("modifier")
def shell(ctx, target, t, open=None):
    faces = [] if open is None else [open] if isinstance(open, str) else list(open)
    ctx.scene.shell(target, t, [direction(face) for face in faces])


def _boolean(ctx, op, target, tools, face, pos):
    scene = ctx.scene
    bounds = scene.bounds(target)  # fails early if the target does not exist
    combined = Scene()
    anchor = None
    for tool in tools:
        if isinstance(tool, str):
            if set(scene.names(tool)) & set(scene.names(target)):
                raise ValueError(f"'{tool}' cannot be both target and tool")
            tool = scene.take(tool)  # a named tool is used up
        offset, anchor = place(face, pos, bounds, tool.bounds("all"), sits_on=op == "union")
        if offset:
            tool.translate(*offset, "all")
        combined.absorb(tool)
    before, after = scene.boolean(op, target, combined)
    # Significant digits, so small parts in meters do not report 0.
    record = {"type": op, "target": target,
              "volume_before": float(f"{before:.9g}"), "volume_after": float(f"{after:.9g}")}
    if anchor:
        record["anchor"] = anchor
    return record


@command("modifier", takes="tools")
def cut(ctx, target, tool, face=None, pos=None):
    return _boolean(ctx, "cut", target, [tool], face, pos)


@command("modifier", takes="tools")
def union(ctx, target, *tools, face=None, pos=None):
    if not tools and (face is not None or pos is not None or len(ctx.scene.names(target)) < 2):
        raise ValueError("union needs a tool, or a target made of several parts")
    return _boolean(ctx, "union", target, tools, face, pos)


@command("modifier", takes="tools")
def intersect(ctx, target, tool, face=None, pos=None):
    return _boolean(ctx, "intersect", target, [tool], face, pos)


# State commands.

@command("state")
def units(state, unit):
    if unit not in METERS:
        raise ValueError(f'unit must be "mm", "cm" or "m", got {unit!r}')
    if unit == state.units:
        return
    if len(state.scene):
        raise ValueError("set units before adding geometry, or reset() first")
    state.units = unit
    state.steps.append(f"units({unit!r})")


@command("state")
def undo(state, n=1):
    if not (isinstance(n, int) and 1 <= n <= len(state.steps)):
        raise ValueError(f"cannot undo {n!r} step(s); history has {len(state.steps)}")
    state.load(state.steps[:-n])


@command("state")
def reset(state):
    state.load([])


@command("state")
def history(state):
    return {"type": "history", "steps": list(state.steps)}


def _prepare(path, *suffixes):
    if not isinstance(path, str) or Path(path).suffix.lower() not in suffixes:
        raise ValueError(f"output path must end in {' or '.join(suffixes)}, got {path!r}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return Path(path).suffix.lower()


@command("state")
def snapshot(state, out="check.png", res=512):
    _prepare(out, ".png")
    start = time.perf_counter()
    coverage = state.scene.snapshot(out, res)
    elapsed = (time.perf_counter() - start) * 1000
    return {
        "type": "snapshot",
        "path": out,
        "alpha_coverage_pct": round(coverage, 3),
        "is_blank": coverage == 0,
        "ms": round(elapsed, 1),
        **state.stats(),
    }


@command("state")
def export(state, path="model.glb"):
    meters = METERS[state.units]
    if _prepare(path, ".glb", ".stl") == ".glb":
        state.scene.write_glb(path, meters)
        written_in = "m"
    else:
        state.scene.write_stl(path, meters * 1000)
        written_in = "mm"
    return {"type": "export", "path": path, "written_in": written_in,
            "bytes": Path(path).stat().st_size}
