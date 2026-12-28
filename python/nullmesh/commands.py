"""Core commands. Domain commands live in nullmesh/packs/."""

from __future__ import annotations

from pathlib import Path

from ._nullmesh import Scene
from . import render_backend
from .registry import METERS, command
from .selectors import axis_index, direction, place


def _vec3(value, label: str):
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) for v in value
    ):
        raise ValueError(f"{label} must be a 3-number tuple/list, got {value!r}")
    return [float(value[0]), float(value[1]), float(value[2])]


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


@command("modifier")
def apply_material(
    ctx,
    target,
    material,
    color=None,
    roughness=None,
    metallic=None,
    ior=None,
    transmission=None,
    opacity=None,
):
    ctx.scene.apply_material(
        target,
        material,
        _vec3(color, "color"),
        roughness,
        metallic,
        ior,
        transmission,
        opacity,
    )


@command("modifier")
def add_emission(ctx, target, color=(1.0, 1.0, 1.0), strength=5.0):
    ctx.scene.add_emission(target, _vec3(color, "color"), float(strength))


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


# Scene-wide lookdev commands (persistent and undoable, rejected inside nested shapes).

@command("lookdev")
def add_studio_light(
    ctx,
    preset="dramatic_rim",
    intensity=None,
    color=None,
    position=None,
    target=None,
    kind=None,
):
    ctx.scene.add_studio_light(
        preset,
        None if intensity is None else float(intensity),
        _vec3(color, "color"),
        _vec3(position, "position"),
        _vec3(target, "target"),
        kind,
    )


@command("lookdev")
def add_volumetric_fog(
    ctx,
    density=0.05,
    color=(0.7, 0.78, 0.9),
    height_falloff=0.5,
    start=0.0,
    max_distance=None,
    anisotropy=0.3,
):
    ctx.scene.add_volumetric_fog(
        float(density),
        _vec3(color, "color"),
        float(height_falloff),
        float(start),
        None if max_distance is None else float(max_distance),
        float(anisotropy),
    )


@command("lookdev")
def add_ground(ctx, z=None, size=None, material="studio_floor", color=None, roughness=None):
    ctx.scene.add_ground(
        None if z is None else float(z),
        None if size is None else float(size),
        material,
        _vec3(color, "color"),
        None if roughness is None else float(roughness),
    )


@command("lookdev")
def frame_camera(ctx, preset="3/4_hero", target="all", position=None, look_at=None, fill=0.68):
    ctx.scene.frame_camera(
        preset,
        target,
        _vec3(position, "position"),
        _vec3(look_at, "look_at"),
        float(fill),
    )


@command("lookdev")
def set_focal_length(ctx, mm=50.0):
    ctx.scene.set_focal_length(float(mm))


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
    meta = render_backend.render(state, "snapshot", res, out)
    return {
        "type": "snapshot",
        "path": meta.path,
        "alpha_coverage_pct": meta.alpha_coverage_pct,
        "is_blank": meta.is_blank,
        "ms": meta.ms,
        **state.stats(),
    }


@command("state")
def render(state, out="render.png", mode="realtime", res=1080, width=None, height=None, samples=None):
    meta = render_backend.render(
        state, mode, res, out, width=width, height=height, samples=samples
    )
    return meta.to_dict()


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


@command("state")
def list_macros(state):
    from . import macros

    return macros.list_macros_payload()


@command("state")
def save_macro(state, name, pipeline, params=None, description=""):
    from . import macros

    return macros.save_macro(name, pipeline, params=params, description=description)


# Motion commands (persistent and undoable, rejected inside nested shapes).

@command("lookdev")
def set_easing(ctx, curve="ease_in_out"):
    from . import motion

    motion.set_easing(ctx, curve=curve)


@command("lookdev")
def orbit_camera(ctx, radius=None, elevation_deg=25.0, start_deg=0.0, end_deg=360.0, frames=36):
    from . import motion

    motion.orbit_camera(
        ctx,
        radius=radius,
        elevation_deg=elevation_deg,
        start_deg=start_deg,
        end_deg=end_deg,
        frames=frames,
    )


@command("lookdev")
def flythrough_path(ctx, points, look_at=None, frames=36):
    from . import motion

    motion.flythrough_path(ctx, points=points, look_at=look_at, frames=frames)


@command("lookdev")
def assemble_parts(ctx, target="all", axis="z", distance=None, start_t=0.0, end_t=0.8):
    from . import motion

    motion.assemble_parts(
        ctx,
        target=target,
        axis=axis,
        distance=distance,
        start_t=start_t,
        end_t=end_t,
    )


@command("lookdev")
def animate_spin(ctx, target, axis="z", degrees=360.0, start_t=0.0, end_t=1.0):
    from . import motion

    motion.animate_spin(
        ctx,
        target=target,
        axis=axis,
        degrees=degrees,
        start_t=start_t,
        end_t=end_t,
    )


@command("state")
def render_turntable(
    state,
    out="turntable.mp4",
    frames=36,
    fps=24,
    mode="realtime",
    res=540,
    elevation_deg=25.0,
    samples=None,
    width=None,
    height=None,
):
    from . import motion

    return motion.render_turntable(
        state,
        out=out,
        frames=frames,
        fps=fps,
        mode=mode,
        res=res,
        elevation_deg=elevation_deg,
        samples=samples,
        width=width,
        height=height,
    )


@command("state")
def job_status(state, job_id):
    from . import jobs

    return jobs.job_status(job_id)
