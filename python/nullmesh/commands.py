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
    """Add an axis-aligned rectangular box centered in XY and resting on z=0."""
    ctx.scene.add_box(w, d, h, name)


@command("shape")
def cylinder(ctx, r, h, segments=64, name=None):
    """Add a vertical cylinder of radius `r` and height `h` resting on z=0."""
    ctx.scene.add_cylinder(r, h, segments, name)


@command("shape")
def sphere(ctx, r, segments=48, name=None):
    """Add a sphere primitive of radius `r` centered at the origin."""
    ctx.scene.add_sphere(r, segments, name)


@command("shape")
def cone(ctx, r, h, top=0.0, segments=64, name=None):
    """Add a cone or frustum from base radius `r` to `top` radius and height `h`."""
    ctx.scene.add_cone(r, h, top, segments, name)


@command("shape")
def rounded_box(ctx, w, d, h, r, name=None, segments=32):
    """Add a box with rounded edges/corners of fillet radius `r`."""
    ctx.scene.add_rounded_box(w, d, h, r, name, segments)


@command("shape")
def rounded_cylinder(ctx, r, h, fillet, name=None, segments=64):
    """Add a vertical cylinder with filleted top and bottom caps."""
    ctx.scene.add_rounded_cylinder(r, h, fillet, name, segments)


@command("shape", takes="shapes")
def group(ctx, *shapes, name=None):
    """Combine multiple nested shape expressions into a single named group."""
    ctx.scene.add_group(list(shapes), name)


# Modifiers name their target, except inside a shape, where it is the shape.

@command("modifier")
def translate(ctx, target, x=0.0, y=0.0, z=0.0):
    """Move `target` by `(x, y, z)` in scene units."""
    ctx.scene.translate(x, y, z, target)


@command("modifier")
def rotate(ctx, target, x=0.0, y=0.0, z=0.0):
    """Rotate `target` by Euler degrees `(x, y, z)`."""
    ctx.scene.rotate(x, y, z, target)


@command("modifier")
def scale(ctx, target, x=1.0, y=1.0, z=1.0):
    """Scale `target` along X, Y, and Z axes."""
    ctx.scene.scale(x, y, z, target)


@command("modifier")
def array(ctx, target, x=1, y=1, z=1, gap=0.0):
    """Repeat `target` in an `(x, y, z)` grid with spacing `gap`."""
    ctx.scene.array(target, (x, y, z), gap)


@command("modifier")
def mirror(ctx, target, axis="x", at=0.0, keep=True):
    """Mirror `target` across plane `axis=at`, optionally keeping the original."""
    ctx.scene.mirror(target, axis_index(axis), at, bool(keep))


@command("modifier")
def shell(ctx, target, t, open=None):
    """Hollow `target` with wall thickness `t`, optionally opening specified faces."""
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
    """Assign a PBR material preset and optional scalar/color overrides to `target`."""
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
    """Turn `target` into an emissive light source with `color` and `strength`."""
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
    """Boolean-subtract `tool` shape or part from `target`."""
    return _boolean(ctx, "cut", target, [tool], face, pos)


@command("modifier", takes="tools")
def union(ctx, target, *tools, face=None, pos=None):
    """Boolean-union one or more `tools` into `target` (or fuse sub-parts of `target`)."""
    if not tools and (face is not None or pos is not None or len(ctx.scene.names(target)) < 2):
        raise ValueError("union needs a tool, or a target made of several parts")
    return _boolean(ctx, "union", target, tools, face, pos)


@command("modifier", takes="tools")
def intersect(ctx, target, tool, face=None, pos=None):
    """Keep only the overlapping Boolean volume between `target` and `tool`."""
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
    """Configure a studio lighting preset or add a custom directional/point light."""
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
    """Enable global or height-bounded atmospheric volumetric fog."""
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
    """Add a studio ground plane at height `z` with material overrides."""
    ctx.scene.add_ground(
        None if z is None else float(z),
        None if size is None else float(size),
        material,
        _vec3(color, "color"),
        None if roughness is None else float(roughness),
    )


@command("lookdev")
def frame_camera(ctx, preset="3/4_hero", target="all", position=None, look_at=None, fill=0.68):
    """Aim and frame the active camera onto `target` using a preset or explicit eye/look_at."""
    ctx.scene.frame_camera(
        preset,
        target,
        _vec3(position, "position"),
        _vec3(look_at, "look_at"),
        float(fill),
    )


@command("lookdev")
def set_focal_length(ctx, mm=50.0):
    """Set the active camera lens focal length in millimeters."""
    ctx.scene.set_focal_length(float(mm))


# State commands.

@command("state")
def units(state, unit):
    """Set scene length units (`"mm"`, `"cm"`, or `"m"`) before adding geometry."""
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
    """Undo the last `n` geometry or lookdev steps from history."""
    if not (isinstance(n, int) and 1 <= n <= len(state.steps)):
        raise ValueError(f"cannot undo {n!r} step(s); history has {len(state.steps)}")
    state.load(state.steps[:-n])


@command("state")
def reset(state):
    """Clear the scene, lookdev state, motion tracks, and step history."""
    state.load([])


@command("state")
def history(state):
    """Return the recorded list of pipeline steps for the current scene."""
    return {"type": "history", "steps": list(state.steps)}


def _prepare(path, *suffixes):
    if not isinstance(path, str) or Path(path).suffix.lower() not in suffixes:
        raise ValueError(f"output path must end in {' or '.join(suffixes)}, got {path!r}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return Path(path).suffix.lower()


@command("state")
def snapshot(state, out="check.png", res=512):
    """Render a fast CPU 4-view orthographic diagnostic PNG (`2*res x 2*res`)."""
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
def render(state, out="render.png", mode=None, res=None, width=None, height=None, samples=None):
    """Render the scene to PNG, honoring `set_render_config` defaults when overrides are omitted."""
    meta = render_backend.render(
        state, mode, res, out, width=width, height=height, samples=samples
    )
    return meta.to_dict()


@command("state")
def export(state, path="model.glb"):
    """Export the scene as `.glb` (meters) or `.stl` (millimeters)."""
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
    """List saved YAML user macros and any validation errors."""
    from . import macros

    return macros.list_macros_payload()


@command("state")
def save_macro(state, name, pipeline, params=None, description=""):
    """Validate and save a reusable YAML macro under `~/.nullmesh/macros/`."""
    from . import macros

    return macros.save_macro(name, pipeline, params=params, description=description)


# Motion commands (persistent and undoable, rejected inside nested shapes).

@command("lookdev")
def set_easing(ctx, curve="ease_in_out"):
    """Set the default easing curve for motion and camera tracks."""
    from . import motion

    motion.set_easing(ctx, curve=curve)


@command("lookdev")
def orbit_camera(ctx, radius=None, elevation_deg=25.0, start_deg=0.0, end_deg=360.0, frames=36):
    """Configure a smooth turntable orbit camera path around the scene center."""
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
    """Configure a Catmull-Rom spline camera flythrough path."""
    from . import motion

    motion.flythrough_path(ctx, points=points, look_at=look_at, frames=frames)


@command("lookdev")
def assemble_parts(ctx, target="all", axis="z", distance=None, start_t=0.0, end_t=0.8):
    """Animate exploded components snapping together along `axis`."""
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
    """Add a continuous rotation animation track around `axis` for `target`."""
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
    """Render an animated MP4/WebM turntable video via FFmpeg."""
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
    """Query status, progress, logs, and result of a detached async render job."""
    from . import jobs

    return jobs.job_status(job_id)
