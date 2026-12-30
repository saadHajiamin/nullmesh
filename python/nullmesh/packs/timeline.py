"""Timeline, Keyframes & Camera/Motion Control pack (Cat 26, 10 commands)."""

from __future__ import annotations

import json
import math

from ..registry import command

_INTERP_MODES = (
    "linear",
    "constant",
    "bezier",
    "ease_in",
    "ease_out",
    "ease_in_out",
    "cubic_in_out",
    "bounce",
    "spring",
)
_EASING_CURVES = (
    "linear",
    "ease_in",
    "ease_out",
    "ease_in_out",
    "cubic_in_out",
    "bounce",
    "spring",
)
_VALID_PROPS = frozenset({
    "position",
    "location",
    "rotation",
    "scale",
    "light.intensity",
    "light.color",
    "light.position",
    "camera.position",
    "camera.target",
    "camera.focal_length_mm",
    "camera.aperture_fstop",
    "camera.focus_distance",
    "material.base_color",
    "material.roughness",
    "material.metallic",
    "material.emissive_strength",
    "material.opacity",
    "material.ior",
})
_VEC3_PROPS = frozenset({
    "position",
    "location",
    "rotation",
    "light.color",
    "light.position",
    "camera.position",
    "camera.target",
    "material.base_color",
})
_FORWARD_AXES = ("x", "-x", "y", "-y", "z", "-z")
_LOOP_MODES = ("cycle", "ping_pong", "offset")
_SHUTTER_POSITIONS = ("center", "start", "end")
_CAMERA_PRESETS = ("3/4_hero", "front", "side", "right", "left", "back", "top", "iso")


def _req_float(val, label: str, lo: float | None = None, hi: float | None = None, strict_min: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    f = float(val)
    if lo is not None:
        if (strict_min and not (f > lo)) or (not strict_min and f < lo):
            op = ">" if strict_min else ">="
            raise ValueError(f"{label} must be {op} {lo}, got {f!r}")
    if hi is not None and f > hi:
        raise ValueError(f"{label} must be <= {hi}, got {f!r}")
    return f


def _req_int(val, label: str, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{label} must be an integer, got {val!r}")
    if lo is not None and val < lo:
        raise ValueError(f"{label} must be >= {lo}, got {val!r}")
    if hi is not None and val > hi:
        raise ValueError(f"{label} must be <= {hi}, got {val!r}")
    return val


def _req_bool(val, label: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{label} must be a bool, got {val!r}")
    return val


def _req_vec3(val, label: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number sequence, got {val!r}")
    return [_req_float(v, f"{label}[{i}]") for i, v in enumerate(val)]


def _ensure_motion(ctx) -> dict:
    if not hasattr(ctx, "motion") or ctx.motion is None:
        ctx.motion = {"easing": "ease_in_out", "camera_track": None, "part_tracks": []}
    return ctx.motion


def _load_extra(scene) -> dict:
    raw = scene.get_extra_json()
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _save_extra(scene, data: dict) -> None:
    scene.set_extra_json(json.dumps(data))


@command("lookdev")
def set_timeline(
    ctx,
    fps=24.0,
    start_frame=1,
    end_frame=120,
    current_frame=None,
    playback_start=None,
    playback_end=None,
):
    """Configure scene timeline FPS, frame range, current frame, and playback sub-range."""
    fps_val = _req_float(fps, "fps", 0.5, 240.0)
    sf = _req_int(start_frame, "start_frame", 0, 1_000_000)
    ef = _req_int(end_frame, "end_frame", 1, 1_000_000)
    if ef <= sf:
        raise ValueError(f"end_frame ({ef}) must be > start_frame ({sf})")
    cf = sf if current_frame is None else _req_int(current_frame, "current_frame", sf, ef)
    ps = sf if playback_start is None else _req_int(playback_start, "playback_start", sf, ef)
    pe = ef if playback_end is None else _req_int(playback_end, "playback_end", sf, ef)
    if pe <= ps:
        raise ValueError(f"playback_end ({pe}) must be > playback_start ({ps})")

    tl = {
        "fps": fps_val,
        "start_frame": sf,
        "end_frame": ef,
        "current_frame": cf,
        "playback_start": ps,
        "playback_end": pe,
    }
    _ensure_motion(ctx)["timeline"] = tl
    return {"type": "set_timeline", **tl}


@command("lookdev")
def add_keyframe(
    ctx,
    target,
    property,
    frame,
    value,
    interpolation="ease_in_out",
    handle_in=None,
    handle_out=None,
):
    """Keyframe transform, light, camera, or material property on `target` at `frame`."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"target must be a non-empty string, got {target!r}")
    if not isinstance(property, str) or property not in _VALID_PROPS:
        raise ValueError(f"unsupported property {property!r}; available: {', '.join(sorted(_VALID_PROPS))}")
    if interpolation not in _INTERP_MODES:
        raise ValueError(f"interpolation must be one of {', '.join(_INTERP_MODES)}, got {interpolation!r}")
    fr = _req_int(frame, "frame", 0, 1_000_000)

    if property in ("position", "location", "rotation", "scale") and len(ctx.scene) > 0:
        ctx.scene.names(target)

    if property in _VEC3_PROPS:
        clean_val = _req_vec3(value, "value")
    elif property == "scale":
        if isinstance(value, (list, tuple)):
            clean_val = [_req_float(c, f"value[{i}]", 0.0, strict_min=True) for i, c in enumerate(_req_vec3(value, "value"))]
        else:
            sv = _req_float(value, "value", 0.0, strict_min=True)
            clean_val = [sv, sv, sv]
    else:
        clean_val = _req_float(value, "value")
        if property in ("material.roughness", "material.metallic", "material.opacity") and not (0.0 <= clean_val <= 1.0):
            raise ValueError(f"{property} value must be in [0, 1], got {clean_val!r}")
        if property == "material.ior" and clean_val < 1.0:
            raise ValueError(f"material.ior must be >= 1.0, got {clean_val!r}")
        if property == "camera.focal_length_mm" and not (8.0 <= clean_val <= 400.0):
            raise ValueError(f"camera.focal_length_mm must be in [8, 400], got {clean_val!r}")
        if property == "camera.aperture_fstop" and not (0.7 <= clean_val <= 32.0):
            raise ValueError(f"camera.aperture_fstop must be in [0.7, 32], got {clean_val!r}")
        if property in ("camera.focus_distance", "light.intensity", "material.emissive_strength") and clean_val < 0.0:
            raise ValueError(f"{property} must be >= 0, got {clean_val!r}")

    def _req_handle(h_val, label: str) -> list[float]:
        if not isinstance(h_val, (list, tuple)) or len(h_val) != 2:
            raise ValueError(f"{label} must be a 2-number sequence, got {h_val!r}")
        return [_req_float(v, f"{label}[{i}]") for i, v in enumerate(h_val)]

    h_in = None if handle_in is None else _req_handle(handle_in, "handle_in")
    h_out = None if handle_out is None else _req_handle(handle_out, "handle_out")

    motion = _ensure_motion(ctx)
    kfs = motion.setdefault("keyframes", [])
    kfs[:] = [k for k in kfs if not (k["target"] == target and k["property"] == property and k["frame"] == fr)]
    entry = {
        "target": target,
        "property": property,
        "frame": fr,
        "value": clean_val,
        "interpolation": interpolation,
        "handle_in": h_in,
        "handle_out": h_out,
    }
    kfs.append(entry)
    kfs.sort(key=lambda k: (k["target"], k["property"], k["frame"]))
    return {"type": "add_keyframe", **entry, "total_keyframes": len(kfs)}


@command("lookdev")
def add_camera(
    ctx,
    name,
    position=None,
    target=(0.0, 0.0, 0.0),
    target_part="all",
    focal_length_mm=50.0,
    aperture_fstop=2.8,
    dof_enabled=False,
    focus_target=None,
    focus_distance=None,
    preset="3/4_hero",
    ortho=False,
    activate=False,
):
    """Create a named camera rig supporting multi-camera switching and optional immediate activation."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"camera name must be a non-empty string, got {name!r}")
    if not isinstance(preset, str) or preset not in _CAMERA_PRESETS:
        raise ValueError(f"preset must be one of {', '.join(_CAMERA_PRESETS)}, got {preset!r}")
    pos = None if position is None else _req_vec3(position, "position")
    tgt = _req_vec3(target, "target")
    focal = _req_float(focal_length_mm, "focal_length_mm", 8.0, 400.0)
    fstop = _req_float(aperture_fstop, "aperture_fstop", 0.7, 32.0)
    dof = _req_bool(dof_enabled, "dof_enabled")
    is_ortho = _req_bool(ortho, "ortho")
    do_act = _req_bool(activate, "activate")
    fdist = None if focus_distance is None else _req_float(focus_distance, "focus_distance", 0.0, strict_min=True)

    rig = {
        "name": name.strip(),
        "position": pos,
        "target": tgt,
        "target_part": str(target_part),
        "focal_length_mm": focal,
        "aperture_fstop": fstop,
        "dof_enabled": dof,
        "focus_target": None if focus_target is None else str(focus_target),
        "focus_distance": fdist,
        "preset": preset,
        "ortho": is_ortho,
    }
    motion = _ensure_motion(ctx)
    motion.setdefault("cameras", {})[rig["name"]] = rig
    if do_act:
        motion["active_camera"] = rig["name"]
        ctx.scene.frame_camera(preset, target_part, pos, tgt if pos is not None else None, 0.68)
        ctx.scene.set_focal_length(focal)
        cam_ext = {"aperture_fstop": fstop, "dof_enabled": dof, "ortho": is_ortho}
        if focus_target is not None:
            cam_ext["focus_target"] = str(focus_target)
        if fdist is not None:
            cam_ext["focus_distance"] = fdist
        ctx.scene.set_camera_ext(json.dumps(cam_ext))
    return {"type": "add_camera", **rig, "activated": do_act}


@command("lookdev")
def switch_camera(ctx, camera, frame=1, apply_now=False):
    """Cut to named camera rig `camera` at `frame` during timeline playback."""
    motion = _ensure_motion(ctx)
    cams = motion.get("cameras") or {}
    if not isinstance(camera, str) or camera not in cams:
        avail = ", ".join(sorted(cams)) or "(none)"
        raise ValueError(f"unknown camera {camera!r}; available: {avail}")
    fr = _req_int(frame, "frame", 0, 1_000_000)
    do_apply = _req_bool(apply_now, "apply_now")

    switches = motion.setdefault("camera_switches", [])
    switches[:] = [s for s in switches if s["frame"] != fr]
    marker = {"camera": camera, "frame": fr}
    switches.append(marker)
    switches.sort(key=lambda s: s["frame"])

    if do_apply:
        rig = cams[camera]
        motion["active_camera"] = camera
        pos = rig.get("position")
        tgt = rig.get("target")
        ctx.scene.frame_camera(
            rig.get("preset", "3/4_hero"),
            rig.get("target_part", "all"),
            pos,
            tgt if pos is not None else None,
            0.68,
        )
        if rig.get("focal_length_mm") is not None:
            ctx.scene.set_focal_length(float(rig["focal_length_mm"]))
    return {"type": "switch_camera", **marker, "apply_now": do_apply, "total_switches": len(switches)}


@command("lookdev")
def track_camera_to(
    ctx,
    target,
    camera=None,
    offset=None,
    up=(0.0, 0.0, 1.0),
    start_frame=None,
    end_frame=None,
):
    """Dynamically lock camera aim onto a moving target object across playback frames."""
    ctx.scene.names(target)
    motion = _ensure_motion(ctx)
    if camera is not None:
        cams = motion.get("cameras") or {}
        if camera not in cams:
            raise ValueError(f"unknown camera {camera!r}; create it with add_camera() first")
    off = None if offset is None else _req_vec3(offset, "offset")
    up_v = _req_vec3(up, "up")
    if math.sqrt(sum(c * c for c in up_v)) <= 1e-9:
        raise ValueError("up vector must be non-zero")
    sf = None if start_frame is None else _req_int(start_frame, "start_frame", 0, 1_000_000)
    ef = None if end_frame is None else _req_int(end_frame, "end_frame", 0, 1_000_000)
    if sf is not None and ef is not None and ef <= sf:
        raise ValueError(f"end_frame ({ef}) must be > start_frame ({sf})")

    cfg = {
        "target": target,
        "camera": camera,
        "offset": off,
        "up": up_v,
        "start_frame": sf,
        "end_frame": ef,
    }
    motion["camera_track_target"] = cfg
    return {"type": "track_camera_to", **cfg}


@command("lookdev")
def animate_visibility(ctx, target, visible=True, frame=1, end_frame=None):
    """Pop `target` visible or hidden at `frame` (and optionally revert after `end_frame`)."""
    ctx.scene.names(target)
    vis = _req_bool(visible, "visible")
    fr = _req_int(frame, "frame", 0, 1_000_000)
    ef = None if end_frame is None else _req_int(end_frame, "end_frame", 1, 1_000_000)
    if ef is not None and ef <= fr:
        raise ValueError(f"end_frame ({ef}) must be > frame ({fr})")

    entry = {"target": target, "visible": vis, "frame": fr, "end_frame": ef}
    tracks = _ensure_motion(ctx).setdefault("visibility_tracks", [])
    tracks.append(entry)
    tracks.sort(key=lambda e: (e["target"], e["frame"]))
    return {"type": "animate_visibility", **entry}


@command("lookdev")
def animate_morph(
    ctx,
    target,
    target_shape,
    start_frame=1,
    end_frame=30,
    start_weight=0.0,
    end_weight=1.0,
    easing=None,
):
    """Blend `target` smoothly toward `target_shape` (matching part or saved shape key)."""
    matched = ctx.scene.names(target)
    if len(matched) != 1:
        raise ValueError(f"animate_morph expects a single target part, got {matched!r}")
    pname = matched[0]
    sf = _req_int(start_frame, "start_frame", 0, 1_000_000)
    ef = _req_int(end_frame, "end_frame", 1, 1_000_000)
    if ef <= sf:
        raise ValueError(f"end_frame ({ef}) must be > start_frame ({sf})")
    w0 = _req_float(start_weight, "start_weight", 0.0, 1.0)
    w1 = _req_float(end_weight, "end_weight", 0.0, 1.0)
    if easing is not None and easing not in _EASING_CURVES:
        raise ValueError(f"unknown easing {easing!r}; available: {', '.join(_EASING_CURVES)}")

    base_mesh = ctx.scene.get_mesh(pname)
    base_pos = [list(p) for p in base_mesh["positions"]]
    extra = _load_extra(ctx.scene)
    shape_keys = extra.get("shape_keys", {}).get(pname, {})
    if isinstance(shape_keys, dict) and target_shape in shape_keys:
        tgt_pos = [list(p) for p in shape_keys[target_shape]]
    else:
        t_matched = ctx.scene.names(target_shape)
        if len(t_matched) != 1:
            raise ValueError(f"target_shape must resolve to a single part or saved shape key, got {target_shape!r}")
        tgt_mesh = ctx.scene.get_mesh(t_matched[0])
        tgt_pos = [list(p) for p in tgt_mesh["positions"]]

    if len(base_pos) != len(tgt_pos):
        raise ValueError(
            f"morph vertex count mismatch: '{pname}' has {len(base_pos)} vertices, "
            f"'{target_shape}' has {len(tgt_pos)}"
        )

    morph_store = extra.setdefault("morph_targets", {})
    morph_id = f"{pname}__{target_shape}__{sf}_{ef}"
    morph_store[morph_id] = {
        "target": pname,
        "target_shape": str(target_shape),
        "base_positions": base_pos,
        "target_positions": tgt_pos,
    }
    _save_extra(ctx.scene, extra)

    track = {
        "target": pname,
        "target_shape": str(target_shape),
        "morph_id": morph_id,
        "start_frame": sf,
        "end_frame": ef,
        "start_weight": w0,
        "end_weight": w1,
        "easing": easing,
    }
    _ensure_motion(ctx).setdefault("morph_tracks", []).append(track)
    return {"type": "animate_morph", **track, "vertices": len(base_pos)}


@command("lookdev")
def animate_path_follow(
    ctx,
    target,
    points,
    start_frame=1,
    end_frame=60,
    align_tangent=True,
    forward_axis="y",
    bank_strength=0.0,
    closed=False,
):
    """Move, tangent-align, and optionally bank `target` along a 3D Bezier/Catmull-Rom spline."""
    ctx.scene.names(target)
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise ValueError("points must contain at least 2 3D coordinates")
    clean_pts = [_req_vec3(p, f"points[{i}]") for i, p in enumerate(points)]
    sf = _req_int(start_frame, "start_frame", 0, 1_000_000)
    ef = _req_int(end_frame, "end_frame", 1, 1_000_000)
    if ef <= sf:
        raise ValueError(f"end_frame ({ef}) must be > start_frame ({sf})")
    align = _req_bool(align_tangent, "align_tangent")
    if forward_axis not in _FORWARD_AXES:
        raise ValueError(f"forward_axis must be one of {', '.join(_FORWARD_AXES)}, got {forward_axis!r}")
    bank = _req_float(bank_strength, "bank_strength", -20.0, 20.0)
    is_closed = _req_bool(closed, "closed")

    spline_kind = (
        "cubic_bezier"
        if (not is_closed and len(clean_pts) >= 4 and (len(clean_pts) - 1) % 3 == 0)
        else "catmull_rom"
    )
    track = {
        "target": target,
        "points": clean_pts,
        "spline_kind": spline_kind,
        "start_frame": sf,
        "end_frame": ef,
        "align_tangent": align,
        "forward_axis": forward_axis,
        "bank_strength": bank,
        "closed": is_closed,
    }
    _ensure_motion(ctx).setdefault("path_follow_tracks", []).append(track)
    return {"type": "animate_path_follow", **track}


@command("lookdev")
def loop_animation(
    ctx,
    mode="cycle",
    cycles=2.0,
    start_frame=None,
    end_frame=None,
    target=None,
    enabled=True,
):
    """Seamlessly cycle, ping-pong, or cumulatively offset timeline motion."""
    if mode not in _LOOP_MODES:
        raise ValueError(f"mode must be one of {', '.join(_LOOP_MODES)}, got {mode!r}")
    cyc = _req_float(cycles, "cycles", 0.1, 100.0)
    sf = None if start_frame is None else _req_int(start_frame, "start_frame", 0, 1_000_000)
    ef = None if end_frame is None else _req_int(end_frame, "end_frame", 1, 1_000_000)
    if sf is not None and ef is not None and ef <= sf:
        raise ValueError(f"end_frame ({ef}) must be > start_frame ({sf})")
    if target is not None:
        ctx.scene.names(target)
    en = _req_bool(enabled, "enabled")

    cfg = {
        "mode": mode,
        "cycles": cyc,
        "start_frame": sf,
        "end_frame": ef,
        "target": target,
        "enabled": en,
    }
    _ensure_motion(ctx)["loop"] = cfg
    return {"type": "loop_animation", **cfg}


@command("lookdev")
def add_motion_blur(
    ctx,
    shutter_angle_deg=180.0,
    samples=5,
    position="center",
    enabled=True,
):
    """Configure shutter angle, sample count, and shutter phase for multi-subframe motion blur."""
    shutter = _req_float(shutter_angle_deg, "shutter_angle_deg", 0.0, 720.0)
    n_samples = _req_int(samples, "samples", 1, 32)
    if position not in _SHUTTER_POSITIONS:
        raise ValueError(f"position must be one of {', '.join(_SHUTTER_POSITIONS)}, got {position!r}")
    en = _req_bool(enabled, "enabled")

    cfg = {
        "shutter_angle_deg": shutter,
        "samples": n_samples,
        "position": position,
        "enabled": en,
    }
    _ensure_motion(ctx)["motion_blur"] = cfg
    return {"type": "add_motion_blur", **cfg}
