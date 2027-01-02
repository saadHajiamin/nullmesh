"""Motion primitives (easing, camera/part tracks) and FFmpeg raw RGB24 video piping."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .registry import NullMeshError
from .render_backend import resolve_dims
from .selectors import axis_index

EASING_CURVES = (
    "linear",
    "ease_in",
    "ease_out",
    "ease_in_out",
    "cubic_in_out",
    "bounce",
    "spring",
)


def default_motion() -> dict:
    return {
        "easing": "ease_in_out",
        "camera_track": None,
        "part_tracks": [],
    }


def _ensure_motion(ctx) -> dict:
    if not hasattr(ctx, "motion") or ctx.motion is None:
        ctx.motion = default_motion()
    return ctx.motion


def _require_vec3(value, label: str) -> list[float]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)
    ):
        raise NullMeshError(f"{label} must be a 3-number tuple/list, got {value!r}")
    return [float(value[0]), float(value[1]), float(value[2])]


def _require_finite(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise NullMeshError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def _require_frames(frames, label: str = "frames") -> int:
    if isinstance(frames, bool) or not isinstance(frames, int) or not (1 <= frames <= 3600):
        raise NullMeshError(f"{label} must be an integer between 1 and 3600, got {frames!r}")
    return frames


def _require_window(start_t, end_t) -> tuple[float, float]:
    s = _require_finite(start_t, "start_t")
    e = _require_finite(end_t, "end_t")
    if not (0.0 <= s < e <= 1.0):
        raise NullMeshError(f"start_t/end_t must satisfy 0.0 <= start_t < end_t <= 1.0, got ({s}, {e})")
    return s, e


def ease(t: float, curve: str = "ease_in_out") -> float:
    """Evaluate normalized easing curve for `t` clamped to `[0, 1]`."""
    x = max(0.0, min(1.0, float(t)))
    if curve == "linear":
        return x
    if curve == "ease_in":
        return x * x
    if curve == "ease_out":
        return 1.0 - (1.0 - x) * (1.0 - x)
    if curve == "ease_in_out":
        if x < 0.5:
            return 2.0 * x * x
        return 1.0 - ((-2.0 * x + 2.0) ** 2) * 0.5
    if curve == "cubic_in_out":
        if x < 0.5:
            return 4.0 * x * x * x
        return 1.0 - ((-2.0 * x + 2.0) ** 3) * 0.5
    if curve == "bounce":
        n1 = 7.5625
        d1 = 2.75
        if x < 1.0 / d1:
            return n1 * x * x
        if x < 2.0 / d1:
            x -= 1.5 / d1
            return n1 * x * x + 0.75
        if x < 2.5 / d1:
            x -= 2.25 / d1
            return n1 * x * x + 0.9375
        x -= 2.625 / d1
        return n1 * x * x + 0.984375
    if curve == "spring":
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        return 1.0 - math.exp(-6.5 * x) * math.cos(x * math.pi * 4.0)
    raise NullMeshError(f"unknown easing curve {curve!r}; available: {', '.join(EASING_CURVES)}")


def catmull_rom(points: list[list[float]], u: float) -> list[float]:
    """Piecewise Catmull-Rom spline position across `points` for `u` in `[0, 1]`."""
    n = len(points)
    if n == 1:
        return list(points[0])
    x = max(0.0, min(1.0, float(u)))
    if x == 1.0:
        return list(points[-1])
    seg_f = x * (n - 1)
    i = min(int(seg_f), n - 2)
    t = seg_f - i
    t2 = t * t
    t3 = t2 * t

    p0 = points[max(0, i - 1)]
    p1 = points[i]
    p2 = points[i + 1]
    p3 = points[min(n - 1, i + 2)]
    out = []
    for k in range(3):
        val = 0.5 * (
            (2.0 * p1[k])
            + (-p0[k] + p2[k]) * t
            + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
            + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3
        )
        out.append(val)
    return out


def set_easing(ctx, curve: str = "ease_in_out") -> None:
    if not isinstance(curve, str) or curve not in EASING_CURVES:
        raise NullMeshError(f"unknown easing curve {curve!r}; available: {', '.join(EASING_CURVES)}")
    _ensure_motion(ctx)["easing"] = curve


def orbit_camera(
    ctx,
    radius=None,
    elevation_deg: float = 25.0,
    start_deg: float = 0.0,
    end_deg: float = 360.0,
    frames: int = 36,
) -> None:
    if radius is not None:
        r = _require_finite(radius, "radius")
        if r <= 0.0:
            raise NullMeshError(f"radius must be positive, got {r!r}")
    else:
        r = None
    el = _require_finite(elevation_deg, "elevation_deg")
    if not (-89.0 <= el <= 89.0):
        raise NullMeshError(f"elevation_deg must be between -89 and 89, got {el!r}")
    s_deg = _require_finite(start_deg, "start_deg")
    e_deg = _require_finite(end_deg, "end_deg")
    n_frames = _require_frames(frames)
    _ensure_motion(ctx)["camera_track"] = {
        "type": "orbit",
        "radius": r,
        "elevation_deg": el,
        "start_deg": s_deg,
        "end_deg": e_deg,
        "frames": n_frames,
    }


def flythrough_path(ctx, points, look_at=None, frames: int = 36) -> None:
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise NullMeshError("flythrough_path requires at least 2 3D points")
    clean_pts = [_require_vec3(p, f"points[{i}]") for i, p in enumerate(points)]
    tgt = None if look_at is None else _require_vec3(look_at, "look_at")
    n_frames = _require_frames(frames)
    _ensure_motion(ctx)["camera_track"] = {
        "type": "flythrough",
        "points": clean_pts,
        "look_at": tgt,
        "frames": n_frames,
    }


def assemble_parts(
    ctx,
    target: str = "all",
    axis: str = "z",
    distance=None,
    start_t: float = 0.0,
    end_t: float = 0.8,
) -> None:
    ctx.scene.names(target)  # validates target exists
    axis_index(axis)
    dist = None if distance is None else _require_finite(distance, "distance")
    s, e = _require_window(start_t, end_t)
    _ensure_motion(ctx)["part_tracks"].append(
        {
            "type": "assemble",
            "target": target,
            "axis": axis,
            "distance": dist,
            "start_t": s,
            "end_t": e,
        }
    )


def animate_spin(
    ctx,
    target: str,
    axis: str = "z",
    degrees: float = 360.0,
    start_t: float = 0.0,
    end_t: float = 1.0,
) -> None:
    ctx.scene.names(target)
    axis_index(axis)
    deg = _require_finite(degrees, "degrees")
    s, e = _require_window(start_t, end_t)
    _ensure_motion(ctx)["part_tracks"].append(
        {
            "type": "spin",
            "target": target,
            "axis": axis,
            "degrees": deg,
            "start_t": s,
            "end_t": e,
        }
    )


def _rotate_vec_rodrigues(v: list[float], axis_u: tuple[float, float, float], angle_rad: float) -> list[float]:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    kx, ky, kz = axis_u
    vx, vy, vz = v
    dot = kx * vx + ky * vy + kz * vz
    cx = ky * vz - kz * vy
    cy = kz * vx - kx * vz
    cz = kx * vy - ky * vx
    return [
        vx * c + cx * s + kx * dot * (1.0 - c),
        vy * c + cy * s + ky * dot * (1.0 - c),
        vz * c + cz * s + kz * dot * (1.0 - c),
    ]


def _rotate_part_about_pivot(
    scene, part_name: str, pivot: list[float], axis_vec: tuple[float, float, float], angle_deg: float
) -> None:
    if abs(angle_deg) <= 1e-9:
        return
    ln = math.sqrt(axis_vec[0] ** 2 + axis_vec[1] ** 2 + axis_vec[2] ** 2)
    if ln <= 1e-12:
        return
    axis_u = (axis_vec[0] / ln, axis_vec[1] / ln, axis_vec[2] / ln)
    rad = math.radians(angle_deg)
    mesh = scene.get_mesh(part_name)
    px, py, pz = pivot
    new_pos = []
    for p in mesh["positions"]:
        rel = [p[0] - px, p[1] - py, p[2] - pz]
        rot = _rotate_vec_rodrigues(rel, axis_u, rad)
        new_pos.append([rot[0] + px, rot[1] + py, rot[2] + pz])
    scene.set_mesh(
        part_name,
        new_pos,
        mesh["faces"],
        mesh["uvs"] or None,
        mesh["vertex_colors"] or None,
        mesh["vertex_ao"] or None,
        mesh["edge_wear"] or None,
        mesh.get("face_materials") or None,
    )


def _norm3(v: list[float], fallback: tuple[float, float, float] = (0.5, -0.7, 0.4)) -> list[float]:
    ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if ln <= 1e-12:
        fl = math.sqrt(fallback[0] ** 2 + fallback[1] ** 2 + fallback[2] ** 2)
        return [fallback[0] / fl, fallback[1] / fl, fallback[2] / fl]
    return [v[0] / ln, v[1] / ln, v[2] / ln]


def _vcross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _vdot(a: list[float], b: list[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _rot_between(v: list[float], from_u: list[float], to_u: list[float]) -> list[float]:
    f = _norm3(from_u, (0.0, 1.0, 0.0))
    t = _norm3(to_u, (0.0, 1.0, 0.0))
    dot = max(-1.0, min(1.0, _vdot(f, t)))
    if dot > 1.0 - 1e-8:
        return list(v)
    if dot < -1.0 + 1e-8:
        ref = [1.0, 0.0, 0.0] if abs(f[0]) < 0.8 else [0.0, 1.0, 0.0]
        ortho = _norm3(_vcross(f, ref), (1.0, 0.0, 0.0))
        d = _vdot(ortho, v)
        return [2.0 * d * ortho[k] - v[k] for k in range(3)]
    ax_u = _norm3(_vcross(f, t), (0.0, 0.0, 1.0))
    ang = math.acos(dot)
    return _rotate_vec_rodrigues(v, (ax_u[0], ax_u[1], ax_u[2]), ang)


def _rot_euler_xyz(v: list[float], deg_xyz: list[float]) -> list[float]:
    rx, ry, rz = math.radians(deg_xyz[0]), math.radians(deg_xyz[1]), math.radians(deg_xyz[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    x, y, z = v
    y, z = y * cx - z * sx, y * sx + z * cx
    x, z = x * cy + z * sy, -x * sy + z * cy
    x, y = x * cz - y * sz, x * sz + y * cz
    return [x, y, z]


def eval_curve_path(points: list[list[float]], u: float, closed: bool = False) -> list[float]:
    """Evaluate piecewise cubic Bezier (`4` or `3k+1` points) or Catmull-Rom spline at `u`."""
    n = len(points)
    if n == 0:
        return [0.0, 0.0, 0.0]
    if n == 1:
        return list(points[0])
    x = (float(u) % 1.0) if closed else max(0.0, min(1.0, float(u)))
    if not closed and n >= 4 and (n - 1) % 3 == 0:
        n_segs = (n - 1) // 3
        seg_f = x * n_segs
        si = min(int(seg_f), n_segs - 1)
        tt = seg_f - si
        om = 1.0 - tt
        p0, p1, p2, p3 = points[si * 3], points[si * 3 + 1], points[si * 3 + 2], points[si * 3 + 3]
        return [
            (om ** 3) * p0[k]
            + 3.0 * (om ** 2) * tt * p1[k]
            + 3.0 * om * (tt ** 2) * p2[k]
            + (tt ** 3) * p3[k]
            for k in range(3)
        ]
    if closed and n >= 3:
        pts_loop = list(points)
        seg_f = x * n
        i = int(seg_f) % n
        tt = seg_f - math.floor(seg_f)
        t2, t3 = tt * tt, tt * tt * tt
        p0 = pts_loop[(i - 1) % n]
        p1 = pts_loop[i]
        p2 = pts_loop[(i + 1) % n]
        p3 = pts_loop[(i + 2) % n]
        return [
            0.5
            * (
                (2.0 * p1[k])
                + (-p0[k] + p2[k]) * tt
                + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3
            )
            for k in range(3)
        ]
    return catmull_rom(points, x)


def _bezier_ease_2d(u_raw: float, handle_out=None, handle_in=None) -> float:
    x_tgt = max(0.0, min(1.0, float(u_raw)))
    if x_tgt <= 0.0:
        return 0.0
    if x_tgt >= 1.0:
        return 1.0
    x1, y1 = (
        (max(0.0, min(1.0, float(handle_out[0]))), float(handle_out[1]))
        if isinstance(handle_out, (list, tuple)) and len(handle_out) == 2
        else (0.25, 0.25)
    )
    x2, y2 = (
        (max(0.0, min(1.0, float(handle_in[0]))), float(handle_in[1]))
        if isinstance(handle_in, (list, tuple)) and len(handle_in) == 2
        else (0.75, 0.75)
    )
    # Solve cubic Bezier X(s) = 3*(1-s)^2*s*x1 + 3*(1-s)*s^2*x2 + s^3 = x_tgt via bisection.
    lo, hi = 0.0, 1.0
    s = x_tgt
    for _ in range(28):
        om = 1.0 - s
        bx = 3.0 * om * om * s * x1 + 3.0 * om * s * s * x2 + s * s * s
        if abs(bx - x_tgt) < 1e-7:
            break
        if bx < x_tgt:
            lo = s
        else:
            hi = s
        s = 0.5 * (lo + hi)
    om = 1.0 - s
    return 3.0 * om * om * s * y1 + 3.0 * om * s * s * y2 + s * s * s


def _interp_scalar(v0: float, v1: float, u_raw: float, interp: str, handle_in=None, handle_out=None) -> float:
    if interp == "constant":
        return v0
    if interp == "linear":
        w = max(0.0, min(1.0, u_raw))
        return v0 + (v1 - v0) * w
    if interp == "bezier":
        w = _bezier_ease_2d(u_raw, handle_out, handle_in)
        return v0 + (v1 - v0) * w
    w = ease(u_raw, interp if interp in EASING_CURVES else "ease_in_out")
    return v0 + (v1 - v0) * w


def _interp_value(v0, v1, u_raw: float, interp: str, handle_in=None, handle_out=None):
    if isinstance(v0, (list, tuple)) and isinstance(v1, (list, tuple)) and len(v0) == len(v1):
        if interp == "constant":
            return [float(c) for c in v0]
        if interp == "linear":
            w = max(0.0, min(1.0, u_raw))
            return [float(v0[k]) + (float(v1[k]) - float(v0[k])) * w for k in range(len(v0))]
        if interp == "bezier":
            if (
                isinstance(handle_out, (list, tuple))
                and isinstance(handle_in, (list, tuple))
                and len(handle_out) == len(v0)
                and len(handle_in) == len(v0)
                and len(v0) != 2
            ):
                x = max(0.0, min(1.0, u_raw))
                om = 1.0 - x
                out = []
                for k in range(len(v0)):
                    a, b = float(v0[k]), float(v1[k])
                    p1, p2 = float(handle_out[k]), float(handle_in[k])
                    out.append((om ** 3) * a + 3.0 * (om ** 2) * x * p1 + 3.0 * om * (x ** 2) * p2 + (x ** 3) * b)
                return out
            w = _bezier_ease_2d(u_raw, handle_out, handle_in)
            return [float(v0[k]) + (float(v1[k]) - float(v0[k])) * w for k in range(len(v0))]
        w = ease(u_raw, interp if interp in EASING_CURVES else "ease_in_out")
        return [float(v0[k]) + (float(v1[k]) - float(v0[k])) * w for k in range(len(v0))]
    return _interp_scalar(float(v0), float(v1), u_raw, interp, handle_in, handle_out)


def _eval_keyframe_series(series: list[dict], cur_frame: float):
    ordered = sorted(series, key=lambda kf: float(kf["frame"]))
    if cur_frame <= float(ordered[0]["frame"]):
        return ordered[0]["value"]
    if cur_frame >= float(ordered[-1]["frame"]):
        return ordered[-1]["value"]
    for i in range(len(ordered) - 1):
        k0, k1 = ordered[i], ordered[i + 1]
        f0, f1 = float(k0["frame"]), float(k1["frame"])
        if f0 <= cur_frame <= f1:
            span = max(f1 - f0, 1e-9)
            u_raw = (cur_frame - f0) / span
            return _interp_value(
                k0["value"],
                k1["value"],
                u_raw,
                str(k0.get("interpolation", "ease_in_out")),
                handle_in=k1.get("handle_in"),
                handle_out=k0.get("handle_out"),
            )
    return ordered[-1]["value"]


def _apply_camera_rig(scene, rig: dict, fallback_center: list[float]) -> None:
    preset = str(rig.get("preset", "3/4_hero"))
    target_part = str(rig.get("target_part", "all"))
    pos = rig.get("position")
    tgt = rig.get("target")
    if pos is not None:
        look_pt = list(tgt) if tgt is not None else list(fallback_center)
        scene.frame_camera(preset, target_part, [float(v) for v in pos], [float(v) for v in look_pt], 0.68)
    else:
        scene.frame_camera(preset, target_part, None, None if tgt is None else [float(v) for v in tgt], 0.68)
    if rig.get("focal_length_mm") is not None:
        scene.set_focal_length(float(rig["focal_length_mm"]))
    cam_ext: dict = {}
    if rig.get("aperture_fstop") is not None:
        cam_ext["aperture_fstop"] = float(rig["aperture_fstop"])
    if rig.get("dof_enabled") is not None:
        cam_ext["dof_enabled"] = bool(rig["dof_enabled"])
    if rig.get("focus_target") is not None:
        cam_ext["focus_target"] = str(rig["focus_target"])
    if rig.get("focus_distance") is not None:
        cam_ext["focus_distance"] = float(rig["focus_distance"])
    if rig.get("ortho") is not None:
        cam_ext["ortho"] = bool(rig["ortho"])
    if cam_ext:
        scene.set_camera_ext(json.dumps(cam_ext))


def _load_extra_safe(scene) -> dict:
    try:
        raw = scene.get_extra_json()
        data = json.loads(raw) if raw else {}
    except (ValueError, AttributeError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def _remap_loop_time(t: float, loop_cfg: dict | None, tl_start: float, tl_end: float) -> tuple[float, int, str | None, str | None]:
    if not isinstance(loop_cfg, dict) or not loop_cfg.get("enabled", True):
        return float(t), 0, None, None
    mode = str(loop_cfg.get("mode", "cycle"))
    cycles = max(1e-6, float(loop_cfg.get("cycles", 1.0)))
    lp_s = tl_start if loop_cfg.get("start_frame") is None else float(loop_cfg["start_frame"])
    lp_e = tl_end if loop_cfg.get("end_frame") is None else float(loop_cfg["end_frame"])
    tl_span = max(tl_end - tl_start, 1e-6)
    cur_f = tl_start + tl_span * float(t)
    lp_span = max(lp_e - lp_s, 1e-6)
    u = max(0.0, min(1.0, (cur_f - lp_s) / lp_span))
    raw = u * cycles
    if mode == "ping_pong":
        cycle_idx = int(math.floor(raw / 2.0))
        u_rem = 1.0 - abs((raw % 2.0) - 1.0)
    elif mode == "offset":
        cycle_idx = int(math.floor(raw))
        u_rem = raw - cycle_idx
        if u >= 1.0 and u_rem <= 1e-12 and cycle_idx > 0:
            u_rem = 1.0
            cycle_idx -= 1
    else:  # cycle
        cycle_idx = int(math.floor(raw))
        u_rem = raw % 1.0
        if u >= 1.0 and u_rem <= 1e-12 and cycle_idx > 0:
            u_rem = 0.0
    rem_f = lp_s + u_rem * lp_span
    t_eff = max(0.0, min(1.0, (rem_f - tl_start) / tl_span))
    return t_eff, cycle_idx, mode, loop_cfg.get("target")


def _blend_rgb24_py(frames: list[bytes]) -> bytes:
    n = len(frames)
    length = len(frames[0])
    acc = [0] * length
    for buf in frames:
        for i in range(length):
            acc[i] += buf[i]
    out = bytearray(length)
    half = n // 2
    for i in range(length):
        out[i] = min(255, (acc[i] + half) // n)
    return bytes(out)


def _blend_rgb24(frames: list[bytes]) -> bytes:
    if len(frames) == 1:
        return frames[0]
    try:
        from ._nullmesh import blend_rgb24_frames

        return blend_rgb24_frames(frames)
    except (ImportError, AttributeError):
        return _blend_rgb24_py(frames)


def evaluate_frame_scene(state, t: float, elevation_deg: float = 25.0):
    """Build a pure cloned Scene for normalized time `t` in `[0, 1]` without mutating `state`."""
    base_payload = json.loads(state.scene.export_render_payload_json())
    base_center = base_payload["scene_center"]
    base_radius = max(float(base_payload["scene_radius"]), 1e-4)
    base_cam = base_payload["camera"]
    base_eye = base_cam.get("position", base_cam["eye"])
    base_target = base_cam["target"]
    base_dist = math.sqrt(sum((base_eye[k] - base_target[k]) ** 2 for k in range(3)))

    motion = _ensure_motion(state)
    curve = motion.get("easing", "ease_in_out")

    # 1. Timeline & optional loop remapping.
    tl = motion.get("timeline") or {}
    tl_start = float(tl.get("start_frame", 1))
    tl_end = float(tl.get("end_frame", 120))
    if tl_end <= tl_start:
        tl_end = tl_start + 1.0
    t_loop, cycle_idx, loop_mode, loop_target = _remap_loop_time(t, motion.get("loop"), tl_start, tl_end)
    t_global = t if loop_target is not None else t_loop
    cur_frame = tl_start + (tl_end - tl_start) * t_global

    def _target_t(tgt_name: str | None) -> tuple[float, int]:
        if loop_mode is not None and loop_target is not None:
            if tgt_name == loop_target or (isinstance(tgt_name, str) and tgt_name.startswith(f"{loop_target}.")):
                return t_loop, cycle_idx
            return float(t), 0
        return t_global, cycle_idx

    # 2. Clone scene atomically.
    frame_scene = state.scene.copy()
    extra = _load_extra_safe(frame_scene)

    # 3. Apply static visibility & visibility_tracks natively via Scene.set_visibility.
    vis_state: dict[str, bool] = {}
    for pname, flags in (extra.get("visibility") or {}).items():
        if isinstance(flags, dict) and "render" in flags:
            vis_state[pname] = bool(flags["render"])
    vis_tracks = motion.get("visibility_tracks") or []
    if vis_tracks and hasattr(frame_scene, "set_visibility"):
        existing_all = set(frame_scene.names("all")) if len(frame_scene) > 0 else set()
        per_target: dict[str, list[dict]] = {}
        for tr in vis_tracks:
            per_target.setdefault(str(tr["target"]), []).append(tr)
        for tgt_name, events in per_target.items():
            t_cur, _ = _target_t(tgt_name)
            f_cur = tl_start + (tl_end - tl_start) * t_cur
            active_vis = None
            for ev in sorted(events, key=lambda e: float(e["frame"])):
                ev_f = float(ev["frame"])
                ev_end = ev.get("end_frame")
                if f_cur >= ev_f:
                    if ev_end is not None and f_cur > float(ev_end):
                        active_vis = not bool(ev["visible"])
                    else:
                        active_vis = bool(ev["visible"])
            if active_vis is not None:
                matched = [n for n in existing_all if n == tgt_name or n.startswith(f"{tgt_name}.")]
                if tgt_name == "all":
                    matched = list(existing_all)
                for pname in matched:
                    vis_state[pname] = active_vis
        for pname, is_vis in vis_state.items():
            if pname in existing_all:
                frame_scene.set_visibility(pname, render=is_vis)

    # 4. Apply morph_tracks vertex blending.
    morph_store = extra.get("morph_targets") or {}
    morph_tracks = motion.get("morph_tracks") or []
    morph_existing = set(frame_scene.names("all")) if (morph_tracks and len(frame_scene) > 0) else set()
    for mtr in morph_tracks:
        t_cur, _ = _target_t(mtr.get("target"))
        f_cur = tl_start + (tl_end - tl_start) * t_cur
        s_f = float(mtr.get("start_frame", tl_start))
        e_f = float(mtr.get("end_frame", tl_end))
        u_m = max(0.0, min(1.0, (f_cur - s_f) / max(e_f - s_f, 1e-9)))
        m_curve = mtr.get("easing") or curve
        w_m = ease(u_m, m_curve)
        w0 = float(mtr.get("start_weight", 0.0))
        w1 = float(mtr.get("end_weight", 1.0))
        weight = w0 + (w1 - w0) * w_m
        mdata = morph_store.get(mtr.get("morph_id"))
        pname = mtr.get("target")
        if not isinstance(mdata, dict) or not pname:
            continue
        base_pos = mdata.get("base_positions")
        tgt_pos = mdata.get("target_positions")
        if not base_pos or not tgt_pos or len(base_pos) != len(tgt_pos):
            continue
        if pname not in morph_existing:
            continue
        mesh = frame_scene.get_mesh(pname)
        if len(mesh["positions"]) != len(base_pos):
            continue
        blended = [
            [base_pos[i][k] + (tgt_pos[i][k] - base_pos[i][k]) * weight for k in range(3)]
            for i in range(len(base_pos))
        ]
        fm = mesh.get("face_materials") or None
        frame_scene.set_mesh(
            pname,
            blended,
            mesh["faces"],
            mesh["uvs"] or None,
            mesh["vertex_colors"] or None,
            mesh["vertex_ao"] or None,
            mesh["edge_wear"] or None,
            fm,
        )

    # 5. Apply part animation tracks deterministically on the clone.
    for track in motion.get("part_tracks", []):
        kind = track["type"]
        t_cur, c_idx = _target_t(track.get("target"))
        s, e = track["start_t"], track["end_t"]
        local = max(0.0, min(1.0, (t_cur - s) / (e - s)))
        eased = ease(local, curve)
        ax = axis_index(track["axis"])

        if kind == "assemble":
            rem = 1.0 - eased
            if abs(rem) <= 1e-12:
                continue
            base_dist_off = (
                float(track["distance"]) if track["distance"] is not None else base_radius * 1.5
            )
            matched = frame_scene.names(track["target"])
            for idx, part_name in enumerate(matched):
                # Stagger multi-part assemblies so parts visibly converge into rest positions.
                scale = 1.0 if len(matched) == 1 else (0.5 + 0.5 * idx)
                delta = [0.0, 0.0, 0.0]
                delta[ax] = base_dist_off * scale * rem
                frame_scene.translate(delta[0], delta[1], delta[2], part_name)
        elif kind == "spin":
            off_deg = (float(track["degrees"]) * c_idx) if loop_mode == "offset" else 0.0
            angle = float(track["degrees"]) * eased + off_deg
            if abs(angle) <= 1e-12:
                continue
            rot = [0.0, 0.0, 0.0]
            rot[ax] = angle
            frame_scene.rotate(rot[0], rot[1], rot[2], track["target"])

    # Float / hover sinusoidal tracks.
    for track in motion.get("float_tracks", []):
        t_cur, _ = _target_t(track.get("target", "all"))
        s, e = float(track.get("start_t", 0.0)), float(track.get("end_t", 1.0))
        local = max(0.0, min(1.0, (t_cur - s) / max(e - s, 1e-9)))
        amp = float(track.get("amplitude", 0.15))
        cycles = float(track.get("cycles", 1.0))
        phase_rad = math.radians(float(track.get("phase_deg", 0.0)))
        ax = axis_index(track.get("axis", "z"))
        offset = amp * math.sin(local * cycles * 2.0 * math.pi + phase_rad)
        if abs(offset) > 1e-12:
            delta = [0.0, 0.0, 0.0]
            delta[ax] = offset
            frame_scene.translate(delta[0], delta[1], delta[2], track.get("target", "all"))

    # Bipedal walk cycle tracks (root forward motion + limb swing about pivots + subtle bob).
    for track in motion.get("walk_tracks", []):
        t_cur, c_idx = _target_t(track.get("target", "all"))
        s, e = float(track.get("start_t", 0.0)), float(track.get("end_t", 1.0))
        local = max(0.0, min(1.0, (t_cur - s) / max(e - s, 1e-9)))
        target = track.get("target", "all")
        dist = float(track.get("distance", 0.0))
        ax = axis_index(track.get("axis", "y"))
        steps = float(track.get("steps", 2.0))
        swing_deg = float(track.get("swing_deg", 28.0))
        bob_amp = float(track.get("bob_amp", 0.03))
        phase = local * steps * math.pi
        swing = math.sin(phase) * swing_deg
        perp_axis = (1.0, 0.0, 0.0) if ax == 1 else (0.0, -1.0, 0.0) if ax == 0 else (1.0, 0.0, 0.0)

        matched = frame_scene.names(target)
        for part_name in matched:
            low = part_name.lower()
            sgn = 0.0
            if any(tok in low for tok in ("left_leg", "leg_l", "thigh_l", "shin_l", "left_thigh")):
                sgn = 1.0
            elif any(tok in low for tok in ("right_leg", "leg_r", "thigh_r", "shin_r", "right_thigh")):
                sgn = -1.0
            elif any(tok in low for tok in ("left_arm", "arm_l", "upper_arm_l", "forearm_l")):
                sgn = -0.8
            elif any(tok in low for tok in ("right_arm", "arm_r", "upper_arm_r", "forearm_r")):
                sgn = 0.8
            if sgn != 0.0 and abs(swing) > 1e-9:
                meta = frame_scene.get_part_meta(part_name)
                pivot = meta.get("pivot")
                if pivot is None:
                    lo, hi = frame_scene.bounds(part_name)
                    pivot = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, hi[2]]
                _rotate_part_about_pivot(frame_scene, part_name, pivot, perp_axis, sgn * swing)

        root_delta = [0.0, 0.0, 0.0]
        extra_dist = (dist * c_idx) if loop_mode == "offset" else 0.0
        root_delta[ax] = dist * local + extra_dist
        root_delta[2] += abs(math.sin(phase)) * bob_amp
        if any(abs(v) > 1e-12 for v in root_delta):
            frame_scene.translate(root_delta[0], root_delta[1], root_delta[2], target)

    # Idle breathing tracks (chest/torso scale pulse).
    for track in motion.get("breathe_tracks", []):
        t_cur, _ = _target_t(track.get("target", "all"))
        s, e = float(track.get("start_t", 0.0)), float(track.get("end_t", 1.0))
        local = max(0.0, min(1.0, (t_cur - s) / max(e - s, 1e-9)))
        amp = float(track.get("amplitude", 0.04))
        cycles = float(track.get("cycles", 1.0))
        pulse = math.sin(local * cycles * 2.0 * math.pi)
        s_xy = max(0.5, 1.0 + amp * pulse)
        s_z = max(0.5, 1.0 + amp * 0.45 * pulse)
        target = track.get("target", "all")
        matched = frame_scene.names(target)
        chest_parts = [n for n in matched if any(tok in n.lower() for tok in ("torso", "chest", "body"))]
        to_scale = chest_parts if chest_parts else matched
        for p_name in to_scale:
            frame_scene.scale(s_xy, s_xy, s_z, p_name)

    # Kinetic wave tile grid tracks.
    for track in motion.get("kinetic_wave_tracks", []):
        t_cur, _ = _target_t(track.get("target", "all"))
        s, e = float(track.get("start_t", 0.0)), float(track.get("end_t", 1.0))
        local = max(0.0, min(1.0, (t_cur - s) / max(e - s, 1e-9)))
        amp = float(track.get("amplitude", 0.25))
        wavelength = max(float(track.get("wavelength", 2.0)), 1e-4)
        cycles = float(track.get("cycles", 1.0))
        direction = track.get("direction", [1.0, 0.0])
        dx_d, dy_d = float(direction[0]), float(direction[1])
        d_len = math.sqrt(dx_d * dx_d + dy_d * dy_d)
        if d_len > 1e-9:
            dx_d /= d_len
            dy_d /= d_len
        else:
            dx_d, dy_d = 1.0, 0.0
        tiles = track.get("tiles") or frame_scene.names(track.get("target", "all"))
        phase_t = local * cycles * 2.0 * math.pi
        for tile_name in tiles:
            lo, hi = frame_scene.bounds(tile_name)
            cx = (lo[0] + hi[0]) * 0.5
            cy = (lo[1] + hi[1]) * 0.5
            proj = cx * dx_d + cy * dy_d
            # Subtract the t=0 baked wave height so amplitude stays A instead of 2A -> 0 pulsation.
            dz0 = amp * math.sin((proj / wavelength) * 2.0 * math.pi)
            dz = amp * math.sin((proj / wavelength) * 2.0 * math.pi - phase_t) - dz0
            if abs(dz) > 1e-12:
                frame_scene.translate(0.0, 0.0, dz, tile_name)

    # 6. Apply path_follow_tracks (position + tangent alignment + curvature banking roll).
    axis_vecs = {
        "x": [1.0, 0.0, 0.0], "-x": [-1.0, 0.0, 0.0],
        "y": [0.0, 1.0, 0.0], "-y": [0.0, -1.0, 0.0],
        "z": [0.0, 0.0, 1.0], "-z": [0.0, 0.0, -1.0],
    }
    for pf in motion.get("path_follow_tracks") or []:
        tgt_name = pf.get("target")
        pts = pf.get("points") or []
        if not tgt_name or len(pts) < 2:
            continue
        t_cur, _ = _target_t(tgt_name)
        f_cur = tl_start + (tl_end - tl_start) * t_cur
        s_f = float(pf.get("start_frame", tl_start))
        e_f = float(pf.get("end_frame", tl_end))
        u_pf = max(0.0, min(1.0, (f_cur - s_f) / max(e_f - s_f, 1e-9)))
        closed = bool(pf.get("closed", False))
        p_now = eval_curve_path(pts, u_pf, closed=closed)
        eps = 1e-3
        if closed:
            p_prev = eval_curve_path(pts, (u_pf - eps) % 1.0, closed=True)
            p_next = eval_curve_path(pts, (u_pf + eps) % 1.0, closed=True)
            tang = _norm3([p_next[k] - p_prev[k] for k in range(3)], (0.0, 1.0, 0.0))
            accel = [p_next[k] - 2.0 * p_now[k] + p_prev[k] for k in range(3)]
        elif u_pf < eps:
            p1 = eval_curve_path(pts, min(1.0, u_pf + eps), closed=False)
            p2 = eval_curve_path(pts, min(1.0, u_pf + 2.0 * eps), closed=False)
            tang = _norm3([p1[k] - p_now[k] for k in range(3)], (0.0, 1.0, 0.0))
            accel = [p2[k] - 2.0 * p1[k] + p_now[k] for k in range(3)]
        elif u_pf > 1.0 - eps:
            p1 = eval_curve_path(pts, max(0.0, u_pf - eps), closed=False)
            p2 = eval_curve_path(pts, max(0.0, u_pf - 2.0 * eps), closed=False)
            tang = _norm3([p_now[k] - p1[k] for k in range(3)], (0.0, 1.0, 0.0))
            accel = [p_now[k] - 2.0 * p1[k] + p2[k] for k in range(3)]
        else:
            p_prev = eval_curve_path(pts, u_pf - eps, closed=False)
            p_next = eval_curve_path(pts, u_pf + eps, closed=False)
            tang = _norm3([p_next[k] - p_prev[k] for k in range(3)], (0.0, 1.0, 0.0))
            accel = [p_next[k] - 2.0 * p_now[k] + p_prev[k] for k in range(3)]
        bank_k = float(pf.get("bank_strength", 0.0))
        # Lateral turn cross(T, A).z drives bank roll around tangent.
        turn_z = tang[0] * accel[1] - tang[1] * accel[0]
        bank_rad = math.atan(bank_k * turn_z / (eps * eps) * 0.0025) if abs(bank_k) > 1e-9 else 0.0

        lo, hi = frame_scene.bounds(tgt_name)
        pivot = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
        matched = frame_scene.names(tgt_name)
        if len(matched) == 1:
            mp = frame_scene.get_part_meta(matched[0]).get("pivot")
            if mp is not None:
                pivot = list(mp)
        align_tan = bool(pf.get("align_tangent", True))
        fwd = axis_vecs.get(str(pf.get("forward_axis", "y")), [0.0, 1.0, 0.0])

        if align_tan or abs(bank_rad) > 1e-9:
            for pname in matched:
                mesh = frame_scene.get_mesh(pname)
                new_pos = []
                for p in mesh["positions"]:
                    rel = [p[k] - pivot[k] for k in range(3)]
                    if align_tan:
                        rel = _rot_between(rel, fwd, tang)
                    if abs(bank_rad) > 1e-9:
                        rel = _rotate_vec_rodrigues(rel, (tang[0], tang[1], tang[2]), bank_rad)
                    new_pos.append([rel[k] + p_now[k] for k in range(3)])
                fm = mesh.get("face_materials") or None
                frame_scene.set_mesh(
                    pname,
                    new_pos,
                    mesh["faces"],
                    mesh["uvs"] or None,
                    mesh["vertex_colors"] or None,
                    mesh["vertex_ao"] or None,
                    mesh["edge_wear"] or None,
                    fm,
                )
        else:
            frame_scene.translate(p_now[0] - pivot[0], p_now[1] - pivot[1], p_now[2] - pivot[2], tgt_name)

    # 7. Apply keyframes (transform, material, light, camera).
    kf_list = motion.get("keyframes") or []
    cam_kf_overrides: dict = {}
    light_kf_updates: list[tuple[str, str, object]] = []
    if kf_list:
        grouped: dict[tuple[str, str], list[dict]] = {}
        for kf in kf_list:
            grouped.setdefault((str(kf["target"]), str(kf["property"])), []).append(kf)

        part_xforms: dict[str, dict] = {}
        for (tgt_name, prop), series in grouped.items():
            t_cur, _ = _target_t(tgt_name)
            f_cur = tl_start + (tl_end - tl_start) * t_cur
            val = _eval_keyframe_series(series, f_cur)
            if prop in ("position", "location", "rotation", "scale"):
                part_xforms.setdefault(tgt_name, {})[prop] = val
            elif prop.startswith("material."):
                mfield = prop.split(".", 1)[1]
                if mfield in ("roughness", "metallic", "opacity", "transmission", "clearcoat", "subsurface", "sheen", "wetness", "edge_wear", "grime", "rust", "dust"):
                    val = max(0.0, min(1.0, float(val)))
                elif mfield == "ior":
                    val = max(1.0, min(3.0, float(val)))
                elif mfield == "emissive_strength":
                    val = max(0.0, min(1000.0, float(val)))
                elif mfield in ("base_color", "emissive_color") and isinstance(val, (list, tuple)):
                    val = [max(0.0, min(1.0, float(c))) for c in val]
                frame_scene.set_material_ext(tgt_name, json.dumps({mfield: val}))
            elif prop.startswith("light."):
                lfield = prop.split(".", 1)[1]
                if lfield == "intensity":
                    val = max(0.0, float(val))
                elif lfield == "color" and isinstance(val, (list, tuple)):
                    val = [max(0.0, min(100.0, float(c))) for c in val]
                light_kf_updates.append((tgt_name, lfield, val))
            elif prop.startswith("camera."):
                cfield = prop.split(".", 1)[1]
                cam_kf_overrides[cfield] = val

        for tgt_name, xform in part_xforms.items():
            matched = frame_scene.names(tgt_name)
            lo, hi = frame_scene.bounds(tgt_name)
            pivot = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
            if len(matched) == 1:
                mp = frame_scene.get_part_meta(matched[0]).get("pivot")
                if mp is not None:
                    pivot = list(mp)
            sc = xform.get("scale")
            rot = xform.get("rotation")
            pos_tgt = xform.get("position", xform.get("location"))
            if sc is not None or rot is not None:
                sx, sy, sz = (
                    (max(1e-4, float(sc[0])), max(1e-4, float(sc[1])), max(1e-4, float(sc[2])))
                    if isinstance(sc, (list, tuple))
                    else (max(1e-4, float(sc)), max(1e-4, float(sc)), max(1e-4, float(sc)))
                ) if sc is not None else (1.0, 1.0, 1.0)
                deg = [float(v) for v in rot] if rot is not None else [0.0, 0.0, 0.0]
                for pname in matched:
                    mesh = frame_scene.get_mesh(pname)
                    new_pos = []
                    for p in mesh["positions"]:
                        rel = [(p[0] - pivot[0]) * sx, (p[1] - pivot[1]) * sy, (p[2] - pivot[2]) * sz]
                        if rot is not None:
                            rel = _rot_euler_xyz(rel, deg)
                        new_pos.append([rel[k] + pivot[k] for k in range(3)])
                    fm = mesh.get("face_materials") or None
                    frame_scene.set_mesh(
                        pname,
                        new_pos,
                        mesh["faces"],
                        mesh["uvs"] or None,
                        mesh["vertex_colors"] or None,
                        mesh["vertex_ao"] or None,
                        mesh["edge_wear"] or None,
                        fm,
                    )
            if pos_tgt is not None:
                dx = float(pos_tgt[0]) - pivot[0]
                dy = float(pos_tgt[1]) - pivot[1]
                dz = float(pos_tgt[2]) - pivot[2]
                frame_scene.translate(dx, dy, dz, tgt_name)

        if light_kf_updates:
            sd = json.loads(frame_scene.to_json())
            lights = sd.get("lookdev", {}).get("lights", [])
            if lights:
                for tgt_name, lfield, val in light_kf_updates:
                    low_t = tgt_name.lower()
                    if low_t == "all":
                        matched_l = list(lights)
                    else:
                        matched_l = [
                            l for l in lights
                            if str(l.get("name", "")).lower() == low_t
                            or str(l.get("kind", "")).lower() == low_t
                            or str(l.get("preset", "")).lower() == low_t
                        ]
                        if not matched_l and low_t in ("light", "key", "sun", "0"):
                            matched_l = [lights[0]]
                        elif not matched_l and tgt_name.isdigit():
                            idx = int(tgt_name)
                            if 0 <= idx < len(lights):
                                matched_l = [lights[idx]]
                    for lobj in matched_l:
                        lobj[lfield] = val
                        if lfield == "position":
                            lobj["position_is_relative"] = False
                from ._nullmesh import Scene

                frame_scene = Scene.from_json(json.dumps(sd))

    # 8. Camera selection: camera_switches > camera_track > active_camera > default orbit.
    cam_switches = motion.get("camera_switches") or []
    cameras = motion.get("cameras") or {}
    switched_rig = None
    active_cam_name: str | None = None
    if cam_switches:
        eligible = [m for m in cam_switches if float(m["frame"]) <= cur_frame]
        if eligible:
            latest = max(eligible, key=lambda m: float(m["frame"]))
            active_cam_name = latest.get("camera")
            switched_rig = cameras.get(active_cam_name)

    cam_track = motion.get("camera_track")
    if cam_track is None and motion.get("dolly_zoom") is not None:
        cam_track = {"type": "dolly_zoom", **motion["dolly_zoom"]}

    if switched_rig is not None:
        _apply_camera_rig(frame_scene, switched_rig, base_center)
    elif cam_track is not None:
        u = ease(t_global, curve)
        if cam_track["type"] == "orbit":
            az_deg = cam_track["start_deg"] + (cam_track["end_deg"] - cam_track["start_deg"]) * u
            az = math.radians(az_deg)
            el = math.radians(cam_track["elevation_deg"])
            radius = (
                float(cam_track["radius"])
                if cam_track["radius"] is not None
                else max(base_dist, base_radius * 2.8)
            )
            cx, cy, cz = base_center
            eye = [
                cx + radius * math.sin(az) * math.cos(el),
                cy - radius * math.cos(az) * math.cos(el),
                cz + radius * math.sin(el),
            ]
            frame_scene.frame_camera("3/4_hero", "all", eye, base_center, 0.68)
        elif cam_track["type"] == "flythrough":
            eye = catmull_rom(cam_track["points"], u)
            tgt = cam_track["look_at"] if cam_track["look_at"] is not None else base_center
            frame_scene.frame_camera("3/4_hero", "all", eye, tgt, 0.68)
        elif cam_track["type"] == "dolly_zoom":
            dz = motion.get("dolly_zoom") or cam_track
            s, e = float(dz.get("start_t", 0.0)), float(dz.get("end_t", 1.0))
            u_dz = ease(max(0.0, min(1.0, (t_global - s) / max(e - s, 1e-9))), curve)
            f0 = float(dz.get("start_focal_mm", base_cam.get("focal_length_mm", 50.0)))
            f1 = float(dz.get("end_focal_mm", 85.0))
            focal = max(8.0, min(400.0, f0 + (f1 - f0) * u_dz))
            tgt = dz.get("anchor_target") or base_target
            d0 = float(dz.get("start_dist") or max(base_dist, base_radius * 2.8))
            dist = max(base_radius * 1.05, d0 * (focal / max(f0, 1e-6)))
            dir_vec = dz.get("direction") or _norm3([base_eye[k] - base_target[k] for k in range(3)])
            eye = [tgt[k] + dir_vec[k] * dist for k in range(3)]
            frame_scene.frame_camera("3/4_hero", "all", eye, tgt, 0.68)
            frame_scene.set_focal_length(focal)
    elif motion.get("active_camera") and motion["active_camera"] in cameras:
        active_cam_name = motion["active_camera"]
        _apply_camera_rig(frame_scene, cameras[active_cam_name], base_center)
    else:
        u = ease(t_global, curve)
        az_deg = 38.0 + 360.0 * u
        az = math.radians(az_deg)
        el = math.radians(float(elevation_deg))
        radius = max(base_dist, base_radius * 2.8)
        cx, cy, cz = base_center
        eye = [
            cx + radius * math.sin(az) * math.cos(el),
            cy - radius * math.cos(az) * math.cos(el),
            cz + radius * math.sin(el),
        ]
        frame_scene.frame_camera("3/4_hero", "all", eye, base_center, 0.68)

    # Apply camera keyframes over active rig/track.
    if cam_kf_overrides:
        cur_cam = json.loads(frame_scene.export_render_payload_json())["camera"]
        cur_eye = list(cur_cam.get("position", cur_cam["eye"]))
        cur_tgt = list(cur_cam["target"])
        if "position" in cam_kf_overrides or "target" in cam_kf_overrides:
            new_eye = [float(v) for v in cam_kf_overrides.get("position", cur_eye)]
            new_tgt = [float(v) for v in cam_kf_overrides.get("target", cur_tgt)]
            frame_scene.frame_camera("3/4_hero", "all", new_eye, new_tgt, 0.68)
        if "focal_length_mm" in cam_kf_overrides:
            frame_scene.set_focal_length(max(8.0, min(400.0, float(cam_kf_overrides["focal_length_mm"]))))
        ext_cam = {}
        if "aperture_fstop" in cam_kf_overrides:
            ext_cam["aperture_fstop"] = max(0.7, min(32.0, float(cam_kf_overrides["aperture_fstop"])))
        if "focus_distance" in cam_kf_overrides:
            ext_cam["focus_distance"] = max(0.01, float(cam_kf_overrides["focus_distance"]))
            ext_cam["dof_enabled"] = True
        if ext_cam:
            frame_scene.set_camera_ext(json.dumps(ext_cam))

    # Dynamic camera_track_target aiming onto live post-animation target bounds.
    track_cfg = motion.get("camera_track_target")
    if isinstance(track_cfg, dict) and track_cfg.get("target"):
        req_cam = track_cfg.get("camera")
        cam_ok = req_cam is None or req_cam == active_cam_name
        sf = track_cfg.get("start_frame")
        ef = track_cfg.get("end_frame")
        in_range = (sf is None or cur_frame >= float(sf)) and (ef is None or cur_frame <= float(ef))
        if cam_ok and in_range:
            t_name = str(track_cfg["target"])
            try:
                tlo, thi = frame_scene.bounds(t_name)
                live_center = [(tlo[k] + thi[k]) * 0.5 for k in range(3)]
                cur_cam = json.loads(frame_scene.export_render_payload_json())["camera"]
                cur_eye = list(cur_cam.get("position", cur_cam["eye"]))
                offset = track_cfg.get("offset")
                aim_eye = [live_center[k] + float(offset[k]) for k in range(3)] if offset is not None else cur_eye
                frame_scene.frame_camera("3/4_hero", "all", aim_eye, live_center, 0.68)
                up_vec = track_cfg.get("up")
                if isinstance(up_vec, (list, tuple)) and len(up_vec) == 3:
                    frame_scene.set_camera_ext(json.dumps({"up": [float(c) for c in up_vec]}))
            except (ValueError, KeyError, TypeError, IndexError):
                pass

    # Optional handheld camera shake (accepts canonical amp/freq and legacy amplitude/frequency).
    shake = motion.get("camera_shake")
    if shake is None:
        ld_cam = json.loads(frame_scene.get_lookdev_json()).get("camera", {})
        if float(ld_cam.get("shake_amp", 0.0)) > 0.0:
            shake = {
                "amp": ld_cam["shake_amp"],
                "freq": ld_cam.get("shake_freq", 1.0),
                "seed": ld_cam.get("shake_seed", 0),
                "offset": ld_cam.get("shake_offset"),
                "rot_deg": ld_cam.get("shake_rot_deg"),
            }
    if isinstance(shake, dict):
        raw_amp = shake.get("amp", shake.get("amplitude", 0.0))
        if float(raw_amp) > 0.0:
            amp = max(0.0, min(10.0, float(raw_amp)))
            raw_freq = shake.get("freq", shake.get("frequency", 1.0))
            freq = max(0.0, min(100.0, float(raw_freq)))
            seed = int(shake.get("seed", 0))
            base_off = shake.get("offset") or [0.0, 0.0, 0.0]
            base_rot = shake.get("rot_deg") or [0.0, 0.0, 0.0]
            phases = [(seed * 1.6180339887 + k * 2.3999632297) % (2.0 * math.pi) for k in range(6)]
            w = 2.0 * math.pi * max(freq, 0.1) * float(t_global)
            off = [
                float(base_off[0]) + amp * (0.65 * math.sin(w * 1.0 + phases[0]) + 0.35 * math.sin(w * 2.31 + phases[1])),
                float(base_off[1]) + amp * (0.65 * math.cos(w * 1.17 + phases[2]) + 0.35 * math.sin(w * 2.07 + phases[3])),
                float(base_off[2]) + amp * 0.55 * (0.65 * math.sin(w * 0.89 + phases[4]) + 0.35 * math.cos(w * 2.53 + phases[5])),
            ]
            rot = [
                float(base_rot[0]) + amp * 1.8 * math.sin(w * 1.33 + phases[1]),
                float(base_rot[1]) + amp * 1.8 * math.cos(w * 1.11 + phases[3]),
                float(base_rot[2]) + amp * 1.2 * math.sin(w * 0.97 + phases[5]),
            ]
            frame_scene.set_camera_ext(json.dumps({"shake_offset": off, "shake_rot_deg": rot}))

    frame_state = copy.copy(state)
    frame_state.scene = frame_scene
    return frame_state


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as e:
        raise NullMeshError(
            "ffmpeg not found; install system ffmpeg or pip install nullmesh[video]"
        ) from e


def _render_frame_rgb24(frame_state, width: int, height: int, mode: str, samples=None) -> tuple[bytes, dict]:
    if mode == "realtime":
        rgb, meta_raw = frame_state.scene.render_realtime_rgb24(width, height, "{}")
        return rgb, json.loads(meta_raw)
    if mode == "pathtrace":
        from .backends.pathtrace import render_pathtrace_rgb24

        return render_pathtrace_rgb24(frame_state, width, height, {"samples": samples})
    raise NullMeshError(
        f"unsupported turntable render mode {mode!r}; use 'realtime' or 'pathtrace'"
    )


_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]{1,}:")


def render_turntable(
    state,
    out: str = "turntable.mp4",
    frames: int = 36,
    fps=24,
    mode: str = "realtime",
    res: int = 540,
    elevation_deg: float = 25.0,
    samples=None,
    width=None,
    height=None,
) -> dict:
    from .dsl import resolve_output_path

    if not isinstance(out, str) or not out:
        raise NullMeshError(f"output path must be a non-empty string, got {out!r}")
    if out.lstrip().startswith("-") or _URL_SCHEME_RE.match(out):
        raise NullMeshError(f"invalid video output path {out!r}; URL schemes and leading '-' are not allowed")
    target = resolve_output_path(out, (".mp4", ".webm"))
    suffix = target.suffix.lower()
    if mode not in ("realtime", "pathtrace"):
        raise NullMeshError(
            f"unsupported turntable render mode {mode!r}; use 'realtime' or 'pathtrace'"
        )
    n_frames = _require_frames(frames)
    fps_val = _require_finite(fps, "fps")
    if not (0.5 <= fps_val <= 240.0):
        raise NullMeshError(f"fps must be between 0.5 and 240, got {fps_val!r}")
    el = _require_finite(elevation_deg, "elevation_deg")
    if not (-89.0 <= el <= 89.0):
        raise NullMeshError(f"elevation_deg must be between -89 and 89, got {el!r}")

    w, h = resolve_dims(res, width, height, even=True)
    ffmpeg = find_ffmpeg()
    target_abs = target.expanduser().resolve()
    target_abs.parent.mkdir(parents=True, exist_ok=True)

    motion = _ensure_motion(state)
    mb = motion.get("motion_blur") if isinstance(motion.get("motion_blur"), dict) else None
    mb_enabled = bool(mb and mb.get("enabled") and int(mb.get("samples", 1)) > 1 and float(mb.get("shutter_angle_deg", 0.0)) > 0.0)
    mb_samples = int(mb["samples"]) if mb_enabled else 1
    mb_span = (float(mb["shutter_angle_deg"]) / 360.0) / max(n_frames - 1, 1) if mb_enabled else 0.0
    mb_pos = str(mb.get("position", "center")) if mb_enabled else "center"

    if suffix == ".mp4":
        fmt = "mp4"
        encoder = "libx264"
        codec_args = ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4"]
    else:
        fmt = "webm"
        encoder = "libvpx-vp9"
        codec_args = ["-an", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-b:v", "0", "-crf", "32", "-f", "webm"]

    fd, tmp_name = tempfile.mkstemp(prefix=".nullmesh_vid_", suffix=suffix, dir=str(target_abs.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps_val),
        "-i",
        "-",
        *codec_args,
        f"file:{tmp_path}",
    ]

    started = time.perf_counter()
    expected_len = w * h * 3
    frames_blank = 0
    cov_sum = 0.0
    broken_pipe = False
    loop_failed = True
    stderr_bytes = b""
    rc = -1

    with tempfile.TemporaryFile() as stderr_fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_fh,
        )
        try:
            if proc.stdin is None:
                raise NullMeshError("failed to open ffmpeg stdin pipe")
            for i in range(n_frames):
                t = i / max(1, n_frames - 1)
                if mb_enabled:
                    sub_frames: list[bytes] = []
                    meta: dict = {}
                    for si in range(mb_samples):
                        frac = si / max(1, mb_samples - 1)
                        if mb_pos == "start":
                            off_t = frac * mb_span
                        elif mb_pos == "end":
                            off_t = (frac - 1.0) * mb_span
                        else:
                            off_t = (frac - 0.5) * mb_span
                        t_sub = max(0.0, min(1.0, t + off_t))
                        frame_state = evaluate_frame_scene(state, t_sub, elevation_deg=el)
                        sub_rgb, sub_meta = _render_frame_rgb24(frame_state, w, h, mode, samples=samples)
                        if len(sub_rgb) != expected_len:
                            raise NullMeshError(
                                f"frame {i} subframe {si} byte length mismatch: expected {expected_len}, got {len(sub_rgb)}"
                            )
                        sub_frames.append(sub_rgb)
                        meta = sub_meta
                    rgb = _blend_rgb24(sub_frames)
                else:
                    frame_state = evaluate_frame_scene(state, t, elevation_deg=el)
                    rgb, meta = _render_frame_rgb24(frame_state, w, h, mode, samples=samples)
                    if len(rgb) != expected_len:
                        raise NullMeshError(
                            f"frame {i} byte length mismatch: expected {expected_len}, got {len(rgb)}"
                        )
                frames_blank += int(bool(meta.get("is_blank")))
                cov_sum += float(meta.get("alpha_coverage_pct", 0.0))
                try:
                    proc.stdin.write(rgb)
                except BrokenPipeError:
                    broken_pipe = True
                    break
                cb = getattr(state, "progress_cb", None)
                if cb is not None:
                    cb(i + 1, n_frames)
            loop_failed = False
        finally:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if loop_failed:
                try:
                    proc.terminate()
                    rc = proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait()
                except OSError:
                    pass
                tmp_path.unlink(missing_ok=True)
            else:
                rc = proc.wait()
            stderr_fh.seek(0)
            stderr_bytes = stderr_fh.read()

    if broken_pipe or rc != 0:
        tail = stderr_bytes.decode("utf-8", errors="replace").strip()[-1000:]
        tmp_path.unlink(missing_ok=True)
        raise NullMeshError(f"ffmpeg failed (exit {rc}): {tail or 'no stderr output'}")

    os.replace(tmp_path, target_abs)

    elapsed = round((time.perf_counter() - started) * 1000.0, 1)
    return {
        "type": "video",
        "mode": mode,
        "path": out,
        "format": fmt,
        "width": w,
        "height": h,
        "frames": n_frames,
        "fps": fps_val,
        "duration_s": round(n_frames / fps_val, 4),
        "ms": elapsed,
        "frames_blank": frames_blank,
        "mean_coverage_pct": round(cov_sum / max(1, n_frames), 3),
        "encoder": encoder,
        "motion_blur_samples": mb_samples,
    }
