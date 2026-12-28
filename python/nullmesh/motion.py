"""Motion primitives (easing, camera/part tracks) and FFmpeg raw RGB24 video piping."""

from __future__ import annotations

import copy
import json
import math
import shutil
import subprocess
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
    frame_scene = state.scene.copy()

    # Apply part animation tracks deterministically on the clone.
    for track in motion.get("part_tracks", []):
        kind = track["type"]
        s, e = track["start_t"], track["end_t"]
        local = max(0.0, min(1.0, (t - s) / (e - s)))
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
            angle = float(track["degrees"]) * eased
            if abs(angle) <= 1e-12:
                continue
            rot = [0.0, 0.0, 0.0]
            rot[ax] = angle
            frame_scene.rotate(rot[0], rot[1], rot[2], track["target"])

    # Camera track evaluation (uses rest scene bounds to avoid jitter during assemble_parts).
    cam_track = motion.get("camera_track")
    if cam_track is None:
        cam_track = {
            "type": "orbit",
            "radius": None,
            "elevation_deg": float(elevation_deg),
            "start_deg": 38.0,
            "end_deg": 398.0,
        }

    u = ease(t, curve)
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
        # Azimuth 0 starts on -Y (front), matching `lookdev.rs` camera_view_direction("3/4_hero").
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
    if not isinstance(out, str):
        raise NullMeshError(f"output path must be a string, got {out!r}")
    suffix = Path(out).suffix.lower()
    if suffix not in (".mp4", ".webm"):
        raise NullMeshError(f"output path must end in .mp4 or .webm, got {out!r}")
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
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    if suffix == ".mp4":
        fmt = "mp4"
        encoder = "libx264"
        codec_args = ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    else:
        fmt = "webm"
        encoder = "libvpx-vp9"
        codec_args = ["-an", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-b:v", "0", "-crf", "32"]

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
        out,
    ]

    started = time.perf_counter()
    expected_len = w * h * 3
    frames_blank = 0
    cov_sum = 0.0
    broken_pipe = False

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    stderr_bytes = b""
    try:
        assert proc.stdin is not None
        for i in range(n_frames):
            t = i / max(1, n_frames - 1)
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
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.stderr is not None:
            stderr_bytes = proc.stderr.read()
            proc.stderr.close()
        rc = proc.wait()

    if broken_pipe or rc != 0:
        tail = stderr_bytes.decode("utf-8", errors="replace").strip()[-1000:]
        try:
            Path(out).unlink(missing_ok=True)
        except OSError:
            pass
        raise NullMeshError(f"ffmpeg failed (exit {rc}): {tail or 'no stderr output'}")

    elapsed = round((time.perf_counter() - started) * 1000.0, 1)
    return {
        "type": "video",
        "mode": mode,
        "path": out,
        "format": fmt,
        "width": w,
        "height": h,
        "frames": n_frames,
        "fps": fps,
        "duration_s": round(n_frames / fps_val, 4),
        "ms": elapsed,
        "frames_blank": frames_blank,
        "mean_coverage_pct": round(cov_sum / max(1, n_frames), 3),
        "encoder": encoder,
    }
