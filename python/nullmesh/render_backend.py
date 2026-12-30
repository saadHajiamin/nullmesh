"""Pluggable render backend interface shared by Tier 1/2/3 renderers."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .registry import NullMeshError

__all__ = [
    "BACKENDS",
    "NullMeshError",
    "RealtimeBackend",
    "RenderBackend",
    "RenderMetadata",
    "SnapshotBackend",
    "register_backend",
    "render",
]


@dataclass
class RenderMetadata:
    type: str
    mode: str
    path: str
    width: int
    height: int
    is_blank: bool
    alpha_coverage_pct: float
    ms: float
    backend: str
    adapter: str
    samples: int | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if data["samples"] is None:
            del data["samples"]
        return data


class RenderBackend(Protocol):
    def render(self, state, mode: str, res: int, out_path: str, **opts) -> RenderMetadata:
        ...


BACKENDS: dict[str, RenderBackend] = {}


def register_backend(mode: str, backend: RenderBackend) -> None:
    if not isinstance(mode, str) or not mode:
        raise NullMeshError(f"render backend mode must be a non-empty string, got {mode!r}")
    BACKENDS[mode] = backend


def _prepare_png(out_path: str) -> None:
    if not isinstance(out_path, str) or Path(out_path).suffix.lower() != ".png":
        raise NullMeshError(f"output path must end in .png, got {out_path!r}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)


class SnapshotBackend:
    """Tier 1: Rust CPU 4-view orthographic diagnostic rasterizer (2*res x 2*res)."""

    def render(self, state, mode: str, res: int, out_path: str, **opts) -> RenderMetadata:
        _prepare_png(out_path)
        start = time.perf_counter()
        coverage = state.scene.snapshot(out_path, res)
        elapsed = (time.perf_counter() - start) * 1000
        return RenderMetadata(
            type="snapshot",
            mode=mode,
            path=out_path,
            width=res * 2,
            height=res * 2,
            is_blank=(coverage == 0),
            alpha_coverage_pct=round(coverage, 3),
            ms=round(elapsed, 1),
            backend="cpu",
            adapter="nullmesh-cpu-rasterizer",
        )


def resolve_dims(res: int, explicit_w=None, explicit_h=None, even: bool = False) -> tuple[int, int]:
    if explicit_w is None and explicit_h is None:
        if not isinstance(res, int) or isinstance(res, bool) or res < 16 or res > 4096:
            raise NullMeshError(f"res must be an integer between 16 and 4096, got {res!r}")
        height = res
        width = round(height * 16 / 9)
        if width % 2:
            width += 1
    else:
        height = res if explicit_h is None else explicit_h
        width = round(height * 16 / 9) if explicit_w is None else explicit_w
        if (
            not (isinstance(width, int) and isinstance(height, int))
            or isinstance(width, bool)
            or isinstance(height, bool)
        ):
            raise NullMeshError(f"width and height must be integers, got {width!r}x{height!r}")
    if width < 16 or height < 16 or width > 4096 or height > 4096:
        raise NullMeshError(f"dimensions must be between 16 and 4096, got {width}x{height}")
    if even:
        if width % 2:
            width += 1
        if height % 2:
            height += 1
    return int(width), int(height)


def load_render_config(state) -> dict:
    """Read `extra_json['render_config']` from `state.scene` without mutating it."""
    scene = getattr(state, "scene", None)
    if scene is None:
        return {}
    try:
        raw = scene.get_extra_json()
        data = json.loads(raw) if raw else {}
    except (ValueError, AttributeError, TypeError):
        return {}
    rc = data.get("render_config") if isinstance(data, dict) else None
    return rc if isinstance(rc, dict) else {}


def _engine_to_mode(engine: str | None) -> str:
    if not engine:
        return "realtime"
    key = str(engine).strip().lower()
    if key == "snapshot":
        return "snapshot"
    if key == "pathtrace":
        return "pathtrace"
    return "realtime"


class RealtimeBackend:
    """Tier 2: Headless Rust wgpu PBR renderer (res = vertical height at 16:9)."""

    def render(self, state, mode: str, res: int | None, out_path: str, **opts) -> RenderMetadata:
        _prepare_png(out_path)
        rc = load_render_config(state)
        explicit_w = opts.pop("width", None)
        explicit_h = opts.pop("height", None)
        samples = opts.pop("samples", None)
        if explicit_w is None and explicit_h is None and res is None:
            explicit_w = rc.get("width")
            explicit_h = rc.get("height")
            eff_res = rc.get("res", 1080)
        else:
            eff_res = 1080 if res is None else res
        if samples is None and "samples" in rc:
            samples = rc["samples"]
        width, height = resolve_dims(eff_res, explicit_w, explicit_h)
        filtered = {k: v for k, v in opts.items() if v is not None}
        raw = state.scene.render_realtime(out_path, width, height, json.dumps(filtered))
        info = json.loads(raw)
        return RenderMetadata(
            type=info["type"],
            mode=info["mode"],
            path=info["path"],
            width=info["width"],
            height=info["height"],
            is_blank=bool(info["is_blank"]),
            alpha_coverage_pct=float(info["alpha_coverage_pct"]),
            ms=float(info["ms"]),
            backend=info["backend"],
            adapter=info["adapter"],
            samples=samples,
        )


register_backend("snapshot", SnapshotBackend())
register_backend("realtime", RealtimeBackend())


def render(state, mode: str | None, res: int | None, out_path: str, **opts) -> RenderMetadata:
    rc = load_render_config(state)
    eff_mode = _engine_to_mode(rc.get("engine")) if mode is None else mode
    if res is None:
        if eff_mode == "snapshot":
            eff_res = int(rc.get("res", 512))
        else:
            if opts.get("width") is None and opts.get("height") is None:
                if rc.get("width") is not None:
                    opts["width"] = rc["width"]
                if rc.get("height") is not None:
                    opts["height"] = rc["height"]
                eff_res = rc.get("res", 1080)
            else:
                eff_res = 1080
    else:
        eff_res = res
    if eff_mode == "pathtrace" and opts.get("samples") is None and "samples" in rc:
        opts["samples"] = rc["samples"]
    backend = BACKENDS.get(eff_mode)
    if backend is None and eff_mode == "pathtrace":
        from .backends.pathtrace import PathtraceBackend

        backend = PathtraceBackend()
        register_backend("pathtrace", backend)
    if backend is None:
        avail = ", ".join(sorted(set(BACKENDS) | {"pathtrace"}))
        raise NullMeshError(f"unknown render mode {eff_mode!r}; available: {avail}")
    if eff_mode == "snapshot":
        return backend.render(state, eff_mode, int(512 if eff_res is None else eff_res), out_path, **opts)
    return backend.render(state, eff_mode, eff_res, out_path, **opts)
