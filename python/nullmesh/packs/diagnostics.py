"""Diagnostics pack: 4-view snapshot, watertight/bounds checks, UV unwrap, AO bake, LOD, frustum cull."""

from __future__ import annotations

import json
import math

from ..commands import snapshot as _core_snapshot
from ..registry import command

_UV_METHODS = ("box", "planar", "cylindrical")


def _num(val, label: str, lo: float | None = None, hi: float | None = None, gt: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{label} must be finite, got {val!r}")
    if gt is not None and not (f > gt):
        raise ValueError(f"{label} must be > {gt}, got {val!r}")
    if lo is not None and f < lo:
        raise ValueError(f"{label} must be >= {lo}, got {val!r}")
    if hi is not None and f > hi:
        raise ValueError(f"{label} must be <= {hi}, got {val!r}")
    return f


def _int(val, label: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"{label} must be an integer in {lo}..={hi}, got {val!r}")
    return val


def _bool(val, label: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{label} must be a boolean, got {val!r}")
    return val


def _target(val) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"target must be a non-empty string, got {val!r}")
    return val


@command("state")
def snapshot_4view(state, out="check.png", res=512):
    """Render the fast Tier-1 CPU 4-view orthographic + isometric diagnostic PNG."""
    return _core_snapshot(state, out=out, res=res)


@command("state")
def check_watertight(state, target="all"):
    """Verify manifold watertightness and open-edge counts across target parts."""
    tgt = _target(target)
    report = json.loads(state.scene.check_watertight_json(tgt))
    return {"type": "check_watertight", "target": tgt, **report}


@command("state")
def assert_bounds(
    state,
    target="all",
    max_size=None,
    max_width=None,
    max_depth=None,
    max_height=None,
    min_size=None,
):
    """Fail with actionable JSON diagnostics if target dimensions violate requested bounds."""
    tgt = _target(target)
    limits = {
        "max_size": None if max_size is None else _num(max_size, "max_size", gt=0.0),
        "max_width": None if max_width is None else _num(max_width, "max_width", gt=0.0),
        "max_depth": None if max_depth is None else _num(max_depth, "max_depth", gt=0.0),
        "max_height": None if max_height is None else _num(max_height, "max_height", gt=0.0),
        "min_size": None if min_size is None else _num(min_size, "min_size", gt=0.0),
    }
    lo, hi = state.scene.bounds(tgt)
    size = [hi[i] - lo[i] for i in range(3)]
    violations: list[dict] = []
    if limits["max_size"] is not None and max(size) > limits["max_size"]:
        violations.append({"axis": "max", "actual": round(max(size), 6), "limit": limits["max_size"]})
    if limits["max_width"] is not None and size[0] > limits["max_width"]:
        violations.append({"axis": "x", "actual": round(size[0], 6), "limit": limits["max_width"]})
    if limits["max_depth"] is not None and size[1] > limits["max_depth"]:
        violations.append({"axis": "y", "actual": round(size[1], 6), "limit": limits["max_depth"]})
    if limits["max_height"] is not None and size[2] > limits["max_height"]:
        violations.append({"axis": "z", "actual": round(size[2], 6), "limit": limits["max_height"]})
    if limits["min_size"] is not None and min(size) < limits["min_size"]:
        violations.append({"axis": "min", "actual": round(min(size), 6), "limit": limits["min_size"]})

    payload = {
        "type": "assert_bounds",
        "passed": not violations,
        "target": tgt,
        "units": state.units,
        "min": lo,
        "max": hi,
        "size": size,
    }
    if violations:
        payload["violations"] = violations
        raise ValueError(json.dumps(payload))
    return payload


@command("modifier")
def auto_uv_unwrap(ctx, target="all", method="box", scale=1.0):
    """Project UVs onto target parts using `box`, `planar`, or `cylindrical` mapping."""
    tgt = _target(target)
    if not isinstance(method, str) or method.strip().lower() not in _UV_METHODS:
        raise ValueError(f"unknown UV method {method!r}; available: {', '.join(_UV_METHODS)}")
    meth = method.strip().lower()
    sc = _num(scale, "scale", gt=0.0, hi=1000.0)
    report = json.loads(ctx.scene.auto_uv_unwrap(tgt, meth, sc))
    return {"type": "auto_uv_unwrap", **report}


@command("modifier")
def bake_ao(ctx, target="all", samples=32, max_distance=None, strength=1.0, apply_to_color=False):
    """Bake raycast ambient occlusion into vertex AO (and optionally vertex colors)."""
    tgt = _target(target)
    smp = _int(samples, "samples", 1, 256)
    md = None if max_distance is None else _num(max_distance, "max_distance", gt=0.0)
    st = _num(strength, "strength", lo=0.0, hi=4.0)
    atc = _bool(apply_to_color, "apply_to_color")
    report = json.loads(ctx.scene.bake_ao(tgt, smp, md, st, atc))
    return {"type": "bake_ao", **report}


@command("modifier")
def auto_lod(ctx, target="all", ratios=(1.0, 0.5, 0.2), out_prefix=None):
    """Generate multi-level simplified mesh LODs from target parts."""
    tgt = _target(target)
    if not isinstance(ratios, (list, tuple)) or len(ratios) == 0:
        raise ValueError(f"ratios must be a non-empty list/tuple of numbers in (0, 1], got {ratios!r}")
    rlist = [_num(r, f"ratios[{i}]", gt=0.0, hi=1.0) for i, r in enumerate(ratios)]
    if out_prefix is not None and (not isinstance(out_prefix, str) or not out_prefix.strip()):
        raise ValueError(f"out_prefix must be a non-empty string, got {out_prefix!r}")
    report = json.loads(ctx.scene.auto_lod(tgt, rlist, out_prefix))
    return {"type": "auto_lod", **report}


@command("modifier")
def cull_frustum(ctx, target="all", margin=0.0):
    """Drop target parts whose bounding boxes lie completely outside the active camera frustum."""
    tgt = _target(target)
    m = _num(margin, "margin")
    report = json.loads(ctx.scene.cull_frustum(tgt, m))
    return {"type": "cull_frustum", **report}
