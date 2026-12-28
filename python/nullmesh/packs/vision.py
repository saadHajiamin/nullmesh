"""Vision pack: AI/ControlNet rendering passes and Rust image-crate RMSE diffing."""

from __future__ import annotations

import json
from pathlib import Path

from .._nullmesh import compare_render as _compare_render
from ..registry import command
from ..render_backend import _prepare_png, resolve_dims


@command("state")
def render_depth_map(
    state,
    out="depth.png",
    res=512,
    near=None,
    far=None,
    invert=True,
    width=None,
    height=None,
):
    """Render a linear depth map PNG (`white=near, black=far` when `invert=True`)."""
    _prepare_png(out)
    w, h = resolve_dims(res, width, height)
    raw = state.scene.render_depth_map(
        out,
        w,
        h,
        None if near is None else float(near),
        None if far is None else float(far),
        bool(invert),
    )
    return json.loads(raw)


@command("state")
def render_normal_map(state, out="normal.png", res=512, space="camera", width=None, height=None):
    """Render an unshaded surface normal map PNG in `"camera"` or `"world"` space."""
    _prepare_png(out)
    w, h = resolve_dims(res, width, height)
    return json.loads(state.scene.render_normal_map(out, w, h, str(space)))


@command("state")
def render_id_mask(state, out="id_mask.png", res=512, width=None, height=None):
    """Render a flat unique-color ID mask PNG per part with a hex color JSON legend."""
    _prepare_png(out)
    w, h = resolve_dims(res, width, height)
    return json.loads(state.scene.render_id_mask(out, w, h))


@command("state")
def render_clay_pass(state, out="clay.png", res=512, width=None, height=None):
    """Render a neutral matte clay pass without mutating scene materials."""
    _prepare_png(out)
    w, h = resolve_dims(res, width, height)
    return json.loads(state.scene.render_clay_pass(out, w, h))


@command("state")
def render_contact_sheet(state, out="contact_sheet.png", cols=4, rows=2, res=256, elevation_deg=25.0):
    """Render `cols * rows` evenly spaced orbit views stitched into one PNG via Rust."""
    _prepare_png(out)
    if not (isinstance(cols, int) and not isinstance(cols, bool)):
        raise ValueError(f"cols must be an integer, got {cols!r}")
    if not (isinstance(rows, int) and not isinstance(rows, bool)):
        raise ValueError(f"rows must be an integer, got {rows!r}")
    if not (isinstance(res, int) and not isinstance(res, bool)):
        raise ValueError(f"res must be an integer, got {res!r}")
    return json.loads(
        state.scene.render_contact_sheet(out, cols, rows, res, res, float(elevation_deg))
    )


@command("state")
def compare_render(state, path_a, path_b, diff_out=None):
    """Compare two PNG renders via Rust `image` crate (RMSE, NRMSE, PSNR, changed %, heatmap)."""
    if diff_out is not None:
        _prepare_png(diff_out)
    if not isinstance(path_a, str) or not isinstance(path_b, str):
        raise ValueError("path_a and path_b must be file paths")
    if not Path(path_a).is_file():
        raise ValueError(f"image not found: {path_a!r}")
    if not Path(path_b).is_file():
        raise ValueError(f"image not found: {path_b!r}")
    return json.loads(_compare_render(path_a, path_b, diff_out))
