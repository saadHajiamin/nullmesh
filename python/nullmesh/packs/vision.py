"""Vision pack: AI/ControlNet rendering passes, scene graph dump, and Rust RMSE diffing."""

from __future__ import annotations

import json
import math
import struct
import time
import zlib
from pathlib import Path

from .._nullmesh import compare_render as _compare_render
from ..registry import command
from ..render_backend import _prepare_png, resolve_dims

_NORMAL_SPACES = ("camera", "world", "tangent")
_PRESET_VIEW_DIRS: dict[str, tuple[float, float, float]] = {
    "3/4_hero": (1.0, -1.2, 0.72),
    "iso": (1.0, -1.0, 1.0),
    "front": (0.0, -1.0, 0.08),
    "back": (0.0, 1.0, 0.08),
    "side": (1.0, 0.0, 0.08),
    "right": (1.0, 0.0, 0.08),
    "left": (-1.0, 0.0, 0.08),
    "top": (0.0, -0.08, 1.0),
}
_VARIANT_KEYS = {
    "camera",
    "light",
    "lut",
    "backdrop",
    "exposure",
    "fog",
    "azimuth_deg",
    "elevation_deg",
    "focal_length_mm",
    "sun_elevation_deg",
    "label",
}


def _int(val, label: str, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{label} must be an integer, got {val!r}")
    if lo is not None and val < lo:
        raise ValueError(f"{label} must be >= {lo}, got {val!r}")
    if hi is not None and val > hi:
        raise ValueError(f"{label} must be <= {hi}, got {val!r}")
    return val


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


def _bool(val, label: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{label} must be a boolean, got {val!r}")
    return val


def _vec3(val, label: str, lo: float = 0.0, hi: float = 1.0) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number tuple/list, got {val!r}")
    return [_num(c, f"{label}[{i}]", lo=lo, hi=hi) for i, c in enumerate(val)]


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _write_rgb8_png(path: str, rgb: bytes, width: int, height: int) -> None:
    stride = width * 3
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        raw[y * (stride + 1)] = 0  # filter type None
        src = y * stride
        dst = y * (stride + 1) + 1
        raw[dst : dst + stride] = rgb[src : src + stride]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _png_chunk(b"IEND", b"")
    )
    Path(path).write_bytes(data)


def _apply_variant(scene, spec: dict, base_target: list[float], base_dist: float, default_el: float) -> str:
    if not isinstance(spec, dict):
        raise ValueError(f"each variant must be a dict, got {spec!r}")
    unknown = sorted(set(spec.keys()) - _VARIANT_KEYS)
    if unknown:
        raise ValueError(f"unknown variant key(s): {', '.join(unknown)}; allowed: {', '.join(sorted(_VARIANT_KEYS))}")
    if "camera" in spec:
        scene.frame_camera(str(spec["camera"]))
    if "azimuth_deg" in spec or "elevation_deg" in spec:
        az = math.radians(_num(spec.get("azimuth_deg", 0.0), "azimuth_deg"))
        el = math.radians(_num(spec.get("elevation_deg", default_el), "elevation_deg", lo=-89.0, hi=89.0))
        eye = [
            base_target[0] + math.sin(az) * math.cos(el) * base_dist,
            base_target[1] - math.cos(az) * math.cos(el) * base_dist,
            base_target[2] + math.sin(el) * base_dist,
        ]
        scene.set_camera_ext(json.dumps({"position": eye, "target": base_target}))
    if "focal_length_mm" in spec:
        scene.set_focal_length(_num(spec["focal_length_mm"], "focal_length_mm", lo=8.0, hi=400.0))
    if "light" in spec:
        scene.add_studio_light(str(spec["light"]))
    ld_patch: dict = {}
    if "lut" in spec:
        ld_patch["lut_preset"] = str(spec["lut"])
    if "backdrop" in spec:
        ld_patch["backdrop_mode"] = str(spec["backdrop"])
    if "exposure" in spec:
        ld_patch["exposure"] = _num(spec["exposure"], "exposure", lo=0.01, hi=100.0)
    if "sun_elevation_deg" in spec:
        ld_patch["sun_enabled"] = True
        ld_patch["sun_elevation_deg"] = _num(spec["sun_elevation_deg"], "sun_elevation_deg", lo=-10.0, hi=90.0)
    if "fog" in spec:
        fv = spec["fog"]
        if isinstance(fv, bool):
            if fv:
                scene.add_volumetric_fog(0.08, [0.7, 0.78, 0.9], 0.5, 0.0, None, 0.3)
            else:
                ld_patch["fog_enabled"] = False
        else:
            scene.add_volumetric_fog(_num(fv, "fog", lo=0.0, hi=10.0), [0.7, 0.78, 0.9], 0.5, 0.0, None, 0.3)
    if ld_patch:
        scene.set_lookdev_ext(json.dumps(ld_patch))
    return str(spec.get("label", json.dumps({k: v for k, v in spec.items() if k != "label"}, sort_keys=True)))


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
    bit_depth=8,
):
    """Render a linear depth map PNG (8-bit RGB or 16-bit grayscale `L16` via `bit_depth=16`)."""
    _prepare_png(out)
    bd = _int(bit_depth, "bit_depth")
    if bd not in (8, 16):
        raise ValueError(f"bit_depth must be 8 or 16, got {bit_depth!r}")
    inv = _bool(invert, "invert")
    near_f = None if near is None else _num(near, "near", gt=0.0)
    far_f = None if far is None else _num(far, "far", gt=0.0)
    if near_f is not None and far_f is not None and far_f <= near_f:
        raise ValueError(f"far ({far_f}) must be greater than near ({near_f})")
    w, h = resolve_dims(res, width, height)
    raw = state.scene.render_depth_map(out, w, h, near_f, far_f, inv, bd)
    return json.loads(raw)


@command("state")
def render_normal_map(state, out="normal.png", res=512, space="camera", width=None, height=None):
    """Render an unshaded surface normal map PNG in `"camera"`, `"world"`, or `"tangent"` space."""
    _prepare_png(out)
    if not isinstance(space, str) or space.strip().lower() not in _NORMAL_SPACES:
        raise ValueError(f"unknown normal map space {space!r}; available: {', '.join(_NORMAL_SPACES)}")
    w, h = resolve_dims(res, width, height)
    return json.loads(state.scene.render_normal_map(out, w, h, space.strip().lower()))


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
def render_contact_sheet(
    state,
    out="contact_sheet.png",
    cols=4,
    rows=2,
    res=256,
    elevation_deg=25.0,
    variants=None,
):
    """Render an orbit grid (default) or a multi-variant camera/light/LUT contact sheet PNG."""
    _prepare_png(out)
    c = _int(cols, "cols", 1, 16)
    r = _int(rows, "rows", 1, 16)
    tile = _int(res, "res", 16, 1024)
    el_deg = _num(elevation_deg, "elevation_deg", lo=-89.0, hi=89.0)

    if variants is None:
        return json.loads(
            state.scene.render_contact_sheet(out, c, r, tile, tile, el_deg)
        )

    if not isinstance(variants, (list, tuple)) or len(variants) == 0:
        raise ValueError(f"variants must be a non-empty list/tuple of dicts, got {variants!r}")
    if len(variants) > c * r:
        r = math.ceil(len(variants) / c)
        if r > 16:
            raise ValueError(f"too many variants ({len(variants)}) for cols={c}")
    sheet_w = c * tile
    sheet_h = r * tile
    if sheet_w > 8192 or sheet_h > 8192:
        raise ValueError(f"contact sheet dimensions {sheet_w}x{sheet_h} exceed 8192 limit")

    started = time.perf_counter()
    if len(state.scene) > 0:
        try:
            lo, hi = state.scene.solid_bounds()
        except ValueError:
            lo, hi = state.scene.bounds("all")
        base_target = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        radius = max(math.sqrt(dx * dx + dy * dy + dz * dz) * 0.5, 0.25)
    else:
        base_target, radius = [0.0, 0.0, 0.0], 1.5
    ld = json.loads(state.scene.get_lookdev_json())
    cam = ld.get("camera", {})
    if cam.get("position") is not None:
        cp = cam["position"]
        base_dist = max(math.sqrt(sum((cp[i] - base_target[i]) ** 2 for i in range(3))), 0.1)
    else:
        base_dist = max(radius * 3.8, 1.0)

    canvas = bytearray([24] * (sheet_w * sheet_h * 3))
    labels: list[str] = []
    total_cov = 0.0
    adapter = ""
    for idx, spec in enumerate(variants):
        tmp = state.scene.copy()
        labels.append(_apply_variant(tmp, spec, base_target, base_dist, el_deg))
        tile_rgb, meta_raw = tmp.render_realtime_rgb24(tile, tile, "{}")
        meta = json.loads(meta_raw)
        total_cov += float(meta["alpha_coverage_pct"])
        adapter = meta.get("adapter", "")
        ox = (idx % c) * tile
        oy = (idx // c) * tile
        row_bytes = tile * 3
        for y in range(tile):
            src = y * row_bytes
            dst = ((oy + y) * sheet_w + ox) * 3
            canvas[dst : dst + row_bytes] = tile_rgb[src : src + row_bytes]

    # Subtle 1px divider grid matching the Rust orbit contact sheet.
    divider = bytes([42, 46, 56])
    for col_i in range(1, c):
        x = col_i * tile
        for y in range(sheet_h):
            p = (y * sheet_w + x) * 3
            canvas[p : p + 3] = divider
    for row_i in range(1, r):
        y = row_i * tile
        for x in range(sheet_w):
            p = (y * sheet_w + x) * 3
            canvas[p : p + 3] = divider

    _write_rgb8_png(out, bytes(canvas), sheet_w, sheet_h)
    avg_cov = round(total_cov / max(len(variants), 1), 3)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
    return {
        "type": "contact_sheet",
        "mode": "vision",
        "path": out,
        "cols": c,
        "rows": r,
        "tile_width": tile,
        "tile_height": tile,
        "width": sheet_w,
        "height": sheet_h,
        "views": len(variants),
        "variants": labels,
        "elevation_deg": el_deg,
        "is_blank": avg_cov == 0.0,
        "alpha_coverage_pct": avg_cov,
        "ms": elapsed_ms,
        "backend": "wgpu",
        "adapter": adapter,
    }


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


@command("state")
def render_wireframe_pass(
    state,
    out="wireframe.png",
    res=512,
    width=None,
    height=None,
    line_color=(0.05, 0.95, 1.0),
    line_width=1.2,
    shaded=True,
):
    """Render a barycentric wireframe topology overlay (optionally over a shaded render)."""
    _prepare_png(out)
    r_int = _int(res, "res", 16, 4096)
    w_opt = None if width is None else _int(width, "width", 16, 4096)
    h_opt = None if height is None else _int(height, "height", 16, 4096)
    w, h = resolve_dims(r_int, w_opt, h_opt)
    col = _vec3(line_color, "line_color", lo=0.0, hi=1.0)
    lw = _num(line_width, "line_width", lo=0.2, hi=20.0)
    sh = _bool(shaded, "shaded")
    raw = state.scene.render_wireframe_pass(
        out, r_int, w, h, (col[0], col[1], col[2]), lw, sh
    )
    return json.loads(raw)


@command("state")
def dump_scene_graph(state, target="all"):
    """Return a compact JSON scene tree of hierarchy, bounds, pivots, tags, instances, and lookdev."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"target must be a non-empty string, got {target!r}")
    part_names = state.scene.names(target) if len(state.scene) > 0 else []
    if len(state.scene) > 0 and target != "all" and not part_names:
        raise ValueError(f"no part named {target!r}")

    parts: dict[str, dict] = {}
    children_map: dict[str, list[str]] = {n: [] for n in part_names}
    for n in part_names:
        meta = state.scene.get_part_meta(n)
        mesh = state.scene.get_mesh(n)
        lo, hi = state.scene.bounds(n)
        mat = mesh.get("material", {})
        weathering = {
            k: round(float(mat[k]), 4)
            for k in ("edge_wear", "grime", "rust", "dust_amount", "snow_amount", "wetness")
            if float(mat.get(k, 0.0)) > 0.0
        }
        parts[n] = {
            "parent": meta["parent"],
            "children": [],
            "pivot": meta["pivot"],
            "tags": list(meta["tags"]),
            "instance_of": meta["instance_of"],
            "instance_offset": list(meta["instance_offset"]),
            "shared_refs": meta["shared_refs"],
            "vertices": meta["vertex_count"],
            "faces": meta["face_count"],
            "bounds": {"min": lo, "max": hi, "size": [hi[i] - lo[i] for i in range(3)]},
            "material": {
                "preset": mat.get("preset"),
                "shader_mode": mat.get("shader_mode", "pbr"),
                "base_color": mat.get("base_color"),
                "metallic": mat.get("metallic"),
                "roughness": mat.get("roughness"),
                "opacity": mat.get("opacity"),
                "emissive_strength": mat.get("emissive_strength", 0.0),
                "role": mat.get("role", "Solid"),
                "additive": mat.get("additive", False),
                **({"weathering": weathering} if weathering else {}),
            },
        }
        parent = meta["parent"]
        if parent in children_map:
            children_map[parent].append(n)

    roots: list[str] = []
    for n in part_names:
        parts[n]["children"] = children_map[n]
        if parts[n]["parent"] not in parts:
            roots.append(n)

    ld = json.loads(state.scene.get_lookdev_json())
    cam = ld.get("camera", {})
    fog = ld.get("fog", {})
    ground = ld.get("ground", {})
    lights = ld.get("lights", [])
    extra = json.loads(state.scene.get_extra_json() or "{}")

    return {
        "type": "scene_graph",
        "units": state.units,
        "target": target,
        "part_count": len(part_names),
        "roots": roots,
        "parts": parts,
        "lookdev": {
            "light_count": len(lights),
            "light_kinds": [l.get("kind") for l in lights],
            "camera": {
                "preset": cam.get("preset"),
                "focal_length_mm": cam.get("focal_length_mm"),
                "dof_enabled": cam.get("dof_enabled", False),
                "focus_target": cam.get("focus_target"),
                "shake_amp": cam.get("shake_amp", 0.0),
            },
            "fog_enabled": bool(fog.get("enabled", False)),
            "ground_enabled": bool(ground.get("enabled", False)),
            "backdrop_mode": ld.get("backdrop_mode", "cyclorama"),
            "lut_preset": ld.get("lut_preset", "none"),
            "exposure": ld.get("exposure", 1.0),
            "white_balance_k": ld.get("white_balance_k", 6500.0),
            "sun_enabled": bool(ld.get("sun_enabled", False)),
            "hdri_path": ld.get("hdri_path"),
            "caustics_strength": ld.get("caustics_strength", 0.0),
            "bloom_enabled": bool(ld.get("bloom_enabled", True)),
            "bloom_strength": ld.get("bloom_strength", 0.35),
            "vignette_strength": ld.get("vignette_strength", 0.0),
            "chromatic_aberration": ld.get("chromatic_aberration", 0.0),
            "film_grain": ld.get("film_grain", 0.0),
        },
        "extra_keys": sorted(extra.keys()) if isinstance(extra, dict) else [],
    }
