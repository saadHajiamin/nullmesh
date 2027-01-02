"""Tier-3 photoreal renderer powered by Mitsuba 3 (scalar_rgb), lazily imported."""

from __future__ import annotations

import json
import math
import tempfile
import time

from .._nullmesh import linear_rgba_to_srgb_rgb24
from ..registry import NullMeshError
from ..render_backend import RenderMetadata, _prepare_png, resolve_dims

DEFAULT_SAMPLES = 16


def _load_mitsuba():
    try:
        import mitsuba as mi
    except ImportError as e:
        raise NullMeshError(
            "Mitsuba 3 is not installed; install optional extra: pip install nullmesh[pathtrace]"
        ) from e
    try:
        if mi.variant() != "scalar_rgb":
            mi.set_variant("scalar_rgb")
    except (RuntimeError, ValueError, AttributeError) as e:
        raise NullMeshError(f"failed to initialize Mitsuba scalar_rgb variant: {e}") from e
    return mi


def _normalize(v):
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length < 1e-12:
        return [0.0, 0.0, -1.0]
    return [v[0] / length, v[1] / length, v[2] / length]


def _clamp_rgb(rgb, lo: float = 0.0, hi: float = 100.0) -> list[float]:
    return [max(lo, min(hi, float(c))) for c in rgb]


def _parse_samples(samples) -> int:
    if samples is None:
        return DEFAULT_SAMPLES
    if isinstance(samples, bool) or not isinstance(samples, int) or not (1 <= samples <= 4096):
        raise NullMeshError(f"samples must be an integer between 1 and 4096, got {samples!r}")
    return samples


def _bsdf_for_material(mat: dict) -> dict:
    base_color = _clamp_rgb(mat.get("base_color", [0.68, 0.70, 0.74]), 0.0, 1.0)
    roughness = max(0.02, min(1.0, float(mat.get("roughness", 0.52))))
    metallic = max(0.0, min(1.0, float(mat.get("metallic", 0.0))))
    ior = max(1.01, min(3.0, float(mat.get("ior", 1.5))))
    transmission = max(0.0, min(1.0, float(mat.get("transmission", 0.0))))
    opacity = max(0.0, min(1.0, float(mat.get("opacity", 1.0))))
    emissive_strength = max(0.0, float(mat.get("emissive_strength", 0.0)))
    role = mat.get("role", "Solid")

    if transmission > 0.05:
        return {
            "type": "roughdielectric",
            "int_ior": ior,
            "ext_ior": 1.0,
            "alpha": max(0.01, roughness * roughness),
            "specular_transmittance": {"type": "rgb", "value": base_color},
            "specular_reflectance": {"type": "rgb", "value": [1.0, 1.0, 1.0]},
        }

    bsdf: dict = {
        "type": "principled",
        "base_color": {"type": "rgb", "value": base_color},
        "roughness": roughness,
        "metallic": metallic,
    }
    if role == "Fx" and emissive_strength <= 0.0:
        return {
            "type": "mask",
            "opacity": max(0.05, min(0.95, opacity)),
            "bsdf": bsdf,
        }
    if opacity < 0.999 and role != "Fx":
        return {
            "type": "mask",
            "opacity": max(0.02, opacity),
            "bsdf": bsdf,
        }
    return bsdf


def _safe_up(direction: list[float]) -> list[float]:
    return [0.0, 1.0, 0.0] if abs(direction[2]) > 0.99 else [0.0, 0.0, 1.0]


def _dist(a: list[float], b: list[float]) -> float:
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _fog_bounds(payload: dict, eye: list[float]) -> tuple[list[float], list[float]]:
    center = payload["scene_center"]
    radius = max(float(payload["scene_radius"]), 1e-4)
    lo = [center[k] - radius for k in range(3)]
    hi = [center[k] + radius for k in range(3)]
    for p in payload["parts"]:
        b = p.get("bounds")
        if b:
            for k in range(3):
                lo[k] = min(lo[k], b[0][k])
                hi[k] = max(hi[k], b[1][k])
    for k in range(3):
        lo[k] = min(lo[k], eye[k])
        hi[k] = max(hi[k], eye[k])
    pad = max(radius * 0.9, _dist(eye, center) * 0.2, 0.25)
    box_center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
    half = [max((hi[k] - lo[k]) * 0.5 + pad, pad) for k in range(3)]
    return box_center, half


def _build_scene_dicts(mi, payload: dict, ply_entries: list[dict], width: int, height: int, spp: int):
    cam = payload["camera"]
    eye = list(cam.get("position", cam["eye"]))
    target = list(cam["target"])
    if _dist(eye, target) < 1e-9:
        eye = [target[0], target[1] - 1.0, target[2]]
    cam_dir = _normalize([target[k] - eye[k] for k in range(3)])
    up = _normalize(cam["up"])
    if abs(cam_dir[0] * up[0] + cam_dir[1] * up[1] + cam_dir[2] * up[2]) > 0.999:
        up = _safe_up(cam_dir)
    fov_y_deg = max(1.0, min(175.0, float(cam["fov_y_deg"])))
    scene_radius = max(float(payload["scene_radius"]), 1e-4)
    near_clip = max(1e-6, float(cam.get("near", scene_radius * 0.01)))
    far_clip = max(near_clip * 100.0, float(cam.get("far", scene_radius * 100.0)))

    use_ld = spp > 0 and (spp & (spp - 1)) == 0 and math.isqrt(spp) ** 2 == spp
    cam_to_world = mi.ScalarTransform4f().look_at(origin=eye, target=target, up=up)
    sensor_base: dict = {
        "type": "perspective",
        "fov": fov_y_deg,
        "fov_axis": "y",
        "near_clip": near_clip,
        "far_clip": far_clip,
        "to_world": cam_to_world,
        "film": {
            "type": "hdrfilm",
            "width": width,
            "height": height,
            "pixel_format": "rgba",
            "rfilter": {"type": "gaussian"},
        },
        "sampler": {"type": "ldsampler" if use_ld else "independent", "sample_count": spp},
    }

    fog = payload["fog"]
    use_fog = bool(fog.get("enabled") and float(fog.get("density", 0.0)) > 0.0)
    scene_dict: dict = {
        "type": "scene",
        "integrator": {
            "type": "volpath" if use_fog else "path",
            "max_depth": 8,
            "rr_depth": 4,
        },
    }

    if use_fog:
        density = max(0.0, float(fog["density"]))
        fog_color = [c * 0.65 for c in _clamp_rgb(fog.get("color", [0.7, 0.78, 0.9]), 0.0, 0.98)]
        anisotropy = max(-0.95, min(0.95, float(fog.get("anisotropy", 0.3))))
        box_center, half = _fog_bounds(payload, eye)
        scene_dict["fog_med"] = {
            "type": "homogeneous",
            "sigma_t": {"type": "rgb", "value": [density, density, density]},
            "albedo": {"type": "rgb", "value": fog_color},
            "phase": {"type": "hg", "g": anisotropy},
        }
        scene_dict["fog_box"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate(box_center) @ mi.ScalarTransform4f().scale(half),
            "bsdf": {"type": "null"},
            "interior": {"type": "ref", "id": "fog_med"},
        }
        sensor_base["medium"] = {"type": "ref", "id": "fog_med"}

    scene_dict["sensor"] = sensor_base

    # Constant studio ambient/backdrop matching wgpu dark studio mood.
    bg = _clamp_rgb(payload.get("background_color", [0.032, 0.038, 0.052]), 0.0, 10.0)
    env_rad = [max(0.0, bg[k]) for k in range(3)]
    scene_dict["env_bg"] = {"type": "constant", "radiance": {"type": "rgb", "value": env_rad}}

    # Lights (directional scaled to match wgpu ACES-toned studio exposure).
    point_scale = scene_radius * scene_radius * 6.0
    for idx, light in enumerate(payload.get("lights", [])):
        kind = light.get("kind", "Directional")
        col = _clamp_rgb(light.get("color", [1.0, 1.0, 1.0]), 0.0, 100.0)
        inten = max(0.0, float(light.get("intensity", 1.0)))
        if inten <= 0.0:
            continue
        pos = list(light.get("position", [0.0, 0.0, 5.0]))
        tgt = list(light.get("target", payload["scene_center"]))
        direction = _normalize(light.get("direction", [0.0, 0.0, -1.0]))
        size = max(1e-4, float(light.get("size", scene_radius)))
        key = f"light_{idx}"

        if kind == "Directional":
            scene_dict[key] = {
                "type": "directional",
                "direction": direction,
                "irradiance": {"type": "rgb", "value": [c * inten * 0.55 for c in col]},
            }
        elif kind == "Point":
            scene_dict[key] = {
                "type": "point",
                "position": pos,
                "intensity": {"type": "rgb", "value": [c * inten * point_scale for c in col]},
            }
        elif kind == "Spot":
            if _dist(pos, tgt) < 1e-9:
                tgt = [pos[k] + direction[k] for k in range(3)]
            aim_dir = _normalize([tgt[k] - pos[k] for k in range(3)])
            l_to_world = mi.ScalarTransform4f().look_at(origin=pos, target=tgt, up=_safe_up(aim_dir))
            cone_deg = max(1.0, min(175.0, float(light.get("cone_angle_deg", 42.0))))
            soft = max(0.0, min(1.0, float(light.get("spot_softness", 0.4))))
            cutoff = cone_deg * 0.5
            beam = max(0.5, cutoff * (1.0 - soft))
            scene_dict[key] = {
                "type": "spot",
                "to_world": l_to_world,
                "intensity": {"type": "rgb", "value": [c * inten * point_scale for c in col]},
                "cutoff_angle": cutoff,
                "beam_width": beam,
            }
        elif kind == "Area":
            if _dist(pos, tgt) < 1e-9:
                tgt = [pos[k] + direction[k] for k in range(3)]
            aim_dir = _normalize([tgt[k] - pos[k] for k in range(3)])
            aw = max(1e-4, float(light.get("area_width") or size))
            ah = max(1e-4, float(light.get("area_height") or size))
            d_light = max(_dist(pos, tgt), scene_radius)
            rad_scale = max(0.5, (d_light / math.sqrt(aw * ah)) ** 2 * 0.5)
            shape_type = "disk" if str(light.get("area_shape", "rect")).lower() in ("disc", "disk") else "rectangle"
            area_xf = (
                mi.ScalarTransform4f().look_at(origin=pos, target=tgt, up=_safe_up(aim_dir))
                @ mi.ScalarTransform4f().scale([aw * 0.5, ah * 0.5, 1.0])
            )
            scene_dict[key] = {
                "type": shape_type,
                "to_world": area_xf,
                "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.0, 0.0, 0.0]}},
                "emitter": {
                    "type": "area",
                    "radiance": {"type": "rgb", "value": [c * inten * rad_scale for c in col]},
                },
            }

    # Optional ground plane (excluded from AOV subject coverage mask).
    ground = payload.get("ground", {})
    if ground.get("enabled"):
        gz = float(ground.get("z", 0.0))
        g_half = max(float(ground.get("size", scene_radius * 40.0)) * 0.5, scene_radius)
        cx, cy = payload["scene_center"][0], payload["scene_center"][1]
        ground_xf = (
            mi.ScalarTransform4f().translate([cx, cy, gz])
            @ mi.ScalarTransform4f().scale([g_half, g_half, 1.0])
        )
        scene_dict["ground_plane"] = {
            "type": "rectangle",
            "to_world": ground_xf,
            "bsdf": _bsdf_for_material(ground.get("material", {})),
        }

    # AOV foreground coverage scene (only subject PLYs, no ground/fog/backdrop).
    aov_dict: dict = {
        "type": "scene",
        "integrator": {"type": "aov", "aovs": "dd.y:depth"},
        "sensor": {
            "type": "perspective",
            "fov": fov_y_deg,
            "fov_axis": "y",
            "near_clip": near_clip,
            "far_clip": far_clip,
            "to_world": cam_to_world,
            "film": {
                "type": "hdrfilm",
                "width": width,
                "height": height,
                "pixel_format": "rgb",
                "rfilter": {"type": "box"},
            },
            "sampler": {"type": "independent", "sample_count": 1},
        },
    }

    vis_by_name = {}
    for p in payload.get("parts", []):
        vis = p.get("visibility")
        if isinstance(vis, dict):
            vis_by_name[p.get("name")] = bool(vis.get("render", True))

    for idx, entry in enumerate(ply_entries):
        if not vis_by_name.get(entry.get("name"), True):
            continue
        mat = entry.get("material", {})
        shape: dict = {
            "type": "ply",
            "filename": entry["path"],
            "bsdf": _bsdf_for_material(mat),
        }
        em_strength = max(0.0, float(mat.get("emissive_strength", 0.0)))
        if em_strength > 0.0:
            em_col = _clamp_rgb(mat.get("emissive_color", [1.0, 1.0, 1.0]), 0.0, 100.0)
            shape["emitter"] = {
                "type": "area",
                "radiance": {"type": "rgb", "value": [c * em_strength for c in em_col]},
            }
        scene_dict[f"part_{idx}"] = shape
        aov_dict[f"part_{idx}"] = {"type": "ply", "filename": entry["path"]}

    return scene_dict, aov_dict


def _compute_coverage_pct(mi, aov_dict: dict, width: int, height: int) -> float:
    aov_sc = mi.load_dict(aov_dict)
    film = aov_sc.sensors()[0].film()
    aov_names = list(aov_sc.integrator().aov_names(film))
    aov_img = mi.render(aov_sc)
    channels = int(aov_img.shape[2])
    depth_idx = channels - 1
    for i, label in enumerate(aov_names):
        if "dd.y" in label or "depth" in label:
            # In rgb pixel_format, channels 0..2 are RGB and AOVs follow.
            offset = max(0, channels - len(aov_names))
            depth_idx = offset + i
            break
    data = list(aov_img.array)
    total = width * height
    if total <= 0:
        return 0.0
    hits = 0
    for idx in range(depth_idx, len(data), channels):
        v = data[idx]
        if v > 0.0 and math.isfinite(v):
            hits += 1
    return round(100.0 * hits / total, 3)


def _render_core(state, width: int, height: int, spp: int):
    mi = _load_mitsuba()
    payload = json.loads(state.scene.export_render_payload_json())
    if not payload.get("parts"):
        return mi, None, 0.0, 0

    try:
        with tempfile.TemporaryDirectory(prefix="nullmesh_ply_") as tmpdir:
            ply_entries = json.loads(state.scene.export_part_plys(tmpdir, 1.0))
            if not ply_entries:
                return mi, None, 0.0, 0
            scene_dict, aov_dict = _build_scene_dicts(mi, payload, ply_entries, width, height, spp)
            coverage = _compute_coverage_pct(mi, aov_dict, width, height)
            sc = mi.load_dict(scene_dict)
            _ = sc.sensors()[0].film()
            img = mi.render(sc)
            channels = int(img.shape[2])
            return mi, img, coverage, channels
    except RuntimeError as e:
        raise NullMeshError(f"pathtrace failed: {e}") from e


def _dark_rgb24(payload: dict, width: int, height: int) -> bytes:
    bg = _clamp_rgb(payload.get("background_color", [0.022, 0.028, 0.042]), 0.0, 1.0)
    return linear_rgba_to_srgb_rgb24(bg * (width * height), 3)


def render_pathtrace_rgb24(state, width: int, height: int, opts: dict | None = None) -> tuple[bytes, dict]:
    opts = opts or {}
    spp = _parse_samples(opts.get("samples"))
    started = time.perf_counter()
    mi, img, coverage, channels = _render_core(state, width, height, spp)
    if img is None:
        payload = json.loads(state.scene.export_render_payload_json())
        rgb = _dark_rgb24(payload, width, height)
        is_blank = True
    else:
        raw_pixels = list(img.array)
        rgb = linear_rgba_to_srgb_rgb24(raw_pixels, channels)
        is_blank = coverage == 0.0
    elapsed = round((time.perf_counter() - started) * 1000.0, 1)
    meta = RenderMetadata(
        type="render",
        mode="pathtrace",
        path="",
        width=width,
        height=height,
        is_blank=is_blank,
        alpha_coverage_pct=coverage,
        ms=elapsed,
        backend="mitsuba",
        adapter="scalar_rgb",
        samples=spp,
    ).to_dict()
    return rgb, meta


class PathtraceBackend:
    """Tier 3: Mitsuba 3.10.0 CPU pathtracer (scalar_rgb, res = vertical height at 16:9)."""

    def render(self, state, mode: str, res: int, out_path: str, **opts) -> RenderMetadata:
        _prepare_png(out_path)
        width, height = resolve_dims(
            res,
            opts.pop("width", None),
            opts.pop("height", None),
        )
        spp = _parse_samples(opts.pop("samples", None))
        started = time.perf_counter()
        mi, img, coverage, _channels = _render_core(state, width, height, spp)
        try:
            if img is None:
                payload = json.loads(state.scene.export_render_payload_json())
                bg = _clamp_rgb(payload.get("background_color", [0.022, 0.028, 0.042]), 0.0, 1.0)
                dark = mi.TensorXf([[bg] * width] * height)
                mi.Bitmap(dark).convert(
                    mi.Bitmap.PixelFormat.RGB,
                    mi.Struct.Type.UInt8,
                    srgb_gamma=True,
                ).write(out_path)
                is_blank = True
            else:
                mi.Bitmap(img).convert(
                    mi.Bitmap.PixelFormat.RGB,
                    mi.Struct.Type.UInt8,
                    srgb_gamma=True,
                ).write(out_path)
                is_blank = coverage == 0.0
        except RuntimeError as e:
            raise NullMeshError(f"pathtrace failed writing PNG: {e}") from e
        elapsed = round((time.perf_counter() - started) * 1000.0, 1)
        return RenderMetadata(
            type="render",
            mode="pathtrace",
            path=out_path,
            width=width,
            height=height,
            is_blank=is_blank,
            alpha_coverage_pct=coverage,
            ms=elapsed,
            backend="mitsuba",
            adapter="scalar_rgb",
            samples=spp,
        )
