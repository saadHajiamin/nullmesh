"""Pipeline pack: batch variants, asset swapping, seed randomization, lightmap baking, exporters, alpha stickers, checkpoints, and scene diffs."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import tempfile
from pathlib import Path

from .._nullmesh import Scene
from ..registry import METERS, command
from ..render_backend import render as render_backend_call

_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _req_float(val, label: str, min_val=None, max_val=None, strict_min: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    f = float(val)
    if min_val is not None:
        if (strict_min and f <= min_val) or (not strict_min and f < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{label} must be {op} {min_val}, got {f!r}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{label} must be <= {max_val}, got {f!r}")
    return f


def _req_int(val, label: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"{label} must be an integer between {lo} and {hi}, got {val!r}")
    return val


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8"
    ) as tmp:
        json.dump(payload, tmp, indent=1)
        tmp_path = tmp.name
    os.replace(tmp_path, path)


def _checkpoint_dir() -> Path:
    from ..dsl import nullmesh_home

    return nullmesh_home() / "checkpoints"


def _validate_checkpoint_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError(f"checkpoint name must match ^[A-Za-z0-9_-]{{1,64}}$, got {name!r}")
    return name


def _load_extra(scene: Scene) -> dict:
    raw = scene.get_extra_json()
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


def _save_extra(scene: Scene, data: dict) -> None:
    scene.set_extra_json(json.dumps(data))


@command("state")
def batch_variants(
    state,
    out_dir="variants",
    target="all",
    colors=None,
    materials=None,
    seeds=None,
    count=None,
    res=256,
    mode="realtime",
    width=None,
    height=None,
):
    """Render N scene variations across colors, materials, and/or seeds without mutating the active scene."""
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError(f"out_dir must be a non-empty path string, got {out_dir!r}")
    if mode not in ("snapshot", "realtime", "pathtrace"):
        raise ValueError(f"unsupported render mode {mode!r}; use 'snapshot', 'realtime', or 'pathtrace'")
    color_list = list(colors) if colors is not None else []
    mat_list = list(materials) if materials is not None else []
    seed_list = list(seeds) if seeds is not None else []

    if count is not None:
        n = _req_int(count, "count", 1, 64)
    else:
        n = max(len(color_list), len(mat_list), len(seed_list), 1)
    if n > 64:
        raise ValueError(f"batch_variants supports at most 64 variants, got {n}")

    # Validate target exists up front.
    state.scene.names(target)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rendered = []
    for idx in range(n):
        v_state = copy.copy(state)
        v_scene = state.scene.copy()
        v_state.scene = v_scene

        meta_entry: dict = {"index": idx}
        mat_name = mat_list[idx % len(mat_list)] if mat_list else None
        col_val = color_list[idx % len(color_list)] if color_list else None
        seed_val = seed_list[idx % len(seed_list)] if seed_list else None

        if mat_name is not None:
            patch: dict = {"preset": str(mat_name)}
            if col_val is not None:
                if not isinstance(col_val, (list, tuple)) or len(col_val) != 3:
                    raise ValueError(f"colors[{idx}] must be an RGB 3-sequence, got {col_val!r}")
                patch["base_color"] = [_req_float(c, f"colors[{idx}]", 0.0, 100.0) for c in col_val]
            v_scene.set_material_ext(target, json.dumps(patch))
            meta_entry["material"] = str(mat_name)
            if col_val is not None:
                meta_entry["color"] = patch["base_color"]
        elif col_val is not None:
            if not isinstance(col_val, (list, tuple)) or len(col_val) != 3:
                raise ValueError(f"colors[{idx}] must be an RGB 3-sequence, got {col_val!r}")
            rgb = [_req_float(c, f"colors[{idx}]", 0.0, 100.0) for c in col_val]
            v_scene.set_material_ext(target, json.dumps({"base_color": rgb}))
            meta_entry["color"] = rgb

        if seed_val is not None:
            s_int = _req_int(seed_val, f"seeds[{idx}]", -2**31, 2**31 - 1)
            extra = _load_extra(v_scene)
            extra["seed"] = s_int
            _save_extra(v_scene, extra)
            ld = json.loads(v_scene.get_lookdev_json())
            if ld.get("backdrop_mode") == "starfield":
                v_scene.set_lookdev_ext(json.dumps({"backdrop_seed": max(0, s_int)}))
            if len(seed_list) > 1:
                prng = random.Random(s_int)
                for pname in v_scene.names(target):
                    mesh = v_scene.get_mesh(pname)
                    verts = mesh["positions"]
                    if not verts:
                        continue
                    lo = [min(p[k] for p in verts) for k in range(3)]
                    hi = [max(p[k] for p in verts) for k in range(3)]
                    diag = max(math.sqrt(sum((hi[k] - lo[k]) ** 2 for k in range(3))), 1e-4)
                    amp = diag * 0.015
                    new_pos = [
                        [
                            p[0] + prng.uniform(-amp, amp),
                            p[1] + prng.uniform(-amp, amp),
                            p[2] + prng.uniform(-amp * 0.35, amp) * (0.0 if abs(p[2] - lo[2]) < 1e-5 else 1.0),
                        ]
                        for p in verts
                    ]
                    v_scene.set_mesh(
                        pname,
                        new_pos,
                        mesh["faces"],
                        mesh["uvs"] or None,
                        mesh["vertex_colors"] or None,
                        mesh["vertex_ao"] or None,
                        mesh["edge_wear"] or None,
                        face_materials=mesh.get("face_materials") or None,
                    )
            meta_entry["seed"] = s_int

        img_file = out_path / f"variant_{idx:02d}.png"
        opts = {}
        if width is not None:
            opts["width"] = width
        if height is not None:
            opts["height"] = height
        rmeta = render_backend_call(v_state, mode, res, str(img_file), **opts).to_dict()
        meta_entry["path"] = str(img_file)
        meta_entry["render"] = rmeta
        rendered.append(meta_entry)

    manifest_path = out_path / "manifest.json"
    manifest = {
        "type": "batch_variants",
        "out_dir": str(out_path),
        "target": target,
        "mode": mode,
        "count": n,
        "variants": rendered,
    }
    _atomic_write_json(manifest_path, manifest)
    return {**manifest, "manifest_path": str(manifest_path)}


@command("modifier", takes="tools")
def swap_asset(
    ctx,
    target,
    shape,
    match_scale=True,
    preserve_material=False,
):
    """Hot-swap a placeholder proxy `target` with a replacement shape or existing part while preserving transform."""
    if not isinstance(match_scale, bool):
        raise ValueError(f"match_scale must be a bool, got {match_scale!r}")
    if not isinstance(preserve_material, bool):
        raise ValueError(f"preserve_material must be a bool, got {preserve_material!r}")
    matched = ctx.scene.names(target)
    if len(matched) != 1:
        raise ValueError(f"swap_asset expects a single target part, got {matched!r}")
    tname = matched[0]
    old_meta = ctx.scene.get_part_meta(tname)
    old_mesh = ctx.scene.get_mesh(tname)
    t_lo, t_hi = ctx.scene.bounds(tname)
    t_center = [(t_lo[k] + t_hi[k]) * 0.5 for k in range(3)]
    t_span = max(t_hi[k] - t_lo[k] for k in range(3))

    if isinstance(shape, str):
        r_names = ctx.scene.names(shape)
        if len(r_names) != 1:
            raise ValueError(f"swap_asset replacement '{shape}' must match a single part, got {r_names!r}")
        rep_mesh = ctx.scene.get_mesh(r_names[0])
    elif isinstance(shape, Scene):
        r_names = shape.names("all")
        if len(r_names) != 1:
            raise ValueError(f"swap_asset shape expression must produce 1 part, got {len(r_names)}")
        rep_mesh = shape.get_mesh(r_names[0])
    else:
        raise ValueError("swap_asset expects a shape expression or part name")

    r_pos = [list(p) for p in rep_mesh["positions"]]
    if not r_pos:
        raise ValueError("swap_asset replacement mesh has no vertices")
    r_lo = [min(p[k] for p in r_pos) for k in range(3)]
    r_hi = [max(p[k] for p in r_pos) for k in range(3)]
    r_center = [(r_lo[k] + r_hi[k]) * 0.5 for k in range(3)]
    r_span = max(max(r_hi[k] - r_lo[k] for k in range(3)), 1e-6)
    sc = (t_span / r_span) if match_scale and t_span > 1e-6 else 1.0

    new_pos = [
        [t_center[k] + (p[k] - r_center[k]) * sc for k in range(3)]
        for p in r_pos
    ]
    chosen_mat = dict(old_mesh["material"] if preserve_material else rep_mesh["material"])
    if chosen_mat.get("preset") == "default":
        chosen_mat.pop("preset", None)
    mat_json = json.dumps(chosen_mat)

    existing = set(ctx.scene.names("all"))
    add_name = tname
    needs_rename = "." in tname
    if needs_rename:
        i = 0
        while f"swap_tmp_{i}" in existing:
            i += 1
        add_name = f"swap_tmp_{i}"

    # Add first before removing old part so dotted names or validation errors never destroy the old part.
    if not needs_rename:
        ctx.scene.remove_part(tname)
    ctx.scene.add_mesh(
        add_name,
        new_pos,
        rep_mesh["faces"],
        rep_mesh["uvs"] or None,
        rep_mesh["vertex_colors"] or None,
        rep_mesh["vertex_ao"] or None,
        rep_mesh["edge_wear"] or None,
        pivot=old_meta.get("pivot"),
        parent=old_meta.get("parent"),
        tags=old_meta.get("tags") or None,
        material=mat_json,
    )
    if needs_rename:
        ctx.scene.remove_part(tname)
        ctx.scene.rename_part(add_name, tname)
    old_vis = old_meta.get("visibility")
    if isinstance(old_vis, dict):
        ctx.scene.set_visibility(
            tname,
            viewport=old_vis.get("viewport"),
            render=old_vis.get("render"),
            shadow=old_vis.get("shadow"),
            ray=old_vis.get("ray"),
        )
    return {
        "type": "swap_asset",
        "target": tname,
        "scale_applied": round(sc, 6),
        "vertex_count": len(new_pos),
        "face_count": len(rep_mesh["faces"]),
        "preserved_material": preserve_material,
    }


@command("modifier")
def randomize_seed(
    ctx,
    seed=42,
    target="all",
    jitter=0.02,
):
    """Deterministically re-roll scene seed metadata and perturb procedural/noise-tagged meshes."""
    s_int = _req_int(seed, "seed", -2**31, 2**31 - 1)
    jit = _req_float(jitter, "jitter", 0.0, 0.5)
    rng = random.Random(s_int)

    extra = _load_extra(ctx.scene)
    old_seed = extra.get("seed")
    extra["seed"] = s_int
    nodes = extra.setdefault("seed_nodes", {})
    matched = ctx.scene.names(target)
    perturbed = []

    for pname in matched:
        part_seed = rng.randint(1, 10**6)
        nodes[pname] = part_seed
        if jit <= 0.0:
            continue
        meta = ctx.scene.get_part_meta(pname)
        tags = set(meta.get("tags") or [])
        mesh = ctx.scene.get_mesh(pname)
        is_proc = (
            target != "all"
            or bool(
                tags
                & {
                    "organic",
                    "terrain",
                    "rubble",
                    "moss",
                    "rock",
                    "noise",
                    "procedural",
                    "scatter",
                    "vines",
                    "crystals",
                    "mushrooms",
                    "coral",
                    "foliage",
                    "tree",
                    "greebles",
                    "voronoi",
                    "fracture",
                }
            )
        )
        if not is_proc:
            continue
        verts = mesh["positions"]
        if not verts:
            continue
        lo = [min(p[k] for p in verts) for k in range(3)]
        hi = [max(p[k] for p in verts) for k in range(3)]
        diag = max(math.sqrt(sum((hi[k] - lo[k]) ** 2 for k in range(3))), 1e-4)
        amp = diag * jit
        prng = random.Random(part_seed)
        # Preserve bottom contact slightly so seated objects don't sink wildly.
        new_pos = [
            [
                p[0] + prng.uniform(-amp, amp),
                p[1] + prng.uniform(-amp, amp),
                p[2] + prng.uniform(-amp * 0.35, amp) * (0.0 if abs(p[2] - lo[2]) < 1e-5 else 1.0),
            ]
            for p in verts
        ]
        ctx.scene.set_mesh(
            pname,
            new_pos,
            mesh["faces"],
            mesh["uvs"] or None,
            mesh["vertex_colors"] or None,
            mesh["vertex_ao"] or None,
            mesh["edge_wear"] or None,
            face_materials=mesh.get("face_materials") or None,
        )
        perturbed.append(pname)

    ld = json.loads(ctx.scene.get_lookdev_json())
    if ld.get("backdrop_mode") == "starfield":
        ctx.scene.set_lookdev_ext(json.dumps({"backdrop_seed": max(0, s_int)}))
    _save_extra(ctx.scene, extra)
    return {
        "type": "randomize_seed",
        "previous_seed": old_seed,
        "seed": s_int,
        "target": target,
        "nodes_updated": len(matched),
        "parts_perturbed": perturbed,
    }


@command("modifier")
def bake_lighting(ctx, target="all", samples=16):
    """Bake direct, shadowed, and ambient irradiance into vertex colors using the Rust raytracer."""
    n = _req_int(samples, "samples", 1, 128)
    return json.loads(ctx.scene.bake_lighting(target, n))


@command("state")
def compress_glb(state, out="model_compressed.glb", quantize_bits=14, simplify_tolerance=None):
    """Export a quantized, deduplicated GLB using glTF `KHR_mesh_quantization`."""
    if not isinstance(out, str) or Path(out).suffix.lower() != ".glb":
        raise ValueError(f"output path must end in .glb, got {out!r}")
    bits = _req_int(quantize_bits, "quantize_bits", 8, 16)
    tol = None if simplify_tolerance is None else _req_float(simplify_tolerance, "simplify_tolerance", 0.0, 10.0, strict_min=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    return json.loads(state.scene.write_compressed_glb(out, METERS[state.units], bits, tol))


@command("state")
def export_usd(state, out="scene.usda"):
    """Export the scene as a Pixar OpenUSD ASCII (`.usda`) file."""
    if not isinstance(out, str) or Path(out).suffix.lower() not in (".usda", ".usd"):
        raise ValueError(f"output path must end in .usda or .usd, got {out!r}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    return json.loads(state.scene.write_usd(out, METERS[state.units]))


@command("state")
def export_fbx(state, out="scene.fbx"):
    """Export the scene as an FBX 7.4 ASCII file for Unity/Unreal import."""
    if not isinstance(out, str) or Path(out).suffix.lower() != ".fbx":
        raise ValueError(f"output path must end in .fbx, got {out!r}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    return json.loads(state.scene.write_fbx(out, METERS[state.units]))


@command("state")
def render_alpha_sticker(
    state,
    out="sticker.png",
    res=512,
    width=None,
    height=None,
    padding_px=12,
    autocrop=True,
):
    """Render a transparent-background RGBA PNG sticker tightly cropped to foreground bounds."""
    if not isinstance(out, str) or Path(out).suffix.lower() != ".png":
        raise ValueError(f"output path must end in .png, got {out!r}")
    pad = _req_int(padding_px, "padding_px", 0, 256)
    if not isinstance(autocrop, bool):
        raise ValueError(f"autocrop must be a bool, got {autocrop!r}")
    if width is not None:
        width = _req_int(width, "width", 16, 4096)
    if height is not None:
        height = _req_int(height, "height", 16, 4096)
    if width is None and height is None:
        res = _req_int(res, "res", 16, 4096)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    return json.loads(state.scene.render_alpha_sticker(out, res, width, height, pad, autocrop))


@command("state")
def save_checkpoint(state, name="checkpoint"):
    """Atomically snapshot the complete scene state (geometry, lookdev, extra JSON, units, steps, motion)."""
    valid = _validate_checkpoint_name(name)
    path = _checkpoint_dir() / f"{valid}.json"
    scene_json_str = state.scene.to_json()
    payload = {
        "version": 1,
        "name": valid,
        "units": state.units,
        "steps": list(getattr(state, "steps", [])),
        "motion": copy.deepcopy(getattr(state, "motion", {})),
        "scene": json.loads(scene_json_str),
        "stats": state.stats() if hasattr(state, "stats") else json.loads(state.scene.analyze()),
    }
    _atomic_write_json(path, payload)
    return {
        "type": "checkpoint",
        "name": valid,
        "path": str(path),
        "parts": payload["stats"].get("parts", 0),
        "steps": len(payload["steps"]),
    }


def _load_scene_snapshot(ref: str) -> dict:
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError(f"checkpoint or scene path must be a non-empty string, got {ref!r}")
    candidate = Path(ref)
    if not candidate.is_file() and _NAME_RE.fullmatch(ref):
        candidate = _checkpoint_dir() / f"{ref}.json"
    if not candidate.is_file():
        raise ValueError(f"checkpoint or scene JSON not found: {ref!r}")
    data = json.loads(candidate.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "scene" in data and isinstance(data["scene"], dict):
        return data
    if isinstance(data, dict) and "parts" in data:
        return {"scene": data, "name": candidate.stem}
    raise ValueError(f"unrecognized scene snapshot format in {candidate}")


def _snapshot_from_state(state) -> dict:
    return {
        "name": "current",
        "units": state.units,
        "steps": list(getattr(state, "steps", [])),
        "motion": copy.deepcopy(getattr(state, "motion", {})),
        "scene": json.loads(state.scene.to_json()),
    }


def _part_summary_map(scene_dict: dict) -> dict[str, dict]:
    meshes = scene_dict.get("meshes", [])
    out: dict[str, dict] = {}
    for part in scene_dict.get("parts", []):
        name = part.get("name", "")
        mi = part.get("mesh_id", part.get("mesh_index", part.get("mesh")))
        m = meshes[mi] if isinstance(mi, int) and 0 <= mi < len(meshes) else (mi if isinstance(mi, dict) else {})
        positions = m.get("positions", [])
        faces = m.get("faces", [])
        inst_off = part.get("instance_offset") or [0.0, 0.0, 0.0]
        if positions:
            lo = [round(min(p[k] for p in positions) + inst_off[k], 6) for k in range(3)]
            hi = [round(max(p[k] for p in positions) + inst_off[k], 6) for k in range(3)]
            bounds = {"min": lo, "max": hi}
        else:
            bounds = None
        out[name] = {
            "vertex_count": len(positions),
            "face_count": len(faces),
            "bounds": bounds,
            "material": part.get("material"),
            "parent": part.get("parent"),
            "pivot": part.get("pivot"),
            "tags": sorted(part.get("tags") or []),
            "instance_of": part.get("instance_of"),
            "instance_offset": [round(float(v), 6) for v in inst_off],
        }
    return out


def _deep_diff(old, new):
    if old == new:
        return None
    if isinstance(old, dict) and isinstance(new, dict):
        sub = {}
        for k in sorted(set(old) | set(new)):
            if k not in old:
                sub[k] = {"added": new[k]}
            elif k not in new:
                sub[k] = {"removed": old[k]}
            else:
                d = _deep_diff(old[k], new[k])
                if d is not None:
                    sub[k] = d
        return sub or None
    return {"from": old, "to": new}


@command("state")
def diff_scenes(state, a, b=None):
    """Compare two saved checkpoints/scene JSONs (or checkpoint `a` vs current scene) and return only changes."""
    snap_a = _load_scene_snapshot(a)
    snap_b = _snapshot_from_state(state) if b is None else _load_scene_snapshot(b)
    scene_a = snap_a["scene"]
    scene_b = snap_b["scene"]

    parts_a = _part_summary_map(scene_a)
    parts_b = _part_summary_map(scene_b)
    added = sorted(set(parts_b) - set(parts_a))
    removed = sorted(set(parts_a) - set(parts_b))
    modified: dict[str, dict] = {}
    for pname in sorted(set(parts_a) & set(parts_b)):
        pd = _deep_diff(parts_a[pname], parts_b[pname])
        if pd is not None:
            modified[pname] = pd

    lookdev_diff = _deep_diff(scene_a.get("lookdev", {}), scene_b.get("lookdev", {})) or {}

    def parse_extra(sd: dict) -> dict:
        raw = sd.get("extra_json", "{}")
        if isinstance(raw, dict):
            return raw
        try:
            obj = json.loads(raw) if raw else {}
            return obj if isinstance(obj, dict) else {}
        except ValueError:
            return {}

    extra_diff = _deep_diff(parse_extra(scene_a), parse_extra(scene_b)) or {}
    identical = not (added or removed or modified or lookdev_diff or extra_diff)

    return {
        "type": "diff_scenes",
        "a": str(a),
        "b": "current" if b is None else str(b),
        "identical": identical,
        "added_parts": added,
        "removed_parts": removed,
        "modified_parts": modified,
        "lookdev_changes": lookdev_diff,
        "extra_changes": extra_diff,
    }


def _resolve_snapshot_path(ref: str) -> Path:
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError(f"checkpoint or scene path must be a non-empty string, got {ref!r}")
    candidate = Path(ref)
    if not candidate.is_file() and _NAME_RE.fullmatch(ref):
        candidate = _checkpoint_dir() / f"{ref}.json"
    if not candidate.is_file():
        raise ValueError(f"checkpoint or scene JSON not found: {ref!r}")
    return candidate


@command("state")
def load_checkpoint(state, name="checkpoint"):
    """Restore the active scene graph, units, motion state, and step history from a saved checkpoint."""
    path = _resolve_snapshot_path(name)
    snap = _load_scene_snapshot(str(path))
    scene_obj = snap["scene"]
    restored_scene = Scene.from_json(json.dumps(scene_obj))
    units_val = snap.get("units", "m")
    if units_val not in METERS:
        raise ValueError(f"checkpoint '{name}' has unsupported units {units_val!r}")
    raw_motion = snap.get("motion")
    if isinstance(raw_motion, dict):
        restored_motion = copy.deepcopy(raw_motion)
    else:
        restored_motion = {"easing": "ease_in_out", "camera_track": None, "part_tracks": []}
    raw_steps = snap.get("steps")
    restored_steps = [str(s) for s in raw_steps] if isinstance(raw_steps, list) else []

    state.scene = restored_scene
    state.units = units_val
    state.motion = restored_motion
    state.steps = restored_steps
    return {
        "type": "load_checkpoint",
        "name": str(snap.get("name", path.stem)),
        "path": str(path),
        "units": state.units,
        "parts": len(state.scene),
        "steps": len(state.steps),
    }
