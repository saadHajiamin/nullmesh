"""Scene Graph, Transforms & Agent Discovery pack (Cat 25, 9 commands)."""

from __future__ import annotations

import ast
import copy
import difflib
import json
import math
import re
from collections import deque
from pathlib import Path

from ..registry import COMMANDS, PACKS, command

_LEGAL_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")

_PACK_CATEGORIES: dict[str, str] = {
    "core": "Core Commands",
    "primitives": "Primitives & Procedural Shapes",
    "modeling": "Modeling & Mesh Modifiers",
    "deform": "Deform, Fracture & Surface Detail",
    "shaders": "Materials & Surface Lookdev",
    "materials": "Procedural Materials & Shaders",
    "nature": "Weathering, Nature & Scattering",
    "organic": "Organic, Foliage & Environments",
    "lighting": "Lighting & Studio Rigs",
    "fx": "Atmosphere, Volumetrics & FX",
    "camera_post": "Camera, Framing & Post-Processing",
    "animation": "Animation, Motion & Assembly",
    "diagnostics": "Diagnostics, Optimization & Export",
    "arch": "Architecture, Interiors & Urbanism",
    "cad": "Mechanical, CAD & Engineering Parts",
    "physics": "Physics, Fluids & Simulation",
    "mograph": "Typography, Motion Graphics & HUDs",
    "layout": "Layout, Snapping & Scene Organization",
    "rigging": "Rigging, Posing & Articulation",
    "vision": "AI-Native Vision & Spatial Passes",
    "pipeline": "Pipeline, Batching & Export",
    "curves": "2D Curves, Profiles & Precision CAD Ops",
    "mesh_ops": "Semantic Selection & Mesh Repair",
    "assets_uv": "Asset Import, UVs, Textures & Decals",
    "spatial": "Spatial Queries, Constraints & AI Guardrails",
    "scene_graph": "Scene Graph, Transforms & Agent Discovery",
    "timeline": "Timeline, Keyframes & Camera/Motion Control",
    "render_config": "Render Config, Compositing & Pipeline Handoff",
}

_CURATED_EXAMPLES: dict[str, str] = {
    "cut": 'cut("base", cylinder(0.5, 3))',
    "union": 'union("base", box(1, 1, 1))',
    "intersect": 'intersect("base", sphere(0.8))',
    "group": 'group(box(1, 1, 1), sphere(0.5), name="g")',
    "search_functions": 'search_functions("bevel", limit=5)',
    "get_function_schema": 'get_function_schema("bevel_edges")',
    "export_to_blender": 'export_to_blender(out_dir="blender_bundle", format="glb")',
}

_SCHEMA_CACHE: dict[str, tuple[tuple[int, int], list[dict]]] = {}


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


def _req_bool(val, label: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{label} must be a bool, got {val!r}")
    return val


def _req_int(val, label: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"{label} must be an integer between {lo} and {hi}, got {val!r}")
    return val


def _req_vec3(val, label: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number sequence, got {val!r}")
    return [_req_float(v, f"{label}[{i}]") for i, v in enumerate(val)]


def _req_vec4(val, label: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 4:
        raise ValueError(f"{label} must be a 4-number sequence, got {val!r}")
    return [_req_float(v, f"{label}[{i}]") for i, v in enumerate(val)]


def _load_extra(scene) -> dict:
    raw = scene.get_extra_json()
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _save_extra(scene, data: dict) -> None:
    scene.set_extra_json(json.dumps(data))


def _unique_name(scene, base: str) -> str:
    existing = set(scene.names("all")) if len(scene) > 0 else set()
    if base not in existing and not any(n.startswith(f"{base}.") for n in existing):
        return base
    i = 2
    while f"{base}_{i}" in existing or any(n.startswith(f"{base}_{i}.") for n in existing):
        i += 1
    return f"{base}_{i}"


def _euler_to_mat3(deg_xyz: list[float]) -> list[list[float]]:
    rx, ry, rz = math.radians(deg_xyz[0]), math.radians(deg_xyz[1]), math.radians(deg_xyz[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R = Rz * Ry * Rx matching _rot_euler_xyz
    return [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]


def _quat_to_mat3(q: list[float], order: str = "xyzw") -> list[list[float]]:
    if order == "wxyz":
        w, x, y, z = q
    else:
        x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 1e-12:
        raise ValueError("quaternion must be non-zero")
    x, y, z, w = x / n, y / n, z / n, w / n
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _mat3_mul_vec(m: list[list[float]], v: list[float]) -> list[float]:
    return [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]


def _mat3_transpose_mul_vec(m: list[list[float]], v: list[float]) -> list[float]:
    return [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]


def _identity_mat3() -> list[list[float]]:
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _set_mesh_preserving(scene, name: str, mesh: dict, positions: list[list[float]]) -> None:
    fm = mesh.get("face_materials") or None
    scene.set_mesh(
        name,
        positions,
        mesh["faces"],
        mesh["uvs"] or None,
        mesh["vertex_colors"] or None,
        mesh["vertex_ao"] or None,
        mesh["edge_wear"] or None,
        fm,
    )


def _prune_extra_and_motion(ctx, deleted: set[str]) -> None:
    extra = _load_extra(ctx.scene)
    changed = False

    for map_key in (
        "visibility",
        "transforms",
        "parent_links",
        "pinned_cloth",
        "rigs",
        "poses",
        "seed_nodes",
        "pbr_textures",
        "shoreline_wetness",
        "puddle_masks",
        "material_slots",
        "selections",
        "asset_scatters",
    ):
        m = extra.get(map_key)
        if isinstance(m, dict):
            removed_keys = [k for k in list(m) if k in deleted or any(k.startswith(f"{d}.") for d in deleted)]
            for k in removed_keys:
                del m[k]
                changed = True
            if map_key == "parent_links":
                for k in list(m):
                    entry = m[k]
                    if isinstance(entry, dict) and entry.get("parent") in deleted:
                        del m[k]
                        changed = True

    for list_key in ("shadow_catchers", "holdout_masks"):
        lst = extra.get(list_key)
        if isinstance(lst, list):
            new_lst = [x for x in lst if x not in deleted]
            if len(new_lst) != len(lst):
                extra[list_key] = new_lst
                changed = True

    groups = extra.get("groups")
    if isinstance(groups, dict):
        for gname in list(groups):
            if gname in deleted:
                del groups[gname]
                changed = True
            elif isinstance(groups[gname], list):
                filtered = [x for x in groups[gname] if x not in deleted]
                if len(filtered) != len(groups[gname]):
                    groups[gname] = filtered
                    changed = True
            elif isinstance(groups[gname], dict) and isinstance(groups[gname].get("members"), list):
                old_m = groups[gname]["members"]
                filtered = [x for x in old_m if x not in deleted]
                if len(filtered) != len(old_m):
                    groups[gname] = {**groups[gname], "members": filtered}
                    changed = True

    morphs = extra.get("morph_targets")
    if isinstance(morphs, dict):
        for mk in list(morphs):
            mv = morphs[mk]
            if isinstance(mv, dict) and (mv.get("target") in deleted or mv.get("target_shape") in deleted):
                del morphs[mk]
                changed = True

    if changed:
        _save_extra(ctx.scene, extra)

    motion = getattr(ctx, "motion", None)
    if isinstance(motion, dict):
        for tk in (
            "keyframes",
            "visibility_tracks",
            "morph_tracks",
            "path_follow_tracks",
            "part_tracks",
            "float_tracks",
            "walk_tracks",
            "breathe_tracks",
            "kinetic_wave_tracks",
        ):
            tracks = motion.get(tk)
            if isinstance(tracks, list):
                motion[tk] = [tr for tr in tracks if tr.get("target") not in deleted]
        ct = motion.get("camera_track_target")
        if isinstance(ct, dict) and ct.get("target") in deleted:
            motion["camera_track_target"] = None
        lp = motion.get("loop")
        if isinstance(lp, dict) and lp.get("target") in deleted:
            lp["target"] = None


def _rename_ref(val, rename_map: dict[str, str]):
    if not isinstance(val, str):
        return val
    if val in rename_map:
        return rename_map[val]
    for old, new in rename_map.items():
        if val.startswith(f"{old}."):
            return f"{new}{val[len(old):]}"
    return val


def _rename_in_extra_and_motion(state, rename_map: dict[str, str], target_prefix: str, new_prefix: str) -> None:
    full_map = dict(rename_map)
    full_map.setdefault(target_prefix, new_prefix)

    extra = _load_extra(state.scene)
    for map_key in (
        "visibility",
        "transforms",
        "parent_links",
        "pinned_cloth",
        "rigs",
        "poses",
        "groups",
        "seed_nodes",
        "pbr_textures",
        "shoreline_wetness",
        "puddle_masks",
        "material_slots",
        "selections",
        "asset_scatters",
    ):
        m = extra.get(map_key)
        if isinstance(m, dict):
            new_m = {}
            for k, v in m.items():
                nk = _rename_ref(k, full_map)
                if map_key == "parent_links" and isinstance(v, dict) and "parent" in v:
                    v = {**v, "parent": _rename_ref(v["parent"], full_map)}
                if map_key == "groups":
                    if isinstance(v, list):
                        v = [_rename_ref(x, full_map) for x in v]
                    elif isinstance(v, dict) and isinstance(v.get("members"), list):
                        v = {**v, "members": [_rename_ref(x, full_map) for x in v["members"]]}
                if map_key == "rigs" and isinstance(v, dict) and "joints" in v:
                    v = {
                        **v,
                        "joints": [
                            {**j, "part": _rename_ref(j.get("part"), full_map)} if isinstance(j, dict) else j
                            for j in v["joints"]
                        ],
                    }
                new_m[nk] = v
            extra[map_key] = new_m

    for list_key in ("shadow_catchers", "holdout_masks"):
        lst = extra.get(list_key)
        if isinstance(lst, list):
            extra[list_key] = [_rename_ref(x, full_map) for x in lst]

    morphs = extra.get("morph_targets")
    if isinstance(morphs, dict):
        for mk, mv in list(morphs.items()):
            if isinstance(mv, dict):
                mv["target"] = _rename_ref(mv.get("target"), full_map)
                if "target_shape" in mv:
                    mv["target_shape"] = _rename_ref(mv.get("target_shape"), full_map)
    _save_extra(state.scene, extra)

    ld_cam = json.loads(state.scene.get_lookdev_json()).get("camera", {})
    cam_patch = {}
    for field in ("focus_target", "target_part"):
        fv = ld_cam.get(field)
        nfv = _rename_ref(fv, full_map)
        if nfv != fv:
            cam_patch[field] = nfv
    if cam_patch:
        state.scene.set_camera_ext(json.dumps(cam_patch))

    motion = getattr(state, "motion", None)
    if isinstance(motion, dict):
        for tk in (
            "keyframes",
            "visibility_tracks",
            "morph_tracks",
            "path_follow_tracks",
            "part_tracks",
            "float_tracks",
            "walk_tracks",
            "breathe_tracks",
            "kinetic_wave_tracks",
        ):
            for tr in motion.get(tk) or []:
                if isinstance(tr, dict) and "target" in tr:
                    tr["target"] = _rename_ref(tr["target"], full_map)
                if isinstance(tr, dict) and "tiles" in tr and isinstance(tr["tiles"], list):
                    tr["tiles"] = [_rename_ref(x, full_map) for x in tr["tiles"]]
        ct = motion.get("camera_track_target")
        if isinstance(ct, dict) and "target" in ct:
            ct["target"] = _rename_ref(ct["target"], full_map)
        lp = motion.get("loop")
        if isinstance(lp, dict) and "target" in lp:
            lp["target"] = _rename_ref(lp["target"], full_map)
        for cam in (motion.get("cameras") or {}).values():
            if isinstance(cam, dict):
                if "target_part" in cam:
                    cam["target_part"] = _rename_ref(cam["target_part"], full_map)
                if "focus_target" in cam:
                    cam["focus_target"] = _rename_ref(cam["focus_target"], full_map)


_REF_KEYWORDS = frozenset({
    "name",
    "target",
    "targets",
    "parent",
    "reference",
    "focus_target",
    "target_part",
    "over",
    "support",
    "on",
    "surface",
    "other",
    "tool",
    "shape",
    "target_shape",
})
_NON_REF_POS0_CMDS = frozenset({
    "units",
    "set_easing",
    "frame_camera",
    "add_studio_light",
    "set_backdrop",
    "apply_lut",
    "add_camera",
    "switch_camera",
    "add_render_pass",
    "set_render_config",
    "set_world_environment",
    "set_color_management",
    "save_checkpoint",
    "load_checkpoint",
    "save_macro",
    "search_functions",
    "get_function_schema",
    "export",
    "export_usd",
    "export_fbx",
    "export_stl",
    "export_obj",
    "export_to_blender",
    "compress_glb",
    "render",
    "snapshot",
    "render_turntable",
    "job_status",
    "bake_sim_frame",
    "randomize_seed",
    "box",
    "cylinder",
    "sphere",
    "cone",
    "rounded_box",
    "rounded_cylinder",
    "group",
    "add_box",
    "add_cylinder",
    "add_sphere",
    "add_torus",
    "add_plane",
    "add_text_3d",
    "add_callout_label",
    "add_area_light",
    "add_neon_sign",
    "add_gobo_light",
    "add_tree",
    "add_coral",
    "add_hdri",
    "select_by_tag",
    "loop_animation",
    "snapshot_4view",
    "export_blueprint",
    "compare_render",
    "render_depth_map",
    "render_normal_map",
    "render_id_mask",
    "render_clay_pass",
    "render_contact_sheet",
    "render_wireframe_pass",
    "render_alpha_sticker",
    "batch_variants",
    "import_mesh",
    "import_svg",
    "fetch_polyhaven",
})


class _StringRefRenamer(ast.NodeTransformer):
    def __init__(self, rename_map: dict[str, str]):
        self.rename_map = rename_map
        self.replaced = False

    def _rewrite_node(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            new_val = _rename_ref(node.value, self.rename_map)
            if new_val != node.value:
                self.replaced = True
                return ast.copy_location(ast.Constant(value=new_val), node)
        elif isinstance(node, (ast.List, ast.Tuple)):
            node.elts = [self._rewrite_node(e) for e in node.elts]
        return node

    def visit_Call(self, node: ast.Call):
        func_name = node.func.id if isinstance(node.func, ast.Name) else ""
        new_args = []
        for idx, arg in enumerate(node.args):
            if isinstance(arg, ast.Call) or (isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.BitOr)):
                new_args.append(self.visit(arg))
            elif idx == 0 and func_name and func_name not in _NON_REF_POS0_CMDS:
                new_args.append(self._rewrite_node(arg))
            elif idx == 1 and func_name in ("cut", "union", "intersect", "boolean_cut", "boolean_union", "boolean_intersect", "swap_asset", "stack_vertical", "move_relative", "set_parent"):
                new_args.append(self._rewrite_node(arg))
            else:
                new_args.append(self.visit(arg))
        node.args = new_args
        for kw in node.keywords:
            if isinstance(kw.value, ast.Call) or (isinstance(kw.value, ast.BinOp) and isinstance(kw.value.op, ast.BitOr)):
                kw.value = self.visit(kw.value)
            elif kw.arg in _REF_KEYWORDS:
                kw.value = self._rewrite_node(kw.value)
        return node


@command("modifier")
def set_transform(
    ctx,
    target,
    position=None,
    rotation=None,
    quaternion=None,
    quat_order="xyzw",
    scale=None,
    space="world",
):
    """Set absolute position, Euler/quaternion rotation, and scale idempotently on `target`."""
    if rotation is not None and quaternion is not None:
        raise ValueError("pass either rotation (Euler deg) or quaternion, not both")
    if quat_order not in ("xyzw", "wxyz"):
        raise ValueError(f"quat_order must be 'xyzw' or 'wxyz', got {quat_order!r}")
    if space not in ("world", "local"):
        raise ValueError(f"space must be 'world' or 'local', got {space!r}")

    new_pos_arg = None if position is None else _req_vec3(position, "position")
    new_rot_deg = None if rotation is None else _req_vec3(rotation, "rotation")
    new_quat = None if quaternion is None else _req_vec4(quaternion, "quaternion")
    if new_quat is not None:
        new_rot_mat = _quat_to_mat3(new_quat, quat_order)
    elif new_rot_deg is not None:
        new_rot_mat = _euler_to_mat3(new_rot_deg)
    else:
        new_rot_mat = None

    if scale is None:
        new_scale = None
    elif isinstance(scale, (list, tuple)):
        new_scale = [_req_float(c, f"scale[{i}]", 0.0, strict_min=True) for i, c in enumerate(_req_vec3(scale, "scale"))]
    else:
        sv = _req_float(scale, "scale", 0.0, strict_min=True)
        new_scale = [sv, sv, sv]

    matched = ctx.scene.names(target)
    extra = _load_extra(ctx.scene)
    xforms = extra.setdefault("transforms", {})

    for pname in matched:
        mesh = ctx.scene.get_mesh(pname)
        verts = mesh["positions"]
        if not verts:
            continue
        meta = ctx.scene.get_part_meta(pname)
        prev = xforms.get(pname)
        if isinstance(prev, dict):
            prev_pos = prev["position"]
            prev_mat = prev["mat3"]
            prev_scale = prev["scale"]
        else:
            if space == "local":
                piv = meta.get("pivot")
                if piv is None:
                    lo, hi = ctx.scene.bounds(pname)
                    piv = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
                prev_pos = list(piv)
            else:
                prev_pos = [0.0, 0.0, 0.0]
            prev_mat = _identity_mat3()
            prev_scale = [1.0, 1.0, 1.0]

        eff_pos = new_pos_arg if new_pos_arg is not None else list(prev_pos)
        eff_mat = new_rot_mat if new_rot_mat is not None else prev_mat
        eff_scale = new_scale if new_scale is not None else list(prev_scale)

        # Recover rest local coordinates by inverting previous TRS, then apply new TRS.
        out_verts = []
        for v in verts:
            shifted = [v[k] - prev_pos[k] for k in range(3)]
            unrot = _mat3_transpose_mul_vec(prev_mat, shifted)
            local = [unrot[k] / prev_scale[k] for k in range(3)]
            scaled = [local[k] * eff_scale[k] for k in range(3)]
            rotated = _mat3_mul_vec(eff_mat, scaled)
            out_verts.append([eff_pos[k] + rotated[k] for k in range(3)])

        _set_mesh_preserving(ctx.scene, pname, mesh, out_verts)
        if new_pos_arg is not None or space == "local":
            ctx.scene.set_part_meta(pname, pivot=list(eff_pos))
        xforms[pname] = {
            "position": eff_pos,
            "rotation_deg": new_rot_deg if new_rot_deg is not None else (prev.get("rotation_deg") if isinstance(prev, dict) else [0.0, 0.0, 0.0]),
            "quaternion": new_quat if new_quat is not None else (prev.get("quaternion") if isinstance(prev, dict) and new_rot_deg is None else None),
            "quat_order": quat_order,
            "scale": eff_scale,
            "mat3": eff_mat,
            "space": space,
        }

    _save_extra(ctx.scene, extra)
    return {
        "type": "set_transform",
        "target": target,
        "parts": matched,
        "position": new_pos_arg,
        "rotation": new_rot_deg,
        "quaternion": new_quat,
        "scale": new_scale,
        "space": space,
    }


@command("modifier")
def move_relative(
    ctx,
    target,
    offset=(0.0, 0.0, 0.0),
    reference=None,
    anchor="center",
    align_edge=None,
    gap=0.0,
):
    """Offset `target` by `offset` or align it relative to `reference`'s bounds/edge."""
    off = _req_vec3(offset, "offset")
    g = _req_float(gap, "gap")
    valid_anchors = ("center", "min", "max", "top", "bottom", "left", "right", "front", "back")
    if anchor not in valid_anchors:
        raise ValueError(f"anchor must be one of {', '.join(valid_anchors)}, got {anchor!r}")
    if align_edge is not None and align_edge not in ("min", "center", "max"):
        raise ValueError(f"align_edge must be 'min', 'center', 'max', or None, got {align_edge!r}")

    ctx.scene.names(target)
    if reference is None:
        delta = off
    else:
        r_lo, r_hi = ctx.scene.bounds(reference)
        t_lo, t_hi = ctx.scene.bounds(target)
        r_c = [(r_lo[k] + r_hi[k]) * 0.5 for k in range(3)]
        t_c = [(t_lo[k] + t_hi[k]) * 0.5 for k in range(3)]

        delta = [0.0, 0.0, 0.0]
        if anchor in ("center", "min", "max"):
            for k in range(3):
                ref_pt = r_c[k] if anchor == "center" else (r_lo[k] if anchor == "min" else r_hi[k])
                edge_sel = align_edge or anchor
                tgt_pt = t_c[k] if edge_sel == "center" else (t_lo[k] if edge_sel == "min" else t_hi[k])
                delta[k] = (ref_pt - tgt_pt) + off[k]
            if g != 0.0:
                sgn = -1.0 if anchor == "min" else 1.0
                delta = [delta[k] + sgn * g for k in range(3)]
        else:
            axis_dir = {
                "right": (0, 1.0),
                "left": (0, -1.0),
                "back": (1, 1.0),
                "front": (1, -1.0),
                "top": (2, 1.0),
                "bottom": (2, -1.0),
            }
            ax, sgn = axis_dir[anchor]
            ref_face = r_hi[ax] if sgn > 0 else r_lo[ax]
            if align_edge == "min":
                tgt_face = t_lo[ax]
            elif align_edge == "max":
                tgt_face = t_hi[ax]
            elif align_edge == "center":
                tgt_face = t_c[ax]
            else:
                tgt_face = t_lo[ax] if sgn > 0 else t_hi[ax]
            for k in range(3):
                if k == ax:
                    delta[k] = (ref_face - tgt_face) + sgn * g + off[k]
                else:
                    delta[k] = off[k]

    ctx.scene.translate(delta[0], delta[1], delta[2], target)
    return {
        "type": "move_relative",
        "target": target,
        "reference": reference,
        "anchor": anchor,
        "delta": [round(v, 6) for v in delta],
    }


@command("modifier")
def delete_object(ctx, target, include_children=True):
    """Remove an object or group (and optionally its parented descendants) from the scene graph."""
    inc = _req_bool(include_children, "include_children")
    matched = list(ctx.scene.names(target))
    all_parts = list(ctx.scene.names("all"))
    children_map: dict[str, list[str]] = {}
    for pname in all_parts:
        parent = ctx.scene.get_part_meta(pname).get("parent")
        if parent:
            children_map.setdefault(parent, []).append(pname)

    to_delete: list[str] = []
    seen: set[str] = set()
    queue = deque(matched)
    while queue:
        cur = queue.popleft()
        if cur in seen:
            continue
        seen.add(cur)
        to_delete.append(cur)
        if inc:
            for ch in children_map.get(cur, []):
                if ch not in seen:
                    queue.append(ch)

    if not inc:
        for dname in to_delete:
            for ch in children_map.get(dname, []):
                if ch not in seen:
                    ctx.scene.set_part_meta(ch, clear_parent=True)

    for dname in to_delete:
        ctx.scene.remove_part(dname)
    _prune_extra_and_motion(ctx, seen)
    return {"type": "delete_object", "target": target, "deleted": to_delete, "count": len(to_delete)}


@command("state")
def rename_object(state, target, new_name, rewrite_history=True):
    """Rename a part or group and optionally rewrite string references in step history."""
    if not isinstance(new_name, str) or not _LEGAL_NAME_RE.fullmatch(new_name):
        raise ValueError(f"new_name must match ^[A-Za-z][A-Za-z0-9_-]{{0,63}}$, got {new_name!r}")
    do_rewrite = _req_bool(rewrite_history, "rewrite_history")
    matched = list(state.scene.names(target))
    existing = set(state.scene.names("all"))

    if len(matched) == 1 and matched[0] == target:
        rename_pairs = [(matched[0], new_name)]
    elif all(m.startswith(f"{target}.") for m in matched):
        rename_pairs = [(m, f"{new_name}{m[len(target):]}") for m in matched]
    else:
        raise ValueError(f"rename_object requires a single part or exact group prefix, got {matched!r}")

    old_set = {old for old, _ in rename_pairs}
    new_set = {new for _, new in rename_pairs}
    if len(new_set) != len(rename_pairs):
        raise ValueError("rename_object produced duplicate destination names")
    conflicts = sorted((new_set & existing) - old_set)
    if conflicts:
        raise ValueError(f"destination name(s) already exist: {', '.join(conflicts)}")

    rename_map = dict(rename_pairs)
    for old, new in rename_pairs:
        state.scene.rename_part(old, new)
    _rename_in_extra_and_motion(state, rename_map, target, new_name)

    replaced_any = False
    if do_rewrite:
        ref_map = {**rename_map, target: new_name}
        new_steps = []
        for src in state.steps:
            try:
                tree = ast.parse(src, mode="eval")
                transformer = _StringRefRenamer(ref_map)
                new_tree = transformer.visit(tree)
                if transformer.replaced:
                    replaced_any = True
                    ast.fix_missing_locations(new_tree)
                    new_steps.append(ast.unparse(new_tree))
                else:
                    new_steps.append(src)
            except SyntaxError:
                new_steps.append(src)
        state.steps = new_steps

    if not do_rewrite or not replaced_any:
        state.steps.append(f"rename_object({target!r}, {new_name!r})")

    return {
        "type": "rename_object",
        "from": target,
        "to": new_name,
        "renamed": [{"from": o, "to": n} for o, n in rename_pairs],
        "history_rewritten": bool(do_rewrite and replaced_any),
    }


@command("modifier")
def set_visibility(ctx, target, viewport=None, render=None, shadow=None, ray=None, visible=None):
    """Toggle native viewport, render, shadow, and ray visibility flags on `target`."""
    if visible is not None:
        v_bool = _req_bool(visible, "visible")
        if viewport is None:
            viewport = v_bool
        if render is None:
            render = v_bool
    flags = {}
    for key, val in (("viewport", viewport), ("render", render), ("shadow", shadow), ("ray", ray)):
        if val is not None:
            flags[key] = _req_bool(val, key)
    if not flags:
        raise ValueError("set_visibility requires at least one flag (visible, viewport, render, shadow, ray)")

    matched = list(ctx.scene.names(target))
    extra = _load_extra(ctx.scene)
    vis_map = extra.setdefault("visibility", {})
    for pname in matched:
        ctx.scene.set_visibility(
            pname,
            viewport=flags.get("viewport"),
            render=flags.get("render"),
            shadow=flags.get("shadow"),
            ray=flags.get("ray"),
        )
        cur = dict(vis_map.get(pname) or {"viewport": True, "render": True, "shadow": True, "ray": True})
        cur.update(flags)
        vis_map[pname] = cur

        meta = ctx.scene.get_part_meta(pname)
        tags = list(meta.get("tags") or [])
        if "render" in flags:
            if not flags["render"] and "hidden" not in tags:
                tags.append("hidden")
            elif flags["render"] and "hidden" in tags:
                tags.remove("hidden")
            ctx.scene.set_part_meta(pname, tags=tags)

    _save_extra(ctx.scene, extra)
    return {"type": "set_visibility", "target": target, "parts": matched, "flags": flags}


@command("modifier")
def set_parent(ctx, target, parent, keep_world_transform=True):
    """Attach `target` to `parent` transform (or clear when `parent=None`) with cycle detection."""
    keep_world = _req_bool(keep_world_transform, "keep_world_transform")
    matched = list(ctx.scene.names(target))
    extra = _load_extra(ctx.scene)
    links = extra.setdefault("parent_links", {})

    if parent is None:
        for pname in matched:
            ctx.scene.set_part_meta(pname, clear_parent=True)
            links.pop(pname, None)
        _save_extra(ctx.scene, extra)
        return {"type": "set_parent", "target": target, "parent": None, "parts": matched}

    parent_matches = list(ctx.scene.names(parent))
    if len(parent_matches) != 1:
        raise ValueError(f"parent must resolve to a single part, got {parent_matches!r}")
    p_name = parent_matches[0]

    # Cycle detection: walk ancestor chain from p_name upward.
    for child in matched:
        if child == p_name:
            raise ValueError(f"cannot parent '{child}' to itself")
        cur = p_name
        seen = {child}
        while cur:
            if cur in seen:
                raise ValueError(f"parenting '{child}' to '{p_name}' would create a cycle")
            seen.add(cur)
            cur = ctx.scene.get_part_meta(cur).get("parent")

    p_meta = ctx.scene.get_part_meta(p_name)
    p_piv = p_meta.get("pivot")
    if p_piv is None:
        plo, phi = ctx.scene.bounds(p_name)
        p_piv = [(plo[k] + phi[k]) * 0.5 for k in range(3)]

    for child in matched:
        clo, chi = ctx.scene.bounds(child)
        c_meta = ctx.scene.get_part_meta(child)
        c_piv = c_meta.get("pivot") or [(clo[k] + chi[k]) * 0.5 for k in range(3)]
        ctx.scene.set_part_meta(child, parent=p_name)
        if keep_world:
            rel_off = [c_piv[k] - p_piv[k] for k in range(3)]
            links[child] = {"parent": p_name, "relative_offset": rel_off, "keep_world_transform": True}
        else:
            delta = [p_piv[k] - c_piv[k] for k in range(3)]
            ctx.scene.translate(delta[0], delta[1], delta[2], child)
            ctx.scene.set_part_meta(child, pivot=list(p_piv))
            links[child] = {"parent": p_name, "relative_offset": [0.0, 0.0, 0.0], "keep_world_transform": False}

    _save_extra(ctx.scene, extra)
    return {
        "type": "set_parent",
        "target": target,
        "parent": p_name,
        "parts": matched,
        "keep_world_transform": keep_world,
    }


@command("modifier")
def duplicate_object(
    ctx,
    target,
    name=None,
    x=0.0,
    y=0.0,
    z=0.0,
    offset=None,
    copy_children=True,
    copy_tags=True,
):
    """Create an independent editable deep copy of `target` (separate mesh buffers and materials)."""
    inc_children = _req_bool(copy_children, "copy_children")
    inc_tags = _req_bool(copy_tags, "copy_tags")
    if offset is not None:
        delta = _req_vec3(offset, "offset")
    else:
        delta = [_req_float(x, "x"), _req_float(y, "y"), _req_float(z, "z")]

    matched = list(ctx.scene.names(target))
    all_parts = list(ctx.scene.names("all"))
    children_map: dict[str, list[str]] = {}
    for pname in all_parts:
        par = ctx.scene.get_part_meta(pname).get("parent")
        if par:
            children_map.setdefault(par, []).append(pname)

    to_copy: list[str] = []
    seen: set[str] = set()
    queue = deque(matched)
    while queue:
        cur = queue.popleft()
        if cur in seen:
            continue
        seen.add(cur)
        to_copy.append(cur)
        if inc_children:
            for ch in children_map.get(cur, []):
                if ch not in seen:
                    queue.append(ch)

    name_map: dict[str, str] = {}
    used = set(all_parts)
    is_group_prefix = bool(matched) and all(m.startswith(f"{target}.") for m in matched)
    if name is not None:
        if not isinstance(name, str) or not _LEGAL_NAME_RE.fullmatch(name):
            raise ValueError(f"name must match ^[A-Za-z][A-Za-z0-9_-]{{0,63}}$, got {name!r}")
        if len(to_copy) == 1:
            if name in used:
                raise ValueError(f"name '{name}' is already used")
            name_map[to_copy[0]] = name
        else:
            for src in to_copy:
                if src == target:
                    dst = name
                elif is_group_prefix and src.startswith(f"{target}."):
                    dst = f"{name}{src[len(target):]}"
                else:
                    base_dst = _unique_name(ctx.scene, f"{name}_{src.replace('.', '_')}")
                    dst = base_dst
                    suffix = 2
                    while dst in used:
                        dst = f"{base_dst}_{suffix}"
                        suffix += 1
                if dst in used:
                    raise ValueError(f"name '{dst}' is already used")
                used.add(dst)
                name_map[src] = dst
    elif is_group_prefix:
        group_base = _unique_name(ctx.scene, f"{target}_copy")
        for src in to_copy:
            if src.startswith(f"{target}."):
                dst = f"{group_base}{src[len(target):]}"
            else:
                base_dst = _unique_name(ctx.scene, f"{group_base}_{src.replace('.', '_')}")
                dst = base_dst
                suffix = 2
                while dst in used:
                    dst = f"{base_dst}_{suffix}"
                    suffix += 1
            if dst in used:
                raise ValueError(f"name '{dst}' is already used")
            used.add(dst)
            name_map[src] = dst
    else:
        for src in to_copy:
            base_dst = _unique_name(ctx.scene, f"{src.replace('.', '_')}_copy")
            dst = base_dst
            suffix = 2
            while dst in used:
                dst = f"{base_dst}_{suffix}"
                suffix += 1
            used.add(dst)
            name_map[src] = dst

    extra = _load_extra(ctx.scene)
    vis_map = extra.get("visibility") if isinstance(extra.get("visibility"), dict) else {}
    created: list[str] = []
    for src in to_copy:
        dst = name_map[src]
        mesh = ctx.scene.get_mesh(src)
        meta = ctx.scene.get_part_meta(src)
        mat_d = dict(mesh["material"])
        if mat_d.get("preset") == "default":
            mat_d.pop("preset", None)
        slots_raw = mesh.get("material_slots") or []
        slot_jsons = None
        if slots_raw:
            slot_jsons = []
            for sm in slots_raw:
                sd = dict(sm) if isinstance(sm, dict) else json.loads(sm)
                if sd.get("preset") == "default":
                    sd.pop("preset", None)
                slot_jsons.append(json.dumps(sd))

        new_pos = [[p[0] + delta[0], p[1] + delta[1], p[2] + delta[2]] for p in mesh["positions"]]
        piv = meta.get("pivot")
        new_piv = [piv[k] + delta[k] for k in range(3)] if piv is not None else None
        old_parent = meta.get("parent")
        new_parent = name_map.get(old_parent, old_parent)
        tags = list(meta.get("tags") or []) if inc_tags else None
        fm = list(mesh.get("face_materials") or []) or None

        add_name = dst
        if "." in dst:
            cand = f"dup_{dst.replace('.', '_')}"
            add_name = _unique_name(ctx.scene, cand)
            suffix = 2
            while add_name in used:
                add_name = f"{cand}_{suffix}"
                suffix += 1
            used.add(add_name)

        ctx.scene.add_mesh(
            add_name,
            new_pos,
            [list(f) for f in mesh["faces"]],
            [list(uv) for uv in mesh["uvs"]] if mesh.get("uvs") else None,
            [list(c) for c in mesh["vertex_colors"]] if mesh.get("vertex_colors") else None,
            list(mesh["vertex_ao"]) if mesh.get("vertex_ao") else None,
            list(mesh["edge_wear"]) if mesh.get("edge_wear") else None,
            pivot=new_piv,
            parent=new_parent,
            tags=tags or None,
            material=json.dumps(mat_d),
            face_materials=fm,
            material_slots=slot_jsons,
        )
        if add_name != dst:
            ctx.scene.rename_part(add_name, dst)
        sh_mode = mesh.get("shading_mode")
        if sh_mode:
            ctx.scene.set_shading(dst, sh_mode, float(mesh.get("auto_smooth_angle_deg", 35.0)))
        vis = mesh.get("visibility")
        if isinstance(vis, dict) or mesh.get("shadow_catcher") or mesh.get("holdout"):
            ctx.scene.set_visibility(
                dst,
                viewport=vis.get("viewport") if isinstance(vis, dict) else None,
                render=vis.get("render") if isinstance(vis, dict) else None,
                shadow=vis.get("shadow") if isinstance(vis, dict) else None,
                ray=vis.get("ray") if isinstance(vis, dict) else None,
                shadow_catcher=bool(mesh.get("shadow_catcher", False)),
                holdout=bool(mesh.get("holdout", False)),
            )
        if src in vis_map:
            extra.setdefault("visibility", {})[dst] = dict(vis_map[src])
        created.append(dst)

    _save_extra(ctx.scene, extra)
    return {"type": "duplicate_object", "source": target, "created": created, "count": len(created)}


# ---------------------------------------------------------------------------
# Pure-AST progressive-disclosure discovery (#279 & #280) — ZERO pack imports
# ---------------------------------------------------------------------------

def _unparse_safe(node) -> str | None:
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _extract_command_info(fn_node: ast.FunctionDef, pack_name: str) -> dict | None:
    cmd_kind = None
    cmd_takes = None
    for dec in fn_node.decorator_list:
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == "command":
            if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
                cmd_kind = dec.args[0].value
            if len(dec.args) > 1 and isinstance(dec.args[1], ast.Constant):
                cmd_takes = dec.args[1].value
            for kw in dec.keywords:
                if kw.arg == "takes" and isinstance(kw.value, ast.Constant):
                    cmd_takes = kw.value.value
            break
    if cmd_kind is None:
        return None

    args = fn_node.args
    pos_args = list(args.posonlyargs) + list(args.args)
    n_pos = len(pos_args)
    n_def = len(args.defaults)
    def_offset = n_pos - n_def

    params: list[dict] = []
    sig_parts: list[str] = []

    for idx, arg in enumerate(pos_args):
        if idx == 0:
            # Skip internal ctx/state parameter.
            continue
        has_def = idx >= def_offset
        def_str = _unparse_safe(args.defaults[idx - def_offset]) if has_def else None
        ann_str = _unparse_safe(arg.annotation)
        params.append({
            "name": arg.arg,
            "kind": "positional_or_keyword",
            "has_default": has_def,
            "default": def_str,
            "annotation": ann_str,
        })
        piece = arg.arg + (f": {ann_str}" if ann_str else "")
        if has_def and def_str is not None:
            piece += f"={def_str}"
        sig_parts.append(piece)

    if args.vararg is not None:
        va = args.vararg
        ann_str = _unparse_safe(va.annotation)
        params.append({
            "name": va.arg,
            "kind": "var_positional",
            "has_default": False,
            "default": None,
            "annotation": ann_str,
        })
        sig_parts.append(f"*{va.arg}" + (f": {ann_str}" if ann_str else ""))

    for idx, kw_arg in enumerate(args.kwonlyargs):
        kw_def = args.kw_defaults[idx]
        has_def = kw_def is not None
        def_str = _unparse_safe(kw_def) if has_def else None
        ann_str = _unparse_safe(kw_arg.annotation)
        params.append({
            "name": kw_arg.arg,
            "kind": "keyword_only",
            "has_default": has_def,
            "default": def_str,
            "annotation": ann_str,
        })
        piece = kw_arg.arg + (f": {ann_str}" if ann_str else "")
        if has_def and def_str is not None:
            piece += f"={def_str}"
        sig_parts.append(piece)

    doc = (ast.get_docstring(fn_node) or "").strip()
    summary = doc.splitlines()[0].strip() if doc else ""
    signature = f"{fn_node.name}({', '.join(sig_parts)})"

    if fn_node.name in _CURATED_EXAMPLES:
        example = _CURATED_EXAMPLES[fn_node.name]
    else:
        ex_args = []
        for p in params:
            if not p["has_default"] and p["kind"] == "positional_or_keyword":
                if p["name"] in ("target", "targets"):
                    ex_args.append('"box1"')
                elif p["name"] in ("out", "path", "out_path"):
                    ex_args.append('"output.png"')
                elif p["name"] == "name":
                    ex_args.append('"item"')
                elif p["name"] in ("w", "d", "h", "r", "t", "size"):
                    ex_args.append("1.0")
                elif p["name"] == "points":
                    ex_args.append("[(0,0,0), (1,0,0)]")
                else:
                    ex_args.append(f'"{p["name"]}"')
        example = f"{fn_node.name}({', '.join(ex_args)})"

    return {
        "name": fn_node.name,
        "kind": cmd_kind,
        "takes": cmd_takes,
        "pack": pack_name,
        "category": _PACK_CATEGORIES.get(pack_name, pack_name),
        "signature": signature,
        "params": params,
        "summary": summary,
        "doc": doc,
        "example": example,
    }


def _parse_file_schemas(path: Path, pack_name: str) -> list[dict]:
    st = path.stat()
    key = str(path)
    stamp = (st.st_mtime_ns, st.st_size)
    cached = _SCHEMA_CACHE.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=key)
    entries: list[dict] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            info = _extract_command_info(node, pack_name)
            if info is not None:
                entries.append(info)
    _SCHEMA_CACHE[key] = (stamp, entries)
    return entries


def _load_all_schemas() -> list[dict]:
    pkg_dir = Path(__file__).resolve().parent.parent
    commands_py = pkg_dir / "commands.py"
    packs_dir = pkg_dir / "packs"
    all_entries: list[dict] = []
    if commands_py.is_file():
        all_entries.extend(_parse_file_schemas(commands_py, "core"))
    if packs_dir.is_dir():
        for py_file in sorted(packs_dir.glob("*.py")):
            if py_file.stem.startswith("_"):
                continue
            all_entries.extend(_parse_file_schemas(py_file, py_file.stem))
    return all_entries


@command("state")
def search_functions(
    state,
    query="",
    category=None,
    pack=None,
    kind=None,
    limit=15,
    include_macros=True,
):
    """Search all registered commands and optional YAML macros via pure-AST lazy discovery."""
    del state  # state command signature; zero scene mutation
    if not isinstance(query, str):
        raise ValueError(f"query must be a string, got {query!r}")
    lim = _req_int(limit, "limit", 1, 500)
    inc_macros = _req_bool(include_macros, "include_macros")
    q = query.strip().lower()
    q_tokens = [tok for tok in re.split(r"[\s_\-]+", q) if tok]
    cat_f = category.strip().lower() if isinstance(category, str) and category.strip() else None
    pack_f = pack.strip().lower() if isinstance(pack, str) and pack.strip() else None
    kind_f = kind.strip().lower() if isinstance(kind, str) and kind.strip() else None

    entries = list(_load_all_schemas())
    if inc_macros and pack_f in (None, "macro"):
        from .. import macros

        for m in macros.list_macros_payload().get("macros", []):
            m_params = m.get("params") or {}
            sig_p = [f"{pn}={spec['default']!r}" for pn, spec in m_params.items()]
            entries.append({
                "name": m["name"],
                "kind": "macro",
                "takes": None,
                "pack": "macro",
                "category": "User Macros",
                "signature": f"{m['name']}({', '.join(sig_p)})",
                "params": [
                    {"name": pn, "kind": "keyword_or_positional", "has_default": True, "default": repr(spec["default"]), "annotation": spec.get("type")}
                    for pn, spec in m_params.items()
                ],
                "summary": (m.get("description") or "User YAML macro").splitlines()[0],
                "doc": m.get("description") or "",
                "example": f"{m['name']}()",
            })

    scored: list[tuple[int, str, dict]] = []
    for e in entries:
        if pack_f is not None and e["pack"].lower() != pack_f:
            continue
        if kind_f is not None and e["kind"].lower() != kind_f:
            continue
        if cat_f is not None and cat_f not in e["category"].lower():
            continue

        name_l = e["name"].lower()
        if not q:
            score = 1
        elif name_l == q:
            score = 100
        elif name_l.startswith(q):
            score = 80
        elif q in name_l:
            score = 60
        else:
            param_blob = " ".join(p["name"].lower() for p in e["params"])
            hay = f"{name_l} {e['category'].lower()} {e['pack'].lower()} {e['summary'].lower()} {param_blob}"
            if q in hay:
                score = 35
            elif q_tokens and all(tok in hay for tok in q_tokens):
                score = 25
            else:
                hits = sum(1 for tok in q_tokens if tok in hay)
                if hits == 0:
                    continue
                score = hits * 5
        scored.append((score, e["name"], e))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results = [
        {
            "name": e["name"],
            "signature": e["signature"],
            "kind": e["kind"],
            "pack": e["pack"],
            "category": e["category"],
            "summary": e["summary"],
        }
        for _, _, e in scored[:lim]
    ]
    return {
        "type": "search_functions",
        "query": query,
        "total_matches": len(scored),
        "returned": len(results),
        "results": results,
    }


@command("state")
def get_function_schema(state, name):
    """Fetch full typed signature, parameter defaults, docstring, and example via pure AST."""
    del state  # state command signature; zero scene mutation
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    target_name = name.strip()
    entries = _load_all_schemas()
    by_name = {e["name"]: e for e in entries}
    if target_name in by_name:
        return {"type": "function_schema", **copy.deepcopy(by_name[target_name])}

    from .. import macros

    macro = macros.load_macro(target_name)
    if macro is not None:
        m_params = macro.get("params") or {}
        sig_p = [f"{pn}={spec['default']!r}" for pn, spec in m_params.items()]
        return {
            "type": "function_schema",
            "name": macro["name"],
            "kind": "macro",
            "takes": None,
            "pack": "macro",
            "category": "User Macros",
            "signature": f"{macro['name']}({', '.join(sig_p)})",
            "params": [
                {
                    "name": pn,
                    "kind": "positional_or_keyword",
                    "has_default": True,
                    "default": repr(spec["default"]),
                    "annotation": spec.get("type"),
                }
                for pn, spec in m_params.items()
            ],
            "doc": macro.get("description") or "",
            "example": f"{macro['name']}()",
        }

    known = sorted(set(COMMANDS) | set(PACKS) | set(macros.macro_names()))
    close = difflib.get_close_matches(target_name, known, n=3)
    hint = f"; did you mean: {', '.join(close)}" if close else ""
    raise ValueError(f"unknown function '{target_name}'{hint}")
