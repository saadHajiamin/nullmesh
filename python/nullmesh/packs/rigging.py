"""Rigging pack: articulated mannequin, auto-rigging, poses, look-at, FABRIK IK, walk/breathe tracks, fur shells, cloth pinning, and pose mirroring."""

from __future__ import annotations

import json
import math
import random

from .._nullmesh import Scene
from ..registry import command
from ..selectors import axis_index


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


def _req_vec3(val, label: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number sequence, got {val!r}")
    return [_req_float(v, f"{label}[{i}]") for i, v in enumerate(val)]


def _req_rgb(val, label: str = "color") -> list[float]:
    c = _req_vec3(val, label)
    return [_req_float(v, f"{label}[{i}]", 0.0, 100.0) for i, v in enumerate(c)]


def _load_extra(scene: Scene) -> dict:
    raw = scene.get_extra_json()
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


def _save_extra(scene: Scene, data: dict) -> None:
    scene.set_extra_json(json.dumps(data))


def _ensure_motion(ctx) -> dict:
    if not hasattr(ctx, "motion") or ctx.motion is None:
        ctx.motion = {"easing": "ease_in_out", "camera_track": None, "part_tracks": []}
    return ctx.motion


def _vsub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _vadd(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def _vmul(a, s: float):
    return [a[0] * s, a[1] * s, a[2] * s]


def _vdot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _vlen(a) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vnorm(a, fallback=(0.0, 0.0, 1.0)) -> list[float]:
    ln = _vlen(a)
    if ln <= 1e-12:
        return list(fallback)
    return [a[0] / ln, a[1] / ln, a[2] / ln]


def _rot_euler_xyz(v: list[float], deg_xyz: list[float]) -> list[float]:
    rx, ry, rz = math.radians(deg_xyz[0]), math.radians(deg_xyz[1]), math.radians(deg_xyz[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    x, y, z = v
    # Rotate X
    y, z = y * cx - z * sx, y * sx + z * cx
    # Rotate Y
    x, z = x * cy + z * sy, -x * sy + z * cy
    # Rotate Z
    x, y = x * cz - y * sz, x * sz + y * cz
    return [x, y, z]


def _rot_between(v: list[float], from_u: list[float], to_u: list[float]) -> list[float]:
    f = _vnorm(from_u)
    t = _vnorm(to_u)
    dot = max(-1.0, min(1.0, _vdot(f, t)))
    if dot > 1.0 - 1e-8:
        return list(v)
    if dot < -1.0 + 1e-8:
        ortho = _vnorm(_vcross(f, [1.0, 0.0, 0.0] if abs(f[0]) < 0.8 else [0.0, 1.0, 0.0]))
        # 180 deg around ortho
        d = _vdot(ortho, v)
        return [2.0 * d * ortho[k] - v[k] for k in range(3)]
    axis = _vnorm(_vcross(f, t))
    ang = math.acos(dot)
    c, s = math.cos(ang), math.sin(ang)
    cr = _vcross(axis, v)
    d = _vdot(axis, v)
    return [v[k] * c + cr[k] * s + axis[k] * d * (1.0 - c) for k in range(3)]


def _apply_part_euler_pivot(scene: Scene, part_name: str, base_pos: list, pivot: list[float], deg_xyz: list[float], offset: list[float] = (0.0, 0.0, 0.0)) -> None:
    mesh = scene.get_mesh(part_name)
    px, py, pz = pivot
    new_pos = []
    for p in base_pos:
        rel = [p[0] - px, p[1] - py, p[2] - pz]
        rot = _rot_euler_xyz(rel, deg_xyz)
        new_pos.append([rot[0] + px + offset[0], rot[1] + py + offset[1], rot[2] + pz + offset[2]])
    scene.set_mesh(
        part_name,
        new_pos,
        mesh["faces"],
        mesh["uvs"] or None,
        mesh["vertex_colors"] or None,
        mesh["vertex_ao"] or None,
        mesh["edge_wear"] or None,
    )


def _unique_name(scene: Scene, base: str) -> str:
    existing = set(scene.names("all")) if len(scene) > 0 else set()
    if base not in existing and not any(n.startswith(f"{base}.") for n in existing):
        return base
    i = 2
    while f"{base}_{i}" in existing or any(n.startswith(f"{base}_{i}.") for n in existing):
        i += 1
    return f"{base}_{i}"


# Anatomical pose angles (Euler XYZ degrees around joint pivot).
_POSE_PRESETS: dict[str, dict[str, list[float]]] = {
    "standing": {
        "torso": [0.0, 0.0, 0.0],
        "head": [0.0, 0.0, 0.0],
        "left_arm": [0.0, 6.0, 0.0],
        "right_arm": [0.0, -6.0, 0.0],
        "left_leg": [0.0, 0.0, 0.0],
        "right_leg": [0.0, 0.0, 0.0],
    },
    "t_pose": {
        "torso": [0.0, 0.0, 0.0],
        "head": [0.0, 0.0, 0.0],
        "left_arm": [0.0, 88.0, 0.0],
        "right_arm": [0.0, -88.0, 0.0],
        "left_leg": [0.0, 0.0, 0.0],
        "right_leg": [0.0, 0.0, 0.0],
    },
    "sitting": {
        "torso": [5.0, 0.0, 0.0],
        "head": [-5.0, 0.0, 0.0],
        "left_arm": [42.0, 8.0, 0.0],
        "right_arm": [42.0, -8.0, 0.0],
        "left_leg": [88.0, 4.0, 0.0],
        "right_leg": [88.0, -4.0, 0.0],
    },
    "action": {
        "torso": [-16.0, 0.0, 14.0],
        "head": [10.0, 0.0, -14.0],
        "left_arm": [58.0, 18.0, 0.0],
        "right_arm": [-48.0, -22.0, 0.0],
        "left_leg": [42.0, 6.0, 0.0],
        "right_leg": [-38.0, -6.0, 0.0],
    },
    "wave": {
        "torso": [0.0, 0.0, 0.0],
        "head": [0.0, -6.0, 8.0],
        "left_arm": [0.0, 8.0, 0.0],
        "right_arm": [0.0, -145.0, 0.0],
        "left_leg": [0.0, 0.0, 0.0],
        "right_leg": [0.0, 0.0, 0.0],
    },
}


@command("shape")
def add_mannequin(
    ctx,
    height=1.75,
    pose="standing",
    pos=(0, 0, 0),
    color=(0.76, 0.72, 0.68),
    name=None,
):
    """Add an articulated parented human scale-reference mannequin anchored at `pos`."""
    h = _req_float(height, "height", 0.3, 10.0)
    ox, oy, oz = _req_vec3(pos, "pos")
    col = _req_rgb(color, "color")
    if not isinstance(pose, str) or pose not in _POSE_PRESETS:
        raise ValueError(f"unknown pose {pose!r}; use one of: {', '.join(_POSE_PRESETS)}")
    if name is None:
        name = _unique_name(ctx.scene, "mannequin")
    else:
        existing = set(ctx.scene.names("all")) if len(ctx.scene) > 0 else set()
        if any(n == name or n.startswith(f"{name}.") for n in existing):
            raise ValueError(f"name '{name}' is already used")

    s = h / 1.75
    tmp = Scene()
    # Part dimensions in meters at 1.75m stature: (kind, dims, center, pivot, parent)
    parts_spec = [
        ("pelvis", "box", (0.28 * s, 0.19 * s, 0.16 * s), (ox, oy, oz + 0.90 * s), (ox, oy, oz + 0.90 * s), None),
        ("torso", "box", (0.34 * s, 0.21 * s, 0.48 * s), (ox, oy, oz + 1.22 * s), (ox, oy, oz + 0.98 * s), f"{name}.pelvis"),
        ("head", "sphere", (0.115 * s,), (ox, oy, oz + 1.60 * s), (ox, oy, oz + 1.48 * s), f"{name}.torso"),
        ("left_arm", "cyl", (0.048 * s, 0.62 * s), (ox + 0.24 * s, oy, oz + 1.13 * s), (ox + 0.22 * s, oy, oz + 1.42 * s), f"{name}.torso"),
        ("right_arm", "cyl", (0.048 * s, 0.62 * s), (ox - 0.24 * s, oy, oz + 1.13 * s), (ox - 0.22 * s, oy, oz + 1.42 * s), f"{name}.torso"),
        ("left_leg", "cyl", (0.068 * s, 0.84 * s), (ox + 0.095 * s, oy, oz + 0.42 * s), (ox + 0.095 * s, oy, oz + 0.84 * s), f"{name}.pelvis"),
        ("right_leg", "cyl", (0.068 * s, 0.84 * s), (ox - 0.095 * s, oy, oz + 0.42 * s), (ox - 0.095 * s, oy, oz + 0.84 * s), f"{name}.pelvis"),
    ]
    sub_scenes: list[Scene] = []
    sub_labels: list[str] = []
    for label, kind, dims, center, pivot, parent in parts_spec:
        part_s = Scene()
        if kind == "box":
            part_s.add_box(dims[0], dims[1], dims[2], label)
        elif kind == "sphere":
            part_s.add_sphere(dims[0], 18, label)
        else:
            part_s.add_cylinder(dims[0], dims[1], 16, label)
        part_s.translate(center[0], center[1], center[2], label)
        part_s.apply_material(label, "matte_clay", col, 0.72, 0.0)
        sub_scenes.append(part_s)
        sub_labels.append(label)

    tmp = Scene()
    tmp.add_group(sub_scenes, name, sub_labels, "mannequin")
    for label, _, _, _, pivot, parent in parts_spec:
        tmp.set_part_meta(f"{name}.{label}", pivot=list(pivot), parent=parent, tags=["mannequin", label])
    ctx.scene.absorb(tmp)

    # Save rest vertex positions + joint metadata in extra_json so poses switch cleanly without drift.
    extra = _load_extra(ctx.scene)
    rest_meshes = {}
    joints = []
    for label, _, _, _, pivot, parent in parts_spec:
        pname = f"{name}.{label}"
        mesh = ctx.scene.get_mesh(pname)
        rest_meshes[label] = [list(p) for p in mesh["positions"]]
        joints.append({"name": label, "part": pname, "position": list(pivot), "parent": parent})
    extra.setdefault("rigs", {})[name] = {
        "kind": "mannequin",
        "height": h,
        "joints": joints,
        "bones": [
            ["pelvis", "torso"], ["torso", "head"],
            ["torso", "left_arm"], ["torso", "right_arm"],
            ["pelvis", "left_leg"], ["pelvis", "right_leg"],
        ],
        "rest_positions": rest_meshes,
    }
    extra.setdefault("poses", {})[name] = {k: [0.0, 0.0, 0.0] for k in _POSE_PRESETS["standing"]}
    _save_extra(ctx.scene, extra)
    if pose != "standing":
        set_pose(ctx, target=name, pose=pose)


@command("modifier")
def auto_rig(ctx, target="all", bones=4, axis="z"):
    """Generate a skeleton joint/bone chain with distance-based vertex skin weights stored in extra_json."""
    n_bones = _req_int(bones, "bones", 1, 24)
    ax = axis_index(axis)
    matched = ctx.scene.names(target)
    lo, hi = ctx.scene.bounds(target)
    center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
    span = max(hi[ax] - lo[ax], 1e-4)

    joints = []
    for i in range(n_bones + 1):
        jp = list(center)
        jp[ax] = lo[ax] + span * (i / n_bones)
        joints.append({"name": f"joint_{i}", "index": i, "position": jp, "parent": None if i == 0 else f"joint_{i - 1}"})
    bone_list = [
        {"name": f"bone_{i}", "start": i, "end": i + 1, "length": span / n_bones}
        for i in range(n_bones)
    ]

    weights_map = {}
    total_verts = 0
    for pname in matched:
        mesh = ctx.scene.get_mesh(pname)
        verts = mesh["positions"]
        p_weights = []
        for v in verts:
            u = max(0.0, min(1.0, (v[ax] - lo[ax]) / span))
            bf = u * n_bones
            b0 = min(n_bones - 1, int(bf))
            frac = bf - b0
            if b0 + 1 < n_bones and frac > 0.5:
                w1 = (frac - 0.5) * 1.0
                p_weights.append({f"bone_{b0}": round(1.0 - w1, 4), f"bone_{b0 + 1}": round(w1, 4)})
            elif b0 > 0 and frac < 0.5:
                w0 = (0.5 - frac) * 1.0
                p_weights.append({f"bone_{b0}": round(1.0 - w0, 4), f"bone_{b0 - 1}": round(w0, 4)})
            else:
                p_weights.append({f"bone_{b0}": 1.0})
        weights_map[pname] = p_weights
        total_verts += len(verts)

    extra = _load_extra(ctx.scene)
    extra.setdefault("rigs", {})[target] = {
        "kind": "auto_rig",
        "axis": axis,
        "parts": matched,
        "joints": joints,
        "bones": bone_list,
        "weights": weights_map,
    }
    _save_extra(ctx.scene, extra)
    return {
        "type": "auto_rig",
        "target": target,
        "axis": axis,
        "bone_count": n_bones,
        "joints": joints,
        "vertices_weighted": total_verts,
    }


def _apply_pose_dict(scene: Scene, target: str, angles: dict[str, list[float]]) -> list[str]:
    extra = _load_extra(scene)
    rig = extra.get("rigs", {}).get(target)
    rest_map = rig.get("rest_positions", {}) if isinstance(rig, dict) else {}
    joint_pivots: dict[str, list[float]] = {}
    joint_parents: dict[str, str | None] = {}
    if isinstance(rig, dict):
        for j in rig.get("joints", []):
            jname = j.get("name")
            if isinstance(jname, str):
                if isinstance(j.get("position"), list) and len(j["position"]) == 3:
                    joint_pivots[jname] = [float(c) for c in j["position"]]
                par = j.get("parent")
                joint_parents[jname] = par.split(".")[-1] if isinstance(par, str) else None

    matched = scene.names(target)
    # Build current root offset from pelvis (if translated after mannequin creation)
    root_shift = [0.0, 0.0, 0.0]
    pelvis_name = next((n for n in matched if n.split(".")[-1] == "pelvis"), None)
    if pelvis_name and "pelvis" in rest_map and rest_map["pelvis"]:
        cur_p = scene.get_mesh(pelvis_name)["positions"]
        if cur_p:
            root_shift = [cur_p[0][k] - rest_map["pelvis"][0][k] for k in range(3)]

    def _chain_to_root(short: str) -> list[str]:
        chain = [short]
        seen = {short}
        cur = joint_parents.get(short)
        while cur and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = joint_parents.get(cur)
        chain.reverse()
        return chain

    def _xform_point_chain(pt: list[float], chain: list[str]) -> list[float]:
        # Apply child-to-root rotations around each joint's rest pivot, then apply root shift.
        p = [float(pt[0]), float(pt[1]), float(pt[2])]
        for joint in reversed(chain):
            ang = angles.get(joint)
            if not ang or (ang[0] == 0.0 and ang[1] == 0.0 and ang[2] == 0.0):
                continue
            piv = joint_pivots.get(joint)
            if piv is None:
                continue
            rel = [p[0] - piv[0], p[1] - piv[1], p[2] - piv[2]]
            rot = _rot_euler_xyz(rel, ang)
            p = [rot[0] + piv[0], rot[1] + piv[1], rot[2] + piv[2]]
        return [p[0] + root_shift[0], p[1] + root_shift[1], p[2] + root_shift[2]]

    updated = []
    for pname in matched:
        short = pname.split(".")[-1]
        if short not in angles:
            continue
        meta = scene.get_part_meta(pname)
        rest_piv = joint_pivots.get(short)
        if rest_piv is None:
            piv = meta.get("pivot")
            if piv is None:
                lo, hi = scene.bounds(pname)
                piv = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, hi[2]]
            joint_pivots[short] = list(piv)
        base_pos = rest_map.get(short)
        if base_pos is None:
            base_pos = scene.get_mesh(pname)["positions"]
        chain = _chain_to_root(short)
        mesh = scene.get_mesh(pname)
        new_pos = [_xform_point_chain(p, chain) for p in base_pos]
        scene.set_mesh(
            pname,
            new_pos,
            mesh["faces"],
            mesh["uvs"] or None,
            mesh["vertex_colors"] or None,
            mesh["vertex_ao"] or None,
            mesh["edge_wear"] or None,
            face_materials=mesh.get("face_materials") or None,
        )
        updated.append(pname)
    extra.setdefault("poses", {})[target] = {k: list(v) for k, v in angles.items()}
    _save_extra(scene, extra)
    return updated


@command("modifier")
def set_pose(ctx, target="mannequin", pose="standing"):
    """Apply an anatomical preset pose (`standing`, `t_pose`, `sitting`, `action`, `wave`) to an articulated figure."""
    if not isinstance(pose, str) or pose not in _POSE_PRESETS:
        raise ValueError(f"unknown pose {pose!r}; use one of: {', '.join(_POSE_PRESETS)}")
    angles = {k: list(v) for k, v in _POSE_PRESETS[pose].items()}
    updated = _apply_pose_dict(ctx.scene, target, angles)
    if not updated:
        raise ValueError(f"no poseable limb parts found under target '{target}'")
    return {"type": "set_pose", "target": target, "pose": pose, "updated_parts": updated}


@command("modifier")
def look_at(ctx, target, point=(0.0, -5.0, 1.5), forward_axis="-y"):
    """Aim `target` (object, light, or head) toward `point` around its pivot."""
    tgt_pt = _req_vec3(point, "point")
    axis_map = {
        "x": [1.0, 0.0, 0.0], "-x": [-1.0, 0.0, 0.0],
        "y": [0.0, 1.0, 0.0], "-y": [0.0, -1.0, 0.0],
        "z": [0.0, 0.0, 1.0], "-z": [0.0, 0.0, -1.0],
    }
    if not isinstance(forward_axis, str) or forward_axis not in axis_map:
        raise ValueError(f"forward_axis must be one of {', '.join(axis_map)}, got {forward_axis!r}")
    fwd = axis_map[forward_axis]
    matched = ctx.scene.names(target)
    lo, hi = ctx.scene.bounds(target)
    pivot = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5]
    if len(matched) == 1:
        meta_piv = ctx.scene.get_part_meta(matched[0]).get("pivot")
        if meta_piv is not None:
            pivot = list(meta_piv)
    aim_dir = _vsub(tgt_pt, pivot)
    if _vlen(aim_dir) <= 1e-6:
        raise ValueError("look_at point coincides with target pivot")
    aim_u = _vnorm(aim_dir)
    for pname in matched:
        mesh = ctx.scene.get_mesh(pname)
        new_pos = [
            _vadd(pivot, _rot_between(_vsub(p, pivot), fwd, aim_u))
            for p in mesh["positions"]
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
    return {"type": "look_at", "target": target, "point": tgt_pt, "direction": aim_u, "parts": matched}


@command("modifier")
def add_ik_chain(
    ctx,
    target,
    goal,
    iterations=16,
    tolerance=0.005,
    joint_names=None,
):
    """Solve an inverse kinematics chain toward `goal` using FABRIK and update rig joints & limb geometry."""
    goal_pt = _req_vec3(goal, "goal")
    iters = _req_int(iterations, "iterations", 1, 200)
    tol = _req_float(tolerance, "tolerance", 1e-5, 1.0)

    extra = _load_extra(ctx.scene)
    rig = extra.get("rigs", {}).get(target)
    if isinstance(rig, dict) and rig.get("joints"):
        pts = [list(j["position"]) for j in rig["joints"]]
        part_refs = [j.get("part") for j in rig["joints"]]
    elif isinstance(joint_names, (list, tuple)) and len(joint_names) >= 2:
        pts = []
        part_refs = list(joint_names)
        for pn in part_refs:
            lo, hi = ctx.scene.bounds(pn)
            pts.append([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5])
    else:
        matched = ctx.scene.names(target)
        lo, hi = ctx.scene.bounds(target)
        if len(matched) >= 2:
            part_refs = list(matched)
            pts = [[(ctx.scene.bounds(p)[0][k] + ctx.scene.bounds(p)[1][k]) * 0.5 for k in range(3)] for p in part_refs]
        else:
            # Synthesize a 3-joint articulated chain along target's major axis.
            span = [hi[k] - lo[k] for k in range(3)]
            maj = max(range(3), key=lambda k: span[k])
            pts = []
            for frac in (0.0, 0.5, 1.0):
                jp = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
                jp[maj] = lo[maj] + span[maj] * frac
                pts.append(jp)
            part_refs = [None, None, None]

    if len(pts) < 2:
        raise ValueError("IK chain requires at least 2 joints")

    orig_pts = [list(p) for p in pts]
    lengths = [_vlen(_vsub(pts[i + 1], pts[i])) for i in range(len(pts) - 1)]
    root = list(pts[0])
    total_len = sum(lengths)
    dist_to_goal = _vlen(_vsub(goal_pt, root))
    converged = False
    iters_used = 0

    if dist_to_goal >= total_len:
        # Fully extended toward goal.
        dir_u = _vnorm(_vsub(goal_pt, root))
        for i in range(len(pts) - 1):
            pts[i + 1] = _vadd(pts[i], _vmul(dir_u, lengths[i]))
        iters_used = 1
    else:
        for it in range(iters):
            iters_used = it + 1
            # Backward pass (effector -> root)
            pts[-1] = list(goal_pt)
            for i in range(len(pts) - 2, -1, -1):
                d = _vlen(_vsub(pts[i + 1], pts[i]))
                if d > 1e-9:
                    r = lengths[i] / d
                    pts[i] = [(1.0 - r) * pts[i + 1][k] + r * pts[i][k] for k in range(3)]
            # Forward pass (root -> effector)
            pts[0] = list(root)
            for i in range(len(pts) - 1):
                d = _vlen(_vsub(pts[i + 1], pts[i]))
                if d > 1e-9:
                    r = lengths[i] / d
                    pts[i + 1] = [(1.0 - r) * pts[i][k] + r * pts[i + 1][k] for k in range(3)]
            if _vlen(_vsub(pts[-1], goal_pt)) <= tol:
                converged = True
                break

    end_err = _vlen(_vsub(pts[-1], goal_pt))
    # Deform auto_rig skinned meshes via Linear Blend Skinning, or transform referenced limb parts.
    existing = set(ctx.scene.names("all")) if len(ctx.scene) > 0 else set()
    if isinstance(rig, dict) and rig.get("kind") == "auto_rig" and rig.get("weights"):
        n_bones = len(pts) - 1
        bone_rest_dirs = [_vnorm(_vsub(orig_pts[bi + 1], orig_pts[bi])) for bi in range(n_bones)]
        bone_new_dirs = [_vnorm(_vsub(pts[bi + 1], pts[bi])) for bi in range(n_bones)]
        weights_map = rig["weights"]
        for pname, p_weights in weights_map.items():
            if pname not in existing:
                continue
            mesh = ctx.scene.get_mesh(pname)
            verts = mesh["positions"]
            if len(verts) != len(p_weights):
                continue
            new_pos = []
            for v, wdict in zip(verts, p_weights):
                acc = [0.0, 0.0, 0.0]
                w_sum = 0.0
                for bname, w in wdict.items():
                    try:
                        bi = int(bname.split("_")[-1])
                    except ValueError:
                        continue
                    if not (0 <= bi < n_bones):
                        continue
                    rel = _vsub(v, orig_pts[bi])
                    rot = _rot_between(rel, bone_rest_dirs[bi], bone_new_dirs[bi])
                    bp = _vadd(pts[bi], rot)
                    acc[0] += bp[0] * w
                    acc[1] += bp[1] * w
                    acc[2] += bp[2] * w
                    w_sum += w
                if w_sum > 1e-8:
                    new_pos.append([acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum])
                else:
                    new_pos.append(list(v))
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
    else:
        for i, pref in enumerate(part_refs):
            if pref and pref in existing:
                if i + 1 < len(pts):
                    old_d = _vsub(orig_pts[i + 1], orig_pts[i])
                    new_d = _vsub(pts[i + 1], pts[i])
                    if _vlen(old_d) > 1e-7 and _vlen(new_d) > 1e-7:
                        mesh = ctx.scene.get_mesh(pref)
                        new_pos = [
                            _vadd(pts[i], _rot_between(_vsub(p, orig_pts[i]), old_d, new_d))
                            for p in mesh["positions"]
                        ]
                        ctx.scene.set_mesh(
                            pref,
                            new_pos,
                            mesh["faces"],
                            mesh["uvs"] or None,
                            mesh["vertex_colors"] or None,
                            mesh["vertex_ao"] or None,
                            mesh["edge_wear"] or None,
                            face_materials=mesh.get("face_materials") or None,
                        )
                        continue
                delta = _vsub(pts[i], orig_pts[i])
                if _vlen(delta) > 1e-7:
                    ctx.scene.translate(delta[0], delta[1], delta[2], pref)

    extra.setdefault("rigs", {}).setdefault(target, {"kind": "ik_chain", "joints": [], "bones": []})
    extra["rigs"][target]["joints"] = [
        {"name": f"joint_{i}", "index": i, "position": pts[i], "part": part_refs[i]}
        for i in range(len(pts))
    ]
    extra["rigs"][target]["ik_goal"] = goal_pt
    _save_extra(ctx.scene, extra)
    return {
        "type": "ik_chain",
        "target": target,
        "goal": goal_pt,
        "joints": pts,
        "iterations": iters_used,
        "error": round(end_err, 6),
        "converged": converged,
    }


@command("lookdev")
def animate_walk(
    ctx,
    target="mannequin",
    distance=4.0,
    axis="y",
    steps=4,
    swing_deg=28.0,
    bob_amp=0.03,
    start_t=0.0,
    end_t=1.0,
):
    """Add a procedural bipedal walk cycle track along a linear path."""
    ctx.scene.names(target)
    dist = _req_float(distance, "distance", -500.0, 500.0)
    axis_index(axis)
    n_steps = _req_int(steps, "steps", 1, 100)
    sw = _req_float(swing_deg, "swing_deg", 0.0, 85.0)
    bob = _req_float(bob_amp, "bob_amp", 0.0, 2.0)
    s = _req_float(start_t, "start_t", 0.0, 1.0)
    e = _req_float(end_t, "end_t", 0.0, 1.0)
    if not (0.0 <= s < e <= 1.0):
        raise ValueError(f"start_t/end_t must satisfy 0.0 <= start_t < end_t <= 1.0, got ({s}, {e})")

    _ensure_motion(ctx).setdefault("walk_tracks", []).append(
        {
            "target": target,
            "distance": dist,
            "axis": axis,
            "steps": n_steps,
            "swing_deg": sw,
            "bob_amp": bob,
            "start_t": s,
            "end_t": e,
        }
    )


@command("lookdev")
def animate_breathe(
    ctx,
    target="mannequin",
    amplitude=0.04,
    cycles=2.0,
    start_t=0.0,
    end_t=1.0,
):
    """Add a subtle idle chest/torso breathing animation loop."""
    ctx.scene.names(target)
    amp = _req_float(amplitude, "amplitude", 0.001, 0.45)
    cyc = _req_float(cycles, "cycles", 0.1, 50.0)
    s = _req_float(start_t, "start_t", 0.0, 1.0)
    e = _req_float(end_t, "end_t", 0.0, 1.0)
    if not (0.0 <= s < e <= 1.0):
        raise ValueError(f"start_t/end_t must satisfy 0.0 <= start_t < end_t <= 1.0, got ({s}, {e})")

    _ensure_motion(ctx).setdefault("breathe_tracks", []).append(
        {
            "target": target,
            "amplitude": amp,
            "cycles": cyc,
            "start_t": s,
            "end_t": e,
        }
    )


@command("modifier")
def add_fur_shell(
    ctx,
    target,
    layers=4,
    length=None,
    density=0.65,
    color=None,
    seed=42,
    name=None,
):
    """Generate layered fuzzy displaced fur shell geometry wrapping `target`."""
    n_layers = _req_int(layers, "layers", 1, 12)
    dens = _req_float(density, "density", 0.05, 1.0)
    col_override = None if color is None else _req_rgb(color, "color")
    matched = ctx.scene.names(target)
    lo, hi = ctx.scene.bounds(target)
    diag = math.sqrt(sum((hi[k] - lo[k]) ** 2 for k in range(3)))
    fur_len = max(diag * 0.035, 0.02) if length is None else _req_float(length, "length", 0.002, strict_min=True)
    sd = _req_int(seed, "seed", -2**31, 2**31 - 1)
    rng = random.Random(sd)

    created = []
    for pname in matched:
        mesh = ctx.scene.get_mesh(pname)
        verts = mesh["positions"]
        faces = mesh["faces"]
        if not verts or not faces:
            continue
        # Smooth per-vertex outward normals.
        normals = [[0.0, 0.0, 0.0] for _ in verts]
        for f in faces:
            a, b, c = verts[f[0]], verts[f[1]], verts[f[2]]
            fn = _vcross(_vsub(b, a), _vsub(c, a))
            for vi in f:
                normals[vi][0] += fn[0]
                normals[vi][1] += fn[1]
                normals[vi][2] += fn[2]
        normals = [_vnorm(n, (0.0, 0.0, 1.0)) for n in normals]
        base_col = col_override if col_override is not None else list(mesh["material"].get("base_color", [0.48, 0.36, 0.25]))
        # Precompute per-vertex strand height multiplier.
        strand_h = [0.45 + 0.75 * rng.random() for _ in verts]
        shell_base = name or f"{pname}_fur"
        for li in range(1, n_layers + 1):
            frac = li / n_layers
            layer_pos = []
            for vi, p in enumerate(verts):
                disp = fur_len * frac * strand_h[vi]
                droop = -fur_len * 0.22 * (frac * frac)
                n = normals[vi]
                layer_pos.append([p[0] + n[0] * disp, p[1] + n[1] * disp, p[2] + n[2] * disp + droop])
            lname = _unique_name(ctx.scene, f"{shell_base}_L{li}")
            ctx.scene.add_mesh(lname, layer_pos, faces, tags=["fur_shell", "fx"])
            opacity = max(0.18, min(0.95, (1.0 - 0.65 * frac) * dens))
            tint = 0.78 + 0.32 * frac
            ctx.scene.set_material_ext(
                lname,
                json.dumps(
                    {
                        "preset": "matte_clay",
                        "base_color": [min(1.0, c * tint) for c in base_col],
                        "roughness": 0.90,
                        "sheen": 0.85,
                        "opacity": opacity,
                        "role": "fx",
                    }
                ),
            )
            created.append(lname)
    return {"type": "fur_shell", "target": target, "layers": n_layers, "created": created}


@command("modifier")
def pin_cloth(
    ctx,
    target,
    mode="top",
    indices=None,
    threshold=0.08,
):
    """Lock specified or boundary cloth vertices in `extra_json['pinned_cloth']` for drape/tear sims."""
    valid_modes = ("top", "bottom", "left", "right", "front", "back", "corners", "indices")
    if not isinstance(mode, str) or mode not in valid_modes:
        raise ValueError(f"mode must be one of {', '.join(valid_modes)}, got {mode!r}")
    thresh = _req_float(threshold, "threshold", 0.0, 0.49)
    matched = ctx.scene.names(target)
    if len(matched) != 1:
        raise ValueError(f"pin_cloth expects a single part target, got {matched!r}")
    pname = matched[0]
    verts = ctx.scene.get_mesh(pname)["positions"]
    if not verts:
        raise ValueError(f"part '{pname}' has no vertices")

    if indices is not None or mode == "indices":
        if not isinstance(indices, (list, tuple)) or not indices:
            raise ValueError("indices must be a non-empty list of integer vertex indices")
        pinned = sorted(
            {
                _req_int(idx, "indices[]", 0, len(verts) - 1)
                for idx in indices
            }
        )
    else:
        lo = [min(p[k] for p in verts) for k in range(3)]
        hi = [max(p[k] for p in verts) for k in range(3)]
        span = [max(hi[k] - lo[k], 1e-6) for k in range(3)]
        if mode == "top":
            pinned = [i for i, p in enumerate(verts) if p[2] >= hi[2] - span[2] * thresh]
        elif mode == "bottom":
            pinned = [i for i, p in enumerate(verts) if p[2] <= lo[2] + span[2] * thresh]
        elif mode == "right":
            pinned = [i for i, p in enumerate(verts) if p[0] >= hi[0] - span[0] * thresh]
        elif mode == "left":
            pinned = [i for i, p in enumerate(verts) if p[0] <= lo[0] + span[0] * thresh]
        elif mode == "back":
            pinned = [i for i, p in enumerate(verts) if p[1] >= hi[1] - span[1] * thresh]
        elif mode == "front":
            pinned = [i for i, p in enumerate(verts) if p[1] <= lo[1] + span[1] * thresh]
        else:  # corners
            pinned = [
                i for i, p in enumerate(verts)
                if (p[0] <= lo[0] + span[0] * thresh or p[0] >= hi[0] - span[0] * thresh)
                and (p[1] <= lo[1] + span[1] * thresh or p[1] >= hi[1] - span[1] * thresh)
            ]
        if not pinned:
            pinned = [0]

    extra = _load_extra(ctx.scene)
    extra.setdefault("pinned_cloth", {})[pname] = pinned
    _save_extra(ctx.scene, extra)
    return {"type": "pin_cloth", "target": pname, "mode": mode, "pinned_count": len(pinned), "indices": pinned}


@command("modifier")
def mirror_pose(ctx, target="mannequin", axis="x"):
    """Mirror an articulated figure's limb pose across the plane perpendicular to `axis`."""
    ax = axis_index(axis)
    extra = _load_extra(ctx.scene)
    cur_pose = extra.get("poses", {}).get(target)
    if not isinstance(cur_pose, dict):
        # Fallback: copy default standing pose so metadata stays consistent.
        cur_pose = {k: list(v) for k, v in _POSE_PRESETS["standing"].items()}

    def flip_ang(a: list[float]) -> list[float]:
        # Preserve rotation around `axis` and negate rotations around the other two axes.
        if ax == 0:  # Mirror across YZ plane (axis X)
            return [a[0], -a[1], -a[2]]
        if ax == 1:  # Mirror across XZ plane (axis Y)
            return [-a[0], a[1], -a[2]]
        return [-a[0], -a[1], a[2]]  # Mirror across XY plane (axis Z)

    mirrored: dict[str, list[float]] = {}
    if ax == 0:
        for k, v in cur_pose.items():
            if k.startswith("left_"):
                rk = "right_" + k[5:]
                mirrored[k] = flip_ang(cur_pose.get(rk, v))
            elif k.startswith("right_"):
                lk = "left_" + k[6:]
                mirrored[k] = flip_ang(cur_pose.get(lk, v))
            else:
                mirrored[k] = flip_ang(v)
    else:
        for k, v in cur_pose.items():
            mirrored[k] = flip_ang(v)

    updated = _apply_pose_dict(ctx.scene, target, mirrored)
    if not updated:
        raise ValueError(f"no articulated pose parts found under target '{target}'")
    return {"type": "mirror_pose", "target": target, "axis": axis, "mirrored_pose": mirrored, "updated_parts": updated}
