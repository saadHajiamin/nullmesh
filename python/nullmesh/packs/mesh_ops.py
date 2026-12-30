"""Semantic selection & mesh repair pack (Category 22, #242-#251)."""

from __future__ import annotations

import json
import math

from .._nullmesh import Scene
from ..registry import command


# --- Internal helpers (strictly self-contained, zero cross-pack imports) ---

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
        raise ValueError(f"{label} must be an integer between {lo} and {hi}, got {val!r}")
    return val


def _vec3(val, label: str) -> tuple[float, float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number sequence, got {val!r}")
    return (_num(val[0], f"{label}[0]"), _num(val[1], f"{label}[1]"), _num(val[2], f"{label}[2]"))


def _load_extra(scene: Scene) -> dict:
    raw = scene.get_extra_json()
    if not raw:
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _save_extra(scene: Scene, data: dict) -> None:
    scene.set_extra_json(json.dumps(data))


def _clear_selection_for(scene: Scene, parts: list[str]) -> None:
    extra = _load_extra(scene)
    by_part = extra.get("selections", {}).get("by_part", {})
    changed = False
    for pn in parts:
        if pn in by_part:
            del by_part[pn]
            changed = True
    if changed:
        _save_extra(scene, extra)


def _unique_name(scene: Scene, base: str) -> str:
    existing = set(scene.names("all")) if len(scene) > 0 else set()
    if base not in existing and not any(n.startswith(f"{base}.") for n in existing):
        return base
    i = 2
    while f"{base}_{i}" in existing or any(n.startswith(f"{base}_{i}.") for n in existing):
        i += 1
    return f"{base}_{i}"


def _vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vdot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vlen(a) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vnorm(a, fallback=(0.0, 0.0, 1.0)):
    ln = _vlen(a)
    if ln <= 1e-12:
        return fallback
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def _tri_props(positions: list, f) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    p0, p1, p2 = positions[f[0]], positions[f[1]], positions[f[2]]
    cr = _vcross(_vsub(p1, p0), _vsub(p2, p0))
    area2 = _vlen(cr)
    nrm = (cr[0] / area2, cr[1] / area2, cr[2] / area2) if area2 > 1e-12 else (0.0, 0.0, 0.0)
    ctr = ((p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0)
    return nrm, ctr, 0.5 * area2


def _combine_set(existing: set, incoming: set, op: str) -> list:
    if op == "replace":
        return sorted(incoming)
    if op == "add":
        return sorted(existing | incoming)
    if op == "subtract":
        return sorted(existing - incoming)
    if op == "intersect":
        return sorted(existing & incoming)
    raise ValueError(f"mode/op must be 'replace', 'add', 'subtract', or 'intersect', got {op!r}")


def _mat_slot_json(slot_item) -> str:
    if isinstance(slot_item, str):
        try:
            d = json.loads(slot_item)
        except ValueError:
            return slot_item
    else:
        d = dict(slot_item)
    if isinstance(d, dict):
        if d.get("preset") == "default":
            d.pop("preset", None)
        return json.dumps(d, sort_keys=True)
    return json.dumps(slot_item)


def _euler_zyx_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> list[list[float]]:
    cx, sx = math.cos(math.radians(rx_deg)), math.sin(math.radians(rx_deg))
    cy, sy = math.cos(math.radians(ry_deg)), math.sin(math.radians(ry_deg))
    cz, sz = math.cos(math.radians(rz_deg)), math.sin(math.radians(rz_deg))
    # R = Rz * Ry * Rx
    return [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]


def _quat_matrix(q) -> list[list[float]]:
    x, y, z, w = q
    ln = math.sqrt(x * x + y * y + z * z + w * w)
    if ln <= 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z, w = x / ln, y / ln, z / ln, w / ln
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


# --- Category 22 Commands (10) ---

_DIR_MAP = {
    "top": (0.0, 0.0, 1.0),
    "up": (0.0, 0.0, 1.0),
    "bottom": (0.0, 0.0, -1.0),
    "down": (0.0, 0.0, -1.0),
    "front": (0.0, -1.0, 0.0),
    "back": (0.0, 1.0, 0.0),
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
}


@command("modifier")
def select_faces(
    ctx,
    target,
    selector="top",
    normal=None,
    angle_deg=35.0,
    mode="replace",
    min_area=None,
    save_as=None,
):
    """Select faces semantically (`top`, `bottom`, `front`, `back`, `left`, `right`, `inner`, `outer`, `largest`, `smallest`, `flat`, `sloped`, `normal`, `all`)."""
    valid_sels = set(_DIR_MAP.keys()) | {"inner", "outer", "largest", "smallest", "normal", "all", "flat", "sloped"}
    if selector not in valid_sels:
        raise ValueError(f"unknown face selector {selector!r}; valid: {', '.join(sorted(valid_sels))}")
    ang = _num(angle_deg, "angle_deg", lo=0.0, hi=180.0)
    cos_thr = math.cos(math.radians(ang))
    ma = None if min_area is None else _num(min_area, "min_area", lo=0.0)
    ref_n = None
    if selector == "normal":
        if normal is None:
            raise ValueError("selector='normal' requires a normal=(x,y,z) vector")
        ref_n = _vnorm(_vec3(normal, "normal"))
    elif selector in _DIR_MAP:
        ref_n = _DIR_MAP[selector]

    parts = ctx.scene.names(target)
    extra = _load_extra(ctx.scene)
    sel_root = extra.setdefault("selections", {})
    by_part = sel_root.setdefault("by_part", {})
    total = 0
    counts: dict[str, int] = {}

    for pn in parts:
        m = ctx.scene.get_mesh(pn)
        pos, faces = m["positions"], m["faces"]
        if not faces:
            counts[pn] = 0
            continue
        props = [_tri_props(pos, f) for f in faces]
        cx = sum(p[0] for p in pos) / max(len(pos), 1)
        cy = sum(p[1] for p in pos) / max(len(pos), 1)
        cz = sum(p[2] for p in pos) / max(len(pos), 1)
        centroid = (cx, cy, cz)

        picked: set[int] = set()
        if selector == "all":
            picked = set(range(len(faces)))
        elif selector == "largest":
            max_a = max(pr[2] for pr in props)
            picked = {i for i, pr in enumerate(props) if pr[2] >= max_a * 0.999}
        elif selector == "smallest":
            min_a = min(pr[2] for pr in props)
            picked = {i for i, pr in enumerate(props) if pr[2] <= min_a * 1.001 + 1e-12}
        elif selector == "flat":
            picked = {i for i, (nrm, _, _) in enumerate(props) if abs(nrm[2]) >= cos_thr}
        elif selector == "sloped":
            picked = {i for i, (nrm, _, _) in enumerate(props) if abs(nrm[2]) < cos_thr and _vlen(nrm) > 1e-6}
        elif selector in ("inner", "outer"):
            for i, (nrm, ctr, _) in enumerate(props):
                dot = _vdot(_vsub(ctr, centroid), nrm)
                if (selector == "outer" and dot >= 0.0) or (selector == "inner" and dot < 0.0):
                    picked.add(i)
        else:
            assert ref_n is not None
            for i, (nrm, _, _) in enumerate(props):
                if _vdot(nrm, ref_n) >= cos_thr:
                    picked.add(i)

        if ma is not None:
            picked = {i for i in picked if props[i][2] >= ma}

        rec = by_part.setdefault(pn, {})
        prev = set(rec.get("faces", []))
        merged = _combine_set(prev, picked, mode)
        rec["faces"] = merged
        rec["face_selector"] = selector
        rec["updated_by"] = "select_faces"
        if save_as is not None:
            named = sel_root.setdefault("named", {})
            named.setdefault(str(save_as), {})[pn] = {"faces": merged, "selector": selector}
        counts[pn] = len(merged)
        total += len(merged)

    sel_root["active"] = {"kind": "faces", "parts": parts, "selector": selector}
    _save_extra(ctx.scene, extra)
    return {
        "type": "select_faces",
        "target": target,
        "selector": selector,
        "mode": mode,
        "total_faces": total,
        "counts": counts,
    }


@command("modifier")
def select_edges(
    ctx,
    target,
    mode="sharp",
    angle_deg=30.0,
    op="replace",
    save_as=None,
):
    """Select `sharp`, `boundary`, `non_manifold`, `outer` (convex sharp), `inner` (concave sharp), or `all` edges."""
    valid_modes = {"sharp", "boundary", "non_manifold", "outer", "inner", "all"}
    if mode not in valid_modes:
        raise ValueError(f"mode must be one of {sorted(valid_modes)}, got {mode!r}")
    ang = _num(angle_deg, "angle_deg", lo=0.0, hi=180.0)
    cos_thr = math.cos(math.radians(ang))

    parts = ctx.scene.names(target)
    extra = _load_extra(ctx.scene)
    sel_root = extra.setdefault("selections", {})
    by_part = sel_root.setdefault("by_part", {})
    total = 0
    counts: dict[str, int] = {}

    for pn in parts:
        m = ctx.scene.get_mesh(pn)
        pos, faces = m["positions"], m["faces"]
        edge_faces: dict[tuple[int, int], list[int]] = {}
        face_props = [_tri_props(pos, f) for f in faces]
        for fi, f in enumerate(faces):
            for u, v in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                key = (u, v) if u < v else (v, u)
                edge_faces.setdefault(key, []).append(fi)

        picked: set[tuple[int, int]] = set()
        for key, flist in edge_faces.items():
            if mode == "all":
                picked.add(key)
            elif mode == "boundary" and len(flist) == 1:
                picked.add(key)
            elif mode == "non_manifold" and len(flist) > 2:
                picked.add(key)
            elif mode in ("sharp", "outer", "inner") and len(flist) == 2:
                f0, f1 = flist[0], flist[1]
                n0, c0, _ = face_props[f0]
                n1, c1, _ = face_props[f1]
                if _vdot(n0, n1) < cos_thr:
                    if mode == "sharp":
                        picked.add(key)
                    else:
                        # Convex if c1 lies behind f0 plane: dot(c1 - c0, n0) < 0.
                        conv = _vdot(_vsub(c1, c0), n0) < 0.0
                        if (mode == "outer" and conv) or (mode == "inner" and not conv):
                            picked.add(key)

        rec = by_part.setdefault(pn, {})
        prev = {(int(e[0]), int(e[1])) for e in rec.get("edges", []) if len(e) == 2}
        merged_tuples = _combine_set(prev, picked, op)
        merged = [[u, v] for u, v in merged_tuples]
        rec["edges"] = merged
        rec["edge_selector"] = mode
        rec["updated_by"] = "select_edges"
        if save_as is not None:
            named = sel_root.setdefault("named", {})
            named.setdefault(str(save_as), {})[pn] = {"edges": merged, "mode": mode}
        counts[pn] = len(merged)
        total += len(merged)

    sel_root["active"] = {"kind": "edges", "parts": parts, "selector": mode}
    _save_extra(ctx.scene, extra)
    return {
        "type": "select_edges",
        "target": target,
        "mode": mode,
        "op": op,
        "total_edges": total,
        "counts": counts,
    }


@command("modifier")
def select_by_tag(ctx, tag, target="all", match="any", save_as=None):
    """Query objects/parts matching semantic metadata tags and store selection in `extra_json['selections']`."""
    if isinstance(tag, str):
        query_tags = [tag]
    elif isinstance(tag, (list, tuple)) and all(isinstance(t, str) for t in tag):
        query_tags = list(tag)
    else:
        raise ValueError("tag must be a string or list of strings")
    if not query_tags:
        raise ValueError("tag query cannot be empty")
    if match not in ("any", "all", "none"):
        raise ValueError(f"match must be 'any', 'all', or 'none', got {match!r}")

    qset = set(query_tags)
    candidates = ctx.scene.names(target) if len(ctx.scene) > 0 else []
    selected: list[str] = []
    for pn in candidates:
        meta = ctx.scene.get_part_meta(pn)
        ptags = set(meta.get("tags", []))
        if match == "any" and (ptags & qset):
            selected.append(pn)
        elif match == "all" and qset.issubset(ptags):
            selected.append(pn)
        elif match == "none" and not (ptags & qset):
            selected.append(pn)

    extra = _load_extra(ctx.scene)
    sel_root = extra.setdefault("selections", {})
    by_tag = sel_root.setdefault("by_tag", {})
    record = {"parts": selected, "tag": query_tags if len(query_tags) > 1 else query_tags[0], "match": match}
    by_tag["last"] = record
    if save_as is not None:
        by_tag[str(save_as)] = record
    sel_root["active"] = {"kind": "parts", "parts": selected, "selector": f"tag:{','.join(query_tags)}"}
    _save_extra(ctx.scene, extra)
    return {"type": "select_by_tag", "count": len(selected), "parts": selected, "tag": record["tag"], "match": match}


@command("modifier")
def recalculate_normals(ctx, target, mode="outward"):
    """Recalculate face winding consistently (`outward`, `inward`, or unconditional `flip`)."""
    if mode not in ("outward", "inward", "flip"):
        raise ValueError(f"mode must be 'outward', 'inward', or 'flip', got {mode!r}")

    if mode == "outward":
        return json.loads(ctx.scene.recalculate_normals(target))

    parts = ctx.scene.names(target)
    res = {"type": "recalculate_normals", "target": target, "mode": mode, "parts": parts, "flipped": 0}
    if mode == "inward":
        base = json.loads(ctx.scene.recalculate_normals(target))
        res["outward_flipped"] = base.get("flipped", 0)
    for pn in parts:
        m = ctx.scene.get_mesh(pn)
        flipped_faces = [[f[0], f[2], f[1]] for f in m["faces"]]
        fmats = list(m.get("face_materials", [])) if m.get("face_materials") else None
        ctx.scene.set_mesh(
            pn,
            m["positions"],
            flipped_faces,
            uvs=m["uvs"] or None,
            vertex_colors=m["vertex_colors"] or None,
            vertex_ao=m["vertex_ao"] or None,
            edge_wear=m["edge_wear"] or None,
            face_materials=fmats,
        )
        res["flipped"] += len(flipped_faces)
    return res


@command("modifier")
def merge_by_distance(ctx, target, distance=1e-4):
    """Weld duplicate or near-coincident vertices within `distance` and drop degenerate faces."""
    dist = _num(distance, "distance", lo=0.0)
    parts = ctx.scene.names(target)
    res = json.loads(ctx.scene.merge_by_distance(target, distance=dist))
    _clear_selection_for(ctx.scene, parts)
    return res


@command("modifier")
def fill_holes(ctx, target, max_edges=512, method="auto"):
    """Cap open boundary loops to restore manifold solidity (`auto`, `ear_clip`, or `fan`)."""
    me = _int(max_edges, "max_edges", 3, 65536)
    if method not in ("auto", "ear_clip", "fan"):
        raise ValueError(f"method must be 'auto', 'ear_clip', or 'fan', got {method!r}")
    parts = ctx.scene.names(target)

    if method in ("auto", "ear_clip"):
        res = json.loads(ctx.scene.fill_holes(target, max_hole_edges=me))
        _clear_selection_for(ctx.scene, parts)
        return res

    # Pure-Python centroid fan capping for heavily non-planar loops.
    holes_filled = 0
    faces_added = 0
    open_before = 0
    open_after = 0
    for pn in parts:
        m = ctx.scene.get_mesh(pn)
        pos = [list(p) for p in m["positions"]]
        faces = [list(f) for f in m["faces"]]
        uvs = [list(u) for u in m["uvs"]] if m["uvs"] else None
        vcols = [list(c) for c in m["vertex_colors"]] if m["vertex_colors"] else None
        fmats = list(m.get("face_materials", [])) if m.get("face_materials") else None

        edge_cnt: dict[tuple[int, int], int] = {}
        directed: list[tuple[int, int]] = []
        for f in faces:
            for u, v in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                k = (u, v) if u < v else (v, u)
                edge_cnt[k] = edge_cnt.get(k, 0) + 1
                directed.append((u, v))
        adj: dict[int, list[int]] = {}
        for u, v in directed:
            k = (u, v) if u < v else (v, u)
            if edge_cnt[k] == 1:
                open_before += 1
                adj.setdefault(v, []).append(u)  # reversed half-edge for outward cap

        visited: set[tuple[int, int]] = set()
        added_here = 0
        for su, nbrs in list(adj.items()):
            for sv in nbrs:
                if (su, sv) in visited:
                    continue
                loop = [su]
                visited.add((su, sv))
                cur = sv
                while cur != su and len(loop) <= me:
                    loop.append(cur)
                    cands = [w for w in adj.get(cur, []) if (cur, w) not in visited]
                    if not cands:
                        break
                    visited.add((cur, cands[0]))
                    cur = cands[0]
                if cur == su and 3 <= len(loop) <= me:
                    c_idx = len(pos)
                    cx = sum(pos[i][0] for i in loop) / len(loop)
                    cy = sum(pos[i][1] for i in loop) / len(loop)
                    cz = sum(pos[i][2] for i in loop) / len(loop)
                    pos.append([cx, cy, cz])
                    if uvs is not None:
                        uvs.append([0.5, 0.5])
                    if vcols is not None:
                        vcols.append([0.8, 0.8, 0.8])
                    for i in range(len(loop)):
                        a = loop[i]
                        b = loop[(i + 1) % len(loop)]
                        faces.append([c_idx, a, b])
                        if fmats is not None:
                            fmats.append(0)
                        added_here += 1
                    holes_filled += 1
                else:
                    open_after += len(loop)

        if added_here > 0:
            ctx.scene.set_mesh(pn, pos, faces, uvs=uvs, vertex_colors=vcols, face_materials=fmats)
            faces_added += added_here

    _clear_selection_for(ctx.scene, parts)
    return {
        "type": "fill_holes",
        "target": target,
        "method": method,
        "holes_filled": holes_filled,
        "faces_added": faces_added,
        "open_edges_before": open_before,
        "open_edges_after": open_after,
    }


@command("modifier")
def separate_loose_parts(ctx, target, prefix=None, by="vertices"):
    """Split disconnected mesh islands into separate named parts preserving attributes and material slots."""
    if by not in ("vertices", "edges"):
        raise ValueError(f"by must be 'vertices' or 'edges', got {by!r}")
    parts = ctx.scene.names(target)
    created_all: list[str] = []
    removed: list[str] = []

    for pn in parts:
        m = ctx.scene.get_mesh(pn)
        meta = ctx.scene.get_part_meta(pn)
        pos, faces = m["positions"], m["faces"]
        if len(faces) <= 1:
            created_all.append(pn)
            continue

        parent_uf = list(range(len(faces)))

        def find(x: int) -> int:
            while parent_uf[x] != x:
                parent_uf[x] = parent_uf[parent_uf[x]]
                x = parent_uf[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent_uf[rb] = ra

        if by == "vertices":
            v_owner: dict[int, int] = {}
            for fi, f in enumerate(faces):
                for vi in f:
                    if vi in v_owner:
                        union(fi, v_owner[vi])
                    else:
                        v_owner[vi] = fi
        else:
            e_owner: dict[tuple[int, int], int] = {}
            for fi, f in enumerate(faces):
                for u, v in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                    k = (u, v) if u < v else (v, u)
                    if k in e_owner:
                        union(fi, e_owner[k])
                    else:
                        e_owner[k] = fi

        comps: dict[int, list[int]] = {}
        for fi in range(len(faces)):
            comps.setdefault(find(fi), []).append(fi)
        if len(comps) <= 1:
            created_all.append(pn)
            continue

        uvs = m["uvs"]
        vcols = m["vertex_colors"]
        ao = m["vertex_ao"]
        wear = m["edge_wear"]
        fmats = m.get("face_materials", [])
        mslots = [_mat_slot_json(s) for s in m.get("material_slots", [])] or None
        base_mat = _mat_slot_json(m["material"])
        vis = m.get("visibility", {})
        shading_mode = m.get("shading_mode", "auto")
        smooth_ang = float(m.get("auto_smooth_angle_deg", 35.0))
        tags = list(meta.get("tags", []))
        par = meta.get("parent")

        base_name = prefix if (prefix is not None and len(parts) == 1) else pn
        new_names: list[str] = []
        ctx.scene.remove_part(pn)
        removed.append(pn)
        for idx, flist in enumerate(comps.values(), 1):
            vmap: dict[int, int] = {}
            npos, nfaces = [], []
            nuvs = [] if uvs else None
            nvcols = [] if vcols else None
            nao = [] if ao else None
            nwear = [] if wear else None
            nfmats = [] if fmats else None
            for fi in flist:
                nf = []
                for vi in faces[fi]:
                    if vi not in vmap:
                        vmap[vi] = len(npos)
                        npos.append(pos[vi])
                        if nuvs is not None:
                            nuvs.append(uvs[vi])
                        if nvcols is not None:
                            nvcols.append(vcols[vi])
                        if nao is not None:
                            nao.append(ao[vi])
                        if nwear is not None:
                            nwear.append(wear[vi])
                    nf.append(vmap[vi])
                nfaces.append(nf)
                if nfmats is not None:
                    nfmats.append(fmats[fi])
            safe_base = base_name.replace(".", "_")
            cname = _unique_name(ctx.scene, f"{safe_base}_{idx}")
            ctx.scene.add_mesh(
                cname,
                npos,
                nfaces,
                uvs=nuvs,
                vertex_colors=nvcols,
                vertex_ao=nao,
                edge_wear=nwear,
                parent=par,
                tags=tags,
                material=base_mat,
                face_materials=nfmats,
                material_slots=mslots,
            )
            ctx.scene.set_shading(cname, mode=shading_mode, angle_deg=smooth_ang)
            if vis:
                ctx.scene.set_visibility(
                    cname,
                    viewport=vis.get("viewport"),
                    render=vis.get("render"),
                    shadow=vis.get("shadow"),
                    ray=vis.get("ray"),
                    shadow_catcher=m.get("shadow_catcher"),
                    holdout=m.get("holdout"),
                )
            new_names.append(cname)
        created_all.extend(new_names)

    if removed:
        _clear_selection_for(ctx.scene, removed)
    return {"type": "separate_loose_parts", "target": target, "by": by, "parts": created_all, "count": len(created_all)}


@command("modifier")
def join_meshes(ctx, targets, name=None, preserve_slots=True, remove_originals=True):
    """Merge multiple meshes into one while preserving per-face material slots with index offsets."""
    if not isinstance(preserve_slots, bool) or not isinstance(remove_originals, bool):
        raise ValueError("preserve_slots and remove_originals must be bools")
    if isinstance(targets, str):
        pnames = ctx.scene.names(targets)
    elif isinstance(targets, (list, tuple)) and all(isinstance(t, str) for t in targets):
        seen: set[str] = set()
        pnames = []
        for t in targets:
            for pn in ctx.scene.names(t):
                if pn not in seen:
                    seen.add(pn)
                    pnames.append(pn)
    else:
        raise ValueError("targets must be a selector string or list of part names")
    if len(pnames) < 2:
        raise ValueError(f"join_meshes requires at least 2 parts, got {pnames!r}")

    meshes = [ctx.scene.get_mesh(pn) for pn in pnames]
    metas = [ctx.scene.get_part_meta(pn) for pn in pnames]

    has_uvs = any(bool(m["uvs"]) for m in meshes)
    has_vcol = any(bool(m["vertex_colors"]) for m in meshes)
    has_ao = any(bool(m["vertex_ao"]) for m in meshes)
    has_wear = any(bool(m["edge_wear"]) for m in meshes)

    positions: list = []
    faces: list = []
    uvs = [] if has_uvs else None
    vcols = [] if has_vcol else None
    ao = [] if has_ao else None
    wear = [] if has_wear else None
    face_mats: list[int] = []
    slot_list_json: list[str] = []
    base_mat_json = _mat_slot_json(meshes[0]["material"])
    slot_dedup: dict[str, int] = {base_mat_json: 0}
    tags_union: list[str] = []
    seen_tags: set[str] = set()

    def register_slot(mat_json_str: str) -> int:
        if mat_json_str in slot_dedup:
            return slot_dedup[mat_json_str]
        idx = len(slot_list_json) + 1  # slot 0 is base material
        slot_list_json.append(mat_json_str)
        slot_dedup[mat_json_str] = idx
        return idx

    for m, meta in zip(meshes, metas):
        v_off = len(positions)
        nv = len(m["positions"])
        positions.extend(m["positions"])
        faces.extend([[f[0] + v_off, f[1] + v_off, f[2] + v_off] for f in m["faces"]])
        if uvs is not None:
            uvs.extend(m["uvs"] if m["uvs"] else [[0.0, 0.0]] * nv)
        if vcols is not None:
            vcols.extend(m["vertex_colors"] if m["vertex_colors"] else [[0.8, 0.8, 0.8]] * nv)
        if ao is not None:
            ao.extend(m["vertex_ao"] if m["vertex_ao"] else [1.0] * nv)
        if wear is not None:
            wear.extend(m["edge_wear"] if m["edge_wear"] else [0.0] * nv)
        for t in meta.get("tags", []):
            if t not in seen_tags:
                seen_tags.add(t)
                tags_union.append(t)

        if preserve_slots:
            part_base_j = _mat_slot_json(m["material"])
            local_map = {0: register_slot(part_base_j)}
            for k, slot_mat in enumerate(m.get("material_slots", []), 1):
                local_map[k] = register_slot(_mat_slot_json(slot_mat))
            src_fm = m.get("face_materials", [])
            if src_fm and len(src_fm) == len(m["faces"]):
                face_mats.extend(local_map.get(int(si), local_map[0]) for si in src_fm)
            else:
                face_mats.extend([local_map[0]] * len(m["faces"]))

    out_name = _unique_name(ctx.scene, name if name is not None else f"{pnames[0]}_joined")
    ctx.scene.add_mesh(
        out_name,
        positions,
        faces,
        uvs=uvs,
        vertex_colors=vcols,
        vertex_ao=ao,
        edge_wear=wear,
        tags=tags_union,
        material=base_mat_json,
        face_materials=face_mats if (preserve_slots and slot_list_json) else None,
        material_slots=slot_list_json if (preserve_slots and slot_list_json) else None,
    )
    if remove_originals:
        for pn in pnames:
            ctx.scene.remove_part(pn)
        _clear_selection_for(ctx.scene, pnames)
    return {
        "type": "join_meshes",
        "name": out_name,
        "joined": pnames,
        "vertices": len(positions),
        "faces": len(faces),
        "material_slots": len(slot_list_json) + 1,
    }


@command("modifier")
def apply_transforms(ctx, target, location=False, rotation=True, scale=True):
    """Bake tracked scale/rotation (and optional location pivot reset) into vertex coordinates and detach instances."""
    if not isinstance(location, bool) or not isinstance(rotation, bool) or not isinstance(scale, bool):
        raise ValueError("location, rotation, and scale must be bools")
    parts = ctx.scene.names(target)
    extra = _load_extra(ctx.scene)
    xforms = extra.get("transforms", {})
    applied: list[str] = []

    for pn in parts:
        m = ctx.scene.get_mesh(pn)
        pos = [list(p) for p in m["positions"]]

        tr = xforms.get(pn)
        if isinstance(tr, dict):
            # set_transform() writes baked world vertices and stores TRS metadata for idempotent re-application.
            if rotation:
                if not scale:
                    old_mat = tr.get("mat3")
                    old_scale = tr.get("scale")
                    if (
                        isinstance(old_mat, list)
                        and len(old_mat) == 3
                        and isinstance(old_scale, list)
                        and len(old_scale) == 3
                    ):
                        tr["scale"] = [
                            max(
                                1e-12,
                                math.sqrt(
                                    sum((float(old_mat[i][j]) * float(old_scale[j])) ** 2 for j in range(3))
                                ),
                            )
                            for i in range(3)
                        ]
                tr["rotation_deg"] = [0.0, 0.0, 0.0]
                tr["quaternion"] = None
                tr["mat3"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            if scale:
                tr["scale"] = [1.0, 1.0, 1.0]
            if location:
                tr["position"] = [0.0, 0.0, 0.0]

        fmats = list(m.get("face_materials", [])) if m.get("face_materials") else None
        # set_mesh always detaches CoW instance_of / instance_offset cleanly.
        ctx.scene.set_mesh(
            pn,
            pos,
            m["faces"],
            uvs=m["uvs"] or None,
            vertex_colors=m["vertex_colors"] or None,
            vertex_ao=m["vertex_ao"] or None,
            edge_wear=m["edge_wear"] or None,
            face_materials=fmats,
        )
        if location:
            ctx.scene.set_part_meta(pn, pivot=[0.0, 0.0, 0.0])
        applied.append(pn)

    if xforms:
        _save_extra(ctx.scene, extra)
    return {"type": "apply_transforms", "target": target, "parts": applied, "location": location, "rotation": rotation, "scale": scale}


@command("modifier")
def set_shading(ctx, target, mode="auto", angle_deg=35.0):
    """Set mesh shading mode (`flat`, `smooth`, `auto`, or `weighted`) and auto-smooth crease angle."""
    if mode not in ("flat", "smooth", "auto", "weighted"):
        raise ValueError(f"mode must be 'flat', 'smooth', 'auto', or 'weighted', got {mode!r}")
    ang = _num(angle_deg, "angle_deg", lo=0.0, hi=180.0)
    parts = ctx.scene.names(target)
    ctx.scene.set_shading(target, mode=mode, angle_deg=ang)
    return {"type": "set_shading", "target": target, "mode": mode, "angle_deg": ang, "parts": parts}
