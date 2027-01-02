"""Spatial queries, constraints, and AI guardrails pack (Category 24, #262-#271)."""

from __future__ import annotations

import json
import math

from ..registry import METERS, NullMeshError, command


# --- Internal helpers (strictly self-contained, zero cross-pack imports) ---

_REF_SIZES_M = {
    "human": 1.75,
    "person": 1.75,
    "door": 2.10,
    "chair": 0.85,
    "table": 0.75,
    "desk": 0.75,
    "car": 4.50,
    "phone": 0.15,
    "cup": 0.10,
    "mug": 0.10,
    "laptop": 0.35,
}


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


def _is_fx(scene, part_name: str) -> bool:
    m = scene.get_mesh(part_name)
    return str(m.get("material", {}).get("role", "solid")).lower() == "fx"


def _matches_target(part_name: str, target: str) -> bool:
    return target == "all" or part_name == target or part_name.startswith(f"{target}.")


def _extent_along(lo, hi, axis: str) -> float:
    sx, sy, sz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    if axis == "x":
        return sx
    if axis == "y":
        return sy
    if axis == "z":
        return sz
    if axis == "max":
        return max(sx, sy, sz)
    if axis == "min":
        return min(sx, sy, sz)
    if axis == "diag":
        return math.sqrt(sx * sx + sy * sy + sz * sz)
    raise ValueError(f"axis must be 'x', 'y', 'z', 'max', 'min', or 'diag', got {axis!r}")


# --- Category 24 Commands (10, all @command("state")) ---

@command("state")
def get_bounds(state, target="all"):
    """Return exact `(min, max, center, size, diagonal)` bounding box in meters (plus scene units if not `m`)."""
    lo, hi = state.scene.bounds(target)
    u2m = METERS[state.units]
    lo_m = [round(v * u2m, 9) for v in lo]
    hi_m = [round(v * u2m, 9) for v in hi]
    ctr_m = [round((lo_m[i] + hi_m[i]) * 0.5, 9) for i in range(3)]
    sz_m = [round(hi_m[i] - lo_m[i], 9) for i in range(3)]
    diag_m = round(math.sqrt(sum(s * s for s in sz_m)), 9)
    out = {
        "type": "bounds",
        "target": target,
        "units": state.units,
        "min": lo_m,
        "max": hi_m,
        "center": ctr_m,
        "size": sz_m,
        "diagonal": diag_m,
    }
    if state.units != "m":
        out["min_scene"] = [round(v, 9) for v in lo]
        out["max_scene"] = [round(v, 9) for v in hi]
        out["size_scene"] = [round(hi[i] - lo[i], 9) for i in range(3)]
    return out


@command("state")
def get_volume_area(state, target="all", include_fx=False):
    """Compute exact mesh volume, surface area, center of mass, and watertightness across `target`."""
    if not isinstance(include_fx, bool):
        raise ValueError("include_fx must be a bool")
    parts = [p for p in state.scene.names(target) if include_fx or not _is_fx(state.scene, p)]
    if not parts:
        raise ValueError(f"no matching parts for volume/area query on '{target}'")
    u2m = METERS[state.units]
    total_vol = 0.0
    total_area = 0.0
    com_acc = [0.0, 0.0, 0.0]
    w_sum = 0.0
    all_wt = True
    per_part = {}

    for pn in parts:
        info = json.loads(state.scene.part_mass_json(pn))
        vol = float(info.get("volume", 0.0))
        area = float(info.get("surface_area", 0.0))
        ctr = info.get("centroid", [0.0, 0.0, 0.0])
        wt = bool(info.get("watertight", False))
        all_wt = all_wt and wt
        total_vol += vol
        total_area += area
        weight = max(abs(vol), 1e-12) if abs(vol) > 1e-12 else max(area, 1e-12)
        for k in range(3):
            com_acc[k] += float(ctr[k]) * weight
        w_sum += weight
        per_part[pn] = {
            "volume_m3": round(vol * (u2m ** 3), 9),
            "area_m2": round(area * (u2m ** 2), 9),
            "watertight": wt,
        }

    com = [com_acc[k] / w_sum for k in range(3)] if w_sum > 0.0 else [0.0, 0.0, 0.0]
    return {
        "type": "volume_area",
        "target": target,
        "units": state.units,
        "volume": round(total_vol * (u2m ** 3), 9),
        "surface_area": round(total_area * (u2m ** 2), 9),
        "volume_scene": round(total_vol, 9),
        "surface_area_scene": round(total_area, 9),
        "center_of_mass": [round(c * u2m, 9) for c in com],
        "center_of_mass_scene": [round(c, 9) for c in com],
        "all_watertight": all_wt,
        "parts": per_part,
    }


@command("state")
def raycast(state, origin, direction, target="all", max_distance=None, ignore_fx=True):
    """Cast a ray and return exact hit coordinates, object name, surface normal, distance, and face index."""
    orig = list(_vec3(origin, "origin"))
    d = _vec3(direction, "direction")
    dlen = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    if dlen <= 1e-12:
        raise ValueError("direction must be non-zero")
    unit_d = [d[0] / dlen, d[1] / dlen, d[2] / dlen]
    md = None if max_distance is None else _num(max_distance, "max_distance", gt=0.0)
    if not isinstance(ignore_fx, bool):
        raise ValueError("ignore_fx must be a bool")

    candidates = state.scene.names(target) if len(state.scene) > 0 else []
    best = None
    has_fx = any(_is_fx(state.scene, p) for p in candidates) if ignore_fx else False
    if ignore_fx and has_fx:
        for pn in candidates:
            if _is_fx(state.scene, pn):
                continue
            res = json.loads(state.scene.raycast_json(orig, unit_d, target=pn, max_distance=md))
            if res.get("hit") and (best is None or float(res["distance"]) < float(best["distance"])):
                best = res
        if best is None:
            best = {"hit": False}
    else:
        best = json.loads(state.scene.raycast_json(orig, unit_d, target=target, max_distance=md))

    u2m = METERS[state.units]
    if best.get("hit"):
        dist = float(best["distance"])
        return {
            "type": "raycast",
            "hit": True,
            "part": best.get("object", best.get("part")),
            "point": best.get("point"),
            "normal": best.get("normal"),
            "distance": round(dist, 9),
            "distance_m": round(dist * u2m, 9),
            "face_index": best.get("face_index"),
        }
    return {"type": "raycast", "hit": False, "part": None, "point": None, "normal": None, "distance": None, "distance_m": None, "face_index": None}


@command("state")
def check_floating(state, target="all", support=None, ground_z=None, tolerance=0.005, fail=False):
    """Detect solid objects hovering above `support` surfaces or `ground_z` (defaults to lookdev ground or 0)."""
    tol = _num(tolerance, "tolerance", lo=0.0)
    if not isinstance(fail, bool):
        raise ValueError("fail must be a bool")
    if ground_z is None:
        ld = json.loads(state.scene.get_lookdev_json())
        gz = float(ld.get("ground", {}).get("z", 0.0)) if ld.get("ground", {}).get("enabled") else 0.0
    else:
        gz = _num(ground_z, "ground_z")

    candidates = [p for p in state.scene.names(target) if not _is_fx(state.scene, p)]
    sup_names = set(state.scene.names(support)) if support is not None else set()
    floating = []
    u2m = METERS[state.units]

    for pn in candidates:
        if pn in sup_names:
            continue
        lo, hi = state.scene.bounds(pn)
        gap_ground = lo[2] - gz
        best_gap = gap_ground
        best_support = "ground"
        if support is not None:
            clr = json.loads(state.scene.measure_clearance_json(pn, support))
            c_dist = float(clr["distance"])
            best_gap = c_dist
            best_support = support
            # Also check direct downward raycast from bottom center.
            hit = json.loads(state.scene.raycast_json([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2] + 1e-4], [0.0, 0.0, -1.0], target=support))
            if hit.get("hit"):
                best_gap = min(best_gap, max(0.0, float(hit["distance"]) - 1e-4))
        if best_gap > tol:
            floating.append({
                "part": pn,
                "support": best_support,
                "gap": round(best_gap, 9),
                "gap_m": round(best_gap * u2m, 9),
            })

    if fail and floating:
        raise NullMeshError(f"floating objects detected ({len(floating)}): {json.dumps(floating)}")
    return {
        "type": "check_floating",
        "target": target,
        "ground_z": gz,
        "tolerance": tol,
        "ok": len(floating) == 0,
        "floating": floating,
        "count": len(floating),
    }


@command("state")
def check_occlusion(state, target, camera_pos=None, samples=9, ignore_fx=True):
    """Verify whether `target` is visible or blocked from the active camera (or `camera_pos`) via Rust BVH."""
    cam_p = None if camera_pos is None else list(_vec3(camera_pos, "camera_pos"))
    n_s = _int(samples, "samples", 1, 256)
    if not isinstance(ignore_fx, bool):
        raise ValueError("ignore_fx must be a bool")
    res = json.loads(
        state.scene.check_occlusion_json(
            target,
            camera_pos=cam_p,
            samples=n_s,
            ignore_fx=ignore_fx,
        )
    )
    res.setdefault("type", "check_occlusion")
    return res


@command("state")
def check_scale_ratio(state, target, reference, expected_ratio=None, axis="max", tolerance=0.15, fail=False):
    """Validate `target` dimensions against another part, real-world preset (`human`, `door`, `chair`, `table`, `car`, `phone`, `cup`), or meter float."""
    tol = _num(tolerance, "tolerance", lo=0.0)
    if not isinstance(fail, bool):
        raise ValueError("fail must be a bool")
    exp_r = 1.0 if expected_ratio is None else _num(expected_ratio, "expected_ratio", gt=0.0)
    u2m = METERS[state.units]
    t_lo, t_hi = state.scene.bounds(target)
    t_sz_m = _extent_along(t_lo, t_hi, axis) * u2m

    if isinstance(reference, (int, float)) and not isinstance(reference, bool):
        r_sz_m = _num(reference, "reference", gt=0.0)
        ref_label = f"{r_sz_m}m"
    elif isinstance(reference, str):
        existing_names = set(state.scene.names("all")) if len(state.scene) > 0 else set()
        matches_scene = reference in existing_names or any(
            pn.startswith(f"{reference}.") for pn in existing_names
        )
        if matches_scene:
            r_lo, r_hi = state.scene.bounds(reference)
            r_sz_m = _extent_along(r_lo, r_hi, axis) * u2m
            ref_label = reference
        elif reference.lower() in _REF_SIZES_M:
            r_sz_m = _REF_SIZES_M[reference.lower()]
            ref_label = reference.lower()
        else:
            r_lo, r_hi = state.scene.bounds(reference)
            r_sz_m = _extent_along(r_lo, r_hi, axis) * u2m
            ref_label = reference
    else:
        raise ValueError(f"reference must be a part name, preset, or positive float (meters), got {reference!r}")

    if r_sz_m <= 1e-12:
        raise ValueError(f"reference '{ref_label}' has zero extent along axis '{axis}'")
    actual = t_sz_m / r_sz_m
    err = abs(actual - exp_r) / exp_r
    passed = err <= tol
    res = {
        "type": "check_scale_ratio",
        "target": target,
        "reference": ref_label,
        "axis": axis,
        "target_size_m": round(t_sz_m, 9),
        "reference_size_m": round(r_sz_m, 9),
        "actual_ratio": round(actual, 6),
        "expected_ratio": round(exp_r, 6),
        "error_pct": round(err * 100.0, 3),
        "tolerance_pct": round(tol * 100.0, 3),
        "passed": passed,
    }
    if fail and not passed:
        raise NullMeshError(f"scale ratio check failed for '{target}' vs '{ref_label}': {actual:.3f} vs {exp_r:.3f}")
    return res


@command("state")
def get_camera_coverage(state, target="all", width=None, height=None, method="bbox"):
    """Return percentage of the camera frame occupied by `target` (`bbox` hull or `raster` silhouette)."""
    if method not in ("bbox", "raster"):
        raise ValueError(f"method must be 'bbox' or 'raster', got {method!r}")
    w = None if width is None else _int(width, "width", 16, 8192)
    h = None if height is None else _int(height, "height", 16, 8192)
    res = json.loads(state.scene.get_camera_coverage_json(target=target, width=w, height=h, method=method))
    res.setdefault("type", "camera_coverage")
    return res


@command("state")
def get_distance(state, a, b, mode="surface", center_type="bbox"):
    """Measure `surface`-to-surface clearance or `center`-to-center distance between `a` and `b`."""
    if mode not in ("surface", "center"):
        raise ValueError(f"mode must be 'surface' or 'center', got {mode!r}")
    if center_type not in ("bbox", "mass"):
        raise ValueError(f"center_type must be 'bbox' or 'mass', got {center_type!r}")
    u2m = METERS[state.units]
    if mode == "surface":
        clr = json.loads(state.scene.measure_clearance_json(a, b))
        dist = float(clr["distance"])
        return {
            "type": "distance",
            "mode": "surface",
            "a": a,
            "b": b,
            "distance": round(dist, 9),
            "distance_m": round(dist * u2m, 9),
            "distance_mm": round(dist * u2m * 1000.0, 6),
            "closest_a": clr.get("point_a"),
            "closest_b": clr.get("point_b"),
            "colliding": bool(clr.get("colliding", dist <= 1e-9)),
        }

    def get_center(target: str):
        if center_type == "mass":
            info = get_volume_area(state, target=target, include_fx=True)
            return info["center_of_mass_scene"]
        lo, hi = state.scene.bounds(target)
        return [(lo[k] + hi[k]) * 0.5 for k in range(3)]

    ca = get_center(a)
    cb = get_center(b)
    dist = math.sqrt(sum((cb[k] - ca[k]) ** 2 for k in range(3)))
    return {
        "type": "distance",
        "mode": "center",
        "center_type": center_type,
        "a": a,
        "b": b,
        "distance": round(dist, 9),
        "distance_m": round(dist * u2m, 9),
        "distance_mm": round(dist * u2m * 1000.0, 6),
        "center_a": [round(v, 9) for v in ca],
        "center_b": [round(v, 9) for v in cb],
    }


@command("state")
def assert_no_overlap(state, targets=None, tolerance=0.0, ignore_fx=True):
    """Hard-fail (raising `NullMeshError`) if any listed objects clip into each other beyond `tolerance`."""
    tol = _num(tolerance, "tolerance", lo=0.0)
    if not isinstance(ignore_fx, bool):
        raise ValueError("ignore_fx must be a bool")

    if targets is None:
        selectors = ["all"]
    elif isinstance(targets, str):
        selectors = [targets]
    elif isinstance(targets, (list, tuple)) and all(isinstance(t, str) for t in targets):
        selectors = list(targets)
    else:
        raise ValueError("targets must be None, a selector string, or a list of part/group names")

    checked = set()
    for sel in selectors:
        for pn in state.scene.names(sel):
            if ignore_fx and _is_fx(state.scene, pn):
                continue
            checked.add(pn)

    pairs = json.loads(state.scene.check_collisions_json())
    offending = []
    for pair in pairs:
        pa, pb = pair["a"], pair["b"]
        if pa in checked and pb in checked:
            if float(pair.get("shared_volume", 0.0)) > tol:
                offending.append(pair)

    if not ignore_fx:
        # Rust check_collisions_json skips Fx parts; check Fx pairs via world AABB intersection.
        all_names = sorted(checked)
        bounds_map = {pn: state.scene.bounds(pn) for pn in all_names}
        fx_set = {pn for pn in all_names if _is_fx(state.scene, pn)}
        for i in range(len(all_names)):
            for j in range(i + 1, len(all_names)):
                pa, pb = all_names[i], all_names[j]
                if pa not in fx_set and pb not in fx_set:
                    continue
                la, ha = bounds_map[pa]
                lb, hb = bounds_map[pb]
                ov = [max(0.0, min(ha[k], hb[k]) - max(la[k], lb[k])) for k in range(3)]
                vol = ov[0] * ov[1] * ov[2]
                if vol > tol:
                    offending.append({"a": pa, "b": pb, "shared_volume": vol, "method": "aabb_fx"})

    if offending:
        raise NullMeshError(f"overlap assertion failed ({len(offending)} pair(s)): {json.dumps(offending)}")
    return {"type": "assert_no_overlap", "ok": True, "checked_parts": len(checked), "pairs": []}


@command("state")
def get_part_stats(state, target="all"):
    """Return polycount, manifold/watertight status, UVs, vertex attributes, material, shading, visibility, and bounds."""
    parts = state.scene.names(target)
    u2m = METERS[state.units]
    stats = {}
    for pn in parts:
        m = state.scene.get_mesh(pn)
        meta = state.scene.get_part_meta(pn)
        mass = json.loads(state.scene.part_mass_json(pn))
        lo, hi = state.scene.bounds(pn)
        ctr = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
        sz = [hi[k] - lo[k] for k in range(3)]
        mat = m.get("material", {})
        stats[pn] = {
            "vertex_count": len(m["positions"]),
            "face_count": len(m["faces"]),
            "watertight": bool(mass.get("watertight", False)),
            "open_edges": int(mass.get("open_edges", 0)),
            "shells": int(mass.get("shells", 0)),
            "volume_m3": round(float(mass.get("volume", 0.0)) * (u2m ** 3), 9),
            "surface_area_m2": round(float(mass.get("surface_area", 0.0)) * (u2m ** 2), 9),
            "has_uvs": bool(m.get("uvs")),
            "has_vertex_colors": bool(m.get("vertex_colors")),
            "has_vertex_ao": bool(m.get("vertex_ao")),
            "has_edge_wear": bool(m.get("edge_wear")),
            "material_preset": mat.get("preset"),
            "material_slots": 1 + len(m.get("material_slots", [])),
            "role": mat.get("role", "solid"),
            "shading_mode": m.get("shading_mode", "auto"),
            "auto_smooth_angle_deg": m.get("auto_smooth_angle_deg", 35.0),
            "visibility": m.get("visibility", {"viewport": True, "render": True, "shadow": True, "ray": True}),
            "shadow_catcher": bool(m.get("shadow_catcher", False)),
            "holdout": bool(m.get("holdout", False)),
            "tags": list(meta.get("tags", [])),
            "parent": meta.get("parent"),
            "transform": {
                "bbox_center": [round(v, 9) for v in ctr],
                "pivot": meta.get("pivot"),
                "instance_of": meta.get("instance_of"),
                "instance_offset": meta.get("instance_offset", [0.0, 0.0, 0.0]),
                "size": [round(v, 9) for v in sz],
            },
        }
    return {"type": "part_stats", "target": target, "count": len(stats), "parts": stats}
