"""Curves, profiles, and precision CAD ops pack (Category 21, #232-#241)."""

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


def _vec3(val, label: str = "point") -> tuple[float, float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{label} must be a 3-number sequence, got {val!r}")
    return (_num(val[0], f"{label}[0]"), _num(val[1], f"{label}[1]"), _num(val[2], f"{label}[2]"))


def _pt_to_3d(val, label: str = "point") -> tuple[float, float, float]:
    if not isinstance(val, (list, tuple)) or len(val) not in (2, 3):
        raise ValueError(f"{label} must be a 2- or 3-number sequence, got {val!r}")
    x = _num(val[0], f"{label}[0]")
    y = _num(val[1], f"{label}[1]")
    z = 0.0 if len(val) == 2 else _num(val[2], f"{label}[2]")
    return (x, y, z)


def _pt_to_2d(val, label: str = "point") -> tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) not in (2, 3):
        raise ValueError(f"{label} must be a 2- or 3-number sequence, got {val!r}")
    return (_num(val[0], f"{label}[0]"), _num(val[1], f"{label}[1]"))


def _load_extra(scene: Scene) -> dict:
    raw = scene.get_extra_json()
    if not raw:
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _save_extra(scene: Scene, data: dict) -> None:
    scene.set_extra_json(json.dumps(data))


def _unique_name(scene: Scene, base: str, extra: dict | None = None) -> str:
    existing = set(scene.names("all")) if len(scene) > 0 else set()
    if extra is not None:
        existing.update(extra.get("curves", {}).keys())
    if base not in existing and not any(n.startswith(f"{base}.") for n in existing):
        return base
    i = 2
    while f"{base}_{i}" in existing or any(n.startswith(f"{base}_{i}.") for n in existing):
        i += 1
    return f"{base}_{i}"


def _resolve_name(scene: Scene, name, default_base: str, extra: dict | None = None) -> str:
    if name is None:
        return _unique_name(scene, default_base, extra)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    if len(scene) > 0:
        existing = set(scene.names("all"))
        if any(n == name or n.startswith(f"{name}.") for n in existing):
            raise ValueError(f"name '{name}' is already used")
    return name


def _clear_selection_for(scene: Scene, parts: list[str]) -> None:
    extra = _load_extra(scene)
    sel = extra.get("selections", {})
    by_part = sel.get("by_part", {})
    changed = False
    for pn in parts:
        if pn in by_part:
            del by_part[pn]
            changed = True
    if changed:
        _save_extra(scene, extra)


def _vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vmul(a, s: float):
    return (a[0] * s, a[1] * s, a[2] * s)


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


def _signed_area_2d(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def _ensure_winding_2d(pts: list[tuple[float, float]], ccw: bool = True) -> list[tuple[float, float]]:
    area = _signed_area_2d(pts)
    if (ccw and area < 0.0) or (not ccw and area > 0.0):
        return list(reversed(pts))
    return list(pts)


def _clean_loop_2d(pts: list[tuple[float, float]], eps: float = 1e-9) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > eps:
            out.append((float(p[0]), float(p[1])))
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= eps:
        out.pop()
    return out


def _clean_loop_3d(pts: list[tuple[float, float, float]], eps: float = 1e-9) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    for p in pts:
        if not out or _vlen(_vsub(p, out[-1])) > eps:
            out.append((float(p[0]), float(p[1]), float(p[2])))
    if len(out) >= 2 and _vlen(_vsub(out[0], out[-1])) <= eps:
        out.pop()
    return out


def _signed_volume(positions: list, faces: list) -> float:
    vol = 0.0
    for f in faces:
        a, b, c = positions[f[0]], positions[f[1]], positions[f[2]]
        vol += _vdot(a, _vcross(b, c)) / 6.0
    return vol


def _ensure_outward_faces(positions: list, faces: list) -> list:
    if _signed_volume(positions, faces) < 0.0:
        return [[f[0], f[2], f[1]] for f in faces]
    return faces


def _point_in_tri_2d(p, a, b, c) -> bool:
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1 = sign(p, a, b)
    d2 = sign(p, b, c)
    d3 = sign(p, c, a)
    has_neg = (d1 < -1e-12) or (d2 < -1e-12) or (d3 < -1e-12)
    has_pos = (d1 > 1e-12) or (d2 > 1e-12) or (d3 > 1e-12)
    return not (has_neg and has_pos)


def _ear_clip_2d(poly: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation for a simple CCW 2D polygon returning vertex index triples."""
    # Filter consecutive duplicate vertices while preserving indices into the caller's `poly`.
    kept: list[int] = []
    for idx, p in enumerate(poly):
        if not kept or math.hypot(p[0] - poly[kept[-1]][0], p[1] - poly[kept[-1]][1]) > 1e-9:
            kept.append(idx)
    if len(kept) >= 2 and math.hypot(
        poly[kept[0]][0] - poly[kept[-1]][0],
        poly[kept[0]][1] - poly[kept[-1]][1],
    ) <= 1e-9:
        kept.pop()
    pts = [poly[i] for i in kept]
    n = len(pts)
    if n < 3:
        return []
    flipped = _signed_area_2d(pts) < 0.0
    idxs = list(reversed(kept)) if flipped else list(kept)
    tris: list[tuple[int, int, int]] = []
    guard = n * n + 8
    while len(idxs) > 3 and guard > 0:
        guard -= 1
        found = False
        m = len(idxs)
        for i in range(m):
            ip = idxs[(i - 1) % m]
            ic = idxs[i]
            in_ = idxs[(i + 1) % m]
            a, b, c = poly[ip], poly[ic], poly[in_]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-12:
                continue
            inside = False
            for j in range(m):
                ij = idxs[j]
                if ij in (ip, ic, in_):
                    continue
                pj = poly[ij]
                # Skip duplicate bridge-seam coordinates sharing a corner with (a, b, c).
                if (
                    (abs(pj[0] - a[0]) <= 1e-12 and abs(pj[1] - a[1]) <= 1e-12)
                    or (abs(pj[0] - b[0]) <= 1e-12 and abs(pj[1] - b[1]) <= 1e-12)
                    or (abs(pj[0] - c[0]) <= 1e-12 and abs(pj[1] - c[1]) <= 1e-12)
                ):
                    continue
                if _point_in_tri_2d(pj, a, b, c):
                    inside = True
                    break
            if not inside:
                tris.append((ip, ic, in_))
                idxs.pop(i)
                found = True
                break
        if not found:
            break
    if len(idxs) == 3:
        tris.append((idxs[0], idxs[1], idxs[2]))
    if flipped:
        tris = [(a, c, b) for (a, b, c) in tris]
    return tris


def _bridge_holes_2d(
    outer: list[tuple[float, float]],
    holes: list[list[tuple[float, float]]],
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Bridge CW holes into a CCW outer loop and triangulate via ear clipping."""
    out_loop = _ensure_winding_2d(_clean_loop_2d(outer), ccw=True)
    if not holes:
        return out_loop, _ear_clip_2d(out_loop)
    # Sort holes by rightmost X descending (Eberly algorithm).
    hole_loops = [_ensure_winding_2d(_clean_loop_2d(h), ccw=False) for h in holes if len(h) >= 3]
    hole_loops = [h for h in hole_loops if len(h) >= 3]
    hole_loops.sort(key=lambda h: max(p[0] for p in h), reverse=True)
    verts = list(out_loop)
    merged = list(range(len(verts)))

    for h in hole_loops:
        h_max_i = max(range(len(h)), key=lambda idx: h[idx][0])
        m_pt = h[h_max_i]
        h_base = len(verts)
        verts.extend(h)

        # Raycast +X from m_pt against merged outer edges to find closest visible vertex.
        best_x = float("inf")
        best_edge_v = 0
        hit_on_vertex = False
        m_len = len(merged)
        for k in range(m_len):
            a = verts[merged[k]]
            b = verts[merged[(k + 1) % m_len]]
            if (a[1] <= m_pt[1] <= b[1]) or (b[1] <= m_pt[1] <= a[1]):
                if abs(b[1] - a[1]) > 1e-12:
                    t = (m_pt[1] - a[1]) / (b[1] - a[1])
                    if 0.0 <= t <= 1.0:
                        ix = a[0] + t * (b[0] - a[0])
                        if ix >= m_pt[0] - 1e-9 and ix < best_x:
                            best_x = ix
                            if abs(t) <= 1e-9:
                                best_edge_v = k
                                hit_on_vertex = True
                            elif abs(t - 1.0) <= 1e-9:
                                best_edge_v = (k + 1) % m_len
                                hit_on_vertex = True
                            else:
                                best_edge_v = k if a[0] >= b[0] else (k + 1) % m_len
                                hit_on_vertex = False
        if not hit_on_vertex and math.isfinite(best_x):
            i_pt = (best_x, m_pt[1])
            p_pt = verts[merged[best_edge_v]]
            best_ang = float("inf")
            best_dist = float("inf")
            for k in range(m_len):
                pk = verts[merged[k]]
                if pk[0] < m_pt[0] - 1e-9 or k == best_edge_v:
                    continue
                prev_k = verts[merged[(k - 1) % m_len]]
                next_k = verts[merged[(k + 1) % m_len]]
                cross_k = (pk[0] - prev_k[0]) * (next_k[1] - pk[1]) - (pk[1] - prev_k[1]) * (next_k[0] - pk[0])
                if cross_k < -1e-12 and _point_in_tri_2d(pk, m_pt, i_pt, p_pt):
                    dx = pk[0] - m_pt[0]
                    dy = pk[1] - m_pt[1]
                    ang = abs(math.atan2(dy, dx))
                    dist = dx * dx + dy * dy
                    if ang < best_ang - 1e-9 or (abs(ang - best_ang) <= 1e-9 and dist < best_dist):
                        best_ang = ang
                        best_dist = dist
                        best_edge_v = k
        # Splice hole loop into merged polygon via duplicate bridge vertices.
        bridge_outer = merged[best_edge_v]
        rotated_hole = [h_base + ((h_max_i + j) % len(h)) for j in range(len(h))]
        merged = (
            merged[: best_edge_v + 1]
            + rotated_hole
            + [rotated_hole[0], bridge_outer]
            + merged[best_edge_v + 1 :]
        )

    poly_pts = [verts[i] for i in merged]
    local_tris = _ear_clip_2d(poly_pts)
    mapped_tris = [(merged[a], merged[b], merged[c]) for (a, b, c) in local_tris]
    # Drop degenerate triangles created at bridge edges.
    clean_tris = []
    for a, b, c in mapped_tris:
        if a != b and b != c and c != a:
            clean_tris.append((a, b, c))
    return verts, clean_tris


def _rmf_frames(path: list[tuple[float, float, float]], closed: bool = False):
    """Compute Rotation-Minimizing (Bishop) frames `(tangent, normal, binormal)` along `path`."""
    n = len(path)
    tangs = []
    for i in range(n):
        if closed:
            p_prev = path[(i - 1) % n]
            p_next = path[(i + 1) % n]
            t = _vnorm(_vsub(p_next, p_prev))
        elif i == 0:
            t = _vnorm(_vsub(path[1], path[0]))
        elif i == n - 1:
            t = _vnorm(_vsub(path[-1], path[-2]))
        else:
            t = _vnorm(_vsub(path[i + 1], path[i - 1]))
        tangs.append(t)

    ref = (1.0, 0.0, 0.0) if abs(tangs[0][0]) < 0.85 else (0.0, 1.0, 0.0)
    n0 = _vnorm(_vcross(tangs[0], ref))
    normals = [n0]
    for i in range(1, n):
        prev_t = tangs[i - 1]
        cur_t = tangs[i]
        prev_n = normals[-1]
        # Double-reflection Bishop parallel transport.
        v1 = _vsub(path[i], path[i - 1])
        c1 = _vdot(v1, v1)
        if c1 <= 1e-18:
            normals.append(prev_n)
            continue
        r_l = _vsub(prev_n, _vmul(v1, (2.0 / c1) * _vdot(v1, prev_n)))
        t_l = _vsub(prev_t, _vmul(v1, (2.0 / c1) * _vdot(v1, prev_t)))
        v2 = _vsub(cur_t, t_l)
        c2 = _vdot(v2, v2)
        if c2 <= 1e-18:
            n_next = r_l
        else:
            n_next = _vsub(r_l, _vmul(v2, (2.0 / c2) * _vdot(v2, r_l)))
        normals.append(_vnorm(_vsub(n_next, _vmul(cur_t, _vdot(n_next, cur_t))), prev_n))

    if closed and n >= 3:
        # Distribute closing holonomy twist evenly across all rings.
        t0, n_start, n_last = tangs[0], normals[0], normals[-1]
        # Transport last normal onto frame 0 plane.
        proj = _vnorm(_vsub(n_last, _vmul(t0, _vdot(n_last, t0))), n_start)
        b0 = _vnorm(_vcross(t0, n_start))
        ang = math.atan2(_vdot(proj, b0), _vdot(proj, n_start))
        corrected = []
        for i in range(n):
            theta = -ang * (i / n)
            ct, st = math.cos(theta), math.sin(theta)
            ni = normals[i]
            bi = _vnorm(_vcross(tangs[i], ni))
            corrected.append(_vnorm(_vadd(_vmul(ni, ct), _vmul(bi, st))))
        normals = corrected

    frames = []
    for i in range(n):
        b = _vnorm(_vcross(tangs[i], normals[i]))
        frames.append((tangs[i], normals[i], b))
    return frames


def _build_preview_tube(points: list[tuple[float, float, float]], radius: float, closed: bool, sides: int = 8) -> tuple[list, list]:
    """Build a watertight thin `Fx` tube mesh previewing a curve."""
    pts = list(points)
    if len(pts) < 2:
        raise ValueError("curve preview needs at least 2 points")
    if closed and _vlen(_vsub(pts[0], pts[-1])) <= 1e-9:
        pts.pop()
    frames = _rmf_frames(pts, closed=closed)
    positions: list = []
    rings: list[int] = []
    for p, (_, n, b) in zip(pts, frames):
        rstart = len(positions)
        for s in range(sides):
            ang = math.tau * s / sides
            ca, sa = math.cos(ang), math.sin(ang)
            positions.append([
                p[0] + (n[0] * ca + b[0] * sa) * radius,
                p[1] + (n[1] * ca + b[1] * sa) * radius,
                p[2] + (n[2] * ca + b[2] * sa) * radius,
            ])
        rings.append(rstart)

    faces: list = []
    ring_count = len(rings)
    segs = ring_count if closed else ring_count - 1
    for i in range(segs):
        r0 = rings[i]
        r1 = rings[(i + 1) % ring_count]
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([r0 + s, r0 + sn, r1 + sn])
            faces.append([r0 + s, r1 + sn, r1 + s])

    if not closed:
        c0 = len(positions)
        positions.append([pts[0][0], pts[0][1], pts[0][2]])
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([c0, rings[0] + sn, rings[0] + s])
        c1 = len(positions)
        positions.append([pts[-1][0], pts[-1][1], pts[-1][2]])
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([c1, rings[-1] + s, rings[-1] + sn])
    return positions, _ensure_outward_faces(positions, faces)


def _auto_curve_radius(pts: list[tuple[float, float, float]], ctx) -> float:
    lo = [min(p[k] for p in pts) for k in range(3)]
    hi = [max(p[k] for p in pts) for k in range(3)]
    diag = math.sqrt(sum((hi[k] - lo[k]) ** 2 for k in range(3)))
    return max(diag * 0.008, ctx.mm(2.0))


def _resolve_curve_entry(
    scene: Scene,
    spec,
    label: str = "profile",
    default_closed: bool = True,
) -> tuple[list[tuple[float, float, float]], bool, list[list[tuple[float, float, float]]]]:
    """Return `(points_3d, closed, holes_3d)` from a curve name in `extra_json` or point list."""
    if isinstance(spec, str):
        extra = _load_extra(scene)
        curves = extra.get("curves", {})
        if spec not in curves:
            avail = ", ".join(sorted(curves.keys())) or "(none)"
            raise ValueError(f"unknown curve '{spec}'; available curves: {avail}")
        entry = curves[spec]
        pts = [_pt_to_3d(p, f"{spec}.point") for p in entry.get("points", [])]
        holes = [[_pt_to_3d(p, f"{spec}.hole") for p in h] for h in entry.get("holes", [])]
        return pts, bool(entry.get("closed", False)), holes
    if isinstance(spec, (list, tuple)):
        pts = [_pt_to_3d(p, f"{label}[{i}]") for i, p in enumerate(spec)]
        return pts, default_closed, []
    raise ValueError(f"{label} must be a curve name or list of points, got {type(spec).__name__}")


def _store_curve(scene: Scene, name: str, kind: str, pts: list[tuple[float, float, float]], closed: bool, plane: str = "3d", holes=None, control_points=None) -> None:
    extra = _load_extra(scene)
    curves = extra.setdefault("curves", {})
    rec = {
        "kind": kind,
        "closed": bool(closed),
        "plane": plane,
        "points": [[round(p[0], 9), round(p[1], 9), round(p[2], 9)] for p in pts],
        "holes": [
            [[round(p[0], 9), round(p[1], 9), round(p[2], 9)] for p in h]
            for h in (holes or [])
        ],
    }
    if control_points is not None:
        rec["control_points"] = [[round(p[0], 9), round(p[1], 9), round(p[2], 9)] for p in control_points]
    curves[name] = rec
    _save_extra(scene, extra)


def _add_curve_preview(ctx, name: str, pts: list[tuple[float, float, float]], closed: bool, radius, tags: list[str]) -> str:
    r = _auto_curve_radius(pts, ctx) if radius is None else _num(radius, "radius", gt=0.0)
    pos, faces = _build_preview_tube(pts, r, closed=closed)
    mat_json = json.dumps({
        "preset": "ceramic_white",
        "base_color": [0.22, 0.85, 1.0],
        "emissive_color": [0.22, 0.85, 1.0],
        "emissive_strength": 1.6,
        "roughness": 0.3,
        "role": "fx",
    })
    ctx.scene.add_mesh(name, pos, faces, tags=tags, material=mat_json)
    return name


def _resample_ring_3d(pts: list[tuple[float, float, float]], target_n: int, closed: bool = True) -> list[tuple[float, float, float]]:
    if len(pts) < 2:
        raise ValueError("ring needs at least 2 points to resample")
    seq = list(pts) + ([pts[0]] if closed else [])
    dists = [0.0]
    for i in range(1, len(seq)):
        dists.append(dists[-1] + _vlen(_vsub(seq[i], seq[i - 1])))
    total = dists[-1]
    if total <= 1e-12:
        return [pts[0]] * target_n
    out = []
    count = target_n if closed else target_n
    denom = target_n if closed else max(target_n - 1, 1)
    seg = 0
    for i in range(count):
        s = (i / denom) * total
        while seg < len(dists) - 2 and dists[seg + 1] < s:
            seg += 1
        span = max(dists[seg + 1] - dists[seg], 1e-12)
        t = (s - dists[seg]) / span
        a, b = seq[seg], seq[seg + 1]
        out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t))
    return out


def _align_ring(prev_ring: list[tuple[float, float, float]], cur_ring: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    n = len(cur_ring)
    best_cost = float("inf")
    best_seq = cur_ring
    for cand in (cur_ring, list(reversed(cur_ring))):
        for shift in range(n):
            cost = 0.0
            for i in range(n):
                d = _vsub(prev_ring[i], cand[(i + shift) % n])
                cost += _vdot(d, d)
            if cost < best_cost:
                best_cost = cost
                best_seq = [cand[(i + shift) % n] for i in range(n)]
    return best_seq


def _ring_plane_basis(pts: list[tuple[float, float, float]]):
    n = len(pts)
    c = (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n, sum(p[2] for p in pts) / n)
    nx = ny = nz = 0.0
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    nrm = _vnorm((nx, ny, nz), (0.0, 0.0, 1.0))
    ref = (1.0, 0.0, 0.0) if abs(nrm[0]) < 0.85 else (0.0, 1.0, 0.0)
    u = _vnorm(_vcross(ref, nrm))
    v = _vnorm(_vcross(nrm, u))
    return c, u, v, nrm


def _cap_ring_faces(positions: list, ring_indices: list[int], reverse: bool = False) -> list[list[int]]:
    pts3 = [tuple(positions[i]) for i in ring_indices]
    c, u, v, _ = _ring_plane_basis(pts3)
    pts2 = [(_vdot(_vsub(p, c), u), _vdot(_vsub(p, c), v)) for p in pts3]
    tris = _ear_clip_2d(pts2)
    out = []
    for a, b, d in tris:
        ia, ib, id_ = ring_indices[a], ring_indices[b], ring_indices[d]
        out.append([ia, id_, ib] if reverse else [ia, ib, id_])
    return out


# --- Category 21 Commands (10) ---

@command("shape")
def add_polyline(ctx, points, closed=False, name=None, preview=True, radius=None):
    """Create an open or closed 2D/3D polyline curve stored in `extra_json['curves']` with optional Fx preview."""
    if not isinstance(closed, bool):
        raise ValueError(f"closed must be a bool, got {closed!r}")
    if not isinstance(preview, bool):
        raise ValueError(f"preview must be a bool, got {preview!r}")
    if not isinstance(points, (list, tuple)):
        raise ValueError("points must be a list/tuple of 2D or 3D coordinates")
    pts = [_pt_to_3d(p, f"points[{i}]") for i, p in enumerate(points)]
    min_pts = 3 if closed else 2
    if len(pts) < min_pts:
        raise ValueError(f"polyline requires at least {min_pts} points, got {len(pts)}")
    is_2d = all(len(p) == 2 or abs(p[2]) <= 1e-12 for p in points)
    extra = _load_extra(ctx.scene)
    actual_name = _resolve_name(ctx.scene, name, "polyline", extra)
    plane = "xy" if is_2d else "3d"
    _store_curve(ctx.scene, actual_name, "polyline", pts, closed=closed, plane=plane)
    if preview:
        _add_curve_preview(ctx, actual_name, pts, closed=closed, radius=radius, tags=["curve", "polyline"])


@command("shape")
def add_bezier_curve(
    ctx,
    points,
    handles_in=None,
    handles_out=None,
    segments=24,
    closed=False,
    name=None,
    preview=True,
    radius=None,
):
    """Create a smooth cubic Bézier spline from control points or anchor+handle tangents."""
    if not isinstance(closed, bool):
        raise ValueError(f"closed must be a bool, got {closed!r}")
    if not isinstance(preview, bool):
        raise ValueError(f"preview must be a bool, got {preview!r}")
    segs = _int(segments, "segments", 2, 256)
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise ValueError("points must contain at least 2 coordinates")
    ctrl_in = [_pt_to_3d(p, f"points[{i}]") for i, p in enumerate(points)]

    cubics: list[tuple] = []
    stored_ctrl: list[tuple[float, float, float]] = list(ctrl_in)

    if handles_in is not None or handles_out is not None:
        n = len(ctrl_in)
        h_in = [_pt_to_3d(p, f"handles_in[{i}]") for i, p in enumerate(handles_in)] if handles_in is not None else [ctrl_in[i] for i in range(n)]
        h_out = [_pt_to_3d(p, f"handles_out[{i}]") for i, p in enumerate(handles_out)] if handles_out is not None else [ctrl_in[i] for i in range(n)]
        if len(h_in) != n or len(h_out) != n:
            raise ValueError("handles_in and handles_out must match len(points)")
        span_count = n if closed else n - 1
        for i in range(span_count):
            j = (i + 1) % n
            cubics.append((ctrl_in[i], h_out[i], h_in[j], ctrl_in[j]))
    else:
        n = len(ctrl_in)
        if n == 2:
            p0, p1 = ctrl_in[0], ctrl_in[1]
            c1 = _vadd(p0, _vmul(_vsub(p1, p0), 1.0 / 3.0))
            c2 = _vadd(p0, _vmul(_vsub(p1, p0), 2.0 / 3.0))
            cubics.append((p0, c1, c2, p1))
            if closed:
                cubics.append((p1, c2, c1, p0))
        elif n == 3 and not closed:
            # Degree-elevate quadratic Bézier to cubic.
            p0, q, p2 = ctrl_in
            c1 = _vadd(_vmul(p0, 1.0 / 3.0), _vmul(q, 2.0 / 3.0))
            c2 = _vadd(_vmul(p2, 1.0 / 3.0), _vmul(q, 2.0 / 3.0))
            cubics.append((p0, c1, c2, p2))
        elif not closed and (n - 1) % 3 == 0:
            for i in range(0, n - 1, 3):
                cubics.append((ctrl_in[i], ctrl_in[i + 1], ctrl_in[i + 2], ctrl_in[i + 3]))
        else:
            # Smooth Catmull-Rom-to-cubic spline for arbitrary or closed control polygons.
            span_count = n if closed else n - 1
            for i in range(span_count):
                p0 = ctrl_in[(i - 1) % n] if closed else ctrl_in[max(0, i - 1)]
                p1 = ctrl_in[i]
                p2 = ctrl_in[(i + 1) % n]
                p3 = ctrl_in[(i + 2) % n] if closed else ctrl_in[min(n - 1, i + 2)]
                c1 = _vadd(p1, _vmul(_vsub(p2, p0), 1.0 / 6.0))
                c2 = _vsub(p2, _vmul(_vsub(p3, p1), 1.0 / 6.0))
                cubics.append((p1, c1, c2, p2))

    sampled: list[tuple[float, float, float]] = []
    for si, (p0, p1, p2, p3) in enumerate(cubics):
        start_k = 0 if si == 0 else 1
        end_k = segs if not (closed and si == len(cubics) - 1) else segs - 1
        for k in range(start_k, end_k + 1):
            t = k / segs
            u = 1.0 - t
            pt = (
                u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
                u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1],
                u * u * u * p0[2] + 3 * u * u * t * p1[2] + 3 * u * t * t * p2[2] + t * t * t * p3[2],
            )
            sampled.append(pt)

    is_2d = all(abs(p[2]) <= 1e-12 for p in sampled)
    extra = _load_extra(ctx.scene)
    actual_name = _resolve_name(ctx.scene, name, "bezier", extra)
    _store_curve(ctx.scene, actual_name, "bezier", sampled, closed=closed, plane="xy" if is_2d else "3d", control_points=stored_ctrl)
    if preview:
        _add_curve_preview(ctx, actual_name, sampled, closed=closed, radius=radius, tags=["curve", "bezier"])


@command("shape")
def extrude_profile(
    ctx,
    profile,
    depth=1.0,
    holes=None,
    axis="z",
    twist_deg=0.0,
    scale_end=1.0,
    segments=1,
    bevel=0.0,
    name=None,
):
    """Extrude a 2D polygon or stored curve (with optional holes, twist, taper, and bevel) into a 3D solid."""
    h = _num(depth, "depth", gt=0.0)
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
    twist = _num(twist_deg, "twist_deg", lo=-3600.0, hi=3600.0)
    if isinstance(scale_end, (list, tuple)) and len(scale_end) == 2:
        sx_end = _num(scale_end[0], "scale_end[0]", gt=0.0)
        sy_end = _num(scale_end[1], "scale_end[1]", gt=0.0)
    else:
        s_val = _num(scale_end, "scale_end", gt=0.0)
        sx_end = sy_end = s_val
    segs = _int(segments, "segments", 1, 256)
    bev = _num(bevel, "bevel", lo=0.0)
    if bev * 2.0 >= h:
        raise ValueError(f"bevel ({bev}) must be smaller than depth / 2 ({h * 0.5})")

    outer3, _, curve_holes = _resolve_curve_entry(ctx.scene, profile, "profile")
    outer2 = _ensure_winding_2d(_clean_loop_2d([(_p[0], _p[1]) for _p in outer3]), ccw=True)
    if len(outer2) < 3:
        raise ValueError("extrude_profile requires at least 3 distinct outer vertices")

    hole_list_raw = curve_holes if holes is None else holes
    holes2: list[list[tuple[float, float]]] = []
    if hole_list_raw:
        for hi, h_spec in enumerate(hole_list_raw):
            if isinstance(h_spec, str):
                h3, _, _ = _resolve_curve_entry(ctx.scene, h_spec, f"holes[{hi}]")
                h2 = _clean_loop_2d([(p[0], p[1]) for p in h3])
            else:
                h2 = _clean_loop_2d([_pt_to_2d(p, f"holes[{hi}]") for p in h_spec])
            if len(h2) >= 3:
                holes2.append(_ensure_winding_2d(h2, ccw=False))

    actual_name = _resolve_name(ctx.scene, name, "extrusion")
    if bev == 0.0:
        outlines = [list(outer2)] + [list(hl) for hl in holes2]
        tmp = Scene()
        created = tmp.extrude_profile(outlines, h, slices=segs, twist_deg=twist, scale_top=(sx_end, sy_end), name=actual_name)
        if axis == "x":
            tmp.rotate(0.0, 90.0, 0.0, created)
        elif axis == "y":
            tmp.rotate(-90.0, 0.0, 0.0, created)
        ctx.scene.absorb(tmp)
        return

    # Beveled extrusion with hole bridging + ear clipping + signed-volume outward check.
    cx = sum(p[0] for p in outer2) / len(outer2)
    cy = sum(p[1] for p in outer2) / len(outer2)
    # Build Z profile stations: bottom chamfer, mid rings, top chamfer.
    max_r = max(math.hypot(p[0] - cx, p[1] - cy) for p in outer2)
    bev_scale = max(0.05, 1.0 - bev / max(max_r, 1e-6))
    # Each station stores (z, taper_x, taper_y, bevel_factor, twist_deg) so holes don't shrink inward on bevel.
    stations: list[tuple[float, float, float, float, float]] = [
        (0.0, 1.0, 1.0, bev_scale, 0.0),
        (bev, 1.0, 1.0, 1.0, twist * (bev / h)),
    ]
    for si in range(1, segs):
        t = si / segs
        z = bev + (h - 2.0 * bev) * t
        stations.append((z, 1.0 + (sx_end - 1.0) * t, 1.0 + (sy_end - 1.0) * t, 1.0, twist * (z / h)))
    stations.append((h - bev, sx_end, sy_end, 1.0, twist * ((h - bev) / h)))
    stations.append((h, sx_end, sy_end, bev_scale, twist))

    # Sort holes identically to _bridge_holes_2d so base_verts2 indices align with side-wall rings.
    hole_loops_sorted = sorted(
        [_ensure_winding_2d(_clean_loop_2d(hl), ccw=False) for hl in holes2 if len(hl) >= 3],
        key=lambda hl: max(p[0] for p in hl),
        reverse=True,
    )
    base_verts2, cap_tris = _bridge_holes_2d(outer2, hole_loops_sorted)
    all_loops = [outer2] + hole_loops_sorted
    positions: list[list[float]] = []
    faces: list[list[int]] = []

    def xform(x: float, y: float, z: float, sx: float, sy: float, ang_deg: float) -> list[float]:
        dx, dy = (x - cx) * sx, (y - cy) * sy
        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        return [cx + dx * ca - dy * sa, cy + dx * sa + dy * ca, z]

    bot_idx_map: list[int] = []
    top_idx_map: list[int] = []
    for li, loop in enumerate(all_loops):
        is_hole = li > 0
        n_l = len(loop)
        rings = []
        for z, tx, ty, bf, ang_d in stations:
            rstart = len(positions)
            eff_bf = 1.0 if is_hole else bf
            sx, sy = tx * eff_bf, ty * eff_bf
            for px, py in loop:
                positions.append(xform(px, py, z, sx, sy, ang_d))
            rings.append(rstart)
        bot_idx_map.extend(range(rings[0], rings[0] + n_l))
        top_idx_map.extend(range(rings[-1], rings[-1] + n_l))
        for ri in range(len(rings) - 1):
            r0, r1 = rings[ri], rings[ri + 1]
            for j in range(n_l):
                nj = (j + 1) % n_l
                faces.append([r0 + j, r0 + nj, r1 + nj])
                faces.append([r0 + j, r1 + nj, r1 + j])

    if len(bot_idx_map) != len(base_verts2):
        raise ValueError("extrude_profile cap/wall vertex count mismatch")

    # Stitch bottom and top caps directly onto the existing boundary ring vertices.
    for i0, i1, i2 in cap_tris:
        faces.append([bot_idx_map[i0], bot_idx_map[i2], bot_idx_map[i1]])
    for i0, i1, i2 in cap_tris:
        faces.append([top_idx_map[i0], top_idx_map[i1], top_idx_map[i2]])

    faces = _ensure_outward_faces(positions, faces)
    tmp = Scene()
    tmp.add_mesh(actual_name, positions, faces, tags=["extrusion", "curve"])
    if axis == "x":
        tmp.rotate(0.0, 90.0, 0.0, actual_name)
    elif axis == "y":
        tmp.rotate(-90.0, 0.0, 0.0, actual_name)
    ctx.scene.absorb(tmp)


@command("shape")
def revolve_profile(ctx, profile, angle_deg=360.0, segments=32, axis="z", offset=0.0, name=None):
    """Lathe a 2D `(radius, height)` silhouette around `axis` via Manifold revolve."""
    ang = _num(angle_deg, "angle_deg", gt=0.0, hi=360.0)
    segs = _int(segments, "segments", 3, 256)
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
    off = _num(offset, "offset")
    pts3, _, _ = _resolve_curve_entry(ctx.scene, profile, "profile")
    prof2: list[tuple[float, float]] = []
    for p in pts3:
        r = p[0] + off
        if r < -1e-6:
            raise ValueError(f"revolve_profile radii (x + offset) must be >= 0, got {r:.6g}")
        prof2.append((max(0.0, r), p[1]))
    prof2 = _clean_loop_2d(prof2)
    if len(prof2) < 3:
        raise ValueError("revolve_profile requires at least 3 distinct (radius, height) points")
    if max(p[0] for p in prof2) <= 1e-9:
        raise ValueError("revolve_profile requires at least one point with radius > 0")

    actual_name = _resolve_name(ctx.scene, name, "revolve")
    tmp = Scene()
    created = tmp.revolve_profile(prof2, angle_deg=ang, segments=segs, name=actual_name)
    if axis == "x":
        tmp.rotate(0.0, 90.0, 0.0, created)
    elif axis == "y":
        tmp.rotate(-90.0, 0.0, 0.0, created)
    ctx.scene.absorb(tmp)


@command("shape")
def sweep_along_path(
    ctx,
    profile,
    path,
    segments=None,
    scale_end=1.0,
    twist_deg=0.0,
    close_caps=True,
    name=None,
):
    """Sweep a 2D cross-section along a 3D path using Bishop Rotation-Minimizing Frames."""
    if not isinstance(close_caps, bool):
        raise ValueError(f"close_caps must be a bool, got {close_caps!r}")
    s_end = _num(scale_end, "scale_end", gt=0.0)
    twist = _num(twist_deg, "twist_deg", lo=-3600.0, hi=3600.0)
    prof3, _, _ = _resolve_curve_entry(ctx.scene, profile, "profile")
    prof2 = _ensure_winding_2d(_clean_loop_2d([(p[0], p[1]) for p in prof3]), ccw=True)
    if len(prof2) < 3:
        raise ValueError("sweep_along_path profile requires at least 3 distinct vertices")

    path3, path_closed, _ = _resolve_curve_entry(ctx.scene, path, "path", default_closed=False)
    path3 = _clean_loop_3d(path3)
    if len(path3) < (3 if path_closed else 2):
        raise ValueError("sweep_along_path path has too few distinct points")
    if segments is not None:
        seg_n = _int(segments, "segments", 2, 512)
        path3 = _resample_ring_3d(path3, seg_n if path_closed else seg_n + 1, closed=path_closed)

    frames = _rmf_frames(path3, closed=path_closed)
    positions: list[list[float]] = []
    rings: list[list[int]] = []
    n_path = len(path3)
    denom = max(n_path if path_closed else n_path - 1, 1)
    for i, (pt, (_, nrm, brm)) in enumerate(zip(path3, frames)):
        t = i / denom
        sc = 1.0 + (s_end - 1.0) * t
        ang = math.radians(twist * t)
        ca, sa = math.cos(ang), math.sin(ang)
        ring_idx: list[int] = []
        for u_raw, v_raw in prof2:
            u = (u_raw * ca - v_raw * sa) * sc
            v = (u_raw * sa + v_raw * ca) * sc
            ring_idx.append(len(positions))
            positions.append([
                pt[0] + nrm[0] * u + brm[0] * v,
                pt[1] + nrm[1] * u + brm[1] * v,
                pt[2] + nrm[2] * u + brm[2] * v,
            ])
        rings.append(ring_idx)

    faces: list[list[int]] = []
    n_p = len(prof2)
    step_count = n_path if path_closed else n_path - 1
    for i in range(step_count):
        r0 = rings[i]
        r1 = rings[(i + 1) % n_path]
        for j in range(n_p):
            nj = (j + 1) % n_p
            faces.append([r0[j], r0[nj], r1[nj]])
            faces.append([r0[j], r1[nj], r1[j]])

    if close_caps and not path_closed:
        cap0_tris = _ear_clip_2d(prof2)
        for a, b, c in cap0_tris:
            faces.append([rings[0][a], rings[0][c], rings[0][b]])
            faces.append([rings[-1][a], rings[-1][b], rings[-1][c]])

    faces = _ensure_outward_faces(positions, faces)
    actual_name = _resolve_name(ctx.scene, name, "sweep")
    ctx.scene.add_mesh(actual_name, positions, faces, tags=["sweep", "curve"])


def _catmull_rom_ring(rings: list[list[tuple[float, float, float]]], segs_per_span: int, closed: bool):
    m = len(rings)
    n = len(rings[0])
    if segs_per_span <= 1 or m < 2:
        return rings
    out: list[list[tuple[float, float, float]]] = []
    spans = m if closed else m - 1
    for si in range(spans):
        r0 = rings[(si - 1) % m] if closed else rings[max(0, si - 1)]
        r1 = rings[si]
        r2 = rings[(si + 1) % m]
        r3 = rings[(si + 2) % m] if closed else rings[min(m - 1, si + 2)]
        end_k = segs_per_span if (not closed and si == spans - 1) else segs_per_span - 1
        for k in range(end_k + 1):
            t = k / segs_per_span
            t2, t3 = t * t, t * t * t
            ring_pt = []
            for j in range(n):
                p0, p1, p2, p3 = r0[j], r1[j], r2[j], r3[j]
                ring_pt.append(tuple(
                    0.5 * (
                        2.0 * p1[c]
                        + (-p0[c] + p2[c]) * t
                        + (2.0 * p0[c] - 5.0 * p1[c] + 4.0 * p2[c] - p3[c]) * t2
                        + (-p0[c] + 3.0 * p1[c] - 3.0 * p2[c] + p3[c]) * t3
                    )
                    for c in range(3)
                ))
            out.append(ring_pt)
    return out


@command("shape")
def loft_profiles(
    ctx,
    profiles,
    heights=None,
    segments=1,
    closed=False,
    cap_ends=True,
    name=None,
):
    """Loft smoothly across 2 or more 2D/3D cross-section profiles with seam alignment and optional caps."""
    if not isinstance(profiles, (list, tuple)) or len(profiles) < 2:
        raise ValueError("loft_profiles requires at least 2 profiles")
    if not isinstance(closed, bool) or not isinstance(cap_ends, bool):
        raise ValueError("closed and cap_ends must be bools")
    segs = _int(segments, "segments", 1, 64)

    raw_rings: list[list[tuple[float, float, float]]] = []
    for i, spec in enumerate(profiles):
        pts, _, _ = _resolve_curve_entry(ctx.scene, spec, f"profiles[{i}]")
        pts = _clean_loop_3d(pts)
        if len(pts) < 3:
            raise ValueError(f"profiles[{i}] requires at least 3 distinct points")
        if heights is not None:
            if not isinstance(heights, (list, tuple)) or len(heights) != len(profiles):
                raise ValueError("heights length must match profiles length")
            hz = _num(heights[i], f"heights[{i}]")
            pts = [(p[0], p[1], hz) for p in pts]
        raw_rings.append(pts)

    common_n = max(len(r) for r in raw_rings)
    resampled = [_resample_ring_3d(r, common_n, closed=True) for r in raw_rings]
    aligned = [resampled[0]]
    for i in range(1, len(resampled)):
        aligned.append(_align_ring(aligned[-1], resampled[i]))

    interp_rings = _catmull_rom_ring(aligned, segs, closed=closed) if segs > 1 else aligned

    positions: list[list[float]] = []
    ring_indices: list[list[int]] = []
    for ring in interp_rings:
        idxs = []
        for p in ring:
            idxs.append(len(positions))
            positions.append([p[0], p[1], p[2]])
        ring_indices.append(idxs)

    faces: list[list[int]] = []
    m = len(ring_indices)
    spans = m if closed else m - 1
    for i in range(spans):
        r0 = ring_indices[i]
        r1 = ring_indices[(i + 1) % m]
        for j in range(common_n):
            nj = (j + 1) % common_n
            faces.append([r0[j], r0[nj], r1[nj]])
            faces.append([r0[j], r1[nj], r1[j]])

    if cap_ends and not closed:
        faces.extend(_cap_ring_faces(positions, ring_indices[0], reverse=True))
        faces.extend(_cap_ring_faces(positions, ring_indices[-1], reverse=False))

    faces = _ensure_outward_faces(positions, faces)
    actual_name = _resolve_name(ctx.scene, name, "loft")
    ctx.scene.add_mesh(actual_name, positions, faces, tags=["loft", "curve"])


@command("shape")
def offset_profile(
    ctx,
    profile,
    distance=0.1,
    join="miter",
    miter_limit=4.0,
    segments=8,
    name=None,
    in_place=False,
    preview=True,
):
    """Expand (`distance > 0`) or shrink (`distance < 0`) a 2D contour using Manifold CrossSection::offset."""
    dist = _num(distance, "distance")
    if join not in ("miter", "round", "bevel", "square"):
        raise ValueError(f"join must be 'miter', 'round', 'bevel', or 'square', got {join!r}")
    ml = _num(miter_limit, "miter_limit", lo=1.0, hi=100.0)
    segs = _int(segments, "segments", 3, 128)
    if not isinstance(in_place, bool) or not isinstance(preview, bool):
        raise ValueError("in_place and preview must be bools")

    pts3, closed, holes3 = _resolve_curve_entry(ctx.scene, profile, "profile")
    z0 = pts3[0][2] if pts3 else 0.0
    outer2 = _ensure_winding_2d(_clean_loop_2d([(p[0], p[1]) for p in pts3]), ccw=True)
    if len(outer2) < 3:
        raise ValueError("offset_profile requires at least 3 distinct vertices")
    holes2 = [_ensure_winding_2d(_clean_loop_2d([(p[0], p[1]) for p in h]), ccw=False) for h in holes3 if len(h) >= 3]
    outlines = [list(outer2)] + [list(h) for h in holes2 if len(h) >= 3]

    raw = ctx.scene.offset_profile_json(outlines, dist, join_type=join, miter_limit=ml, segments=segs)
    parsed = json.loads(raw)
    res_loops = parsed.get("outlines", parsed.get("polygons", [])) if isinstance(parsed, dict) else parsed
    if not res_loops:
        raise ValueError(f"offset_profile collapsed contour completely for distance={dist}")

    loops_3d = [[(float(p[0]), float(p[1]), z0) for p in lp] for lp in res_loops if len(lp) >= 3]
    if not loops_3d:
        raise ValueError("offset_profile produced no valid contour with >= 3 vertices")

    def _pt_in_poly_2d(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
        x, y = pt
        inside = False
        n_p = len(poly)
        j = n_p - 1
        for i in range(n_p):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if (yi > y) != (yj > y):
                ix = xi + (y - yi) * (xj - xi) / (yj - yi)
                if x < ix:
                    inside = not inside
            j = i
        return inside

    loops_info = []
    for lp in loops_3d:
        lp2 = [(p[0], p[1]) for p in lp]
        area = _signed_area_2d(lp2)
        loops_info.append((lp, lp2, area, abs(area)))

    # Determine containment parents and nesting depth (even depth = outer, odd depth = hole).
    n_lp = len(loops_info)
    parent_idx: list[int | None] = [None] * n_lp
    depth: list[int] = [0] * n_lp
    for i in range(n_lp):
        sample = loops_info[i][1][0]
        containing = [
            j for j in range(n_lp)
            if j != i and loops_info[j][3] > loops_info[i][3] and _pt_in_poly_2d(sample, loops_info[j][1])
        ]
        depth[i] = len(containing)
        if containing:
            parent_idx[i] = min(containing, key=lambda j: loops_info[j][3])

    outers = [i for i in range(n_lp) if depth[i] % 2 == 0 and loops_info[i][2] > 0.0]
    if not outers:
        # Fallback if a polygon ring came back inverted: even-depth contours are still outers.
        outers = [i for i in range(n_lp) if depth[i] % 2 == 0]
    outers.sort(key=lambda i: loops_info[i][3], reverse=True)

    holes_by_outer: dict[int, list[list[tuple[float, float, float]]]] = {oi: [] for oi in outers}
    for i in range(n_lp):
        if i in holes_by_outer:
            continue
        p_idx = parent_idx[i]
        if p_idx is not None and p_idx in holes_by_outer and (loops_info[i][2] < 0.0 or depth[i] % 2 == 1):
            holes_by_outer[p_idx].append(loops_info[i][0])

    extra = _load_extra(ctx.scene)
    if in_place and isinstance(profile, str) and profile in extra.get("curves", {}):
        base_name = profile
        if preview and base_name in set(ctx.scene.names("all")):
            ctx.scene.remove_part(base_name)
    else:
        base_name = _resolve_name(ctx.scene, name, "offset", extra)

    for rank, oi in enumerate(outers):
        outer_lp = loops_info[oi][0]
        outer_holes = holes_by_outer[oi]
        if rank == 0:
            curve_name = base_name
        else:
            extra = _load_extra(ctx.scene)
            curve_name = _unique_name(ctx.scene, base_name, extra)
        _store_curve(ctx.scene, curve_name, "offset", outer_lp, closed=closed or True, plane="xy", holes=outer_holes)
        if preview:
            _add_curve_preview(ctx, curve_name, outer_lp, closed=True, radius=None, tags=["curve", "offset"])


@command("shape")
def fillet_corners(
    ctx,
    profile,
    radius=0.1,
    corners=None,
    segments=8,
    name=None,
    in_place=False,
    clamp=True,
    preview=True,
):
    """Round all or selected 2D profile corners with exact tangent circular arcs."""
    rad_req = _num(radius, "radius", gt=0.0)
    segs = _int(segments, "segments", 1, 64)
    if not isinstance(in_place, bool) or not isinstance(clamp, bool) or not isinstance(preview, bool):
        raise ValueError("in_place, clamp, and preview must be bools")

    pts3, closed, holes3 = _resolve_curve_entry(ctx.scene, profile, "profile")
    z0 = pts3[0][2] if pts3 else 0.0
    pts2 = _clean_loop_2d([(p[0], p[1]) for p in pts3])
    n = len(pts2)
    if n < 3:
        raise ValueError("fillet_corners requires at least 3 distinct vertices")
    corner_set = set(range(n)) if corners is None else {
        _int(idx, "corner index", 0, n - 1) for idx in corners
    }

    out_pts: list[tuple[float, float, float]] = []
    for i in range(n):
        if i not in corner_set or (not closed and (i == 0 or i == n - 1)):
            out_pts.append((pts2[i][0], pts2[i][1], z0))
            continue
        p_prev = pts2[(i - 1) % n]
        p_cur = pts2[i]
        p_next = pts2[(i + 1) % n]
        v1 = (p_prev[0] - p_cur[0], p_prev[1] - p_cur[1])
        v2 = (p_next[0] - p_cur[0], p_next[1] - p_cur[1])
        l1 = math.hypot(v1[0], v1[1])
        l2 = math.hypot(v2[0], v2[1])
        if l1 <= 1e-9 or l2 <= 1e-9:
            out_pts.append((p_cur[0], p_cur[1], z0))
            continue
        u1 = (v1[0] / l1, v1[1] / l1)
        u2 = (v2[0] / l2, v2[1] / l2)
        dot = max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1]))
        theta = math.acos(dot)
        if theta <= 1e-4 or math.pi - theta <= 1e-4:
            out_pts.append((p_cur[0], p_cur[1], z0))
            continue
        half = theta * 0.5
        tan_h = math.tan(half)
        sin_h = math.sin(half)
        d = rad_req / tan_h
        max_d = 0.49 * min(l1, l2)
        if d > max_d:
            if not clamp:
                raise ValueError(f"fillet radius {rad_req} exceeds corner {i} limit ({max_d * tan_h:.4g})")
            d = max_d
            r_eff = d * tan_h
        else:
            r_eff = rad_req
        t1 = (p_cur[0] + u1[0] * d, p_cur[1] + u1[1] * d)
        t2 = (p_cur[0] + u2[0] * d, p_cur[1] + u2[1] * d)
        bis = (u1[0] + u2[0], u1[1] + u2[1])
        blen = math.hypot(bis[0], bis[1])
        center_dist = r_eff / sin_h
        cx = p_cur[0] + (bis[0] / blen) * center_dist
        cy = p_cur[1] + (bis[1] / blen) * center_dist
        a1 = math.atan2(t1[1] - cy, t1[0] - cx)
        a2 = math.atan2(t2[1] - cy, t2[0] - cx)
        da = a2 - a1
        while da > math.pi:
            da -= math.tau
        while da < -math.pi:
            da += math.tau
        for k in range(segs + 1):
            ang = a1 + da * (k / segs)
            out_pts.append((cx + math.cos(ang) * r_eff, cy + math.sin(ang) * r_eff, z0))

    extra = _load_extra(ctx.scene)
    if in_place and isinstance(profile, str) and profile in extra.get("curves", {}):
        actual_name = profile
        if preview and actual_name in set(ctx.scene.names("all")):
            ctx.scene.remove_part(actual_name)
    else:
        actual_name = _resolve_name(ctx.scene, name, "fillet", extra)
    _store_curve(ctx.scene, actual_name, "fillet", out_pts, closed=closed, plane="xy", holes=holes3)
    if preview:
        _add_curve_preview(ctx, actual_name, out_pts, closed=closed, radius=None, tags=["curve", "fillet"])


@command("modifier")
def bisect_mesh(
    ctx,
    target,
    plane_point=(0.0, 0.0, 0.0),
    plane_normal=(0.0, 0.0, 1.0),
    clear_inner=False,
    clear_outer=False,
    fill=True,
):
    """Slice `target` cleanly along a plane with optional cap and half-space clearing."""
    if not isinstance(clear_inner, bool) or not isinstance(clear_outer, bool) or not isinstance(fill, bool):
        raise ValueError("clear_inner, clear_outer, and fill must be bools")
    if clear_inner and clear_outer:
        raise ValueError("cannot set both clear_inner=True and clear_outer=True")
    pp = _vec3(plane_point, "plane_point")
    pn = _vec3(plane_normal, "plane_normal")
    nlen = _vlen(pn)
    if nlen <= 1e-12:
        raise ValueError("plane_normal must be non-zero")
    unit_n = [pn[0] / nlen, pn[1] / nlen, pn[2] / nlen]
    offset = unit_n[0] * pp[0] + unit_n[1] * pp[1] + unit_n[2] * pp[2]
    matched = ctx.scene.names(target)
    res = json.loads(
        ctx.scene.bisect_mesh(
            target,
            unit_n,
            offset,
            cap=fill,
            clear_inner=clear_inner,
            clear_outer=clear_outer,
            name_pos=target if clear_inner else None,
            name_neg=target if clear_outer else None,
        )
    )
    _clear_selection_for(ctx.scene, matched)
    return res


def _extract_boundary_loops(faces: list) -> list[list[int]]:
    """Extract ordered open boundary vertex loops from a triangle mesh."""
    edge_count: dict[tuple[int, int], int] = {}
    directed: list[tuple[int, int]] = []
    for f in faces:
        for u, v in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            key = (u, v) if u < v else (v, u)
            edge_count[key] = edge_count.get(key, 0) + 1
            directed.append((u, v))
    adj: dict[int, list[int]] = {}
    for u, v in directed:
        key = (u, v) if u < v else (v, u)
        if edge_count[key] == 1:
            adj.setdefault(u, []).append(v)

    visited: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    for start_u, nbrs in adj.items():
        for start_v in nbrs:
            if (start_u, start_v) in visited:
                continue
            loop = [start_u]
            visited.add((start_u, start_v))
            cur = start_v
            while cur != start_u:
                loop.append(cur)
                nxt_list = [w for w in adj.get(cur, []) if (cur, w) not in visited]
                if not nxt_list:
                    break
                nxt = nxt_list[0]
                visited.add((cur, nxt))
                cur = nxt
            if len(loop) >= 3:
                loops.append(loop)
    return loops


def _chain_edge_pairs_to_loops(edges: list[list[int]]) -> list[list[int]]:
    adj: dict[int, list[int]] = {}
    for e in edges:
        if len(e) == 2:
            a, b = int(e[0]), int(e[1])
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    seen_e: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    for start in list(adj.keys()):
        for nxt in adj[start]:
            key = (start, nxt) if start < nxt else (nxt, start)
            if key in seen_e:
                continue
            seen_e.add(key)
            loop = [start]
            cur = nxt
            while cur != start:
                loop.append(cur)
                cands = []
                for w in adj.get(cur, []):
                    ek = (cur, w) if cur < w else (w, cur)
                    if ek not in seen_e:
                        cands.append((w, ek))
                if not cands:
                    break
                w, ek = cands[0]
                seen_e.add(ek)
                cur = w
            if len(loop) >= 3:
                loops.append(loop)
    return loops


@command("modifier")
def bridge_edge_loops(
    ctx,
    target,
    other=None,
    loop_a=None,
    loop_b=None,
    segments=1,
    twist=0,
    smooth=False,
):
    """Connect two open edge loops (explicit, selected, or auto-detected) with clean quad strips."""
    segs = _int(segments, "segments", 1, 64)
    if isinstance(twist, bool) or not isinstance(twist, int):
        raise ValueError(f"twist must be an integer, got {twist!r}")
    if not isinstance(smooth, bool):
        raise ValueError(f"smooth must be a bool, got {smooth!r}")

    t_names = ctx.scene.names(target)
    if len(t_names) != 1:
        raise ValueError(f"bridge_edge_loops expects a single target part, got {t_names!r}")
    t_name = t_names[0]
    m_a = ctx.scene.get_mesh(t_name)
    pos = [list(p) for p in m_a["positions"]]
    faces = [list(f) for f in m_a["faces"]]
    uvs = [list(u) for u in m_a["uvs"]] if m_a["uvs"] else None
    vcols = [list(c) for c in m_a["vertex_colors"]] if m_a["vertex_colors"] else None
    fmats = list(m_a.get("face_materials", [])) if m_a.get("face_materials") else None

    o_name = None
    if other is not None:
        o_names = ctx.scene.names(other)
        if len(o_names) != 1:
            raise ValueError(f"other must match a single part, got {o_names!r}")
        o_name = o_names[0]
        if o_name == t_name:
            raise ValueError("other must differ from target")
        m_b = ctx.scene.get_mesh(o_name)
        v_off = len(pos)
        pos.extend([list(p) for p in m_b["positions"]])
        faces.extend([[f[0] + v_off, f[1] + v_off, f[2] + v_off] for f in m_b["faces"]])
        if uvs is not None:
            uvs.extend([list(u) for u in m_b["uvs"]] if m_b["uvs"] else [[0.0, 0.0]] * len(m_b["positions"]))
        if vcols is not None:
            vcols.extend([list(c) for c in m_b["vertex_colors"]] if m_b["vertex_colors"] else [[0.8, 0.8, 0.8]] * len(m_b["positions"]))
        if fmats is not None:
            fmats.extend(list(m_b.get("face_materials", [])) if m_b.get("face_materials") else [0] * len(m_b["faces"]))
        b_loops = _extract_boundary_loops(m_b["faces"])
        b_loops = [[idx + v_off for idx in lp] for lp in b_loops]
        a_loops = _extract_boundary_loops(m_a["faces"])
    else:
        a_loops = []
        b_loops = []

    if loop_a is not None and loop_b is not None:
        la = [_int(i, "loop_a", 0, len(pos) - 1) for i in loop_a]
        lb = [_int(i, "loop_b", 0, len(pos) - 1) for i in loop_b]
    elif o_name is not None:
        if not a_loops or not b_loops:
            raise ValueError("could not detect open boundary loops on both target and other")
        def _loop_center(lp: list[int]):
            n_l = len(lp)
            return (
                sum(pos[i][0] for i in lp) / n_l,
                sum(pos[i][1] for i in lp) / n_l,
                sum(pos[i][2] for i in lp) / n_l,
            )

        best_pair = (a_loops[0], b_loops[0])
        best_dist2 = float("inf")
        b_centers = [(_loop_center(bl), bl) for bl in b_loops]
        for al in a_loops:
            ac = _loop_center(al)
            for bc, bl in b_centers:
                dx, dy, dz = ac[0] - bc[0], ac[1] - bc[1], ac[2] - bc[2]
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < best_dist2:
                    best_dist2 = d2
                    best_pair = (al, bl)
        la, lb = best_pair
    else:
        extra = _load_extra(ctx.scene)
        sel_edges = extra.get("selections", {}).get("by_part", {}).get(t_name, {}).get("edges", [])
        loops = _chain_edge_pairs_to_loops(sel_edges) if sel_edges else []
        if len(loops) < 2:
            loops = _extract_boundary_loops(faces)
        if len(loops) < 2:
            raise ValueError(f"need 2 open edge loops on '{t_name}', found {len(loops)}")
        loops.sort(key=len, reverse=True)
        la, lb = loops[0], loops[1]

    if len(la) < 3 or len(lb) < 3:
        raise ValueError("each edge loop requires at least 3 vertices")

    ring_a = list(la)
    ring_b = list(lb)
    na, nb = len(ring_a), len(ring_b)
    common_n = max(na, nb)

    # Compute existing directed edges BEFORE appending bridge triangles so flip_winding matches la's true mesh edges.
    existing_dir_edges = set()
    for f in faces:
        existing_dir_edges.add((f[0], f[1]))
        existing_dir_edges.add((f[1], f[2]))
        existing_dir_edges.add((f[2], f[0]))
    flip_winding = (ring_a[0], ring_a[1]) in existing_dir_edges

    def _norm_arc_params(ring_ids: list[int]) -> tuple[list[float], float]:
        dists = [0.0]
        n_r = len(ring_ids)
        for idx in range(n_r):
            p0 = pos[ring_ids[idx]]
            p1 = pos[ring_ids[(idx + 1) % n_r]]
            dists.append(dists[-1] + _vlen(_vsub(p1, p0)))
        return dists, dists[-1]

    def _sample_shifted_ring(cand: list[int], sh: int, t_norm: float, edge_lens: list[float], total_len: float):
        if total_len <= 1e-12:
            return pos[cand[sh % len(cand)]]
        target_s = (t_norm % 1.0) * total_len
        acc = 0.0
        n_c = len(cand)
        for step in range(n_c):
            idx = (sh + step) % n_c
            elen = edge_lens[idx]
            if acc + elen >= target_s or step == n_c - 1:
                u = (target_s - acc) / max(elen, 1e-12)
                p0 = pos[cand[idx]]
                p1 = pos[cand[(idx + 1) % n_c]]
                return (
                    p0[0] + (p1[0] - p0[0]) * u,
                    p0[1] + (p1[1] - p0[1]) * u,
                    p0[2] + (p1[2] - p0[2]) * u,
                )
            acc += elen
        return pos[cand[sh % n_c]]

    # Align orientation + cyclic shift minimizing squared distance between corresponding arc-length points.
    a_dists, a_total = _norm_arc_params(ring_a)
    a_t = [(d / a_total if a_total > 1e-12 else k / na) for k, d in enumerate(a_dists[:-1])]
    best_cost = float("inf")
    best_b = ring_b
    for cand in (ring_b, list(reversed(ring_b))):
        if na == nb:
            for sh in range(nb):
                cost = sum(_vlen(_vsub(pos[ring_a[k]], pos[cand[(k + sh) % nb]])) ** 2 for k in range(na))
                if cost < best_cost:
                    best_cost = cost
                    best_b = [cand[(k + sh) % nb] for k in range(nb)]
        else:
            c_dists, c_total = _norm_arc_params(cand)
            c_elens = [c_dists[i + 1] - c_dists[i] for i in range(nb)]
            for sh in range(nb):
                cost = 0.0
                for k in range(na):
                    pb_s = _sample_shifted_ring(cand, sh, a_t[k], c_elens, c_total)
                    cost += _vlen(_vsub(pos[ring_a[k]], pb_s)) ** 2
                if cost < best_cost:
                    best_cost = cost
                    best_b = [cand[(k + sh) % nb] for k in range(nb)]
    if twist:
        t_sh = twist % nb
        best_b = best_b[t_sh:] + best_b[:t_sh]
    ring_b = best_b

    # Check if a direct segments=1 bridge would duplicate an existing interior edge (e.g., 1-ring open cylinder).
    existing_undir_edges = set()
    for f in faces:
        for u, v in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            existing_undir_edges.add((u, v) if u < v else (v, u))

    def _pair_triangles(r0: list[int], r1: list[int]) -> list[list[int]]:
        n0, n1 = len(r0), len(r1)
        out: list[list[int]] = []
        if n0 == n1:
            for k in range(n0):
                nk = (k + 1) % n0
                if flip_winding:
                    out.append([r0[nk], r0[k], r1[k]])
                    out.append([r0[nk], r1[k], r1[nk]])
                else:
                    out.append([r0[k], r0[nk], r1[nk]])
                    out.append([r0[k], r1[nk], r1[k]])
            return out
        # Advancing-front shortest-diagonal zipper triangulation preserving exact loop vertices.
        i = 0
        j = 0
        while i < n0 or j < n1:
            a = r0[i % n0]
            a_next = r0[(i + 1) % n0]
            b = r1[j % n1]
            b_next = r1[(j + 1) % n1]
            if i == n0:
                advance_i = False
            elif j == n1:
                advance_i = True
            else:
                d_i = _vlen(_vsub(pos[a_next], pos[b]))
                d_j = _vlen(_vsub(pos[a], pos[b_next]))
                advance_i = d_i <= d_j
            if advance_i:
                out.append([a, b, a_next] if flip_winding else [a, a_next, b])
                i += 1
            else:
                out.append([a, b, b_next] if flip_winding else [a, b_next, b])
                j += 1
        return out

    segs_eff = segs
    if segs_eff == 1 and o_name is None:
        direct_tris = _pair_triangles(ring_a, ring_b)
        ra_set, rb_set = set(ring_a), set(ring_b)
        for t in direct_tris:
            for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                if (u in ra_set and v in rb_set) or (u in rb_set and v in ra_set):
                    if ((u, v) if u < v else (v, u)) in existing_undir_edges:
                        segs_eff = 2
                        break
            if segs_eff == 2:
                break

    # Build intermediate rings (linear or Hermite smooth) strictly between original ring_a and ring_b.
    _, _, _, n_a = _ring_plane_basis([tuple(pos[i]) for i in ring_a])
    _, _, _, n_b = _ring_plane_basis([tuple(pos[i]) for i in ring_b])
    ca = tuple(sum(pos[i][k] for i in ring_a) / na for k in range(3))
    cb = tuple(sum(pos[i][k] for i in ring_b) / nb for k in range(3))
    d_ab = _vsub(cb, ca)
    if _vdot(n_a, d_ab) < 0.0:
        n_a = _vmul(n_a, -1.0)
    if _vdot(n_b, d_ab) < 0.0:
        n_b = _vmul(n_b, -1.0)

    rings: list[list[int]] = [ring_a]
    if segs_eff >= 2:
        if na == nb:
            mid_src_a = [tuple(pos[i]) for i in ring_a]
            mid_src_b = [tuple(pos[i]) for i in ring_b]
        else:
            mid_src_a = _resample_ring_3d([tuple(pos[i]) for i in ring_a], common_n, closed=True)
            mid_src_b = _resample_ring_3d([tuple(pos[i]) for i in ring_b], common_n, closed=True)
        for si in range(1, segs_eff):
            t = si / segs_eff
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            mid_ring = []
            for k in range(common_n):
                pa = mid_src_a[k]
                pb = mid_src_b[k]
                if smooth:
                    span = _vlen(_vsub(pb, pa)) * 0.65
                    m0 = _vmul(n_a, span)
                    m1 = _vmul(n_b, span)
                    pt = [h00 * pa[c] + h10 * m0[c] + h01 * pb[c] + h11 * m1[c] for c in range(3)]
                else:
                    pt = [pa[c] + (pb[c] - pa[c]) * t for c in range(3)]
                mid_ring.append(len(pos))
                pos.append(pt)
                if uvs is not None:
                    uvs.append([t, k / common_n])
                if vcols is not None:
                    vcols.append([0.8, 0.8, 0.8])
            rings.append(mid_ring)
    rings.append(ring_b)

    faces_added = 0
    for si in range(segs_eff):
        new_tris = _pair_triangles(rings[si], rings[si + 1])
        faces.extend(new_tris)
        faces_added += len(new_tris)
        if fmats is not None:
            fmats.extend([0] * len(new_tris))

    ctx.scene.set_mesh(
        t_name,
        pos,
        faces,
        uvs=uvs,
        vertex_colors=vcols,
        face_materials=fmats,
    )
    if o_name is not None:
        ctx.scene.remove_part(o_name)
    _clear_selection_for(ctx.scene, [t_name] + ([o_name] if o_name else []))
    return {
        "type": "bridge_edge_loops",
        "target": t_name,
        "other": o_name,
        "loop_size": common_n,
        "segments": segs_eff,
        "faces_added": faces_added,
    }
