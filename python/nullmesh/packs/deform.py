"""Deform pack: bend, twist, taper, displace noise, voronoi fracture, greebles, wireframe, pipes, cables, remesh."""

from __future__ import annotations

import json
import math
import random

from .._nullmesh import Scene
from ..registry import command


def _num(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def _pos_num(value, label: str) -> float:
    v = _num(value, label)
    if v <= 0.0:
        raise ValueError(f"{label} must be positive, got {value!r}")
    return v


def _int_range(value, label: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise ValueError(f"{label} must be an integer between {lo} and {hi}, got {value!r}")
    return value


def _vec3(value, label: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-number tuple/list, got {value!r}")
    return (_num(value[0], label), _num(value[1], label), _num(value[2], label))


def _vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vscale(a, s: float):
    return (a[0] * s, a[1] * s, a[2] * s)


def _vdot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _vlen(a) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vnorm(a):
    ln = _vlen(a)
    if ln <= 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def _rodrigues(v, k, cos_t: float, sin_t: float):
    kv = _vcross(k, v)
    kd = _vdot(k, v)
    return (
        v[0] * cos_t + kv[0] * sin_t + k[0] * kd * (1.0 - cos_t),
        v[1] * cos_t + kv[1] * sin_t + k[1] * kd * (1.0 - cos_t),
        v[2] * cos_t + kv[2] * sin_t + k[2] * kd * (1.0 - cos_t),
    )


def _ortho_basis(normal):
    n = _vnorm(normal)
    ref = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0)
    t = _vnorm(_vcross(ref, n))
    b = _vnorm(_vcross(n, t))
    return t, b, n


def _oriented_box_mesh(center, t, b, n, w: float, d: float, h: float):
    hw, hd = w * 0.5, d * 0.5
    corners = [
        (-hw, -hd, 0.0), (hw, -hd, 0.0), (hw, hd, 0.0), (-hw, hd, 0.0),
        (-hw, -hd, h), (hw, -hd, h), (hw, hd, h), (-hw, hd, h),
    ]
    pos = [
        [
            center[0] + u * t[0] + v * b[0] + z * n[0],
            center[1] + u * t[1] + v * b[1] + z * n[1],
            center[2] + u * t[2] + v * b[2] + z * n[2],
        ]
        for u, v, z in corners
    ]
    # Outward CCW faces in right-handed (t, b, n) basis.
    faces = [
        [0, 2, 1], [0, 3, 2],  # bottom (-n)
        [4, 5, 6], [4, 6, 7],  # top (+n)
        [0, 1, 5], [0, 5, 4],  # -b
        [2, 3, 7], [2, 7, 6],  # +b
        [1, 2, 6], [1, 6, 5],  # +t
        [3, 0, 4], [3, 4, 7],  # -t
    ]
    return pos, faces


def _build_tube_mesh(points, radii, segments: int):
    """Build a closed watertight tube along `points` with per-point `radii` using parallel transport."""
    m = len(points)
    tangents = []
    for i in range(m):
        if i == 0:
            t = _vsub(points[1], points[0])
        elif i == m - 1:
            t = _vsub(points[-1], points[-2])
        else:
            t1 = _vnorm(_vsub(points[i], points[i - 1]))
            t2 = _vnorm(_vsub(points[i + 1], points[i]))
            s = _vadd(t1, t2)
            t = s if _vlen(s) > 1e-9 else t2
        tangents.append(_vnorm(t))

    ref = (0.0, 0.0, 1.0) if abs(tangents[0][2]) < 0.9 else (1.0, 0.0, 0.0)
    normal = _vnorm(_vcross(tangents[0], ref))

    positions = []
    uvs = []
    arc = 0.0
    for i in range(m):
        if i > 0:
            arc += _vlen(_vsub(points[i], points[i - 1]))
            t_prev, t_cur = tangents[i - 1], tangents[i]
            dot = max(-1.0, min(1.0, _vdot(t_prev, t_cur)))
            if dot < 1.0 - 1e-9:
                axis = _vcross(t_prev, t_cur)
                alen = _vlen(axis)
                if alen > 1e-9:
                    k = _vscale(axis, 1.0 / alen)
                    normal = _rodrigues(normal, k, dot, math.sqrt(max(0.0, 1.0 - dot * dot)))
            normal = _vnorm(_vsub(normal, _vscale(t_cur, _vdot(normal, t_cur))))
        binorm = _vnorm(_vcross(tangents[i], normal))
        p = points[i]
        r = radii[i]
        for j in range(segments):
            ang = math.tau * j / segments
            ca, sa = math.cos(ang), math.sin(ang)
            radial = (
                ca * normal[0] + sa * binorm[0],
                ca * normal[1] + sa * binorm[1],
                ca * normal[2] + sa * binorm[2],
            )
            positions.append([p[0] + r * radial[0], p[1] + r * radial[1], p[2] + r * radial[2]])
            uvs.append([j / segments, arc])

    faces = []
    for i in range(m - 1):
        r0 = i * segments
        r1 = (i + 1) * segments
        for j in range(segments):
            nj = (j + 1) % segments
            a = r0 + j
            b = r1 + j
            c = r1 + nj
            d = r0 + nj
            # Outward CCW for (T, N, B) frame.
            faces.append([a, c, b])
            faces.append([a, d, c])

    # Start cap (normal -T_0)
    c0_idx = len(positions)
    positions.append([points[0][0], points[0][1], points[0][2]])
    uvs.append([0.5, 0.0])
    for j in range(segments):
        nj = (j + 1) % segments
        faces.append([c0_idx, nj, j])

    # End cap (normal +T_{-1})
    c1_idx = len(positions)
    positions.append([points[-1][0], points[-1][1], points[-1][2]])
    uvs.append([0.5, arc])
    last_ring = (m - 1) * segments
    for j in range(segments):
        nj = (j + 1) % segments
        faces.append([c1_idx, last_ring + j, last_ring + nj])

    return positions, faces, uvs


def _validate_axis(axis: str, label: str = "axis") -> str:
    if axis not in ("x", "y", "z"):
        raise ValueError(f"{label} must be 'x', 'y', or 'z', got {axis!r}")
    return axis


@command("modifier")
def bend_mesh(ctx, target, angle_deg=45.0, axis="z", bend_axis="x", refine_length=None):
    """Curve `target` along `axis` bending toward `bend_axis` by `angle_deg`."""
    ang = _num(angle_deg, "angle_deg")
    if not (-360.0 <= ang <= 360.0):
        raise ValueError(f"angle_deg must be between -360 and 360, got {angle_deg!r}")
    ax = _validate_axis(axis, "axis")
    bax = _validate_axis(bend_axis, "bend_axis")
    if ax == bax:
        raise ValueError(f"bend_axis ({bax!r}) must differ from axis ({ax!r})")
    params = {"angle_deg": ang, "axis": ax, "bend_axis": bax}
    if refine_length is not None:
        params["refine_length"] = _pos_num(refine_length, "refine_length")
    return json.loads(ctx.scene.deform_part(target, "bend", json.dumps(params)))


@command("modifier")
def twist_mesh(ctx, target, angle_deg=90.0, axis="z", refine_length=None):
    """Apply a helical twist around `axis` across `target`."""
    ang = _num(angle_deg, "angle_deg")
    if not (-1440.0 <= ang <= 1440.0):
        raise ValueError(f"angle_deg must be between -1440 and 1440, got {angle_deg!r}")
    ax = _validate_axis(axis, "axis")
    params = {"angle_deg": ang, "axis": ax}
    if refine_length is not None:
        params["refine_length"] = _pos_num(refine_length, "refine_length")
    return json.loads(ctx.scene.deform_part(target, "twist", json.dumps(params)))


@command("modifier")
def taper_mesh(ctx, target, factor=0.5, axis="z", start_scale=1.0, end_scale=None, refine_length=None):
    """Narrow or widen `target` smoothly along `axis`."""
    fac = _pos_num(factor, "factor")
    s0 = _pos_num(start_scale, "start_scale")
    s1 = fac if end_scale is None else _pos_num(end_scale, "end_scale")
    ax = _validate_axis(axis, "axis")
    params = {"factor": fac, "start_scale": s0, "end_scale": s1, "axis": ax}
    if refine_length is not None:
        params["refine_length"] = _pos_num(refine_length, "refine_length")
    return json.loads(ctx.scene.deform_part(target, "taper", json.dumps(params)))


@command("modifier")
def displace_noise(ctx, target, amplitude=None, scale=2.0, octaves=3, seed=42, refine_length=None):
    """Displace `target` vertices with deterministic procedural fractal noise."""
    sc = _pos_num(scale, "scale")
    oc = _int_range(octaves, "octaves", 1, 6)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    params = {"scale": sc, "octaves": oc, "seed": seed}
    if amplitude is not None:
        amp = _num(amplitude, "amplitude")
        if amp < 0.0:
            raise ValueError(f"amplitude cannot be negative, got {amplitude!r}")
        params["amplitude"] = amp
    if refine_length is not None:
        params["refine_length"] = _pos_num(refine_length, "refine_length")
    res = json.loads(ctx.scene.deform_part(target, "displace_noise", json.dumps(params)))
    for pn in ctx.scene.names(target):
        meta = ctx.scene.get_part_meta(pn)
        tags = list(meta.get("tags", []))
        if "noise" not in tags:
            tags.append("noise")
            ctx.scene.set_part_meta(pn, tags=tags)
    return res


@command("modifier")
def fracture_voronoi(ctx, target, chunks=8, seed=42, gap=0.0, keep_original=False):
    """Shatter `target` into watertight Voronoi rigid chunks."""
    n = _int_range(chunks, "chunks", 2, 128)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    g = _num(gap, "gap")
    if g < 0.0:
        raise ValueError(f"gap cannot be negative, got {gap!r}")
    if not isinstance(keep_original, bool):
        raise ValueError(f"keep_original must be a bool, got {keep_original!r}")
    names = ctx.scene.fracture_voronoi(target, n, seed, g, keep_original)
    for pn in names:
        meta = ctx.scene.get_part_meta(pn)
        tags = list(meta.get("tags", []))
        for t in ("fracture", "procedural"):
            if t not in tags:
                tags.append(t)
        ctx.scene.set_part_meta(pn, tags=tags)
    return {"type": "fracture_voronoi", "target": target, "chunks": len(names), "parts": names, "seed": seed, "gap": g}


@command("modifier")
def remesh_voxel(ctx, target, voxel_size=None, resolution=24):
    """Rebuild clean, watertight manifold topology for `target` via SDF voxel remeshing."""
    res = _int_range(resolution, "resolution", 6, 96)
    vs = None if voxel_size is None else _pos_num(voxel_size, "voxel_size")
    return json.loads(ctx.scene.remesh_voxel(target, vs, res))


@command("modifier")
def add_wireframe(ctx, target, radius=0.005, segments=6, name=None):
    """Convert edges of `target` into a closed solid tubular strut wireframe part."""
    r = _pos_num(radius, "radius")
    seg = _int_range(segments, "segments", 3, 32)
    wf_name = ctx.scene.add_wireframe_mesh(target, r, name, seg)
    return {"type": "add_wireframe", "target": target, "name": wf_name, "radius": r, "segments": seg}


@command("modifier")
def add_greebles(
    ctx,
    target,
    count=24,
    height=None,
    seed=42,
    face="all",
    min_scale=0.04,
    max_scale=0.14,
    style="mixed",
    name=None,
):
    """Generate deterministic multi-panel sci-fi surface greebles anchored on `target` faces."""
    n_req = _int_range(count, "count", 1, 256)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    s_min = _pos_num(min_scale, "min_scale")
    s_max = _pos_num(max_scale, "max_scale")
    if s_max < s_min:
        raise ValueError(f"max_scale ({s_max}) must be >= min_scale ({s_min})")
    if face not in ("all", "top", "bottom", "left", "right", "front", "back"):
        raise ValueError(f"unknown face filter {face!r}")
    if style not in ("mixed", "panels", "vents", "blocks"):
        raise ValueError(f"style must be 'mixed', 'panels', 'vents', or 'blocks', got {style!r}")

    face_dirs = {
        "top": (0.0, 0.0, 1.0),
        "bottom": (0.0, 0.0, -1.0),
        "right": (1.0, 0.0, 0.0),
        "left": (-1.0, 0.0, 0.0),
        "back": (0.0, 1.0, 0.0),
        "front": (0.0, -1.0, 0.0),
    }

    part_names = ctx.scene.names(target)
    lo, hi = ctx.scene.bounds(target)
    diag = math.sqrt(sum((hi[i] - lo[i]) ** 2 for i in range(3)))
    base_h = max(diag * 0.018, 1e-4) if height is None else _pos_num(height, "height")

    # Gather weighted triangle candidates matching the face normal filter.
    candidates = []
    weights = []
    for pname in part_names:
        mesh = ctx.scene.get_mesh(pname)
        verts = mesh["positions"]
        for i0, i1, i2 in mesh["faces"]:
            p0, p1, p2 = verts[i0], verts[i1], verts[i2]
            e1 = _vsub(p1, p0)
            e2 = _vsub(p2, p0)
            cr = _vcross(e1, e2)
            area2 = _vlen(cr)
            if area2 < 1e-12:
                continue
            nrm = _vscale(cr, 1.0 / area2)
            if face != "all" and _vdot(nrm, face_dirs[face]) < 0.7:
                continue
            candidates.append((p0, p1, p2, nrm))
            weights.append(area2 * 0.5)

    if not candidates:
        raise ValueError(f"no faces on '{target}' match face filter {face!r}")

    rng = random.Random(seed)
    base_name = name if name is not None else f"{target}_greebles"
    existing = set(ctx.scene.names("all")) if len(ctx.scene) else set()
    if any(p == base_name or p.startswith(f"{base_name}.") for p in existing):
        idx = 2
        while any(p == f"{base_name}_{idx}" or p.startswith(f"{base_name}_{idx}.") for p in existing):
            idx += 1
        base_name = f"{base_name}_{idx}"

    # Precompute cumulative weights for deterministic O(log N) sampling.
    total_w = sum(weights)
    cdf = []
    acc = 0.0
    for w in weights:
        acc += w / total_w
        cdf.append(acc)

    def pick_tri():
        u = rng.random()
        lo_i, hi_i = 0, len(cdf) - 1
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            if cdf[mid] < u:
                lo_i = mid + 1
            else:
                hi_i = mid
        return candidates[lo_i]

    part_scenes = []
    labels = []
    created = []
    for k in range(n_req):
        p0, p1, p2, nrm = pick_tri()
        # Uniform random point inside triangle.
        r1 = math.sqrt(rng.random())
        r2 = rng.random()
        wa, wb, wc = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
        pt = (
            wa * p0[0] + wb * p1[0] + wc * p2[0],
            wa * p0[1] + wb * p1[1] + wc * p2[1],
            wa * p0[2] + wb * p1[2] + wc * p2[2],
        )
        # Snap top-facing samples precisely onto BVH surface when available.
        if nrm[2] > 0.9:
            hit = ctx.scene.raycast_surface_z(target, pt[0], pt[1])
            if hit is not None:
                pt = (pt[0], pt[1], hit[0])
                nrm = _vnorm(hit[1])

        t_vec, b_vec, n_vec = _ortho_basis(nrm)
        gw = diag * rng.uniform(s_min, s_max)
        gd = diag * rng.uniform(s_min, s_max)
        gh = base_h * rng.uniform(0.55, 1.55)
        kind = style if style != "mixed" else rng.choice(("panels", "vents", "blocks"))

        # Slightly embed base inside the surface by 15% of gh so parts anchor solidly.
        anchor = _vsub(pt, _vscale(n_vec, gh * 0.15))
        label = str(k + 1)
        part_name = f"{base_name}.{label}"
        part_scene = Scene()
        if kind == "panels":
            pos, faces = _oriented_box_mesh(anchor, t_vec, b_vec, n_vec, gw, gd, gh * 0.65)
            part_scene.add_mesh("g", pos, faces, material="anodized_dark")
        elif kind == "vents":
            # Build a multi-rib slat cluster inside one combined watertight mesh.
            slats = 3
            slat_d = gd / (slats * 2.0 - 1.0)
            all_pos = []
            all_faces = []
            for s in range(slats):
                off_b = -gd * 0.5 + slat_d * (s * 2.0 + 0.5)
                sc = _vadd(anchor, _vscale(b_vec, off_b))
                pos, faces = _oriented_box_mesh(sc, t_vec, b_vec, n_vec, gw, slat_d, gh * 0.85)
                vo = len(all_pos)
                all_pos.extend(pos)
                all_faces.extend([[f[0] + vo, f[1] + vo, f[2] + vo] for f in faces])
            part_scene.add_mesh("g", all_pos, all_faces, material="brushed_metal")
        else:
            # Stepped mechanical block.
            all_pos, all_faces = _oriented_box_mesh(anchor, t_vec, b_vec, n_vec, gw, gd, gh * 0.7)
            top_c = _vadd(anchor, _vscale(n_vec, gh * 0.7))
            pos2, faces2 = _oriented_box_mesh(top_c, t_vec, b_vec, n_vec, gw * 0.58, gd * 0.58, gh * 0.65)
            vo = len(all_pos)
            all_pos.extend(pos2)
            all_faces.extend([[f[0] + vo, f[1] + vo, f[2] + vo] for f in faces2])
            part_scene.add_mesh("g", all_pos, all_faces, material="matte_obsidian")
        part_scenes.append(part_scene)
        labels.append(label)
        created.append(part_name)

    ctx.scene.add_group(part_scenes, base_name, labels, "greebles")
    for pn in created:
        meta = ctx.scene.get_part_meta(pn)
        tags = list(meta.get("tags", []))
        for t in ("greebles", "procedural"):
            if t not in tags:
                tags.append(t)
        ctx.scene.set_part_meta(pn, tags=tags)
    return {"type": "add_greebles", "target": target, "name": base_name, "count": len(created), "parts": created}


@command("shape")
def add_pipes(ctx, points=None, radius=0.05, elbow_radius=None, segments=12, flanges=True, name=None):
    """Auto-route watertight industrial cylindrical pipes with filleted elbows along `points`."""
    raw_pts = (
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.8), (1.8, 0.4, 0.8)]
        if points is None
        else points
    )
    if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) < 2:
        raise ValueError(f"points must contain at least 2 3D waypoints, got {raw_pts!r}")
    pts = [_vec3(p, "point") for p in raw_pts]
    for i in range(len(pts) - 1):
        if _vlen(_vsub(pts[i + 1], pts[i])) < 1e-6:
            raise ValueError(f"consecutive pipe waypoints {i} and {i + 1} are identical")
    r = _pos_num(radius, "radius")
    seg = _int_range(segments, "segments", 6, 64)
    er = None if elbow_radius is None else _num(elbow_radius, "elbow_radius")
    if er is not None and er < 0.0:
        raise ValueError(f"elbow_radius cannot be negative, got {elbow_radius!r}")
    if not isinstance(flanges, bool):
        raise ValueError(f"flanges must be a bool, got {flanges!r}")

    # Fillet sharp interior bends with smooth quadratic arc segments.
    path = [pts[0]]
    for i in range(1, len(pts) - 1):
        p_prev, p_cur, p_next = pts[i - 1], pts[i], pts[i + 1]
        v_in = _vsub(p_cur, p_prev)
        v_out = _vsub(p_next, p_cur)
        l_in, l_out = _vlen(v_in), _vlen(v_out)
        d_in, d_out = _vscale(v_in, 1.0 / l_in), _vscale(v_out, 1.0 / l_out)
        bend_r = min(r * 2.5, l_in * 0.4, l_out * 0.4) if er is None else min(er, l_in * 0.45, l_out * 0.45)
        if bend_r > 1e-5 and _vdot(d_in, d_out) < 0.999:
            a = _vsub(p_cur, _vscale(d_in, bend_r))
            b = _vadd(p_cur, _vscale(d_out, bend_r))
            steps = 8
            for s in range(steps + 1):
                u = s / steps
                iu = 1.0 - u
                qp = (
                    iu * iu * a[0] + 2.0 * iu * u * p_cur[0] + u * u * b[0],
                    iu * iu * a[1] + 2.0 * iu * u * p_cur[1] + u * u * b[1],
                    iu * iu * a[2] + 2.0 * iu * u * p_cur[2] + u * u * b[2],
                )
                if _vlen(_vsub(qp, path[-1])) > 1e-6:
                    path.append(qp)
        else:
            path.append(p_cur)
    if _vlen(_vsub(pts[-1], path[-1])) > 1e-6:
        path.append(pts[-1])

    radii = [r] * len(path)
    if flanges and len(path) >= 2:
        start_dir = _vnorm(_vsub(path[1], path[0]))
        end_dir = _vnorm(_vsub(path[-1], path[-2]))
        l0 = _vlen(_vsub(path[1], path[0]))
        l1 = _vlen(_vsub(path[-1], path[-2]))
        fw = min(r * 0.55, l0 * 0.25, l1 * 0.25)
        fr = r * 1.45
        if fw > 1e-5:
            p0 = path[0]
            p_end = path[-1]
            # Integrated stepped end flange rings keep the entire pipe a single watertight solid.
            prefix_pts = [p0, _vadd(p0, _vscale(start_dir, fw)), _vadd(p0, _vscale(start_dir, fw * 1.02))]
            prefix_r = [fr, fr, r]
            suffix_pts = [_vsub(p_end, _vscale(end_dir, fw * 1.02)), _vsub(p_end, _vscale(end_dir, fw)), p_end]
            suffix_r = [r, fr, fr]
            path = prefix_pts + path[1:-1] + suffix_pts
            radii = prefix_r + radii[1:-1] + suffix_r

    positions, faces, uvs = _build_tube_mesh(path, radii, seg)
    shape = Scene()
    shape.add_mesh("pipe", positions, faces, uvs=uvs, material="brushed_metal")
    ctx.scene.add_part(shape, name, "pipe")


@command("shape")
def add_cables(
    ctx,
    start=(0.0, 0.0, 1.0),
    end=(2.0, 0.0, 1.0),
    sag=0.4,
    radius=0.02,
    segments=24,
    radial_segments=10,
    anchors=None,
    count=1,
    spread=0.06,
    name=None,
):
    """Add gravity-draped catenary cables between `start`/`end` or across `anchors`."""
    sg = _num(sag, "sag")
    if sg < 0.0:
        raise ValueError(f"sag cannot be negative, got {sag!r}")
    r = _pos_num(radius, "radius")
    seg = _int_range(segments, "segments", 4, 256)
    rseg = _int_range(radial_segments, "radial_segments", 4, 64)
    cnt = _int_range(count, "count", 1, 16)
    sp = _num(spread, "spread")
    if sp < 0.0:
        raise ValueError(f"spread cannot be negative, got {spread!r}")

    if anchors is not None:
        if not isinstance(anchors, (list, tuple)) or len(anchors) < 2:
            raise ValueError(f"anchors must have at least 2 3D points, got {anchors!r}")
        pts = [_vec3(p, "anchor") for p in anchors]
    else:
        pts = [_vec3(start, "start"), _vec3(end, "end")]

    for i in range(len(pts) - 1):
        if _vlen(_vsub(pts[i + 1], pts[i])) < 1e-6:
            raise ValueError(f"consecutive cable anchors {i} and {i + 1} are identical")

    def catenary_path(offset_xy):
        path = []
        a_shape = 1.6
        denom = math.cosh(a_shape) - 1.0
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            span = _vsub(p1, p0)
            horiz = _vnorm((-span[1], span[0], 0.0)) if (abs(span[0]) + abs(span[1])) > 1e-6 else (1.0, 0.0, 0.0)
            off = _vscale(horiz, offset_xy)
            start_j = 0 if i == 0 else 1
            for s in range(start_j, seg + 1):
                u = s / seg
                drop = sg * (math.cosh(a_shape) - math.cosh(a_shape * (2.0 * u - 1.0))) / denom if sg > 0 else 0.0
                path.append((
                    p0[0] + span[0] * u + off[0],
                    p0[1] + span[1] * u + off[1],
                    p0[2] + span[2] * u - drop,
                ))
        return path

    if cnt == 1:
        path = catenary_path(0.0)
        positions, faces, uvs = _build_tube_mesh(path, [r] * len(path), rseg)
        shape = Scene()
        shape.add_mesh("cable", positions, faces, uvs=uvs, material="matte_obsidian")
        ctx.scene.add_part(shape, name, "cable")
    else:
        parts = []
        for k in range(cnt):
            off = (k - (cnt - 1) * 0.5) * sp
            path = catenary_path(off)
            positions, faces, uvs = _build_tube_mesh(path, [r] * len(path), rseg)
            sh = Scene()
            sh.add_mesh("cable", positions, faces, uvs=uvs, material="matte_obsidian")
            parts.append(sh)
        ctx.scene.add_group(parts, name, [f"strand_{i + 1}" for i in range(cnt)], "cables")
