"""CAD pack: printable parts. Defaults are physical sizes (converted to the scene
unit); numbers you pass are in scene units."""

from __future__ import annotations

import math

from .._nullmesh import Scene
from ..registry import command


def _require_positive(**values):
    for label, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be a positive finite number, got {value!r}")


def _box(w, d, h, z):
    shape = Scene()
    shape.add_box(w, d, h)
    shape.translate(0, 0, z, "all")
    return shape


def _cylinder(r, h):
    shape = Scene()
    shape.add_cylinder(r, h)
    return shape


def _prism(outline, height):
    shape = Scene()
    shape.add_prism([outline], height)
    return shape


@command("shape")
def enclosure(ctx, pcb_w, pcb_h, wall=None, height=None, clearance=None, lid=True, name=None):
    """Open case plus lid with a lip. The inside floor is at z=0.

    Parts are `name.base` and `name.lid`. `height` is the inside depth.
    """
    wall = ctx.mm(2) if wall is None else wall
    height = ctx.mm(20) if height is None else height
    clearance = ctx.mm(0.5) if clearance is None else clearance
    _require_positive(pcb_w=pcb_w, pcb_h=pcb_h, wall=wall, height=height)
    if isinstance(clearance, bool) or not isinstance(clearance, (int, float)) or not math.isfinite(clearance) or clearance < 0:
        raise ValueError(f"clearance cannot be negative, got {clearance!r}")

    inner_w, inner_d = pcb_w + 2 * clearance, pcb_h + 2 * clearance
    outer_w, outer_d = inner_w + 2 * wall, inner_d + 2 * wall
    base = _box(outer_w, outer_d, height + wall, (height - wall) / 2)
    base.boolean("cut", "all", _box(inner_w, inner_d, height, height / 2))
    parts, labels = [base], ["base"]

    if lid:
        fit, lip = ctx.mm(0.2), min(ctx.mm(3), height / 2)
        plate = _box(outer_w, outer_d, wall, height + wall / 2)
        lip_w, lip_d = inner_w - 2 * fit, inner_d - 2 * fit
        if lip_w <= 0.0 or lip_d <= 0.0:
            raise ValueError(
                f"enclosure inner cavity ({inner_w:.4g} x {inner_d:.4g}) is too small for a lid lip"
            )
        ring = _box(lip_w, lip_d, lip, height - lip / 2)
        if min(lip_w, lip_d) > 2 * wall:
            hole = _box(lip_w - 2 * wall, lip_d - 2 * wall, lip, height - lip / 2)
            ring.boolean("cut", "all", hole)
        plate.boolean("union", "all", ring)
        parts.append(plate)
        labels.append("lid")
    ctx.scene.add_group(parts, name, labels, "enclosure")


@command("shape")
def standoff(ctx, h, od=None, hole=None, name=None):
    """Screw post with its base at z=0, so it stands on an enclosure floor."""
    od = ctx.mm(6) if od is None else od
    hole = ctx.mm(2.5) if hole is None else hole
    _require_positive(h=h, od=od)
    if isinstance(hole, bool) or not isinstance(hole, (int, float)) or not math.isfinite(hole) or not (0 <= hole < od):
        raise ValueError(f"hole {hole!r} must be smaller than od {od!r}")
    post = _cylinder(od / 2, h)
    if hole:
        post.boolean("cut", "all", _cylinder(hole / 2, h))
    post.translate(0, 0, h / 2, "all")
    ctx.scene.add_part(post, name, "standoff")


PRESSURE_ANGLE = math.radians(20)


def _involute(angle):
    return math.tan(angle) - angle


def _gear_outline(teeth, mod):
    pitch = mod * teeth / 2
    base = pitch * math.cos(PRESSURE_ANGLE)
    tip, root = pitch + mod, pitch - 1.25 * mod
    half_at_pitch = math.pi / (2 * teeth) + _involute(PRESSURE_ANGLE)

    def half_angle(r):  # half the tooth thickness, as an angle, at radius r
        return half_at_pitch - _involute(math.acos(min(1.0, base / r)))

    def point(r, a):
        return (r * math.cos(a), r * math.sin(a))

    start = max(base, root)
    flank = [start + (tip - start) * i / 8 for i in range(9)]
    outline = []
    for k in range(teeth):
        center = math.tau * k / teeth
        if root < start:
            outline.append(point(root, center - half_angle(start)))
        outline += [point(r, center - half_angle(r)) for r in flank]
        outline.append(point(tip, center))
        outline += [point(r, center + half_angle(r)) for r in reversed(flank)]
        if root < start:
            outline.append(point(root, center + half_angle(start)))
        outline.append(point(root, center + math.pi / teeth))
    return outline, root


@command("shape")
def gear(ctx, teeth=24, mod=None, thickness=None, bore=0.0, name=None):
    """Involute spur gear, 20 degree pressure angle, axis Z, no undercut.

    `mod` is the module: pitch diameter = mod * teeth.
    """
    mod = ctx.mm(1) if mod is None else mod
    thickness = ctx.mm(5) if thickness is None else thickness
    if isinstance(teeth, bool) or not (isinstance(teeth, int) and 6 <= teeth <= 400):
        raise ValueError(f"teeth must be a whole number from 6 to 400, got {teeth!r}")
    _require_positive(mod=mod, thickness=thickness)
    outline, root = _gear_outline(teeth, mod)
    wheel = _prism(outline, thickness)
    if bore:
        if isinstance(bore, bool) or not isinstance(bore, (int, float)) or not math.isfinite(bore) or not (0 < bore < 1.8 * root):
            raise ValueError(f"bore must be under {1.8 * root:g} for this gear")
        wheel.boolean("cut", "all", _cylinder(bore / 2, thickness))
    ctx.scene.add_part(wheel, name, "gear")


@command("shape")
def vent_grille(ctx, w, h, slot=None, depth=None, pattern="slots", name=None):
    """A row of rounded slots or hex grid in the XY plane, meant as a cut() tool.

    Default `pattern="slots"` keeps slots running along Y, spaced one slot width apart.
    Use `pattern="hex"` for a staggered honeycomb cooling pattern.
    """
    slot = ctx.mm(1.5) if slot is None else slot
    depth = ctx.mm(10) if depth is None else depth
    _require_positive(w=w, h=h, slot=slot, depth=depth)
    if pattern not in ("slots", "hex"):
        raise ValueError(f"pattern must be 'slots' or 'hex', got {pattern!r}")

    if pattern == "slots":
        count = int((w + slot) // (2 * slot))
        if h < slot or not 1 <= count <= 500:
            raise ValueError("need h >= slot and room for 1 to 500 slots across w")

        radius, straight = slot / 2, h / 2 - slot / 2
        left = -(2 * count - 1) * slot / 2 + radius
        slots = []
        for i in range(count):
            x = left + 2 * slot * i
            top = [(x + radius * math.cos(math.pi * j / 8), straight + radius * math.sin(math.pi * j / 8))
                   for j in range(9)]
            bottom = [(2 * x - px, -py) for px, py in top]
            slots.append(_prism(top + bottom, depth))
        ctx.scene.add_group(slots, name, None, "vent_grille")
        return

    # Staggered hexagonal honeycomb perforation cutters.
    hr = slot
    dx = hr * 2.35
    dy = dx * math.sqrt(3.0) * 0.5
    nx = max(1, int((w - 2 * hr) // dx) + 1)
    ny = max(1, int((h - 2 * hr) // dy) + 1)
    cells = []
    for row in range(ny):
        cy = (row - (ny - 1) * 0.5) * dy
        x_shift = (dx * 0.5) if (row % 2 == 1) else 0.0
        for col in range(nx):
            cx = (col - (nx - 1) * 0.5) * dx + x_shift
            if abs(cx) + hr > w * 0.5 + 1e-9 or abs(cy) + hr > h * 0.5 + 1e-9:
                continue
            hex_pts = [
                (cx + hr * math.cos(math.tau * k / 6.0), cy + hr * math.sin(math.tau * k / 6.0))
                for k in range(6)
            ]
            cells.append(_prism(hex_pts, depth))
    if not cells or len(cells) > 500:
        raise ValueError(f"hex pattern yielded {len(cells)} cells; adjust w, h, or slot")
    ctx.scene.add_group(cells, name, None, "vent_grille")


# --- Extended Phase 6 CAD & Mechanical helpers ---

def _num(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def _pos(value, label: str) -> float:
    v = _num(value, label)
    if v <= 0.0:
        raise ValueError(f"{label} must be positive, got {value!r}")
    return v


def _int_range(value, label: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise ValueError(f"{label} must be an integer between {lo} and {hi}, got {value!r}")
    return value


def _shift(shape: Scene, x: float, y: float, z: float) -> None:
    if x != 0.0 or y != 0.0 or z != 0.0:
        shape.translate(x, y, z, "all")


def _box_at(w: float, d: float, h: float, cx: float, cy: float, cz: float) -> Scene:
    s = Scene()
    s.add_box(w, d, h)
    s.translate(cx, cy, cz, "all")
    return s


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


def _build_tube(points, radius: float, segments: int):
    m = len(points)
    tangents = []
    for i in range(m):
        if i == 0:
            t = _vsub(points[1], points[0])
        elif i == m - 1:
            t = _vsub(points[-1], points[-2])
        else:
            s = _vadd(_vnorm(_vsub(points[i], points[i - 1])), _vnorm(_vsub(points[i + 1], points[i])))
            t = s if _vlen(s) > 1e-9 else _vsub(points[i + 1], points[i])
        tangents.append(_vnorm(t))

    ref = (0.0, 0.0, 1.0) if abs(tangents[0][2]) < 0.9 else (1.0, 0.0, 0.0)
    normal = _vnorm(_vcross(tangents[0], ref))
    positions = []
    for i in range(m):
        if i > 0:
            tp, tc = tangents[i - 1], tangents[i]
            dot = max(-1.0, min(1.0, _vdot(tp, tc)))
            if dot < 1.0 - 1e-9:
                ax = _vcross(tp, tc)
                al = _vlen(ax)
                if al > 1e-9:
                    normal = _rodrigues(normal, _vscale(ax, 1.0 / al), dot, math.sqrt(max(0.0, 1.0 - dot * dot)))
            normal = _vnorm(_vsub(normal, _vscale(tc, _vdot(normal, tc))))
        binorm = _vnorm(_vcross(tangents[i], normal))
        p = points[i]
        for j in range(segments):
            ang = math.tau * j / segments
            ca, sa = math.cos(ang), math.sin(ang)
            positions.append([
                p[0] + radius * (ca * normal[0] + sa * binorm[0]),
                p[1] + radius * (ca * normal[1] + sa * binorm[1]),
                p[2] + radius * (ca * normal[2] + sa * binorm[2]),
            ])
    faces = []
    for i in range(m - 1):
        r0, r1 = i * segments, (i + 1) * segments
        for j in range(segments):
            nj = (j + 1) % segments
            a, b, c, d = r0 + j, r1 + j, r1 + nj, r0 + nj
            faces.append([a, c, b])
            faces.append([a, d, c])
    c0 = len(positions)
    positions.append(list(points[0]))
    for j in range(segments):
        faces.append([c0, (j + 1) % segments, j])
    c1 = len(positions)
    positions.append(list(points[-1]))
    lr = (m - 1) * segments
    for j in range(segments):
        faces.append([c1, lr + j, lr + (j + 1) % segments])
    return positions, faces


def _revolve_closed_profile(profile_rz: list[tuple[float, float]], segments: int):
    """Revolve a closed CCW `(r, z)` polygon around the Z axis (all `r > 0`) into a watertight ring solid."""
    n_p = len(profile_rz)
    positions = []
    for i in range(segments):
        ang = math.tau * i / segments
        ca, sa = math.cos(ang), math.sin(ang)
        for r, z in profile_rz:
            positions.append([r * ca, r * sa, z])
    faces = []
    for i in range(segments):
        ni = (i + 1) % segments
        for j in range(n_p):
            nj = (j + 1) % n_p
            a = i * n_p + j
            b = ni * n_p + j
            c = ni * n_p + nj
            d = i * n_p + nj
            # Outward CCW for CCW (r, z) profile rotated around +Z.
            faces.append([a, b, c])
            faces.append([a, c, d])
    return positions, faces


def _build_radial_solid(z_vals: list[float], radial_fn, segments: int):
    """Build a watertight cylinder-like solid with vertices at `r = radial_fn(z, theta)`."""
    n_z = len(z_vals)
    positions = []
    for z in z_vals:
        for j in range(segments):
            theta = math.tau * j / segments
            r = radial_fn(z, theta)
            positions.append([r * math.cos(theta), r * math.sin(theta), z])
    faces = []
    for i in range(n_z - 1):
        r0, r1 = i * segments, (i + 1) * segments
        for j in range(segments):
            nj = (j + 1) % segments
            a, b, c, d = r0 + j, r0 + nj, r1 + nj, r1 + j
            faces.append([a, b, c])
            faces.append([a, c, d])
    c_bot = len(positions)
    positions.append([0.0, 0.0, z_vals[0]])
    for j in range(segments):
        faces.append([c_bot, (j + 1) % segments, j])
    c_top = len(positions)
    positions.append([0.0, 0.0, z_vals[-1]])
    lr = (n_z - 1) * segments
    for j in range(segments):
        faces.append([c_top, lr + j, lr + (j + 1) % segments])
    return positions, faces


# --- 12 new CAD commands ---

@command("shape")
def add_gear(ctx, teeth=24, mod=None, thickness=None, bore=0.0, x=0.0, y=0.0, z=0.0, name=None):
    """Add a parametric involute spur gear (20 deg pressure angle) centered at `(x, y, z)`."""
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")
    mod = ctx.mm(1) if mod is None else _pos(mod, "mod")
    thickness = ctx.mm(5) if thickness is None else _pos(thickness, "thickness")
    teeth = _int_range(teeth, "teeth", 6, 400)
    bore = _num(bore, "bore")
    if bore < 0:
        raise ValueError(f"bore cannot be negative, got {bore!r}")
    outline, root = _gear_outline(teeth, mod)
    wheel = _prism(outline, thickness)
    if bore:
        if not 0 < bore < 1.8 * root:
            raise ValueError(f"bore must be under {1.8 * root:g} for this gear")
        wheel.boolean("cut", "all", _cylinder(bore / 2, thickness))
    _shift(wheel, x, y, z)
    ctx.scene.add_part(wheel, name, "gear")


@command("shape")
def add_enclosure(ctx, pcb_w=None, pcb_h=None, wall=None, height=None, clearance=None, lid=True, name=None):
    """Add a snap-fit style hardware casing (`base` + optional `lid`) from PCB dimensions."""
    pcb_w = ctx.mm(60) if pcb_w is None else _pos(pcb_w, "pcb_w")
    pcb_h = ctx.mm(40) if pcb_h is None else _pos(pcb_h, "pcb_h")
    enclosure(ctx, pcb_w=pcb_w, pcb_h=pcb_h, wall=wall, height=height, clearance=clearance, lid=lid, name=name)


@command("shape")
def add_standoff(ctx, h=None, od=None, hole=None, x=0.0, y=0.0, z=0.0, name=None):
    """Add a PCB mounting standoff post seated at `z`."""
    h = ctx.mm(10) if h is None else _pos(h, "h")
    od = ctx.mm(6) if od is None else _pos(od, "od")
    hole = ctx.mm(2.5) if hole is None else _num(hole, "hole")
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")
    if not 0 <= hole < od:
        raise ValueError(f"hole {hole!r} must be smaller than od {od!r}")
    post = _cylinder(od / 2, h)
    if hole:
        post.boolean("cut", "all", _cylinder(hole / 2, h))
    post.translate(x, y, z + h / 2, "all")
    ctx.scene.add_part(post, name, "standoff")


@command("shape")
def add_vent_grille(ctx, w=None, h=None, slot=None, depth=None, pattern="slots", name=None):
    """Add a slotted or hexagonal cooling vent grille cutter in the XY plane."""
    w = ctx.mm(30) if w is None else _pos(w, "w")
    h = ctx.mm(20) if h is None else _pos(h, "h")
    vent_grille(ctx, w=w, h=h, slot=slot, depth=depth, pattern=pattern, name=name)


@command("shape")
def add_bolt(
    ctx,
    diameter=None,
    length=None,
    head="hex",
    pitch=None,
    threaded=True,
    x=0.0,
    y=0.0,
    z=0.0,
    name=None,
):
    """Add a watertight metric hex or socket-head bolt with genuine helical threads."""
    d = ctx.mm(6) if diameter is None else _pos(diameter, "diameter")
    length = ctx.mm(20) if length is None else _pos(length, "length")
    p = d * 0.17 if pitch is None else _pos(pitch, "pitch")
    if head not in ("hex", "socket"):
        raise ValueError(f"head must be 'hex' or 'socket', got {head!r}")
    if not isinstance(threaded, bool):
        raise ValueError(f"threaded must be a bool, got {threaded!r}")
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")

    r_major = d * 0.5
    thread_depth = min(r_major * 0.22, p * 0.45)
    r_root = r_major - thread_depth

    if threaded:
        n_seg = 24
        n_turns = max(1.0, length / p)
        n_rings = max(12, min(160, int(n_turns * 6) + 2))
        z_vals = [length * i / (n_rings - 1) for i in range(n_rings)]
        chamfer = min(length * 0.08, p * 0.6)
        fade_top = min(length * 0.12, p * 0.8)

        def thread_r(zv: float, theta: float) -> float:
            phase = (zv / p - theta / math.tau) % 1.0
            tooth = 1.0 - 2.0 * abs(phase - 0.5)
            t_amp = thread_depth
            if zv < chamfer:
                tip_t = max(0.0, zv / chamfer)
                return (r_root * 0.72 + (r_root - r_root * 0.72) * tip_t) + t_amp * tooth * tip_t
            if zv > length - fade_top:
                top_t = max(0.0, (length - zv) / fade_top)
                return r_major - (1.0 - tooth) * t_amp * top_t
            return r_root + t_amp * tooth

        pos, faces = _build_radial_solid(z_vals, thread_r, n_seg)
        bolt = Scene()
        bolt.add_mesh("shank", pos, faces)
    else:
        bolt = _cylinder(r_major, length)
        bolt.translate(0.0, 0.0, length * 0.5, "all")

    overlap = min(d * 0.08, length * 0.2)
    if head == "hex":
        head_h = d * 0.65
        head_r = (d * 1.67) / math.sqrt(3.0)
        head_shape = Scene()
        head_shape.add_cylinder(head_r, head_h + overlap, 6)
        head_shape.translate(0.0, 0.0, length + head_h * 0.5 - overlap * 0.5, "all")
        bolt.boolean("union", "all", head_shape)
    else:
        head_h = d * 0.9
        head_r = d * 0.78
        head_shape = Scene()
        head_shape.add_cylinder(head_r, head_h + overlap, 32)
        head_shape.translate(0.0, 0.0, length + head_h * 0.5 - overlap * 0.5, "all")
        sock_r = d * 0.42
        sock_h = head_h * 0.58
        sock = Scene()
        sock.add_cylinder(sock_r, sock_h + d * 0.05, 6)
        sock.translate(0.0, 0.0, length + head_h - sock_h * 0.5 + d * 0.025, "all")
        head_shape.boolean("cut", "all", sock)
        bolt.boolean("union", "all", head_shape)

    _shift(bolt, x, y, z)
    bolt.apply_material("all", "brushed_metal")
    ctx.scene.add_part(bolt, name, "bolt")


@command("modifier")
def add_screw_hole(
    ctx,
    target,
    diameter=None,
    depth=None,
    style="countersunk",
    head_diameter=None,
    head_angle_deg=90.0,
    head_depth=None,
    face="top",
    pos=None,
):
    """Cut a countersunk, counterbored, or through mounting screw hole into `target`."""
    d = ctx.mm(4) if diameter is None else _pos(diameter, "diameter")
    if style not in ("countersunk", "counterbored", "through"):
        raise ValueError(f"style must be 'countersunk', 'counterbored', or 'through', got {style!r}")
    if face not in ("top", "bottom", "left", "right", "front", "back"):
        raise ValueError(f"unknown face {face!r}")
    hd = d * 1.9 if head_diameter is None else _pos(head_diameter, "head_diameter")
    if style != "through" and hd <= d:
        raise ValueError(f"head_diameter ({hd}) must exceed diameter ({d})")
    ha = _num(head_angle_deg, "head_angle_deg")
    if not (20.0 <= ha <= 160.0):
        raise ValueError(f"head_angle_deg must be between 20 and 160, got {head_angle_deg!r}")

    lo, hi = ctx.scene.bounds(target)
    size = [hi[i] - lo[i] for i in range(3)]
    center = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
    face_map = {
        "top": (2, 1), "bottom": (2, -1),
        "right": (0, 1), "left": (0, -1),
        "back": (1, 1), "front": (1, -1),
    }
    ax, sign = face_map[face]
    free = [i for i in range(3) if i != ax]
    anchor = list(center)
    anchor[ax] = hi[ax] if sign > 0 else lo[ax]
    if pos is not None and pos != "center":
        if not isinstance(pos, (list, tuple)) or len(pos) != 2:
            raise ValueError(f"pos must be 'center' or a 2-number offset, got {pos!r}")
        anchor[free[0]] += _num(pos[0], "pos[0]")
        anchor[free[1]] += _num(pos[1], "pos[1]")

    pad = max(size[ax] * 0.05, d * 0.25)
    hole_d = (size[ax] + pad) if depth is None else _pos(depth, "depth")
    # Build cutter in local frame with entry face at z=0 and hole cutting toward -Z.
    cutter = Scene()
    cutter.add_cylinder(d * 0.5, hole_d + pad, 32)
    cutter.translate(0.0, 0.0, -(hole_d - pad) * 0.5, "all")

    if style == "countersunk":
        half_ang = math.radians(ha * 0.5)
        cs_h = ((hd - d) * 0.5) / math.tan(half_ang)
        top_r = hd * 0.5 + pad * math.tan(half_ang)
        cone = Scene()
        cone.add_cone(d * 0.5, cs_h + pad, top_r, 32)
        cone.translate(0.0, 0.0, -cs_h * 0.5 + pad * 0.5, "all")
        cutter.boolean("union", "all", cone)
    elif style == "counterbored":
        cb_h = d * 0.65 if head_depth is None else _pos(head_depth, "head_depth")
        cb = Scene()
        cb.add_cylinder(hd * 0.5, cb_h + pad, 32)
        cb.translate(0.0, 0.0, -cb_h * 0.5 + pad * 0.5, "all")
        cutter.boolean("union", "all", cb)

    # Rotate local +Z outward around entry origin (0, 0, 0) to target face normal.
    for pn in cutter.names("all"):
        cutter.set_part_meta(pn, pivot=[0.0, 0.0, 0.0])
    if face == "bottom":
        cutter.rotate(180.0, 0.0, 0.0, "all")
    elif face == "right":
        cutter.rotate(0.0, 90.0, 0.0, "all")
    elif face == "left":
        cutter.rotate(0.0, -90.0, 0.0, "all")
    elif face == "back":
        cutter.rotate(-90.0, 0.0, 0.0, "all")
    elif face == "front":
        cutter.rotate(90.0, 0.0, 0.0, "all")

    cutter.translate(anchor[0], anchor[1], anchor[2], "all")
    before, after = ctx.scene.boolean("cut", target, cutter)
    return {
        "type": "add_screw_hole",
        "target": target,
        "style": style,
        "diameter": d,
        "face": face,
        "volume_before": float(f"{before:.9g}"),
        "volume_after": float(f"{after:.9g}"),
    }


@command("shape")
def add_spring(
    ctx,
    radius=None,
    wire_radius=None,
    pitch=None,
    turns=6.0,
    segments_per_turn=24,
    radial_segments=10,
    x=0.0,
    y=0.0,
    z=0.0,
    name=None,
):
    """Add a watertight helical coil spring with base at `z`."""
    r = ctx.mm(10) if radius is None else _pos(radius, "radius")
    wr = ctx.mm(1.5) if wire_radius is None else _pos(wire_radius, "wire_radius")
    p = ctx.mm(5) if pitch is None else _pos(pitch, "pitch")
    t = _pos(turns, "turns")
    if t > 50.0:
        raise ValueError(f"turns must be <= 50, got {turns!r}")
    if wr >= r * 0.85:
        raise ValueError(f"wire_radius ({wr}) must be smaller than 0.85 * radius ({r * 0.85:.4g})")
    if wr * 2.0 >= p:
        raise ValueError(f"pitch ({p}) must exceed wire diameter ({wr * 2.0}) to avoid coil overlap")
    spt = _int_range(segments_per_turn, "segments_per_turn", 8, 96)
    rseg = _int_range(radial_segments, "radial_segments", 6, 48)
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")

    total_pts = max(8, int(round(t * spt)))
    pts = []
    for i in range(total_pts + 1):
        u = i / total_pts
        ang = math.tau * t * u
        pts.append((r * math.cos(ang), r * math.sin(ang), p * t * u))

    pos, faces = _build_tube(pts, wr, rseg)
    spring = Scene()
    spring.add_mesh("spring", pos, faces, material="brushed_metal")
    lo, _ = spring.bounds("all")
    spring.translate(x, y, z - lo[2], "all")
    ctx.scene.add_part(spring, name, "spring")


@command("shape")
def add_bearing(
    ctx,
    outer_diameter=None,
    inner_diameter=None,
    width=None,
    balls=8,
    x=0.0,
    y=0.0,
    z=0.0,
    name=None,
):
    """Add a ball bearing assembly with grooved inner/outer races and non-colliding ball array."""
    od = ctx.mm(22) if outer_diameter is None else _pos(outer_diameter, "outer_diameter")
    id_ = ctx.mm(8) if inner_diameter is None else _pos(inner_diameter, "inner_diameter")
    w = ctx.mm(7) if width is None else _pos(width, "width")
    n_balls = _int_range(balls, "balls", 3, 64)
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")
    if id_ >= od * 0.85:
        raise ValueError(f"inner_diameter ({id_}) must be < 0.85 * outer_diameter ({od * 0.85:.4g})")

    r_out = od * 0.5
    r_in = id_ * 0.5
    radial_span = r_out - r_in
    r_pitch = (r_out + r_in) * 0.5
    race_thick = radial_span * 0.28
    r_ball = min((radial_span - 2.0 * race_thick) * 0.44, w * 0.36)
    # Prevent adjacent balls from touching each other along pitch circle.
    max_chord_r = r_pitch * math.sin(math.pi / n_balls) * 0.9
    r_ball = min(r_ball, max_chord_r)
    groove_r = r_ball * 1.12
    hw = w * 0.5

    def outer_profile():
        ri = r_out - race_thick
        pts = [(r_out, -hw), (r_out, hw), (ri, hw)]
        # Semicircular concave groove centered near (r_pitch + groove_r * 0.55)? Keep groove within race wall.
        g_depth = min(race_thick * 0.35, groove_r * 0.45)
        span_z = min(hw * 0.72, groove_r)
        for k in range(1, 8):
            a = math.pi * 0.5 - math.pi * k / 8.0
            pts.append((ri + g_depth * math.cos(a), span_z * math.sin(a)))
        pts.append((ri, -hw))
        return pts

    def inner_profile():
        ro = r_in + race_thick
        g_depth = min(race_thick * 0.35, groove_r * 0.45)
        span_z = min(hw * 0.72, groove_r)
        pts = [(ro, -hw)]
        for k in range(1, 8):
            a = -math.pi * 0.5 + math.pi * k / 8.0
            pts.append((ro - g_depth * math.cos(a), span_z * math.sin(a)))
        pts.extend([(ro, hw), (r_in, hw), (r_in, -hw)])
        return pts

    # Ensure strictly CCW winding in (r, z) plane.
    def signed_area(poly):
        return 0.5 * sum(
            poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
            for i in range(len(poly))
        )

    op = outer_profile()
    if signed_area(op) < 0:
        op.reverse()
    ip = inner_profile()
    if signed_area(ip) < 0:
        ip.reverse()

    o_pos, o_faces = _revolve_closed_profile(op, 48)
    outer = Scene()
    outer.add_mesh("outer_race", o_pos, o_faces, material="brushed_metal")
    outer.translate(x, y, z + hw, "all")

    i_pos, i_faces = _revolve_closed_profile(ip, 48)
    inner = Scene()
    inner.add_mesh("inner_race", i_pos, i_faces, material="brushed_metal")
    inner.translate(x, y, z + hw, "all")

    parts = [outer, inner]
    labels = ["outer_race", "inner_race"]
    for k in range(n_balls):
        ang = math.tau * k / n_balls
        ball = Scene()
        ball.add_sphere(r_ball, 20)
        ball.translate(x + r_pitch * math.cos(ang), y + r_pitch * math.sin(ang), z + hw, "all")
        ball.apply_material("all", "brushed_metal")
        parts.append(ball)
        labels.append(f"ball_{k + 1}")

    ctx.scene.add_group(parts, name, labels, "bearing")


@command("shape")
def add_rib_support(
    ctx,
    width=None,
    height=None,
    thickness=None,
    fillet=0.0,
    x=0.0,
    y=0.0,
    z=0.0,
    angle_deg=0.0,
    name=None,
):
    """Add a triangular structural gusset rib seated at `z` with back face at `x`."""
    w = ctx.mm(20) if width is None else _pos(width, "width")
    h = ctx.mm(20) if height is None else _pos(height, "height")
    t = ctx.mm(4) if thickness is None else _pos(thickness, "thickness")
    f = _num(fillet, "fillet")
    if f < 0.0 or f >= min(w, h) * 0.45:
        raise ValueError(f"fillet must be in [0, {min(w, h) * 0.45:.4g}), got {fillet!r}")
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")
    ang = _num(angle_deg, "angle_deg")

    if f > 0.0:
        # Chamfered nose and top corner keep rib realistic and printable.
        outline = [(0.0, 0.0), (w, 0.0), (w, min(h * 0.15, f)), (min(w * 0.15, f), h), (0.0, h)]
    else:
        outline = [(0.0, 0.0), (w, 0.0), (0.0, h)]

    rib = _prism(outline, t)
    rib.rotate(90.0, 0.0, 0.0, "all")
    if ang != 0.0:
        rib.rotate(0.0, 0.0, ang, "all")
    lo, hi = rib.bounds("all")
    rib.translate(x - lo[0], y - (lo[1] + hi[1]) * 0.5, z - lo[2], "all")
    ctx.scene.add_part(rib, name, "rib_support")


@command("shape")
def add_hinge(
    ctx,
    width=None,
    leaf_length=None,
    thickness=None,
    pin_diameter=None,
    knuckles=3,
    angle_deg=0.0,
    x=0.0,
    y=0.0,
    z=0.0,
    name=None,
):
    """Add a pin-joined mechanical hinge assembly (`leaf_a`, `leaf_b`, `pin`)."""
    w = ctx.mm(40) if width is None else _pos(width, "width")
    ll = ctx.mm(20) if leaf_length is None else _pos(leaf_length, "leaf_length")
    t = ctx.mm(3) if thickness is None else _pos(thickness, "thickness")
    pd = ctx.mm(5) if pin_diameter is None else _pos(pin_diameter, "pin_diameter")
    nk = _int_range(knuckles, "knuckles", 3, 15)
    ang = _num(angle_deg, "angle_deg")
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")

    pin_r = pd * 0.5
    knuckle_r = pin_r + max(t * 0.65, ctx.mm(1.2))
    gap = min(w * 0.02, ctx.mm(0.3))
    knuckle_w = w / nk
    pin_clear = pin_r * 0.08

    # Build leaf_a (extending -X) and leaf_b (extending +X) around pin along Y at (0, *, knuckle_r).
    def build_leaf(side: float, indices: list[int]) -> Scene:
        leaf = _box_at(ll, w, t, side * (knuckle_r + ll * 0.5), 0.0, t * 0.5)
        for idx in indices:
            ky = -w * 0.5 + (idx + 0.5) * knuckle_w
            kw = knuckle_w - gap * (2 if 0 < idx < nk - 1 else 1)
            cyl = Scene()
            cyl.add_cylinder(knuckle_r, kw, 28)
            cyl.rotate(90.0, 0.0, 0.0, "all")
            cyl.translate(0.0, ky, knuckle_r, "all")
            bridge = _box_at(knuckle_r * 1.4, kw, t, side * knuckle_r * 0.7, ky, t * 0.5)
            cyl.boolean("union", "all", bridge)
            bore = Scene()
            bore.add_cylinder(pin_r + pin_clear, kw + gap * 2.0, 28)
            bore.rotate(90.0, 0.0, 0.0, "all")
            bore.translate(0.0, ky, knuckle_r, "all")
            cyl.boolean("cut", "all", bore)
            leaf.boolean("union", "all", cyl)
        return leaf

    idx_a = [i for i in range(nk) if i % 2 == 0]
    idx_b = [i for i in range(nk) if i % 2 == 1]
    leaf_a = build_leaf(-1.0, idx_a)
    leaf_b = build_leaf(1.0, idx_b)

    if ang != 0.0:
        # Rotate leaf_b around the pin line (x=0, z=knuckle_r) parallel to Y.
        leaf_b.translate(0.0, 0.0, -knuckle_r, "all")
        lb_lo, lb_hi = leaf_b.bounds("all")
        cx = (lb_lo[0] + lb_hi[0]) * 0.5
        cz = (lb_lo[2] + lb_hi[2]) * 0.5
        rad = math.radians(-ang)
        nx = cx * math.cos(rad) + cz * math.sin(rad)
        nz = -cx * math.sin(rad) + cz * math.cos(rad)
        leaf_b.rotate(0.0, -ang, 0.0, "all")
        leaf_b.translate(nx - cx, 0.0, nz - cz + knuckle_r, "all")

    pin = Scene()
    pin.add_cylinder(pin_r, w + ctx.mm(2.0), 28)
    pin.rotate(90.0, 0.0, 0.0, "all")
    pin.translate(0.0, 0.0, knuckle_r, "all")

    parts = [leaf_a, leaf_b, pin]
    for p in parts:
        p.apply_material("all", "brushed_metal")
        _shift(p, x, y, z)
    ctx.scene.add_group(parts, name, ["leaf_a", "leaf_b", "pin"], "hinge")


@command("shape")
def add_snap_clip(
    ctx,
    length=None,
    width=None,
    thickness=None,
    hook_depth=None,
    hook_height=None,
    base=True,
    x=0.0,
    y=0.0,
    z=0.0,
    angle_deg=0.0,
    name=None,
):
    """Add a cantilever snap-fit latch clip with catch barb and retention shoulder."""
    ln = ctx.mm(18) if length is None else _pos(length, "length")
    w = ctx.mm(6) if width is None else _pos(width, "width")
    t = ctx.mm(2) if thickness is None else _pos(thickness, "thickness")
    hd = ctx.mm(2.2) if hook_depth is None else _pos(hook_depth, "hook_depth")
    hh = ctx.mm(3.5) if hook_height is None else _pos(hook_height, "hook_height")
    if hh >= ln:
        raise ValueError(f"hook_height ({hh}) must be smaller than length ({ln})")
    if not isinstance(base, bool):
        raise ValueError(f"base must be a bool, got {base!r}")
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")
    ang = _num(angle_deg, "angle_deg")

    t_tip = t * 0.72
    shoulder_z = ln - hh
    barb_peak_z = ln - hh * 0.55
    if base:
        bw = t * 2.5
        bh = min(t * 1.4, ln * 0.25)
        if shoulder_z <= bh:
            raise ValueError(
                f"hook_height ({hh}) leaves no cantilever beam above base height ({bh:.4g})"
            )
        outline = [
            (-t * 0.5, 0.0),
            (bw, 0.0),
            (bw, bh),
            (t, bh),
            (t_tip, shoulder_z),
            (t_tip + hd, shoulder_z),
            (t_tip + hd, barb_peak_z),
            (t_tip, ln),
            (0.0, ln),
            (0.0, bh),
            (-t * 0.5, bh),
        ]
    else:
        outline = [
            (0.0, 0.0),
            (t, 0.0),
            (t_tip, shoulder_z),
            (t_tip + hd, shoulder_z),
            (t_tip + hd, barb_peak_z),
            (t_tip, ln),
            (0.0, ln),
        ]

    clip = _prism(outline, w)
    clip.rotate(90.0, 0.0, 0.0, "all")
    if ang != 0.0:
        clip.rotate(0.0, 0.0, ang, "all")
    lo, hi = clip.bounds("all")
    clip.translate(x - (lo[0] + hi[0]) * 0.5, y - (lo[1] + hi[1]) * 0.5, z - lo[2], "all")
    ctx.scene.add_part(clip, name, "snap_clip")


@command("shape")
def add_knurling(
    ctx,
    radius=None,
    height=None,
    pattern="diamond",
    pitch=None,
    depth=None,
    segments=None,
    x=0.0,
    y=0.0,
    z=0.0,
    name=None,
):
    """Add a watertight cylinder with machined diamond or straight grip knurling relief."""
    r = ctx.mm(12) if radius is None else _pos(radius, "radius")
    h = ctx.mm(20) if height is None else _pos(height, "height")
    if pattern not in ("diamond", "straight"):
        raise ValueError(f"pattern must be 'diamond' or 'straight', got {pattern!r}")
    p = ctx.mm(2.5) if pitch is None else _pos(pitch, "pitch")
    dep = ctx.mm(0.8) if depth is None else _pos(depth, "depth")
    if dep >= r * 0.4:
        raise ValueError(f"depth ({dep}) must be smaller than 0.4 * radius ({r * 0.4:.4g})")
    x, y, z = _num(x, "x"), _num(y, "y"), _num(z, "z")

    circ = math.tau * r
    n_circ = max(8, min(96, int(round(circ / p))))
    n_seg = max(n_circ * 2, 48) if segments is None else _int_range(segments, "segments", 16, 256)
    n_rings = max(12, min(96, int(round(h / (p * 0.45))) + 2)) if pattern == "diamond" else 16
    z_vals = [h * i / (n_rings - 1) for i in range(n_rings)]
    margin = h * 0.08
    r_base = r - dep * 0.5

    def tri(val: float) -> float:
        f = val % 1.0
        return 1.0 - 2.0 * abs(f - 0.5)

    def knurl_r(zv: float, theta: float) -> float:
        # Taper knurl smoothly to plain chamfered bands near top and bottom.
        if zv < margin:
            fade = max(0.0, zv / margin)
        elif zv > h - margin:
            fade = max(0.0, (h - zv) / margin)
        else:
            fade = 1.0
        u = n_circ * (theta / math.tau)
        if pattern == "straight":
            ridge = tri(u)
        else:
            v = zv / p
            ridge = min(tri(u + v), tri(u - v))
        return r_base + dep * ridge * fade

    pos, faces = _build_radial_solid(z_vals, knurl_r, n_seg)
    knob = Scene()
    knob.add_mesh("knurling", pos, faces, material="anodized_dark")
    _shift(knob, x, y, z)
    ctx.scene.add_part(knob, name, "knurling")

