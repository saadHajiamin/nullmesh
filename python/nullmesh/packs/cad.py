"""CAD pack: printable parts. Defaults are physical sizes (converted to the scene
unit); numbers you pass are in scene units."""

from __future__ import annotations

import math

from .._nullmesh import Scene
from ..registry import command


def _require_positive(**values):
    for label, value in values.items():
        if not value > 0:
            raise ValueError(f"{label} must be positive, got {value!r}")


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
    if clearance < 0:
        raise ValueError("clearance cannot be negative")

    inner_w, inner_d = pcb_w + 2 * clearance, pcb_h + 2 * clearance
    outer_w, outer_d = inner_w + 2 * wall, inner_d + 2 * wall
    base = _box(outer_w, outer_d, height + wall, (height - wall) / 2)
    base.boolean("cut", "all", _box(inner_w, inner_d, height, height / 2))
    parts, labels = [base], ["base"]

    if lid:
        fit, lip = ctx.mm(0.2), min(ctx.mm(3), height / 2)
        plate = _box(outer_w, outer_d, wall, height + wall / 2)
        lip_w, lip_d = inner_w - 2 * fit, inner_d - 2 * fit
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
    if not 0 <= hole < od:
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
    if not (isinstance(teeth, int) and 6 <= teeth <= 400):
        raise ValueError(f"teeth must be a whole number from 6 to 400, got {teeth!r}")
    _require_positive(mod=mod, thickness=thickness)
    outline, root = _gear_outline(teeth, mod)
    wheel = _prism(outline, thickness)
    if bore:
        if not 0 < bore < 1.8 * root:
            raise ValueError(f"bore must be under {1.8 * root:g} for this gear")
        wheel.boolean("cut", "all", _cylinder(bore / 2, thickness))
    ctx.scene.add_part(wheel, name, "gear")


@command("shape")
def vent_grille(ctx, w, h, slot=None, depth=None, name=None):
    """A row of rounded slots in the XY plane, meant as a cut() tool.

    Slots run along Y, spaced one slot width apart. For a side wall, rotate it.
    """
    slot = ctx.mm(1.5) if slot is None else slot
    depth = ctx.mm(10) if depth is None else depth
    _require_positive(w=w, h=h, slot=slot, depth=depth)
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
