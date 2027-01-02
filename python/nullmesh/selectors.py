"""Semantic selectors. They resolve against bounding boxes, so they stay well
defined after booleans and rotations."""

from __future__ import annotations

import math

FACES = {  # name -> (axis, direction)
    "top": (2, 1), "bottom": (2, -1),
    "right": (0, 1), "left": (0, -1),
    "back": (1, 1), "front": (1, -1),
}
AXES = {"x": 0, "y": 1, "z": 2}


def face_info(face) -> tuple[int, int]:
    if not isinstance(face, str) or face not in FACES:
        raise ValueError(f"unknown face {face!r}; use one of: {', '.join(FACES)}")
    return FACES[face]


def direction(face) -> list[float]:
    axis, sign = face_info(face)
    return [float(sign) if i == axis else 0.0 for i in range(3)]


def axis_index(axis) -> int:
    if not isinstance(axis, str) or axis not in AXES:
        raise ValueError(f'axis must be "x", "y" or "z", got {axis!r}')
    return AXES[axis]


def place(face, pos, target, tool, sits_on: bool):
    """(offset that moves the tool, anchor it was aimed at), or (None, None).

    With `face`, the tool sits on that face (`sits_on`) or sinks flush into it.
    `pos` is "center" or an offset from the center: two numbers along the face,
    or three without a face. `target` and `tool` are (min, max) bounds.
    """
    if face is None and pos is None:
        return None, None
    lo, hi = target
    anchor = [(a + b) / 2 for a, b in zip(lo, hi)]
    axis = sign = None
    if face is not None:
        axis, sign = face_info(face)
        anchor[axis] = hi[axis] if sign > 0 else lo[axis]

    free = [i for i in range(3) if i != axis]
    if pos not in (None, "center"):
        if not (
            isinstance(pos, (list, tuple))
            and len(pos) == len(free)
            and all(
                not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
                for v in pos
            )
        ):
            raise ValueError(
                f'pos must be "center" or an offset [{", ".join("xyz"[i] for i in free)}], '
                f"got {pos!r}")
        for i, value in zip(free, pos):
            anchor[i] += float(value)

    tool_lo, tool_hi = tool
    goal = list(anchor)
    if axis is not None:
        half = (tool_hi[axis] - tool_lo[axis]) / 2
        goal[axis] += sign * half if sits_on else -sign * half
    offset = [g - (a + b) / 2 for g, a, b in zip(goal, tool_lo, tool_hi)]
    return offset, [round(v, 6) for v in anchor]
