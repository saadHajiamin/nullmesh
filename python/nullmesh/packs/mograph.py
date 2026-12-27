"""Motion-graphics pack: presentation layouts."""

from __future__ import annotations

from ..registry import command
from ..selectors import axis_index


@command("modifier")
def exploded_view(ctx, target="all", gap=None, axis="z"):
    """Spread parts along an axis with at least `gap` between them, keeping order.

    Parts centered at the same height move together.
    """
    gap = ctx.mm(10) if gap is None else gap
    if not gap >= 0:
        raise ValueError(f"gap cannot be negative, got {gap!r}")
    k = axis_index(axis)
    spans = []
    for part in ctx.scene.names(target):
        lo, hi = ctx.scene.bounds(part)
        spans.append((part, lo[k], hi[k]))
    spans.sort(key=lambda span: span[1] + span[2])

    levels = []  # (center, spans that share it)
    for span in spans:
        center = (span[1] + span[2]) / 2
        if levels and center - levels[-1][0] <= ctx.mm(0.01):
            levels[-1][1].append(span)
        else:
            levels.append((center, [span]))

    top = None
    for _, members in levels:
        low = min(m[1] for m in members)
        high = max(m[2] for m in members)
        shift = 0.0 if top is None else max(0.0, top + gap - low)
        for part, _, _ in members:
            offset = [shift if i == k else 0.0 for i in range(3)]
            ctx.scene.translate(*offset, part)
        top = high + shift
