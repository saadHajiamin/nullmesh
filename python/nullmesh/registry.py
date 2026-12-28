"""Command registry. A pack is imported only when one of its commands is used."""

from __future__ import annotations

import importlib
from typing import NamedTuple

from ._nullmesh import Scene

METERS = {"mm": 0.001, "cm": 0.01, "m": 1.0}


class NullMeshError(Exception):
    """Actionable error raised by NullMesh commands and render backends."""


class Command(NamedTuple):
    kind: str  # "shape", "modifier" (has a target), "lookdev" or "state"
    fn: object
    takes: str | None  # "shapes" (group), "tools" (booleans) or None


COMMANDS: dict[str, Command] = {}

# Listing pack commands here is what lets a pack stay unimported until needed.
PACKS = {
    "enclosure": "cad",
    "gear": "cad",
    "standoff": "cad",
    "vent_grille": "cad",
    "exploded_view": "mograph",
    # fx (5)
    "add_god_rays": "fx",
    "add_dust_motes": "fx",
    "add_rain_particles": "fx",
    "add_laser_beam": "fx",
    "add_particle_shell": "fx",
    # arch (6)
    "add_wall": "arch",
    "cut_window": "arch",
    "cut_doorway": "arch",
    "add_staircase": "arch",
    "add_city_block": "arch",
    "add_road": "arch",
    # nature (5)
    "add_terrain": "nature",
    "scatter_on_surface": "nature",
    "add_puddles": "nature",
    "add_moss": "nature",
    "add_rubble": "nature",
    # vision (6)
    "render_depth_map": "vision",
    "render_normal_map": "vision",
    "render_id_mask": "vision",
    "render_clay_pass": "vision",
    "render_contact_sheet": "vision",
    "compare_render": "vision",
    # layout (6)
    "snap_to_floor": "layout",
    "stack_vertical": "layout",
    "check_collision": "layout",
    "measure_clearance": "layout",
    "auto_reframe": "layout",
    "export_blueprint": "layout",
}


def command(kind: str, takes: str | None = None):
    def register(fn):
        COMMANDS[fn.__name__] = Command(kind, fn, takes)
        return fn
    return register


def lookup(name: str) -> Command | None:
    if name not in COMMANDS and name in PACKS:
        importlib.import_module(f"{__package__}.packs.{PACKS[name]}")
    return COMMANDS.get(name)


def names() -> list[str]:
    return sorted(set(COMMANDS) | set(PACKS))


class Context:
    """What a command works on: a scene and the unit its numbers are in."""

    def __init__(self, units: str = "m", scene: Scene | None = None, progress_cb=None):
        self.units = units
        self.scene = Scene() if scene is None else scene
        self.motion = {
            "easing": "ease_in_out",
            "camera_track": None,
            "part_tracks": [],
        }
        self.progress_cb = progress_cb

    def mm(self, value: float) -> float:
        """A physical size in millimeters, expressed in scene units."""
        return value * (METERS["mm"] / METERS[self.units])
