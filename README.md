# NullMesh (Phase 2A)

## Build and test
Needs Python 3.9+, Rust (tested with rustc 1.91), and for the Manifold kernel:
git, CMake and a C++ compiler. The first build downloads Manifold's sources from
GitHub and takes a few minutes. Tested on Linux only.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install maturin pytest
maturin develop --release
pytest -q
nullmesh 'units("mm") | enclosure(60,40,name="case") | cut("case.lid", vent_grille(30,20), face="top") | exploded_view(gap=12) | snapshot("check.png") | export("case.stl")'
```

`--scene NAME` keeps the steps in `~/.nullmesh/scenes/NAME.json` (or under
`NULLMESH_HOME`) and replays them on each call. Run calls on one scene one at a
time: there is no file lock.

## Shapes
`box(w,d,h)`, `cylinder(r,h)`, `sphere(r)`, `cone(r,h,top=0)`,
`rounded_box(w,d,h,r)`, `rounded_cylinder(r,h,fillet)`, `group(shape, ...)`.
All take `name=` and are centered on the origin.

## Modifiers
The first argument is a part name, group name or `"all"`. Inside a shape
argument, leave it out: `box(1,1,1) | translate(z=2)`.

| Command | Notes |
|---|---|
| `translate`, `rotate`, `scale` `(target, x, y, z)` | rotate and scale about the bbox center |
| `cut(target, tool, face=None, pos=None)` | `tool`: a shape, or a part name (used up) |
| `union(target, *tools, face=None, pos=None)` | merges into one part; no tools merges a group |
| `intersect(target, tool, face=None, pos=None)` | |
| `shell(target, t, open=None)` | `open="top"` or `["top","bottom"]` |
| `array(target, x=1, y=1, z=1, gap=0)` | counts; `gap` is between bounding boxes |
| `mirror(target, axis="x", at=0, keep=True)` | plane at `axis = at` |

State: `units("mm"|"cm"|"m")`, `undo(n)`, `reset()`, `history()`.
Output: `snapshot(out, res=512)`, `export(path)` (`.glb` or `.stl`).

## Selectors
`face` is `top`, `bottom`, `left`, `right`, `front` (-Y) or `back`, taken from
the target's **bounding box**. With `union` the tool sits on that face; with
`cut` and `intersect` it sinks flush into it. `pos` is `"center"` or an offset
from the center: two numbers along the face, three without a face.

## Packs (loaded on first use)
| Pack | Command | Notes |
|---|---|---|
| cad | `enclosure(pcb_w, pcb_h, wall, height, clearance, lid=True)` | parts `.base`, `.lid`; inside floor at z=0 |
| cad | `standoff(h, od, hole)` | base at z=0 |
| cad | `gear(teeth=24, mod, thickness, bore)` | involute, no undercut |
| cad | `vent_grille(w, h, slot, depth)` | a `cut()` tool in the XY plane |
| mograph | `exploded_view(target="all", gap, axis="z")` | |

Pack defaults are physical sizes (2 mm wall, 1 mm module...) converted to the
scene unit. Numbers you pass are in scene units.

To add a pack: write `python/nullmesh/packs/<pack>.py` using `@command`, and list
its command names in `registry.PACKS`.

## Limits
- `shell` is exact for flat-sided convex parts. Non-convex parts take seconds
  (about 5 s for a gear), stay closed, and can have slightly thin slanted walls.
- A saved scene replays every step, so a slow step costs time on every call.
- A failed pipeline does not change the scene. Files already exported stay on disk.

## Not built yet
OBJ/SVG, import, bevel of chosen edges, scatter, materials, lights, fog, pretty
renderers, macros, MCP server, `--assert`, `--detach`.
