# NullMesh

Headless Z-up CAD, lookdev, motion, and AI-vision engine with a pipe DSL and zero Blender or GUI/windowing dependencies.

## Install & Optional Extras

Requires Python 3.9+, Rust, and (when building from source) git, CMake, and a C++ compiler for Manifold CSG. Core installs require only `pyyaml>=6` (no `numpy` or `pillow`).

```bash
pip install nullmesh                 # Core: Manifold CSG, CPU snapshot, headless wgpu PBR, YAML macros, all lazy packs
pip install "nullmesh[mcp]"          # Adds 6-tool FastMCP stdio server (nullmesh-mcp)
pip install "nullmesh[pathtrace]"    # Adds Mitsuba 3 / Dr.Jit Tier-3 path tracer
pip install "nullmesh[video]"        # Adds bundled FFmpeg fallback via imageio-ffmpeg
pip install "nullmesh[all]"          # Installs mcp + pathtrace + video
```

For local development:

```bash
python -m venv .venv && source .venv/bin/activate
pip install maturin pytest
maturin develop --release
pytest -q
```

## Quick Start

```bash
# CAD enclosure with vent grille, exploded view, 4-view CPU check & STL (always in mm)
nullmesh 'units("mm") | enclosure(60,40,name="case") | cut("case.lid", vent_grille(30,20), face="top") | exploded_view(gap=12) | snapshot("check.png") | export("case.stl")'

# Hero lookdev render (1080p headless Rust wgpu PBR)
nullmesh 'rounded_box(1,1,1,0.1,name="hero") | apply_material("hero","matte_obsidian") | add_studio_light("dramatic_rim") | add_volumetric_fog() | add_ground() | frame_camera("3/4_hero") | render("hero.png", mode="realtime", res=1080)'

# Spatial pre-export assertions & persistent scene history
nullmesh --scene bot --assert watertight=true,min_wall_mm=1.2,no_collisions=true 'box(20,20,20,name="b") | export("bot.glb")'

# Detached 36-frame turntable MP4 & polling
nullmesh --detach 'box(1,1,1) | render_turntable("spin.mp4", frames=36, mode="realtime")'
nullmesh --job-status <job_id>
```

## Architecture & Core Commands

- **Shapes**: `box`, `cylinder`, `sphere`, `cone`, `rounded_box`, `rounded_cylinder`, `group` (take `name=`, centered at origin).
- **Modifiers**: `translate`, `rotate`, `scale`, `cut`, `union`, `intersect`, `shell`, `array`, `mirror`, `apply_material`, `add_emission` (target a part, group prefix, or `"all"`; omit target inside nested shapes).
- **Lookdev & Motion**: `add_studio_light` (`dramatic_rim`, `soft_studio`, `three_point`, `top_spot`), `add_volumetric_fog`, `add_ground`, `frame_camera` (`3/4_hero`, `front`, `side`, `top`, `iso`), `set_focal_length`, `set_easing`, `orbit_camera`, `flythrough_path`, `assemble_parts`, `animate_spin`, `render_turntable`.
- **State & Output**: `units("mm"|"cm"|"m")`, `undo(n)`, `reset()`, `history()`, `snapshot(out, res=512)`, `render(out, mode="snapshot"|"realtime"|"pathtrace", res=1080, samples=None)`, `export(path)` (`.glb` in m Y-up, `.stl` in mm Z-up), `job_status(job_id)`.
- **3-Tier Renderer**:
  1. `snapshot` — Rust CPU 4-view orthographic diagnostic rasterizer (`2*res × 2*res`).
  2. `realtime` — Headless Rust `wgpu` PBR renderer (shadows, rim lights, emissive/bloom, volumetric fog, additive FX, ACES tonemap, `llvmpipe` CPU fallback).
  3. `pathtrace` — Lazy Mitsuba 3 `scalar_rgb` path tracer (`nullmesh[pathtrace]`).
- **YAML Macros & MCP**: `save_macro` / `list_macros` manage strict YAML-only macros under `$NULLMESH_HOME/macros/` (zero arbitrary Python). `nullmesh-mcp` serves 6 compact stdio tools (`eval`, `inspect`, `snapshot`, `export`, `list_macros`, `save_macro`). See `AGENTS.md` for LLM usage examples.

## Lazy Domain Packs (`nullmesh/packs/`)

Loaded on first command use; core commands never import any pack.

| Pack | Commands |
|---|---|
| `cad` | `enclosure`, `standoff`, `gear`, `vent_grille` |
| `mograph` | `exploded_view` |
| `fx` | `add_god_rays`, `add_dust_motes`, `add_rain_particles`, `add_laser_beam`, `add_particle_shell` |
| `arch` | `add_wall`, `cut_window`, `cut_doorway`, `add_staircase`, `add_city_block`, `add_road` |
| `nature` | `add_terrain`, `scatter_on_surface`, `add_puddles`, `add_moss`, `add_rubble` |
| `vision` | `render_depth_map`, `render_normal_map`, `render_id_mask`, `render_clay_pass`, `render_contact_sheet`, `compare_render` |
| `layout` | `snap_to_floor`, `stack_vertical`, `check_collision`, `measure_clearance`, `auto_reframe`, `export_blueprint` |

All FX parts are tagged `PartRole::Fx` so `--assert no_collisions=true` and `min_wall_mm` ignore them. All PNG encoding/decoding, contact sheets, RMSE/PSNR diffing, and orthographic SVG blueprint generation run in Rust (`image` crate).

## Limits

- `shell` is exact for convex flat-sided parts; non-convex parts use Minkowski erosion.
- `--scene` replays step history without a file lock; run commands targeting the same scene sequentially.
- A failed pipeline or assertion rolls back scene state; previously written files remain on disk.
