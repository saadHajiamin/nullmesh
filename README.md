# NullMesh

Headless Z-up CAD, lookdev, physics, rigging, motion, and AI-vision engine with a pipe DSL, a **200-function standard library** across **20 lazy-loaded packs** (**231 total registered commands** = 39 core + 192 pack, preserving full backward compatibility with all 72 baseline commands), and zero Blender or GUI/windowing dependencies.

## Install & Optional Extras

Requires Python 3.9+, Rust, and (when building from source) git, CMake, and a C++ compiler for Manifold CSG. Core installs require only `pyyaml>=6` (no `numpy`, `pillow`, or `opencv`).

```bash
pip install nullmesh                 # Core: Manifold CSG, CPU snapshot, headless wgpu PBR, YAML macros, all 20 lazy packs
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
# CAD enclosure with hex vent grille, exploded view, 4-view CPU check & STL (always in mm)
nullmesh 'units("mm") | add_enclosure(60,40,name="case") | boolean_cut("case.lid", add_vent_grille(30,20,pattern="hex"), face="top") | exploded_view(gap=12) | snapshot_4view("check.png") | export("case.stl")'

# Procedural hero lookdev render with post-processing (headless Rust wgpu PBR)
nullmesh 'add_box(1.2,1.2,1.2,name="hero") | bevel_edges("hero",width=0.08) | mat_carbon_fiber("hero") | add_edge_wear("hero",amount=0.45) | add_sun_sky(time_of_day=16.5) | add_bloom(strength=0.4) | apply_lut("teal_orange") | frame_camera("3/4_hero") | render("hero.png", mode="realtime", res=1080)'

# Spatial pre-export assertions (gates export, compress_glb, export_usd, and export_fbx)
nullmesh --scene bot --assert watertight=true,min_wall_mm=1.2,no_collisions=true 'add_box(20,20,20,name="b") | compress_glb("bot.glb")'

# Architecture + nature + custom-view blueprint SVG
nullmesh 'add_room_shell(open_front=True,name="room") | add_tree(style="oak",pos=(5,0,0)) | export_blueprint("plan.svg", views=["top","front"])'

# Detached 36-frame turntable MP4 & polling
nullmesh --detach 'add_torus(1,0.25,name="ring") | add_hologram("ring") | render_turntable("spin.mp4", frames=36, mode="realtime")'
nullmesh --job-status <job_id>
```

## Architecture & Core Commands (39 Core)

Core commands live in `python/nullmesh/commands.py` and never import any pack:

- **Shapes**: `box`, `cylinder`, `sphere`, `cone`, `rounded_box`, `rounded_cylinder`, `group` (take `name=`, centered at origin).
- **Modifiers**: `translate`, `rotate`, `scale`, `cut`, `union`, `intersect`, `shell`, `array`, `mirror`, `apply_material`, `add_emission` (target a part, group prefix, or `"all"`; omit target inside nested shapes).
- **Lookdev & Motion**: `add_studio_light` (`dramatic_rim`, `soft_studio`, `three_point`, `top_spot`), `add_volumetric_fog`, `add_ground`, `frame_camera` (`3/4_hero`, `front`, `side`, `top`, `iso`), `set_focal_length`, `set_easing` (`linear`, `ease_in`, `ease_out`, `ease_in_out`, `spring`), `orbit_camera`, `flythrough_path`, `assemble_parts`, `animate_spin`, `render_turntable`.
- **State & Output**: `units("mm"|"cm"|"m")`, `undo(n)`, `reset()`, `history()`, `snapshot(out, res=512)`, `render(out, mode="snapshot"|"realtime"|"pathtrace", res=1080, samples=None)`, `export(path)` (`.glb` in m Y-up, `.stl` in mm Z-up), `job_status(job_id)`.
- **3-Tier Renderer**:
  1. `snapshot` — Rust CPU 4-view orthographic diagnostic rasterizer (`2*res × 2*res`).
  2. `realtime` — Headless Rust `wgpu` PBR renderer (shadows, procedural materials, SSS/aniso/hologram/toon shaders, weathering overlays, HDRI/sun-sky/area/spot/gobo/caustics, additive/alpha FX, DOF, bloom, LUT, backdrops, ACES tonemap, `llvmpipe` CPU fallback).
  3. `pathtrace` — Lazy Mitsuba 3 `scalar_rgb` path tracer (`nullmesh[pathtrace]`).
- **YAML Macros & MCP**: `save_macro` / `list_macros` manage strict YAML-only macros under `$NULLMESH_HOME/macros/` (zero arbitrary Python). `nullmesh-mcp` serves 6 compact stdio tools (`eval`, `inspect`, `snapshot`, `export`, `list_macros`, `save_macro`, `< 1,000` tokens). See `AGENTS.md` (`< 800` tokens) for LLM usage examples.

## 20 Lazy Domain Packs (`nullmesh/packs/`, 192 Pack Commands)

Each pack is imported **only** when one of its commands is called (zero cross-pack imports; zero `numpy`/`PIL`/`cv2`/`mitsuba` at boot).

| Pack | Count | Commands |
|---|---:|---|
| `primitives` | 5 | `add_box`, `add_cylinder`, `add_sphere`, `add_torus`, `add_plane` |
| `modeling` | 10 | `bevel_edges`, `shell_mesh`, `boolean_cut`, `boolean_union`, `boolean_intersect`, `array_linear`, `array_radial`, `mirror_mesh`, `subdivide_smooth`, `decimate_mesh` |
| `deform` | 10 | `bend_mesh`, `twist_mesh`, `taper_mesh`, `displace_noise`, `fracture_voronoi`, `add_greebles`, `add_wireframe`, `add_pipes`, `add_cables`, `remesh_voxel` |
| `cad` | 16 | `enclosure`, `gear`, `standoff`, `vent_grille`, `add_gear`, `add_enclosure`, `add_standoff`, `add_vent_grille`, `add_bolt`, `add_screw_hole`, `add_spring`, `add_bearing`, `add_rib_support`, `add_hinge`, `add_snap_clip`, `add_knurling` |
| `arch` | 12 | `add_wall`, `cut_window`, `cut_doorway`, `add_staircase`, `add_city_block`, `add_road`, `add_arch`, `add_roof`, `add_column`, `add_balcony`, `add_room_shell`, `add_fence` |
| `layout` | 14 | `snap_to_floor`, `stack_vertical`, `check_collision`, `measure_clearance`, `auto_reframe`, `export_blueprint`, `align_objects`, `distribute_evenly`, `wrap_on_curve`, `place_on_surface`, `center_pivot`, `match_scale`, `group_objects`, `instance_clone` |
| `shaders` | 8 | `add_glass`, `add_subsurface`, `add_anisotropic`, `add_hologram`, `add_toon_shader`, `add_edge_wear`, `add_grime`, `add_rust` |
| `materials` | 10 | `mat_carbon_fiber`, `mat_wood_grain`, `mat_concrete`, `mat_marble`, `mat_brick_wall`, `mat_iridescent`, `mat_chrome`, `mat_fabric_weave`, `mat_wet_asphalt`, `mat_circuit_board` |
| `lighting` | 9 | `add_sun_sky`, `add_hdri`, `add_area_light`, `add_spot_light`, `add_neon_sign`, `add_gobo_light`, `add_caustics`, `add_rim_highlight`, `set_exposure` |
| `fx` | 9 | `add_god_rays`, `add_dust_motes`, `add_rain_particles`, `add_laser_beam`, `add_particle_shell`, `add_clouds`, `add_smoke_plume`, `add_fire`, `add_sparks` |
| `camera_post` | 8 | `set_dof`, `add_camera_shake`, `add_bloom`, `add_vignette`, `add_chromatic_aberration`, `add_film_grain`, `apply_lut`, `set_backdrop` |
| `diagnostics` | 7 | `snapshot_4view`, `check_watertight`, `assert_bounds`, `auto_uv_unwrap`, `bake_ao`, `auto_lod`, `cull_frustum` |
| `vision` | 8 | `render_depth_map`, `render_normal_map`, `render_id_mask`, `render_clay_pass`, `render_contact_sheet`, `compare_render`, `render_wireframe_pass`, `dump_scene_graph` |
| `nature` | 11 | `add_terrain`, `scatter_on_surface`, `add_puddles`, `add_moss`, `add_rubble`, `add_vines`, `add_grass_cracks`, `add_rain_streaks`, `add_snow_cover`, `add_dust_layer`, `add_cracks` |
| `organic` | 10 | `add_tree`, `add_rock`, `add_water_plane`, `add_river_path`, `add_sand_dunes`, `add_crystals`, `add_mushrooms`, `add_coral`, `add_ice_sheet`, `add_starfield` |
| `physics` | 10 | `add_wind_field`, `add_gravity_well`, `sim_liquid_splash`, `sim_soft_body`, `sim_rope_chain`, `sim_shatter_impact`, `sim_buoyancy`, `sim_pile_drop`, `sim_cloth_tear`, `bake_sim_frame` |
| `animation` | 4 | `dolly_zoom`, `animate_float`, `drop_physics`, `cloth_drape` |
| `rigging` | 10 | `add_mannequin`, `auto_rig`, `set_pose`, `look_at`, `add_ik_chain`, `animate_walk`, `animate_breathe`, `add_fur_shell`, `pin_cloth`, `mirror_pose` |
| `mograph` | 11 | `exploded_view`, `add_text_3d`, `add_callout_label`, `add_dimension_line`, `add_grid_floor`, `add_bar_chart_3d`, `add_radar_sweep`, `add_glitch_slice`, `add_kinetic_wave`, `add_bounding_box_hud`, `add_orbit_rings` |
| `pipeline` | 10 | `batch_variants`, `swap_asset`, `randomize_seed`, `bake_lighting`, `compress_glb`, `export_usd`, `export_fbx`, `render_alpha_sticker`, `save_checkpoint`, `diff_scenes` |

## Phase 6 Highlights & Fixes

- **Pre-export assertion gates**: `--assert` now validates and rolls back before writing `export`, `compress_glb`, `export_usd`, and `export_fbx`.
- **Blueprint views forwarding**: `export_blueprint(out, views=...)` validates and forwards custom views (`front`, `back`, `left`, `right`, `top`, `bottom`, `iso`) to the Rust SVG generator.
- **Detached job queue robustness**: `jobs.py` persists `worker.pid` on submission and applies stale-PID detection to both `queued` (with startup grace period) and `running` jobs.
- **FX collision exclusion**: All FX parts are tagged `PartRole::Fx` and skipped by `Scene::analyze()`, `--assert no_collisions=true`, and `min_wall_mm`.
- **Rust-native I/O & Vision**: PNG encoding/decoding, 8/16-bit depth maps, world/camera/tangent normal maps, wireframe overlays, alpha stickers, contact sheets, RMSE/PSNR diffing, SVG blueprints, quantized GLB (`KHR_mesh_quantization`), OpenUSD (`.usda`), and FBX 7.4 ASCII run natively in Rust.

## Limits

- `shell` / `shell_mesh` is exact for convex flat-sided parts; non-convex parts use Minkowski erosion (and `open=` requires a convex target).
- `--scene` replays step history without a file lock; run commands targeting the same scene sequentially.
- A failed pipeline or assertion rolls back scene state; previously written files remain on disk.
