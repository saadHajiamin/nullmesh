# NullMesh

Headless Z-up CAD, lookdev, physics, rigging, motion, and AI-vision engine with a pipe DSL and a **302-function standard library** across **27 lazy-loaded packs** (**302 total registered commands** = 39 core + 263 pack, preserving full backward compatibility with all 72 baseline, 231 Phase 6, and 300 Phase 7 commands; see [INDEX.md](INDEX.md)). NullMesh is designed to **generate, lay out, validate, animate, and set up the entire scene headlessly** (with zero Blender or GUI/windowing runtime dependencies), then **hand off final production-quality rendering to Blender (Cycles / EEVEE)** via `export_to_blender()`.

> **Note:** NullMesh is vibe coded and open to any new features, packs, improvements, or bug fixes — issues and pull requests are very welcome!

## Workflow: Scene Setup in NullMesh -> Final Render in Blender

- **Author & iterate in NullMesh (fast, headless, zero Blender needed):** Build CAD/procedural geometry, fetch CC0 Poly Haven assets/HDRIs/2K PBR textures (`fetch_polyhaven`), carve organic terrain puddles (`add_puddles(mode="basin"|"mask")`), queue linked asset instancing (`scatter_asset`), and run `--assert` spatial gates; use built-in `snapshot` / `realtime` (`wgpu`) / optional `pathtrace` for rapid agent previews, diagnostics, and AI-vision passes.
- **Final render in Blender (production render quality):** Because Blender (Cycles / EEVEE) wins on final render quality, call `export_to_blender(out_dir="blender_bundle", format="both", run=False)` to package `.glb`/`.usd`, validated `scene.json` (materials, PBR textures, shoreline wetness, puddle masks, external linked-collection asset scatters, lights, world, AgX color management, cameras, keyframes, render passes, shadow catchers, holdouts), and standalone laptop-tuned headless `render.py`, then execute:

```bash
blender --background --python blender_bundle/render.py -- blender_bundle/scene.json
```

(Or pass `run=True` when Blender is installed on `PATH`.)

## Install & Optional Extras

Requires Python 3.9+, Rust, and (when building from source) git, CMake, and a C++ compiler for Manifold CSG. Core installs require only `pyyaml>=6` (no `numpy`, `pillow`, or `opencv`).

```bash
pip install nullmesh                 # Core: Manifold CSG, CPU snapshot, headless wgpu PBR, YAML macros, all 27 lazy packs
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
# Primary workflow: author/set up scene in NullMesh, export handoff bundle for final render in Blender
nullmesh 'add_box(1,1,1,name="hero") | bevel_edges("hero",width=0.06) | mat_carbon_fiber("hero") | add_studio_light("dramatic_rim") | set_render_config(aspect="16:9",res=1080,engine="cycles") | export_to_blender(out_dir="blender_bundle",format="both",run=False)'
blender --background --python blender_bundle/render.py -- blender_bundle/scene.json

# CAD enclosure with hex vent grille, exploded view, 4-view CPU check & STL (always in mm)
nullmesh 'units("mm") | add_enclosure(60,40,name="case") | boolean_cut("case.lid", add_vent_grille(30,20,pattern="hex"), face="top") | exploded_view(gap=12) | snapshot_4view("check.png") | export_stl("case.stl", require_watertight=True)'

# Progressive-disclosure lookup & schema inspection (pure AST, zero eager pack imports)
nullmesh 'search_functions("gear", limit=5) | get_function_schema("bevel_edges")'

# Fast headless preview / lookdev check with AgX color management & post-FX (Rust wgpu PBR)
nullmesh 'add_box(1.2,1.2,1.2,name="hero") | bevel_edges("hero",width=0.08) | mat_carbon_fiber("hero") | add_edge_wear("hero",amount=0.45) | set_color_management(view_transform="AgX",look="high_contrast") | add_sun_sky(time_of_day=16.5) | add_bloom(strength=0.4) | apply_lut("teal_orange") | frame_camera("3/4_hero") | render("hero.png", mode="realtime", res=1080)'

# Spatial pre-export assertions (gates export, compress_glb, export_usd, export_fbx, export_stl, export_obj, export_to_blender)
nullmesh --scene bot --assert watertight=true,min_wall_mm=1.2,no_collisions=true 'add_box(20,20,20,name="b") | compress_glb("bot.glb")'

# Architecture + nature + custom-view blueprint SVG
nullmesh 'add_room_shell(open_front=True,name="room") | add_tree(style="oak",pos=(5,0,0)) | export_blueprint("plan.svg", views=["top","front"])'

# Detached 36-frame turntable MP4 preview & polling
nullmesh --detach 'add_torus(1,0.25,name="ring") | add_hologram("ring") | render_turntable("spin.mp4", frames=36, mode="realtime")'
nullmesh --job-status <job_id>
```

## Architecture & Core Commands (39 Core)

Core commands live in `python/nullmesh/commands.py` (all 39 documented with concise docstrings) and never import any pack:

- **Shapes**: `box`, `cylinder`, `sphere`, `cone`, `rounded_box`, `rounded_cylinder`, `group` (take `name=`, centered at origin).
- **Modifiers**: `translate`, `rotate`, `scale`, `cut`, `union`, `intersect`, `shell`, `array`, `mirror`, `apply_material`, `add_emission` (target a part, group prefix, or `"all"`; omit target inside nested shapes).
- **Lookdev & Motion**: `add_studio_light` (`dramatic_rim`, `soft_studio`, `three_point`, `top_spot`), `add_volumetric_fog`, `add_ground`, `frame_camera` (`3/4_hero`, `front`, `side`, `right`, `left`, `back`, `top`, `iso`), `set_focal_length`, `set_easing` (`linear`, `ease_in`, `ease_out`, `ease_in_out`, `cubic_in_out`, `bounce`, `spring`), `orbit_camera`, `flythrough_path`, `assemble_parts`, `animate_spin`, `render_turntable`.
- **State & Output**: `units("mm"|"cm"|"m")`, `undo(n)`, `reset()`, `history()`, `snapshot(out, res=512)`, `render(out, mode=None, res=None, width=None, height=None, samples=None)` (honors `set_render_config` when omitted), `export(path)` (`.glb` in m Y-up, `.stl` in mm Z-up), `job_status(job_id)`.
- **3-Tier Renderer**:
  1. `snapshot` — Rust CPU 4-view orthographic diagnostic rasterizer (`2*res × 2*res`).
  2. `realtime` — Headless Rust `wgpu` PBR renderer (shadows, texture arrays, triplanar mapping, material slots & blending, procedural shaders, weathering overlays, HDRI/sun-sky/area/spot/gobo/caustics, additive/alpha FX, shadow catchers, holdout masks, Cryptomatte & multi-layer OpenEXR 2.0 passes, DOF, bloom, LUT, backdrops, `AgX`/`ACES`/`Filmic`/`Standard`/`Raw` color management, `llvmpipe` CPU fallback).
  3. `pathtrace` — Lazy Mitsuba 3 `scalar_rgb` path tracer (`nullmesh[pathtrace]`).
- **Progressive Discovery, YAML Macros & MCP**: `search_functions` and `get_function_schema` (in lazy `scene_graph` pack) inspect all 302 commands and docstrings via pure stdlib `ast` with zero eager pack imports. `save_macro` / `list_macros` manage strict YAML-only macros under `$NULLMESH_HOME/macros/` (zero arbitrary Python). `nullmesh-mcp` serves 6 compact stdio tools (`eval`, `inspect`, `snapshot`, `export`, `list_macros`, `save_macro`, `< 1,000` tokens). See `AGENTS.md` (`< 800` tokens) for LLM usage examples and [INDEX.md](INDEX.md) for the full command table.

## 27 Lazy Domain Packs (`nullmesh/packs/`, 263 Pack Commands)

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
| `nature` | 12 | `add_terrain`, `scatter_on_surface`, `scatter_asset`, `add_puddles`, `add_moss`, `add_rubble`, `add_vines`, `add_grass_cracks`, `add_rain_streaks`, `add_snow_cover`, `add_dust_layer`, `add_cracks` |
| `organic` | 10 | `add_tree`, `add_rock`, `add_water_plane`, `add_river_path`, `add_sand_dunes`, `add_crystals`, `add_mushrooms`, `add_coral`, `add_ice_sheet`, `add_starfield` |
| `physics` | 10 | `add_wind_field`, `add_gravity_well`, `sim_liquid_splash`, `sim_soft_body`, `sim_rope_chain`, `sim_shatter_impact`, `sim_buoyancy`, `sim_pile_drop`, `sim_cloth_tear`, `bake_sim_frame` |
| `animation` | 4 | `dolly_zoom`, `animate_float`, `drop_physics`, `cloth_drape` |
| `rigging` | 10 | `add_mannequin`, `auto_rig`, `set_pose`, `look_at`, `add_ik_chain`, `animate_walk`, `animate_breathe`, `add_fur_shell`, `pin_cloth`, `mirror_pose` |
| `mograph` | 11 | `exploded_view`, `add_text_3d`, `add_callout_label`, `add_dimension_line`, `add_grid_floor`, `add_bar_chart_3d`, `add_radar_sweep`, `add_glitch_slice`, `add_kinetic_wave`, `add_bounding_box_hud`, `add_orbit_rings` |
| `pipeline` | 11 | `batch_variants`, `swap_asset`, `randomize_seed`, `bake_lighting`, `compress_glb`, `export_usd`, `export_fbx`, `render_alpha_sticker`, `save_checkpoint`, `diff_scenes`, `load_checkpoint` |
| `curves` | 10 | `add_polyline`, `add_bezier_curve`, `extrude_profile`, `revolve_profile`, `sweep_along_path`, `loft_profiles`, `offset_profile`, `fillet_corners`, `bisect_mesh`, `bridge_edge_loops` |
| `mesh_ops` | 10 | `select_faces`, `select_edges`, `select_by_tag`, `recalculate_normals`, `merge_by_distance`, `fill_holes`, `separate_loose_parts`, `join_meshes`, `apply_transforms`, `set_shading` |
| `assets_uv` | 11 | `import_mesh`, `import_svg`, `apply_image_texture`, `add_decal`, `set_uv_scale`, `triplanar_map`, `bake_normal_map`, `assign_material_slot`, `blend_materials`, `set_vertex_color`, `fetch_polyhaven` |
| `spatial` | 10 | `get_bounds`, `get_volume_area`, `raycast`, `check_floating`, `check_occlusion`, `check_scale_ratio`, `get_camera_coverage`, `get_distance`, `assert_no_overlap`, `get_part_stats` |
| `scene_graph` | 9 | `set_transform`, `move_relative`, `delete_object`, `rename_object`, `set_visibility`, `set_parent`, `duplicate_object`, `search_functions`, `get_function_schema` |
| `timeline` | 10 | `set_timeline`, `add_keyframe`, `add_camera`, `switch_camera`, `track_camera_to`, `animate_visibility`, `animate_morph`, `animate_path_follow`, `loop_animation`, `add_motion_blur` |
| `render_config` | 9 | `set_render_config`, `set_world_environment`, `set_color_management`, `set_shadow_catcher`, `set_holdout_mask`, `add_render_pass`, `export_to_blender`, `export_stl`, `export_obj` |

## Photoreal Cycles Upgrade (`v0.1.1`)

- **CC0 Poly Haven fetcher (`fetch_polyhaven`)**: No-key downloads from Poly Haven's public API cached under `~/.nullmesh/assets/polyhaven/` (or `$NULLMESH_HOME/assets/polyhaven/`), defaulting to `res="2k"` (`"1k"` fast iteration, `"4k"` optional) for laptop shared-RAM safety. Auto-wires HDRIs, PBR texture maps (plus planar XY terrain UVs), and `.blend`/`.gltf` model prototypes.
- **Terrain-carved puddles & urban wet masks (`add_puddles`)**: Supports `mode="basin"` (organic carved terrain depression, rippled `IOR 1.333` water slab, height-driven shoreline wet mud shader), `mode="organic"` (irregular watertight contours with min-spacing filter), and `mode="mask"` (noise-masked wet roughness/coat that preserves road markings).
- **Linked collection instancing (`scatter_asset`)**: Scatters external `.blend`/`.glb`/`.gltf` prototypes via BVH raycasts (with `avoid_water`, `exclude_center`/`exclude_radius`, `min_spacing`, slope alignment) into `scene.json["asset_scatters"]` so Blender uses lightweight `COLLECTION` instances without bloating `.glb`.
- **Upgraded headless Cycles `render.py`**: Fixes vertical brick UV stretching (`SeparateXYZ -> ADD -> CombineXYZ -> Brick`), wires non-HDRI gradient skies + bounded `NullMeshFogDomain` `Volume Scatter` haze/god rays, turns rain streaks thin/translucent (`visible_shadow=False`), and applies laptop-friendly OIDN denoising, adaptive sampling, and bounce limits.
- **Studio & Realism Pass (`v0.2.0`)**:
  - Auto-smooth shading (`EDGE_SPLIT` at 32° for CAD creases) and Cycles `ShaderNodeBevel` micro-edge rounding on machined parts.
  - Procedural Cycles PBR shaders (`anisotropic`/`brushed_metal`, `chrome`, `carbon_fiber`, `wood_grain`, `marble`) plus `grime` (AO crevices), `edge_wear` (`Pointiness`), and `rust` overlays.
  - Native `NullMeshGround` studio floor (`add_ground`), millimeter/macro-calibrated light scaling and camera `clip_start`, and Cycles compositor bloom (`FOG_GLOW`) + vignette.
  - Shoreline ring/annulus and organic clump placement in `scatter_asset` (`ring_center`, `min_radius`, `max_radius`, `clump`, `clump_radius`).

## Phase 7 Highlights & P6-V Fixes

- **300-function standard library**: Adds 69 commands across 7 new lazy packs (`curves`, `mesh_ops`, `assets_uv`, `spatial`, `scene_graph`, `timeline`, `render_config`) plus `pipeline:load_checkpoint` closing the loop on `save_checkpoint`.
- **Zero-Blender handoff (`export_to_blender`)**: Writes `.glb`/`.usd` + validated `scene.json` + standalone headless Blender `render.py`; calls `shutil.which("blender")` only when `run=True` and installed, returning a structured JSON bundle manifest without requiring Blender.
- **Extended pre-export assertion gates**: `--assert` now validates and rolls back before writing `export`, `compress_glb`, `export_usd`, `export_fbx`, `export_stl`, `export_obj`, and `export_to_blender`.
- **Pure-Rust importers & OpenEXR 2.0**: `src/import_io.rs` imports `.stl` (binary/ASCII), `.obj` (+`.mtl`), `.glb` (incl. `KHR_mesh_quantization`), and planar/faceted ISO 10303-21 `.step`/`.stp`; `src/exr.rs` writes uncompressed scanline multi-layer OpenEXR passes (`beauty`, `diffuse`, `glossy`, `mist`, `CryptoObject00`, `normal`, `depth`).
- **Textures, multi-material slots, blending & color management**: `wgpu` shader `texture_2d_array` bindings (`png`/`bmp`/`pnm`/`tga`, zero new crates), triplanar mapping, alpha decals, per-face `material_slots`, single-level `blend_materials`, native `PartVisibility` (`viewport`/`render`/`shadow`/`ray`), `shadow_catcher`/`holdout`, and `AgX`/`ACES`/`Filmic`/`Standard`/`Raw` color management.
- **P6-V audit fixes**: Dedicated `wear_color`/`rust_color`/`dust_color`/`outline_color` shader slots (preserving `secondary_color`), `toon` `bands >= 2.0`, `hologram` `opacity`, `subsurface_radius`, un-clamped procedural shader knobs, symmetric `-32767..=32767` GLB quantization, `transform()` pivot preservation, unit-scaled `arch.py` + doorway hinge clearance, strict `bool`-rejecting seeds, and macro pack-shadowing order independent of load state.

## Limits

- `shell` / `shell_mesh` is exact for convex flat-sided parts; non-convex parts use Minkowski erosion (and `open=` requires a convex target).
- `import_mesh` supports planar/faceted B-rep `.step`/`.stp` files and non-Draco `.glb` files (curved NURBS and `KHR_draco_mesh_compression` return explicit actionable errors).
- `--scene` replays step history without a file lock; run commands targeting the same scene sequentially.
- A failed pipeline or assertion rolls back scene state; previously written files remain on disk.

## Contributing

NullMesh is vibe coded and actively open to any new features, packs, bug fixes, or ideas. Feel free to open an issue or submit a pull request!
