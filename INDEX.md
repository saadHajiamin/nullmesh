# NullMesh Command Index (v0.1.1)

**302 registered commands** = **39 core** (`nullmesh/commands.py`) + **263 lazy pack** across **27 packs** (`nullmesh/packs/*.py`).

> Use progressive disclosure in agent workflows instead of loading full docs:
> - `search_functions("query", limit=10)` — pure AST search across all 302 commands (loads only `scene_graph`).
> - `get_function_schema("command_name")` — returns typed signature, defaults, and docstring.
> - See [AGENTS.md](AGENTS.md) (`< 800` tokens) for concise pipe-DSL rules and 5 working examples.

## Core Commands (39)

`add_emission`, `add_ground`, `add_studio_light`, `add_volumetric_fog`, `animate_spin`, `apply_material`, `array`, `assemble_parts`, `box`, `cone`, `cut`, `cylinder`, `export`, `flythrough_path`, `frame_camera`, `group`, `history`, `intersect`, `job_status`, `list_macros`, `mirror`, `orbit_camera`, `render`, `render_turntable`, `reset`, `rotate`, `rounded_box`, `rounded_cylinder`, `save_macro`, `scale`, `set_easing`, `set_focal_length`, `shell`, `snapshot`, `sphere`, `translate`, `undo`, `union`, `units`

## Lazy Domain Packs (27 Packs, 263 Commands)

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

## Photoreal Blender Cycles Workflow (`v0.1.1`)

- `fetch_polyhaven(asset_id, kind="auto", res="2k", target=None, name=None)` — downloads CC0 HDRIs, PBR textures (`res="1k"|"2k"|"4k"`, default `"2k"`), and `.blend`/`.gltf` models into `$NULLMESH_HOME/assets/polyhaven/` (default `~/.nullmesh/assets/polyhaven/`).
- `add_puddles(target=..., mode="organic"|"basin"|"mask")` — `"basin"` carves an organic terrain depression with rippled `IOR 1.333` water and height-driven shoreline mud wetness; `"mask"` paints noise-masked wet roughness/coat onto flat roads without covering markings.
- `scatter_asset(target=..., asset=..., count=..., avoid_water=True)` — records BVH-scattered transforms for native Blender `COLLECTION` linked instancing so `.glb` stays tiny and RAM stays low.
- `export_to_blender(...)` — writes `scene.glb`, `scene.json` (incl. `pbr_textures`, `shoreline_wetness`, `puddle_masks`, `external_assets`, `asset_scatters`), and laptop-tuned headless Cycles `render.py`.
