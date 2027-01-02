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
    # primitives (5)
    "add_box": "primitives",
    "add_cylinder": "primitives",
    "add_sphere": "primitives",
    "add_torus": "primitives",
    "add_plane": "primitives",
    # modeling (10)
    "bevel_edges": "modeling",
    "shell_mesh": "modeling",
    "boolean_cut": "modeling",
    "boolean_union": "modeling",
    "boolean_intersect": "modeling",
    "array_linear": "modeling",
    "array_radial": "modeling",
    "mirror_mesh": "modeling",
    "subdivide_smooth": "modeling",
    "decimate_mesh": "modeling",
    # deform (10)
    "bend_mesh": "deform",
    "twist_mesh": "deform",
    "taper_mesh": "deform",
    "displace_noise": "deform",
    "fracture_voronoi": "deform",
    "add_greebles": "deform",
    "add_wireframe": "deform",
    "add_pipes": "deform",
    "add_cables": "deform",
    "remesh_voxel": "deform",
    # cad (16)
    "enclosure": "cad",
    "gear": "cad",
    "standoff": "cad",
    "vent_grille": "cad",
    "add_gear": "cad",
    "add_enclosure": "cad",
    "add_standoff": "cad",
    "add_vent_grille": "cad",
    "add_bolt": "cad",
    "add_screw_hole": "cad",
    "add_spring": "cad",
    "add_bearing": "cad",
    "add_rib_support": "cad",
    "add_hinge": "cad",
    "add_snap_clip": "cad",
    "add_knurling": "cad",
    # arch (12)
    "add_wall": "arch",
    "cut_window": "arch",
    "cut_doorway": "arch",
    "add_staircase": "arch",
    "add_city_block": "arch",
    "add_road": "arch",
    "add_arch": "arch",
    "add_roof": "arch",
    "add_column": "arch",
    "add_balcony": "arch",
    "add_room_shell": "arch",
    "add_fence": "arch",
    # layout (14)
    "snap_to_floor": "layout",
    "stack_vertical": "layout",
    "check_collision": "layout",
    "measure_clearance": "layout",
    "auto_reframe": "layout",
    "export_blueprint": "layout",
    "align_objects": "layout",
    "distribute_evenly": "layout",
    "wrap_on_curve": "layout",
    "place_on_surface": "layout",
    "center_pivot": "layout",
    "match_scale": "layout",
    "group_objects": "layout",
    "instance_clone": "layout",
    # shaders (8)
    "add_glass": "shaders",
    "add_subsurface": "shaders",
    "add_anisotropic": "shaders",
    "add_hologram": "shaders",
    "add_toon_shader": "shaders",
    "add_edge_wear": "shaders",
    "add_grime": "shaders",
    "add_rust": "shaders",
    # materials (10)
    "mat_carbon_fiber": "materials",
    "mat_wood_grain": "materials",
    "mat_concrete": "materials",
    "mat_marble": "materials",
    "mat_brick_wall": "materials",
    "mat_iridescent": "materials",
    "mat_chrome": "materials",
    "mat_fabric_weave": "materials",
    "mat_wet_asphalt": "materials",
    "mat_circuit_board": "materials",
    # lighting (9)
    "add_sun_sky": "lighting",
    "add_hdri": "lighting",
    "add_area_light": "lighting",
    "add_spot_light": "lighting",
    "add_neon_sign": "lighting",
    "add_gobo_light": "lighting",
    "add_caustics": "lighting",
    "add_rim_highlight": "lighting",
    "set_exposure": "lighting",
    # fx (9)
    "add_god_rays": "fx",
    "add_dust_motes": "fx",
    "add_rain_particles": "fx",
    "add_laser_beam": "fx",
    "add_particle_shell": "fx",
    "add_clouds": "fx",
    "add_smoke_plume": "fx",
    "add_fire": "fx",
    "add_sparks": "fx",
    # camera_post (8)
    "set_dof": "camera_post",
    "add_camera_shake": "camera_post",
    "add_bloom": "camera_post",
    "add_vignette": "camera_post",
    "add_chromatic_aberration": "camera_post",
    "add_film_grain": "camera_post",
    "apply_lut": "camera_post",
    "set_backdrop": "camera_post",
    # diagnostics (7)
    "snapshot_4view": "diagnostics",
    "check_watertight": "diagnostics",
    "assert_bounds": "diagnostics",
    "auto_uv_unwrap": "diagnostics",
    "bake_ao": "diagnostics",
    "auto_lod": "diagnostics",
    "cull_frustum": "diagnostics",
    # vision (8)
    "render_depth_map": "vision",
    "render_normal_map": "vision",
    "render_id_mask": "vision",
    "render_clay_pass": "vision",
    "render_contact_sheet": "vision",
    "compare_render": "vision",
    "render_wireframe_pass": "vision",
    "dump_scene_graph": "vision",
    # nature (12)
    "add_terrain": "nature",
    "scatter_on_surface": "nature",
    "scatter_asset": "nature",
    "add_puddles": "nature",
    "add_moss": "nature",
    "add_rubble": "nature",
    "add_vines": "nature",
    "add_grass_cracks": "nature",
    "add_rain_streaks": "nature",
    "add_snow_cover": "nature",
    "add_dust_layer": "nature",
    "add_cracks": "nature",
    # organic (10)
    "add_tree": "organic",
    "add_rock": "organic",
    "add_water_plane": "organic",
    "add_river_path": "organic",
    "add_sand_dunes": "organic",
    "add_crystals": "organic",
    "add_mushrooms": "organic",
    "add_coral": "organic",
    "add_ice_sheet": "organic",
    "add_starfield": "organic",
    # physics (10)
    "add_wind_field": "physics",
    "add_gravity_well": "physics",
    "sim_liquid_splash": "physics",
    "sim_soft_body": "physics",
    "sim_rope_chain": "physics",
    "sim_shatter_impact": "physics",
    "sim_buoyancy": "physics",
    "sim_pile_drop": "physics",
    "sim_cloth_tear": "physics",
    "bake_sim_frame": "physics",
    # animation (4)
    "dolly_zoom": "animation",
    "animate_float": "animation",
    "drop_physics": "animation",
    "cloth_drape": "animation",
    # rigging (10)
    "add_mannequin": "rigging",
    "auto_rig": "rigging",
    "set_pose": "rigging",
    "look_at": "rigging",
    "add_ik_chain": "rigging",
    "animate_walk": "rigging",
    "animate_breathe": "rigging",
    "add_fur_shell": "rigging",
    "pin_cloth": "rigging",
    "mirror_pose": "rigging",
    # mograph (11)
    "exploded_view": "mograph",
    "add_text_3d": "mograph",
    "add_callout_label": "mograph",
    "add_dimension_line": "mograph",
    "add_grid_floor": "mograph",
    "add_bar_chart_3d": "mograph",
    "add_radar_sweep": "mograph",
    "add_glitch_slice": "mograph",
    "add_kinetic_wave": "mograph",
    "add_bounding_box_hud": "mograph",
    "add_orbit_rings": "mograph",
    # pipeline (11)
    "batch_variants": "pipeline",
    "swap_asset": "pipeline",
    "randomize_seed": "pipeline",
    "bake_lighting": "pipeline",
    "compress_glb": "pipeline",
    "export_usd": "pipeline",
    "export_fbx": "pipeline",
    "render_alpha_sticker": "pipeline",
    "save_checkpoint": "pipeline",
    "diff_scenes": "pipeline",
    "load_checkpoint": "pipeline",
    # curves (10)
    "add_polyline": "curves",
    "add_bezier_curve": "curves",
    "extrude_profile": "curves",
    "revolve_profile": "curves",
    "sweep_along_path": "curves",
    "loft_profiles": "curves",
    "offset_profile": "curves",
    "fillet_corners": "curves",
    "bisect_mesh": "curves",
    "bridge_edge_loops": "curves",
    # mesh_ops (10)
    "select_faces": "mesh_ops",
    "select_edges": "mesh_ops",
    "select_by_tag": "mesh_ops",
    "recalculate_normals": "mesh_ops",
    "merge_by_distance": "mesh_ops",
    "fill_holes": "mesh_ops",
    "separate_loose_parts": "mesh_ops",
    "join_meshes": "mesh_ops",
    "apply_transforms": "mesh_ops",
    "set_shading": "mesh_ops",
    # assets_uv (11)
    "import_mesh": "assets_uv",
    "import_svg": "assets_uv",
    "apply_image_texture": "assets_uv",
    "add_decal": "assets_uv",
    "set_uv_scale": "assets_uv",
    "triplanar_map": "assets_uv",
    "bake_normal_map": "assets_uv",
    "assign_material_slot": "assets_uv",
    "blend_materials": "assets_uv",
    "set_vertex_color": "assets_uv",
    "fetch_polyhaven": "assets_uv",
    # spatial (10)
    "get_bounds": "spatial",
    "get_volume_area": "spatial",
    "raycast": "spatial",
    "check_floating": "spatial",
    "check_occlusion": "spatial",
    "check_scale_ratio": "spatial",
    "get_camera_coverage": "spatial",
    "get_distance": "spatial",
    "assert_no_overlap": "spatial",
    "get_part_stats": "spatial",
    # scene_graph (9)
    "set_transform": "scene_graph",
    "move_relative": "scene_graph",
    "delete_object": "scene_graph",
    "rename_object": "scene_graph",
    "set_visibility": "scene_graph",
    "set_parent": "scene_graph",
    "duplicate_object": "scene_graph",
    "search_functions": "scene_graph",
    "get_function_schema": "scene_graph",
    # timeline (10)
    "set_timeline": "timeline",
    "add_keyframe": "timeline",
    "add_camera": "timeline",
    "switch_camera": "timeline",
    "track_camera_to": "timeline",
    "animate_visibility": "timeline",
    "animate_morph": "timeline",
    "animate_path_follow": "timeline",
    "loop_animation": "timeline",
    "add_motion_blur": "timeline",
    # render_config (9)
    "set_render_config": "render_config",
    "set_world_environment": "render_config",
    "set_color_management": "render_config",
    "set_shadow_catcher": "render_config",
    "set_holdout_mask": "render_config",
    "add_render_pass": "render_config",
    "export_to_blender": "render_config",
    "export_stl": "render_config",
    "export_obj": "render_config",
}


def command(kind: str, takes: str | None = None):
    def register(fn):
        if fn.__name__ in COMMANDS and COMMANDS[fn.__name__].fn is not fn:
            raise NullMeshError(f"duplicate command registration: '{fn.__name__}'")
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
        if units not in METERS:
            raise NullMeshError(f"unknown units '{units}'; use {', '.join(METERS)}")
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
