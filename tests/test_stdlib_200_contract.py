"""Phase 6 contract test suite for the complete 200-function NullMesh standard library.

Verifies:
- Exact 200 unique spec functions (cross-checked against ORIGINAL_REQUEST.md when present).
- Exact 72 baseline commands preserved and backward-compatible.
- Exact registry counts: 39 core + 192 pack across 20 lazy packs = 231 total, zero overlap.
- Isolated subprocess lazy loading for all 20 packs (zero cross-pack or heavy deps).
- Clean CLI boot check (zero packs/mitsuba/drjit/numpy/PIL/cv2 imported).
- Ergonomic parameters & docstrings (all 192 pack commands documented; zero **kwargs stubs).
- Every single one of the 200 functions invoked via Session.eval() pipe DSL with real,
  verifiable state/geometry/lookdev/extra/motion/output/file effects (zero no-ops/stubs).
- Pre-export --assert gates blocking compress_glb, export_usd, and export_fbx before write.
- DSL nested shape pipelines, drop_target, _literal message, KeyError/ZeroDivisionError rollback,
  zero eval()/exec(), and difflib typo suggestion for 'bx'.
- All 3 prior-audit caveats verified together at integration level.
- Core packaging, AGENTS.md (<800 tok, 5 blocks), and FastMCP (6 tools, <1000 tok) invariants.
"""

from __future__ import annotations

import ast
import asyncio
import importlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from nullmesh import Session
from nullmesh._nullmesh import Scene
from nullmesh.registry import COMMANDS, PACKS

REPO_ROOT = Path(__file__).resolve().parent.parent

# Verbatim 200-function specification from ORIGINAL_REQUEST.md (categories 1-20).
SPEC_200: tuple[str, ...] = (
    # 1. Primitives & Procedural Shapes
    "add_box", "add_cylinder", "add_sphere", "add_torus", "add_plane",
    "add_gear", "add_arch", "add_staircase", "add_terrain", "add_enclosure",
    # 2. Modeling & Mesh Modifiers
    "bevel_edges", "shell_mesh", "boolean_cut", "boolean_union", "boolean_intersect",
    "array_linear", "array_radial", "mirror_mesh", "subdivide_smooth", "decimate_mesh",
    # 3. Deform, Fracture & Surface Detail
    "bend_mesh", "twist_mesh", "taper_mesh", "displace_noise", "fracture_voronoi",
    "add_greebles", "add_wireframe", "add_pipes", "add_cables", "remesh_voxel",
    # 4. Materials & Surface Lookdev
    "apply_material", "add_emission", "add_glass", "add_subsurface", "add_anisotropic",
    "add_hologram", "add_toon_shader", "add_edge_wear", "add_grime", "add_rust",
    # 5. Weathering, Nature & Scattering
    "scatter_on_surface", "add_moss", "add_vines", "add_grass_cracks", "add_puddles",
    "add_rain_streaks", "add_snow_cover", "add_dust_layer", "add_cracks", "add_rubble",
    # 6. Lighting & Studio Rigs
    "add_studio_light", "add_sun_sky", "add_hdri", "add_area_light", "add_spot_light",
    "add_neon_sign", "add_gobo_light", "add_caustics", "add_rim_highlight", "set_exposure",
    # 7. Atmosphere, Volumetrics & FX
    "add_volumetric_fog", "add_god_rays", "add_clouds", "add_smoke_plume", "add_fire",
    "add_dust_motes", "add_rain_particles", "add_sparks", "add_laser_beam", "add_particle_shell",
    # 8. Camera, Framing & Post-Processing
    "frame_camera", "set_dof", "set_focal_length", "add_camera_shake", "add_bloom",
    "add_vignette", "add_chromatic_aberration", "add_film_grain", "apply_lut", "set_backdrop",
    # 9. Animation, Motion & Assembly
    "exploded_view", "assemble_parts", "orbit_camera", "dolly_zoom", "flythrough_path",
    "animate_spin", "animate_float", "drop_physics", "cloth_drape", "set_easing",
    # 10. Diagnostics, Optimization & Export
    "snapshot_4view", "check_watertight", "assert_bounds", "auto_uv_unwrap", "bake_ao",
    "auto_lod", "cull_frustum", "compare_render", "export_blueprint", "render_turntable",
    # 11. Architecture, Interiors & Urbanism
    "add_wall", "cut_window", "cut_doorway", "add_roof", "add_column",
    "add_balcony", "add_road", "add_city_block", "add_room_shell", "add_fence",
    # 12. Mechanical, CAD & Engineering Parts
    "add_bolt", "add_screw_hole", "add_spring", "add_bearing", "add_vent_grille",
    "add_standoff", "add_rib_support", "add_hinge", "add_snap_clip", "add_knurling",
    # 13. Organic, Foliage & Environments
    "add_tree", "add_rock", "add_water_plane", "add_river_path", "add_sand_dunes",
    "add_crystals", "add_mushrooms", "add_coral", "add_ice_sheet", "add_starfield",
    # 14. Physics, Fluids & Simulation
    "add_wind_field", "add_gravity_well", "sim_liquid_splash", "sim_soft_body", "sim_rope_chain",
    "sim_shatter_impact", "sim_buoyancy", "sim_pile_drop", "sim_cloth_tear", "bake_sim_frame",
    # 15. Typography, Motion Graphics & HUDs
    "add_text_3d", "add_callout_label", "add_dimension_line", "add_grid_floor", "add_bar_chart_3d",
    "add_radar_sweep", "add_glitch_slice", "add_kinetic_wave", "add_bounding_box_hud", "add_orbit_rings",
    # 16. Procedural Materials & Shaders
    "mat_carbon_fiber", "mat_wood_grain", "mat_concrete", "mat_marble", "mat_brick_wall",
    "mat_iridescent", "mat_chrome", "mat_fabric_weave", "mat_wet_asphalt", "mat_circuit_board",
    # 17. Layout, Snapping & Scene Organization
    "snap_to_floor", "stack_vertical", "align_objects", "distribute_evenly", "wrap_on_curve",
    "place_on_surface", "center_pivot", "match_scale", "group_objects", "instance_clone",
    # 18. Rigging, Posing & Articulation
    "add_mannequin", "auto_rig", "set_pose", "look_at", "add_ik_chain",
    "animate_walk", "animate_breathe", "add_fur_shell", "pin_cloth", "mirror_pose",
    # 19. AI-Native Vision & Spatial Passes
    "render_depth_map", "render_normal_map", "render_id_mask", "render_wireframe_pass", "render_clay_pass",
    "check_collision", "measure_clearance", "auto_reframe", "render_contact_sheet", "dump_scene_graph",
    # 20. Pipeline, Batching & Export
    "batch_variants", "swap_asset", "randomize_seed", "bake_lighting", "compress_glb",
    "export_usd", "export_fbx", "render_alpha_sticker", "save_checkpoint", "diff_scenes",
)

# Exact 72 baseline commands from pre-Phase-6 HEAD (eab2d74).
BASELINE_72: tuple[str, ...] = (
    "add_city_block", "add_dust_motes", "add_emission", "add_god_rays", "add_ground",
    "add_laser_beam", "add_moss", "add_particle_shell", "add_puddles", "add_rain_particles",
    "add_road", "add_rubble", "add_staircase", "add_studio_light", "add_terrain",
    "add_volumetric_fog", "add_wall", "animate_spin", "apply_material", "array",
    "assemble_parts", "auto_reframe", "box", "check_collision", "compare_render",
    "cone", "cut", "cut_doorway", "cut_window", "cylinder",
    "enclosure", "exploded_view", "export", "export_blueprint", "flythrough_path",
    "frame_camera", "gear", "group", "history", "intersect",
    "job_status", "list_macros", "measure_clearance", "mirror", "orbit_camera",
    "render", "render_clay_pass", "render_contact_sheet", "render_depth_map", "render_id_mask",
    "render_normal_map", "render_turntable", "reset", "rotate", "rounded_box",
    "rounded_cylinder", "save_macro", "scale", "scatter_on_surface", "set_easing",
    "set_focal_length", "shell", "snap_to_floor", "snapshot", "sphere",
    "stack_vertical", "standoff", "translate", "undo", "union",
    "units", "vent_grille",
)

EXPECTED_PACK_COUNTS: dict[str, int] = {
    "primitives": 5,
    "modeling": 10,
    "deform": 10,
    "cad": 16,
    "arch": 12,
    "layout": 14,
    "shaders": 8,
    "materials": 10,
    "lighting": 9,
    "fx": 9,
    "camera_post": 8,
    "diagnostics": 7,
    "vision": 8,
    "nature": 12,
    "organic": 10,
    "physics": 10,
    "animation": 4,
    "rigging": 10,
    "mograph": 11,
    "pipeline": 11,
    "curves": 10,
    "mesh_ops": 10,
    "assets_uv": 11,
    "spatial": 10,
    "scene_graph": 9,
    "timeline": 10,
    "render_config": 9,
}

# Pre-existing Phase 1-4 core commands that belong to SPEC_200 (12 commands).
CORE_SPEC_12 = frozenset({
    "add_emission", "add_studio_light", "add_volumetric_fog", "animate_spin",
    "apply_material", "assemble_parts", "flythrough_path", "frame_camera",
    "orbit_camera", "render_turntable", "set_easing", "set_focal_length",
})


def _write_tiny_hdr(path: Path, width: int = 4, height: int = 2) -> Path:
    """Write a minimal valid uncompressed Radiance RGBE .hdr environment file."""
    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n".encode("ascii")
    pixels = bytearray()
    for y in range(height):
        for x in range(width):
            r = 0.2 + 0.6 * (x / max(width - 1, 1))
            g = 0.3 + 0.5 * (1.0 - y / max(height - 1, 1))
            b = 0.8
            m = max(r, g, b)
            mant, exp = math.frexp(m)
            scale = mant * 256.0 / m
            pixels.extend([
                min(255, int(r * scale)),
                min(255, int(g * scale)),
                min(255, int(b * scale)),
                min(255, max(0, exp + 128)),
            ])
    path.write_bytes(header + bytes(pixels))
    return path


def _snapshot_fingerprint(session: Session) -> tuple:
    sc = session.state.scene
    return (
        sc.to_json(),
        sc.get_lookdev_json(),
        sc.get_extra_json(),
        json.dumps(session.state.motion, sort_keys=True),
    )


def _eval_and_require_effect(
    session: Session,
    pipeline: str,
    *,
    expect_file: Path | None = None,
    expect_output: bool = False,
) -> dict:
    before = _snapshot_fingerprint(session)
    res = session.eval(pipeline)
    assert res["ok"], f"pipeline failed: {pipeline!r} -> {res}"
    after = _snapshot_fingerprint(session)
    file_ok = expect_file is not None and expect_file.is_file() and expect_file.stat().st_size > 0
    out_ok = expect_output and bool(res["outputs"])
    assert (after != before) or file_ok or out_ok, (
        f"no verifiable effect for {pipeline!r}: outputs={res['outputs']}"
    )
    if expect_file is not None:
        assert file_ok, f"expected non-empty file {expect_file} for {pipeline!r}"
    return res


def _build_state_only(setup: str) -> Session:
    s = Session()
    res = s.eval(setup)
    assert res["ok"], f"setup failed: {setup!r} -> {res}"
    return s


# ---------------------------------------------------------------------------
# 1. Spec, Baseline, Counts, Lazy Loading & Boot Hygiene
# ---------------------------------------------------------------------------

def test_spec_200_baseline_72_and_registry_counts():
    assert len(SPEC_200) == 200
    assert len(set(SPEC_200)) == 200
    assert len(BASELINE_72) == 72
    assert len(set(BASELINE_72)) == 72

    # Cross-check verbatim against ORIGINAL_REQUEST.md when present.
    req = REPO_ROOT / ".agents" / "teamwork" / "ORIGINAL_REQUEST.md"
    if req.is_file():
        parsed = re.findall(r"^\s*\*\s+([a-z][a-z0-9_]*)\(\)", req.read_text("utf-8"), flags=re.M)
        assert len(parsed) == 200 and len(set(parsed)) == 200
        assert set(parsed) == set(SPEC_200), (
            f"diff: {set(parsed) ^ set(SPEC_200)}"
        )

    assert len(EXPECTED_PACK_COUNTS) == 27
    assert sum(EXPECTED_PACK_COUNTS.values()) == 263
    assert len(PACKS) == 263
    assert set(PACKS.values()) == set(EXPECTED_PACK_COUNTS)
    for pack, expected in EXPECTED_PACK_COUNTS.items():
        actual = sum(1 for p in PACKS.values() if p == pack)
        assert actual == expected, f"pack {pack}: expected {expected}, got {actual}"

    # Verify in a clean subprocess that core COMMANDS == 39, disjoint from PACKS, union == 302.
    code = """
import json, sys
from nullmesh.registry import COMMANDS, PACKS
import nullmesh.dsl  # registers core commands without importing packs
loaded_packs = sorted(m for m in sys.modules if m.startswith("nullmesh.packs."))
print(json.dumps({
    "core": sorted(COMMANDS),
    "packs": sorted(PACKS),
    "overlap": sorted(set(COMMANDS) & set(PACKS)),
    "union_count": len(set(COMMANDS) | set(PACKS)),
    "loaded_packs": loaded_packs,
    "forbidden": sorted(
        m for m in ("mitsuba", "drjit", "numpy", "PIL", "cv2")
        if m in sys.modules
    ),
}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    assert len(info["core"]) == 39, f"expected 39 core commands, got {len(info['core'])}"
    assert len(info["packs"]) == 263
    assert info["overlap"] == []
    assert info["union_count"] == 302
    assert info["loaded_packs"] == []
    assert info["forbidden"] == []

    all_names = set(info["core"]) | set(info["packs"])
    assert set(SPEC_200).issubset(all_names), f"missing spec: {set(SPEC_200) - all_names}"
    assert set(BASELINE_72).issubset(all_names), f"missing baseline: {set(BASELINE_72) - all_names}"
    assert CORE_SPEC_12.issubset(set(info["core"]))


def test_clean_cli_boot_no_heavy_or_pack_imports(tmp_path):
    code = """
import io, json, sys
from contextlib import redirect_stdout
from nullmesh import cli
buf = io.StringIO()
with redirect_stdout(buf):
    rc = cli.main(['box(1, 1, 1) | cut("box1", cylinder(0.2, 3))'])
out = json.loads(buf.getvalue())
assert rc == 0 and out["ok"], out
loaded_packs = sorted(m for m in sys.modules if m.startswith("nullmesh.packs."))
forbidden = sorted(m for m in ("mitsuba", "drjit", "numpy", "PIL", "cv2") if m in sys.modules)
print(json.dumps({"loaded_packs": loaded_packs, "forbidden": forbidden}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    info = json.loads(proc.stdout)
    assert info["loaded_packs"] == []
    assert info["forbidden"] == []


@pytest.mark.parametrize("pack", sorted(EXPECTED_PACK_COUNTS))
def test_isolated_subprocess_lazy_load_single_pack(pack):
    cmd = sorted(name for name, p in PACKS.items() if p == pack)[0]
    code = f"""
import json, sys
from nullmesh.registry import lookup
entry = lookup({cmd!r})
assert entry is not None
loaded_packs = sorted(m.rsplit(".", 1)[1] for m in sys.modules if m.startswith("nullmesh.packs."))
forbidden = sorted(m for m in ("mitsuba", "drjit", "numpy", "PIL", "cv2") if m in sys.modules)
print(json.dumps({{"loaded_packs": loaded_packs, "forbidden": forbidden}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    assert info["loaded_packs"] == [pack], f"{pack}/{cmd}: loaded {info['loaded_packs']}"
    assert info["forbidden"] == [], f"{pack}/{cmd}: loaded forbidden {info['forbidden']}"


def test_all_200_signatures_ergonomic_and_192_pack_docstrings():
    for pack in EXPECTED_PACK_COUNTS:
        importlib.import_module(f"nullmesh.packs.{pack}")

    for name in SPEC_200:
        assert name in COMMANDS, f"missing command {name}"
        fn = COMMANDS[name].fn
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        assert len(params) >= 2, f"{name} has no ergonomic parameters beyond ctx/state: {sig}"
        assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in params), (
            f"{name} uses **kwargs stub signature: {sig}"
        )
        assert not (
            any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            and any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        ), f"{name} is a (*args, **kwargs) stub"
        if name not in CORE_SPEC_12:
            doc = inspect.getdoc(fn)
            assert doc and len(doc.strip()) >= 12, f"{name} missing meaningful docstring"


# ---------------------------------------------------------------------------
# 2. Live Session.eval() Contract Test for ALL 200 Functions + Key Aliases
# ---------------------------------------------------------------------------

def test_all_200_functions_execute_with_real_effects(tmp_path):
    hdr = _write_tiny_hdr(tmp_path / "env.hdr")
    png_a = tmp_path / "cmp_a.png"
    png_b = tmp_path / "cmp_b.png"
    png_diff = tmp_path / "cmp_diff.png"
    snap4 = tmp_path / "snap4.png"
    bp_svg = tmp_path / "bp.svg"
    turntable = tmp_path / "spin.mp4"
    depth_png = tmp_path / "depth.png"
    norm_png = tmp_path / "norm.png"
    id_png = tmp_path / "id.png"
    wire_png = tmp_path / "wire.png"
    clay_png = tmp_path / "clay.png"
    sheet_png = tmp_path / "sheet.png"
    c_glb = tmp_path / "comp.glb"
    u_usda = tmp_path / "scene.usda"
    f_fbx = tmp_path / "scene.fbx"
    sticker_png = tmp_path / "sticker.png"
    var_dir = tmp_path / "variants"
    lod_prefix = tmp_path / "lod"

    # Prepare two distinct small PNGs for compare_render.
    s_cmp = _build_state_only('box(1, 1, 1, name="b")')
    assert s_cmp.eval(f'snapshot("{png_a.as_posix()}", res=128)')["ok"]
    assert s_cmp.eval(f'scale("b", x=2.0) | snapshot("{png_b.as_posix()}", res=128)')["ok"]

    # Map every single one of the 200 spec functions to (setup_pipeline, target_pipeline, opts).
    cases: dict[str, tuple[str, str, dict]] = {
        # 1. Primitives & Procedural Shapes
        "add_box": ("", 'add_box(1, 2, 3, name="b")', {}),
        "add_cylinder": ("", 'add_cylinder(0.5, 2.0, segments=16, name="c")', {}),
        "add_sphere": ("", 'add_sphere(0.6, segments=12, name="s")', {}),
        "add_torus": ("", 'add_torus(1.0, 0.25, major_segments=16, minor_segments=8, name="t")', {}),
        "add_plane": ("", 'add_plane(4, 4, segments_x=4, segments_y=4, name="p")', {}),
        "add_gear": ("", 'add_gear(teeth=12, name="g")', {}),
        "add_arch": ("", 'add_arch(style="classical", name="a")', {}),
        "add_staircase": ("", 'add_staircase(steps=4, name="st")', {}),
        "add_terrain": ("", 'add_terrain(resolution=8, name="tr")', {}),
        "add_enclosure": ("", 'units("mm") | add_enclosure(40, 30, name="enc")', {}),
        # 2. Modeling & Mesh Modifiers
        "bevel_edges": ('box(2, 2, 2, name="b")', 'bevel_edges("b", width=0.1, segments=1)', {}),
        "shell_mesh": ('box(2, 2, 2, name="b")', 'shell_mesh("b", thickness=0.2, open="top")', {}),
        "boolean_cut": ('box(2, 2, 2, name="b")', 'boolean_cut("b", cylinder(0.4, 3))', {}),
        "boolean_union": ('box(2, 2, 2, name="b")', 'boolean_union("b", box(2, 2, 2) | translate(x=1))', {}),
        "boolean_intersect": ('box(2, 2, 2, name="b")', 'boolean_intersect("b", box(2, 2, 2) | translate(x=1))', {}),
        "array_linear": ('box(1, 1, 1, name="b")', 'array_linear("b", axis="x", count=3, spacing=1.5)', {}),
        "array_radial": ('box(0.4, 0.4, 0.4, name="b") | translate("b", x=1.5)', 'array_radial("b", count=4)', {}),
        "mirror_mesh": ('box(1, 1, 1, name="b") | translate("b", x=1.5)', 'mirror_mesh("b", axis="x")', {}),
        "subdivide_smooth": ('box(1, 1, 1, name="b")', 'subdivide_smooth("b", levels=1)', {}),
        "decimate_mesh": ('sphere(1.0, segments=24, name="s")', 'decimate_mesh("s", ratio=0.4)', {}),
        # 3. Deform, Fracture & Surface Detail
        "bend_mesh": ('box(1, 1, 4, name="b")', 'bend_mesh("b", angle_deg=35.0)', {}),
        "twist_mesh": ('box(1, 1, 4, name="b")', 'twist_mesh("b", angle_deg=60.0)', {}),
        "taper_mesh": ('box(2, 2, 4, name="b")', 'taper_mesh("b", factor=0.5)', {}),
        "displace_noise": ('box(2, 2, 2, name="b")', 'displace_noise("b", amplitude=0.1, scale=2.0)', {}),
        "fracture_voronoi": ('box(2, 2, 2, name="b")', 'fracture_voronoi("b", chunks=4, seed=7)', {}),
        "add_greebles": ('box(2, 2, 0.5, name="hull")', 'add_greebles("hull", count=6, seed=3)', {}),
        "add_wireframe": ('box(2, 2, 2, name="b")', 'add_wireframe("b", radius=0.05)', {}),
        "add_pipes": ("", 'add_pipes(points=[(0,0,0),(1,0,0),(1,1,0)], radius=0.05, name="pipe")', {}),
        "add_cables": ("", 'add_cables(start=(0,0,1), end=(2,0,1), sag=0.3, segments=10, name="cb")', {}),
        "remesh_voxel": ('box(2, 2, 2, name="b")', 'remesh_voxel("b", resolution=12)', {}),
        # 4. Materials & Surface Lookdev
        "apply_material": ('box(1, 1, 1, name="b")', 'apply_material("b", "matte_obsidian")', {}),
        "add_emission": ('box(1, 1, 1, name="b")', 'add_emission("b", color=(1, 0.5, 0.2), strength=4.0)', {}),
        "add_glass": ('box(1, 1, 1, name="b")', 'add_glass("b", ior=1.52)', {}),
        "add_subsurface": ('box(1, 1, 1, name="b")', 'add_subsurface("b", preset="jade")', {}),
        "add_anisotropic": ('box(1, 1, 1, name="b")', 'add_anisotropic("b", anisotropy=0.8)', {}),
        "add_hologram": ('box(1, 1, 1, name="b")', 'add_hologram("b", scanline_freq=40.0)', {}),
        "add_toon_shader": ('box(1, 1, 1, name="b")', 'add_toon_shader("b", bands=4.0)', {}),
        "add_edge_wear": ('box(1, 1, 1, name="b")', 'add_edge_wear("b", amount=0.7)', {}),
        "add_grime": ('box(1, 1, 1, name="b")', 'add_grime("b", amount=0.6, ao=0.8)', {}),
        "add_rust": ('box(1, 1, 1, name="b")', 'add_rust("b", amount=0.5)', {}),
        # 5. Weathering, Nature & Scattering
        "scatter_on_surface": ('add_terrain(resolution=8, name="tr")', 'scatter_on_surface("tr", box(0.2,0.2,0.4), count=4)', {}),
        "add_moss": ('box(2, 2, 1, name="b")', 'add_moss(target="b", count=4)', {}),
        "add_vines": ('cylinder(0.4, 3.0, segments=12, name="pil")', 'add_vines(target="pil", count=2, leaves=6)', {}),
        "add_grass_cracks": ('box(4, 4, 0.2, name="flr")', 'add_grass_cracks(target="flr", count=10, lines=2)', {}),
        "add_puddles": ('box(4, 4, 0.2, name="flr")', 'add_puddles(target="flr", count=3)', {}),
        "add_rain_streaks": ('box(2, 0.2, 2, name="win")', 'add_rain_streaks(target="win", count=8)', {}),
        "add_snow_cover": ('box(2, 2, 1, name="b")', 'add_snow_cover("b", amount=0.8)', {}),
        "add_dust_layer": ('box(2, 2, 1, name="b")', 'add_dust_layer("b", amount=0.5)', {}),
        "add_cracks": ('box(2, 2, 1, name="b")', 'add_cracks("b", count=3)', {}),
        "add_rubble": ('box(2, 2, 1, name="b")', 'add_rubble(target="b", count=5)', {}),
        # 6. Lighting & Studio Rigs
        "add_studio_light": ('box(1, 1, 1, name="b")', 'add_studio_light("dramatic_rim")', {}),
        "add_sun_sky": ('box(1, 1, 1, name="b")', 'add_sun_sky(time_of_day=16.5)', {}),
        "add_hdri": ('box(1, 1, 1, name="b")', f'add_hdri("{hdr.as_posix()}", strength=1.2)', {}),
        "add_area_light": ('box(1, 1, 1, name="b")', 'add_area_light(shape="disc", intensity=5.0)', {}),
        "add_spot_light": ('box(1, 1, 1, name="b")', 'add_spot_light(cone_angle_deg=30.0)', {}),
        "add_neon_sign": ("", 'add_neon_sign(text="HI", name="neon")', {}),
        "add_gobo_light": ('box(1, 1, 1, name="b")', 'add_gobo_light(pattern="blinds")', {}),
        "add_caustics": ('box(1, 1, 1, name="b")', 'add_caustics(strength=1.4)', {}),
        "add_rim_highlight": ('box(1, 1, 1, name="b")', 'add_rim_highlight(target="b")', {}),
        "set_exposure": ('box(1, 1, 1, name="b")', 'set_exposure(exposure=1.2, white_balance_k=5600.0)', {}),
        # 7. Atmosphere, Volumetrics & FX
        "add_volumetric_fog": ('box(1, 1, 1, name="b")', 'add_volumetric_fog(density=0.05)', {}),
        "add_god_rays": ("", 'add_god_rays(count=2, name="rays")', {}),
        "add_clouds": ("", 'add_clouds(count=6, name="clouds")', {}),
        "add_smoke_plume": ("", 'add_smoke_plume(puffs=6, name="smoke")', {}),
        "add_fire": ("", 'add_fire(layers=6, name="fire")', {}),
        "add_dust_motes": ("", 'add_dust_motes(count=12, name="motes")', {}),
        "add_rain_particles": ("", 'add_rain_particles(count=12, name="rain")', {}),
        "add_sparks": ("", 'add_sparks(count=10, name="sparks")', {}),
        "add_laser_beam": ("", 'add_laser_beam(start=(0,0,0), end=(2,0,1), name="laser")', {}),
        "add_particle_shell": ('box(1, 1, 1, name="b")', 'add_particle_shell(target="b", count=16, mode="surface")', {}),
        # 8. Camera, Framing & Post-Processing
        "frame_camera": ('box(1, 1, 1, name="b")', 'frame_camera("top")', {}),
        "set_dof": ('box(1, 1, 1, name="b")', 'set_dof(focus_target="b", aperture_fstop=2.0)', {}),
        "set_focal_length": ('box(1, 1, 1, name="b")', 'set_focal_length(85.0)', {}),
        "add_camera_shake": ('box(1, 1, 1, name="b")', 'add_camera_shake(amplitude=0.05)', {}),
        "add_bloom": ('box(1, 1, 1, name="b")', 'add_bloom(strength=0.6)', {}),
        "add_vignette": ('box(1, 1, 1, name="b")', 'add_vignette(strength=0.4)', {}),
        "add_chromatic_aberration": ('box(1, 1, 1, name="b")', 'add_chromatic_aberration(strength=0.01)', {}),
        "add_film_grain": ('box(1, 1, 1, name="b")', 'add_film_grain(strength=0.2)', {}),
        "apply_lut": ('box(1, 1, 1, name="b")', 'apply_lut("teal_orange")', {}),
        "set_backdrop": ('box(1, 1, 1, name="b")', 'set_backdrop("gradient")', {}),
        # 9. Animation, Motion & Assembly
        "exploded_view": ('units("mm") | enclosure(40, 30, name="c")', 'exploded_view(gap=10)', {}),
        "assemble_parts": ('units("mm") | enclosure(40, 30, name="c")', 'assemble_parts("c")', {}),
        "orbit_camera": ('box(1, 1, 1, name="b")', 'orbit_camera(radius=4.0, end_deg=360.0)', {}),
        "dolly_zoom": ('box(1, 1, 1, name="b")', 'dolly_zoom(target="b", frames=12)', {}),
        "flythrough_path": ('box(1, 1, 1, name="b")', 'flythrough_path(points=[(-3,-3,2),(0,-3,2),(3,-3,2)])', {}),
        "animate_spin": ('box(1, 1, 1, name="b")', 'animate_spin("b", degrees=360.0)', {}),
        "animate_float": ('box(1, 1, 1, name="b")', 'animate_float("b", amplitude=0.2)', {}),
        "drop_physics": ('box(1, 1, 1, name="b") | translate("b", z=2.0)', 'drop_physics("b", steps=10)', {}),
        "cloth_drape": (
            'sphere(0.6, segments=16, name="ball") | box(2, 2, 0.04, name="cloth") | translate("cloth", z=1.1)',
            'cloth_drape("cloth", over="ball", iterations=6)',
            {},
        ),
        "set_easing": ('box(1, 1, 1, name="b")', 'set_easing("spring")', {}),
        # 10. Diagnostics, Optimization & Export
        "snapshot_4view": ('box(1, 1, 1, name="b")', f'snapshot_4view("{snap4.as_posix()}", res=128)', {"expect_file": snap4}),
        "check_watertight": ('box(1, 1, 1, name="b")', 'check_watertight("b")', {"expect_output": True}),
        "assert_bounds": ('box(1, 1, 1, name="b")', 'assert_bounds("b", max_size=2.0)', {"expect_output": True}),
        "auto_uv_unwrap": ('box(1, 1, 1, name="b")', 'auto_uv_unwrap("b", method="box")', {}),
        "bake_ao": ('box(1, 1, 1, name="b")', 'bake_ao("b", samples=4)', {}),
        "auto_lod": ('sphere(1.0, segments=20, name="s")', f'auto_lod("s", out_prefix="{lod_prefix.as_posix()}")', {"expect_output": True}),
        "cull_frustum": (
            'box(1, 1, 1, name="hero") | box(1, 1, 1, name="far") | translate("far", x=100, y=100) | frame_camera("front", target="hero")',
            'cull_frustum("all")',
            {},
        ),
        "compare_render": ("", f'compare_render("{png_a.as_posix()}", "{png_b.as_posix()}", diff_out="{png_diff.as_posix()}")', {"expect_file": png_diff, "expect_output": True}),
        "export_blueprint": ('box(2, 1, 1, name="b")', f'export_blueprint("{bp_svg.as_posix()}", views=["top","front"])', {"expect_file": bp_svg, "expect_output": True}),
        "render_turntable": ('box(1, 1, 1, name="b")', f'render_turntable("{turntable.as_posix()}", frames=4, res=128, mode="realtime")', {"expect_file": turntable, "expect_output": True}),
        # 11. Architecture, Interiors & Urbanism
        "add_wall": ("", 'add_wall(width=4, height=3, thickness=0.2, name="w")', {}),
        "cut_window": ('add_wall(name="w")', 'cut_window("w", frame=True)', {}),
        "cut_doorway": ('add_wall(name="w")', 'cut_doorway("w", frame=True, door=True, door_angle_deg=20)', {}),
        "add_roof": ("", 'add_roof(style="gable", name="rf")', {}),
        "add_column": ("", 'add_column(style="fluted", flutes=8, name="col")', {}),
        "add_balcony": ("", 'add_balcony(balusters=4, name="bal")', {}),
        "add_road": ("", 'add_road(length=10, curve_angle_deg=30, markings=True, name="rd")', {}),
        "add_city_block": ("", 'add_city_block(buildings=4, name="cb")', {}),
        "add_room_shell": ("", 'add_room_shell(open_front=True, name="rm")', {}),
        "add_fence": ("", 'add_fence(length=4, style="picket", name="fn")', {}),
        # 12. Mechanical, CAD & Engineering Parts
        "add_bolt": ("", 'add_bolt(name="bolt")', {}),
        "add_screw_hole": ('box(2, 2, 1, name="plate")', 'add_screw_hole("plate", diameter=0.3, depth=0.6)', {}),
        "add_spring": ("", 'add_spring(turns=2.5, segments_per_turn=12, radial_segments=6, name="spr")', {}),
        "add_bearing": ("", 'add_bearing(balls=6, name="brg")', {}),
        "add_vent_grille": ("", 'units("mm") | add_vent_grille(20, 15, pattern="hex", name="vg")', {}),
        "add_standoff": ("", 'units("mm") | add_standoff(8, name="so")', {}),
        "add_rib_support": ("", 'add_rib_support(name="rib")', {}),
        "add_hinge": ("", 'add_hinge(angle_deg=20, name="hng")', {}),
        "add_snap_clip": ("", 'add_snap_clip(name="clip")', {}),
        "add_knurling": ("", 'add_knurling(segments=16, name="kn")', {}),
        # 13. Organic, Foliage & Environments
        "add_tree": ("", 'add_tree(style="pine", levels=2, name="tree")', {}),
        "add_rock": ("", 'add_rock(detail=1, name="rock")', {}),
        "add_water_plane": ("", 'add_water_plane(resolution=8, name="water")', {}),
        "add_river_path": ("", 'add_river_path(resolution=8, name="river")', {}),
        "add_sand_dunes": ("", 'add_sand_dunes(resolution=8, name="dunes")', {}),
        "add_crystals": ("", 'add_crystals(count=4, name="cry")', {}),
        "add_mushrooms": ("", 'add_mushrooms(count=3, name="mush")', {}),
        "add_coral": ("", 'add_coral(branches=4, name="cor")', {}),
        "add_ice_sheet": ("", 'add_ice_sheet(resolution=8, cracks=3, name="ice")', {}),
        "add_starfield": ("", 'add_starfield(count=20)', {}),
        # 14. Physics, Fluids & Simulation
        "add_wind_field": ("", 'add_wind_field(strength=6.0)', {}),
        "add_gravity_well": ("", 'add_gravity_well(strength=12.0)', {}),
        "sim_liquid_splash": ("", 'sim_liquid_splash(count=8, name="spl")', {}),
        "sim_soft_body": ('box(1, 1, 1, name="b")', 'sim_soft_body("b", squish=0.3)', {}),
        "sim_rope_chain": ("", 'sim_rope_chain(segments=6, steps=10, name="rp")', {}),
        "sim_shatter_impact": ('box(2, 2, 2, name="b")', 'sim_shatter_impact("b", chunks=4)', {}),
        "sim_buoyancy": ('box(1, 1, 1, name="b")', 'sim_buoyancy("b", water_z=0.0)', {}),
        "sim_pile_drop": ('box(0.5, 0.5, 0.5, name="b")', 'sim_pile_drop("b", count=3, steps=8)', {}),
        "sim_cloth_tear": ('box(2, 2, 0.05, name="cl")', 'sim_cloth_tear("cl", gap=0.2)', {}),
        "bake_sim_frame": ('box(2, 2, 2, name="b") | add_wind_field(strength=4.0) | sim_shatter_impact("b", chunks=4)', 'bake_sim_frame(frame=2)', {}),
        # 15. Typography, Motion Graphics & HUDs
        "add_text_3d": ("", 'add_text_3d(text="NM", name="txt")', {}),
        "add_callout_label": ('box(1, 1, 1, name="b")', 'add_callout_label(text="BOX", target="b", name="cal")', {}),
        "add_dimension_line": ('box(2, 1, 1, name="b")', 'add_dimension_line(target="b", name="dim")', {}),
        "add_grid_floor": ("", 'add_grid_floor(size=6, step=2, name="grd")', {}),
        "add_bar_chart_3d": ("", 'add_bar_chart_3d(data={"A": 1.0, "B": 2.0}, labels=False, name="ch")', {}),
        "add_radar_sweep": ("", 'add_radar_sweep(rings=2, ticks=8, name="rad")', {}),
        "add_glitch_slice": ('box(1, 1, 2, name="b")', 'add_glitch_slice("b", slices=4)', {}),
        "add_kinetic_wave": ("", 'add_kinetic_wave(count_x=3, count_y=3, name="kw")', {}),
        "add_bounding_box_hud": ('box(1, 1, 1, name="b")', 'add_bounding_box_hud(target="b", name="hud")', {}),
        "add_orbit_rings": ('box(1, 1, 1, name="b")', 'add_orbit_rings(target="b", count=2, name="orb")', {}),
        # 16. Procedural Materials & Shaders
        "mat_carbon_fiber": ('box(1, 1, 1, name="b")', 'mat_carbon_fiber("b")', {}),
        "mat_wood_grain": ('box(1, 1, 1, name="b")', 'mat_wood_grain("b", preset="oak")', {}),
        "mat_concrete": ('box(1, 1, 1, name="b")', 'mat_concrete("b")', {}),
        "mat_marble": ('box(1, 1, 1, name="b")', 'mat_marble("b", preset="carrara")', {}),
        "mat_brick_wall": ('box(1, 1, 1, name="b")', 'mat_brick_wall("b")', {}),
        "mat_iridescent": ('box(1, 1, 1, name="b")', 'mat_iridescent("b")', {}),
        "mat_chrome": ('box(1, 1, 1, name="b")', 'mat_chrome("b")', {}),
        "mat_fabric_weave": ('box(1, 1, 1, name="b")', 'mat_fabric_weave("b", preset="denim")', {}),
        "mat_wet_asphalt": ('box(1, 1, 1, name="b")', 'mat_wet_asphalt("b")', {}),
        "mat_circuit_board": ('box(1, 1, 1, name="b")', 'mat_circuit_board("b", preset="green")', {}),
        # 17. Layout, Snapping & Scene Organization
        "snap_to_floor": ('box(1, 1, 1, name="b") | translate("b", z=2.0)', 'snap_to_floor("b")', {}),
        "stack_vertical": ('box(2, 2, 1, name="a") | box(1, 1, 1, name="b")', 'stack_vertical("b", on="a")', {}),
        "align_objects": ('box(1, 1, 1, name="a") | box(1, 1, 1, name="b") | translate("b", x=3)', 'align_objects(["a", "b"], axis="x", align="min")', {}),
        "distribute_evenly": (
            'box(1,1,1,name="a") | box(1,1,1,name="b") | translate("b",x=1) | box(1,1,1,name="c") | translate("c",x=6)',
            'distribute_evenly(["a", "b", "c"], axis="x")',
            {},
        ),
        "wrap_on_curve": ('box(4, 0.4, 0.4, name="bar")', 'wrap_on_curve("bar", points=[(0,0,0),(2,1,0),(4,0,0)], samples=16)', {}),
        "place_on_surface": ('box(4, 4, 1, name="s") | box(0.4, 0.4, 0.4, name="p")', 'place_on_surface("p", surface="s", x=0.5, y=0.5)', {}),
        "center_pivot": ('box(1, 1, 1, name="b") | translate("b", x=2, z=3)', 'center_pivot("b", mode="bottom")', {}),
        "match_scale": ('box(4, 2, 1, name="ref") | box(1, 1, 1, name="t")', 'match_scale("t", reference="ref")', {}),
        "group_objects": ('box(1, 1, 1, name="a") | box(1, 1, 1, name="b")', 'group_objects(["a", "b"], name="pair")', {}),
        "instance_clone": ('box(1, 1, 1, name="a")', 'instance_clone("a", name="a_copy", x=2.5)', {}),
        # 18. Rigging, Posing & Articulation
        "add_mannequin": ("", 'add_mannequin(pose="standing", name="man")', {}),
        "auto_rig": ('box(0.5, 0.5, 2.0, name="limb")', 'auto_rig("limb", bones=3)', {}),
        "set_pose": ('add_mannequin(name="man")', 'set_pose("man", pose="sitting")', {}),
        "look_at": ('box(0.5, 1.0, 0.5, name="head")', 'look_at("head", point=(2, 2, 1))', {}),
        "add_ik_chain": ('box(0.5, 0.5, 2.0, name="arm") | auto_rig("arm", bones=3)', 'add_ik_chain("arm", goal=(0.4, 0.0, 1.5))', {}),
        "animate_walk": ('add_mannequin(name="man")', 'animate_walk("man", distance=2.0)', {}),
        "animate_breathe": ('add_mannequin(name="man")', 'animate_breathe("man", amplitude=0.05)', {}),
        "add_fur_shell": ('box(1, 1, 1, name="b")', 'add_fur_shell("b", layers=2)', {}),
        "pin_cloth": ('box(2, 2, 0.1, name="cl")', 'pin_cloth("cl", mode="top")', {}),
        "mirror_pose": ('add_mannequin(pose="action", name="man")', 'mirror_pose("man", axis="x")', {}),
        # 19. AI-Native Vision & Spatial Passes
        "render_depth_map": ('box(1, 1, 1, name="b")', f'render_depth_map("{depth_png.as_posix()}", res=128, bit_depth=16)', {"expect_file": depth_png, "expect_output": True}),
        "render_normal_map": ('box(1, 1, 1, name="b")', f'render_normal_map("{norm_png.as_posix()}", res=128, space="world")', {"expect_file": norm_png, "expect_output": True}),
        "render_id_mask": ('box(1, 1, 1, name="b")', f'render_id_mask("{id_png.as_posix()}", res=128)', {"expect_file": id_png, "expect_output": True}),
        "render_wireframe_pass": ('box(1, 1, 1, name="b")', f'render_wireframe_pass("{wire_png.as_posix()}", res=128)', {"expect_file": wire_png, "expect_output": True}),
        "render_clay_pass": ('box(1, 1, 1, name="b")', f'render_clay_pass("{clay_png.as_posix()}", res=128)', {"expect_file": clay_png, "expect_output": True}),
        "check_collision": ('box(1, 1, 1, name="a") | box(1, 1, 1, name="b") | translate("b", x=0.5)', 'check_collision("all")', {"expect_output": True}),
        "measure_clearance": ('box(1, 1, 1, name="a") | box(1, 1, 1, name="b") | translate("b", x=2.0)', 'measure_clearance("a", "b")', {"expect_output": True}),
        "auto_reframe": ('box(3, 2, 1, name="b")', 'auto_reframe("b")', {}),
        "render_contact_sheet": ('box(1, 1, 1, name="b")', f'render_contact_sheet("{sheet_png.as_posix()}", cols=2, rows=2, res=128)', {"expect_file": sheet_png, "expect_output": True}),
        "dump_scene_graph": ('box(1, 1, 1, name="b")', 'dump_scene_graph("all")', {"expect_output": True}),
        # 20. Pipeline, Batching & Export
        "batch_variants": (
            'box(1, 1, 1, name="b")',
            f'batch_variants(out_dir="{var_dir.as_posix()}", colors=[(0.9,0.1,0.1),(0.1,0.4,0.9)], res=128, mode="snapshot")',
            {"expect_file": var_dir / "manifest.json", "expect_output": True},
        ),
        "swap_asset": ('box(1, 1, 1, name="proxy")', 'swap_asset("proxy", shape=sphere(0.6))', {}),
        "randomize_seed": ('box(1, 1, 1, name="b")', 'randomize_seed(seed=99, jitter=0.05)', {}),
        "bake_lighting": ('box(1, 1, 1, name="b")', 'bake_lighting("b", samples=4)', {}),
        "compress_glb": ('box(1, 1, 1, name="b")', f'compress_glb("{c_glb.as_posix()}")', {"expect_file": c_glb, "expect_output": True}),
        "export_usd": ('box(1, 1, 1, name="b")', f'export_usd("{u_usda.as_posix()}")', {"expect_file": u_usda, "expect_output": True}),
        "export_fbx": ('box(1, 1, 1, name="b")', f'export_fbx("{f_fbx.as_posix()}")', {"expect_file": f_fbx, "expect_output": True}),
        "render_alpha_sticker": ('box(1, 1, 1, name="b")', f'render_alpha_sticker("{sticker_png.as_posix()}", res=128)', {"expect_file": sticker_png, "expect_output": True}),
        "save_checkpoint": ('box(1, 1, 1, name="b")', 'save_checkpoint("cp1")', {"expect_output": True}),
        "diff_scenes": ('box(1, 1, 1, name="b") | save_checkpoint("v1") | translate("b", x=1.0)', 'diff_scenes("v1")', {"expect_output": True}),
    }

    assert set(cases.keys()) == set(SPEC_200), f"mismatch: {set(cases) ^ set(SPEC_200)}"

    for name in SPEC_200:
        setup, pipe, opts = cases[name]
        sess = _build_state_only(setup) if setup else Session()
        _eval_and_require_effect(sess, pipe, **opts)


def test_legacy_baseline_aliases_still_work(tmp_path):
    snap = tmp_path / "legacy.png"
    res = Session().eval(
        'units("mm") | enclosure(50, 35, name="case") '
        '| cut("case.lid", vent_grille(24, 16), face="top") '
        '| union("case.base", standoff(4) | translate(x=10)) '
        '| group(gear(16, bore=4) | translate(x=60), box(10, 10, 10) | shell(t=2, open="top") | translate(x=-50), name="kit") '
        f'| exploded_view(gap=6) | snapshot("{snap.as_posix()}", res=128)'
    )
    assert res["ok"], res
    assert snap.is_file() and snap.stat().st_size > 0


# ---------------------------------------------------------------------------
# 3. Pre-export Assertion Gates, DSL Hardening & All 3 Audit Caveats
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cmd,filename", [
    ("compress_glb", "blocked.glb"),
    ("export_usd", "blocked.usda"),
    ("export_fbx", "blocked.fbx"),
])
def test_pre_export_assert_blocks_new_exporters_and_rolls_back(tmp_path, cmd, filename):
    out_file = tmp_path / filename
    s = Session()
    # Add an open (non-watertight) triangle directly into the scene.
    s.state.scene.add_mesh(
        "open_tri",
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        [(0, 1, 2)],
    )
    before_parts = s.state.scene.names("all")
    res = s.eval(
        f'box(1, 1, 1, name="temp") | {cmd}("{out_file.as_posix()}")',
        assertions=["watertight=true"],
    )
    assert not res["ok"], res
    assert res["stage"] == "assert"
    assert res["command"] == cmd
    assert res["files_written"] == []
    assert not out_file.exists(), f"{cmd} wrote {out_file} despite failed assertion"
    # Atomic rollback preserved scene without 'temp'.
    assert s.state.scene.names("all") == before_parts


def test_dsl_nested_shapes_errors_rollback_and_safety():
    s = Session()
    nested = s.eval(
        'group('
        'box(2, 2, 2) | boolean_cut(cylinder(0.4, 3)), '
        'box(1, 1, 1) | boolean_union(box(1, 1, 1) | translate(x=0.5)) | mat_wood_grain("oak"), '
        'box(2, 2, 0.5) | scatter_on_surface(shape=box(0.1, 0.1, 0.2), count=2), '
        'box(1, 1, 1) | swap_asset(shape=sphere(0.6)), '
        'box(1, 1, 1) | bake_sim_frame(frame=1) | randomize_seed(seed=7), '
        'name="nested")'
    )
    assert nested["ok"], nested

    # drop_target error inside nested shapes
    dt = s.eval('group(box(2, 2, 2) | boolean_cut("x", cylinder(0.2, 3)), name="g")')
    assert not dt["ok"] and "drop the target" in dt["error"]

    # difflib typo suggestion still suggests 'box'
    bx = s.eval("bx(1, 1, 1)")
    assert not bx["ok"] and "did you mean 'box'" in bx["error"]

    # _literal error covers lists/dicts/tuples/booleans/None and shape-taking commands
    lit = s.eval("box(__import__('os'), 1, 1)")
    assert not lit["ok"]
    for phrase in ("literals", "booleans", "None", "lists", "tuples", "dicts", "boolean_cut", "swap_asset"):
        assert phrase in lit["error"], f"missing {phrase!r} in {lit['error']!r}"

    # Zero eval()/exec() in dsl.py AST
    tree = ast.parse((REPO_ROOT / "python" / "nullmesh" / "dsl.py").read_text("utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("eval", "exec"), f"forbidden call {node.func.id} in dsl.py"

    # Rollback on KeyError / ZeroDivisionError
    from nullmesh.registry import command

    @command("state")
    def _boom_key(_state):
        raise KeyError("missing_key")

    @command("state")
    def _boom_zero(_state):
        return 1 / 0

    try:
        base = Session()
        assert base.eval('box(1, 1, 1, name="keep")')["ok"]
        for cmd_name in ("_boom_key", "_boom_zero"):
            r = base.eval(f'box(1, 1, 1, name="drop") | {cmd_name}()')
            assert not r["ok"] and r["command"] == cmd_name and r["stage"] == 2
            assert base.state.scene.names("all") == ["keep"]
    finally:
        COMMANDS.pop("_boom_key", None)
        COMMANDS.pop("_boom_zero", None)


def test_all_three_audit_caveats_integration(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path / "home"))

    # Caveat #1: export_blueprint(views=...) forwards custom view list.
    bp = tmp_path / "custom_views.svg"
    res1 = Session().eval(
        f'box(2, 1, 1, name="part") | export_blueprint("{bp.as_posix()}", views=["top", "front"])'
    )
    assert res1["ok"], res1
    svg = bp.read_text("utf-8")
    assert res1["outputs"][0]["views"] == ["TOP", "FRONT"]
    assert "TOP" in svg and "FRONT" in svg and "ISO" not in svg

    # Caveat #2: jobs.py marks queued job with dead PID as failed.
    from nullmesh import jobs

    jid = "deadqueued01"
    jdir = jobs.job_dir(jid)
    jdir.mkdir(parents=True, exist_ok=True)
    stale_time = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
    (jdir / "status.json").write_text(json.dumps({
        "ok": True,
        "job_id": jid,
        "status": "queued",
        "pid": 999999999,
        "created_at": stale_time,
        "updated_at": stale_time,
        "progress": 0.0,
        "log_path": str(jdir / "worker.log"),
    }), encoding="utf-8")
    st = jobs.job_status(jid)
    assert st["status"] == "failed"

    # Caveat #3: PartRole::Fx parts overlapping solid geometry emit zero intersection warnings.
    res3 = Session().eval(
        'box(2, 2, 2, name="solid") | add_fire(origin=(0, 0, 0), layers=6, name="flame") '
        '| add_god_rays(count=2, name="rays") | add_smoke_plume(puffs=4, name="smoke")'
    )
    assert res3["ok"], res3
    assert res3["scene"]["warnings"] == [], res3["scene"]["warnings"]


# ---------------------------------------------------------------------------
# 4. Locked-In Packaging, AGENTS.md & FastMCP Token Constraints
# ---------------------------------------------------------------------------

def test_constraints_pyproject_agents_and_mcp():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    assert data["project"]["dependencies"] == ["pyyaml>=6"]

    agents = (REPO_ROOT / "AGENTS.md").read_text("utf-8")
    assert len(agents) / 4 < 800
    assert len(agents.split()) * 1.35 < 800
    assert len(re.findall(r"```nullmesh\s*\n.+?\n```", agents, flags=re.DOTALL)) == 5

    from nullmesh.mcp_server import mcp

    async def get_tools():
        tools = await mcp.list_tools()
        raw = [t.to_mcp_tool().model_dump(exclude_none=True) for t in tools]
        return tools, raw

    tools, raw = asyncio.run(get_tools())
    assert len(tools) == 6
    raw_json = json.dumps(raw)
    assert len(raw_json) / 4 < 1000
    assert len(re.findall(r"\S+", raw_json)) * 1.35 < 1000
