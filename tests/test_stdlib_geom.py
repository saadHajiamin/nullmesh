"""Comprehensive unit + DSL tests for P6-M1 (67 geometry/modeling/deform/cad/arch/layout commands)."""

from __future__ import annotations

import ast
import importlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from nullmesh import Session
from nullmesh import registry

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKS_DIR = REPO_ROOT / "python" / "nullmesh" / "packs"

EXPECTED_PACK_COMMANDS: dict[str, dict[str, tuple[str, str | None]]] = {
    "primitives": {
        "add_box": ("shape", None),
        "add_cylinder": ("shape", None),
        "add_sphere": ("shape", None),
        "add_torus": ("shape", None),
        "add_plane": ("shape", None),
    },
    "modeling": {
        "bevel_edges": ("modifier", None),
        "shell_mesh": ("modifier", None),
        "boolean_cut": ("modifier", "tools"),
        "boolean_union": ("modifier", "tools"),
        "boolean_intersect": ("modifier", "tools"),
        "array_linear": ("modifier", None),
        "array_radial": ("modifier", None),
        "mirror_mesh": ("modifier", None),
        "subdivide_smooth": ("modifier", None),
        "decimate_mesh": ("modifier", None),
    },
    "deform": {
        "bend_mesh": ("modifier", None),
        "twist_mesh": ("modifier", None),
        "taper_mesh": ("modifier", None),
        "displace_noise": ("modifier", None),
        "fracture_voronoi": ("modifier", None),
        "add_greebles": ("modifier", None),
        "add_wireframe": ("modifier", None),
        "add_pipes": ("shape", None),
        "add_cables": ("shape", None),
        "remesh_voxel": ("modifier", None),
    },
    "cad": {
        "enclosure": ("shape", None),
        "gear": ("shape", None),
        "standoff": ("shape", None),
        "vent_grille": ("shape", None),
        "add_gear": ("shape", None),
        "add_enclosure": ("shape", None),
        "add_bolt": ("shape", None),
        "add_screw_hole": ("modifier", None),
        "add_spring": ("shape", None),
        "add_bearing": ("shape", None),
        "add_vent_grille": ("shape", None),
        "add_standoff": ("shape", None),
        "add_rib_support": ("shape", None),
        "add_hinge": ("shape", None),
        "add_snap_clip": ("shape", None),
        "add_knurling": ("shape", None),
    },
    "arch": {
        "add_wall": ("shape", None),
        "cut_window": ("modifier", None),
        "cut_doorway": ("modifier", None),
        "add_staircase": ("shape", None),
        "add_city_block": ("shape", None),
        "add_road": ("shape", None),
        "add_arch": ("shape", None),
        "add_roof": ("shape", None),
        "add_column": ("shape", None),
        "add_balcony": ("shape", None),
        "add_room_shell": ("shape", None),
        "add_fence": ("shape", None),
    },
    "layout": {
        "snap_to_floor": ("modifier", None),
        "stack_vertical": ("modifier", None),
        "check_collision": ("state", None),
        "measure_clearance": ("state", None),
        "auto_reframe": ("lookdev", None),
        "export_blueprint": ("state", None),
        "align_objects": ("modifier", None),
        "distribute_evenly": ("modifier", None),
        "wrap_on_curve": ("modifier", None),
        "place_on_surface": ("modifier", None),
        "center_pivot": ("modifier", None),
        "match_scale": ("modifier", None),
        "group_objects": ("modifier", None),
        "instance_clone": ("modifier", None),
    },
}


@pytest.fixture
def geom_packs(monkeypatch):
    """Temporarily register all 67 P6-M1 commands in registry.PACKS without editing registry.py."""
    patched = dict(registry.PACKS)
    for pack, cmds in EXPECTED_PACK_COMMANDS.items():
        for name in cmds:
            patched[name] = pack
    monkeypatch.setattr(registry, "PACKS", patched)
    return patched


def _eval_ok(session: Session, pipeline: str) -> dict:
    res = session.eval(pipeline)
    assert res["ok"], f"pipeline failed: {pipeline!r}\n{res}"
    return res


def _check_all_watertight(session: Session, target: str = "all") -> dict:
    report = json.loads(session.state.scene.check_watertight_json(target))
    assert report["watertight"], f"non-watertight {target}: {report}"
    assert report["open_edges_total"] == 0, report
    for p in report["parts"]:
        assert p["volume"] > 0.0, f"non-positive volume (bad winding?) on {p}"
    return report


def test_exact_67_commands_metadata_and_zero_cross_pack_imports():
    total = 0
    for pack, expected in EXPECTED_PACK_COMMANDS.items():
        path = PACKS_DIR / f"{pack}.py"
        assert path.is_file()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1 and node.module and node.module != "__init__":
                    raise AssertionError(f"cross-pack import in {pack}.py: from .{node.module}")
                if node.module and node.module.startswith("nullmesh.packs"):
                    raise AssertionError(f"cross-pack import in {pack}.py: {node.module}")
                assert node.module not in ("numpy", "PIL", "cv2", "scipy"), node.module
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("nullmesh.packs"), alias.name
                    assert alias.name.split(".")[0] not in ("numpy", "PIL", "cv2", "scipy"), alias.name

        importlib.import_module(f"nullmesh.packs.{pack}")
        actual = {
            n: (c.kind, c.takes)
            for n, c in registry.COMMANDS.items()
            if c.fn.__module__ == f"nullmesh.packs.{pack}"
        }
        assert actual == expected, f"mismatch in {pack}: {actual} vs {expected}"
        total += len(expected)
    assert total == 67


# --- Primitives (5) ---

def test_primitives_all_5_commands(geom_packs):
    s = Session()
    _eval_ok(
        s,
        'add_box(2, 3, 4, x=1, y=2, z=3, name="b") '
        '| add_cylinder(0.5, 2.0, smooth=False, x=-2, name="c") '
        '| add_sphere(0.8, kind="uv", x=5, name="suv") '
        '| add_sphere(0.8, kind="ico", subdivisions=2, x=8, name="sico") '
        '| add_torus(major_radius=1.2, minor_radius=0.3, major_segments=32, minor_segments=16, x=-5, name="tor") '
        '| add_plane(width=4, depth=6, segments_x=4, segments_y=6, thickness=0.2, z=-2, name="pl")',
    )
    _check_all_watertight(s)
    lo, hi = s.state.scene.bounds("b")
    assert [hi[i] - lo[i] for i in range(3)] == pytest.approx([2, 3, 4])
    assert [(lo[i] + hi[i]) * 0.5 for i in range(3)] == pytest.approx([1, 2, 3])
    c_mass = json.loads(s.state.scene.part_mass_json("c"))
    assert c_mass["face_count"] < 100  # faceted smooth=False default 12 segs
    ico_mass = json.loads(s.state.scene.part_mass_json("sico"))
    assert ico_mass["face_count"] == 20 * (4**2)
    assert ico_mass["volume"] == pytest.approx(4 / 3 * math.pi * 0.8**3, rel=0.06)
    tor_mass = json.loads(s.state.scene.part_mass_json("tor"))
    assert tor_mass["volume"] == pytest.approx(2 * math.pi**2 * 1.2 * 0.3**2, rel=0.05)
    pl_mass = json.loads(s.state.scene.part_mass_json("pl"))
    assert pl_mass["volume"] == pytest.approx(4 * 6 * 0.2, rel=1e-4)

    # Flat subdivided plane sheet (thickness=0).
    sf = Session()
    _eval_ok(sf, 'add_plane(width=5, depth=3, segments_x=5, segments_y=3, name="sheet")')
    m = sf.state.scene.get_mesh("sheet")
    assert len(m["positions"]) == 6 * 4
    assert len(m["faces"]) == 5 * 3 * 2
    assert len(m["uvs"]) == len(m["positions"])

    # Validation errors.
    for bad in (
        "add_box(True, 1, 1)",
        "add_box(-1, 1, 1)",
        'add_sphere(1, kind="cube")',
        "add_torus(1.0, 1.0)",
        "add_plane(4, 4, segments_x=0)",
        "add_plane(4, 4, thickness=-0.1)",
    ):
        assert not Session().eval(bad)["ok"], bad


# --- Modeling (10) ---

def test_modeling_all_10_commands_and_nested_pipes(geom_packs):
    s = Session()
    r = _eval_ok(
        s,
        'add_box(2, 2, 2, name="base") '
        '| bevel_edges("base", width=0.1, segments=2, angle_deg=30) '
        '| shell_mesh("base", thickness=0.15, open="top")',
    )
    assert r["outputs"][0]["beveled_edges"] > 0
    _check_all_watertight(s, "base")

    # Booleans both top-level and inside nested shape expressions.
    sb = Session()
    rb = _eval_ok(
        sb,
        'add_box(4, 4, 2, name="blk") '
        '| boolean_cut("blk", add_cylinder(0.8, 4)) '
        '| boolean_union("blk", add_box(1, 1, 1), face="top") '
        '| boolean_intersect("blk", add_box(3.5, 3.5, 4))',
    )
    assert len(rb["outputs"]) == 3
    assert rb["outputs"][0]["volume_after"] < rb["outputs"][0]["volume_before"]
    assert rb["outputs"][1]["volume_after"] > rb["outputs"][1]["volume_before"]
    assert rb["outputs"][2]["volume_after"] < rb["outputs"][1]["volume_after"]
    _check_all_watertight(sb, "blk")

    # Nested modifier pipes without explicit target.
    sn = Session()
    _eval_ok(
        sn,
        'group(add_box(2, 2, 2) | shell_mesh(0.1, open="top") | boolean_cut(add_cylinder(0.5, 4)), name="n")',
    )
    _check_all_watertight(sn)

    # Linear & radial arrays + mirror.
    sa = Session()
    _eval_ok(sa, 'add_box(1, 1, 1, name="it") | array_linear("it", axis="x", count=3, spacing=2.0)')
    assert sa.state.scene.names("all") == ["it.1", "it.2", "it.3"]
    b1, _ = sa.state.scene.bounds("it.1")
    b3, _ = sa.state.scene.bounds("it.3")
    assert b3[0] - b1[0] == pytest.approx(4.0)

    sr = Session()
    _eval_ok(sr, 'add_box(0.5, 0.5, 1, name="p") | array_radial("p", count=4, radius=2.0, axis="z")')
    assert len(sr.state.scene.names("all")) == 4
    centers = []
    for n in sr.state.scene.names("all"):
        lo, hi = sr.state.scene.bounds(n)
        centers.append(((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5))
    assert all(math.hypot(cx, cy) == pytest.approx(2.0, abs=1e-4) for cx, cy in centers)

    sm = Session()
    _eval_ok(sm, 'add_box(1, 1, 1, x=2, name="m") | mirror_mesh("m", axis="x", at=0.0, keep=True)')
    assert len(sm.state.scene.names("all")) == 2
    _check_all_watertight(sm)

    # Subdivide smooth + decimate mesh.
    sd = Session()
    _eval_ok(sd, 'add_sphere(1.0, segments=24, name="sp")')
    f_orig = json.loads(sd.state.scene.part_mass_json("sp"))["face_count"]
    r_sub = _eval_ok(sd, 'subdivide_smooth("sp", levels=1)')["outputs"][0]
    assert r_sub["faces_after"] > f_orig
    r_dec = _eval_ok(sd, 'decimate_mesh("sp", ratio=0.4)')["outputs"][0]
    assert r_dec["faces_after"] < r_sub["faces_after"]
    _check_all_watertight(sd, "sp")

    # Validation.
    assert not Session().eval('add_box(1,1,1,name="x") | bevel_edges("x", segments=True)')["ok"]
    assert not Session().eval('add_box(1,1,1,name="x") | decimate_mesh("x", ratio=1.5)')["ok"]
    assert not Session().eval('add_box(1,1,1,name="x") | array_linear("x", spacing=0)')["ok"]


# --- Deform (10) ---

def test_deform_all_10_commands(geom_packs):
    s = Session()
    _eval_ok(s, 'add_box(1, 1, 4, name="bar")')
    orig_pos = s.state.scene.get_mesh("bar")["positions"]
    _eval_ok(s, 'bend_mesh("bar", angle_deg=35, axis="z", bend_axis="x")')
    assert s.state.scene.get_mesh("bar")["positions"] != orig_pos
    _eval_ok(s, 'twist_mesh("bar", angle_deg=60, axis="z")')
    _eval_ok(s, 'taper_mesh("bar", factor=0.5, axis="z")')
    _eval_ok(s, 'displace_noise("bar", amplitude=0.05, scale=2.0, octaves=2, seed=7)')
    _check_all_watertight(s, "bar")

    # Voronoi fracture.
    sf = Session()
    _eval_ok(sf, 'add_box(2, 2, 2, name="rock")')
    rf = _eval_ok(sf, 'fracture_voronoi("rock", chunks=5, seed=9, gap=0.02)')["outputs"][0]
    assert rf["chunks"] >= 2
    _check_all_watertight(sf)

    # Remesh voxel.
    sv = Session()
    rv = _eval_ok(sv, 'add_box(1, 1, 1, name="vx") | remesh_voxel("vx", resolution=12)')["outputs"][0]
    assert rv["watertight"] is True
    assert rv["faces_after"] > 12

    # Greebles & wireframe.
    sg = Session()
    rg = _eval_ok(
        sg,
        'add_box(2, 2, 1, name="hull") '
        '| add_greebles("hull", count=12, face="top", seed=5) '
        '| add_wireframe("hull", radius=0.03, segments=6, name="wf")',
    )
    assert rg["outputs"][0]["count"] == 12
    assert "wf" in sg.state.scene.names("all")
    _check_all_watertight(sg)
    # Deterministic seed check.
    sg2 = Session()
    _eval_ok(sg2, 'add_box(2, 2, 1, name="hull") | add_greebles("hull", count=12, face="top", seed=5)')
    assert sg.state.scene.bounds("hull_greebles") == sg2.state.scene.bounds("hull_greebles")

    # Pipes & cables.
    sp = Session()
    _eval_ok(
        sp,
        'add_pipes(points=[(0,0,0),(1,0,0),(1,0,1),(2,0.5,1)], radius=0.05, flanges=True, name="pipe1") '
        '| add_cables(start=(0,1,1), end=(2,1,1), sag=0.35, radius=0.02, count=2, name="cab")',
    )
    _check_all_watertight(sp)
    lo_c, hi_c = sp.state.scene.bounds("cab")
    assert lo_c[2] < 0.72 and hi_c[2] > 0.99  # genuinely sags below anchors

    # Validation.
    assert not Session().eval('add_box(1,1,1,name="a") | bend_mesh("a", axis="x", bend_axis="x")')["ok"]
    assert not Session().eval('add_pipes(points=[(0,0,0),(0,0,0)])')["ok"]
    assert not Session().eval('add_cables(sag=-0.1)')["ok"]


# --- CAD (16: 4 existing + 12 new) ---

def test_cad_all_16_commands(geom_packs):
    s = Session()
    _eval_ok(
        s,
        'units("mm") '
        '| add_enclosure(40, 30, name="enc") '
        '| add_gear(18, bore=4, x=70, name="g1") '
        '| add_standoff(8, x=-40, name="so1") '
        '| add_bolt(diameter=6, length=18, head="hex", threaded=True, x=-60, name="bh") '
        '| add_bolt(diameter=6, length=18, head="socket", threaded=True, x=-80, name="bs") '
        '| add_spring(radius=8, wire_radius=1.2, pitch=5, turns=4, x=110, name="spr") '
        '| add_bearing(outer_diameter=22, inner_diameter=8, width=7, balls=8, x=145, name="brg") '
        '| add_rib_support(width=18, height=18, thickness=4, fillet=2, x=-110, name="rib") '
        '| add_hinge(width=32, leaf_length=16, thickness=3, pin_diameter=4, knuckles=3, angle_deg=25, x=0, y=60, name="hng") '
        '| add_snap_clip(length=16, width=6, thickness=2, hook_depth=2, hook_height=3, x=45, y=60, name="clip") '
        '| add_knurling(radius=10, height=16, pattern="diamond", x=80, y=60, name="kn_d") '
        '| add_knurling(radius=10, height=16, pattern="straight", x=115, y=60, name="kn_s")',
    )
    _check_all_watertight(s)
    # Bearing and hinge internal collisions must be zero.
    cols = json.loads(s.state.scene.check_collisions_json())
    brg_cols = [c for c in cols if c["a"].startswith("brg.") and c["b"].startswith("brg.")]
    hng_cols = [c for c in cols if c["a"].startswith("hng.") and c["b"].startswith("hng.")]
    assert brg_cols == [], brg_cols
    assert hng_cols == [], hng_cols

    # Ensure threaded bolt has richer mesh than unthreaded cylinder bolt.
    sb = Session()
    _eval_ok(sb, 'add_bolt(diameter=6, length=18, threaded=True, name="t") | add_bolt(diameter=6, length=18, threaded=False, x=20, name="nt")')
    assert json.loads(sb.state.scene.part_mass_json("t"))["vertex_count"] > json.loads(sb.state.scene.part_mass_json("nt"))["vertex_count"]

    # Hex vent grille + screw hole modifiers (countersunk & counterbored).
    sv = Session()
    _eval_ok(
        sv,
        'units("mm") | add_box(60, 40, 6, name="plate") '
        '| boolean_cut("plate", add_vent_grille(26, 18, slot=2.0, depth=10, pattern="hex"), face="top", pos=[-12, 0]) '
        '| add_screw_hole("plate", diameter=4, style="countersunk", face="top", pos=[18, 8]) '
        '| add_screw_hole("plate", diameter=4, style="counterbored", face="top", pos=[18, -8])',
    )
    _check_all_watertight(sv, "plate")
    assert json.loads(sv.state.scene.part_mass_json("plate"))["volume"] < 60 * 40 * 6

    # Existing 4 legacy names still work identically.
    sl = Session()
    _eval_ok(
        sl,
        'units("mm") | enclosure(40, 30, name="c") '
        '| gear(16, name="lg") | translate("lg", x=60) | standoff(6, name="ls") | translate("ls", x=-40) '
        '| boolean_cut("c.lid", vent_grille(20, 12), face="top")',
    )
    _check_all_watertight(sl)

    # Validation.
    assert not Session().eval('add_bolt(head="square")')["ok"]
    assert not Session().eval('add_spring(radius=5, wire_radius=1, pitch=1.5)')["ok"]
    assert not Session().eval('add_knurling(pattern="wave")')["ok"]
    assert not Session().eval('add_vent_grille(20, 10, pattern="stars")')["ok"]


# --- Arch (12: 6 existing + 6 new) ---

def test_arch_all_12_commands(geom_packs):
    s = Session()
    _eval_ok(
        s,
        'add_wall(width=6, height=3, thickness=0.25, name="w") '
        '| cut_window("w", pos=(-1.6, 0), width=1.1, height=1.1, sill=0.9, frame=True) '
        '| cut_doorway("w", pos=(1.3, 0), width=0.95, height=2.1, frame=True, door=True, door_angle_deg=35) '
        '| add_staircase(steps=8, style="spiral", radius=1.2, total_angle_deg=270, pos=(8, 0, 0), name="spiral") '
        '| add_city_block(width=12, depth=12, buildings=4, seed=11, name="blk") '
        '| add_road(length=14, width=5, curve_angle_deg=45, markings=True, pos=(0, -10, 0), name="crd") '
        '| add_arch(width=3.2, height=4.0, style="classical", pos=(-8, 0, 0), name="a_cl") '
        '| add_arch(width=3.2, height=4.4, style="gothic", pos=(-13, 0, 0), name="a_go") '
        '| add_arch(width=3.2, height=3.8, style="modern", pos=(-18, 0, 0), name="a_mo") '
        '| add_roof(width=6, depth=8, height=2.4, style="gable", pos=(0, 12, 0), name="r_g") '
        '| add_roof(width=6, depth=8, height=2.4, style="hip", pos=(10, 12, 0), name="r_h") '
        '| add_roof(width=6, depth=8, height=2.4, style="flat", pos=(20, 12, 0), name="r_f") '
        '| add_roof(width=6, depth=6, height=3.0, style="dome", pos=(30, 12, 0), name="r_d") '
        '| add_column(height=4, radius=0.3, style="fluted", pos=(-4, 8, 0), name="c_fl") '
        '| add_column(height=4, radius=0.3, style="cylinder", pos=(-7, 8, 0), name="c_cy") '
        '| add_column(height=4, radius=0.3, style="square", pos=(-10, 8, 0), name="c_sq") '
        '| add_balcony(width=3.2, depth=1.4, balusters=8, brackets=True, pos=(14, 0, 3), name="bal") '
        '| add_room_shell(width=5, depth=4, height=2.8, pos=(-25, 12, 0), name="room") '
        '| add_fence(length=6, height=1.2, style="picket", pos=(0, 22, 0), name="f_p") '
        '| add_fence(length=6, height=1.2, style="chain_link", pos=(10, 22, 0), name="f_cl") '
        '| add_fence(length=6, height=1.2, style="concrete", pos=(20, 22, 0), name="f_co")',
    )
    _check_all_watertight(s)
    assert any(n.startswith("w_door_frame.") for n in s.state.scene.names("all"))
    assert "w_door" in s.state.scene.names("all")
    assert any(n.startswith("crd.mark_") for n in s.state.scene.names("all"))
    assert {"room.floor", "room.ceiling", "room.wall_front", "room.wall_back", "room.wall_left", "room.wall_right"}.issubset(
        set(s.state.scene.names("room"))
    )
    # Check room shell has zero internal collisions.
    cols = json.loads(s.state.scene.check_collisions_json())
    room_cols = [c for c in cols if c["a"].startswith("room.") and c["b"].startswith("room.")]
    assert room_cols == [], room_cols

    # Negative curve angle road + rotated curved road markings sit directly over the road deck.
    sneg = Session()
    _eval_ok(
        sneg,
        'add_road(length=14, width=5, curve_angle_deg=-40, name="neg_rd") '
        '| add_road(length=14, width=5, curve_angle_deg=45, angle_deg=60, markings=True, pos=(20, 0, 0), name="rot_rd") '
        '| add_staircase(steps=5, width=1.0, rise=0.2, run=0.3, style="straight", pos=(-10, 0, 0), name="st_str")',
    )
    _check_all_watertight(sneg)
    for nm in sneg.state.scene.names("rot_rd"):
        if nm.startswith("rot_rd.mark_"):
            mlo, mhi = sneg.state.scene.bounds(nm)
            mcx, mcy = (mlo[0] + mhi[0]) * 0.5, (mlo[1] + mhi[1]) * 0.5
            hit = sneg.state.scene.raycast_surface_z("rot_rd.surface", mcx, mcy)
            assert hit is not None and abs(hit[0] - 0.1) < 1e-3, (nm, hit)

    # Validation.
    assert not Session().eval('add_arch(style="baroque")')["ok"]
    assert not Session().eval('add_roof(style="pyramid")')["ok"]
    assert not Session().eval('add_column(style="hex")')["ok"]
    assert not Session().eval('add_fence(style="laser")')["ok"]
    assert not Session().eval('add_staircase(style="escher")')["ok"]


# --- Layout (14: 6 existing + 8 new) & Caveat #1 ---

def test_layout_all_14_commands_and_distance_mm(geom_packs, tmp_path):
    s = Session()
    _eval_ok(
        s,
        'add_box(1, 1, 1, x=0, y=0, z=4, name="a") '
        '| add_box(1, 1, 2, x=4, y=2, z=6, name="b") '
        '| add_box(1, 1, 1, x=10, y=-1, z=1, name="c") '
        '| snap_to_floor("a", z=0) '
        '| align_objects(["a", "b", "c"], axis="z", align="min") '
        '| distribute_evenly(["a", "b", "c"], axis="x", mode="centers")',
    )
    for n in ("a", "b", "c"):
        assert s.state.scene.bounds(n)[0][2] == pytest.approx(0.0, abs=1e-6)
    cx_a = sum(b[0] for b in s.state.scene.bounds("a")) * 0.5
    cx_b = sum(b[0] for b in s.state.scene.bounds("b")) * 0.5
    cx_c = sum(b[0] for b in s.state.scene.bounds("c")) * 0.5
    assert cx_b == pytest.approx((cx_a + cx_c) * 0.5, abs=1e-6)

    # measure_clearance includes distance_mm alongside unchanged distance.
    clr = _eval_ok(s, 'measure_clearance("a", "b")')["outputs"][0]
    assert clr["distance_mm"] == pytest.approx(clr["distance"] * 1000.0, rel=1e-6)

    smm = Session()
    _eval_ok(smm, 'units("mm") | add_box(2,2,2,name="p") | add_box(2,2,2,x=5,name="q")')
    clrm = _eval_ok(smm, 'measure_clearance("p", "q")')["outputs"][0]
    assert clrm["distance"] == pytest.approx(3.0, abs=1e-5)
    assert clrm["distance_mm"] == pytest.approx(3.0, abs=1e-5)

    # distribute_evenly gaps mode, center_pivot, match_scale, group_objects, instance_clone.
    _eval_ok(
        s,
        'distribute_evenly(["a", "b", "c"], axis="x", mode="gaps") '
        '| center_pivot("a", mode="bottom") '
        '| match_scale("c", "b", axis="z", uniform=True) '
        '| group_objects(["a", "b"], name="pair") '
        '| instance_clone("a", name="a_inst", x=0, y=5, z=0)',
    )
    meta_a = s.state.scene.get_part_meta("a")
    meta_inst = s.state.scene.get_part_meta("a_inst")
    assert meta_a["pivot"][2] == pytest.approx(0.0, abs=1e-6)
    assert meta_a["parent"] == "pair"
    assert s.state.scene.get_part_meta("b")["parent"] == "pair"
    assert meta_inst["instance_of"] == "a"
    assert meta_inst["shared_refs"] >= 2
    assert meta_a["shared_refs"] >= 2
    lo_b, hi_b = s.state.scene.bounds("b")
    lo_c, hi_c = s.state.scene.bounds("c")
    assert (hi_c[2] - lo_c[2]) == pytest.approx(hi_b[2] - lo_b[2], abs=1e-5)

    # place_on_surface on sloped wedge surface aligns normal & seats flush.
    sp = Session()
    _eval_ok(
        sp,
        'add_box(6, 6, 1, name="slab") | rotate("slab", y=20) '
        '| add_box(0.5, 0.5, 1.0, name="peg") '
        '| place_on_surface("peg", "slab", x=0, y=0, align_normal=True)',
    )
    hit_z, hit_n = sp.state.scene.raycast_surface_z("slab", 0.0, 0.0)
    assert hit_n[0] > 0.2  # genuinely sloped
    peg_mesh = sp.state.scene.get_mesh("peg")
    assert any(abs(p[2] - hit_z) < 0.15 for p in peg_mesh["positions"])

    # wrap_on_curve conforms vertices smoothly along 3D Catmull-Rom curve.
    sw = Session()
    _eval_ok(sw, 'add_plane(width=6, depth=0.6, segments_x=16, segments_y=2, thickness=0.2, name="strip")')
    orig_w = sw.state.scene.get_mesh("strip")["positions"]
    rw = _eval_ok(
        sw,
        'wrap_on_curve("strip", points=[(0,0,0),(2,1.2,0),(4,-0.8,0.5),(6,0,0)], axis="x")',
    )["outputs"][0]
    assert rw["vertices_modified"] == len(orig_w)
    new_w = sw.state.scene.get_mesh("strip")["positions"]
    assert new_w != orig_w
    assert max(p[1] for p in new_w) > 0.8 and min(p[1] for p in new_w) < -0.4

    # auto_reframe & stack_vertical & check_collision.
    _eval_ok(s, 'stack_vertical("c", on="a", gap=0.25) | auto_reframe("all")')
    col = _eval_ok(s, 'check_collision("all")')["outputs"][0]
    assert col["type"] == "collision_check"


def test_caveat1_export_blueprint_views_forwarding(geom_packs, tmp_path):
    s = Session()
    _eval_ok(s, 'add_box(2, 1.5, 1, name="widget")')

    # Single view passed as string.
    p_single = tmp_path / "single.svg"
    meta_s = _eval_ok(s, f'export_blueprint("{p_single}", views="front")')["outputs"][0]
    assert meta_s["views"] == ["FRONT"]
    svg_s = p_single.read_text(encoding="utf-8")
    assert ET.fromstring(svg_s).tag.endswith("svg")
    assert "FRONT" in svg_s
    assert "RIGHT" not in svg_s and "ISO" not in svg_s

    # Subset passed as list with mixed case.
    p_sub = tmp_path / "subset.svg"
    meta_sub = _eval_ok(s, f'export_blueprint("{p_sub}", views=["top", "Back", "left"], scale=10.0)')["outputs"][0]
    assert meta_sub["views"] == ["TOP", "BACK", "LEFT"]
    svg_sub = p_sub.read_text(encoding="utf-8")
    for panel in ("TOP", "BACK", "LEFT"):
        assert panel in svg_sub
    assert "FRONT" not in svg_sub and "ISO" not in svg_sub

    # Default 4 views.
    p_def = tmp_path / "default.svg"
    meta_def = _eval_ok(s, f'export_blueprint("{p_def}")')["outputs"][0]
    assert meta_def["views"] == ["FRONT", "RIGHT", "TOP", "ISO"]

    # Invalid/empty/duplicate/wrong-type views and bad scale rejected cleanly.
    for bad_views in ('""', "[]", '["front", "FRONT"]', '["diagonal"]', "123", '[""]'):
        res = s.eval(f'export_blueprint("{tmp_path / "bad.svg"}", views={bad_views})')
        assert not res["ok"], f"expected failure for views={bad_views}: {res}"
    for bad_scale in ("0", "-2", "True"):
        res = s.eval(f'export_blueprint("{tmp_path / "bad.svg"}", scale={bad_scale})')
        assert not res["ok"], f"expected failure for scale={bad_scale}: {res}"
