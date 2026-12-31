"""Comprehensive unit, DSL, Caveat #2, motion, exporter, and isolation tests for P6-M3 (66 pack commands)."""

from __future__ import annotations

import importlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from nullmesh import jobs, motion, registry
from nullmesh._nullmesh import Scene
from nullmesh.dsl import Session

PACK_EXPECTATIONS = {
    "nature": [
        "add_terrain", "scatter_on_surface", "scatter_asset", "add_puddles", "add_moss", "add_rubble",
        "add_vines", "add_grass_cracks", "add_rain_streaks", "add_snow_cover", "add_dust_layer", "add_cracks",
    ],
    "organic": [
        "add_tree", "add_rock", "add_water_plane", "add_river_path", "add_sand_dunes",
        "add_crystals", "add_mushrooms", "add_coral", "add_ice_sheet", "add_starfield",
    ],
    "physics": [
        "add_wind_field", "add_gravity_well", "sim_liquid_splash", "sim_soft_body", "sim_rope_chain",
        "sim_shatter_impact", "sim_buoyancy", "sim_pile_drop", "sim_cloth_tear", "bake_sim_frame",
    ],
    "animation": [
        "dolly_zoom", "animate_float", "drop_physics", "cloth_drape",
    ],
    "rigging": [
        "add_mannequin", "auto_rig", "set_pose", "look_at", "add_ik_chain",
        "animate_walk", "animate_breathe", "add_fur_shell", "pin_cloth", "mirror_pose",
    ],
    "mograph": [
        "exploded_view", "add_text_3d", "add_callout_label", "add_dimension_line", "add_grid_floor",
        "add_bar_chart_3d", "add_radar_sweep", "add_glitch_slice", "add_kinetic_wave",
        "add_bounding_box_hud", "add_orbit_rings",
    ],
    "pipeline": [
        "batch_variants", "swap_asset", "randomize_seed", "bake_lighting", "compress_glb",
        "export_usd", "export_fbx", "render_alpha_sticker", "save_checkpoint", "diff_scenes",
        "load_checkpoint",
    ],
}

ALL_66 = [(pack, cmd) for pack, cmds in PACK_EXPECTATIONS.items() for cmd in cmds]


@pytest.fixture
def sim_registry(monkeypatch):
    """Register all P6-M3 + pipeline Phase 7 pack commands into registry.PACKS."""
    for pack, cmd in ALL_66:
        monkeypatch.setitem(registry.PACKS, cmd, pack)
        importlib.import_module(f"nullmesh.packs.{pack}")
    return registry.PACKS


def _eval_ok(session: Session, pipeline: str, **kwargs) -> dict:
    res = session.eval(pipeline, **kwargs)
    assert res["ok"], f"Pipeline failed: {pipeline}\nResult: {res}"
    return res


def _read_png_ihdr(path: Path) -> tuple[int, int, int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w = int.from_bytes(data[16:20], "big")
    h = int.from_bytes(data[20:24], "big")
    bit_depth = data[24]
    color_type = data[25]
    return w, h, bit_depth, color_type


# ---------------------------------------------------------------------------
# 1. Manifest Integrity, Module Ownership & Zero Cross-Pack Imports
# ---------------------------------------------------------------------------

def test_all_66_commands_module_ownership_and_count(sim_registry):
    assert len(ALL_66) == 68  # 66 Phase 6 + load_checkpoint (Phase 7) + scatter_asset (v0.1.1)
    for pack, expected in PACK_EXPECTATIONS.items():
        importlib.import_module(f"nullmesh.packs.{pack}")
        actual = {
            name
            for name, cmd in registry.COMMANDS.items()
            if cmd.fn.__module__ == f"nullmesh.packs.{pack}"
        }
        assert actual == set(expected), f"{pack} mismatch: extra={actual - set(expected)} missing={set(expected) - actual}"


@pytest.mark.parametrize("pack", sorted(PACK_EXPECTATIONS.keys()))
def test_zero_cross_pack_imports_isolated_subprocess(pack):
    code = f"""
import importlib, sys
importlib.import_module("nullmesh.packs.{pack}")
loaded = sorted(
    m.split(".")[-1]
    for m in sys.modules
    if m.startswith("nullmesh.packs.") and m != "nullmesh.packs"
)
print(",".join(loaded))
assert loaded == ["{pack}"], f"unexpected cross-pack imports: {{loaded}}"
assert "numpy" not in sys.modules
assert "PIL" not in sys.modules
assert "cv2" not in sys.modules
assert "scipy" not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{pack} import check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Caveat #2 — jobs.py Stale PID Detection for queued + running
# ---------------------------------------------------------------------------

def _spawn_dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=10)
    return proc.pid


def test_jobs_caveat2_queued_stale_pid_and_grace_period(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path))
    dead_pid = _spawn_dead_pid()
    jroot = tmp_path / "jobs"

    # Case A: queued job with dead pid directly in status.json -> failed immediately.
    ja = jroot / "queued_dead_inline"
    ja.mkdir(parents=True)
    (ja / "worker.log").write_text("early exit boom\n", encoding="utf-8")
    (ja / "status.json").write_text(
        json.dumps(
            {
                "ok": True,
                "job_id": "queued_dead_inline",
                "status": "queued",
                "pid": dead_pid,
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        ),
        encoding="utf-8",
    )
    sa = jobs.job_status("queued_dead_inline")
    assert sa["status"] == "failed"
    assert "early exit boom" in sa["error"]

    # Case B: queued job with pid=None in status.json and dead pid in worker.pid -> failed.
    jb = jroot / "queued_dead_pidfile"
    jb.mkdir(parents=True)
    (jb / "worker.log").write_text("died before running\n", encoding="utf-8")
    (jb / "worker.pid").write_text(f"{dead_pid}\n", encoding="utf-8")
    (jb / "status.json").write_text(
        json.dumps(
            {
                "ok": True,
                "job_id": "queued_dead_pidfile",
                "status": "queued",
                "pid": None,
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        ),
        encoding="utf-8",
    )
    sb = jobs.job_status("queued_dead_pidfile")
    assert sb["status"] == "failed"
    assert "died before running" in sb["error"]

    # Case C: queued job with pid=None past 5s grace period -> failed.
    jc = jroot / "queued_stale_none"
    jc.mkdir(parents=True)
    old_ts = (datetime.now(timezone.utc) - timedelta(seconds=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (jc / "status.json").write_text(
        json.dumps(
            {
                "ok": True,
                "job_id": "queued_stale_none",
                "status": "queued",
                "pid": None,
                "created_at": old_ts,
            }
        ),
        encoding="utf-8",
    )
    sc = jobs.job_status("queued_stale_none")
    assert sc["status"] == "failed"
    assert "grace period" in sc["error"]

    # Case D: fresh queued job with pid=None inside grace period -> NOT falsely failed.
    jd = jroot / "queued_fresh_none"
    jd.mkdir(parents=True)
    fresh_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (jd / "status.json").write_text(
        json.dumps(
            {
                "ok": True,
                "job_id": "queued_fresh_none",
                "status": "queued",
                "pid": None,
                "created_at": fresh_ts,
            }
        ),
        encoding="utf-8",
    )
    sd = jobs.job_status("queued_fresh_none")
    assert sd["status"] == "queued"

    # Case E: running job with pid=None or bool fails immediately.
    je = jroot / "running_bool_pid"
    je.mkdir(parents=True)
    (je / "status.json").write_text(
        json.dumps(
            {
                "ok": True,
                "job_id": "running_bool_pid",
                "status": "running",
                "pid": True,
                "created_at": fresh_ts,
            }
        ),
        encoding="utf-8",
    )
    se = jobs.job_status("running_bool_pid")
    assert se["status"] == "failed"


def test_submit_job_persists_worker_pid_file(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path))
    sub = jobs.submit_job(scene_id=None, steps=[], pipeline="box(1, 1, 1)")
    pid_file = tmp_path / "jobs" / sub["job_id"] / "worker.pid"
    assert pid_file.is_file()
    pid_val = int(pid_file.read_text(encoding="utf-8").strip())
    assert pid_val > 0
    deadline = time.time() + 10.0
    while time.time() < deadline:
        st = jobs.job_status(sub["job_id"])
        if st["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert st["status"] == "done"


# ---------------------------------------------------------------------------
# 3. motion.py — spring easing + all 6 new track types
# ---------------------------------------------------------------------------

def test_motion_spring_easing_and_new_tracks(sim_registry):
    assert "spring" in motion.EASING_CURVES
    assert motion.ease(0.0, "spring") == pytest.approx(0.0)
    assert motion.ease(1.0, "spring") == pytest.approx(1.0)
    peak = max(motion.ease(i / 40.0, "spring") for i in range(41))
    assert peak > 1.05, "spring easing should overshoot before settling at 1.0"

    s = Session()
    _eval_ok(
        s,
        'add_mannequin(height=1.75, name="hero") '
        '| dolly_zoom(target="hero", start_focal_mm=30.0, end_focal_mm=90.0) '
        '| animate_float(target="hero.head", amplitude=0.2, cycles=1.0, axis="z") '
        '| animate_walk(target="hero", distance=3.0, axis="y", steps=2, swing_deg=30.0) '
        '| animate_breathe(target="hero", amplitude=0.06, cycles=1.0)',
    )
    f0 = motion.evaluate_frame_scene(s.state, 0.0)
    f_mid = motion.evaluate_frame_scene(s.state, 0.25)
    f1 = motion.evaluate_frame_scene(s.state, 1.0)

    p0 = json.loads(f0.scene.export_render_payload_json())["camera"]
    p1 = json.loads(f1.scene.export_render_payload_json())["camera"]
    assert p0["focal_length_mm"] == pytest.approx(30.0, abs=0.2)
    assert p1["focal_length_mm"] == pytest.approx(90.0, abs=0.2)
    d0 = math.dist(p0["eye"], p0["target"])
    d1 = math.dist(p1["eye"], p1["target"])
    # Constant vertical subject framing: dist / focal_length_mm stays proportional.
    assert (d1 / p1["focal_length_mm"]) == pytest.approx(d0 / p0["focal_length_mm"], rel=0.05)

    # Walk translated hero forward along Y and head bobbed/floated.
    lo0, hi0 = f0.scene.bounds("hero.pelvis")
    lo1, hi1 = f1.scene.bounds("hero.pelvis")
    assert (lo1[1] - lo0[1]) == pytest.approx(3.0, abs=0.05)
    head0 = f0.scene.bounds("hero.head")
    head_m = f_mid.scene.bounds("hero.head")
    assert head_m[0][2] != pytest.approx(head0[0][2], abs=1e-3)

    # Breathe scaled torso X/Y at quarter cycle.
    t0 = f0.scene.bounds("hero.torso")
    tm = f_mid.scene.bounds("hero.torso")
    assert (tm[1][0] - tm[0][0]) > (t0[1][0] - t0[0][0]) + 1e-3

    # Camera shake via motion dict.
    s.state.motion["camera_shake"] = {"amp": 0.15, "freq": 2.3, "seed": 7}
    sk_a = json.loads(motion.evaluate_frame_scene(s.state, 0.12).scene.get_lookdev_json())["camera"]
    sk_b = json.loads(motion.evaluate_frame_scene(s.state, 0.43).scene.get_lookdev_json())["camera"]
    assert sk_a["shake_offset"] != sk_b["shake_offset"]
    assert any(abs(v) > 1e-4 for v in sk_a["shake_offset"])

    # Camera shake fallback via lookdev camera shake_amp.
    s2 = Session()
    _eval_ok(s2, 'box(1, 1, 1, name="b")')
    s2.state.scene.set_camera_ext(json.dumps({"shake_amp": 0.1, "shake_freq": 1.8, "shake_seed": 3}))
    sk2 = json.loads(motion.evaluate_frame_scene(s2.state, 0.31).scene.get_lookdev_json())["camera"]
    assert any(abs(v) > 1e-4 for v in sk2["shake_offset"])

    # Kinetic wave evaluation moves tiles in Z.
    sw = Session()
    _eval_ok(sw, 'add_kinetic_wave(count_x=4, count_y=4, amplitude=0.3, cycles=1.0, name="kw")')
    w0 = sw.state.scene.bounds("kw.t_0_0")
    wf = motion.evaluate_frame_scene(sw.state, 0.25).scene.bounds("kw.t_0_0")
    assert wf[0][2] != pytest.approx(w0[0][2], abs=1e-3)


# ---------------------------------------------------------------------------
# 4. Pack Tests — All 66 Commands via DSL
# ---------------------------------------------------------------------------

def test_nature_all_11_commands(sim_registry):
    s = Session()
    res = _eval_ok(
        s,
        'add_terrain(size=8.0, height=1.2, resolution=12, name="terr") '
        '| scatter_on_surface("terr", cone(0.2, 0.8), density=0.1, seed=3) '
        '| add_puddles(target="terr", count=2, seed=4) '
        '| add_moss(target="terr", count=3, seed=5) '
        '| add_rubble(target="terr", count=3, seed=6) '
        '| box(1.0, 1.0, 2.5, name="pillar") | translate("pillar", x=3.0, z=2.0) '
        '| add_vines(target="pillar", count=3, leaves=6, seed=7, name="ivy") '
        '| add_grass_cracks(target="terr", count=10, lines=2, seed=8, name="weeds") '
        '| add_rain_streaks(target="pillar", count=12, wetness=0.8, seed=9, name="rain") '
        '| add_snow_cover(target="pillar", amount=0.9, name="snow") '
        '| add_dust_layer(target="terr", amount=0.6) '
        '| add_cracks(target="terr", count=3, seed=10, name="cracks")',
    )
    assert res["outputs"][0]["placed"] >= 1
    pillar_mat = s.state.scene.get_mesh("pillar")["material"]
    assert pillar_mat["snow_amount"] == pytest.approx(0.9)
    assert pillar_mat["wetness"] == pytest.approx(0.8)
    terr_mat = s.state.scene.get_mesh("terr")["material"]
    assert terr_mat["dust_amount"] == pytest.approx(0.6)
    assert terr_mat["grime"] >= 0.35
    names = set(s.state.scene.names("all"))
    assert "ivy.stems" in names and "ivy.leaves" in names
    assert "weeds" in names and "rain" in names and "snow" in names and "cracks" in names

    # Validation rejects bool as int/float.
    bad = s.eval("add_vines(count=True)")
    assert not bad["ok"]


def test_organic_all_10_commands(sim_registry):
    s = Session()
    _eval_ok(
        s,
        'add_tree(style="pine", height=3.5, name="pine") '
        '| add_tree(style="oak", height=3.2, pos=(4, 0, 0), name="oak") '
        '| add_tree(style="dead", height=2.8, pos=(-4, 0, 0), name="dead") '
        '| add_rock(size=1.4, layered=True, pos=(2, 3, 0), name="boulder") '
        '| add_water_plane(size=6.0, z=-0.2, resolution=10, name="lake") '
        '| add_river_path(width=8.0, depth=10.0, resolution=12, name="riv") '
        '| add_sand_dunes(size=8.0, resolution=12, name="dune") '
        '| add_crystals(count=5, pos=(0, -3, 0), name="crys") '
        '| add_mushrooms(count=4, pos=(-2, 2, 0), name="shroom") '
        '| add_coral(style="branching", pos=(3, -2, 0), name="coral_b") '
        '| add_coral(style="lattice", pos=(5, -2, 0), name="coral_l") '
        '| add_ice_sheet(size=4.0, cracks=3, resolution=8, name="ice") '
        '| add_starfield(count=40, radius=30.0, name="stars")',
    )
    names = set(s.state.scene.names("all"))
    for req in ("pine.trunk", "pine.canopy", "oak.trunk", "dead.trunk", "boulder", "lake",
                "riv.bed", "riv.water", "dune", "crys", "shroom.caps", "coral_b", "coral_l",
                "ice.slab", "ice.cracks", "stars"):
        assert req in names, f"missing organic part {req}"
    ld = json.loads(s.state.scene.get_lookdev_json())
    assert ld["backdrop_mode"] == "starfield"


def test_physics_all_10_commands(sim_registry):
    s = Session()
    _eval_ok(
        s,
        'add_wind_field(direction=(1, 0, 0), strength=4.0, name="w1") '
        '| add_gravity_well(position=(0, 0, 2), strength=3.0, radius=8.0, attract=True, name="g1") '
        '| sim_liquid_splash(origin=(0, 0, 0), count=14, name="spl") '
        '| sphere(0.5, segments=12, name="gel") | sim_soft_body("gel", squish=0.35) '
        '| sim_rope_chain(start=(-1, 0, 2), end=(1, 0, 2), segments=10, style="rope", name="rp") '
        '| sim_rope_chain(start=(-1, 1, 2), end=(1, 1, 2), segments=8, style="chain", name="ch") '
        '| box(1.0, 1.0, 1.0, name="crate") | translate("crate", z=2.0) '
        '| sim_shatter_impact("crate", chunks=5, impulse=2.5, time_s=0.3, seed=5) '
        '| box(0.8, 0.8, 1.0, name="buoy") '
        '| sim_buoyancy("buoy", water_z=0.5, object_density=400.0, fluid_density=1000.0) '
        '| box(0.4, 0.4, 0.4, name="blk") '
        '| sim_pile_drop("blk", count=5, drop_height=1.5, spread=1.2, seed=9) '
        '| box(2.0, 2.0, 0.08, name="cloth") | translate("cloth", z=1.5) '
        '| sim_cloth_tear("cloth", cut_axis="x", gap=0.2, droop=0.15) '
        '| bake_sim_frame(frame=3, dt=0.05)',
    )
    extra = json.loads(s.state.scene.get_extra_json())
    assert len(extra["force_fields"]) == 2
    assert all(e["baked"] is True for e in extra["sim_state"])

    # Buoyancy: 400/1000 = 0.4 submerged below water_z=0.5 on height=1.0 -> lo_z around 0.1 (within wave tilt).
    blo, _ = s.state.scene.bounds("buoy")
    assert 0.0 <= blo[2] <= 0.25

    # Soft body actually squashed Z height < 1.0.
    glo, ghi = s.state.scene.bounds("gel")
    assert (ghi[2] - glo[2]) < 0.92


def test_animation_all_4_commands(sim_registry):
    s = Session()
    _eval_ok(
        s,
        'sphere(0.6, segments=16, name="ball") | translate("ball", z=0.6) '
        '| box(0.5, 0.5, 0.5, name="dropper") | translate("dropper", x=3.0, z=4.0) '
        '| drop_physics("dropper", ground_z=0.0) '
        '| box(2.0, 2.0, 0.04, name="sheet") | translate("sheet", z=1.35) '
        '| cloth_drape("sheet", over="ball", iterations=10, clearance=0.02) '
        '| dolly_zoom(target="ball", start_focal_mm=28.0, end_focal_mm=70.0) '
        '| animate_float(target="ball", amplitude=0.15)',
    )
    dlo, _ = s.state.scene.bounds("dropper")
    assert dlo[2] == pytest.approx(0.0, abs=1e-3)
    assert s.state.motion["dolly_zoom"]["end_focal_mm"] == pytest.approx(70.0)
    assert len(s.state.motion["float_tracks"]) == 1
    # Sheet should conform above ball top center (ball max z = 1.2).
    slo, shi = s.state.scene.bounds("sheet")
    assert shi[2] >= 1.2


def test_rigging_all_10_commands(sim_registry):
    s = Session()
    _eval_ok(
        s,
        'add_mannequin(height=1.8, pose="standing", name="man") '
        '| set_pose("man", "wave") '
        '| mirror_pose("man", axis="x") '
        '| look_at("man.head", point=(3.0, -4.0, 1.8)) '
        '| box(0.4, 0.4, 1.6, name="arm_mesh") | translate("arm_mesh", x=3.0, z=0.8) '
        '| auto_rig("arm_mesh", bones=3, axis="z") '
        '| add_ik_chain("arm_mesh", goal=(3.6, 0.2, 1.3), iterations=20) '
        '| add_fur_shell("man.torso", layers=3, length=0.04, name="vest_fur") '
        '| box(1.0, 1.0, 0.04, name="cape") | translate("cape", x=-2.5, z=1.0) '
        '| pin_cloth("cape", mode="front", threshold=0.15) '
        '| animate_walk("man", distance=2.0) '
        '| animate_breathe("man", amplitude=0.04)',
    )
    extra = json.loads(s.state.scene.get_extra_json())
    assert "arm_mesh" in extra["rigs"]
    assert extra["rigs"]["arm_mesh"]["ik_goal"] == [3.6, 0.2, 1.3]
    assert len(extra["pinned_cloth"]["cape"]) >= 1
    # mirror_pose flipped wave from right_arm (-145) to left_arm (+145).
    assert extra["poses"]["man"]["left_arm"][1] == pytest.approx(145.0)
    names = set(s.state.scene.names("all"))
    assert "vest_fur_L1" in names and "vest_fur_L3" in names


def test_mograph_all_11_commands(sim_registry):
    s = Session()
    _eval_ok(
        s,
        'box(0.8, 0.8, 0.8, name="p1") '
        '| box(0.8, 0.8, 0.8, name="p2") | translate("p2", z=0.5) '
        '| exploded_view("all", gap=0.4, axis="z") '
        '| add_text_3d(text="ABC 123!", height=0.5, pos=(0, -2, 0), name="txt") '
        '| add_callout_label(text="HERO", target="p1", name="call") '
        '| add_dimension_line(target="p1", axis="x", name="dim") '
        '| add_grid_floor(size=8.0, step=1.0, name="grid") '
        '| add_bar_chart_3d(data=\'{"Q1": 10, "Q2": 25, "Q3": 15}\', pos=(4, 0, 0), name="chart") '
        '| add_radar_sweep(radius=2.5, rings=3, name="rad") '
        '| box(0.6, 0.6, 1.2, name="glitch_box") | translate("glitch_box", x=-3.0, z=0.6) '
        '| add_glitch_slice("glitch_box", slices=4, max_offset=0.2, seed=2) '
        '| add_kinetic_wave(count_x=4, count_y=4, name="wave") '
        '| add_bounding_box_hud(target="p1", name="hud") '
        '| add_orbit_rings(target="p1", count=2, name="rings")',
    )
    names = set(s.state.scene.names("all"))
    for req in ("txt", "call.leader", "call.plaque", "call.label", "dim", "grid.minor", "grid.major",
                "chart.base", "chart.bar_0", "chart.bar_2", "rad.rings", "rad.sweep", "hud", "rings"):
        assert req in names, f"missing mograph part {req}"
    assert any(n.startswith("glitch_box_glitch_") for n in names)
    # Bar chart proportionality: Q2 (25) is tallest bar.
    b0_h = s.state.scene.bounds("chart.bar_0")[1][2] - s.state.scene.bounds("chart.bar_0")[0][2]
    b1_h = s.state.scene.bounds("chart.bar_1")[1][2] - s.state.scene.bounds("chart.bar_1")[0][2]
    assert b1_h == pytest.approx(b0_h * 2.5, rel=0.05)


def test_pipeline_all_10_commands_real_outputs(sim_registry, tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path / "home"))
    s = Session()
    _eval_ok(
        s,
        'box(1.0, 1.0, 1.0, name="proxy") '
        '| add_studio_light("three_point") '
        '| frame_camera("3/4_hero") '
        '| save_checkpoint("v1")',
    )
    ckpt_v1 = tmp_path / "home" / "checkpoints" / "v1.json"
    assert ckpt_v1.is_file()

    # Mutate scene: swap proxy, randomize seed, bake lighting, save v2, diff v1 vs v2.
    glb_out = tmp_path / "out.glb"
    usd_out = tmp_path / "out.usda"
    fbx_out = tmp_path / "out.fbx"
    sticker_out = tmp_path / "sticker.png"
    var_dir = tmp_path / "variants"

    res = _eval_ok(
        s,
        f'swap_asset("proxy", shape=sphere(0.6, segments=14), match_scale=True) '
        f'| randomize_seed(seed=99, target="proxy", jitter=0.03) '
        f'| bake_lighting(target="proxy", samples=4) '
        f'| save_checkpoint("v2") '
        f'| diff_scenes("v1", "v2") '
        f'| compress_glb("{glb_out}", quantize_bits=12) '
        f'| export_usd("{usd_out}") '
        f'| export_fbx("{fbx_out}") '
        f'| render_alpha_sticker("{sticker_out}", res=128, padding_px=8) '
        f'| batch_variants(out_dir="{var_dir}", target="proxy", colors=[(0.9, 0.2, 0.2), (0.2, 0.4, 0.9)], mode="snapshot", res=128)',
    )
    outputs_by_type = {o["type"]: o for o in res["outputs"] if "type" in o}

    # Check diff detected genuine geometry + extra_json changes.
    diff = outputs_by_type["diff_scenes"]
    assert not diff["identical"]
    assert "proxy" in diff["modified_parts"]
    assert "vertex_count" in diff["modified_parts"]["proxy"]
    assert "seed" in diff["extra_changes"]

    # Real exporter files exist and have valid signatures/headers.
    glb_bytes = glb_out.read_bytes()
    assert glb_bytes[:4] == b"glTF"
    assert outputs_by_type["compressed_glb"]["method"] == "KHR_mesh_quantization"

    usd_text = usd_out.read_text(encoding="utf-8")
    assert usd_text.startswith("#usda")
    assert outputs_by_type["usd"]["format"] == "usda"

    fbx_text = fbx_out.read_text(encoding="utf-8")
    assert "FBXHeaderExtension" in fbx_text
    assert outputs_by_type["fbx"]["format"] == "fbx_7.4_ascii"

    # Alpha sticker is valid RGBA PNG (color_type == 6).
    sw, sh, bd, ct = _read_png_ihdr(sticker_out)
    assert sw >= 16 and sh >= 16 and bd == 8 and ct == 6

    # Batch variants created 2 PNGs + manifest.json without mutating original scene color.
    bv = outputs_by_type["batch_variants"]
    assert bv["count"] == 2
    assert Path(bv["manifest_path"]).is_file()
    assert (var_dir / "variant_00.png").is_file()
    assert (var_dir / "variant_01.png").is_file()

    # Diff v2 vs current should report identical!
    cur_diff = _eval_ok(s, 'diff_scenes("v2")')["outputs"][-1]
    assert cur_diff["identical"] is True

    # Original scene material color was NOT mutated by batch_variants.
    assert s.state.scene.get_mesh("proxy")["material"]["base_color"] != pytest.approx([0.9, 0.2, 0.2], abs=1e-2)


def test_behavioral_coupling_and_validation(sim_registry, tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path / "home"))

    # Wind field genuinely deflects sim_rope_chain along +X.
    s_nowind = Session()
    _eval_ok(s_nowind, 'sim_rope_chain(start=(0, -1, 2), end=(0, 1, 2), segments=12, sag=0.8, name="r0")')
    s_wind = Session()
    _eval_ok(
        s_wind,
        'add_wind_field(direction=(1, 0, 0), strength=12.0, turbulence=0.0) '
        '| sim_rope_chain(start=(0, -1, 2), end=(0, 1, 2), segments=12, sag=0.8, name="r1")',
    )
    cx0 = sum(p[0] for p in s_nowind.state.scene.get_mesh("r0")["positions"]) / len(s_nowind.state.scene.get_mesh("r0")["positions"])
    cx1 = sum(p[0] for p in s_wind.state.scene.get_mesh("r1")["positions"]) / len(s_wind.state.scene.get_mesh("r1")["positions"])
    assert cx1 > cx0 + 0.08, f"wind should deflect rope along +X: {cx1} vs {cx0}"

    # pin_cloth locks specified vertices during cloth_drape.
    sp = Session()
    _eval_ok(
        sp,
        'box(1.5, 1.5, 0.05, name="flag") | translate("flag", z=2.0) '
        '| pin_cloth("flag", mode="top", threshold=0.05)',
    )
    pinned_idx = json.loads(sp.state.scene.get_extra_json())["pinned_cloth"]["flag"]
    before_pts = {i: list(sp.state.scene.get_mesh("flag")["positions"][i]) for i in pinned_idx}
    _eval_ok(sp, 'cloth_drape("flag", iterations=10, gravity=9.81, ground_z=0.0)')
    after_mesh = sp.state.scene.get_mesh("flag")["positions"]
    for i, bp in before_pts.items():
        assert after_mesh[i] == pytest.approx(bp, abs=1e-6), f"pinned vertex {i} moved during cloth_drape"

    # drop_physics lands cleanly on an underlying support object.
    sd = Session()
    _eval_ok(
        sd,
        'box(4.0, 4.0, 1.0, name="table") | translate("table", z=0.5) '
        '| box(0.6, 0.6, 0.6, name="mug") | translate("mug", z=3.5) '
        '| drop_physics("mug", ground_z=0.0)',
    )
    assert sd.state.scene.bounds("mug")[0][2] == pytest.approx(1.0, abs=1e-3)

    # Strict validation rejects bools, invalid checkpoint names, and bad enum values.
    sv = Session()
    _eval_ok(sv, 'box(1, 1, 1, name="b")')
    for bad_pipe in (
        'save_checkpoint("../escape")',
        'add_tree(style="palm")',
        'add_tree(levels=True)',
        'add_starfield(count=True)',
        'sim_soft_body("b", squish=True)',
        'cloth_drape("b", iterations=False)',
        'set_pose("b", "flying")',
        'add_radar_sweep(rings=True)',
        'compress_glb("out.glb", quantize_bits=True)',
        'export_usd("out.txt")',
    ):
        res = sv.eval(bad_pipe)
        assert not res["ok"], f"expected failure for {bad_pipe}"

    # Verify add_bar_chart_3d accepts Python dict and list as well as JSON string.
    sc = Session()
    _eval_ok(sc, 'add_bar_chart_3d(data=[3, 6, 9], name="c_list") | add_bar_chart_3d(data={"A": 2, "B": 4}, pos=(4, 0, 0), name="c_dict")')
    assert "c_list.bar_2" in set(sc.state.scene.names("all"))
    assert "c_dict.bar_1" in set(sc.state.scene.names("all"))

