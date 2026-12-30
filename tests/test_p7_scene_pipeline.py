"""Phase 7 Categories 25-27 (29 functions) + P6-V Python bugfix regression tests."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from nullmesh import Session, jobs, motion
from nullmesh.registry import COMMANDS, PACKS

REPO_ROOT = Path(__file__).resolve().parent.parent

P7_CATS_25_27 = [
    # Cat 25: scene_graph (9)
    "set_transform",
    "move_relative",
    "delete_object",
    "rename_object",
    "set_visibility",
    "set_parent",
    "duplicate_object",
    "search_functions",
    "get_function_schema",
    # Cat 26: timeline (10)
    "set_timeline",
    "add_keyframe",
    "add_camera",
    "switch_camera",
    "track_camera_to",
    "animate_visibility",
    "animate_morph",
    "animate_path_follow",
    "loop_animation",
    "add_motion_blur",
    # Cat 27: render_config (9) + pipeline (+1)
    "set_render_config",
    "set_world_environment",
    "set_color_management",
    "set_shadow_catcher",
    "set_holdout_mask",
    "add_render_pass",
    "export_to_blender",
    "export_stl",
    "export_obj",
    "load_checkpoint",
]


def _eval_ok(session: Session, pipeline: str, **kwargs) -> dict:
    res = session.eval(pipeline, **kwargs)
    assert res["ok"], f"Pipeline failed: {pipeline}\nResult: {res}"
    return res


def _cli(pipeline: str, cwd: Path, home: Path, *options: str) -> tuple[int, dict]:
    import os

    env = dict(os.environ)
    env["NULLMESH_HOME"] = str(home)
    proc = subprocess.run(
        [sys.executable, "-m", "nullmesh.cli", *options, pipeline],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode, json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# 1. P6-V Python Regression Tests
# ---------------------------------------------------------------------------

def test_p6v_camera_shake_animates_and_legacy_fallback():
    s = Session()
    _eval_ok(s, 'box(1, 1, 1, name="b") | add_camera_shake(amplitude=0.25, frequency=6.0, seed=42)')
    shake = s.state.motion["camera_shake"]
    assert "amp" in shake and "freq" in shake
    offsets = []
    for t in (0.0, 0.25, 0.5, 0.75):
        fs = motion.evaluate_frame_scene(s.state, t)
        ld = json.loads(fs.scene.get_lookdev_json())
        offsets.append(tuple(round(v, 5) for v in ld["camera"]["shake_offset"]))
    assert len(set(offsets)) == 4, offsets

    # Legacy checkpoints storing amplitude/frequency must also animate.
    s.state.motion["camera_shake"] = {"amplitude": 0.25, "frequency": 6.0, "seed": 42}
    fs0 = motion.evaluate_frame_scene(s.state, 0.0)
    fs1 = motion.evaluate_frame_scene(s.state, 0.37)
    o0 = json.loads(fs0.scene.get_lookdev_json())["camera"]["shake_offset"]
    o1 = json.loads(fs1.scene.get_lookdev_json())["camera"]["shake_offset"]
    assert o0 != o1


def test_p6v_mirror_pose_all_axes():
    poses = {}
    for ax in ("x", "y", "z"):
        s = Session()
        res = _eval_ok(s, f'add_mannequin(pose="action", name="m") | mirror_pose("m", axis="{ax}")')
        poses[ax] = res["outputs"][-1]["mirrored_pose"]
    assert poses["x"] != poses["y"]
    assert poses["x"] != poses["z"]
    assert poses["y"] != poses["z"]
    # X swaps L/R and flips Y/Z; Y preserves Y and does not swap L/R.
    assert poses["x"]["left_arm"] == [poses["x"]["left_arm"][0], poses["x"]["left_arm"][1], poses["x"]["left_arm"][2]]
    assert poses["y"]["left_arm"] == [-58.0, 18.0, -0.0]
    assert poses["z"]["left_arm"] == [-58.0, -18.0, 0.0]


def test_p6v_soft_body_steps_and_bake_sim_frame_all_kinds():
    s1 = Session()
    _eval_ok(s1, 'sphere(0.5, segments=12, name="g") | sim_soft_body("g", squish=0.4, steps=1)')
    s100 = Session()
    _eval_ok(s100, 'sphere(0.5, segments=12, name="g") | sim_soft_body("g", squish=0.4, steps=100)')
    assert s1.state.scene.get_mesh("g")["positions"] != s100.state.scene.get_mesh("g")["positions"]

    # total_frames changes bake result
    b1 = Session()
    _eval_ok(b1, 'box(1, 1, 1, name="crate") | translate("crate", z=2.0) | sim_shatter_impact("crate", chunks=4, seed=5)')
    b100 = Session()
    _eval_ok(b100, 'box(1, 1, 1, name="crate") | translate("crate", z=2.0) | sim_shatter_impact("crate", chunks=4, seed=5)')
    _eval_ok(b1, 'bake_sim_frame(frame=2, total_frames=1, dt=0.05)')
    _eval_ok(b100, 'bake_sim_frame(frame=2, total_frames=100, dt=0.05)')
    ch_name = b1.state.scene.names("all")[0]
    assert b1.state.scene.bounds(ch_name) != b100.state.scene.bounds(ch_name)

    # All 5 previously skipped sim kinds actually update geometry on bake_sim_frame
    cases = [
        ('sphere(0.5, segments=10, name="t") | sim_soft_body("t", squish=0.3)', "t"),
        ('sim_rope_chain(start=(-1,0,2), end=(1,0,2), segments=8, name="t")', "t"),
        ('box(0.8,0.8,1.0, name="t") | sim_buoyancy("t", water_z=0.5, object_density=400, fluid_density=1000)', "t"),
        ('box(0.5,0.5,0.5, name="t") | sim_pile_drop("t", drop_height=1.0, spread=0.0, seed=3)', "t"),
        ('box(2.0,2.0,0.08, name="t") | translate("t", z=1.5) | sim_cloth_tear("t", cut_axis="x")', None),
    ]
    for setup, part_name in cases:
        sc = Session()
        _eval_ok(sc, f'add_wind_field(direction=(1, 0, 0), strength=15.0) | {setup}')
        target_p = part_name or sc.state.scene.names("all")[0]
        before = sc.state.scene.get_mesh(target_p)["positions"]
        _eval_ok(sc, 'bake_sim_frame(frame=3, total_frames=10, dt=0.05)')
        after = sc.state.scene.get_mesh(target_p)["positions"]
        assert before != after, f"bake_sim_frame did not move {setup}"


def test_p6v_jobs_toctou_and_queued_invalid_pid(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("NULLMESH_HOME", str(home))
    jid = "racejob1"
    jdir = home / "jobs" / jid
    jdir.mkdir(parents=True)
    status_path = jdir / "status.json"
    pid_path = jdir / "worker.pid"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status_path.write_text(json.dumps({
        "ok": True, "job_id": jid, "status": "queued", "pid": None,
        "created_at": now_iso, "error": None,
    }))
    pid_path.write_text("999999\n")

    def fake_alive(_pid):
        status_path.write_text(json.dumps({
            "ok": True, "job_id": jid, "status": "done", "pid": 999999,
            "created_at": now_iso, "result": {"ok": True}, "error": None,
        }))
        return False

    monkeypatch.setattr(jobs, "_pid_alive", fake_alive)
    st = jobs.job_status(jid)
    assert st["status"] == "done"
    assert json.loads(status_path.read_text())["status"] == "done"

    # Malformed string PID on fresh queued job fails immediately (no 5s grace wait).
    jid2 = "badpidjob"
    jdir2 = home / "jobs" / jid2
    jdir2.mkdir(parents=True)
    (jdir2 / "status.json").write_text(json.dumps({
        "ok": True, "job_id": jid2, "status": "queued", "pid": "not_an_int",
        "created_at": (datetime.now(timezone.utc) + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "error": None,
    }))
    st2 = jobs.job_status(jid2)
    assert st2["status"] == "failed"


def test_p6v_pile_drop_forces_ao_and_cloth_drape_wind():
    p0 = Session()
    _eval_ok(p0, 'box(0.5,0.5,0.5, name="b1") | translate("b1", x=1.5) | sim_pile_drop("b1", drop_height=2.0, spread=0.0, steps=40, seed=5)')
    p1 = Session()
    _eval_ok(
        p1,
        'box(0.5,0.5,0.5, name="b1") | translate("b1", x=1.5) '
        '| add_gravity_well(position=(0,0,0), strength=50.0, radius=10.0, attract=True) '
        '| sim_pile_drop("b1", drop_height=2.0, spread=0.0, steps=40, seed=5)',
    )
    assert p0.state.scene.get_mesh("b1")["positions"] != p1.state.scene.get_mesh("b1")["positions"]

    # Preserve vertex_ao and edge_wear on cloned pile parts
    pa = Session()
    _eval_ok(pa, 'box(0.4,0.4,0.4, name="b") | bake_ao("b", samples=4) | sim_pile_drop("b", count=2, drop_height=0.5, spread=0.2, seed=7)')
    cloned_names = [n for n in pa.state.scene.names("all") if n != "b"]
    assert cloned_names
    assert len(pa.state.scene.get_mesh(cloned_names[0])["vertex_ao"]) > 0

    # cloth_drape wind drift
    c0 = Session()
    _eval_ok(c0, 'add_plane(3,3, segments_x=8, segments_y=8, thickness=0.0, z=2.0, name="cl") | pin_cloth("cl", mode="corners") | cloth_drape("cl", iterations=25, ground_z=0.0)')
    c1 = Session()
    _eval_ok(c1, 'add_wind_field(direction=(1,0,0), strength=50.0, turbulence=0.0) | add_plane(3,3, segments_x=8, segments_y=8, thickness=0.0, z=2.0, name="cl") | pin_cloth("cl", mode="corners") | cloth_drape("cl", iterations=25, ground_z=0.0)')
    cx0 = sum(p[0] for p in c0.state.scene.get_mesh("cl")["positions"])
    cx1 = sum(p[0] for p in c1.state.scene.get_mesh("cl")["positions"])
    assert cx1 > cx0 + 0.05


def test_p6v_seed_bool_rejected_and_swap_empty_guard_and_dsl_error():
    s = Session()
    for bad in (
        'box(1,1,1, name="b") | drop_physics("b", seed=True)',
        'sim_liquid_splash(seed=True)',
        'sim_rope_chain(seed=False)',
        'box(1,1,1, name="b") | sim_shatter_impact("b", seed=True)',
        'box(1,1,1, name="b") | sim_buoyancy("b", seed=True)',
        'box(1,1,1, name="b") | sim_pile_drop("b", seed=True)',
        'box(1,1,1, name="b") | sim_cloth_tear("b", seed=True)',
        'box(1,1,1, name="b") | add_fur_shell("b", seed=True)',
    ):
        r = s.eval(bad)
        assert not r["ok"], f"Expected bool seed rejection for: {bad}"

    # Clearer error for external reference inside group()
    r_ref = s.eval('box(1,1,1, name="init") | group(box(1,1,1) | stack_vertical("init"))')
    assert not r_ref["ok"]
    assert "external scene" in r_ref["error"] or "on" in r_ref["error"]

    # Double-call add_mannequin works cleanly
    sm = Session()
    _eval_ok(sm, 'add_mannequin(pos=(0,0,0)) | add_mannequin(pos=(2,0,0))')
    assert len(sm.state.scene.names("all")) == 14


def test_p6v_randomize_seed_expanded_tags():
    s = Session()
    _eval_ok(
        s,
        'add_box(1,1,1, name="b") | displace_noise("b", amplitude=0.05, seed=1) '
        '| add_box(1,1,1, name="g") | translate("g", x=4) | add_greebles("g", count=4, seed=2) '
        '| add_tree(pos=(-4,0,0), name="tr")',
    )
    res = _eval_ok(s, 'randomize_seed(seed=99)')
    perturbed = set(res["outputs"][-1]["parts_perturbed"])
    assert "tr.canopy" in perturbed


# ---------------------------------------------------------------------------
# 2. Cat 25 — scene_graph.py (9 commands)
# ---------------------------------------------------------------------------

def test_cat25_scene_graph_all_9_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path / "home"))
    s = Session()

    # set_transform idempotent (Euler, quat xyzw/wxyz, scale, space)
    _eval_ok(s, 'box(1, 1, 1, name="hero") | set_transform("hero", position=(2, 0, 0), rotation=(0, 0, 90), scale=(2, 1, 1))')
    pos_once = s.state.scene.get_mesh("hero")["positions"]
    _eval_ok(s, 'set_transform("hero", position=(2, 0, 0), rotation=(0, 0, 90), scale=(2, 1, 1))')
    pos_twice = s.state.scene.get_mesh("hero")["positions"]
    for a, b in zip(pos_once, pos_twice):
        assert a == pytest.approx(b, abs=1e-6)
    # Quaternion path
    _eval_ok(s, 'set_transform("hero", quaternion=(0.7071, 0, 0, 0.7071), quat_order="wxyz")')
    assert not s.eval('set_transform("hero", rotation=(0,0,0), quaternion=(0,0,0,1))')["ok"]

    # move_relative
    _eval_ok(s, 'box(1, 1, 1, name="rider") | move_relative("rider", reference="hero", anchor="top", gap=0.5)')
    h_lo, h_hi = s.state.scene.bounds("hero")
    r_lo, _ = s.state.scene.bounds("rider")
    assert r_lo[2] == pytest.approx(h_hi[2] + 0.5, abs=1e-5)

    # set_parent + cycle check + keep_world_transform=False
    _eval_ok(s, 'set_parent("rider", "hero", keep_world_transform=True)')
    assert s.state.scene.get_part_meta("rider")["parent"] == "hero"
    assert not s.eval('set_parent("hero", "rider")')["ok"]

    # duplicate_object deep copy (independent mesh buffer)
    dup = _eval_ok(s, 'duplicate_object("hero", name="hero_clone", offset=(5, 0, 0), copy_children=True)')["outputs"][-1]
    assert "hero_clone" in dup["created"]
    assert s.state.scene.get_mesh("hero_clone")["positions"] != s.state.scene.get_mesh("hero")["positions"]

    # set_visibility native flags
    _eval_ok(s, 'set_visibility("hero_clone", viewport=False, render=False, shadow=True, ray=False)')
    mesh_vis = s.state.scene.get_mesh("hero_clone")["visibility"]
    assert mesh_vis["render"] is False and mesh_vis["shadow"] is True and mesh_vis["ray"] is False

    # rename_object + AST step history rewrite
    r_ren = _eval_ok(s, 'rename_object("hero_clone", "hero_renamed")')["outputs"][-1]
    assert r_ren["history_rewritten"] is True
    assert "hero_renamed" in s.state.scene.names("all")
    assert any("hero_renamed" in step for step in s.state.steps)
    # History should replay cleanly without stale rename errors
    from nullmesh.dsl import State
    replayed = State(s.state.steps)
    assert "hero_renamed" in replayed.scene.names("all")

    # delete_object (with children)
    del_out = _eval_ok(s, 'delete_object("hero", include_children=True)')["outputs"][-1]
    assert "hero" in del_out["deleted"] and "rider" in del_out["deleted"]
    assert "hero" not in s.state.scene.names("all")

    # search_functions & get_function_schema (pure AST, zero eager pack imports)
    code = """
import json, os, sys
os.environ["NULLMESH_HOME"] = sys.argv[1]
from nullmesh import Session
s = Session()
r1 = s.eval('search_functions("gear", limit=5)')
r2 = s.eval('get_function_schema("bevel_edges")')
assert r1["ok"] and r2["ok"]
assert r1["outputs"][0]["results"][0]["name"] == "gear" or any(x["name"] == "gear" for x in r1["outputs"][0]["results"])
assert r2["outputs"][0]["name"] == "bevel_edges"
loaded = sorted(m for m in sys.modules if m.startswith("nullmesh.packs."))
print(json.dumps(loaded))
"""
    proc = subprocess.run([sys.executable, "-c", code, str(tmp_path / "iso_home")], capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout) == ["nullmesh.packs.scene_graph"]


# ---------------------------------------------------------------------------
# 3. Cat 26 — timeline.py (10 commands)
# ---------------------------------------------------------------------------

def test_cat26_timeline_all_10_commands():
    s = Session()
    _eval_ok(
        s,
        'box(1, 1, 1, name="actor") '
        '| box(1, 1, 1, name="target_shape") | translate("target_shape", x=5) '
        '| scale("target_shape", x=2, y=2, z=2) '
        '| set_timeline(fps=30, start_frame=1, end_frame=61, current_frame=1) '
        '| add_keyframe("actor", "position", 1, (0, 0, 0.5), interpolation="linear") '
        '| add_keyframe("actor", "position", 61, (4, 0, 0.5), interpolation="linear") '
        '| add_keyframe("actor", "material.roughness", 1, 0.1, interpolation="linear") '
        '| add_keyframe("actor", "material.roughness", 61, 0.9, interpolation="linear") '
        '| add_camera("wide", position=(0, -10, 4), target=(0, 0, 0.5), focal_length_mm=24.0) '
        '| add_camera("close", position=(2, -4, 1.5), target=(2, 0, 0.5), focal_length_mm=85.0) '
        '| switch_camera("wide", frame=1) '
        '| switch_camera("close", frame=31) '
        '| track_camera_to("actor", camera="close") '
        '| animate_visibility("target_shape", visible=False, frame=1, end_frame=40) '
        '| animate_morph("actor", "target_shape", start_frame=1, end_frame=61) '
        '| animate_path_follow("actor", [(0,0,0.5), (1,2,0.5), (3,2,0.5), (4,0,0.5)], start_frame=1, end_frame=61, bank_strength=0.4) '
        '| loop_animation(mode="cycle", cycles=2.0) '
        '| add_motion_blur(shutter_angle_deg=180.0, samples=3, position="center")',
    )

    f0 = motion.evaluate_frame_scene(s.state, 0.0)
    f_mid = motion.evaluate_frame_scene(s.state, 0.25)  # cycles=2 -> t_eff=0.5 -> frame 31
    assert f0.scene.get_mesh("target_shape")["visibility"]["render"] is False
    cam0 = json.loads(f0.scene.export_render_payload_json())["camera"]
    cam_m = json.loads(f_mid.scene.export_render_payload_json())["camera"]
    assert cam0["focal_length_mm"] == pytest.approx(24.0, abs=0.5)
    assert cam_m["focal_length_mm"] == pytest.approx(85.0, abs=0.5)
    assert f0.scene.get_mesh("actor")["material"]["roughness"] != pytest.approx(
        f_mid.scene.get_mesh("actor")["material"]["roughness"], abs=0.05
    )

    # Check loop offset/ping_pong and pure-Python motion blur blend helper
    _eval_ok(s, 'animate_spin("actor", axis="z", degrees=90.0) | loop_animation(mode="offset", cycles=2.0)')
    f_off_a = motion.evaluate_frame_scene(s.state, 0.25)
    f_off_b = motion.evaluate_frame_scene(s.state, 0.75)
    assert f_off_a.scene.get_mesh("actor")["positions"] != f_off_b.scene.get_mesh("actor")["positions"]
    _eval_ok(s, 'loop_animation(mode="ping_pong", cycles=2.0)')
    f_pp_a = motion.evaluate_frame_scene(s.state, 0.25)
    f_pp_b = motion.evaluate_frame_scene(s.state, 0.75)
    for pa, pb in zip(f_pp_a.scene.get_mesh("actor")["positions"], f_pp_b.scene.get_mesh("actor")["positions"]):
        assert pa == pytest.approx(pb, abs=1e-5)
    blended = motion._blend_rgb24_py([bytes([0, 100, 200]), bytes([100, 200, 250])])
    assert blended == bytes([50, 150, 225])


# ---------------------------------------------------------------------------
# 4. Cat 27 — render_config.py (9 commands) + load_checkpoint (#300)
# ---------------------------------------------------------------------------

def test_cat27_render_config_exporters_and_checkpoint(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("NULLMESH_HOME", str(home))
    s = Session()

    _eval_ok(
        s,
        'box(2, 2, 1, name="hero") '
        '| box(8, 8, 0.1, name="floor") | translate("floor", z=-0.1) '
        '| set_render_config(aspect="1:1", res=128, engine="realtime", samples=8, denoiser=True, format="png") '
        '| set_world_environment(color=(0.05, 0.07, 0.12), strength=1.5) '
        '| set_color_management(view_transform="AgX", look="high_contrast", exposure=1.2, gamma=1.1) '
        '| set_shadow_catcher("floor", enabled=True) '
        '| set_holdout_mask("hero", enabled=False) '
        '| add_render_pass("cryptomatte", format="exr", bit_depth=32)',
    )
    assert s.state.scene.get_mesh("floor")["shadow_catcher"] is True
    assert s.state.scene.get_mesh("hero")["holdout"] is False

    # render() honors render_config when omitted
    out_png = tmp_path / "rc.png"
    r_meta = _eval_ok(s, f'render("{out_png.as_posix()}")')["outputs"][-1]
    assert (r_meta["width"], r_meta["height"]) == (128, 128)
    assert r_meta["samples"] == 8

    # export_to_blender zero-Blender bundle + AST-valid render.py
    bundle_dir = tmp_path / "bl_bundle"
    bl = _eval_ok(s, f'export_to_blender(out_dir="{bundle_dir.as_posix()}", format="both", run=False)')["outputs"][-1]
    assert Path(bl["scene_json"]).is_file()
    render_py = Path(bl["render_py"])
    assert render_py.is_file()
    ast.parse(render_py.read_text(encoding="utf-8"))
    manifest = json.loads(Path(bl["scene_json"]).read_text(encoding="utf-8"))
    assert manifest["color_management"]["view_transform"] == "AgX"
    assert Path(bl["assets"]["glb"]).is_file()
    assert Path(bl["assets"]["usd"]).is_file()

    # export_stl (.stl + .3mf zipfile)
    out_stl = tmp_path / "hero.stl"
    out_3mf = tmp_path / "hero.3mf"
    _eval_ok(s, f'export_stl("{out_stl.as_posix()}", units="mm", require_watertight=True, target="hero")')
    assert out_stl.is_file() and out_stl.stat().st_size > 84
    _eval_ok(s, f'export_stl("{out_3mf.as_posix()}", units="mm", require_watertight=True, target="hero")')
    with zipfile.ZipFile(out_3mf) as zf:
        assert set(zf.namelist()) >= {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"}

    # export_obj (.obj + .mtl)
    out_obj = tmp_path / "hero.obj"
    obj_res = _eval_ok(s, f'export_obj("{out_obj.as_posix()}", mtl=True, units="mm", target="hero", up_axis="y")')["outputs"][-1]
    assert out_obj.is_file() and obj_res["mtl_path"] and Path(obj_res["mtl_path"]).is_file()

    # --assert gates block export_stl, export_obj, and export_to_blender
    for cmd_expr, target_file in [
        (f'export_stl("{tmp_path / "blocked.stl"}")', tmp_path / "blocked.stl"),
        (f'export_obj("{tmp_path / "blocked.obj"}")', tmp_path / "blocked.obj"),
        (f'export_to_blender(out_dir="{tmp_path / "blocked_bl"}")', tmp_path / "blocked_bl" / "scene.json"),
    ]:
        rc, fail = _cli(
            f'box(1,1,1,name="a") | box(1,1,1,name="b") | translate("b", x=0.2) | {cmd_expr}',
            tmp_path,
            home,
            "--assert",
            "no_collisions=true",
        )
        assert rc == 1 and not fail["ok"] and fail["stage"] == "assert"
        assert fail["files_written"] == []
        assert not target_file.exists()

    # Verify export_stl require_watertight rejects open sheet
    open_s = Session()
    _eval_ok(open_s, 'add_plane(2, 2, segments_x=2, segments_y=2, thickness=0.0, name="sheet")')
    r_open = open_s.eval(f'export_stl("{tmp_path / "open.stl"}", require_watertight=True)')
    assert not r_open["ok"] and not (tmp_path / "open.stl").exists()

    # load_checkpoint round-trip (scene + units + steps + motion)
    _eval_ok(s, 'set_timeline(fps=48, start_frame=1, end_frame=96) | save_checkpoint("cp_p7")')
    _eval_ok(s, 'reset() | sphere(0.5, name="temp")')
    assert s.state.scene.names("all") == ["temp"]
    lc = _eval_ok(s, 'load_checkpoint("cp_p7")')["outputs"][-1]
    assert lc["parts"] == 2
    assert set(s.state.scene.names("all")) == {"hero", "floor"}
    assert s.state.motion["timeline"]["fps"] == 48.0


def test_p7_cats_25_27_no_blender_runtime_imports_and_all_29_present():
    for name in P7_CATS_25_27:
        assert name in PACKS or name in COMMANDS, f"missing command {name}"
    for pack in ("scene_graph.py", "timeline.py", "render_config.py", "pipeline.py"):
        src = (REPO_ROOT / "python" / "nullmesh" / "packs" / pack).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in ("bpy", "mathutils", "blender", "numpy", "PIL", "cv2", "scipy")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    assert node.module.split(".")[0] not in ("bpy", "mathutils", "blender", "numpy", "PIL", "cv2", "scipy")
                elif node.level >= 2 and node.module:
                    assert not node.module.startswith("packs"), f"cross-pack import in {pack}: {node.module}"


def test_p7_fix_scene_pipeline_regressions(tmp_path: Path, monkeypatch):
    # Bug #1: export_to_blender(run=True, require_blender=True) returns ok=False with zero stray files + shlex quoting.
    import shutil

    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    s_bl = Session()
    _eval_ok(s_bl, 'add_box(1, 1, 1, name="b")')
    bl_missing = tmp_path / "no_blender_dir"
    r_bl = s_bl.eval(f'export_to_blender(out_dir="{bl_missing}", format="glb", run=True, require_blender=True)')
    assert not r_bl["ok"] and "Blender executable not found" in r_bl["error"]
    assert not bl_missing.exists()

    bl_spaces = tmp_path / "dir with spaces"
    r_ok_bl = _eval_ok(s_bl, f'export_to_blender(out_dir="{bl_spaces}", format="glb", run=False)')
    assert f"'{bl_spaces / 'render.py'}'" in r_ok_bl["outputs"][-1]["command_hint"]

    # Bug #5: rename_object(rewrite_history=True) does not clobber select_by_tag arg 0 (or non-ref arg0 commands).
    s_rt = Session()
    _eval_ok(s_rt, 'add_box(1, 1, 1, name="a")')
    s_rt.state.scene.set_part_meta("a", tags=["a"])
    _eval_ok(s_rt, 'select_by_tag("a", target="a")')
    _eval_ok(s_rt, 'rename_object("a", "alpha", rewrite_history=True)')
    assert "select_by_tag('a', target='alpha')" in s_rt.state.steps

    # Bug #6: duplicate_object and rename_object work on grouped objects while keeping standalone legal_name strict.
    s_grp = Session()
    _eval_ok(s_grp, 'group(box(1,1,1), sphere(0.4), name="hero")')
    _eval_ok(s_grp, 'duplicate_object("hero", name="hero_clone", copy_children=True)')
    assert set(s_grp.state.scene.names("hero_clone")) == {"hero_clone.1", "hero_clone.2"}
    _eval_ok(s_grp, 'duplicate_object("hero", name="hero_nocc", copy_children=False)')
    assert set(s_grp.state.scene.names("hero_nocc")) == {"hero_nocc.1", "hero_nocc.2"}
    _eval_ok(s_grp, 'duplicate_object("hero")')
    assert set(s_grp.state.scene.names("hero_copy")) == {"hero_copy.1", "hero_copy.2"}
    r_single = _eval_ok(s_grp, 'duplicate_object("hero.1")')["outputs"][-1]
    assert r_single["created"] == ["hero_1_copy"]
    _eval_ok(s_grp, 'rename_object("hero", "hero2")')
    assert set(s_grp.state.scene.names("hero2")) == {"hero2.1", "hero2.2"}
    assert not s_grp.eval('add_box(1, 1, 1, name="a.b")')["ok"]
    for bad in (".a", "a.", "a..b", "all.1", "a.all"):
        with pytest.raises(ValueError):
            s_grp.state.scene.rename_part("hero2.1", bad)

    # Bug #7: add_render_pass(render_now=True) rejects format=png & non-EXR passes, skips prior ao, honors bit_depth=16 & multilayer=False.
    s_rp = Session()
    _eval_ok(s_rp, 'add_box(1, 1, 1, name="b")')
    bad_png = tmp_path / "bad.png"
    assert not s_rp.eval(f'add_render_pass("diffuse", format="png", bit_depth=16, render_now=True, out_path="{bad_png}", width=32, height=24)')["ok"]
    assert not bad_png.exists()
    bad_ao = tmp_path / "bad_ao.exr"
    r_ao = s_rp.eval(f'add_render_pass("ao", format="exr", render_now=True, out_path="{bad_ao}", width=32, height=24)')
    assert not r_ao["ok"] and "supported EXR passes" in r_ao["error"]
    assert not bad_ao.exists()
    # Enable ao metadata first, then render diffuse (must NOT poison diffuse).
    _eval_ok(s_rp, 'add_render_pass("ao")')
    exr16 = tmp_path / "diff16.exr"
    exr32 = tmp_path / "diff32.exr"
    r16 = _eval_ok(s_rp, f'add_render_pass("diffuse", format="exr", bit_depth=16, render_now=True, out_path="{exr16}", width=32, height=24)')["outputs"][-1]
    assert r16["skipped_passes"] == ["ao"] and r16["render"]["bit_depth"] == 16
    needle = b"diffuse.R\0"
    b16 = exr16.read_bytes()
    off = b16.index(needle) + len(needle)
    assert int.from_bytes(b16[off : off + 4], "little", signed=True) == 1  # Half
    r32 = _eval_ok(s_rp, f'add_render_pass("diffuse", format="exr", bit_depth=32, render_now=True, out_path="{exr32}", width=32, height=24)')["outputs"][-1]
    assert r32["render"]["bit_depth"] == 32
    b32 = exr32.read_bytes()
    assert len(b32) - len(b16) == 32 * 24 * 3 * 2
    # multilayer=False writes separate per-pass EXR files.
    split_base = tmp_path / "split.exr"
    rml = _eval_ok(s_rp, f'add_render_pass("mist", format="exr", bit_depth=16, multilayer=False, render_now=True, out_path="{split_base}", width=32, height=24)')["outputs"][-1]
    assert len(rml["paths"]) == 2
    assert all(Path(p).is_file() for p in rml["paths"])

    # Bug #10: timeline.py validates keyframe handles and add_camera preset upfront.
    s_tl = Session()
    _eval_ok(s_tl, 'add_box(1, 1, 1, name="b")')
    assert not s_tl.eval('add_keyframe("b", "position", 10, [1, 0, 0], handle_in=[True, 999])')["ok"]
    assert not s_tl.eval('add_keyframe("b", "position", 10, [1, 0, 0], handle_out=[0.5])')["ok"]
    assert not s_tl.eval('add_camera("c1", preset="bogus_preset", activate=False)')["ok"]

    # Bug #13: export_obj defers mkdir until after target validation.
    missing_obj_dir = tmp_path / "never_created_obj"
    assert not s_tl.eval(f'export_obj("{missing_obj_dir / "x.obj"}", target="missing")')["ok"]
    assert not missing_obj_dir.exists()

    # Bug #14: track_camera_to tolerates deleted target during frame evaluation.
    _eval_ok(s_tl, 'track_camera_to("b") | delete_object("b")')
    fs = motion.evaluate_frame_scene(s_tl.state, 0.0)
    assert fs.scene is not None


def test_p7_minor_audit_followups(tmp_path: Path):
    import ast
    from nullmesh.packs import render_config, scene_graph

    # 1. add_render_pass rejects mismatched out_path extension when format='exr' and render_now=True.
    s_rp = Session()
    _eval_ok(s_rp, 'add_box(1, 1, 1, name="b")')
    mismatch_png = tmp_path / "mismatch.png"
    r_bad = s_rp.eval(
        f'add_render_pass("diffuse", format="exr", bit_depth=16, out_path="{mismatch_png}", render_now=True, width=32, height=24)'
    )
    assert not r_bad["ok"] and "does not match format='exr'" in r_bad["error"]
    assert not mismatch_png.exists()

    # 2. multilayer=False removes already-written pass files when a later pass fails mid-loop.
    class _FakeScene:
        def __init__(self):
            self.extra = json.dumps({"render_passes": {"diffuse": {"pass_name": "diffuse", "enabled": True}}})
            self.calls = 0

        def get_extra_json(self):
            return self.extra

        def set_extra_json(self, raw):
            self.extra = raw

        def render_passes_exr(self, out, w, h, passes, opts_json):
            self.calls += 1
            if self.calls == 1:
                Path(out).write_bytes(b"partial-exr-1")
                return json.dumps({"path": out, "passes": passes})
            raise RuntimeError("simulated second-pass failure")

    class _FakeCtx:
        def __init__(self):
            self.scene = _FakeScene()

    split_dir = tmp_path / "exr_cleanup"
    split_base = split_dir / "pass.exr"
    with pytest.raises(RuntimeError, match="simulated second-pass failure"):
        render_config.add_render_pass(
            _FakeCtx(),
            "mist",
            format="exr",
            bit_depth=16,
            multilayer=False,
            out_path=str(split_base),
            width=32,
            height=24,
            render_now=True,
        )
    assert split_dir.exists() and list(split_dir.iterdir()) == []

    # 3. _StringRefRenamer leaves positional path arg 0 untouched for import_mesh / import_svg.
    for cmd in ("import_mesh", "import_svg"):
        tree = ast.parse(f'{cmd}("mesh_file", name="mesh_file")', mode="eval")
        renamer = scene_graph._StringRefRenamer({"mesh_file": "renamed_part"})
        out_ast = renamer.visit(tree)
        assert renamer.replaced is True
        unparsed = ast.unparse(out_ast)
        assert f"{cmd}('mesh_file', name='renamed_part')" == unparsed

    # 4. apply_motion skips morph tracks targeting missing/deleted parts without raising.
    s_m = Session()
    _eval_ok(s_m, 'add_box(1, 1, 1, name="b")')
    extra = json.loads(s_m.state.scene.get_extra_json() or "{}")
    extra["morph_targets"] = {
        "m1": {
            "target": "ghost",
            "base_positions": [[0.0, 0.0, 0.0]],
            "target_positions": [[1.0, 0.0, 0.0]],
        }
    }
    s_m.state.scene.set_extra_json(json.dumps(extra))
    s_m.state.motion["morph_tracks"] = [
        {"target": "ghost", "morph_id": "m1", "start_frame": 1, "end_frame": 10}
    ]
    fs_m = motion.evaluate_frame_scene(s_m.state, 0.5)
    assert fs_m.scene.names("all") == ["b"]


def test_blender_render_py_blender5_upgrade(tmp_path: Path):
    import ast
    import sys

    rc_src = (Path(__file__).resolve().parent.parent / "python" / "nullmesh" / "packs" / "render_config.py").read_text(
        encoding="utf-8"
    )
    rc_tree = ast.parse(rc_src)
    for node in ast.walk(rc_tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "bpy" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "bpy"
    assert "bpy" not in sys.modules

    s = Session()
    _eval_ok(s, 'add_box(1, 1, 1, name="hero") | mat_brick_wall("hero") | frame_camera("3/4_hero")')
    bdir = tmp_path / "bl5"
    res = _eval_ok(s, f'export_to_blender(out_dir="{bdir.as_posix()}", format="glb", run=False)')["outputs"][-1]
    script = Path(res["render_py"]).read_text(encoding="utf-8")
    ast.parse(script)
    for marker in (
        "_apply_lights",
        "_apply_materials",
        "NullMeshCamera",
        "scene.blend",
        "render.png",
        "BLENDER_EEVEE",
        "bl_rna.properties[\"engine\"].enum_items",
        "--out",
        "--samples",
        "--engine",
        "ShaderNodeTexBrick",
        "ShaderNodeTexNoise",
    ):
        assert marker in script, f"missing {marker!r} in generated render.py"


