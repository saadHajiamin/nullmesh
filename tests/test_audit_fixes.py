"""Regression tests for security, rendering, geometry, DSL, and stdlib pack audit fixes."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import pytest

from nullmesh._nullmesh import Scene
from nullmesh.dsl import Session
from nullmesh.packs.assets_uv import _validate_ph_url
from nullmesh.render_backend import resolve_dims


def _eval_ok(session: Session, pipe: str, **kwargs) -> dict:
    res = session.eval(pipe, **kwargs)
    assert res["ok"], f"pipeline failed: {res}"
    return res


def test_macro_injection_and_stage_limit(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path))
    s = Session()
    # Placeholder inside a string literal must be rejected (prevents quote-breakout DSL injection).
    bad = s.eval(
        'save_macro("bad_inj", ["box(1, 1, 1, name=\\"{n}\\")"], '
        'params={"n": {"type": "str", "default": "a"}}, description="bad")'
    )
    assert not bad["ok"]
    assert "inside string" in bad["error"].lower() or "quote" in bad["error"].lower() or "string literal" in bad["error"].lower()

    # Nested macro expansion bomb must be blocked by stage budget within depth <= 8 (4^6 = 4096 > 1024).
    _eval_ok(
        s,
        'save_macro("m0", ["box(1, 1, 1)"], description="base")',
    )
    for k in range(1, 6):
        prev = f"m{k - 1}()"
        _eval_ok(
            s,
            f'save_macro("m{k}", ["{prev}", "{prev}", "{prev}", "{prev}"], description="lvl {k}")',
        )
    # 4^6 = 4096 > MAX_EXPANDED_STAGES (1024), rejected at save/validation time.
    bomb = s.eval('save_macro("m6", ["m5()", "m5()", "m5()", "m5()"], description="lvl 6")')
    assert not bomb["ok"]
    assert "stage" in bomb["error"].lower() or "limit" in bomb["error"].lower()


def test_output_root_confinement(tmp_path: Path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.glb"
    monkeypatch.setenv("NULLMESH_OUTPUT_ROOT", str(allowed))
    s = Session()
    _eval_ok(s, 'box(1, 1, 1, name="b")')
    blocked = s.eval(f'export("{outside.as_posix()}")')
    assert not blocked["ok"]
    assert not outside.exists()

    inside = allowed / "nested" / "ok.glb"
    _eval_ok(s, f'export("{inside.as_posix()}")')
    assert inside.is_file()


def test_ffmpeg_output_path_rejects_url_and_flags(tmp_path: Path):
    s = Session()
    _eval_ok(s, 'box(1, 1, 1, name="b")')
    for bad_out in ("http://example.com/x.mp4", "-evil.mp4", "file:///tmp/x.mp4"):
        res = s.eval(f'render_turntable("{bad_out}", frames=2, res=64)')
        assert not res["ok"]


def test_polyhaven_url_allowlist():
    assert _validate_ph_url("https://api.polyhaven.com/files/studio_small_09").startswith("https://")
    assert _validate_ph_url("https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/x.hdr").startswith("https://")
    for bad in (
        "http://api.polyhaven.com/files/x",
        "file:///etc/passwd",
        "https://evil.example.com/a.hdr",
        "https://user:pass@dl.polyhaven.org/a.hdr",
    ):
        with pytest.raises(ValueError):
            _validate_ph_url(bad)


def test_render_backend_res_none_and_width_only(tmp_path: Path):
    # Width-only with res=None derives 16:9 height rather than defaulting to 1080.
    assert resolve_dims(None, 640, None) == (640, 360)
    assert resolve_dims(None, None, 720) == (1280, 720)

    # render_config["res"] explicitly None must not crash with TypeError: int(None).
    s = Session()
    _eval_ok(s, 'box(1, 1, 1, name="b")')
    extra = json.loads(s.state.scene.get_extra_json() or "{}")
    extra["render_config"] = {"engine": "wgpu", "res": None, "width": 320}
    s.state.scene.set_extra_json(json.dumps(extra))
    out_png = tmp_path / "r.png"
    res = _eval_ok(s, f'render("{out_png.as_posix()}")')
    assert res["outputs"][-1]["width"] == 320
    assert res["outputs"][-1]["height"] == 180


def test_cad_screw_hole_all_six_faces():
    for face in ("top", "bottom", "left", "right", "front", "back"):
        s = Session()
        res = _eval_ok(
            s,
            f'units("mm") | box(40, 40, 40, name="blk") | '
            f'add_screw_hole("blk", diameter=6, depth=15, style="countersunk", face="{face}")',
        )
        out = res["outputs"][-1]
        assert out["volume_after"] < out["volume_before"] * 0.995, f"face={face} did not cut into block"


def test_arch_picket_fence_seating_and_curved_road():
    s = Session()
    _eval_ok(s, 'add_fence(length=4.0, height=1.2, style="picket", name="f")')
    for pn in s.state.scene.names("f"):
        lo, hi = s.state.scene.bounds(pn)
        assert lo[2] >= -1e-4, f"fence part {pn} sank below z=0: lo={lo}"
        assert hi[2] <= 1.35

    s2 = Session()
    _eval_ok(s2, 'add_road(length=12.0, width=6.0, curb_height=0.2, curve_angle_deg=45.0, name="rd")')
    res = _eval_ok(s2, 'check_watertight("rd")')
    assert res["outputs"][-1]["watertight"] is True


def test_kinetic_wave_t0_no_double_amplitude():
    from nullmesh.motion import evaluate_frame_scene

    s = Session()
    _eval_ok(s, 'add_kinetic_wave(count_x=3, count_y=3, amplitude=0.3, name="kw")')
    base_bounds = {n: s.state.scene.bounds(n) for n in s.state.scene.names("kw")}
    f0 = evaluate_frame_scene(s.state, 0.0)
    for n, (lo0, hi0) in base_bounds.items():
        lo1, hi1 = f0.scene.bounds(n)
        assert abs(lo1[2] - lo0[2]) < 1e-6 and abs(hi1[2] - hi0[2]) < 1e-6


def test_physics_bake_target_and_cloth_tear_and_negative_seed():
    # Buoyancy + shatter_impact with target=... must not crash and must bake.
    s = Session()
    _eval_ok(s, 'box(1, 1, 1, name="boat") | sim_buoyancy("boat", water_z=0.0)')
    res = _eval_ok(s, 'bake_sim_frame(frame=3, total_frames=10, target="boat")')
    assert res["outputs"][-1]["baked_count"] == 1

    # Negative seed in sim_shatter_impact must work cleanly (no Rust u64 OverflowError).
    s2 = Session()
    _eval_ok(s2, 'box(1, 1, 1, name="crate") | sim_shatter_impact("crate", chunks=4, seed=-7)')
    res2 = _eval_ok(s2, 'bake_sim_frame(frame=2, total_frames=10, target="crate")')
    assert res2["outputs"][-1]["baked_count"] == 1

    # Coarse tetrahedron plane-slice fallback in sim_cloth_tear (all face centroids < 0.5)
    # must pull sliced halves APART by `gap`, not push them into each other.
    s3 = Session()
    s3.state.scene.add_mesh(
        "sheet",
        [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    res3 = _eval_ok(s3, 'sim_cloth_tear("sheet", cut_axis="x", cut_pos=0.5, gap=0.4, roughness=0.0)')
    halves = res3["outputs"][-1]["parts"]
    assert len(halves) == 2
    b0 = s3.state.scene.bounds(halves[0])
    b1 = s3.state.scene.bounds(halves[1])
    gap_x = max(b0[0][0] - b1[1][0], b1[0][0] - b0[1][0])
    assert gap_x >= 0.35, f"cloth tear halves overlapped instead of separating: b0={b0}, b1={b1}"


def test_rim_highlight_left_right_orientation():
    # Camera on -Y looking toward +Y => right is +X, left is -X.
    sr = Session()
    _eval_ok(sr, 'box(1, 1, 1, name="b") | frame_camera("front") | add_rim_highlight("b", side="right")')
    lights_r = json.loads(sr.state.scene.get_lookdev_json())["lights"]
    pos_r = lights_r[-1]["position"]

    sl = Session()
    _eval_ok(sl, 'box(1, 1, 1, name="b") | frame_camera("front") | add_rim_highlight("b", side="left")')
    lights_l = json.loads(sl.state.scene.get_lookdev_json())["lights"]
    pos_l = lights_l[-1]["position"]

    assert pos_r[0] > 0.0, f"right rim light should be on +X, got {pos_r}"
    assert pos_l[0] < 0.0, f"left rim light should be on -X, got {pos_l}"


def test_shader_to_material_resets_glass_transmission():
    s = Session()
    _eval_ok(s, 'box(1, 1, 1, name="b") | add_glass("b", transmission=0.95, opacity=0.25) | mat_wood_grain("b")')
    mat = s.state.scene.get_mesh("b")["material"]
    assert mat["shader_mode"] == "wood_grain"
    assert mat["transmission"] == 0.0
    assert mat["opacity"] == 1.0


def test_set_dof_clears_stale_focus_mode():
    s = Session()
    _eval_ok(s, 'box(1, 1, 1, name="b") | set_dof(focus_distance=5.0) | set_dof(focus_target="b")')
    cam = json.loads(s.state.scene.get_lookdev_json())["camera"]
    assert cam["focus_target"] == "b"
    assert cam["focus_distance"] is None

    _eval_ok(s, 'set_dof(focus_distance=3.5)')
    cam2 = json.loads(s.state.scene.get_lookdev_json())["camera"]
    assert cam2["focus_distance"] == pytest.approx(3.5)
    assert cam2["focus_target"] is None


def test_swap_asset_on_dotted_group_member():
    s = Session()
    _eval_ok(s, 'group(box(1, 1, 1), box(0.5, 0.5, 0.5), name="g") | swap_asset("g.1", sphere(0.5))')
    assert "g.1" in s.state.scene.names("all")
    assert len(s.state.scene.get_mesh("g.1")["positions"]) > 8


def test_export_to_blender_fixes(tmp_path: Path):
    s = Session()
    out_dir = tmp_path / "bl_bundle"
    _eval_ok(
        s,
        'box(1, 1, 1, name="oak") '
        '| add_area_light(position=(2, -2, 3), target=(0, 0, 0), shape="disc", width=1.5) '
        '| set_exposure(exposure=2.0) '
        '| set_backdrop(mode="transparent") '
        '| set_render_config(format="exr") '
        '| add_keyframe("oak", "position", 0, [0, 0, 0]) '
        '| add_keyframe("oak", "position", 24, [1, 0, 0]) '
        f'| export_to_blender("{out_dir.as_posix()}")',
    )
    render_py = (out_dir / "render.py").read_text(encoding="utf-8")
    assert "math.log2" in render_py
    assert 'in ("disc", "disk")' in render_py
    assert '"trunk"' not in render_py.split("_HELPER_TOKENS")[1].split(")")[0]
    assert "film_transparent" in render_py
    assert "render.exr" in render_py
    assert "keyframes" in render_py


def test_rust_parent_cycle_and_obj_traversal_and_blueprint_assert_gate(tmp_path: Path):
    # Parent cycles rejected in set_part_meta.
    sc = Scene()
    sc.add_box(1.0, 1.0, 1.0, "a")
    sc.add_box(1.0, 1.0, 1.0, "b")
    with pytest.raises(ValueError):
        sc.set_part_meta("a", parent="a")
    sc.set_part_meta("b", parent="a")
    with pytest.raises(ValueError):
        sc.set_part_meta("a", parent="b")

    # OBJ mtllib path traversal rejected cleanly with warning.
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "secret.mtl").write_text("newmtl leak\nKd 1 0 0\n", encoding="utf-8")
    obj_file = sub / "mesh.obj"
    obj_file.write_text(
        "mtllib ../secret.mtl\nusemtl leak\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        encoding="utf-8",
    )
    imp = Scene()
    stats = json.loads(imp.import_mesh(str(obj_file), 1.0, None))
    assert any("rejected" in w.lower() or "escapes" in w.lower() for w in stats["warnings"])

    # export_blueprint must be gated by --assert.
    s = Session()
    bp = tmp_path / "bp.svg"
    res = s.eval(
        f'box(10, 10, 10, name="big") | export_blueprint("{bp.as_posix()}")',
        assertions=["max_size_m=1.0"],
    )
    assert not res["ok"]
    assert not bp.exists()


def test_compressed_glb_preserves_world_normals_under_nonuniform_scale(tmp_path: Path):
    # Stretched 10 x 1 x 1 wedge with a 45-degree sloped face: quantized local normals
    # must pre-compensate for non-uniform node scale so (S^-1)^T recovers true world normals.
    sc = Scene()
    sc.add_prism([[(0.0, 0.0), (10.0, 0.0), (0.0, 1.0)]], 1.0, "wedge")
    glb_path = tmp_path / "wedge_q.glb"
    sc.write_compressed_glb(str(glb_path), 1.0, 14, None)
    data = glb_path.read_bytes()
    json_len = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len + 8
    geom_node = [n for n in doc["nodes"] if "mesh" in n][0]
    sx, sy, sz = geom_node["scale"]
    prim = doc["meshes"][0]["primitives"][0]
    nrm_acc = doc["accessors"][prim["attributes"]["NORMAL"]]
    bv = doc["bufferViews"][nrm_acc["bufferView"]]
    base = bin_off + bv["byteOffset"]
    stride = bv.get("byteStride", 8)
    # Check that transforming the stored local normal by (S^-1)^T matches the true sloped normal
    # (which in glTF coords has |nx/nz| = 1/10 = 0.1, NOT 1.0).
    found_slope = False
    for i in range(nrm_acc["count"]):
        qx, qy, qz = struct.unpack_from("<hhh", data, base + i * stride)
        nx, ny, nz = qx / 32767.0, qy / 32767.0, qz / 32767.0
        # World normal = normalize(local_n / scale)
        wx, wy, wz = nx / sx, ny / sy, nz / sz
        wl = math.sqrt(wx * wx + wy * wy + wz * wz)
        if wl > 1e-6:
            wx, wy, wz = wx / wl, wy / wl, wz / wl
            if abs(wx) > 0.05 and abs(wz) > 0.5:
                found_slope = True
                # True slope normal has |wx| ≈ 1/sqrt(101) ≈ 0.0995, |wz| ≈ 10/sqrt(101) ≈ 0.995
                assert abs(abs(wx) - 1.0 / math.sqrt(101.0)) < 0.02
                assert abs(abs(wz) - 10.0 / math.sqrt(101.0)) < 0.02
    assert found_slope
