"""Milestone 5 end-to-end tests: fx, arch, nature, vision, layout packs & packaging."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import pytest

from nullmesh import Session
from nullmesh.registry import PACKS

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_png_rgb(path: Path) -> tuple[int, int, bytes]:
    """Minimal stdlib-only PNG decoder returning `(width, height, raw_rgb8)` (no NumPy/Pillow)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"not a PNG: {path}"
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    assert bit_depth == 8 and color_type in (2, 6), f"unsupported PNG mode {bit_depth}/{color_type}"
    bpp = 3 if color_type == 2 else 4
    raw = zlib.decompress(bytes(idat))
    stride = width * bpp
    recon = bytearray(height * stride)
    for y in range(height):
        ftype = raw[y * (stride + 1)]
        row_in = raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)]
        row_out = y * stride
        for x in range(stride):
            a = recon[row_out + x - bpp] if x >= bpp else 0
            b = recon[row_out - stride + x] if y > 0 else 0
            c = recon[row_out - stride + x - bpp] if (y > 0 and x >= bpp) else 0
            val = row_in[x]
            if ftype == 0:
                p = 0
            elif ftype == 1:
                p = a
            elif ftype == 2:
                p = b
            elif ftype == 3:
                p = (a + b) >> 1
            elif ftype == 4:
                pa = abs(b - c)
                pb = abs(a - c)
                pc = abs(a + b - 2 * c)
                p = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            else:
                raise AssertionError(f"unsupported PNG filter {ftype}")
            recon[row_out + x] = (val + p) & 0xFF
    if bpp == 3:
        return width, height, bytes(recon)
    rgb = bytearray(width * height * 3)
    for i in range(width * height):
        rgb[i * 3 : i * 3 + 3] = recon[i * 4 : i * 4 + 3]
    return width, height, bytes(rgb)


def _mean_luma(rgb: bytes) -> float:
    total = 0
    px = len(rgb) // 3
    for i in range(0, len(rgb), 3):
        total += rgb[i] + rgb[i + 1] + rgb[i + 2]
    return total / (px * 3.0)


def _mean_abs_diff(a: bytes, b: bytes) -> float:
    assert len(a) == len(b)
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def _eval_ok(session: Session, pipeline: str, assertions=None) -> dict:
    res = session.eval(pipeline, assertions=assertions)
    assert res["ok"], f"pipeline failed: {res}"
    return res


def test_fx_pack_all_5_commands_role_seed_and_render(tmp_path):
    s1 = Session()
    _eval_ok(
        s1,
        'box(1, 1, 1, name="core") '
        '| add_god_rays(count=3, seed=7) '
        '| add_dust_motes(count=20, seed=7) '
        '| add_rain_particles(count=24, seed=7) '
        '| add_laser_beam(start=(-1.5, 0, 0.2), end=(1.5, 0, 0.2), radius=0.03) '
        '| add_particle_shell("core", count=24, seed=7)',
        assertions=["no_collisions=true", "min_wall_mm=500"],
    )
    parts = s1.state.scene.names("all")
    assert len(parts) == 1 + 3 + 20 + 24 + 1 + 24
    # Confirm deterministic seed produces identical geometry & bounds.
    s2 = Session()
    _eval_ok(
        s2,
        'box(1, 1, 1, name="core") '
        '| add_god_rays(count=3, seed=7) '
        '| add_dust_motes(count=20, seed=7) '
        '| add_rain_particles(count=24, seed=7) '
        '| add_laser_beam(start=(-1.5, 0, 0.2), end=(1.5, 0, 0.2), radius=0.03) '
        '| add_particle_shell("core", count=24, seed=7)',
    )
    assert s1.state.stats()["bbox"] == s2.state.stats()["bbox"]
    assert s1.state.stats()["volume"] == s2.state.stats()["volume"]

    # Confirm FX-only scene renders non-blank via additive wgpu pipeline.
    fx_only = Session()
    out_fx = tmp_path / "fx_only.png"
    res = _eval_ok(
        fx_only,
        f'add_god_rays(count=4, height=4.0, radius=0.5, opacity=0.35) '
        f'| add_laser_beam(start=(-2, -1, 0), end=(2, 1, 1.5), radius=0.06, strength=14.0) '
        f'| frame_camera("3/4_hero") '
        f'| render("{out_fx}", mode="realtime", res=240)',
    )
    meta = res["outputs"][-1]
    assert not meta["is_blank"]
    assert meta["alpha_coverage_pct"] > 0.5
    _, _, rgb = _read_png_rgb(out_fx)
    assert _mean_luma(rgb) > 5.0

    # Verify laser beam end points align accurately.
    ls = Session()
    _eval_ok(ls, 'add_laser_beam(start=(0, 0, 0), end=(3, 4, 0), radius=0.05, name="beam")')
    lo, hi = ls.state.scene.bounds("beam")
    assert lo[0] < 0.05 and hi[0] > 2.95
    assert lo[1] < 0.05 and hi[1] > 3.95


def test_arch_pack_all_6_commands_watertight_and_volume():
    s = Session()
    res = _eval_ok(s, 'add_wall(width=6.0, height=3.0, thickness=0.25, name="w")')
    v_wall = res["scene"]["volume"]
    assert v_wall == pytest.approx(6.0 * 3.0 * 0.25, rel=1e-4)
    assert res["scene"]["watertight"]

    res_win = _eval_ok(s, 'cut_window("w", pos=(-1.2, 0), width=1.2, height=1.0, sill=1.0, frame=False)')
    v_after_win = res_win["scene"]["volume"]
    assert v_after_win == pytest.approx(v_wall - 1.2 * 1.0 * 0.25, rel=1e-3)
    assert res_win["scene"]["watertight"]

    res_door = _eval_ok(s, 'cut_doorway("w", pos=(1.4, 0), width=1.0, height=2.1)')
    v_after_door = res_door["scene"]["volume"]
    assert v_after_door == pytest.approx(v_after_win - 1.0 * 2.1 * 0.25, rel=1e-3)
    assert res_door["scene"]["watertight"]

    # Window with surround frame stays watertight and non-colliding.
    sf = Session()
    _eval_ok(
        sf,
        'add_wall(width=5.0, height=3.0, thickness=0.2, name="fw") '
        '| cut_window("fw", width=1.2, height=1.2, sill=0.9, frame=True)',
        assertions=["watertight=true", "no_collisions=true"],
    )
    assert any(n.startswith("fw_window_frame.") for n in sf.state.scene.names("all"))

    # Staircase is a single watertight stepped solid.
    st = Session()
    res_st = _eval_ok(st, 'add_staircase(steps=8, width=1.2, rise=0.2, run=0.3, pos=(1, 2, 0), name="st")')
    assert res_st["scene"]["parts"] == ["st"]
    assert res_st["scene"]["watertight"]
    assert res_st["scene"]["bbox"]["min"][0] == pytest.approx(1.0, abs=1e-5)
    assert res_st["scene"]["bbox"]["min"][2] == pytest.approx(0.0, abs=1e-5)
    assert res_st["scene"]["bbox"]["max"][2] == pytest.approx(1.6, abs=1e-5)
    # Volume of n-step solid = sum_{k=1..n}(k) * rise * run * width.
    expected_vol = (8 * 9 / 2) * 0.2 * 0.3 * 1.2
    assert res_st["scene"]["volume"] == pytest.approx(expected_vol, rel=1e-4)

    # City block is watertight, deterministic, and collision-free.
    cb1 = Session()
    r1 = _eval_ok(cb1, 'add_city_block(width=18, depth=16, buildings=6, seed=99, name="blk")',
                  assertions=["watertight=true", "no_collisions=true"])
    assert len(r1["scene"]["parts"]) == 7  # plinth + 6 buildings
    cb2 = Session()
    r2 = _eval_ok(cb2, 'add_city_block(width=18, depth=16, buildings=6, seed=99, name="blk")')
    assert r1["scene"]["volume"] == r2["scene"]["volume"]

    # Road with raised curbs is watertight and properly oriented.
    rd = Session()
    rr = _eval_ok(rd, 'add_road(length=12.0, width=5.0, thickness=0.1, curb_height=0.15, name="rd")',
                  assertions=["watertight=true"])
    assert rr["scene"]["bbox"]["size"] == pytest.approx([12.0, 5.0, 0.25], abs=1e-4)
    assert rr["scene"]["bbox"]["min"][2] == pytest.approx(0.0, abs=1e-5)


def test_nature_pack_all_5_commands_watertight_and_bvh_scatter():
    s = Session()
    res = _eval_ok(
        s,
        'add_terrain(size=12.0, depth=10.0, height=1.8, resolution=20, seed=42, base_thickness=0.5, name="terr")',
        assertions=["watertight=true"],
    )
    assert res["scene"]["watertight"]
    assert res["scene"]["bbox"]["min"][2] == pytest.approx(0.0, abs=1e-5)
    assert res["scene"]["bbox"]["max"][2] == pytest.approx(2.3, abs=1e-5)

    # Scatter trees via downward BVH raycast (also verify keyword shape= works in DSL).
    sc_res = _eval_ok(
        s,
        'scatter_on_surface("terr", cone(0.25, 1.0), count=10, max_slope_deg=45.0, seed=11)',
    )
    info = sc_res["outputs"][-1]
    assert info["type"] == "scatter"
    assert info["placed"] >= 1
    for name in s.state.scene.names("scatter1"):
        lo, hi = s.state.scene.bounds(name)
        cx, cy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
        hit = s.state.scene.raycast_surface_z("terr", cx, cy)
        assert hit is not None
        hz, n = hit
        assert lo[2] == pytest.approx(hz, abs=1e-3), f"{name} not seated on terrain"
        slope = math.degrees(math.acos(max(-1.0, min(1.0, n[2]))))
        assert slope <= 45.0 + 1e-3

    # Strict max_slope_deg=0 skips sloped hits cleanly without crashing.
    slope_zero = Session()
    _eval_ok(
        slope_zero,
        'add_terrain(size=8.0, height=3.0, resolution=16, seed=5, name="steep") '
        '| scatter_on_surface("steep", shape=box(0.2, 0.2, 0.2), count=5, max_slope_deg=0.0, seed=3)',
    )

    # Puddles, moss, and convex-hull rubble all generate watertight parts seated on terrain.
    _eval_ok(
        s,
        'add_puddles(target="terr", count=3, seed=5) '
        '| add_moss(target="terr", count=5, seed=6) '
        '| add_rubble(target="terr", count=6, seed=7)',
        assertions=["watertight=true"],
    )
    assert len(s.state.scene.names("puddles")) == 3
    assert len(s.state.scene.names("moss")) == 5
    assert len(s.state.scene.names("rubble")) == 6


def test_vision_pack_all_6_commands_no_numpy_pillow(tmp_path):
    s = Session()
    _eval_ok(
        s,
        'box(1.0, 1.0, 1.0, name="near_box") | translate("near_box", x=-1.0, y=-1.5) | apply_material("near_box", "brushed_metal") '
        '| sphere(0.6, name="far_ball") | translate("far_ball", x=1.2, y=1.5) | apply_material("far_ball", "ceramic_white") '
        '| add_studio_light("three_point") '
        '| frame_camera("3/4_hero")',
    )

    p_depth_inv = tmp_path / "depth_inv.png"
    p_depth_raw = tmp_path / "depth_raw.png"
    p_nrm_cam = tmp_path / "nrm_cam.png"
    p_nrm_wld = tmp_path / "nrm_wld.png"
    p_id = tmp_path / "id_mask.png"
    p_clay = tmp_path / "clay.png"
    p_orig = tmp_path / "orig.png"
    p_sheet = tmp_path / "sheet.png"
    p_diff = tmp_path / "diff.png"

    res = _eval_ok(
        s,
        f'render_depth_map("{p_depth_inv}", res=180, invert=True) '
        f'| render_depth_map("{p_depth_raw}", res=180, invert=False) '
        f'| render_normal_map("{p_nrm_cam}", res=180, space="camera") '
        f'| render_normal_map("{p_nrm_wld}", res=180, space="world") '
        f'| render_id_mask("{p_id}", res=180) '
        f'| render("{p_orig}", mode="realtime", res=180) '
        f'| render_clay_pass("{p_clay}", res=180) '
        f'| render_contact_sheet("{p_sheet}", cols=3, rows=2, res=96, elevation_deg=25)',
    )
    outs = {o["type"]: o for o in res["outputs"] if o["type"] != "normal_map"}
    normals = [o for o in res["outputs"] if o["type"] == "normal_map"]
    depths = [o for o in res["outputs"] if o["type"] == "depth_map"]
    assert len(depths) == 2 and len(normals) == 2

    # Depth maps: non-blank, gradient varies, invert flips values cleanly.
    wi, hi, d_inv = _read_png_rgb(p_depth_inv)
    wr, hr, d_raw = _read_png_rgb(p_depth_raw)
    assert (wi, hi) == (wr, hr) == (320, 180)
    unique_inv = set(d_inv[::3])
    assert len(unique_inv) > 20, "depth map should contain a real depth gradient"
    # Every pixel in invert=True is near (255 - raw).
    max_flip_err = max(abs((a + b) - 255) for a, b in zip(d_inv, d_raw))
    assert max_flip_err <= 2, f"invert mismatch max_flip_err={max_flip_err}"

    # Normal maps: camera vs world differ sharply on foreground pixels and carry non-gray RGB channels.
    _, _, nc = _read_png_rgb(p_nrm_cam)
    _, _, nw = _read_png_rgb(p_nrm_wld)
    fg_diffs = [
        abs(nc[i + c] - nw[i + c])
        for i in range(0, len(nc), 3)
        if nc[i] or nc[i + 1] or nc[i + 2]
        for c in range(3)
    ]
    assert len(fg_diffs) > 1000
    assert (sum(fg_diffs) / len(fg_diffs)) > 25.0
    assert _mean_abs_diff(nc, nw) > 1.0
    rgb_spread = sum(1 for i in range(0, len(nc), 3) if max(nc[i : i + 3]) - min(nc[i : i + 3]) > 25)
    assert rgb_spread > 500

    # ID mask: exact flat hex legend colors appear in PNG.
    id_meta = outs["id_mask"]
    legend = id_meta["legend"]
    assert set(legend.keys()) == {"near_box", "far_ball"}
    assert len(set(legend.values())) == 2
    _, _, id_rgb = _read_png_rgb(p_id)
    found_colors = {(id_rgb[i], id_rgb[i + 1], id_rgb[i + 2]) for i in range(0, len(id_rgb), 3)}
    for part_name, hex_col in legend.items():
        expected_rgb = (int(hex_col[1:3], 16), int(hex_col[3:5], 16), int(hex_col[5:7], 16))
        assert expected_rgb in found_colors, f"legend color {hex_col} for {part_name} missing in PNG"

    # Clay pass does not mutate scene materials (second orig render matches first byte-for-byte).
    _, _, orig_rgb = _read_png_rgb(p_orig)
    _, _, clay_rgb = _read_png_rgb(p_clay)
    assert _mean_abs_diff(orig_rgb, clay_rgb) > 1.0
    p_orig2 = tmp_path / "orig2.png"
    _eval_ok(s, f'render("{p_orig2}", mode="realtime", res=180)')
    cmp_same = _eval_ok(s, f'compare_render("{p_orig}", "{p_orig2}")')["outputs"][0]
    assert cmp_same["rmse"] == 0.0
    assert cmp_same["identical"] is True
    assert cmp_same["psnr_db"] is None
    assert cmp_same["changed_pct"] == 0.0

    # Contact sheet has exact cols*res x rows*res dimensions and is non-blank.
    sw, sh, _ = _read_png_rgb(p_sheet)
    assert (sw, sh) == (3 * 96, 2 * 96)
    assert not outs["contact_sheet"]["is_blank"]

    # compare_render on different renders computes RMSE > 0 and writes heatmap PNG.
    cmp_diff = _eval_ok(s, f'compare_render("{p_orig}", "{p_clay}", diff_out="{p_diff}")')["outputs"][0]
    assert cmp_diff["rmse"] > 0.0
    assert cmp_diff["identical"] is False
    assert cmp_diff["psnr_db"] > 0.0
    assert cmp_diff["changed_pct"] > 0.0
    assert p_diff.is_file()
    dw, dh, _ = _read_png_rgb(p_diff)
    assert (dw, dh) == (320, 180)

    # Dimension mismatch returns actionable JSON error.
    bad = s.eval(f'compare_render("{p_orig}", "{p_sheet}")')
    assert not bad["ok"] and "mismatch" in bad["error"].lower()


def test_layout_pack_all_6_commands_and_blueprint_svg(tmp_path):
    s = Session()
    _eval_ok(
        s,
        'box(2, 2, 1, name="base") | translate("base", z=5.0) | snap_to_floor("base", z=0.0) '
        '| box(1, 1, 0.8, name="top") | stack_vertical("top", on="base", gap=0.2, align="center") '
        '| box(1, 1, 1, name="aside") | snap_to_floor("aside", z=0.0) | translate("aside", x=3.5)',
    )
    lo_b, hi_b = s.state.scene.bounds("base")
    lo_t, hi_t = s.state.scene.bounds("top")
    assert lo_b[2] == pytest.approx(0.0, abs=1e-6)
    assert lo_t[2] == pytest.approx(hi_b[2] + 0.2, abs=1e-6)
    assert (lo_t[0] + hi_t[0]) * 0.5 == pytest.approx((lo_b[0] + hi_b[0]) * 0.5, abs=1e-6)

    # Clearance: base x in [-1, 1], aside x in [3, 4] -> exact distance 2.0.
    clr = _eval_ok(s, 'measure_clearance("base", "aside")')["outputs"][0]
    assert clr["colliding"] is False
    assert clr["distance"] == pytest.approx(2.0, abs=1e-5)

    # Move aside to overlap base and verify check_collision + measure_clearance.
    _eval_ok(s, 'translate("aside", x=-2.5)')
    col = _eval_ok(s, 'check_collision("base", other="aside")')["outputs"][0]
    assert col["colliding"] is True and col["count"] == 1
    clr_hit = _eval_ok(s, 'measure_clearance("base", "aside")')["outputs"][0]
    assert clr_hit["colliding"] is True and clr_hit["distance"] == 0.0

    # auto_reframe + export_blueprint SVG validity.
    p_svg = tmp_path / "sheet.svg"
    res = _eval_ok(s, f'auto_reframe("base", fill=0.72) | export_blueprint("{p_svg}")')
    bp_meta = res["outputs"][-1]
    assert bp_meta["type"] == "blueprint"
    assert bp_meta["edge_count"] > 12
    assert bp_meta["units"] == "m"
    svg_text = p_svg.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert "<line " in svg_text
    for panel in ("FRONT", "RIGHT", "TOP", "ISO"):
        assert panel in svg_text
    assert " m" in svg_text


def test_lazy_loading_all_m5_packs(tmp_path):
    depth_out = str(tmp_path / "d.png")
    cases = [
        ('add_god_rays(count=2)', ["fx"]),
        ('add_wall(name="w")', ["arch"]),
        ('add_terrain(resolution=6)', ["nature"]),
        (f'render_depth_map("{depth_out}", res=64)', ["vision"]),
        ('snap_to_floor("box1")', ["layout"]),
    ]
    for pipeline, expected_packs in cases:
        code = f"""
import json, sys
from nullmesh import Session
s = Session()
assert s.eval('box(1,1,1)')["ok"]
before = sorted(m.rsplit(".", 1)[1] for m in sys.modules if m.startswith("nullmesh.packs."))
s.eval({pipeline!r})
after = sorted(m.rsplit(".", 1)[1] for m in sys.modules if m.startswith("nullmesh.packs."))
print(json.dumps([before, after]))
"""
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        before, after = json.loads(out.stdout)
        assert before == [], f"core command eagerly imported packs: {before}"
        assert after == expected_packs, f"{pipeline}: expected {expected_packs}, got {after}"


def test_packaging_metadata_and_manifest_count():
    import tomllib

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = data["project"]
    assert proj["dependencies"] == ["pyyaml>=6"]
    extras = proj["optional-dependencies"]
    for key in ("dev", "mcp", "pathtrace", "video", "all"):
        assert key in extras, f"missing optional extra '{key}'"
    assert "fastmcp" in " ".join(extras["mcp"])
    assert "mitsuba" in " ".join(extras["pathtrace"])
    assert "drjit" in " ".join(extras["pathtrace"])
    assert "imageio-ffmpeg" in " ".join(extras["video"])
    assert "nullmesh-mcp" in proj["scripts"]
    assert "nullmesh" in proj["scripts"]

    # Exactly 263 pack commands across all 27 lazy-loaded packs (+ 39 core = 302 total).
    pack_counts = {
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
    assert len(pack_counts) == 27
    assert set(PACKS.values()) == set(pack_counts)
    for pack, expected in pack_counts.items():
        actual = sum(1 for p in PACKS.values() if p == pack)
        assert actual == expected, f"pack {pack}: expected {expected}, got {actual}"
    assert len(PACKS) == 263
