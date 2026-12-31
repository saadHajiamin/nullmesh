"""Tests for v0.1.1 Photoreal Cycles Upgrade: Poly Haven fetcher, carved/masked puddles, linked instancing, rain & render.py."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

from nullmesh import Session
from nullmesh.packs import assets_uv

REPO_ROOT = Path(__file__).resolve().parent.parent


def _eval_ok(session: Session, pipeline: str) -> dict:
    res = session.eval(pipeline)
    assert res["ok"], f"pipeline failed: {pipeline!r} -> {res}"
    return res


def test_fetch_polyhaven_hdri_default_2k_and_cache(tmp_path, monkeypatch):
    nm_home = tmp_path / "nm"
    monkeypatch.setenv("NULLMESH_HOME", str(nm_home))
    calls: list[str] = []

    hdri_meta = {
        "hdri": {
            "2k": {"hdr": {"url": "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/mossy_forest_2k.hdr"}},
            "1k": {"hdr": {"url": "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/mossy_forest_1k.hdr"}},
        }
    }

    def fake_get(url: str, timeout: float = 60.0) -> bytes:
        calls.append(url)
        if url.endswith("/files/mossy_forest"):
            return json.dumps(hdri_meta).encode("utf-8")
        if url.endswith("mossy_forest_2k.hdr"):
            return b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x00\x00\x00\x00"
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(assets_uv, "_http_get_bytes", fake_get)

    s1 = Session()
    r1 = _eval_ok(s1, 'fetch_polyhaven("mossy_forest")')
    out1 = r1["outputs"][0]
    assert out1["kind"] == "hdri"
    assert out1["res"] == "2k"
    assert out1["cached"] is False
    assert Path(out1["path"]).is_file()
    assert str(nm_home / "assets" / "polyhaven") in out1["path"]
    ld = json.loads(s1.state.scene.get_lookdev_json())
    assert ld["hdri_path"] == out1["path"]
    assert len(calls) == 2

    # Second call hits local cache with zero HTTP calls.
    calls.clear()
    s2 = Session()
    r2 = _eval_ok(s2, 'fetch_polyhaven("mossy_forest")')
    assert r2["outputs"][0]["cached"] is True
    assert r2["outputs"][0]["path"] == out1["path"]
    assert calls == []


def test_fetch_polyhaven_texture_terrain_uvs_and_cache(tmp_path, monkeypatch):
    nm_home = tmp_path / "nm"
    monkeypatch.setenv("NULLMESH_HOME", str(nm_home))
    calls: list[str] = []

    tex_meta = {
        "Diffuse": {"2k": {"jpg": {"url": "https://dl.polyhaven.org/file/ph/diff_2k.jpg"}}},
        "Rough": {"2k": {"jpg": {"url": "https://dl.polyhaven.org/file/ph/rough_2k.jpg"}}},
        "nor_gl": {"2k": {"png": {"url": "https://dl.polyhaven.org/file/ph/nor_gl_2k.png"}}},
        "Displacement": {"2k": {"png": {"url": "https://dl.polyhaven.org/file/ph/disp_2k.png"}}},
        "AO": {"2k": {"jpg": {"url": "https://dl.polyhaven.org/file/ph/ao_2k.jpg"}}},
    }

    def fake_get(url: str, timeout: float = 60.0) -> bytes:
        calls.append(url)
        if url.endswith("/files/brown_mud_leaves_01"):
            return json.dumps(tex_meta).encode("utf-8")
        return b"FAKE_TEX_" + url.rsplit("/", 1)[-1].encode("utf-8")

    monkeypatch.setattr(assets_uv, "_http_get_bytes", fake_get)

    s = Session()
    _eval_ok(
        s,
        'add_terrain(size=12, depth=12, height=0.8, resolution=16, seed=3, base_thickness=0.5, name="ground") '
        '| fetch_polyhaven("brown_mud_leaves_01", kind="texture", target="ground", scale=4.0, displacement_strength=0.04)',
    )
    mesh = s.state.scene.get_mesh("ground")
    assert len(mesh["uvs"]) == len(mesh["positions"])
    extra = json.loads(s.state.scene.get_extra_json())
    pbr = extra["pbr_textures"]["ground"]
    for key in ("albedo", "roughness", "normal", "displacement", "ao"):
        assert Path(pbr[key]).is_file(), f"missing downloaded map {key}"
    assert pbr["uv_scale"] == [4.0, 4.0]
    assert pbr["displacement_strength"] == 0.04
    assert len(calls) == 6

    calls.clear()
    s2 = Session()
    r2 = _eval_ok(s2, 'add_terrain(size=12, resolution=10, name="g") | fetch_polyhaven("brown_mud_leaves_01", kind="texture", target="g")')
    assert r2["outputs"][0]["cached"] is True
    assert calls == []


def test_fetch_polyhaven_model_include_and_guards(tmp_path, monkeypatch):
    nm_home = tmp_path / "nm"
    monkeypatch.setenv("NULLMESH_HOME", str(nm_home))

    model_meta = {
        "blend": {
            "2k": {
                "blend": {
                    "url": "https://dl.polyhaven.org/file/ph/fir_tree_01_2k.blend",
                    "include": {
                        "textures/fir_bark_2k.png": {
                            "url": "https://dl.polyhaven.org/file/ph/textures/fir_bark_2k.png"
                        }
                    },
                }
            }
        }
    }
    bad_meta = {
        "blend": {
            "2k": {
                "blend": {
                    "url": "https://dl.polyhaven.org/file/ph/bad_2k.blend",
                    "include": {
                        "../escape.png": {
                            "url": "https://dl.polyhaven.org/file/ph/escape.png"
                        }
                    },
                }
            }
        }
    }

    def fake_get(url: str, timeout: float = 60.0) -> bytes:
        if url.endswith("/files/fir_tree_01"):
            return json.dumps(model_meta).encode("utf-8")
        if url.endswith("/files/bad_asset"):
            return json.dumps(bad_meta).encode("utf-8")
        return b"BLENDER_OR_TEX"

    monkeypatch.setattr(assets_uv, "_http_get_bytes", fake_get)

    s = Session()
    r = _eval_ok(s, 'fetch_polyhaven("fir_tree_01", kind="model", name="fir_tree")')
    out = r["outputs"][0]
    blend_p = Path(out["path"])
    assert blend_p.is_file()
    assert (blend_p.parent / "textures" / "fir_bark_2k.png").is_file()
    extra = json.loads(s.state.scene.get_extra_json())
    assert extra["external_assets"]["fir_tree"]["path"] == str(blend_p)

    # Path traversal and invalid parameter guards.
    assert not s.eval('fetch_polyhaven("bad_asset", kind="model")')["ok"]
    assert not s.eval('fetch_polyhaven("../evil", kind="model")')["ok"]
    assert not s.eval('fetch_polyhaven("fir_tree_01", kind="bogus")')["ok"]
    assert not s.eval('fetch_polyhaven("fir_tree_01", kind="model", res="8k_bad")')["ok"]


def test_add_puddles_organic_mask_and_basin():
    # Organic mode: watertight + irregular radial contour + water tag
    s_org = Session()
    _eval_ok(s_org, 'box(12, 12, 0.2, name="floor") | translate("floor", 0, 0, -0.1) | add_puddles(target="floor", mode="organic", count=3, radius=0.9, seed=7, name="pud")')
    wt_org = json.loads(s_org.state.scene.check_watertight_json("all"))
    assert wt_org["watertight"], wt_org
    pud_names = [n for n in s_org.state.scene.names("all") if n.startswith("pud")]
    assert len(pud_names) == 3
    m0 = s_org.state.scene.get_mesh(pud_names[0])
    lo, hi = s_org.state.scene.bounds(pud_names[0])
    cx, cy = (lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5
    top_rs = [math.hypot(p[0] - cx, p[1] - cy) for p in m0["positions"] if p[2] > (lo[2] + hi[2]) * 0.5 and math.hypot(p[0] - cx, p[1] - cy) > 1e-3]
    assert max(top_rs) / min(top_rs) > 1.15
    assert "water" in (s_org.state.scene.get_part_meta(pud_names[0]).get("tags") or [])

    # Mask mode: zero extra mesh parts + puddle_masks + wetness
    s_mask = Session()
    _eval_ok(s_mask, 'box(10, 10, 0.2, name="road") | add_puddles(target="road", mode="mask", count=3, radius=2.0, seed=5)')
    assert s_mask.state.scene.names("all") == ["road"]
    extra_m = json.loads(s_mask.state.scene.get_extra_json())
    assert "road" in extra_m["puddle_masks"]
    assert s_mask.state.scene.get_mesh("road")["material"]["wetness"] > 0.5

    # Basin mode: carved terrain + enclosed IOR 1.333 water sheet + shoreline_wetness
    s_basin = Session()
    r = _eval_ok(
        s_basin,
        'add_terrain(size=24, depth=24, height=1.0, resolution=48, seed=42, base_thickness=0.5, name="ground") '
        '| add_puddles(target="ground", mode="basin", radius=3.0, depth=0.35, center=(0.0, -2.0), shoreline_wet_width=0.5, ripple_strength=0.02, seed=7, name="puddle")',
    )
    wt_b = json.loads(s_basin.state.scene.check_watertight_json("all"))
    assert wt_b["watertight"], wt_b
    water_z = r["outputs"][0]["water_level"]
    g_mesh = s_basin.state.scene.get_mesh("ground")
    center_zs = [p[2] for p in g_mesh["positions"] if p[2] > 0.01 and math.hypot(p[0], p[1] + 2.0) < 1.0]
    assert center_zs and min(center_zs) < water_z
    p_mat = s_basin.state.scene.get_mesh("puddle")["material"]
    assert abs(p_mat["ior"] - 1.333) < 1e-4
    assert p_mat["shader_mode"] == "glass"
    assert "water" in (s_basin.state.scene.get_part_meta("puddle").get("tags") or [])
    extra_b = json.loads(s_basin.state.scene.get_extra_json())
    wet_g = extra_b["shoreline_wetness"]["ground"]
    assert abs(wet_g["water_level"] - water_z) < 1e-6
    assert wet_g["basin_center"] == [0.0, -2.0]
    assert wet_g["basin_radius"] == 3.0
    assert wet_g["wet_roughness"] >= 0.2
    assert wet_g["wet_coat"] <= 0.3


def test_scatter_asset_filters_and_no_glb_bloat(tmp_path):
    dummy_blend = tmp_path / "fir_tree.blend"
    dummy_blend.write_bytes(b"BLENDER-v402dummy")

    s = Session()
    r_b = _eval_ok(
        s,
        'add_terrain(size=30, depth=30, height=1.0, resolution=40, seed=42, base_thickness=0.5, name="ground") '
        '| add_puddles(target="ground", mode="basin", radius=3.0, depth=0.35, center=(0.0, -2.0), seed=7, name="puddle")',
    )
    water_z = r_b["outputs"][0]["water_level"]
    glb_before = tmp_path / "before.glb"
    s.state.scene.write_glb(str(glb_before), 1.0)
    parts_before = list(s.state.scene.names("all"))

    r_sc = _eval_ok(
        s,
        f'scatter_asset(target="ground", asset={json.dumps(str(dummy_blend))}, count=25, min_spacing=1.5, '
        'exclude_center=(0.0, -2.0), exclude_radius=3.8, avoid_water=True, sink=0.0, seed=9, name="trees")',
    )
    assert r_sc["outputs"][0]["placed"] >= 10
    assert list(s.state.scene.names("all")) == parts_before

    glb_after = tmp_path / "after.glb"
    s.state.scene.write_glb(str(glb_after), 1.0)
    assert glb_after.stat().st_size == glb_before.stat().st_size

    extra = json.loads(s.state.scene.get_extra_json())
    insts = extra["asset_scatters"][0]["instances"]
    for i, a in enumerate(insts):
        ax, ay, az = a["position"]
        assert az > water_z + 0.03
        assert math.hypot(ax, ay + 2.0) >= 3.8 - 1e-4
        for b in insts[i + 1 :]:
            bx, by, _ = b["position"]
            assert math.hypot(ax - bx, ay - by) >= 1.5 - 1e-4

    # Forwarded cleanly by export_to_blender
    bundle = tmp_path / "bundle"
    _eval_ok(s, f'export_to_blender(out_dir={json.dumps(str(bundle))}, format="glb", run=False)')
    manifest = json.loads((bundle / "scene.json").read_text(encoding="utf-8"))
    for key in ("pbr_textures", "shoreline_wetness", "puddle_masks", "external_assets", "asset_scatters"):
        assert key in manifest
    assert len(manifest["asset_scatters"]) == 1
    assert len(manifest["asset_scatters"][0]["instances"]) == len(insts)


def test_scatter_asset_ring_and_clump(tmp_path):
    dummy_blend = tmp_path / "fern.blend"
    dummy_blend.write_bytes(b"BLENDER-v402dummy")

    s = Session()
    _eval_ok(
        s,
        'add_terrain(size=30, depth=30, height=0.8, resolution=40, seed=25, base_thickness=0.5, name="ground") '
        '| add_puddles(target="ground", mode="basin", radius=2.8, depth=0.35, center=(0.0, -2.5), seed=7, name="puddle")',
    )
    r_ring = _eval_ok(
        s,
        f'scatter_asset(target="ground", asset={json.dumps(str(dummy_blend))}, count=24, min_scale=0.8, max_scale=1.2, '
        'avoid_water=False, ring_center=(0.0, -2.5), min_radius=3.2, max_radius=5.0, clump=0.65, clump_radius=0.9, '
        'sink=0.0, seed=17, name="shore_ferns")',
    )
    assert r_ring["outputs"][0]["placed"] == 24
    extra = json.loads(s.state.scene.get_extra_json())
    insts = extra["asset_scatters"][0]["instances"]
    assert len(insts) == 24
    for item in insts:
        ax, ay, _ = item["position"]
        d = math.hypot(ax - 0.0, ay - (-2.5))
        assert 3.2 - 1e-4 <= d <= 5.0 + 1e-4, f"instance radius {d} outside [3.2, 5.0]"

    # Invalid ring/clump arguments rejected cleanly
    assert not s.eval(
        f'scatter_asset(target="ground", asset={json.dumps(str(dummy_blend))}, min_radius=5.0, max_radius=3.0)'
    )["ok"]
    assert not s.eval(
        f'scatter_asset(target="ground", asset={json.dumps(str(dummy_blend))}, clump=1.5)'
    )["ok"]
    assert not s.eval(
        f'scatter_asset(target="ground", asset={json.dumps(str(dummy_blend))}, clump_radius=0.0)'
    )["ok"]
    assert not s.eval(
        f'scatter_asset(target="ground", asset={json.dumps(str(dummy_blend))}, ring_center=(1.0,))'
    )["ok"]


def test_rain_particles_thin_and_translucent():
    s = Session()
    _eval_ok(s, 'box(2, 2, 2, name="b") | add_rain_particles(count=12, slant_deg=0.0, seed=5)')
    rain_parts = [n for n in s.state.scene.names("all") if "rain" in (s.state.scene.get_part_meta(n).get("tags") or [])]
    assert len(rain_parts) == 12
    for rn in rain_parts:
        lo, hi = s.state.scene.bounds(rn)
        assert (hi[0] - lo[0]) <= 0.006
        assert (hi[1] - lo[1]) <= 0.006
        mat = s.state.scene.get_mesh(rn)["material"]
        assert mat["opacity"] <= 0.3


def test_upgraded_render_py_ast_and_markers(tmp_path):
    rc_path = REPO_ROOT / "python" / "nullmesh" / "packs" / "render_config.py"
    rc_tree = ast.parse(rc_path.read_text(encoding="utf-8"), filename=str(rc_path))
    for node in ast.walk(rc_tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "bpy" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "bpy"

    s = Session()
    bundle = tmp_path / "b"
    _eval_ok(s, f'add_box(1, 1, 1, name="hero") | export_to_blender(out_dir={json.dumps(str(bundle))}, format="glb", run=False)')
    src = (bundle / "render.py").read_text(encoding="utf-8")
    ast.parse(src, filename="render.py")
    for marker in (
        "CombineXYZ",
        "SeparateXYZ",
        "NullMeshFogDomain",
        "ShaderNodeVolumeScatter",
        "-0.12",
        "pbr_textures",
        "shoreline_wetness",
        "puddle_masks",
        'shader_mode == "water" or "water" in tags',
        "COLLECTION",
        "OPENIMAGEDENOISE",
        "transparent_max_bounces",
        "visible_shadow = False",
        "ShaderNodeBsdfTransparent",
        "scene.collection.children.unlink(proto_root_col)",
        "fallback_cam",
        "_select_blend_collection",
        "data_to.collections",
        "basin_center",
        "MAXIMUM",
        "wet_coat_roughness",
        "_apply_shading",
        "EDGE_SPLIT",
        "_apply_ground",
        "NullMeshGround",
        "ShaderNodeBevel",
        "Anisotropic Rotation",
        "ShaderNodeAmbientOcclusion",
        "Pointiness",
        "carbon_fiber",
        "wood_grain",
        "marble",
        "_apply_compositor",
        "CompositorNodeGlare",
        "FOG_GLOW",
        "0.015",
        "clip_start",
    ):
        assert marker in src, f"missing expected marker {marker!r} in render.py"

    manifest = json.loads((bundle / "scene.json").read_text(encoding="utf-8"))
    for key in ("pbr_textures", "shoreline_wetness", "puddle_masks", "external_assets", "asset_scatters"):
        assert key in manifest


def test_progressive_disclosure_isolated_new_commands():
    code = """
import json, sys
from nullmesh import Session
s = Session()
r_search = s.eval('search_functions("polyhaven", limit=5)')
r_fetch = s.eval('get_function_schema("fetch_polyhaven")')
r_scat = s.eval('get_function_schema("scatter_asset")')
loaded = sorted(m.split(".")[-1] for m in sys.modules if m.startswith("nullmesh.packs.") and m != "nullmesh.packs")
print(json.dumps({
    "loaded": loaded,
    "search_ok": r_search["ok"],
    "search_names": [x["name"] for x in r_search["outputs"][0]["results"]],
    "fetch_params": [p["name"] for p in r_fetch["outputs"][0]["params"]],
    "scat_params": [p["name"] for p in r_scat["outputs"][0]["params"]],
}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    assert info["loaded"] == ["scene_graph"], info
    assert info["search_ok"] is True
    assert "fetch_polyhaven" in info["search_names"]
    assert "res" in info["fetch_params"]
    assert "avoid_water" in info["scat_params"]
