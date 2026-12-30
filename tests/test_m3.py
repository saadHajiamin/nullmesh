"""Milestone 3 tests: YAML macros, --assert spatial gates, 6-tool FastMCP stdio server, AGENTS.md."""

from __future__ import annotations

import asyncio
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from nullmesh import Session
from nullmesh._nullmesh import Scene
from nullmesh.dsl import scene_path

REPO_ROOT = Path(__file__).resolve().parent.parent


def cli(pipeline, cwd, env, *options):
    proc = subprocess.run(
        [sys.executable, "-m", "nullmesh.cli", *options, pipeline],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode, json.loads(proc.stdout)


def make_env(home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["NULLMESH_HOME"] = str(home)
    return env


def parse_png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def parse_mcp_result(res) -> dict:
    assert not res.is_error, res
    if res.structured_content is not None:
        return res.structured_content
    assert res.content, res
    return json.loads(res.content[0].text)


# ---------------------------------------------------------------------------
# 1. YAML Macro Registry
# ---------------------------------------------------------------------------

def test_macro_save_list_execute_and_flat_step_expansion(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("NULLMESH_HOME", str(home))

    s = Session("macro_scene")
    saved = s.eval(
        'save_macro("pedestal", '
        '["box({w}, {w}, {h}, name={label})", "translate({label}, z={z_off})", '
        '"apply_material({label}, \'matte_obsidian\')"], '
        'params={'
        '"w": {"type": "float", "default": 1.0, "min": 0.1, "max": 10.0}, '
        '"h": {"type": "float", "default": 0.5, "min": 0.1}, '
        '"label": {"type": "str", "default": "plinth"}, '
        '"z_off": {"type": "float", "default": 0.25}, '
        '"offset": {"type": "vec3", "default": [0.0, 0.0, 0.25]}'
        '}, '
        'description="Obsidian pedestal")'
    )
    assert saved["ok"], saved
    macro_file = home / "macros" / "pedestal.yaml"
    assert macro_file.is_file()
    raw_yaml = yaml.safe_load(macro_file.read_text(encoding="utf-8"))
    assert raw_yaml["version"] == 1
    assert raw_yaml["params"]["offset"]["default"] == [0.0, 0.0, 0.25]

    listed = s.eval("list_macros()")
    assert listed["ok"]
    assert [m["name"] for m in listed["outputs"][0]["macros"]] == ["pedestal"]
    assert listed["outputs"][0]["errors"] == []

    # Save a lookdev macro using single pipe string + vec3 + bool + float + str params
    s2 = Session("lookdev_scene")
    res_save = s2.eval(
        'save_macro("rim_rig", '
        '"box({w}, {w}, {h}, name={label}) | mirror({label}, axis=\'x\', at=2.0, keep={keep}) '
        '| apply_material({label}, \'matte_obsidian\') '
        '| add_studio_light(preset=\'dramatic_rim\', position={pos}) '
        '| add_volumetric_fog(density={fog}) | frame_camera(\'3/4_hero\')", '
        'params={'
        '"w": {"type": "float", "default": 1.0, "min": 0.1, "max": 5.0}, '
        '"h": {"type": "float", "default": 0.6, "min": 0.1}, '
        '"label": {"type": "str", "default": "body"}, '
        '"keep": {"type": "bool", "default": False}, '
        '"pos": {"type": "vec3", "default": [2.0, -2.0, 3.0]}, '
        '"fog": {"type": "float", "default": 0.04, "min": 0.0, "max": 1.0}'
        '})'
    )
    assert res_save["ok"], res_save

    # Execute macro with custom overrides (single pipe string template + vec3)
    run = s2.eval('rim_rig(w=1.4, label="core", pos=(3.0, -1.0, 2.5))')
    assert run["ok"], run
    assert run["scene"]["parts"] == ["core"]
    assert run["scene"]["bbox"]["size"] == [1.4, 1.4, 0.6]

    # Saved scene file is version 1 flat primitive steps (no macro name recorded)
    scene_json = json.loads(scene_path("lookdev_scene").read_text(encoding="utf-8"))
    assert scene_json["version"] == 1
    assert all("rim_rig" not in step for step in scene_json["steps"])
    assert any("add_studio_light" in step for step in scene_json["steps"])

    # Delete AND replace macro file; saved scene still replays cleanly!
    (home / "macros" / "rim_rig.yaml").unlink()
    reloaded = Session("lookdev_scene").eval("history()")
    assert reloaded["ok"], reloaded
    assert reloaded["scene"]["parts"] == ["core"]
    assert len(reloaded["outputs"][0]["steps"]) == len(scene_json["steps"])

    # Recreating macro with completely different geometry doesn't alter saved scene
    (home / "macros" / "rim_rig.yaml").write_text(
        yaml.safe_dump({
            "version": 1,
            "name": "rim_rig",
            "pipeline": ["sphere(9.0, name='huge')"],
        }),
        encoding="utf-8",
    )
    after_edit = Session("lookdev_scene").eval("history()")
    assert after_edit["ok"]
    assert after_edit["scene"]["parts"] == ["core"]


def test_macro_validation_security_and_corrupt_yaml(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("NULLMESH_HOME", str(home))
    s = Session()

    # Bool rejected for int and float
    assert not s.eval(
        'save_macro("bad_int", ["cylinder(1,1, segments={n})"], params={"n": {"type": "int", "default": True}})'
    )["ok"]
    assert not s.eval(
        'save_macro("bad_float", ["box({w},1,1)"], params={"w": {"type": "float", "default": False}})'
    )["ok"]
    assert not s.eval(
        'save_macro("bad_min", ["box({w},1,1)"], params={"w": {"type": "float", "default": 1.0, "min": True}})'
    )["ok"]

    # Bounds checked on default and runtime call
    assert not s.eval(
        'save_macro("oob_def", ["box({w},1,1)"], params={"w": {"type": "float", "default": 0.05, "min": 0.1}})'
    )["ok"]
    assert s.eval(
        'save_macro("bounded_box", ["box({w},1,1)"], params={"w": {"type": "float", "default": 1.0, "min": 0.2, "max": 5.0}})'
    )["ok"]
    assert not s.eval("bounded_box(w=True)")["ok"]
    assert not s.eval("bounded_box(w=0.1)")["ok"]
    assert not s.eval("bounded_box(w=9.0)")["ok"]

    # Shadowing core or pack command rejected
    r_core = s.eval('save_macro("box", ["sphere(1)"])')
    assert not r_core["ok"] and "shadow core" in r_core["error"]
    r_pack = s.eval('save_macro("gear", ["sphere(1)"])')
    assert not r_pack["ok"] and "shadow pack" in r_pack["error"]

    # Expression / injection placeholders rejected
    for bad_tpl in [
        "box({a.__class__}, 1, 1)",
        "box({__import__('os')}, 1, 1)",
        "box({{w}}, 1, 1)",
        "box({missing}, 1, 1)",
    ]:
        r = s.eval(
            f'save_macro("inj", ["{bad_tpl}"], params={{"w": {{"type": "float", "default": 1.0}}}})'
        )
        assert not r["ok"], (bad_tpl, r)

    # Arbitrary Python YAML tag rejected cleanly
    macros_dir = home / "macros"
    macros_dir.mkdir(parents=True, exist_ok=True)
    (macros_dir / "evil.yaml").write_text(
        "version: 1\nname: evil\npipeline:\n  - !!python/object/apply:os.system ['echo pwned']\n",
        encoding="utf-8",
    )
    (macros_dir / "mismatch.yaml").write_text(
        "version: 1\nname: other\npipeline:\n  - box(1,1,1)\n",
        encoding="utf-8",
    )
    (macros_dir / "broken.yaml").write_text("version: [unclosed\n", encoding="utf-8")

    evil_res = s.eval("evil()")
    assert not evil_res["ok"] and "invalid YAML" in evil_res["error"]
    mis_res = s.eval("mismatch()")
    assert not mis_res["ok"] and "does not match filename" in mis_res["error"]

    listed = s.eval("list_macros()")
    assert listed["ok"]
    valid_names = [m["name"] for m in listed["outputs"][0]["macros"]]
    err_files = [e["file"] for e in listed["outputs"][0]["errors"]]
    assert "bounded_box" in valid_names
    assert set(err_files) == {"broken.yaml", "evil.yaml", "mismatch.yaml"}

    # Recursion rejected on save and load
    rec = s.eval('save_macro("self_rec", ["self_rec()"])')
    assert not rec["ok"] and "recursion" in rec["error"]

    # Typo suggestion includes installed macro name
    typo = s.eval("boundd_box()")
    assert not typo["ok"] and "bounded_box" in typo["error"]


def test_macro_commands_keep_packs_unloaded(tmp_path):
    code = """
import json, os, sys
os.environ["NULLMESH_HOME"] = sys.argv[1]
from nullmesh import Session
s = Session()
assert s.eval("list_macros()")["ok"]
assert s.eval('save_macro("unit_cube", ["box({w},{w},{w})"], params={"w": {"type": "float", "default": 1.0}})')["ok"]
assert not s.eval('save_macro("gear", ["box(1,1,1)"])')["ok"]
assert s.eval("unit_cube(w=2.0)")["ok"]
print(json.dumps(sorted(m for m in sys.modules if m.startswith("nullmesh.packs."))))
"""
    out = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "home")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out.stdout) == []


def test_macro_shadow_pack_after_pack_loaded(tmp_path, monkeypatch):
    """Regression: loading a pack command into COMMANDS must still report 'shadow pack'."""
    from nullmesh.registry import lookup

    home = tmp_path / "home"
    monkeypatch.setenv("NULLMESH_HOME", str(home))
    assert lookup("gear") is not None
    res = Session().eval('save_macro("gear", ["sphere(1)"])')
    assert not res["ok"] and "shadow pack" in res["error"]



# ---------------------------------------------------------------------------
# 2. --assert Spatial Gates & Uncapped Rust Analysis
# ---------------------------------------------------------------------------

def test_assertions_watertight_max_size_wall_thickness_and_collisions(tmp_path):
    env = make_env(tmp_path / "home")

    # watertight + max_size_m (in m and mm)
    assert Session().eval("box(0.2, 0.2, 0.2)", assertions=["watertight=true", "max_size_m=0.5"])["ok"]
    r_big = Session().eval("box(1.0, 0.2, 0.2)", assertions=["max_size_m=0.5"])
    assert not r_big["ok"] and r_big["stage"] == "assert"
    assert r_big["assertions"][0]["actual"] == pytest.approx(1.0)

    r_mm_ok = Session().eval('units("mm") | box(400, 100, 100)', assertions=["max_size_m=0.5"])
    assert r_mm_ok["ok"], r_mm_ok
    r_mm_fail = Session().eval('units("mm") | box(600, 100, 100)', assertions=["max_size_m=0.5"])
    assert not r_mm_fail["ok"] and r_mm_fail["assertions"][0]["actual"] == pytest.approx(0.6)

    # min_wall_mm: 2.0mm passes 1.2mm, 1.0mm fails 1.2mm (both mm and m units)
    thick_ok = Session().eval(
        'units("mm") | box(40, 30, 20, name="case") | shell("case", 2.0)',
        assertions=["min_wall_mm=1.2"],
    )
    assert thick_ok["ok"], thick_ok
    assert thick_ok["assertions"][0]["actual"] == pytest.approx(2.0, abs=0.01)

    thin_fail = Session().eval(
        'units("mm") | box(40, 30, 20, name="case") | shell("case", 1.0)',
        assertions=["min_wall_mm=1.2"],
    )
    assert not thin_fail["ok"] and thin_fail["stage"] == "assert"
    assert thin_fail["assertions"][0]["actual"] == pytest.approx(1.0, abs=0.01)
    assert "case" in thin_fail["assertions"][0]["detail"]

    thin_m_fail = Session().eval(
        'box(0.04, 0.03, 0.02, name="case_m") | shell("case_m", 0.001)',
        assertions=["min_wall_mm=1.2"],
    )
    assert not thin_m_fail["ok"]
    assert thin_m_fail["assertions"][0]["actual"] == pytest.approx(1.0, abs=0.01)

    # Uncapped Rust collision check exposed to Python (> 60 parts -> 2016 pairs)
    sc = Scene()
    for i in range(64):
        sc.add_box(1.0, 1.0, 1.0, f"c{i}")
        sc.translate(i * 0.001, 0.0, 0.0, f"c{i}")
    pairs = json.loads(sc.check_collisions_json())
    assert len(pairs) == 64 * 63 // 2

    # CLI repeatable & comma-separated --assert + pre-export atomic rollback
    out_glb = tmp_path / "blocked.glb"
    code, res = cli(
        f'box(1, 1, 1, name="a") | box(1, 1, 1, name="b") | translate("b", x=0.2) | export("{out_glb.as_posix()}")',
        tmp_path,
        env,
        "--scene",
        "rolled",
        "--assert",
        "watertight=true,no_collisions=true",
        "--assert",
        "max_size_m=5.0",
    )
    assert code == 1
    assert not res["ok"]
    assert res["stage"] == "assert"
    assert res["command"] == "export"
    assert res["files_written"] == []
    assert not out_glb.exists()
    assert not (tmp_path / "home" / "scenes" / "rolled.json").exists()
    checks = {c["check"]: c for c in res["assertions"]}
    assert checks["watertight"]["passed"] is True
    assert checks["no_collisions"]["passed"] is False
    assert checks["max_size_m"]["passed"] is True

    # Invalid assertion spec fails at stage="assert"
    code_bad, res_bad = cli("box(1,1,1)", tmp_path, env, "--assert", "bogus=1")
    assert code_bad == 1 and res_bad["stage"] == "assert"
    code_val, res_val = cli("box(1,1,1)", tmp_path, env, "--assert", "min_wall_mm=-2")
    assert code_val == 1 and res_val["stage"] == "assert"


def test_pre_export_gate_preserves_existing_saved_scene(tmp_path):
    env = make_env(tmp_path / "home")
    code, ok_res = cli(
        'units("mm") | box(40, 30, 20, name="base") | shell("base", 2.0)',
        tmp_path,
        env,
        "--scene",
        "safe",
    )
    assert code == 0 and ok_res["ok"]

    blocked = tmp_path / "bad.stl"
    code, fail_res = cli(
        f'box(10, 10, 10, name="overlap") | translate("overlap", x=18) | export("{blocked.as_posix()}")',
        tmp_path,
        env,
        "--scene",
        "safe",
        "--assert",
        "no_collisions=true",
    )
    assert code == 1 and fail_res["stage"] == "assert" and not blocked.exists()
    assert fail_res["files_written"] == []

    # Existing saved scene untouched
    code, hist = cli("history()", tmp_path, env, "--scene", "safe")
    assert code == 0 and hist["scene"]["parts"] == ["base"]


# ---------------------------------------------------------------------------
# 3. 6-Tool FastMCP Server & Real Stdio Client E2E (M3 Exit Criterion)
# ---------------------------------------------------------------------------

def test_mcp_exact_six_tools_and_schema_under_1000_tokens():
    from nullmesh.mcp_server import mcp

    async def inspect_tools():
        tools = await mcp.list_tools()
        assert {t.name for t in tools} == {
            "eval",
            "inspect",
            "snapshot",
            "export",
            "list_macros",
            "save_macro",
        }
        assert len(tools) == 6
        raw = [t.to_mcp_tool().model_dump(exclude_none=True) for t in tools]
        stripped = [{k: v for k, v in d.items() if k != "meta"} for d in raw]
        return raw, stripped

    raw, stripped = asyncio.run(inspect_tools())
    raw_json = json.dumps(raw)
    stripped_json = json.dumps(stripped)
    raw_char_tok = len(raw_json) / 4
    stripped_char_tok = len(stripped_json) / 4
    raw_word_tok = len(re.findall(r"\S+", raw_json)) * 1.35

    print(
        f"MCP schema tokens: raw_char/4={raw_char_tok:.1f}, "
        f"stripped_char/4={stripped_char_tok:.1f}, raw_words*1.35={raw_word_tok:.1f}"
    )
    assert raw_char_tok < 1000, f"raw schema too large: {raw_char_tok:.1f} tokens"
    assert stripped_char_tok < 1000
    assert raw_word_tok < 1000, f"word-estimate too large: {raw_word_tok:.1f} tokens"


def test_mcp_stdio_end_to_end_exit_criterion(tmp_path):
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    home = tmp_path / "home"
    env = make_env(home)
    server_bin = str(REPO_ROOT / ".venv" / "bin" / "nullmesh-mcp")
    assert Path(server_bin).is_file(), f"missing installed script {server_bin}"

    snap_png = tmp_path / "diag.png"
    hero_png = tmp_path / "hero.png"
    out_glb = tmp_path / "housing.glb"
    out_stl = tmp_path / "housing.stl"
    strict_asserts = ["watertight=true", "no_collisions=true", "min_wall_mm=1.2"]

    async def run_workflow():
        params = StdioServerParameters(command=server_bin, args=[], env=env)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                tool_list = await session.list_tools()
                assert {t.name for t in tool_list.tools} == {
                    "eval", "inspect", "snapshot", "export", "list_macros", "save_macro"
                }

                # 1. Build multi-part model in mm with intentional collision (post cuts wall at x=19..20) AND 1.0mm thin wall
                r1 = parse_mcp_result(await session.call_tool("eval", {
                    "scene": "widget",
                    "pipeline": (
                        'units("mm") '
                        '| box(40, 30, 20, name="housing") '
                        '| shell("housing", 1.0, open="top") '
                        '| cylinder(4, 15, name="post") '
                        '| translate("post", x=18, y=0, z=0)'
                    ),
                }))
                assert r1["ok"], r1
                assert set(r1["scene"]["parts"]) == {"housing", "post"}

                # 2. Diagnostic snapshot (Tier 1)
                r_snap = parse_mcp_result(await session.call_tool("snapshot", {
                    "scene": "widget",
                    "out": str(snap_png),
                    "res": 256,
                    "mode": "snapshot",
                }))
                assert r_snap["ok"] and not r_snap["outputs"][0]["is_blank"]
                assert parse_png_size(snap_png) == (512, 512)

                # 3. Pre-export assertions FAIL and block writing .glb / .stl
                r_exp_fail_glb = parse_mcp_result(await session.call_tool("export", {
                    "scene": "widget",
                    "path": str(out_glb),
                    "assertions": strict_asserts,
                }))
                assert not r_exp_fail_glb["ok"]
                assert r_exp_fail_glb["stage"] == "assert"
                assert r_exp_fail_glb["files_written"] == []
                assert not out_glb.exists()
                failed_checks = {c["check"]: c["passed"] for c in r_exp_fail_glb["assertions"]}
                assert failed_checks["watertight"] is True
                assert failed_checks["no_collisions"] is False
                assert failed_checks["min_wall_mm"] is False

                r_exp_fail_stl = parse_mcp_result(await session.call_tool("export", {
                    "scene": "widget",
                    "path": str(out_stl),
                    "assertions": strict_asserts,
                }))
                assert not r_exp_fail_stl["ok"] and not out_stl.exists()

                # Inspect with checks confirms diagnostics
                r_insp = parse_mcp_result(await session.call_tool("inspect", {
                    "scene": "widget",
                    "checks": strict_asserts,
                }))
                assert not r_insp["ok"]
                assert len(r_insp["steps"]) >= 4

                # 4. Fix thin wall (2.0mm) and collision (place post cleanly beside housing at x=30)
                r_fix = parse_mcp_result(await session.call_tool("eval", {
                    "scene": "widget",
                    "pipeline": (
                        "reset() "
                        '| units("mm") '
                        '| box(40, 30, 20, name="housing") '
                        '| shell("housing", 2.0, open="top") '
                        '| cylinder(4, 14, name="post") '
                        '| translate("post", x=30, y=0, z=0)'
                    ),
                }))
                assert r_fix["ok"], r_fix

                # 5. Save reusable lookdev macro & apply via eval
                r_save = parse_mcp_result(await session.call_tool("save_macro", {
                    "name": "studio_obsidian",
                    "pipeline": [
                        "apply_material({target}, 'matte_obsidian')",
                        "add_studio_light('dramatic_rim')",
                        "add_volumetric_fog(density=0.03)",
                        "frame_camera('3/4_hero')",
                    ],
                    "params": {"target": {"type": "str", "default": "all"}},
                    "description": "Reusable obsidian hero lookdev",
                }))
                assert r_save["ok"], r_save

                r_list = parse_mcp_result(await session.call_tool("list_macros", {}))
                assert r_list["ok"]
                assert [m["name"] for m in r_list["macros"]] == ["studio_obsidian"]

                r_look = parse_mcp_result(await session.call_tool("eval", {
                    "scene": "widget",
                    "pipeline": 'studio_obsidian(target="housing")',
                }))
                assert r_look["ok"], r_look

                r_hero = parse_mcp_result(await session.call_tool("snapshot", {
                    "scene": "widget",
                    "out": str(hero_png),
                    "res": 256,
                    "mode": "realtime",
                }))
                assert r_hero["ok"] and not r_hero["outputs"][0]["is_blank"]
                assert hero_png.is_file()

                # 6. Export watertight .glb and .stl with strict assertions -> PASS
                r_ok_glb = parse_mcp_result(await session.call_tool("export", {
                    "scene": "widget",
                    "path": str(out_glb),
                    "assertions": strict_asserts,
                }))
                assert r_ok_glb["ok"], r_ok_glb
                assert out_glb.is_file() and out_glb.stat().st_size > 100
                assert all(c["passed"] for c in r_ok_glb["assertions"])

                r_ok_stl = parse_mcp_result(await session.call_tool("export", {
                    "scene": "widget",
                    "path": str(out_stl),
                    "assertions": strict_asserts,
                }))
                assert r_ok_stl["ok"], r_ok_stl
                assert out_stl.is_file() and out_stl.stat().st_size > 84

    asyncio.run(run_workflow())


# ---------------------------------------------------------------------------
# 4. AGENTS.md Token Budget & 5 Executable Examples
# ---------------------------------------------------------------------------

def test_agents_md_under_800_tokens_and_examples_execute(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path / "home"))
    agents_md = REPO_ROOT / "AGENTS.md"
    assert agents_md.is_file()
    text = agents_md.read_text(encoding="utf-8")

    char_tok = len(text) / 4
    word_tok = len(text.split()) * 1.35
    print(f"AGENTS.md tokens: char/4={char_tok:.1f}, words*1.35={word_tok:.1f}, bytes={len(text.encode())}")
    assert char_tok < 800, f"AGENTS.md exceeds 800 tokens (char/4={char_tok:.1f})"
    assert word_tok < 800, f"AGENTS.md exceeds 800 tokens (words*1.35={word_tok:.1f})"

    examples = re.findall(r"```nullmesh\s*\n(.+?)\n```", text, flags=re.DOTALL)
    assert len(examples) == 5, f"expected 5 concrete examples, found {len(examples)}"

    # Redirect relative output filenames into tmp_path so repo stays clean.
    def rewrite_paths(expr: str, idx: int) -> str:
        out_dir = tmp_path / f"ex{idx}"
        out_dir.mkdir(exist_ok=True)
        return re.sub(
            r'"([^"]+\.(?:png|glb|stl))"',
            lambda m: f'"{(out_dir / m.group(1)).as_posix()}"',
            expr,
        )

    for idx, example in enumerate(examples, 1):
        pipeline = rewrite_paths(example.strip(), idx)
        res = Session().eval(pipeline)
        assert res["ok"], f"AGENTS.md example {idx} failed: {res}"
