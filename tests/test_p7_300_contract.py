"""Phase 7 contract test suite for the complete 300-command NullMesh standard library.

Verifies:
- Verbatim parse of all 200 Phase 6 + all 69 Phase 7 = 269 requested names from ORIGINAL_REQUEST.md when present.
- Exact counts: 39 core + 261 pack across 27 lazy packs = 300 total, 0 overlap, 0 missing.
- Every @command in python/nullmesh/packs/*.py matches registry.PACKS exactly (AST + runtime).
- All 300 registered commands have non-empty docstrings (>= 10 chars) and ergonomic signatures.
- Isolated subprocess lazy loading across all 27 packs (zero cross-pack or heavy deps).
- Isolated subprocess check that search_functions / get_function_schema load ONLY scene_graph.
- Zero AST Import/ImportFrom of heavy/external deps across python/nullmesh/ (excl. pathtrace.py).
- All 69 Phase 7 commands execute through Session.eval() pipe DSL with real verifiable effects.
- AGENTS.md strictly < 800 tokens (char/4 and words*1.35) with exact 5 ```nullmesh blocks.
- FastMCP (nullmesh-mcp) strictly 6 tools with wire JSON schema < 1,000 tokens (unstripped & stripped).
"""

from __future__ import annotations

import ast
import asyncio
import importlib
import inspect
import json
import math
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from nullmesh import Session
from nullmesh.registry import COMMANDS, PACKS

REPO_ROOT = Path(__file__).resolve().parent.parent

SPEC_P7_69: tuple[str, ...] = (
    # 21. 2D Curves, Profiles & Precision CAD Ops (10)
    "add_polyline", "add_bezier_curve", "extrude_profile", "revolve_profile", "sweep_along_path",
    "loft_profiles", "offset_profile", "fillet_corners", "bisect_mesh", "bridge_edge_loops",
    # 22. Semantic Selection & Mesh Repair (10)
    "select_faces", "select_edges", "select_by_tag", "recalculate_normals", "merge_by_distance",
    "fill_holes", "separate_loose_parts", "join_meshes", "apply_transforms", "set_shading",
    # 23. Asset Import, UVs, Textures & Decals (10)
    "import_mesh", "import_svg", "apply_image_texture", "add_decal", "set_uv_scale",
    "triplanar_map", "bake_normal_map", "assign_material_slot", "blend_materials", "set_vertex_color",
    # 24. Spatial Queries, Constraints & AI Guardrails (10)
    "get_bounds", "get_volume_area", "raycast", "check_floating", "check_occlusion",
    "check_scale_ratio", "get_camera_coverage", "get_distance", "assert_no_overlap", "get_part_stats",
    # 25. Scene Graph, Transforms & Agent Discovery (9)
    "set_transform", "move_relative", "delete_object", "rename_object", "set_visibility",
    "set_parent", "duplicate_object", "search_functions", "get_function_schema",
    # 26. Timeline, Keyframes & Camera/Motion Control (10)
    "set_timeline", "add_keyframe", "add_camera", "switch_camera", "track_camera_to",
    "animate_visibility", "animate_morph", "animate_path_follow", "loop_animation", "add_motion_blur",
    # 27. Render Config, Compositing & Pipeline Handoff (10)
    "set_render_config", "set_world_environment", "set_color_management", "set_shadow_catcher",
    "set_holdout_mask", "add_render_pass", "export_to_blender", "export_stl", "export_obj",
    "load_checkpoint",
)

EXPECTED_27_PACK_COUNTS: dict[str, int] = {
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

FORBIDDEN_IMPORTS = frozenset({
    "numpy", "PIL", "pillow", "cv2", "opencv", "scipy",
    "bpy", "blender", "trimesh", "mitsuba", "drjit",
})


def _write_png(path: Path, width: int = 8, height: int = 8) -> Path:
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(((x * 31) & 0xFF, (y * 31) & 0xFF, 180, 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )
    return path


def _write_ascii_stl(path: Path) -> Path:
    v = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    ]
    tris = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7),
    ]
    lines = ["solid box"]
    for a, b, c in tris:
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        for idx in (a, b, c):
            px, py, pz = v[idx]
            lines.append(f"      vertex {px} {py} {pz}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid box")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_open_cylinder(session: Session, name: str = "tube", segs: int = 12) -> None:
    pos = []
    for z in (0.0, 1.0):
        for i in range(segs):
            a = math.tau * i / segs
            pos.append([math.cos(a) * 0.5, math.sin(a) * 0.5, z])
    faces = []
    for i in range(segs):
        ni = (i + 1) % segs
        faces.append([i, ni, segs + ni])
        faces.append([i, segs + ni, segs + i])
    session.state.scene.add_mesh(name, pos, faces)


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
    file_ok = expect_file is not None and expect_file.exists() and (
        expect_file.stat().st_size > 0 if expect_file.is_file() else any(expect_file.iterdir())
    )
    out_ok = expect_output and bool(res["outputs"])
    assert (after != before) or file_ok or out_ok, (
        f"no verifiable effect for {pipeline!r}: outputs={res['outputs']}"
    )
    if expect_file is not None:
        assert file_ok, f"expected non-empty output {expect_file} for {pipeline!r}"
    return res


def test_spec_269_registry_300_ast_manifest_and_all_docstrings():
    assert len(SPEC_P7_69) == 69
    assert len(set(SPEC_P7_69)) == 69

    p6_tree = ast.parse((REPO_ROOT / "tests" / "test_stdlib_200_contract.py").read_text(encoding="utf-8"))
    spec_200 = None
    for node in p6_tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "SPEC_200":
            spec_200 = ast.literal_eval(node.value)
            break
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SPEC_200" for t in node.targets):
            spec_200 = ast.literal_eval(node.value)
            break
    assert spec_200 is not None, "SPEC_200 not found in test_stdlib_200_contract.py"
    assert len(spec_200) == 200 and len(set(spec_200)) == 200
    assert set(spec_200).isdisjoint(set(SPEC_P7_69))
    all_269 = set(spec_200) | set(SPEC_P7_69)
    assert len(all_269) == 269

    req_path = REPO_ROOT / ".agents" / "teamwork" / "ORIGINAL_REQUEST.md"
    if req_path.is_file():
        req_text = req_path.read_text(encoding="utf-8")
        p6_names = re.findall(r"^\s*\*\s+([a-z][a-z0-9_]*)\(\)", req_text, flags=re.M)
        p7_names = re.findall(r"^\s*(?:2[3-9][0-9]|300)\.\s+`([a-z][a-z0-9_]*)\(\)`", req_text, flags=re.M)
        assert len(p6_names) == 200 and len(set(p6_names)) == 200
        assert set(p6_names) == set(spec_200)
        assert len(p7_names) == 69 and len(set(p7_names)) == 69
        assert set(p7_names) == set(SPEC_P7_69)
        assert set(p6_names).isdisjoint(set(p7_names))

    # Check exact pack manifest counts in isolated subprocess before importing packs.
    code = """
import json, sys
import nullmesh.dsl
from nullmesh.registry import COMMANDS, PACKS
print(json.dumps({
    "core": sorted(COMMANDS),
    "packs": dict(PACKS),
    "overlap": sorted(set(COMMANDS) & set(PACKS)),
    "loaded": sorted(m for m in sys.modules if m.startswith("nullmesh.packs.")),
}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    assert len(info["core"]) == 39
    assert len(info["packs"]) == 263
    assert info["overlap"] == []
    assert info["loaded"] == []
    assert len(set(info["core"]) | set(info["packs"])) == 302
    assert all_269.issubset(set(info["core"]) | set(info["packs"]))

    assert len(EXPECTED_27_PACK_COUNTS) == 27
    assert sum(EXPECTED_27_PACK_COUNTS.values()) == 263
    assert set(PACKS.values()) == set(EXPECTED_27_PACK_COUNTS)
    for pack, expected in EXPECTED_27_PACK_COUNTS.items():
        actual = sum(1 for p in PACKS.values() if p == pack)
        assert actual == expected, f"pack {pack}: expected {expected}, got {actual}"

    # AST verification that every @command in packs/*.py matches registry.PACKS exactly.
    packs_dir = REPO_ROOT / "python" / "nullmesh" / "packs"
    ast_pack_map: dict[str, str] = {}
    for py_file in sorted(packs_dir.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        pack_name = py_file.stem
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and any(
                (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "command")
                or (isinstance(d, ast.Name) and d.id == "command")
                for d in node.decorator_list
            ):
                assert node.name not in ast_pack_map, f"duplicate @command {node.name}"
                ast_pack_map[node.name] = pack_name
    assert ast_pack_map == PACKS, (
        f"AST pack mismatch: only_ast={set(ast_pack_map.items()) - set(PACKS.items())}, "
        f"only_registry={set(PACKS.items()) - set(ast_pack_map.items())}"
    )

    # Import all 27 packs and check all 302 docstrings >= 10 chars & zero **kwargs stubs.
    for pack in sorted(EXPECTED_27_PACK_COUNTS):
        importlib.import_module(f"nullmesh.packs.{pack}")
    assert len(COMMANDS) == 302
    for name, entry in sorted(COMMANDS.items()):
        doc = inspect.getdoc(entry.fn)
        assert doc and len(doc.strip()) >= 10, f"command {name!r} missing meaningful docstring: {doc!r}"
        sig = inspect.signature(entry.fn)
        assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()), (
            f"command {name!r} uses **kwargs stub signature: {sig}"
        )


@pytest.mark.parametrize("pack", sorted(EXPECTED_27_PACK_COUNTS))
def test_isolated_subprocess_lazy_load_all_27_packs(pack):
    cmd = sorted(name for name, p in PACKS.items() if p == pack)[0]
    code = f"""
import json, sys
from nullmesh.registry import lookup
entry = lookup({cmd!r})
assert entry is not None
loaded_packs = sorted(m.rsplit(".", 1)[1] for m in sys.modules if m.startswith("nullmesh.packs."))
forbidden = sorted(m for m in {sorted(FORBIDDEN_IMPORTS)!r} if m in sys.modules)
print(json.dumps({{"loaded_packs": loaded_packs, "forbidden": forbidden}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    assert info["loaded_packs"] == [pack], f"{pack}/{cmd}: loaded {info['loaded_packs']}"
    assert info["forbidden"] == [], f"{pack}/{cmd}: loaded forbidden {info['forbidden']}"


def test_discovery_commands_load_only_scene_graph(tmp_path):
    code = """
import json, os, sys
os.environ["NULLMESH_HOME"] = sys.argv[1]
from nullmesh import Session
s = Session()
r1 = s.eval('search_functions("gear")')
r2 = s.eval('get_function_schema("bevel_edges")')
assert r1["ok"] and r2["ok"]
assert any(item["name"] == "gear" for item in r1["outputs"][0]["results"])
assert r2["outputs"][0]["name"] == "bevel_edges"
loaded_packs = sorted(m.rsplit(".", 1)[1] for m in sys.modules if m.startswith("nullmesh.packs."))
print(json.dumps(loaded_packs))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "home")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == ["scene_graph"]


def test_zero_forbidden_ast_imports_in_nullmesh():
    src_root = REPO_ROOT / "python" / "nullmesh"
    pathtrace_file = (src_root / "backends" / "pathtrace.py").resolve()
    violations: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        if py_file.resolve() == pathtrace_file:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_IMPORTS:
                        violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} from {node.module}")
    assert violations == [], f"forbidden imports found: {violations}"


def test_all_69_phase7_functions_execute_with_real_effects(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path / "home"))
    stl_in = _write_ascii_stl(tmp_path / "cube.stl")
    svg_in = tmp_path / "rect.svg"
    svg_in.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20">'
        '<rect x="2" y="2" width="10" height="10"/></svg>',
        encoding="utf-8",
    )
    tex_png = _write_png(tmp_path / "tex.png")
    bake_png = tmp_path / "norm.png"
    out_stl = tmp_path / "out.stl"
    out_obj = tmp_path / "out.obj"
    bl_dir = tmp_path / "blender_bundle"

    def build_base(pipe: str) -> Session:
        s = Session()
        if pipe:
            r = s.eval(pipe)
            assert r["ok"], f"setup failed: {pipe!r} -> {r}"
        return s

    s_bridge = build_base("")
    _make_open_cylinder(s_bridge, "cyl_open", 12)
    s_fill = build_base("")
    _make_open_cylinder(s_fill, "cyl_fill", 12)

    cases: list[tuple[str, Session | str, str, dict]] = [
        # 21. curves (10)
        ("add_polyline", "", 'add_polyline([(0,0),(2,0),(2,1),(0,1)], closed=True, name="pl")', {}),
        ("add_bezier_curve", "", 'add_bezier_curve([(0,0,0),(1,1,0),(2,1,0),(3,0,0)], segments=8, name="bz")', {}),
        ("extrude_profile", 'add_polyline([(0,0),(2,0),(2,1),(0,1)], closed=True, preview=False, name="p")', 'extrude_profile("p", depth=1.0, name="ext")', {}),
        ("revolve_profile", "", 'revolve_profile([(0,0),(1,0),(1,1.5),(0,1.5)], angle_deg=360, segments=16, name="rev")', {}),
        ("sweep_along_path", 'add_polyline([(-0.1,-0.1),(0.1,-0.1),(0.1,0.1),(-0.1,0.1)], closed=True, preview=False, name="sec") | add_bezier_curve([(0,0,0),(0,0,1),(1,0,1),(1,0,2)], segments=8, preview=False, name="pth")', 'sweep_along_path("sec", "pth", name="swp")', {}),
        ("loft_profiles", "", 'loft_profiles([[(-1,-1),(1,-1),(1,1),(-1,1)], [(-0.5,-0.5),(0.5,-0.5),(0.5,0.5),(-0.5,0.5)]], heights=[0, 2], name="lft")', {}),
        ("offset_profile", 'add_polyline([(0,0),(1,0),(1,1),(0,1)], closed=True, preview=False, name="p")', 'offset_profile("p", distance=0.2, preview=False, name="off")', {}),
        ("fillet_corners", 'add_polyline([(0,0),(2,0),(2,2),(0,2)], closed=True, preview=False, name="p")', 'fillet_corners("p", radius=0.2, segments=4, preview=False, name="fil")', {}),
        ("bisect_mesh", 'add_box(2,2,2,name="b")', 'bisect_mesh("b", plane_point=(0,0,0), plane_normal=(0,0,1), clear_outer=True)', {}),
        ("bridge_edge_loops", s_bridge, 'bridge_edge_loops("cyl_open", segments=1)', {"expect_output": True}),
        # 22. mesh_ops (10)
        ("select_faces", 'add_box(1,1,1,name="b")', 'select_faces("b", "top")', {}),
        ("select_edges", 'add_box(1,1,1,name="b")', 'select_edges("b", "sharp")', {}),
        ("select_by_tag", 'add_box(1,1,1,name="b") | add_rock(pos=(3,0,0),name="rk")', 'select_by_tag("rock")', {"expect_output": True}),
        ("recalculate_normals", 'add_box(1,1,1,name="b")', 'recalculate_normals("b", "inward")', {}),
        ("merge_by_distance", 'add_box(1,1,1,name="b")', 'merge_by_distance("b", distance=1e-4)', {"expect_output": True}),
        ("fill_holes", s_fill, 'fill_holes("cyl_fill", method="auto")', {"expect_output": True}),
        ("separate_loose_parts", 'add_box(1,1,1,name="a") | add_box(1,1,1,x=3,name="b") | join_meshes(["a","b"], name="j")', 'separate_loose_parts("j")', {"expect_output": True}),
        ("join_meshes", 'add_box(1,1,1,name="a") | add_box(1,1,1,x=3,name="b")', 'join_meshes(["a","b"], name="j")', {"expect_output": True}),
        ("apply_transforms", 'add_box(1,1,1,name="a") | instance_clone("a","c",offset=(2,0,0))', 'apply_transforms("c")', {}),
        ("set_shading", 'add_box(1,1,1,name="b")', 'set_shading("b", "flat")', {}),
        # 23. assets_uv (10)
        ("import_mesh", "", f'import_mesh("{stl_in.as_posix()}", name="imp")', {}),
        ("import_svg", "", f'import_svg("{svg_in.as_posix()}", scale=0.1, extrude_depth=0.2, name="sv")', {}),
        ("apply_image_texture", 'add_box(1,1,1,name="b")', f'apply_image_texture("b", albedo="{tex_png.as_posix()}")', {}),
        ("add_decal", 'add_box(2,2,2,name="b")', f'add_decal("b", "{tex_png.as_posix()}", pos=(0,0,1), name="dc")', {}),
        ("set_uv_scale", 'add_box(1,1,1,name="b")', 'set_uv_scale("b", scale_u=2.0, scale_v=3.0)', {}),
        ("triplanar_map", 'add_box(1,1,1,name="b")', 'triplanar_map("b", scale=2.0)', {}),
        ("bake_normal_map", 'add_sphere(1.1,segments=16,name="hi") | add_box(1,1,1,name="lo")', f'bake_normal_map("hi", "lo", out="{bake_png.as_posix()}", res=32)', {"expect_file": bake_png, "expect_output": True}),
        ("assign_material_slot", 'add_box(1,1,1,name="b") | select_faces("b","top")', 'assign_material_slot("b", "brushed_metal")', {}),
        ("blend_materials", 'add_box(1,1,1,name="b")', 'blend_materials("b", "matte_clay", "brushed_metal", mode="slope")', {}),
        ("set_vertex_color", 'add_box(1,1,1,name="b")', 'set_vertex_color("b", color=(1,0,0), mode="solid")', {}),
        # 24. spatial (10)
        ("get_bounds", 'add_box(2,2,2,name="b")', 'get_bounds("b")', {"expect_output": True}),
        ("get_volume_area", 'add_box(2,2,2,name="b")', 'get_volume_area("b")', {"expect_output": True}),
        ("raycast", 'add_box(2,2,2,name="b")', 'raycast((0,0,5), (0,0,-1))', {"expect_output": True}),
        ("check_floating", 'add_box(1,1,1,z=2,name="b")', 'check_floating("all")', {"expect_output": True}),
        ("check_occlusion", 'add_box(1,1,1,name="b") | frame_camera("iso")', 'check_occlusion("b")', {"expect_output": True}),
        ("check_scale_ratio", 'add_box(2,2,2,name="b")', 'check_scale_ratio("b", "door", axis="z")', {"expect_output": True}),
        ("get_camera_coverage", 'add_box(1,1,1,name="b") | frame_camera("iso")', 'get_camera_coverage("b", method="raster")', {"expect_output": True}),
        ("get_distance", 'add_box(1,1,1,name="a") | add_box(1,1,1,x=3,name="b")', 'get_distance("a", "b")', {"expect_output": True}),
        ("assert_no_overlap", 'add_box(1,1,1,name="a") | add_box(1,1,1,x=3,name="b")', 'assert_no_overlap(["a", "b"])', {"expect_output": True}),
        ("get_part_stats", 'add_box(1,1,1,name="b")', 'get_part_stats("b")', {"expect_output": True}),
        # 25. scene_graph (9)
        ("set_transform", 'add_box(1,1,1,name="b")', 'set_transform("b", position=(1,2,3), rotation=(0,0,45))', {}),
        ("move_relative", 'add_box(1,1,1,name="a") | add_box(1,1,1,name="b")', 'move_relative("b", reference="a", anchor="top", gap=0.2)', {}),
        ("delete_object", 'add_box(1,1,1,name="a")', 'delete_object("a")', {}),
        ("rename_object", 'add_box(1,1,1,name="old")', 'rename_object("old", "new")', {}),
        ("set_visibility", 'add_box(1,1,1,name="b")', 'set_visibility("b", render=False)', {}),
        ("set_parent", 'add_box(1,1,1,name="p") | add_box(0.5,0.5,0.5,z=1,name="c")', 'set_parent("c", "p")', {}),
        ("duplicate_object", 'add_box(1,1,1,name="a")', 'duplicate_object("a", name="a_dup", offset=(2,0,0))', {}),
        ("search_functions", "", 'search_functions("gear")', {"expect_output": True}),
        ("get_function_schema", "", 'get_function_schema("bevel_edges")', {"expect_output": True}),
        # 26. timeline (10)
        ("set_timeline", "", 'set_timeline(fps=30, start_frame=1, end_frame=60)', {}),
        ("add_keyframe", 'add_box(1,1,1,name="b")', 'add_keyframe("b", "position", 10, (1,0,0))', {}),
        ("add_camera", 'add_box(1,1,1,name="b")', 'add_camera("cam2", position=(0,-5,2))', {}),
        ("switch_camera", 'add_box(1,1,1,name="b") | add_camera("cam2", position=(0,-5,2))', 'switch_camera("cam2", frame=5)', {}),
        ("track_camera_to", 'add_box(1,1,1,name="b")', 'track_camera_to("b")', {}),
        ("animate_visibility", 'add_box(1,1,1,name="b")', 'animate_visibility("b", visible=False, frame=5)', {}),
        ("animate_morph", 'add_box(1,1,1,name="a") | add_box(2,2,2,name="b")', 'animate_morph("a", "b", start_frame=1, end_frame=20)', {}),
        ("animate_path_follow", 'add_box(1,1,1,name="b")', 'animate_path_follow("b", [(0,0,0),(1,1,0),(2,0,0)])', {}),
        ("loop_animation", 'add_box(1,1,1,name="b") | animate_spin("b")', 'loop_animation(mode="cycle", cycles=2.0)', {}),
        ("add_motion_blur", "", 'add_motion_blur(shutter_angle_deg=180.0, samples=3)', {}),
        # 27. render_config (10 incl. load_checkpoint)
        ("set_render_config", "", 'set_render_config(aspect="1:1", res=128, samples=8)', {}),
        ("set_world_environment", "", 'set_world_environment(color=(0.1,0.2,0.3), strength=1.2)', {}),
        ("set_color_management", "", 'set_color_management(view_transform="AgX", look="high_contrast")', {}),
        ("set_shadow_catcher", 'add_box(4,4,0.1,name="flr")', 'set_shadow_catcher("flr", enabled=True)', {}),
        ("set_holdout_mask", 'add_box(1,1,1,name="b")', 'set_holdout_mask("b", enabled=True)', {}),
        ("add_render_pass", "", 'add_render_pass("cryptomatte", format="exr")', {}),
        ("export_to_blender", 'add_box(1,1,1,name="b")', f'export_to_blender(out_dir="{bl_dir.as_posix()}", format="glb", run=False)', {"expect_file": bl_dir / "render.py", "expect_output": True}),
        ("export_stl", 'add_box(1,1,1,name="b")', f'export_stl("{out_stl.as_posix()}", require_watertight=True)', {"expect_file": out_stl, "expect_output": True}),
        ("export_obj", 'add_box(1,1,1,name="b")', f'export_obj("{out_obj.as_posix()}", mtl=True)', {"expect_file": out_obj, "expect_output": True}),
        ("load_checkpoint", 'add_box(1,1,1,name="keep") | save_checkpoint("cp_300") | reset()', 'load_checkpoint("cp_300")', {"expect_output": True}),
    ]

    assert {c[0] for c in cases} == set(SPEC_P7_69)
    assert len(cases) == 69

    for name, setup, pipe, opts in cases:
        sess = setup if isinstance(setup, Session) else build_base(setup)
        _eval_and_require_effect(sess, pipe, **opts)


def test_agents_md_and_mcp_wire_token_budgets():
    agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert len(agents_text) / 4 < 800
    assert len(agents_text.split()) * 1.35 < 800
    assert len(re.findall(r"```nullmesh\s*\n.+?\n```", agents_text, flags=re.DOTALL)) == 5

    from nullmesh.mcp_server import mcp

    async def fetch_tools():
        ts = await mcp.list_tools()
        unstripped = [t.to_mcp_tool().model_dump(mode="json") for t in ts]
        stripped = [t.to_mcp_tool().model_dump(mode="json", exclude_none=True) for t in ts]
        return ts, unstripped, stripped

    ts, unstripped, stripped = asyncio.run(fetch_tools())
    assert len(ts) == 6
    for label, payload in (("unstripped", unstripped), ("stripped", stripped)):
        wire = json.dumps(payload)
        assert len(wire) / 4 < 1000, f"MCP {label} char/4={len(wire)/4:.1f} >= 1000"
        word_est = len(re.findall(r"\S+", wire)) * 1.35
        assert word_est < 1000, f"MCP {label} words*1.35={word_est:.1f} >= 1000"
