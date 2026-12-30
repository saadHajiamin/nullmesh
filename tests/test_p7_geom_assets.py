"""Comprehensive tests for Phase 7 Categories 21-24 (40 functions, #232-#271) and P6-V Python fixes."""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import pytest

from nullmesh import Session


def _eval_ok(session: Session, pipe: str) -> dict:
    res = session.eval(pipe)
    assert res["ok"], f"pipeline failed: {pipe!r} -> {res.get('error')}"
    return res


def _eval_err(session: Session, pipe: str) -> dict:
    res = session.eval(pipe)
    assert not res["ok"], f"expected failure for pipeline: {pipe!r}"
    return res


def _write_png(path: Path, width: int, height: int, rgba_fn) -> Path:
    """Pure-stdlib RGBA8 PNG writer (zero numpy/PIL dependency)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            r, g, b, a = rgba_fn(x, y)
            raw.extend((r & 0xFF, g & 0xFF, b & 0xFF, a & 0xFF))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


def _write_ascii_stl_cube(path: Path, size: float = 1.0) -> Path:
    h = size * 0.5
    v = [
        (-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0),
        (-h, -h, size), (h, -h, size), (h, h, size), (-h, h, size),
    ]
    tris = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7),
    ]
    lines = ["solid cube"]
    for a, b, c in tris:
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        for idx in (a, b, c):
            px, py, pz = v[idx]
            lines.append(f"      vertex {px} {py} {pz}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid cube")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_binary_stl_cube(path: Path, size: float = 1.0) -> Path:
    h = size * 0.5
    v = [
        (-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0),
        (-h, -h, size), (h, -h, size), (h, h, size), (-h, h, size),
    ]
    tris = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7),
    ]
    buf = bytearray(b"NullMesh binary STL test".ljust(80, b"\0"))
    buf.extend(struct.pack("<I", len(tris)))
    for a, b, c in tris:
        buf.extend(struct.pack("<fff", 0.0, 0.0, 0.0))
        for idx in (a, b, c):
            buf.extend(struct.pack("<fff", *v[idx]))
        buf.extend(struct.pack("<H", 0))
    path.write_bytes(bytes(buf))
    return path


def _write_obj_with_mtl(obj_path: Path) -> Path:
    mtl_path = obj_path.with_suffix(".mtl")
    mtl_path.write_text(
        "newmtl red_mat\nKd 0.9 0.1 0.1\nNs 64.0\n",
        encoding="utf-8",
    )
    obj_path.write_text(
        f"mtllib {mtl_path.name}\n"
        "o TestBox\n"
        "v -0.5 -0.5 0.0\nv 0.5 -0.5 0.0\nv 0.5 0.5 0.0\nv -0.5 0.5 0.0\n"
        "v -0.5 -0.5 1.0\nv 0.5 -0.5 1.0\nv 0.5 0.5 1.0\nv -0.5 0.5 1.0\n"
        "usemtl red_mat\n"
        "f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\n"
        "f 1 2 6\nf 1 6 5\nf 3 4 8\nf 3 8 7\n"
        "f 2 3 7\nf 2 7 6\nf 4 1 5\nf 4 5 8\n",
        encoding="utf-8",
    )
    return obj_path


def _write_faceted_step_box(path: Path) -> Path:
    path.write_text(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Faceted box'),'2;1');\n"
        "FILE_NAME('box.step','2026-01-01',(''),(''),'','','');\nFILE_SCHEMA(('CONFIG_CONTROL_DESIGN'));\nENDSEC;\nDATA;\n"
        "#1=CARTESIAN_POINT('',(0.,0.,0.));\n#2=CARTESIAN_POINT('',(1.,0.,0.));\n"
        "#3=CARTESIAN_POINT('',(1.,1.,0.));\n#4=CARTESIAN_POINT('',(0.,1.,0.));\n"
        "#5=CARTESIAN_POINT('',(0.,0.,1.));\n#6=CARTESIAN_POINT('',(1.,0.,1.));\n"
        "#7=CARTESIAN_POINT('',(1.,1.,1.));\n#8=CARTESIAN_POINT('',(0.,1.,1.));\n"
        "#10=POLY_LOOP('',(#1,#4,#3,#2));\n#11=POLY_LOOP('',(#5,#6,#7,#8));\n"
        "#12=POLY_LOOP('',(#1,#2,#6,#5));\n#13=POLY_LOOP('',(#3,#4,#8,#7));\n"
        "#14=POLY_LOOP('',(#2,#3,#7,#6));\n#15=POLY_LOOP('',(#4,#1,#5,#8));\n"
        "#20=FACE_OUTER_BOUND('',#10,.T.);\n#21=FACE_OUTER_BOUND('',#11,.T.);\n"
        "#22=FACE_OUTER_BOUND('',#12,.T.);\n#23=FACE_OUTER_BOUND('',#13,.T.);\n"
        "#24=FACE_OUTER_BOUND('',#14,.T.);\n#25=FACE_OUTER_BOUND('',#15,.T.);\n"
        "#50=DIRECTION('',(0.,0.,-1.));\n#51=DIRECTION('',(0.,0.,1.));\n"
        "#52=DIRECTION('',(0.,-1.,0.));\n#53=DIRECTION('',(0.,1.,0.));\n"
        "#54=DIRECTION('',(1.,0.,0.));\n#55=DIRECTION('',(-1.,0.,0.));\n"
        "#60=AXIS2_PLACEMENT_3D('',#1,#50,#54);\n#61=AXIS2_PLACEMENT_3D('',#5,#51,#54);\n"
        "#62=AXIS2_PLACEMENT_3D('',#1,#52,#54);\n#63=AXIS2_PLACEMENT_3D('',#3,#53,#55);\n"
        "#64=AXIS2_PLACEMENT_3D('',#2,#54,#53);\n#65=AXIS2_PLACEMENT_3D('',#4,#55,#52);\n"
        "#70=PLANE('',#60);\n#71=PLANE('',#61);\n#72=PLANE('',#62);\n"
        "#73=PLANE('',#63);\n#74=PLANE('',#64);\n#75=PLANE('',#65);\n"
        "#30=ADVANCED_FACE('',(#20),#70,.T.);\n#31=ADVANCED_FACE('',(#21),#71,.T.);\n"
        "#32=ADVANCED_FACE('',(#22),#72,.T.);\n#33=ADVANCED_FACE('',(#23),#73,.T.);\n"
        "#34=ADVANCED_FACE('',(#24),#74,.T.);\n#35=ADVANCED_FACE('',(#25),#75,.T.);\n"
        "#40=CLOSED_SHELL('',(#30,#31,#32,#33,#34,#35));\n"
        "#41=FACETED_BREP('box',#40);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    return path


def _make_open_cylinder_scene(session: Session, name: str = "tube", radius: float = 0.5, height: float = 1.0, segs: int = 16) -> None:
    pos = []
    for z in (0.0, height):
        for i in range(segs):
            a = math.tau * i / segs
            pos.append([math.cos(a) * radius, math.sin(a) * radius, z])
    faces = []
    for i in range(segs):
        ni = (i + 1) % segs
        faces.append([i, ni, segs + ni])
        faces.append([i, segs + ni, segs + i])
    session.state.scene.add_mesh(name, pos, faces)


# --- Category 21: Curves, Profiles & Precision CAD Ops (#232-#241) ---

def test_cat21_polyline_bezier_extrude_revolve():
    s = Session()
    _eval_ok(s, 'add_polyline([(0,0),(2,0),(2,1),(0,1)], closed=True, name="rect_c")')
    _eval_ok(s, 'add_bezier_curve([(0,0,0),(1,1,0),(2,1,0),(3,0,0)], segments=12, name="bez")')
    extra = json.loads(s.state.scene.get_extra_json())
    assert extra["curves"]["rect_c"]["closed"] is True
    assert len(extra["curves"]["bez"]["points"]) == 13
    # Curve previews are Fx so solid checks ignore them.
    assert s.state.scene.get_mesh("rect_c")["material"]["role"] == "Fx"

    # Untwisted + holed extrude via Rust Manifold
    _eval_ok(
        s,
        'extrude_profile("rect_c", depth=1.5, holes=[[(0.5,0.25),(1.5,0.25),(1.5,0.75),(0.5,0.75)]], name="holed")',
    )
    mass = json.loads(s.state.scene.part_mass_json("holed"))
    assert mass["watertight"] is True
    # 2*1*1.5 - 1*0.5*1.5 = 2.25
    assert abs(mass["volume"] - 2.25) < 0.05

    # Twisted + tapered + beveled extrude
    _eval_ok(s, 'extrude_profile("rect_c", depth=2.0, twist_deg=45.0, scale_end=0.7, segments=8, name="twisted")')
    _eval_ok(s, 'extrude_profile("rect_c", depth=1.0, bevel=0.08, segments=3, name="beveled")')
    assert json.loads(s.state.scene.part_mass_json("twisted"))["volume"] > 0.5
    assert json.loads(s.state.scene.part_mass_json("beveled"))["volume"] > 0.5

    # Revolve Z-up around cylinder profile (r=1, h=2 => vol ~ 2*pi)
    _eval_ok(s, 'revolve_profile([(0,0),(1,0),(1,2),(0,2)], angle_deg=360, segments=32, axis="z", name="lathe")')
    lm = json.loads(s.state.scene.part_mass_json("lathe"))
    assert lm["watertight"] is True
    assert abs(lm["volume"] - (2.0 * math.pi)) < 0.15
    lo, hi = s.state.scene.bounds("lathe")
    assert abs((hi[2] - lo[2]) - 2.0) < 0.05


def test_cat21_sweep_loft_offset_fillet_bisect_bridge():
    s = Session()
    _eval_ok(s, 'add_polyline([(-0.1,-0.1),(0.1,-0.1),(0.1,0.1),(-0.1,0.1)], closed=True, preview=False, name="sec")')
    _eval_ok(s, 'add_bezier_curve([(0,0,0),(0,0,1),(1,0,1.5),(1.5,0,2)], segments=12, preview=False, name="pth")')
    _eval_ok(s, 'sweep_along_path("sec", "pth", scale_end=0.8, twist_deg=30, name="swp")')
    assert json.loads(s.state.scene.part_mass_json("swp"))["watertight"] is True

    _eval_ok(
        s,
        'loft_profiles([[(-1,-1),(1,-1),(1,1),(-1,1)], [(0.5,0),(0,0.5),(-0.5,0),(0,-0.5)]], heights=[0.0, 2.0], segments=4, name="lft")',
    )
    assert json.loads(s.state.scene.part_mass_json("lft"))["volume"] > 1.0

    # Offset expand & collapse rejection
    _eval_ok(s, 'offset_profile("sec", distance=0.1, join="round", preview=False, name="sec_big")')
    extra = json.loads(s.state.scene.get_extra_json())
    pts = extra["curves"]["sec_big"]["points"]
    assert max(abs(p[0]) for p in pts) > 0.18
    _eval_err(s, 'offset_profile("sec", distance=-5.0, preview=False, name="sec_dead")')

    # Fillet corners
    _eval_ok(s, 'fillet_corners("sec", radius=0.04, segments=6, preview=False, name="sec_fil")')
    extra2 = json.loads(s.state.scene.get_extra_json())
    assert len(extra2["curves"]["sec_fil"]["points"]) == 4 * 7

    # Bisect capped + uncapped + clear_outer (add_box(2,2,2) spans z in [-1, 1])
    _eval_ok(s, 'add_box(2, 2, 2, name="blk") | bisect_mesh("blk", plane_point=(0,0,0), plane_normal=(0,0,1), fill=True, clear_outer=True)')
    lo, hi = s.state.scene.bounds("blk")
    assert hi[2] <= 0.001 and lo[2] >= -1.001

    s2 = Session()
    _eval_ok(s2, 'add_box(2, 2, 2, name="uncap") | bisect_mesh("uncap", plane_point=(0,0,0), plane_normal=(0,0,1), fill=False, clear_outer=True)')
    assert len(s2.state.scene.names("all")) >= 1

    # Bridge edge loops on open cylinder
    s3 = Session()
    _make_open_cylinder_scene(s3, "open_a", 0.5, 0.5, 12)
    res_b = _eval_ok(s3, 'bridge_edge_loops("open_a", segments=2, smooth=True)')
    assert res_b["outputs"][-1]["faces_added"] > 0
    assert json.loads(s3.state.scene.part_mass_json("open_a"))["open_edges"] == 0


# --- Category 22: Semantic Selection & Mesh Repair (#242-#251) ---

def test_cat22_selection_and_nested_pipe():
    s = Session()
    _eval_ok(s, 'add_box(2, 2, 2, name="bx") | select_faces("bx", "top")')
    extra = json.loads(s.state.scene.get_extra_json())
    assert len(extra["selections"]["by_part"]["bx"]["faces"]) == 2

    # Nested shape pipe safety (dsl.py:90-93)
    _eval_ok(s, 'group(add_box(1, 1, 1) | select_faces("top") | select_edges("sharp"), name="nested_sel")')
    _eval_ok(s, 'select_edges("bx", "sharp", angle_deg=45.0)')
    extra2 = json.loads(s.state.scene.get_extra_json())
    assert len(extra2["selections"]["by_part"]["bx"]["edges"]) == 12

    # select_by_tag
    s.state.scene.set_part_meta("bx", tags=["hero", "metal"])
    r = _eval_ok(s, 'select_by_tag(["hero", "metal"], match="all")')
    assert r["outputs"][-1]["parts"] == ["bx"]
    r_none = _eval_ok(s, 'select_by_tag("wood", match="none")')
    assert "bx" in r_none["outputs"][-1]["parts"]


def test_cat22_repair_separate_join_apply_shading():
    # recalculate_normals fixes inverted box
    s = Session()
    _eval_ok(s, 'add_box(1, 1, 1, name="inv")')
    _eval_ok(s, 'recalculate_normals("inv", "inward")')
    assert json.loads(s.state.scene.part_mass_json("inv"))["volume"] < 0
    _eval_ok(s, 'recalculate_normals("inv", "outward")')
    assert json.loads(s.state.scene.part_mass_json("inv"))["volume"] > 0.99

    # merge_by_distance welds duplicate verts & clears stale selection
    s2 = Session()
    s2.state.scene.add_mesh(
        "dup",
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0]],
        [[0, 1, 2], [3, 4, 5]],
    )
    _eval_ok(s2, 'select_faces("dup", "all")')
    _eval_ok(s2, 'merge_by_distance("dup", distance=1e-4)')
    assert len(s2.state.scene.get_mesh("dup")["positions"]) == 4
    assert "dup" not in json.loads(s2.state.scene.get_extra_json()).get("selections", {}).get("by_part", {})

    # fill_holes auto & fan
    s3 = Session()
    _make_open_cylinder_scene(s3, "open_h", 0.5, 1.0, 12)
    _eval_ok(s3, 'fill_holes("open_h", method="auto")')
    assert json.loads(s3.state.scene.part_mass_json("open_h"))["watertight"] is True

    s3b = Session()
    _make_open_cylinder_scene(s3b, "open_f", 0.5, 1.0, 12)
    _eval_ok(s3b, 'fill_holes("open_f", method="fan")')
    assert json.loads(s3b.state.scene.part_mass_json("open_f"))["open_edges"] == 0

    # join_meshes preserving material slots + separate_loose_parts
    s4 = Session()
    _eval_ok(s4, 'add_box(1, 1, 1, name="a") | apply_material("a", "matte_clay")')
    _eval_ok(s4, 'add_box(1, 1, 1, x=3, name="b") | apply_material("b", "brushed_metal")')
    rj = _eval_ok(s4, 'join_meshes(["a", "b"], name="joined", preserve_slots=True)')
    assert rj["outputs"][-1]["material_slots"] == 2
    jm = s4.state.scene.get_mesh("joined")
    assert set(jm["face_materials"]) == {0, 1}
    rs = _eval_ok(s4, 'separate_loose_parts("joined")')
    assert rs["outputs"][-1]["count"] == 2

    # apply_transforms detaches instance_clone
    s5 = Session()
    _eval_ok(s5, 'add_box(1, 1, 1, name="src") | instance_clone("src", "inst", offset=(2, 0, 0))')
    assert s5.state.scene.get_part_meta("inst")["instance_of"] == "src"
    _eval_ok(s5, 'apply_transforms("inst", location=True)')
    assert s5.state.scene.get_part_meta("inst")["instance_of"] is None

    # set_shading
    _eval_ok(s5, 'set_shading("src", "flat")')
    assert s5.state.scene.get_mesh("src")["shading_mode"] == "flat"
    _eval_ok(s5, 'set_shading("src", "auto", angle_deg=48.0)')
    assert abs(s5.state.scene.get_mesh("src")["auto_smooth_angle_deg"] - 48.0) < 0.01
    _eval_ok(s5, 'set_shading("src", "smooth")')
    _eval_ok(s5, 'set_shading("src", "weighted")')


# --- Category 23: Asset Import, SVG, UVs, Textures & Decals (#252-#261) ---

def test_cat23_import_mesh_and_svg(tmp_path: Path):
    stl_a = _write_ascii_stl_cube(tmp_path / "cube_ascii.stl", 1.0)
    stl_b = _write_binary_stl_cube(tmp_path / "cube_bin.stl", 1.0)
    obj_p = _write_obj_with_mtl(tmp_path / "box.obj")
    step_p = _write_faceted_step_box(tmp_path / "box.step")

    # Also export a real GLB from NullMesh for round-trip import.
    s_exp = Session()
    _eval_ok(s_exp, 'add_box(1, 1, 1, name="eb")')
    glb_p = tmp_path / "roundtrip.glb"
    s_exp.state.scene.write_glb(str(glb_p), 1.0)

    for label, fp in (("ascii", stl_a), ("bin", stl_b), ("obj", obj_p), ("step", step_p), ("glb", glb_p)):
        s = Session()
        _eval_ok(s, f'import_mesh("{fp}", unit="m", center=True, name="imp_{label}")')
        lo, hi = s.state.scene.bounds("all")
        assert abs(lo[2]) < 0.01 and (hi[2] - lo[2]) > 0.9

    # SVG import with compound hole + group transform + path commands + extrude
    svg_p = tmp_path / "logo.svg"
    svg_p.write_text(
        '<svg viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">'
        '<g transform="translate(10,10)">'
        '<path d="M 0 0 L 60 0 L 60 60 L 0 60 Z M 20 20 L 40 20 L 40 40 L 20 40 Z"/>'
        '<rect x="70" y="0" width="15" height="30" rx="3" ry="3"/>'
        '<circle cx="75" cy="50" r="8"/>'
        '<ellipse cx="75" cy="70" rx="8" ry="4"/>'
        '<polygon points="0,70 20,70 10,85"/>'
        '<polyline points="30,75 40,80 50,75"/>'
        '<line x1="0" y1="88" x2="60" y2="88"/>'
        '</g></svg>',
        encoding="utf-8",
    )
    s_svg = Session()
    _eval_ok(s_svg, f'import_svg("{svg_p}", scale=0.05, extrude_depth=0.4, name="svg_logo")')
    extra = json.loads(s_svg.state.scene.get_extra_json())
    assert len(extra["curves"]) >= 4
    assert len(s_svg.state.scene.names("all")) >= 1

    # Security: reject DOCTYPE / ENTITY
    bad_svg = tmp_path / "xxe.svg"
    bad_svg.write_text('<!DOCTYPE svg [<!ENTITY x "boom">]><svg><rect width="10" height="10"/></svg>', encoding="utf-8")
    _eval_err(s_svg, f'import_svg("{bad_svg}")')


def test_cat23_textures_decal_uv_bake_slot_blend_vcolor(tmp_path: Path):
    albedo_png = _write_png(tmp_path / "alb.png", 16, 16, lambda x, y: (220 if (x + y) % 2 == 0 else 40, 80, 180, 255))
    rough_png = _write_png(tmp_path / "rgh.png", 16, 16, lambda x, y: (int(255 * x / 15), 0, 0, 255))
    decal_png = _write_png(tmp_path / "logo.png", 16, 16, lambda x, y: (255, 60, 20, 255 if 4 <= x <= 11 and 4 <= y <= 11 else 0))
    bad_jpg = tmp_path / "bad.jpg"
    bad_jpg.write_bytes(b"\xff\xd8\xff")

    s = Session()
    _eval_ok(s, 'add_box(2, 2, 2, name="bx")')
    _eval_ok(s, f'apply_image_texture("bx", albedo="{albedo_png}", roughness="{rough_png}", scale=(2.0, 2.0))')
    _eval_err(s, f'apply_image_texture("bx", albedo="{bad_jpg}")')
    assert s.state.scene.get_mesh("bx")["material"]["albedo_tex_path"] == str(albedo_png)

    _eval_ok(s, f'add_decal("bx", "{decal_png}", pos=(0, 0, 1.0), size=(0.8, 0.8), name="dec")')
    dm = s.state.scene.get_mesh("dec")
    assert dm["material"]["role"] == "Fx" and dm["material"]["tex_alpha_cutout"] is True
    _eval_err(s, f'add_decal("bx", "{bad_jpg}")')

    _eval_ok(s, 'set_uv_scale("bx", scale_u=3.0, scale_v=2.0, offset_u=0.25, rotation_deg=45.0)')
    assert bool(s.state.scene.get_mesh("bx")["uvs"])

    _eval_ok(s, 'triplanar_map("bx", scale=2.5, blend_sharpness=6.0)')
    assert s.state.scene.get_mesh("bx")["material"]["triplanar_enabled"] is True

    # bake_normal_map (state cmd)
    _eval_ok(s, 'add_sphere(1.2, segments=24, name="hi")')
    bake_out = tmp_path / "baked_nrm.png"
    rb = _eval_ok(s, f'bake_normal_map("hi", "bx", out="{bake_out}", res=64)')
    assert bake_out.is_file() and bake_out.stat().st_size > 100 and rb["outputs"][-1]["path"] == str(bake_out)

    # assign_material_slot consuming select_faces
    _eval_ok(s, 'select_faces("bx", "top") | assign_material_slot("bx", "brushed_metal", color=(0.8, 0.8, 0.9))')
    bm = s.state.scene.get_mesh("bx")
    assert len(bm["material_slots"]) == 1 and set(bm["face_materials"]) == {0, 1}

    # blend_materials does NOT overload secondary_color
    _eval_ok(s, 'blend_materials("bx", "matte_clay", "brushed_metal", mode="slope", factor=0.7, contrast=8.0)')
    mat = s.state.scene.get_mesh("bx")["material"]
    assert mat["blend_mode"] == "slope" and mat["blend_material"] is not None

    # set_vertex_color
    for m_name in ("solid", "height", "slope", "ao", "selection"):
        _eval_ok(s, f'set_vertex_color("bx", color=(1,0,0), color_b=(0,0,1), mode="{m_name}")')
    assert len(s.state.scene.get_mesh("bx")["vertex_colors"]) == len(s.state.scene.get_mesh("bx")["positions"])


# --- Category 24: Spatial Queries, Constraints & AI Guardrails (#262-#271) ---

def test_cat24_spatial_queries_and_guardrails():
    s = Session()
    _eval_ok(s, 'add_box(2, 2, 2, name="a") | add_box(1, 1, 1, x=4, z=1.5, name="b") | frame_camera("iso", "all")')

    gb = _eval_ok(s, 'get_bounds("a")')["outputs"][-1]
    assert gb["size"] == [2.0, 2.0, 2.0] and gb["center"] == [0.0, 0.0, 0.0]

    gv = _eval_ok(s, 'get_volume_area("a")')["outputs"][-1]
    assert abs(gv["volume"] - 8.0) < 0.01 and abs(gv["surface_area"] - 24.0) < 0.05

    rc_hit = _eval_ok(s, 'raycast((0, 0, 5), (0, 0, -1))')["outputs"][-1]
    assert rc_hit["hit"] is True and rc_hit["part"] == "a" and abs(rc_hit["point"][2] - 1.0) < 1e-4
    rc_miss = _eval_ok(s, 'raycast((20, 20, 5), (0, 0, -1))')["outputs"][-1]
    assert rc_miss["hit"] is False

    cf = _eval_ok(s, 'check_floating("all")')["outputs"][-1]
    assert cf["count"] == 1 and cf["floating"][0]["part"] == "b"
    _eval_err(s, 'check_floating("all", fail=True)')

    occ = _eval_ok(s, 'check_occlusion("a")')["outputs"][-1]
    assert occ["occluded"] is False and occ["samples_total"] == 9 and occ["samples_visible"] == 9

    sr = _eval_ok(s, 'check_scale_ratio("a", "door", axis="z", tolerance=0.1)')["outputs"][-1]
    assert sr["passed"] is True
    _eval_err(s, 'check_scale_ratio("a", "cup", axis="z", tolerance=0.1, fail=True)')

    cov_b = _eval_ok(s, 'get_camera_coverage("all", method="bbox")')["outputs"][-1]
    cov_m = _eval_ok(s, 'get_camera_coverage("all", method="raster")')["outputs"][-1]
    assert cov_b["coverage_pct"] > 0.0 and cov_m["coverage_pct"] > 0.0

    dist_s = _eval_ok(s, 'get_distance("a", "b", mode="surface")')["outputs"][-1]
    dist_c = _eval_ok(s, 'get_distance("a", "b", mode="center", center_type="mass")')["outputs"][-1]
    assert dist_s["distance"] > 2.0 and dist_c["distance"] > 3.5

    _eval_ok(s, 'assert_no_overlap(["a", "b"])')
    # Atomic rollback check on overlap failure.
    before_names = s.state.scene.names("all")
    _eval_err(s, 'add_box(2, 2, 2, x=0.5, name="clip") | assert_no_overlap()')
    assert s.state.scene.names("all") == before_names

    st = _eval_ok(s, 'get_part_stats("a")')["outputs"][-1]["parts"]["a"]
    assert st["watertight"] is True and st["face_count"] == 12 and "transform" in st


# --- P6-V Python Regression Tests ---

def test_p6v_shader_keys_no_secondary_clobber():
    s = Session()
    _eval_ok(
        s,
        'add_box(1, 1, 1, name="b") | mat_marble("b", vein_color=(0.1, 0.2, 0.8)) '
        '| add_edge_wear("b", wear_color=(1, 0, 0)) | add_rust("b", color=(0, 1, 0)) '
        '| add_dust_layer("b", color=(0, 0, 1)) | add_toon_shader("b", outline_color=(1, 1, 0))',
    )
    mat = s.state.scene.get_mesh("b")["material"]
    assert mat["secondary_color"] == pytest.approx([0.1, 0.2, 0.8], abs=1e-4)
    assert mat["wear_color"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-4)
    assert mat["rust_color"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-4)
    assert mat["dust_color"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-4)
    assert mat["outline_color"] == pytest.approx([1.0, 1.0, 0.0], abs=1e-4)


def test_p6v_arch_units_mm_cm_and_door_hinge():
    s_m = Session()
    _eval_ok(s_m, 'units("m") | add_road(20, 6, 0.1, 0.15, name="rd", markings=True)')
    s_mm = Session()
    _eval_ok(s_mm, 'units("mm") | add_road(20000, 6000, 100, 150, name="rd", markings=True)')
    assert len(s_mm.state.scene.names("rd")) == 7
    vol_m = json.loads(s_m.state.scene.part_mass_json("rd.surface"))["volume"]
    vol_mm = json.loads(s_mm.state.scene.part_mass_json("rd.surface"))["volume"]
    assert abs((vol_mm / vol_m) - 1e9) / 1e9 < 1e-3

    # Open doorway hinge collision across both wall orientations and angles.
    for wall_ang in (0.0, 90.0):
        for door_ang in (-135.0, -90.0, -60.0, -45.0, 0.0, 45.0, 60.0, 90.0, 135.0):
            sw = Session()
            res = _eval_ok(
                sw,
                f'add_wall(6, 3, 0.25, angle_deg={wall_ang}, name="w") '
                f'| cut_doorway("w", width=0.9, height=2.1, frame=True, door=True, door_angle_deg={door_ang}) '
                f'| check_collision()',
            )
            assert res["outputs"][-1]["pairs"] == [], f"collision for wall={wall_ang}, door={door_ang}: {res['outputs'][-1]}"


def test_p6v_positional_compat_tags_seeds_names_and_minor():
    # Positional eab2d74 compatibility
    s_pos = Session()
    _eval_ok(s_pos, 'units("mm") | vent_grille(20, 15, 1.5, 10, "slots", "vg")')
    assert all(n.startswith("vg.") for n in s_pos.state.scene.names("all"))
    _eval_ok(s_pos, 'add_road(10, 4, 0.1, 0.15, (0, 0, 0), 0.0, "rd")')
    _eval_ok(s_pos, 'add_staircase(6, 1.2, 0.18, 0.28, (0, 0, 0), "st")')

    # randomize_seed tags
    s_tag = Session()
    _eval_ok(s_tag, 'add_terrain(size=8, height=1.2, resolution=10, seed=1, name="ter")')
    _eval_ok(s_tag, 'add_moss(count=2, name="ms") | add_rubble(count=2, name="rb") | add_rock(name="rk")')
    _eval_ok(s_tag, 'add_box(1, 1, 1, x=4, name="bx") | displace_noise("bx", amplitude=0.05, seed=1)')
    _eval_ok(s_tag, 'add_box(1, 1, 1, x=6, name="gb") | add_greebles("gb", count=2, seed=1)')
    _eval_ok(s_tag, 'add_box(1, 1, 1, x=8, name="fr") | fracture_voronoi("fr", chunks=3, seed=1)')
    _eval_ok(s_tag, 'scatter_on_surface("ter", add_box(0.2, 0.2, 0.2), count=2, seed=1)')
    assert "terrain" in s_tag.state.scene.get_part_meta("ter")["tags"]
    assert "moss" in s_tag.state.scene.get_part_meta("ms.1")["tags"]
    assert "rubble" in s_tag.state.scene.get_part_meta("rb.1")["tags"]
    assert "rock" in s_tag.state.scene.get_part_meta("rk")["tags"]
    assert "noise" in s_tag.state.scene.get_part_meta("bx")["tags"]
    rs = _eval_ok(s_tag, 'randomize_seed(seed=99)')["outputs"][-1]
    assert "ter" in rs["parts_perturbed"] and "rk" in rs["parts_perturbed"]

    # seed=True rejection
    for pipe in (
        'add_city_block(seed=True)',
        'add_god_rays(seed=True)',
        'add_fire(seed=True)',
        'add_terrain(seed=True)',
        'add_moss(seed=True)',
        'add_rubble(seed=True)',
        'add_tree(seed=True)',
        'add_rock(seed=True)',
        'add_starfield(seed=True)',
        'add_box(1, 1, 1, name="b") | add_glitch_slice("b", seed=True)',
    ):
        _eval_err(Session(), pipe)

    # Double-call default name ergonomics + first-call base names preserved
    sd = Session()
    _eval_ok(sd, 'add_tree(pos=(0,0,0)) | add_tree(pos=(5,0,0))')
    _eval_ok(sd, 'add_rock(pos=(0,2,0)) | add_rock(pos=(2,2,0))')
    _eval_ok(sd, 'add_clouds() | add_clouds()')
    _eval_ok(sd, 'add_fire() | add_fire(origin=(2,0,0))')
    assert sd.state.scene.names("clouds") and sd.state.scene.names("clouds_2")
    assert sd.state.scene.names("fire") and sd.state.scene.names("fire_2")
    _eval_err(sd, 'add_rock(name="rock")')

    # Minor validation checks
    _eval_err(Session(), 'units("mm") | vent_grille(True, 10)')
    _eval_err(Session(), 'gear(teeth=True)')
    _eval_err(Session(), 'add_god_rays(height=1e309)')
    _eval_err(Session(), 'group(add_kinetic_wave(count_x=2, count_y=2), name="bad")')
    _eval_err(Session(), 'add_wall(4, 3, 0.2, name="w") | cut_window("w", pos=(0, 2.0), height=1.2, sill=0.9)')
    _eval_err(Session(), 'add_wall(4, 3, 0.2, name="w") | cut_doorway("w", pos=(0, 1.5), height=2.1)')
    s_ter = Session()
    _eval_ok(s_ter, 'group(add_box(1,1,1), name="ter")')
    _eval_err(s_ter, 'add_terrain(name="ter")')


def test_p7_fix_geom_assets_regressions(tmp_path: Path):
    # Bug #2: apply_transforms() resets set_transform()'s actual metadata schema.
    st = Session()
    _eval_ok(
        st,
        'add_box(2,1,1,name="b") '
        '| set_transform("b", position=[1,2,3], rotation=[0,0,90], scale=[2,1,1]) '
        '| apply_transforms("b")',
    )
    after_apply = st.state.scene.bounds("b")
    extra_tr = json.loads(st.state.scene.get_extra_json())["transforms"]["b"]
    assert extra_tr["rotation_deg"] == [0.0, 0.0, 0.0]
    assert extra_tr["quaternion"] is None
    assert extra_tr["mat3"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert extra_tr["scale"] == [1.0, 1.0, 1.0]
    assert not any(k in extra_tr for k in ("rot_deg", "quat", "pending", "pos"))
    _eval_ok(st, 'set_transform("b", rotation=[0,0,0])')
    after_rot0 = st.state.scene.bounds("b")
    for k in range(3):
        assert abs(after_apply[0][k] - after_rot0[0][k]) < 1e-6
        assert abs(after_apply[1][k] - after_rot0[1][k]) < 1e-6
    _eval_ok(st, 'apply_transforms("b", location=True)')
    extra_loc = json.loads(st.state.scene.get_extra_json())["transforms"]["b"]
    assert extra_loc["position"] == [0.0, 0.0, 0.0]

    # Bug #3: extrude_profile(bevel > 0) is watertight both without and with holes + twist.
    se = Session()
    _eval_ok(se, 'add_polyline([(-1,-1),(1,-1),(1,1),(-1,1)], closed=True, name="sq", preview=False)')
    _eval_ok(se, 'extrude_profile("sq", depth=1.0, bevel=0.1, name="exb0")')
    wt0 = json.loads(se.state.scene.check_watertight_json("exb0"))["parts"][0]
    assert wt0["watertight"] is True and wt0["open_edges"] == 0
    _eval_ok(
        se,
        'extrude_profile("sq", depth=1.0, holes=[[(-0.3,-0.3),(0.3,-0.3),(0.3,0.3),(-0.3,0.3)]], '
        'bevel=0.1, twist_deg=15, name="exbh")',
    )
    wth = json.loads(se.state.scene.check_watertight_json("exbh"))["parts"][0]
    assert wth["watertight"] is True and wth["open_edges"] == 0

    # Bug #4: bridge_edge_loops connects unequal-count loops without disconnected shells.
    sb1 = Session()
    _make_open_cylinder_scene(sb1, "c1", 0.5, 0.5, 12)
    _make_open_cylinder_scene(sb1, "c2", 0.4, 0.5, 8)
    sb1.state.scene.translate(0.0, 0.0, 1.5, "c2")
    _eval_ok(
        sb1,
        'bridge_edge_loops("c1", other="c2", '
        'loop_a=[12,13,14,15,16,17,18,19,20,21,22,23], '
        'loop_b=[24,25,26,27,28,29,30,31], segments=2, smooth=True, twist=1)',
    )
    wt_b1 = json.loads(sb1.state.scene.check_watertight_json("c1"))["parts"][0]
    assert wt_b1["open_edges"] == 20 and wt_b1["shells"] == 1

    sb2 = Session()
    _eval_ok(
        sb2,
        'add_cylinder(1, 2, segments=12, name="t") '
        '| bisect_mesh("t", plane_point=[0,0,-0.5], clear_inner=True, fill=False) '
        '| bisect_mesh("t", plane_point=[0,0,0.5], clear_outer=True, fill=False)',
    )
    _eval_ok(sb2, 'bridge_edge_loops("t")')
    wt_b2 = json.loads(sb2.state.scene.check_watertight_json("t"))["parts"][0]
    assert wt_b2["open_edges"] == 0 and wt_b2["watertight"] is True and (wt_b2["shells"] + wt_b2["cavities"]) == 1

    # Also verify positive-volume unequal-loop hollow pipe (12-seg outer + 8-seg inner, bridged both ends).
    sb2p = Session()
    _make_open_cylinder_scene(sb2p, "outer_p", 0.5, 1.0, 12)
    _make_open_cylinder_scene(sb2p, "inner_p", 0.3, 1.0, 8)
    _eval_ok(sb2p, 'recalculate_normals("inner_p", mode="inward")')
    _eval_ok(sb2p, 'bridge_edge_loops("outer_p", other="inner_p")')
    _eval_ok(sb2p, 'bridge_edge_loops("outer_p")')
    wt_b2p = json.loads(sb2p.state.scene.check_watertight_json("outer_p"))["parts"][0]
    assert wt_b2p["open_edges"] == 0 and wt_b2p["shells"] == 1 and wt_b2p["watertight"] is True and wt_b2p["volume"] > 0.3

    sb3 = Session()
    _make_open_cylinder_scene(sb3, "eq1", 0.5, 0.5, 12)
    _make_open_cylinder_scene(sb3, "eq2", 0.5, 0.5, 12)
    sb3.state.scene.translate(0.0, 0.0, 1.5, "eq2")
    _eval_ok(sb3, 'bridge_edge_loops("eq1", other="eq2")')
    wt_b3 = json.loads(sb3.state.scene.check_watertight_json("eq1"))["parts"][0]
    assert wt_b3["open_edges"] == 24 and wt_b3["shells"] == 1

    # Bug #8: offset_profile splits disjoint positive-area islands into separate curves (no bogus holes).
    so = Session()
    _eval_ok(
        so,
        'add_polyline([(-3,-1),(-1,-1),(-1,-0.3),(1,-0.3),(1,-1),(3,-1),(3,1),(1,1),(1,0.3),(-1,0.3),(-1,1),(-3,1)], '
        'closed=True, preview=False, name="db") '
        '| offset_profile("db", distance=-0.4, preview=False, name="db_in")',
    )
    curves = json.loads(so.state.scene.get_extra_json())["curves"]
    assert "db_in" in curves and "db_in_2" in curves
    assert curves["db_in"]["holes"] == [] and curves["db_in_2"]["holes"] == []

    # Bug #9: assign_material_slot rejects bool/float face indices.
    sm = Session()
    _eval_ok(sm, 'add_box(1,1,1,name="b")')
    _eval_err(sm, 'assign_material_slot("b", "brushed_metal", faces=[True])')
    _eval_err(sm, 'assign_material_slot("b", "brushed_metal", faces=[1.9])')
    _eval_err(sm, 'assign_material_slot("b", "brushed_metal", faces=[True, 1.9])')

    # Bug #11: vent_grille positional arg 4 is pattern ("hex"), matching HEAD 9a88c31.
    sv = Session()
    _eval_ok(sv, 'units("mm") | vent_grille(20, 15, 2.0, 5.0, "hex")')
    vnames = sv.state.scene.names("all")
    assert len(vnames) == 11 and all(n.startswith("vent_grille1.") for n in vnames)

    # Bug #12: add_roof flat default overhang scales with scene units.
    sr_m = Session()
    _eval_ok(sr_m, 'units("m") | add_roof(width=6, depth=8, height=2.5, style="flat", thickness=0.2, name="rm")')
    sr_mm = Session()
    _eval_ok(sr_mm, 'units("mm") | add_roof(width=6000, depth=8000, height=2500, style="flat", thickness=200, name="rmm")')
    vm = json.loads(sr_m.state.scene.part_mass_json("rm"))["volume"]
    vmm = json.loads(sr_mm.state.scene.part_mass_json("rmm"))["volume"]
    assert abs((vmm / vm) - 1e9) / 1e9 < 1e-6

    # Bug #13: bake_normal_map defers mkdir until after validation.
    sn = Session()
    _eval_ok(sn, 'add_box(1,1,1,name="lo")')
    missing_dir = tmp_path / "never_created_bake"
    _eval_err(sn, f'bake_normal_map("nonexistent_hi", "lo", out="{missing_dir / "n.png"}")')
    assert not missing_dir.exists()


def test_apply_transforms_rotation_only_preserves_world_scale():
    s = Session()
    _eval_ok(
        s,
        'add_box(1, 1, 1, name="b") '
        '| set_transform("b", rotation=[0, 0, 90], scale=[2, 1, 1]) '
        '| apply_transforms("b", rotation=True, scale=False)',
    )
    lo, hi = s.state.scene.bounds("b")
    size = [hi[k] - lo[k] for k in range(3)]
    assert size == pytest.approx([1.0, 2.0, 1.0], abs=1e-6)
    tr = json.loads(s.state.scene.get_extra_json())["transforms"]["b"]
    assert tr["mat3"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert tr["scale"] == pytest.approx([1.0, 2.0, 1.0], abs=1e-6)
    _eval_ok(s, 'set_transform("b", scale=[1, 1, 1])')
    lo2, hi2 = s.state.scene.bounds("b")
    assert [hi2[k] - lo2[k] for k in range(3)] == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)


def test_cut_doorway_and_window_on_dotted_wall_target():
    s = Session()
    _eval_ok(
        s,
        'add_room_shell(width=6, depth=5, height=3.2, name="floor1") '
        '| cut_doorway("floor1.wall_front", pos=(0, 0), width=1.1, height=2.1, frame=True, door=True, door_angle_deg=15) '
        '| cut_window("floor1.wall_front", pos=(-1.8, 0), width=1.0, height=1.1, sill=0.9, frame=True)',
    )
    names = set(s.state.scene.names("all"))
    assert "floor1_wall_front_door" in names
    assert any(n.startswith("floor1_wall_front_door_frame.") for n in names)
    assert any(n.startswith("floor1_wall_front_window_frame.") for n in names)


