import json
import math
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from nullmesh import Session
from nullmesh.dsl import nullmesh_home
from nullmesh.render_backend import BACKENDS, NullMeshError, RenderMetadata, register_backend


def cli(pipeline, cwd, *options, env=None):
    proc = subprocess.run(
        [sys.executable, "-m", "nullmesh.cli", *options, pipeline],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    return proc.returncode, json.loads(proc.stdout)


def paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png(path: Path) -> tuple[int, int, int, bytes]:
    """Pure-stdlib PNG decoder for 8-bit RGB/RGBA PNGs (no NumPy/Pillow)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "invalid PNG signature"
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(data):
        length, ctype = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", chunk)
            assert bit_depth == 8 and comp == 0 and flt == 0 and interlace == 0
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    channels = {2: 3, 6: 4}[color_type]
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    out = bytearray(height * stride)
    prev = bytearray(stride)
    idx = 0
    for y in range(height):
        ftype = raw[idx]
        idx += 1
        row = bytearray(raw[idx:idx + stride])
        idx += stride
        if ftype == 1:
            for i in range(channels, stride):
                row[i] = (row[i] + row[i - channels]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                up_left = prev[i - channels] if i >= channels else 0
                row[i] = (row[i] + paeth(left, prev[i], up_left)) & 0xFF
        elif ftype != 0:
            raise AssertionError(f"unsupported PNG filter type {ftype}")
        out[y * stride:(y + 1) * stride] = row
        prev = row
    return width, height, channels, bytes(out)


def mean_luma(img: tuple[int, int, int, bytes], box=None) -> float:
    w, h, ch, px = img
    x0, y0, x1, y1 = box if box else (0, 0, w, h)
    total = 0.0
    count = 0
    for y in range(y0, y1):
        base = y * w * ch
        for x in range(x0, x1):
            i = base + x * ch
            total += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]
            count += 1
    return total / count


def luma_std(img: tuple[int, int, int, bytes]) -> float:
    w, h, ch, px = img
    mu = mean_luma(img)
    acc = 0.0
    for i in range(0, len(px), ch):
        lum = 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]
        acc += (lum - mu) ** 2
    return math.sqrt(acc / (w * h))


def mean_abs_diff(a: tuple[int, int, int, bytes], b: tuple[int, int, int, bytes]) -> float:
    assert a[:3] == b[:3]
    ch = a[2]
    pa, pb = a[3], b[3]
    acc = 0
    for i in range(0, len(pa), ch):
        acc += abs(pa[i] - pb[i]) + abs(pa[i + 1] - pb[i + 1]) + abs(pa[i + 2] - pb[i + 2])
    return acc / (3 * a[0] * a[1])


def payload(session: Session) -> dict:
    return json.loads(session.state.scene.export_render_payload_json())


# --- Lookdev state, undo, persistence, rollback ---

def test_nullmesh_home_env(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path / "custom_home"))
    assert nullmesh_home() == tmp_path / "custom_home"
    monkeypatch.delenv("NULLMESH_HOME", raising=False)
    assert nullmesh_home() == Path.home() / ".nullmesh"


def test_lookdev_commands_history_undo_reset_and_persistence(tmp_path, monkeypatch):
    env = {"NULLMESH_HOME": str(tmp_path / "home"), "PATH": subprocess.os.environ.get("PATH", "")}
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path / "home"))
    pipe = (
        'box(1, 1, 1, name="hero") '
        '| apply_material("hero", "matte_obsidian", roughness=0.35) '
        '| add_emission("hero", color=(0.2, 0.6, 1.0), strength=4.0) '
        '| add_studio_light("dramatic_rim", intensity=1.2) '
        '| add_volumetric_fog(density=0.08, color=(0.6, 0.7, 0.9), height_falloff=0.4, start=0.5, anisotropy=0.4) '
        '| add_ground(z=-0.5, size=20.0, material="studio_floor", roughness=0.4) '
        '| frame_camera("front", target="hero", fill=0.6) '
        '| set_focal_length(35)'
    )
    code, out = cli(pipe, tmp_path, "--scene", "look", env=env)
    assert code == 0 and out["ok"], out

    # Reload across a fresh process/Session
    s = Session("look")
    res = s.eval("history()")
    assert res["ok"] and len(res["outputs"][0]["steps"]) == 8
    p = payload(s)
    assert p["parts"][0]["material"]["preset"] == "matte_obsidian"
    assert p["parts"][0]["material"]["roughness"] == pytest.approx(0.35)
    assert p["parts"][0]["material"]["emissive_strength"] == pytest.approx(4.0)
    assert p["fog"]["enabled"] and p["fog"]["density"] == pytest.approx(0.08)
    assert p["ground"]["enabled"] and p["ground"]["z"] == pytest.approx(-0.5)
    assert p["camera"]["focal_length_mm"] == pytest.approx(35.0)
    assert len(p["lights"]) == 4

    # Undo focal length
    s.eval("undo()")
    assert payload(s)["camera"]["focal_length_mm"] == pytest.approx(50.0)
    # Reset clears geometry and lookdev
    s.eval("reset()")
    p_empty = payload(s)
    assert p_empty["parts"] == [] and not p_empty["fog"]["enabled"] and not p_empty["ground"]["enabled"]


@pytest.mark.parametrize("bad_stage, expected", [
    ('apply_material("a", "unobtanium")', "unknown material"),
    ('apply_material("ghost", "glass")', "no part named"),
    ('apply_material("a", "plastic", roughness=2.0)', "roughness"),
    ('apply_material("a", "plastic", ior=0.5)', "ior"),
    ('add_emission("a", color=(1, 0), strength=2)', "3-number"),
    ('add_emission("a", color=(1, 0, 0), strength=-1)', "strength"),
    ('add_studio_light("disco")', "unknown light preset"),
    ('add_studio_light("custom", kind="laser")', "unknown light kind"),
    ('add_volumetric_fog(density=-0.1)', "density"),
    ('add_volumetric_fog(anisotropy=1.5)', "anisotropy"),
    ('add_ground(material="lava")', "unknown material"),
    ('frame_camera("wormseye")', "unknown camera preset"),
    ('frame_camera("front", target="missing")', "no part named"),
    ('set_focal_length(2)', "focal length"),
])
def test_lookdev_invalid_inputs_roll_back_atomically(bad_stage, expected):
    s = Session()
    assert s.eval('box(1, 1, 1, name="a") | apply_material("a", "ceramic_white")')["ok"]
    before_steps = s.eval("history()")["outputs"][0]["steps"]
    before_mat = payload(s)["parts"][0]["material"]

    res = s.eval(f'set_focal_length(85) | {bad_stage}')
    assert not res["ok"] and expected in res["error"], res
    assert res["stage"] == 2
    assert s.eval("history()")["outputs"][0]["steps"] == before_steps
    assert payload(s)["parts"][0]["material"] == before_mat
    assert payload(s)["camera"]["focal_length_mm"] == pytest.approx(50.0)


def test_material_preserved_across_array_mirror_boolean_shell():
    s = Session()
    assert s.eval('box(2, 2, 2, name="a") | apply_material("a", "brushed_metal") | array("a", x=2, gap=0.5)')["ok"]
    assert all(p["material"]["preset"] == "brushed_metal" for p in payload(s)["parts"])

    s = Session()
    assert s.eval('box(1, 1, 1, name="m") | translate("m", x=2) | apply_material("m", "anodized_dark") | mirror("m")')["ok"]
    assert all(p["material"]["preset"] == "anodized_dark" for p in payload(s)["parts"])

    s = Session()
    assert s.eval(
        'box(4, 4, 4, name="base") | apply_material("base", "matte_obsidian") '
        '| cut("base", cylinder(1, 6))'
    )["ok"]
    assert payload(s)["parts"][0]["material"]["preset"] == "matte_obsidian"

    s = Session()
    assert s.eval(
        'box(2, 2, 2, name="t1") | apply_material("t1", "ceramic_white") '
        '| box(2, 2, 2, name="t2") | translate("t2", x=1) | apply_material("t2", "plastic") '
        '| union("t1", "t2")'
    )["ok"]
    assert payload(s)["parts"][0]["material"]["preset"] == "ceramic_white"

    s = Session()
    assert s.eval(
        'box(2, 2, 2, name="k") | apply_material("k", "plastic") '
        '| intersect("k", box(2, 2, 2) | translate(x=1))'
    )["ok"]
    assert payload(s)["parts"][0]["material"]["preset"] == "plastic"

    s = Session()
    assert s.eval('box(4, 4, 4, name="sh") | apply_material("sh", "matte_clay") | shell("sh", t=0.4, open="top")')["ok"]
    assert payload(s)["parts"][0]["material"]["preset"] == "matte_clay"


def test_material_and_emission_inside_nested_shapes_and_lookdev_rejected():
    s = Session()
    res = s.eval(
        'group('
        'box(1, 1, 1) | apply_material("matte_obsidian") | translate(x=-1), '
        'sphere(0.5) | apply_material("glass") | add_emission((0.2, 0.8, 1.0), 6.0) | translate(x=1), '
        'name="g")'
    )
    assert res["ok"], res
    parts = {p["name"]: p["material"] for p in payload(s)["parts"]}
    assert parts["g.1"]["preset"] == "matte_obsidian"
    assert parts["g.2"]["preset"] == "glass"
    assert parts["g.2"]["emissive_strength"] == pytest.approx(6.0)

    # Scene-wide lookdev commands MUST be rejected inside nested shapes
    for bad in [
        'group(box(1,1,1) | add_volumetric_fog())',
        'group(box(1,1,1) | frame_camera("front"))',
        'group(box(1,1,1) | add_studio_light("soft_studio"))',
    ]:
        err = s.eval(bad)
        assert not err["ok"] and "only modifiers" in err["error"], err


def test_core_lookdev_does_not_import_packs():
    code = """
import json, sys
from nullmesh import Session
s = Session()
assert s.eval('box(1,1,1) | apply_material("box1", "matte_obsidian") | add_studio_light("dramatic_rim") | add_volumetric_fog() | frame_camera("3/4_hero")')["ok"]
print(json.dumps(sorted(m for m in sys.modules if m.startswith("nullmesh.packs."))))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == []


# --- M2B Exit Criterion CLI test (1080p hero PNG) ---

def test_m2b_exit_criterion_1080p_hero_cli(tmp_path):
    hero_png = tmp_path / "hero.png"
    env = {
        "NULLMESH_HOME": str(tmp_path / "home"),
        "PATH": subprocess.os.environ.get("PATH", ""),
    }
    pipe = (
        'rounded_box(1,1,1,0.1) '
        '| apply_material("rounded_box1", "matte_obsidian") '
        '| add_studio_light("dramatic_rim") '
        '| add_volumetric_fog() '
        '| frame_camera("3/4_hero") '
        f'| render("{hero_png.as_posix()}", mode="realtime", res=1080)'
    )
    code, out = cli(pipe, tmp_path, "--scene", "hero", env=env)
    assert code == 0 and out["ok"], out
    meta = out["outputs"][0]
    assert meta["type"] == "render"
    assert meta["mode"] == "realtime"
    assert meta["path"] == hero_png.as_posix()
    assert meta["width"] == 1920 and meta["height"] == 1080
    assert meta["is_blank"] is False
    assert 0.0 < meta["alpha_coverage_pct"] < 100.0
    assert meta["ms"] > 0.0
    assert meta["backend"] == "wgpu"
    assert isinstance(meta["adapter"], str) and len(meta["adapter"]) > 0

    img = decode_png(hero_png)
    assert img[0] == 1920 and img[1] == 1080
    assert luma_std(img) > 5.0


# --- Differential visual verification tests (320x180 for speed) ---

def _render(pipe: str, path: Path) -> tuple[dict, tuple[int, int, int, bytes]]:
    s = Session()
    res = s.eval(f'{pipe} | render("{path.as_posix()}", mode="realtime", res=180)')
    assert res["ok"], res
    return res["outputs"][0], decode_png(path)


def test_differential_fog_emission_material_ground_camera(tmp_path):
    # 1. Fog on vs off
    _, no_fog = _render(
        'rounded_box(1,1,1,0.1) | apply_material("rounded_box1", "matte_obsidian") | add_studio_light("dramatic_rim")',
        tmp_path / "no_fog.png",
    )
    _, with_fog = _render(
        'rounded_box(1,1,1,0.1) | apply_material("rounded_box1", "matte_obsidian") | add_studio_light("dramatic_rim") | add_volumetric_fog(density=0.12)',
        tmp_path / "with_fog.png",
    )
    assert mean_abs_diff(no_fog, with_fog) > 2.0

    # 2. Emission + bloom
    _, no_em = _render(
        'sphere(0.6, name="orb") | apply_material("orb", "matte_obsidian")',
        tmp_path / "no_em.png",
    )
    _, with_em = _render(
        'sphere(0.6, name="orb") | apply_material("orb", "matte_obsidian") | add_emission("orb", color=(1.0, 0.35, 0.1), strength=8.0)',
        tmp_path / "with_em.png",
    )
    assert mean_luma(with_em) > mean_luma(no_em) + 15.0

    # 3. matte_obsidian vs ceramic_white luminance
    _, obs = _render('box(1,1,1,name="b") | apply_material("b", "matte_obsidian") | add_studio_light("soft_studio")', tmp_path / "obs.png")
    _, wht = _render('box(1,1,1,name="b") | apply_material("b", "ceramic_white") | add_studio_light("soft_studio")', tmp_path / "wht.png")
    assert mean_luma(wht) > mean_luma(obs) + 20.0

    # 4. add_ground() changes lower frame
    _, no_gnd = _render('box(1,1,1,name="b") | add_studio_light("three_point")', tmp_path / "no_gnd.png")
    _, with_gnd = _render('box(1,1,1,name="b") | add_studio_light("three_point") | add_ground(color=(0.35, 0.36, 0.40))', tmp_path / "with_gnd.png")
    lower = (0, 120, 320, 180)
    assert mean_luma(with_gnd, lower) > mean_luma(no_gnd, lower) + 5.0

    # 5. set_focal_length(24) vs set_focal_length(85) changes coverage
    meta_24, _ = _render('box(1,1,1) | frame_camera("3/4_hero") | set_focal_length(24)', tmp_path / "f24.png")
    meta_85, _ = _render('box(1,1,1) | frame_camera("3/4_hero") | set_focal_length(85)', tmp_path / "f85.png")
    assert meta_85["alpha_coverage_pct"] > meta_24["alpha_coverage_pct"] * 2.0

    # 6. frame_camera presets differ (using asymmetric box)
    _, hero = _render('box(2,1,0.5) | frame_camera("3/4_hero")', tmp_path / "c_hero.png")
    _, front = _render('box(2,1,0.5) | frame_camera("front")', tmp_path / "c_front.png")
    _, top = _render('box(2,1,0.5) | frame_camera("top")', tmp_path / "c_top.png")
    assert mean_abs_diff(hero, front) > 2.0
    assert mean_abs_diff(front, top) > 2.0


def test_render_modes_empty_scene_glass_and_units(tmp_path):
    # mode="snapshot" through render() keeps 2*res x 2*res grid
    s = Session()
    snap_path = tmp_path / "snap.png"
    res = s.eval(f'box(1,1,1) | render("{snap_path.as_posix()}", mode="snapshot", res=256)')
    assert res["ok"], res
    meta = res["outputs"][0]
    assert meta["width"] == 512 and meta["height"] == 512 and meta["backend"] == "cpu"
    assert decode_png(snap_path)[:2] == (512, 512)

    # mode="pathtrace" now delegates lazily to the Phase 4 Mitsuba 3 backend
    pt_path = tmp_path / "pt.png"
    pt = s.eval(f'render("{pt_path.as_posix()}", mode="pathtrace", res=120, samples=4)')
    assert pt["ok"], pt
    pt_meta = pt["outputs"][0]
    assert pt_meta["mode"] == "pathtrace" and pt_meta["backend"] == "mitsuba"
    assert not pt_meta["is_blank"] and decode_png(pt_path)[:2] == (214, 120)

    # Empty scene renders cleanly as blank
    empty_path = tmp_path / "empty.png"
    em_res = Session().eval(f'render("{empty_path.as_posix()}", mode="realtime", res=180)')
    assert em_res["ok"], em_res
    em_meta = em_res["outputs"][0]
    assert em_meta["is_blank"] is True and em_meta["alpha_coverage_pct"] == 0.0
    assert decode_png(empty_path)[:2] == (320, 180)

    # Translucent glass + mm units + custom spot light
    mm_path = tmp_path / "mm_glass.png"
    mm_res = Session().eval(
        'units("mm") | rounded_box(40, 30, 20, 4, name="g") '
        '| apply_material("g", "glass") '
        '| add_studio_light("key", kind="spot", position=(60, -60, 80), intensity=3.0) '
        f'| render("{mm_path.as_posix()}", mode="realtime", res=180)'
    )
    assert mm_res["ok"], mm_res
    assert not mm_res["outputs"][0]["is_blank"] and mm_res["outputs"][0]["alpha_coverage_pct"] > 5.0


def test_render_backend_registry_extensible():
    class DummyBackend:
        def render(self, state, mode, res, out_path, **opts):
            return RenderMetadata(
                type="render",
                mode=mode,
                path=out_path,
                width=res,
                height=res,
                is_blank=True,
                alpha_coverage_pct=0.0,
                ms=0.1,
                backend="dummy",
                adapter="test",
                samples=opts.get("samples"),
            )

    register_backend("_test_dummy", DummyBackend())
    try:
        res = Session().eval('render("dummy.png", mode="_test_dummy", res=64, samples=4)')
        assert res["ok"], res
        assert res["outputs"][0]["backend"] == "dummy" and res["outputs"][0]["samples"] == 4
    finally:
        BACKENDS.pop("_test_dummy", None)
    with pytest.raises(NullMeshError):
        register_backend("", DummyBackend())
