"""Comprehensive P6-M2 tests for all 59 commands across 7 lookdev/diagnostics/vision packs.

Covers:
- Exact pack command inventory, module ownership, kind/takes metadata, and zero cross-pack imports
- Direct invocation AND Session.eval() DSL pipelines (via monkeypatched registry.PACKS)
- Real headless wgpu renders verifying pixel diffs for shaders, procedural materials, weathering,
  lighting, HDRI RGBE, FX, DOF, post-FX, LUTs, backdrops, depth-16, tangent normals, wireframe,
  and multi-variant contact sheets
- Pure Python stdlib only (no NumPy/Pillow/OpenCV/SciPy)
"""

from __future__ import annotations

import ast
import importlib
import json
import math
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from nullmesh import Session, registry
from nullmesh._nullmesh import Scene

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKS_DIR = REPO_ROOT / "python" / "nullmesh" / "packs"

EXPECTED_COMMANDS: dict[str, list[tuple[str, str, str | None]]] = {
    "shaders": [
        ("add_glass", "modifier", None),
        ("add_subsurface", "modifier", None),
        ("add_anisotropic", "modifier", None),
        ("add_hologram", "modifier", None),
        ("add_toon_shader", "modifier", None),
        ("add_edge_wear", "modifier", None),
        ("add_grime", "modifier", None),
        ("add_rust", "modifier", None),
    ],
    "materials": [
        ("mat_carbon_fiber", "modifier", None),
        ("mat_wood_grain", "modifier", None),
        ("mat_concrete", "modifier", None),
        ("mat_marble", "modifier", None),
        ("mat_brick_wall", "modifier", None),
        ("mat_iridescent", "modifier", None),
        ("mat_chrome", "modifier", None),
        ("mat_fabric_weave", "modifier", None),
        ("mat_wet_asphalt", "modifier", None),
        ("mat_circuit_board", "modifier", None),
    ],
    "lighting": [
        ("add_sun_sky", "lookdev", None),
        ("add_hdri", "lookdev", None),
        ("add_area_light", "lookdev", None),
        ("add_spot_light", "lookdev", None),
        ("add_neon_sign", "shape", None),
        ("add_gobo_light", "lookdev", None),
        ("add_caustics", "lookdev", None),
        ("add_rim_highlight", "lookdev", None),
        ("set_exposure", "lookdev", None),
    ],
    "fx": [
        ("add_god_rays", "shape", None),
        ("add_dust_motes", "shape", None),
        ("add_rain_particles", "shape", None),
        ("add_laser_beam", "shape", None),
        ("add_particle_shell", "shape", None),
        ("add_clouds", "shape", None),
        ("add_smoke_plume", "shape", None),
        ("add_fire", "shape", None),
        ("add_sparks", "shape", None),
    ],
    "camera_post": [
        ("set_dof", "lookdev", None),
        ("add_camera_shake", "lookdev", None),
        ("add_bloom", "lookdev", None),
        ("add_vignette", "lookdev", None),
        ("add_chromatic_aberration", "lookdev", None),
        ("add_film_grain", "lookdev", None),
        ("apply_lut", "lookdev", None),
        ("set_backdrop", "lookdev", None),
    ],
    "diagnostics": [
        ("snapshot_4view", "state", None),
        ("check_watertight", "state", None),
        ("assert_bounds", "state", None),
        ("auto_uv_unwrap", "modifier", None),
        ("bake_ao", "modifier", None),
        ("auto_lod", "modifier", None),
        ("cull_frustum", "modifier", None),
    ],
    "vision": [
        ("render_depth_map", "state", None),
        ("render_normal_map", "state", None),
        ("render_id_mask", "state", None),
        ("render_clay_pass", "state", None),
        ("render_contact_sheet", "state", None),
        ("compare_render", "state", None),
        ("render_wireframe_pass", "state", None),
        ("dump_scene_graph", "state", None),
    ],
}


@pytest.fixture
def lookdev_registry(monkeypatch):
    """Register all 59 P6-M2 commands temporarily in registry.PACKS without editing registry.py."""
    for pack, entries in EXPECTED_COMMANDS.items():
        for name, _, _ in entries:
            monkeypatch.setitem(registry.PACKS, name, pack)
    return EXPECTED_COMMANDS


# --- Pure-stdlib PNG & Radiance HDR helpers ---

def _read_png_info(path: Path) -> tuple[int, int, int, int, bytes]:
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
    raw = zlib.decompress(bytes(idat))
    channels = {0: 1, 2: 3, 6: 4}[color_type]
    bpp = channels * (bit_depth // 8)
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
            if ftype == 0:
                p = 0
            elif ftype == 1:
                p = a
            elif ftype == 2:
                p = b
            elif ftype == 3:
                p = (a + b) >> 1
            elif ftype == 4:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                p = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            else:
                raise AssertionError(f"unsupported PNG filter {ftype}")
            recon[row_out + x] = (row_in[x] + p) & 0xFF
    return width, height, bit_depth, color_type, bytes(recon)


def _to_rgb8(img: tuple[int, int, int, int, bytes]) -> bytes:
    w, h, bd, ct, px = img
    assert bd == 8 and ct in (2, 6)
    if ct == 2:
        return px
    out = bytearray(w * h * 3)
    for i in range(w * h):
        out[i * 3 : i * 3 + 3] = px[i * 4 : i * 4 + 3]
    return bytes(out)


def _mean_abs_diff(a: bytes, b: bytes) -> float:
    assert len(a) == len(b)
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def _mean_luma(rgb: bytes) -> float:
    n = len(rgb) // 3
    return sum(0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2] for i in range(0, len(rgb), 3)) / n


def _luma_std(rgb: bytes) -> float:
    mu = _mean_luma(rgb)
    n = len(rgb) // 3
    var = sum(
        (0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2] - mu) ** 2
        for i in range(0, len(rgb), 3)
    ) / n
    return math.sqrt(var)


def _write_synthetic_rgbe_hdr(path: Path, width: int = 16, height: int = 8) -> None:
    """Write a tiny uncompressed Radiance RGBE .hdr with a bright warm top-right sky gradient."""
    def float_to_rgbe(r: float, g: float, b: float) -> bytes:
        v = max(r, g, b)
        if v < 1e-32:
            return b"\x00\x00\x00\x00"
        mant, exp = math.frexp(v)
        scale = mant * 256.0 / v
        return bytes([
            min(255, int(r * scale)),
            min(255, int(g * scale)),
            min(255, int(b * scale)),
            min(255, max(0, exp + 128)),
        ])

    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n".encode("ascii")
    pixels = bytearray()
    for y in range(height):
        t_v = 1.0 - y / max(height - 1, 1)
        for x in range(width):
            t_u = x / max(width - 1, 1)
            r = 0.3 + 4.5 * t_v * (0.2 + 0.8 * t_u)
            g = 0.5 + 3.0 * t_v * (0.5 + 0.5 * t_u)
            b = 1.4 + 2.5 * (1.0 - t_u * 0.6)
            pixels.extend(float_to_rgbe(r, g, b))
    path.write_bytes(header + bytes(pixels))


def _eval_ok(session: Session, pipeline: str, assertions=None) -> dict:
    res = session.eval(pipeline, assertions=assertions)
    assert res["ok"], f"pipeline failed: {res}"
    return res


def _render_rgb(pipe: str, path: Path, res: int = 120) -> tuple[dict, bytes]:
    s = Session()
    out = _eval_ok(s, f'{pipe} | render("{path.as_posix()}", mode="realtime", res={res})')
    meta = out["outputs"][-1]
    assert not meta["is_blank"], f"unexpected blank render for {pipe}"
    return meta, _to_rgb8(_read_png_info(path))


# --- 1. Inventory, module ownership & zero cross-pack imports ---

def test_pack_inventory_ownership_and_no_cross_pack_imports(lookdev_registry):
    total = 0
    for pack, entries in EXPECTED_COMMANDS.items():
        mod = importlib.import_module(f"nullmesh.packs.{pack}")
        src_path = PACKS_DIR / f"{pack}.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        # Zero cross-pack imports in AST.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("nullmesh.packs"), f"cross-pack import in {pack}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.module and "packs" in node.module:
                    raise AssertionError(f"cross-pack import in {pack}: {node.module}")
                if node.level == 1 and node.module and node.module != "_nullmesh":
                    raise AssertionError(f"sibling pack import in {pack}: .{node.module}")

        # Exact command set & metadata.
        declared = [
            name for name, cmd in registry.COMMANDS.items()
            if getattr(cmd.fn, "__module__", None) == f"nullmesh.packs.{pack}"
        ]
        expected_names = [n for n, _, _ in entries]
        assert sorted(declared) == sorted(expected_names), f"{pack} mismatch: {declared} vs {expected_names}"
        for name, kind, takes in entries:
            cmd = registry.COMMANDS[name]
            assert cmd.kind == kind, f"{pack}.{name} kind={cmd.kind}, expected {kind}"
            assert cmd.takes == takes, f"{pack}.{name} takes={cmd.takes}, expected {takes}"
            assert hasattr(mod, name)
            total += 1
    assert total == 59


def test_clean_subprocess_lazy_load_no_cross_pack_imports():
    for pack, entries in EXPECTED_COMMANDS.items():
        cmd_name = entries[0][0]
        code = f"""
import json, sys
import nullmesh.registry as r
r.PACKS[{cmd_name!r}] = {pack!r}
before = sorted(m.rsplit(".", 1)[1] for m in sys.modules if m.startswith("nullmesh.packs."))
r.lookup({cmd_name!r})
after = sorted(m.rsplit(".", 1)[1] for m in sys.modules if m.startswith("nullmesh.packs."))
print(json.dumps([before, after]))
"""
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        before, after = json.loads(out.stdout)
        assert before == []
        assert after == [pack], f"{pack} imported extra packs: {after}"


# --- 2. Shaders pack (8 commands) ---

def test_shaders_pack_all_8_commands_and_pixel_diffs(lookdev_registry, tmp_path):
    base_pipe = 'rounded_box(1.1, 1.1, 1.1, 0.14, name="hero") | add_studio_light("three_point") | frame_camera("3/4_hero")'
    _, base_rgb = _render_rgb(base_pipe, tmp_path / "sh_base.png")

    cases = [
        ("glass", 'add_glass("hero", ior=1.52, transmission=0.9, opacity=0.35)'),
        ("sss_wax", 'add_subsurface("hero", preset="wax", strength=0.85)'),
        ("sss_jade", 'add_subsurface("hero", preset="jade", strength=0.85)'),
        ("aniso", 'add_anisotropic("hero", anisotropy=0.8, rotation_deg=35.0)'),
        ("hologram", 'add_hologram("hero", color=(0.1, 0.95, 1.0), scanline_freq=80.0)'),
        ("toon", 'add_toon_shader("hero", bands=3.0, color=(0.9, 0.35, 0.25))'),
        ("grime_high", 'add_grime("hero", amount=0.95, ao=1.0)'),
        ("grime_zero_ao", 'add_grime("hero", amount=0.95, ao=0.0)'),
        ("rust", 'add_rust("hero", amount=0.9)'),
    ]
    renders: dict[str, bytes] = {}
    for label, stage in cases:
        _, rgb = _render_rgb(f"{base_pipe} | {stage}", tmp_path / f"sh_{label}.png")
        renders[label] = rgb
        if label != "grime_zero_ao":
            assert _mean_abs_diff(base_rgb, rgb) > 0.5, f"{label} did not visually alter render"

    assert _mean_abs_diff(renders["sss_wax"], renders["sss_jade"]) > 2.0
    assert _mean_abs_diff(renders["grime_high"], renders["grime_zero_ao"]) > 1.0

    # edge_wear targets sharp creases (>22 deg dihedral), so test on a sharp box.
    sharp_base = 'box(1.1, 1.1, 1.1, name="hero") | add_studio_light("three_point") | frame_camera("3/4_hero")'
    _, sharp_rgb = _render_rgb(sharp_base, tmp_path / "sh_sharp_base.png")
    _, wear_rgb = _render_rgb(f'{sharp_base} | add_edge_wear("hero", amount=0.95)', tmp_path / "sh_edge_wear.png")
    assert _mean_abs_diff(sharp_rgb, wear_rgb) > 0.5, "edge_wear did not visually alter sharp box render"

    # Verify nested shape pipe syntax + preservation of role/additive/weathering.
    s = Session()
    _eval_ok(
        s,
        'group(box(1, 1, 1) | add_subsurface("jade") | add_edge_wear(amount=0.5), name="g") '
        '| add_glass("g.1", ior=1.45, opacity=0.4)',
    )
    mat = s.state.scene.get_mesh("g.1")["material"]
    assert mat["shader_mode"] == "glass"
    assert mat["edge_wear"] == pytest.approx(0.5)
    assert mat["ior"] == pytest.approx(1.45)

    # Verify hologram defaults to additive=False so WGSL scanlines run.
    sh = Session()
    _eval_ok(sh, 'box(1, 1, 1, name="h") | add_hologram("h", scanline_freq=120.0)')
    hmat = sh.state.scene.get_mesh("h")["material"]
    assert hmat["shader_mode"] == "hologram"
    assert hmat["additive"] is False
    assert hmat["shader_scale"] == pytest.approx(2.0)


# --- 3. Materials pack (10 commands) ---

def test_materials_pack_all_10_commands_and_pixel_diffs(lookdev_registry, tmp_path):
    base_pipe = 'rounded_box(1.1, 1.1, 1.1, 0.14, name="m") | add_studio_light("three_point") | frame_camera("3/4_hero")'
    _, base_rgb = _render_rgb(base_pipe, tmp_path / "mat_base.png")

    all_mats = [
        ("carbon_fiber", "mat_carbon_fiber()"),
        ("wood_grain", 'mat_wood_grain(preset="walnut")'),
        ("concrete", 'mat_concrete(preset="poured")'),
        ("marble", 'mat_marble(preset="carrara")'),
        ("brick_wall", 'mat_brick_wall(preset="red")'),
        ("iridescent", 'mat_iridescent(preset="oil_slick", thickness=2.6)'),
        ("chrome", 'mat_chrome(preset="mirror")'),
        ("fabric_weave", 'mat_fabric_weave(preset="velvet")'),
        ("wet_asphalt", "mat_wet_asphalt(wetness=0.85)"),
        ("circuit_board", 'mat_circuit_board(preset="green")'),
    ]
    for mode, stage in all_mats:
        s = Session()
        _eval_ok(s, f'rounded_box(1.1, 1.1, 1.1, 0.14, name="m") | {stage}')
        mat = s.state.scene.get_mesh("m")["material"]
        assert mat["shader_mode"] == mode
        _, rgb = _render_rgb(f"{base_pipe} | {stage}", tmp_path / f"mat_{mode}.png")
        assert _mean_abs_diff(base_rgb, rgb) > 0.5, f"{mode} produced no visible pixel diff"

    # Preset differentiation checks + nested pipe + role/weathering preservation.
    _, wood_oak = _render_rgb(f'{base_pipe} | mat_wood_grain(preset="oak")', tmp_path / "wood_oak.png")
    _, wood_char = _render_rgb(f'{base_pipe} | mat_wood_grain(preset="charred")', tmp_path / "wood_char.png")
    assert _mean_abs_diff(wood_oak, wood_char) > 3.0

    _, marble_w = _render_rgb(f'{base_pipe} | mat_marble(preset="carrara")', tmp_path / "marble_c.png")
    _, marble_b = _render_rgb(f'{base_pipe} | mat_marble(preset="nero")', tmp_path / "marble_n.png")
    assert _mean_abs_diff(marble_w, marble_b) > 3.0

    _, pcb_g = _render_rgb(f'{base_pipe} | mat_circuit_board(preset="green")', tmp_path / "pcb_g.png")
    _, pcb_r = _render_rgb(f'{base_pipe} | mat_circuit_board(preset="red")', tmp_path / "pcb_r.png")
    assert _mean_abs_diff(pcb_g, pcb_r) > 2.0

    s_nest = Session()
    _eval_ok(s_nest, 'group(box(1,1,1) | mat_fabric_weave("denim") | add_rust(amount=0.4), name="g")')
    s_nest.state.scene.set_role("g.1", "fx")
    _eval_ok(s_nest, 'mat_carbon_fiber("g.1")')
    m = s_nest.state.scene.get_mesh("g.1")["material"]
    assert m["shader_mode"] == "carbon_fiber"
    assert m["role"] == "Fx"
    assert m["rust"] == pytest.approx(0.4)


# --- 4. Lighting pack (9 commands) ---

def test_lighting_pack_all_9_commands_hdri_and_neon(lookdev_registry, tmp_path):
    base = 'box(1.0, 1.0, 1.0, name="hero") | add_ground(z=-0.5, color=(0.55, 0.55, 0.58)) | frame_camera("3/4_hero")'
    _, base_rgb = _render_rgb(base, tmp_path / "l_base.png")

    # add_sun_sky noon vs sunset
    _, noon = _render_rgb(f"{base} | add_sun_sky(time_of_day=12.0)", tmp_path / "l_noon.png")
    _, sunset = _render_rgb(f"{base} | add_sun_sky(time_of_day=17.5)", tmp_path / "l_sunset.png")
    assert _mean_abs_diff(base_rgb, noon) > 5.0
    assert _mean_abs_diff(noon, sunset) > 3.0

    # add_hdri with genuine synthetic RGBE .hdr file
    hdr_path = tmp_path / "studio.hdr"
    _write_synthetic_rgbe_hdr(hdr_path)
    _, hdri_rgb = _render_rgb(f'{base} | add_hdri("{hdr_path.as_posix()}", strength=1.5, rotation_deg=45.0)', tmp_path / "l_hdri.png")
    assert _mean_abs_diff(base_rgb, hdri_rgb) > 5.0

    # area (rect/disc) & spot lights
    _, area_r = _render_rgb(
        f'{base} | add_area_light(shape="rect", width=3.0, height=2.0, position=(2, -2, 3), intensity=12.0, clear_lights=True)',
        tmp_path / "l_area_rect.png",
    )
    _, area_d = _render_rgb(
        f'{base} | add_area_light(shape="disc", width=2.0, height=2.0, position=(2, -2, 3), intensity=12.0, clear_lights=True)',
        tmp_path / "l_area_disc.png",
    )
    assert _mean_abs_diff(base_rgb, area_r) > 2.0
    assert _mean_abs_diff(area_r, area_d) > 0.2

    _, spot = _render_rgb(
        f'{base} | add_spot_light(position=(2.0, -2.0, 2.5), cone_angle_deg=35.0, intensity=18.0, clear_lights=True)',
        tmp_path / "l_spot.png",
    )
    assert _mean_abs_diff(base_rgb, spot) > 2.0

    # gobo patterns differ
    _, gobo_none = _render_rgb(
        f'{base} | add_gobo_light(pattern="none", position=(1.5, -1.5, 2.8), intensity=18.0, clear_lights=True)',
        tmp_path / "l_gobo_none.png",
    )
    _, gobo_blinds = _render_rgb(
        f'{base} | add_gobo_light(pattern="blinds", scale=3.0, position=(1.5, -1.5, 2.8), intensity=18.0, clear_lights=True)',
        tmp_path / "l_gobo_blinds.png",
    )
    _, gobo_dots = _render_rgb(
        f'{base} | add_gobo_light(pattern="dots", scale=3.0, position=(1.5, -1.5, 2.8), intensity=18.0, clear_lights=True)',
        tmp_path / "l_gobo_dots.png",
    )
    assert _mean_abs_diff(gobo_none, gobo_blinds) > 1.0
    assert _mean_abs_diff(gobo_blinds, gobo_dots) > 0.5

    # caustics
    _, caust = _render_rgb(f"{base} | add_caustics(strength=6.0, scale=4.0)", tmp_path / "l_caust.png")
    assert _mean_abs_diff(base_rgb, caust) > 1.0

    # rim highlight
    _, rim = _render_rgb(
        f'{base} | add_rim_highlight("hero", intensity=16.0, color=(0.2, 0.7, 1.0), side="left")',
        tmp_path / "l_rim.png",
    )
    assert _mean_abs_diff(base_rgb, rim) > 0.5

    # exposure & white balance
    _, exp_lo = _render_rgb(f"{base} | set_exposure(0.4, white_balance_k=3000.0)", tmp_path / "l_exp_lo.png")
    _, exp_hi = _render_rgb(f"{base} | set_exposure(2.5, white_balance_k=10000.0)", tmp_path / "l_exp_hi.png")
    assert _mean_luma(exp_hi) > _mean_luma(exp_lo) + 25.0

    # neon sign (text & spline)
    neon_s = Session()
    _eval_ok(
        neon_s,
        'add_neon_sign(text="HI", height=0.8, color=(1.0, 0.1, 0.7), strength=12.0, name="sign") '
        '| add_neon_sign(points=[(-1, 0.5, 0), (0, 0.5, 0.6), (1, 0.5, 0.1)], color=(0.1, 0.9, 1.0), name="arc") '
        '| frame_camera("front")',
        assertions=["no_collisions=true"],
    )
    sign_parts = neon_s.state.scene.names("sign")
    assert len(sign_parts) > 5
    assert all(neon_s.state.scene.get_mesh(p)["material"]["role"] == "Fx" for p in sign_parts)
    neon_png = tmp_path / "neon.png"
    meta = _eval_ok(neon_s, f'render("{neon_png.as_posix()}", mode="realtime", res=120)')["outputs"][-1]
    assert not meta["is_blank"] and meta["alpha_coverage_pct"] > 0.5


# --- 5. FX pack (5 existing + 4 new = 9 commands) ---

def test_fx_pack_all_9_commands_surface_shell_and_render(lookdev_registry, tmp_path):
    s1 = Session()
    _eval_ok(
        s1,
        'box(1, 1, 1, name="core") '
        '| add_god_rays(count=3, seed=7) '
        '| add_dust_motes(count=12, seed=7) '
        '| add_rain_particles(count=12, seed=7) '
        '| add_laser_beam(start=(-1.5, 0, 0.2), end=(1.5, 0, 0.2), radius=0.03) '
        '| add_particle_shell("core", count=14, seed=7, mode="sphere") '
        '| add_particle_shell("core", count=16, offset=0.05, seed=9, mode="surface", name="surf_pts") '
        '| add_clouds(count=10, altitude=2.5, seed=7) '
        '| add_smoke_plume(origin=(0, 0, 0.5), height=2.2, puffs=10, seed=7) '
        '| add_fire(origin=(0, 0, 0.5), height=1.0, radius=0.28, layers=10, seed=7) '
        '| add_sparks(origin=(0, 0, 0.6), direction=(1, 0, 1), count=16, seed=7)',
        assertions=["no_collisions=true", "min_wall_mm=500"],
    )
    all_names = s1.state.scene.names("all")
    assert len(all_names) == 1 + 3 + 12 + 12 + 1 + 14 + 16 + 10 + 10 + 10 + 16
    for fx_prefix in ("clouds", "smoke_plume", "fire", "sparks", "surf_pts"):
        fnames = s1.state.scene.names(fx_prefix)
        assert all(s1.state.scene.get_mesh(p)["material"]["role"] == "Fx" for p in fnames)
    # Clouds and smoke are non-additive; fire and sparks are additive.
    assert s1.state.scene.get_mesh(s1.state.scene.names("clouds")[0])["material"]["additive"] is False
    assert s1.state.scene.get_mesh(s1.state.scene.names("smoke_plume")[0])["material"]["additive"] is False
    assert s1.state.scene.get_mesh(s1.state.scene.names("fire")[0])["material"]["additive"] is True
    assert s1.state.scene.get_mesh(s1.state.scene.names("sparks")[0])["material"]["additive"] is True

    # Surface particles sit close to the unit box surface (outside 0.5 face by ~offset).
    for pname in s1.state.scene.names("surf_pts"):
        lo, hi = s1.state.scene.bounds(pname)
        c = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
        max_abs = max(abs(x) for x in c)
        assert 0.50 <= max_abs <= 0.60, f"surface particle {pname} out of expected shell: {c}"

    # Verify new FX render non-blank via wgpu.
    out_png = tmp_path / "fx_new.png"
    meta = _eval_ok(s1, f'frame_camera("3/4_hero") | render("{out_png.as_posix()}", mode="realtime", res=120)')["outputs"][-1]
    assert not meta["is_blank"] and meta["alpha_coverage_pct"] > 5.0


# --- 6. Camera & Post-FX pack (8 commands) ---

def test_camera_post_pack_all_8_commands_and_pixel_diffs(lookdev_registry, tmp_path):
    base = (
        'box(1.0, 1.0, 1.0, name="near") | translate("near", x=-1.4, y=-1.6) | add_emission("near", (1.0, 0.7, 0.2), 5.0) '
        '| sphere(0.65, name="far") | translate("far", x=1.4, y=2.2) | apply_material("far", "ceramic_white") '
        '| add_studio_light("dramatic_rim") | frame_camera("3/4_hero")'
    )
    _, base_rgb = _render_rgb(base, tmp_path / "cp_base.png")

    # DOF: wide aperture f/0.7 vs stopped down f/32 with clear front-to-back depth separation
    dof_scene = (
        'box(1.0, 1.0, 1.0, name="near") | translate("near", x=-0.6, y=-2.2) | apply_material("near", "ceramic_white") '
        '| sphere(1.1, name="far") | translate("far", x=0.6, y=3.0) | apply_material("far", "brushed_metal") '
        '| add_studio_light("three_point") | frame_camera("front", position=(0.0, -4.8, 0.5), look_at=(0.0, 0.0, 0.0))'
    )
    _, dof_wide = _render_rgb(f'{dof_scene} | set_dof(focus_target="near", aperture_fstop=0.7)', tmp_path / "cp_dof_w.png", res=180)
    _, dof_sharp = _render_rgb(f'{dof_scene} | set_dof(focus_target="near", aperture_fstop=32.0)', tmp_path / "cp_dof_s.png", res=180)
    assert _mean_abs_diff(dof_wide, dof_sharp) > 0.3

    # Camera shake writes both camera ext and ctx.motion["camera_shake"]
    sh = Session()
    _eval_ok(sh, f'{base} | add_camera_shake(amplitude=0.25, frequency=8.0, seed=13)')
    assert "camera_shake" in sh.state.motion
    assert sh.state.motion["camera_shake"]["seed"] == 13
    shake_png = tmp_path / "cp_shake.png"
    _eval_ok(sh, f'render("{shake_png.as_posix()}", mode="realtime", res=120)')
    assert _mean_abs_diff(base_rgb, _to_rgb8(_read_png_info(shake_png))) > 1.0

    # Bloom off vs strong
    _, bl_off = _render_rgb(f"{base} | add_bloom(enabled=False)", tmp_path / "cp_bl0.png")
    _, bl_hi = _render_rgb(f"{base} | add_bloom(strength=2.5, threshold=0.6)", tmp_path / "cp_bl1.png")
    assert _mean_abs_diff(bl_off, bl_hi) > 1.0

    # Vignette, CA, film grain
    _, vig = _render_rgb(f"{base} | add_vignette(strength=0.9, radius=0.65)", tmp_path / "cp_vig.png")
    _, ca = _render_rgb(f"{base} | add_chromatic_aberration(strength=0.05)", tmp_path / "cp_ca.png")
    _, grain = _render_rgb(f"{base} | add_film_grain(strength=0.6)", tmp_path / "cp_grain.png")
    assert _mean_abs_diff(base_rgb, vig) > 2.0
    assert _mean_abs_diff(base_rgb, ca) > 0.5
    assert _luma_std(grain) > 0.0 and _mean_abs_diff(base_rgb, grain) > 1.5

    # All 6 non-none LUTs differ from none
    _, lut_none = _render_rgb(f'{base} | apply_lut("none")', tmp_path / "lut_none.png")
    for lut in ("noir", "matte", "teal_orange", "warm", "cool", "vintage"):
        _, rgb = _render_rgb(f'{base} | apply_lut("{lut}")', tmp_path / f"lut_{lut}.png")
        assert _mean_abs_diff(lut_none, rgb) > 1.5, f"LUT {lut} did not alter render"

    # All 5 backdrop modes; transparent outputs RGBA8 PNG with alpha==0 corners
    for bd in ("cyclorama", "gradient", "solid", "starfield"):
        p = tmp_path / f"bd_{bd}.png"
        _render_rgb(f'{base} | set_backdrop("{bd}")', p)
        if bd != "cyclorama":
            assert _mean_abs_diff(base_rgb, _to_rgb8(_read_png_info(p))) > 0.5

    p_trans = tmp_path / "bd_transparent.png"
    s_tr = Session()
    _eval_ok(s_tr, f'{base} | set_backdrop("transparent") | render("{p_trans.as_posix()}", mode="realtime", res=120)')
    w, h, bd_bits, ct, px = _read_png_info(p_trans)
    assert bd_bits == 8 and ct == 6, f"expected RGBA8 PNG, got depth={bd_bits} color_type={ct}"
    assert px[3] == 0, "expected transparent top-left background alpha=0"


# --- 7. Diagnostics pack (7 commands) ---

def test_diagnostics_pack_all_7_commands(lookdev_registry, tmp_path):
    s = Session()
    snap_path = tmp_path / "diag_snap.png"
    res = _eval_ok(
        s,
        'box(1.0, 2.0, 1.5, name="b") '
        f'| snapshot_4view("{snap_path.as_posix()}", res=128) '
        '| check_watertight("b") '
        '| assert_bounds("b", max_width=1.2, max_depth=2.2, max_height=1.6, min_size=0.5)',
    )
    snap_meta, wt_meta, ab_meta = res["outputs"]
    assert snap_meta["type"] == "snapshot"
    assert _read_png_info(snap_path)[:2] == (256, 256)
    assert wt_meta["watertight"] is True and wt_meta["open_edges_total"] == 0
    assert ab_meta["passed"] is True

    # Open mesh fails check_watertight.
    s_open = Session()
    s_open.state.scene.add_mesh(
        "sheet",
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 2]],
    )
    wt_open = _eval_ok(s_open, 'check_watertight("sheet")')["outputs"][0]
    assert wt_open["watertight"] is False and wt_open["open_edges_total"] == 3

    # assert_bounds fails with JSON diagnostics and rolls back prior mutation atomically.
    before_vol = s.state.stats()["volume"]
    bad = s.eval('scale("b", x=3.0) | assert_bounds("b", max_width=2.0)')
    assert not bad["ok"]
    err_payload = json.loads(bad["error"])
    assert err_payload["passed"] is False
    assert err_payload["violations"][0]["axis"] == "x"
    assert s.state.stats()["volume"] == pytest.approx(before_vol, rel=1e-6)

    # auto_uv_unwrap (box, planar, cylindrical)
    for method in ("box", "planar", "cylindrical"):
        uv_res = _eval_ok(s, f'auto_uv_unwrap("b", method="{method}", scale=2.0)')["outputs"][-1]
        assert uv_res["type"] == "auto_uv_unwrap"
        mesh = s.state.scene.get_mesh("b")
        assert len(mesh["uvs"]) == len(mesh["positions"])

    # bake_ao writes vertex_ao and vertex_colors when apply_to_color=True
    ao_res = _eval_ok(s, 'bake_ao("b", samples=16, strength=1.2, apply_to_color=True)')["outputs"][-1]
    assert ao_res["type"] == "bake_ao" and ao_res["baked_parts"] == 1
    bm = s.state.scene.get_mesh("b")
    assert len(bm["vertex_ao"]) == len(bm["positions"])
    assert len(bm["vertex_colors"]) == len(bm["positions"])

    # auto_lod creates tagged LOD parts on a high-poly sphere
    sl = Session()
    lod_res = _eval_ok(
        sl,
        'sphere(1.0, segments=24, name="orb") | auto_lod("orb", ratios=[1.0, 0.5, 0.2], out_prefix="orb_lod")',
    )["outputs"][-1]
    assert lod_res["type"] == "auto_lod"
    assert lod_res["created"] is True
    assert len(lod_res["levels"]) == 3
    f0 = lod_res["levels"][0]["faces"]
    f2 = lod_res["levels"][2]["faces"]
    assert f2 < f0
    assert any(sl.state.scene.get_part_meta(n)["tags"] for n in sl.state.scene.names("all") if n != "orb")

    # cull_frustum removes off-camera part, keeps hero part
    sc = Session()
    cull_res = _eval_ok(
        sc,
        'box(1, 1, 1, name="hero") | box(1, 1, 1, name="far") | translate("far", x=80.0, y=80.0) '
        '| frame_camera("front", target="hero") | cull_frustum("all", margin=0.0)',
    )["outputs"][-1]
    assert cull_res["type"] == "cull_frustum"
    assert "hero" in cull_res["kept"] and "far" in cull_res["culled"]
    assert sc.state.scene.names("all") == ["hero"]


# --- 8. Vision pack (6 existing + 2 new = 8 commands) ---

def test_vision_pack_all_8_commands_depth16_tangent_wireframe_variants_graph(lookdev_registry, tmp_path):
    s = Session()
    _eval_ok(
        s,
        'box(1.0, 1.0, 1.0, name="parent") | translate("parent", x=-0.8) | apply_material("parent", "brushed_metal") '
        '| sphere(0.55, name="child") | translate("child", x=1.0, y=0.6) | apply_material("child", "ceramic_white") '
        '| frame_camera("3/4_hero")',
    )
    s.state.scene.set_part_meta("child", parent="parent", pivot=[1.0, 0.6, 0.0], tags=["hero", "round"])
    s.state.scene.instance_clone("child", "child_inst", offset=[0.0, -1.6, 0.0])
    s.state.scene.set_extra_json(json.dumps({"rig": {"bones": []}, "notes": "test"}))

    d8 = tmp_path / "d8.png"
    d16 = tmp_path / "d16.png"
    nc = tmp_path / "nc.png"
    nw = tmp_path / "nw.png"
    nt = tmp_path / "nt.png"
    idm = tmp_path / "id.png"
    clay = tmp_path / "clay.png"
    wf_on = tmp_path / "wf_on.png"
    wf_off = tmp_path / "wf_off.png"
    sheet_var = tmp_path / "sheet_var.png"
    diff = tmp_path / "diff.png"

    res = _eval_ok(
        s,
        f'render_depth_map("{d8.as_posix()}", res=120, bit_depth=8) '
        f'| render_depth_map("{d16.as_posix()}", res=120, bit_depth=16) '
        f'| render_normal_map("{nc.as_posix()}", res=120, space="camera") '
        f'| render_normal_map("{nw.as_posix()}", res=120, space="world") '
        f'| render_normal_map("{nt.as_posix()}", res=120, space="tangent") '
        f'| render_id_mask("{idm.as_posix()}", res=120) '
        f'| render_clay_pass("{clay.as_posix()}", res=120) '
        f'| render_wireframe_pass("{wf_on.as_posix()}", res=120, shaded=True, line_width=1.5) '
        f'| render_wireframe_pass("{wf_off.as_posix()}", res=120, shaded=False, line_color=(1.0, 0.2, 0.6)) '
        f'| render_contact_sheet("{sheet_var.as_posix()}", cols=2, rows=2, res=96, variants=['
        '  {"camera": "front", "label": "front"}, '
        '  {"camera": "top", "label": "top"}, '
        '  {"lut": "noir", "label": "noir"}, '
        '  {"backdrop": "starfield", "exposure": 1.6, "label": "space"}'
        ']) '
        f'| compare_render("{wf_on.as_posix()}", "{wf_off.as_posix()}", diff_out="{diff.as_posix()}") '
        '| dump_scene_graph()',
    )
    outs = res["outputs"]
    assert outs[0]["bit_depth"] == 8
    assert outs[1]["bit_depth"] == 16

    # 16-bit grayscale PNG verification (IHDR bit_depth=16, color_type=0, > 256 levels).
    w16, h16, bd16, ct16, px16 = _read_png_info(d16)
    assert bd16 == 16 and ct16 == 0, f"expected L16 PNG, got bit_depth={bd16}, color_type={ct16}"
    samples_16 = struct.unpack(f">{w16 * h16}H", px16)
    assert len(set(samples_16)) > 256, "16-bit depth map should have >256 distinct levels"

    # camera vs world vs tangent normal maps all differ.
    n_cam = _to_rgb8(_read_png_info(nc))
    n_wld = _to_rgb8(_read_png_info(nw))
    n_tan = _to_rgb8(_read_png_info(nt))
    assert _mean_abs_diff(n_cam, n_wld) > 1.0
    assert _mean_abs_diff(n_cam, n_tan) > 0.5
    assert _mean_abs_diff(n_wld, n_tan) > 0.5

    # wireframe shaded vs unshaded differ & are non-blank.
    assert _mean_abs_diff(_to_rgb8(_read_png_info(wf_on)), _to_rgb8(_read_png_info(wf_off))) > 2.0
    assert outs[-2]["rmse"] > 0.0 and diff.is_file()

    # multi-variant contact sheet dimensions and tile variance.
    sw, sh, _, _, _ = _read_png_info(sheet_var)
    assert (sw, sh) == (192, 192)
    sheet_meta = outs[9]
    assert sheet_meta["variants"] == ["front", "top", "noir", "space"]
    assert not sheet_meta["is_blank"]

    # dump_scene_graph hierarchy, pivot, tags, instance_of, material, lookdev, extra_keys.
    graph = outs[-1]
    assert graph["type"] == "scene_graph"
    assert graph["part_count"] == 3
    assert graph["roots"] == ["parent"]
    assert graph["parts"]["parent"]["children"] == ["child", "child_inst"]
    assert graph["parts"]["child"]["tags"] == ["hero", "round"]
    assert graph["parts"]["child"]["pivot"] == [1.0, 0.6, 0.0]
    assert graph["parts"]["child_inst"]["instance_of"] == "child"
    assert graph["parts"]["parent"]["material"]["preset"] == "brushed_metal"
    assert graph["lookdev"]["camera"]["preset"] == "3/4_hero"
    assert graph["extra_keys"] == ["notes", "rig"]


# --- 9. Strict input validation & error rollback ---

@pytest.mark.parametrize("bad_stage", [
    'add_glass("b", ior=True)',
    'add_glass("b", ior=0.5)',
    'add_subsurface("b", preset="lava")',
    'add_anisotropic("b", anisotropy=2.0)',
    'add_hologram("b", additive="yes")',
    'add_toon_shader("b", bands=1)',
    'add_edge_wear("b", amount=1.5)',
    'add_grime("b", ao=2.0)',
    'add_rust("b", amount=-0.1)',
    'mat_carbon_fiber("b", scale=0)',
    'mat_wood_grain("b", preset="bamboo")',
    'mat_concrete("b", roughness=True)',
    'mat_marble("b", preset="granite")',
    'mat_brick_wall("b", preset="glass")',
    'mat_iridescent("b", thickness=-1.0)',
    'mat_chrome("b", preset="tin")',
    'mat_fabric_weave("b", preset="silk")',
    'mat_wet_asphalt("b", wetness=1.2)',
    'mat_circuit_board("b", preset="yellow")',
    'add_sun_sky(time_of_day=25.0)',
    'add_sun_sky(turbidity=0.5)',
    'add_hdri("/nonexistent/path/missing.hdr")',
    'add_area_light(shape="hex")',
    'add_spot_light(cone_angle_deg=200)',
    'add_neon_sign(text="")',
    'add_neon_sign(points=[[0, 0, 0], [0, 0, 0]])',
    'add_gobo_light(pattern="stripes")',
    'add_caustics(strength=-1.0)',
    'add_rim_highlight("b", side="bottom")',
    'set_exposure(exposure=0.0)',
    'set_exposure(white_balance_k=100)',
    'add_clouds(count=True)',
    'add_smoke_plume(puffs=1)',
    'add_fire(layers=1)',
    'add_sparks(direction=(0, 0, 0))',
    'add_particle_shell("b", mode="cube")',
    'set_dof(aperture_fstop=0.1)',
    'set_dof(focus_target="missing")',
    'add_camera_shake(amplitude=-0.1)',
    'add_bloom(enabled="true")',
    'add_vignette(strength=2.0)',
    'add_chromatic_aberration(strength=0.5)',
    'add_film_grain(strength=-0.2)',
    'apply_lut("cyberpunk")',
    'set_backdrop("ocean")',
    'check_watertight("missing")',
    'assert_bounds("b", max_width=True)',
    'auto_uv_unwrap("b", method="spherical")',
    'bake_ao("b", samples=True)',
    'auto_lod("b", ratios=[])',
    'auto_lod("b", ratios=[1.5])',
    'render_depth_map("bad.png", bit_depth=12)',
    'render_depth_map("bad.png", near=5.0, far=2.0)',
    'render_normal_map("bad.png", space="uv")',
    'render_wireframe_pass("bad.png", line_width=0.0)',
    'render_contact_sheet("bad.png", variants=[{"unknown_key": 1}])',
])
def test_invalid_inputs_rejected_cleanly(lookdev_registry, bad_stage):
    s = Session()
    _eval_ok(s, 'box(1, 1, 1, name="b")')
    before_steps = s.eval("history()")["outputs"][0]["steps"]
    res = s.eval(bad_stage)
    assert not res["ok"], f"expected error for {bad_stage}, got {res}"
    assert s.eval("history()")["outputs"][0]["steps"] == before_steps
