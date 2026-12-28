import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from nullmesh import Session
from nullmesh.motion import catmull_rom, ease, evaluate_frame_scene
from test_m2b import decode_png, mean_luma

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_env(home: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["NULLMESH_HOME"] = str(home)
    return env


def run_cli(*args: str, cwd: Path, env: dict[str, str], timeout: int = 60) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, "-m", "nullmesh.cli", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert proc.stdout.strip(), f"empty stdout; stderr={proc.stderr!r}"
    return proc.returncode, json.loads(proc.stdout)


def ffprobe_video(path: Path) -> dict:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,nb_read_frames,nb_frames,duration",
            "-show_entries",
            "format=duration,format_name",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"ffprobe failed: {proc.stderr}"
    return json.loads(proc.stdout)


def wait_for_job(job_id: str, cwd: Path, env: dict[str, str], timeout: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        rc, status = run_cli("--job-status", job_id, cwd=cwd, env=env)
        assert rc == 0, status
        last = status
        if status["status"] in ("done", "failed"):
            return status
        time.sleep(0.15)
    raise AssertionError(f"job {job_id} timed out; last status={last}")


def mean_abs_diff(img_a: tuple[int, int, int, bytes], img_b: tuple[int, int, int, bytes]) -> float:
    assert img_a[:3] == img_b[:3]
    pa, pb = img_a[3], img_b[3]
    return sum(abs(a - b) for a, b in zip(pa, pb)) / len(pa)


def parse_mcp_result(result) -> dict:
    assert not result.is_error, f"MCP tool error: {result}"
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


# ---------------------------------------------------------------------------
# 1. Lazy Import Discipline
# ---------------------------------------------------------------------------

def test_cli_boot_never_imports_mitsuba_drjit_or_packs(tmp_path):
    code = (
        "import json, sys; "
        "from nullmesh.cli import main; "
        "rc = main(['box(1,1,1)']); "
        "bad = sorted(m for m in sys.modules if "
        "m == 'mitsuba' or m.startswith('mitsuba.') or "
        "m == 'drjit' or m.startswith('drjit.') or "
        "m.startswith('nullmesh.packs.')); "
        "print('BAD=' + json.dumps(bad)); "
        "raise SystemExit(rc)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=make_env(tmp_path / "home"),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    bad_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("BAD=")][-1]
    assert json.loads(bad_line[4:]) == [], f"unexpected eager imports: {bad_line}"


# ---------------------------------------------------------------------------
# 2. Tier-3 Mitsuba 3 Pathtracer & 3-Mode Unification
# ---------------------------------------------------------------------------

def test_pathtrace_obsidian_rim_fog_glass_emission_ground(tmp_path):
    base_pipe = (
        'box(1.4, 1.0, 1.2, name="body") '
        '| apply_material("body", "matte_obsidian") '
        '| sphere(0.45, name="orb") | translate("orb", x=1.25, y=-0.2, z=0.0) '
        '| apply_material("orb", "glass") '
        '| box(0.35, 0.35, 0.35, name="lamp") | translate("lamp", x=-1.15, y=0.0, z=0.35) '
        '| add_ground() '
        '| add_studio_light("dramatic_rim") '
        '| frame_camera("3/4_hero")'
    )
    out_plain = tmp_path / "plain.png"
    out_fog = tmp_path / "fog.png"
    out_emit = tmp_path / "emit.png"

    s = Session()
    r_plain = s.eval(base_pipe + f' | render("{out_plain}", mode="pathtrace", res=180, samples=16)')
    assert r_plain["ok"], r_plain
    meta = r_plain["outputs"][0]
    assert meta["type"] == "render"
    assert meta["mode"] == "pathtrace"
    assert meta["backend"] == "mitsuba"
    assert meta["adapter"] == "scalar_rgb"
    assert meta["samples"] == 16
    assert (meta["width"], meta["height"]) == (320, 180)
    assert meta["is_blank"] is False
    assert 0.0 < meta["alpha_coverage_pct"] < 100.0
    img_plain = decode_png(out_plain)
    assert img_plain[:2] == (320, 180)
    assert mean_luma(img_plain) > 2.0

    # Volumetric fog changes pixels and MUST NOT turn image black.
    r_fog = s.eval(
        f'add_volumetric_fog(density=0.08, color=(0.65, 0.78, 0.95), anisotropy=0.35) '
        f'| render("{out_fog}", mode="pathtrace", res=180, samples=16)'
    )
    assert r_fog["ok"], r_fog
    img_fog = decode_png(out_fog)
    fog_luma = mean_luma(img_fog)
    fog_diff = mean_abs_diff(img_plain, img_fog)
    print(f"pathtrace plain_luma={mean_luma(img_plain):.2f} fog_luma={fog_luma:.2f} fog_diff={fog_diff:.2f}")
    assert fog_luma > 3.0, f"fogged image looks black: luma={fog_luma}"
    assert fog_diff > 1.5, f"fog did not visibly alter pixels: diff={fog_diff}"

    # Emission changes pixels on top of plain scene.
    s_em = Session()
    r_em = s_em.eval(
        base_pipe
        + f' | add_emission("lamp", color=(1.0, 0.45, 0.1), strength=12.0)'
        + f' | render("{out_emit}", mode="pathtrace", res=180, samples=16)'
    )
    assert r_em["ok"], r_em
    img_em = decode_png(out_emit)
    em_diff = mean_abs_diff(img_plain, img_em)
    print(f"pathtrace emission_diff={em_diff:.2f}")
    assert em_diff > 1.0, f"emission did not alter pixels: diff={em_diff}"


def test_pathtrace_glass_vs_obsidian_and_empty_scene(tmp_path):
    empty_png = tmp_path / "empty.png"
    r_empty = Session().eval(f'render("{empty_png}", mode="pathtrace", res=180, samples=4)')
    assert r_empty["ok"], r_empty
    m_empty = r_empty["outputs"][0]
    assert m_empty["is_blank"] is True
    assert m_empty["alpha_coverage_pct"] == 0.0
    assert decode_png(empty_png)[:2] == (320, 180)

    p_glass = tmp_path / "glass.png"
    p_obs = tmp_path / "obs.png"
    r_g = Session().eval(
        f'sphere(0.8, name="s") | apply_material("s", "glass") '
        f'| add_ground() | add_studio_light("soft_studio") '
        f'| render("{p_glass}", mode="pathtrace", res=180, samples=8)'
    )
    r_o = Session().eval(
        f'sphere(0.8, name="s") | apply_material("s", "matte_obsidian") '
        f'| add_ground() | add_studio_light("soft_studio") '
        f'| render("{p_obs}", mode="pathtrace", res=180, samples=8)'
    )
    assert r_g["ok"] and r_o["ok"]
    assert not r_g["outputs"][0]["is_blank"]
    assert 0.0 < r_g["outputs"][0]["alpha_coverage_pct"] < 100.0
    img_g = decode_png(p_glass)
    img_o = decode_png(p_obs)
    diff = mean_abs_diff(img_g, img_o)
    w, h, ch, px_g = img_g
    _, _, _, px_o = img_o
    crop_sum = 0.0
    crop_cnt = 0
    for y in range(h // 4, 3 * h // 4):
        for x in range(w // 3, 2 * w // 3):
            i = (y * w + x) * ch
            crop_sum += abs(px_g[i] - px_o[i]) + abs(px_g[i + 1] - px_o[i + 1]) + abs(px_g[i + 2] - px_o[i + 2])
            crop_cnt += 3
    crop_diff = crop_sum / crop_cnt
    print(f"glass vs obsidian full_diff={diff:.2f} center_diff={crop_diff:.2f}")
    assert diff > 2.5, f"glass and obsidian look too similar overall: diff={diff}"
    assert crop_diff > 10.0, f"glass and obsidian look too similar on sphere: crop_diff={crop_diff}"


def test_all_three_render_modes_and_orientation_parity(tmp_path):
    asym = (
        'box(0.8, 0.8, 0.8, name="left") | translate("left", x=-1.6) '
        '| apply_material("left", "plastic", color=(0.9, 0.05, 0.05)) '
        '| box(0.8, 0.8, 0.8, name="right") | translate("right", x=1.6) '
        '| apply_material("right", "plastic", color=(0.05, 0.9, 0.05)) '
        '| box(0.6, 0.6, 0.6, name="top") | translate("top", z=1.1) '
        '| apply_material("top", "plastic", color=(0.05, 0.15, 0.95)) '
        '| frame_camera("front") | add_studio_light("soft_studio")'
    )
    s = Session()
    p_snap = tmp_path / "snap.png"
    p_rt = tmp_path / "rt.png"
    p_pt = tmp_path / "pt.png"
    r = s.eval(
        f'{asym} '
        f'| render("{p_snap}", mode="snapshot", res=128) '
        f'| render("{p_rt}", mode="realtime", res=180) '
        f'| render("{p_pt}", mode="pathtrace", res=180, samples=8)'
    )
    assert r["ok"], r
    modes = [o["mode"] for o in r["outputs"]]
    assert modes == ["snapshot", "realtime", "pathtrace"]
    assert all(not o["is_blank"] for o in r["outputs"])
    assert decode_png(p_snap)[:2] == (256, 256)
    rt_img = decode_png(p_rt)
    pt_img = decode_png(p_pt)
    assert rt_img[:2] == (320, 180)
    assert pt_img[:2] == (320, 180)

    def dominant_channel(img, box):
        w, h, ch, px = img
        x0, y0, x1, y1 = box
        sums = [0.0, 0.0, 0.0]
        for y in range(y0, y1):
            for x in range(x0, x1):
                i = (y * w + x) * ch
                sums[0] += px[i]
                sums[1] += px[i + 1]
                sums[2] += px[i + 2]
        return sums.index(max(sums))

    # Left (-X) = Red(0), Right (+X) = Green(1), Top (+Z) = Blue(2) in BOTH backends.
    for label, img in [("realtime", rt_img), ("pathtrace", pt_img)]:
        assert dominant_channel(img, (20, 75, 110, 125)) == 0, f"{label} left box not red"
        assert dominant_channel(img, (210, 75, 300, 125)) == 1, f"{label} right box not green"
        assert dominant_channel(img, (130, 10, 190, 65)) == 2, f"{label} top box not blue"


# ---------------------------------------------------------------------------
# 3. Motion Math & Pure Frame Evaluation
# ---------------------------------------------------------------------------

def test_easing_curves_catmull_rom_and_undoable_motion_commands(tmp_path):
    assert ease(0.25, "linear") == pytest.approx(0.25)
    assert ease(0.25, "ease_in_out") == pytest.approx(0.125)
    assert ease(0.25, "ease_in_out") != ease(0.25, "linear")
    assert ease(0.0, "bounce") == pytest.approx(0.0)
    assert ease(1.0, "bounce") == pytest.approx(1.0)
    assert ease(0.5, "cubic_in_out") == pytest.approx(0.5)

    pts = [[0.0, -4.0, 1.0], [3.0, -2.0, 2.0], [4.0, 2.0, 1.5], [0.0, 4.0, 0.5]]
    assert catmull_rom(pts, 0.0) == pytest.approx(pts[0])
    assert catmull_rom(pts, 1.0) == pytest.approx(pts[-1])
    mid = catmull_rom(pts, 0.5)
    assert mid[0] > 2.5

    # Motion commands are undoable lookdev steps and rejected inside nested shapes.
    s = Session()
    bad = s.eval('group(box(1, 1, 1) | set_easing("linear"), name="g")')
    assert not bad["ok"]

    r = s.eval(
        'box(1, 1, 1, name="base") | box(0.6, 0.6, 0.6, name="cap") | translate("cap", z=0.8) '
        '| set_easing("cubic_in_out") '
        '| orbit_camera(elevation_deg=22, start_deg=10, end_deg=190, frames=12) '
        '| assemble_parts("cap", axis="z", distance=2.0, start_t=0.0, end_t=0.8) '
        '| animate_spin("base", axis="z", degrees=180, start_t=0.0, end_t=1.0)'
    )
    assert r["ok"], r
    steps_before = len(s.state.steps)
    assert s.eval("undo(1)")["ok"]
    assert len(s.state.steps) == steps_before - 1
    assert len(s.state.motion["part_tracks"]) == 1

    # Pure evaluation never mutates base state.scene.
    rest_bounds = s.state.scene.bounds("cap")
    f0 = evaluate_frame_scene(s.state, 0.0)
    f_mid = evaluate_frame_scene(s.state, 0.4)
    f_end = evaluate_frame_scene(s.state, 1.0)
    assert s.state.scene.bounds("cap") == rest_bounds
    assert f0.scene.bounds("cap")[0][2] == pytest.approx(rest_bounds[0][2] + 2.0, abs=1e-6)
    assert f_end.scene.bounds("cap")[0][2] == pytest.approx(rest_bounds[0][2], abs=1e-6)
    assert f_mid.scene.bounds("cap")[0][2] > rest_bounds[0][2]

    # Visual pixel change across frames for assemble_parts + animate_spin (static camera).
    s_stat = Session()
    assert s_stat.eval(
        'box(1, 0.4, 0.4, name="bar") | apply_material("bar", "plastic", color=(0.9, 0.3, 0.1)) '
        '| flythrough_path([[0, -4, 1.5], [0, -4, 1.5]], look_at=[0, 0, 0]) '
        '| assemble_parts("bar", axis="z", distance=1.5, start_t=0.0, end_t=0.8) '
        '| animate_spin("bar", axis="z", degrees=90, start_t=0.0, end_t=1.0)'
    )["ok"]
    rgb0, _ = evaluate_frame_scene(s_stat.state, 0.0).scene.render_realtime_rgb24(160, 90, "{}")
    rgb_mid, _ = evaluate_frame_scene(s_stat.state, 0.5).scene.render_realtime_rgb24(160, 90, "{}")
    diff_px = sum(abs(a - b) for a, b in zip(rgb0, rgb_mid)) / len(rgb0)
    assert diff_px > 5.0, f"motion did not move pixels across frames: diff={diff_px}"


# ---------------------------------------------------------------------------
# 4. --detach Async Job Queue, 36-Frame MP4, WebM, Pathtrace Video & Isolation
# ---------------------------------------------------------------------------

def test_detach_36_frame_realtime_mp4_and_frozen_scene_isolation(tmp_path):
    env = make_env(tmp_path / "home")
    out_dir = tmp_path / "renders"
    out_dir.mkdir()
    out_mp4 = out_dir / "hero_turntable.mp4"

    rc, r_build = run_cli(
        "--scene",
        "hero",
        (
            'box(1.4, 1.0, 0.8, name="chassis") '
            '| apply_material("chassis", "matte_obsidian") '
            '| add_ground() | add_studio_light("dramatic_rim") '
            '| add_volumetric_fog(density=0.04) | frame_camera("3/4_hero")'
        ),
        cwd=tmp_path,
        env=env,
    )
    assert rc == 0 and r_build["ok"], r_build

    t0 = time.monotonic()
    rc, sub = run_cli(
        "--scene",
        "hero",
        "--detach",
        f'render_turntable("{out_mp4}", frames=36, fps=24, mode="realtime", res=360)',
        cwd=tmp_path,
        env=env,
    )
    submit_ms = (time.monotonic() - t0) * 1000.0
    assert rc == 0 and sub["ok"], sub
    assert sub["status"] == "queued"
    job_id = sub["job_id"]
    print(f"detach submit_ms={submit_ms:.1f} job_id={job_id}")

    # Mutate `--scene hero` immediately after detach to verify frozen-step isolation.
    rc, r_mut = run_cli(
        "--scene",
        "hero",
        'reset() | sphere(5.0, name="replacement")',
        cwd=tmp_path,
        env=env,
    )
    assert rc == 0 and r_mut["ok"], r_mut

    status = wait_for_job(job_id, cwd=tmp_path, env=env, timeout=120.0)
    assert status["status"] == "done", status
    assert status["progress"]["frame"] == 36
    assert status["progress"]["total"] == 36
    assert status["progress"]["pct"] == 100.0

    vid_meta = status["result"]["outputs"][0]
    assert vid_meta["type"] == "video"
    assert vid_meta["format"] == "mp4"
    assert vid_meta["encoder"] == "libx264"
    assert vid_meta["frames"] == 36
    assert vid_meta["fps"] == 24
    assert vid_meta["frames_blank"] == 0
    assert vid_meta["mean_coverage_pct"] > 1.0
    assert (vid_meta["width"], vid_meta["height"]) == (640, 360)
    print(f"36-frame realtime mp4 ms={vid_meta['ms']} cov={vid_meta['mean_coverage_pct']}%")

    # Verify original mutated scene was NOT clobbered by the detached job.
    assert status["result"]["scene"]["parts"] == ["chassis"]
    rc, r_check = run_cli("--scene", "hero", "history()", cwd=tmp_path, env=env)
    assert rc == 0 and any("replacement" in st for st in r_check["outputs"][0]["steps"])

    # Verify DSL job_status() returns the same done payload.
    rc, r_dsl = run_cli(f'job_status("{job_id}")', cwd=tmp_path, env=env)
    assert rc == 0 and r_dsl["outputs"][0]["status"] == "done"

    # Zero temp PNG files written in output dir.
    assert list(out_dir.glob("*.png")) == []

    # Verify video stream with ffprobe.
    probe = ffprobe_video(out_mp4)
    st = probe["streams"][0]
    print(f"ffprobe mp4: {json.dumps(probe)}")
    assert st["codec_name"] == "h264"
    assert st["pix_fmt"] == "yuv420p"
    assert (st["width"], st["height"]) == (640, 360)
    assert int(st.get("nb_read_frames") or st["nb_frames"]) == 36
    dur = float(probe["format"]["duration"])
    assert 1.3 <= dur <= 1.7, dur


def test_turntable_webm_even_dims_and_detached_pathtrace_mp4(tmp_path):
    env = make_env(tmp_path / "home")
    out_webm = tmp_path / "clip.webm"
    out_pt_mp4 = tmp_path / "pt_clip.mp4"

    # WebM with odd explicit dims (161x91 -> rounded up to 162x92 for yuv420p).
    s = Session()
    r_webm = s.eval(
        'box(1, 1, 1, name="b") | apply_material("b", "brushed_metal") '
        '| add_studio_light("three_point") '
        f'| render_turntable("{out_webm}", frames=6, fps=12, mode="realtime", width=161, height=91)'
    )
    assert r_webm["ok"], r_webm
    meta_w = r_webm["outputs"][0]
    assert meta_w["format"] == "webm"
    assert meta_w["encoder"] == "libvpx-vp9"
    assert (meta_w["width"], meta_w["height"]) == (162, 92)
    probe_w = ffprobe_video(out_webm)
    sw = probe_w["streams"][0]
    print(f"ffprobe webm: {json.dumps(probe_w)}")
    assert sw["codec_name"] == "vp9"
    assert sw["pix_fmt"] == "yuv420p"
    assert (sw["width"], sw["height"]) == (162, 92)
    assert int(sw.get("nb_read_frames") or sw["nb_frames"]) == 6

    # Detached 6-frame pathtrace turntable (160x90, samples=4).
    rc, sub_pt = run_cli(
        "--detach",
        (
            'box(1, 1, 1, name="p") | apply_material("p", "ceramic_white") '
            '| add_studio_light("soft_studio") '
            f'| render_turntable("{out_pt_mp4}", frames=6, fps=12, mode="pathtrace", width=160, height=90, samples=4)'
        ),
        cwd=tmp_path,
        env=env,
    )
    assert rc == 0 and sub_pt["ok"], sub_pt
    st_pt = wait_for_job(sub_pt["job_id"], cwd=tmp_path, env=env, timeout=120.0)
    assert st_pt["status"] == "done", st_pt
    meta_pt = st_pt["result"]["outputs"][0]
    assert meta_pt["mode"] == "pathtrace"
    assert meta_pt["frames_blank"] == 0
    probe_pt = ffprobe_video(out_pt_mp4)
    spt = probe_pt["streams"][0]
    print(f"ffprobe pathtrace mp4: {json.dumps(probe_pt)}")
    assert spt["codec_name"] == "h264"
    assert spt["pix_fmt"] == "yuv420p"
    assert (spt["width"], spt["height"]) == (160, 90)
    assert int(spt.get("nb_read_frames") or spt["nb_frames"]) == 6


def test_job_stale_pid_detection_invalid_id_and_fail_fast_detach(tmp_path):
    home = tmp_path / "home"
    env = make_env(home)

    # Invalid IDs / path traversal rejected.
    for bad_id in ["../secret", "a/b", "", "x" * 65, "bad id"]:
        rc, res = run_cli("--job-status", bad_id, cwd=tmp_path, env=env)
        assert rc == 1 and not res["ok"], (bad_id, res)
    rc, res = run_cli("--job-status", "nonexistent123", cwd=tmp_path, env=env)
    assert rc == 1 and not res["ok"]

    # Syntax typo in --detach fails fast synchronously without creating a job dir.
    rc, res = run_cli("--detach", "bx(1, 1, 1)", cwd=tmp_path, env=env)
    assert rc == 1 and not res["ok"]
    jobs_dir = home / "jobs"
    assert not jobs_dir.exists() or list(jobs_dir.iterdir()) == []

    # Stale PID detection: spawn a short process so we get a guaranteed-dead PID.
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=10)
    dead_pid = proc.pid

    fake_dir = jobs_dir / "deadjob01"
    fake_dir.mkdir(parents=True)
    (fake_dir / "worker.log").write_text("boom: simulated crash\n", encoding="utf-8")
    (fake_dir / "status.json").write_text(
        json.dumps(
            {
                "ok": True,
                "job_id": "deadjob01",
                "status": "running",
                "progress": {"frame": 3, "total": 10, "pct": 30.0},
                "pid": dead_pid,
                "created_at": "2026-12-28T00:00:00Z",
                "started_at": "2026-12-28T00:00:01Z",
                "finished_at": None,
                "result": None,
                "error": None,
            }
        ),
        encoding="utf-8",
    )
    rc, st = run_cli("--job-status", "deadjob01", cwd=tmp_path, env=env)
    assert rc == 0
    assert st["status"] == "failed"
    assert "simulated crash" in st["error"]
    persisted = json.loads((fake_dir / "status.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "failed"


# ---------------------------------------------------------------------------
# 5. FastMCP Exact 6 Tools, Schema Budget & Detached Polling
# ---------------------------------------------------------------------------

def test_mcp_detach_keeps_exact_six_tools_under_1000_tokens(tmp_path):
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
        f"M4 MCP schema tokens: raw_char/4={raw_char_tok:.1f}, "
        f"stripped_char/4={stripped_char_tok:.1f}, raw_words*1.35={raw_word_tok:.1f}"
    )
    assert raw_char_tok < 1000
    assert stripped_char_tok < 1000
    assert raw_word_tok < 1000

    # Real stdio client detached eval + job_status polling.
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env = make_env(tmp_path / "home")
    server_bin = str(REPO_ROOT / ".venv" / "bin" / "nullmesh-mcp")
    out_mp4 = tmp_path / "mcp_spin.mp4"

    async def run_mcp_detach():
        params = StdioServerParameters(command=server_bin, args=[], env=env)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                sub = parse_mcp_result(
                    await session.call_tool(
                        "eval",
                        {
                            "pipeline": (
                                'box(1, 1, 1, name="m") '
                                f'| render_turntable("{out_mp4}", frames=6, fps=12, mode="realtime", width=160, height=90)'
                            ),
                            "detach": True,
                        },
                    )
                )
                assert sub["ok"] and sub["status"] == "queued", sub
                job_id = sub["job_id"]
                deadline = time.monotonic() + 60.0
                while time.monotonic() < deadline:
                    polled = parse_mcp_result(
                        await session.call_tool("eval", {"pipeline": f'job_status("{job_id}")'})
                    )
                    assert polled["ok"], polled
                    st = polled["outputs"][0]
                    if st["status"] in ("done", "failed"):
                        assert st["status"] == "done", st
                        return
                    await asyncio.sleep(0.15)
                raise AssertionError(f"MCP detached job {job_id} timed out")

    asyncio.run(run_mcp_detach())
    probe = ffprobe_video(out_mp4)
    assert probe["streams"][0]["codec_name"] == "h264"
    assert int(probe["streams"][0].get("nb_read_frames") or probe["streams"][0]["nb_frames"]) == 6
