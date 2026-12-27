import json
import math
import struct
import subprocess
import sys

import pytest

from nullmesh import Session


def cli(pipeline, cwd, *options):
    proc = subprocess.run(
        [sys.executable, "-m", "nullmesh.cli", *options, pipeline],
        cwd=cwd, capture_output=True, text=True, timeout=60,
    )
    return proc.returncode, json.loads(proc.stdout)


def glb_json(path):
    data = path.read_bytes()
    assert struct.unpack("<4sII", data[:12]) == (b"glTF", 2, len(data))
    length = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + length])


def test_end_to_end(tmp_path):
    code, out = cli(
        'box(2, 2, 1, name="base") | cylinder(0.4, 1.5, name="peg") '
        '| translate("peg", z=1.25) | snapshot("check.png") | export("model.glb")',
        tmp_path,
    )
    assert code == 0 and out["ok"]
    scene = out["scene"]
    assert scene["watertight"] and scene["units"] == "m"
    assert scene["face_count"] == 12 + 4 * 64
    assert scene["bbox"]["size"] == [2.0, 2.0, 2.5]
    cylinder_volume = 0.5 * 64 * 0.4**2 * math.sin(math.tau / 64) * 1.5
    assert scene["volume"] == pytest.approx(4 + cylinder_volume, abs=1e-5)

    snap = out["outputs"][0]
    assert not snap["is_blank"] and snap["alpha_coverage_pct"] > 5
    png = (tmp_path / "check.png").read_bytes()
    assert struct.unpack(">II", png[16:24]) == (1024, 1024)
    assert [n["name"] for n in glb_json(tmp_path / "model.glb")["nodes"]] == ["base", "peg"]


def test_millimeters_convert_on_export(tmp_path):
    code, out = cli(
        'units("mm") | box(80, 50, 2) | export("pcb.glb") | export("pcb.stl")', tmp_path)
    assert code == 0 and out["scene"]["bbox"]["size"] == [80.0, 50.0, 2.0]

    accessor = glb_json(tmp_path / "pcb.glb")["accessors"][0]
    assert accessor["max"] == pytest.approx([0.04, 0.001, 0.025])  # meters, Y-up

    stl = (tmp_path / "pcb.stl").read_bytes()
    assert struct.unpack("<I", stl[80:84])[0] == 12 and len(stl) == 84 + 12 * 50
    xs = [struct.unpack_from("<f", stl, 84 + t * 50 + 12 + v * 12)[0]
          for t in range(12) for v in range(3)]
    assert (min(xs), max(xs)) == (-40.0, 40.0)  # millimeters


def test_saved_scene_across_processes(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path / "home"))
    run = lambda pipeline: cli(pipeline, tmp_path, "--scene", "lamp")[1]

    assert run('units("cm") | box(10, 10, 2, name="base")')["ok"]
    moved = run('translate("base", z=5)')
    assert moved["scene"]["units"] == "cm"
    assert moved["scene"]["bbox"]["min"] == [-5.0, -5.0, 4.0]

    assert not run('cylinder(1, 20) | translate("nope", z=1)')["ok"]
    assert len(run("history()")["outputs"][0]["steps"]) == 3  # failure saved nothing

    assert run("undo()")["scene"]["bbox"]["min"] == [-5.0, -5.0, -1.0]
    assert run("reset()")["scene"]["parts"] == []


def test_group_takes_shapes():
    session = Session()
    result = session.eval(
        'group(box(1,1,1) | translate(x=-2), box(1,1,1) | translate(x=2), name="pair")'
        ' | translate("pair", z=1)')
    assert result["scene"]["parts"] == ["pair.1", "pair.2"]
    assert result["scene"]["bbox"]["size"] == [5.0, 1.0, 1.0]
    assert result["scene"]["bbox"]["min"][2] == 0.5
    result = session.eval('translate("pair.2", y=3)')
    assert result["scene"]["bbox"]["size"] == [5.0, 4.0, 1.0]


def test_failed_pipeline_rolls_back():
    session = Session()
    assert session.eval("box(1, 1, 1)")["ok"]
    result = session.eval('box(1, 1, 1) | translate("nope", z=1)')
    assert not result["ok"] and result["stage"] == 2 and "available" in result["error"]
    assert session.eval("history()")["scene"]["parts"] == ["box1"]


@pytest.mark.parametrize("pipeline, expected", [
    ("", "empty"),
    ("bx(1,1,1)", "did you mean 'box'"),
    ("box(1,1)", "usage: box"),
    ("box(1,-1,1)", "positive"),
    ("box(__import__('os'),1,1)", "literals"),
    ("box(1,1,1) | translate(z=1)", "name the target"),
    ('translate("all", z=1)', "scene is empty"),
    ('group(box(1,1,1) | translate("x", z=1))', "drop the target"),
    ('group(box(1,1,1, name="a"))', "name the group"),
    ('group(export("x.glb"))', "must start with"),
    ('box(1,1,1) | units("mm")', "before adding geometry"),
    ('box(1,1,1, name="a.b")', "invalid name"),
    ('export("x.glb")', "nothing to export"),
    ("undo()", "cannot undo"),
])
def test_actionable_errors(pipeline, expected):
    result = Session().eval(pipeline)
    assert not result["ok"] and expected in result["error"], result


def test_bad_scene_id_is_rejected():
    result = Session("../escape").eval("box(1,1,1)")
    assert not result["ok"] and "scene id" in result["error"]


def test_multiline_rotate_and_scale():
    result = Session().eval("""box(2, 1, 1, name="bar")
        | rotate("bar", z=90)
        | scale("bar", z=3)""")
    assert result["scene"]["bbox"]["size"] == [1.0, 2.0, 3.0]
    assert result["scene"]["volume"] == pytest.approx(6.0)


def test_empty_snapshot_is_flagged_blank(tmp_path):
    result = Session().eval(f'snapshot("{(tmp_path / "e.png").as_posix()}")')
    assert result["outputs"][0]["is_blank"]
