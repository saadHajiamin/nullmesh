import json
import math
import subprocess
import sys

import pytest

from nullmesh import Session


def polygon_area(r, n=64):
    return 0.5 * n * r * r * math.sin(math.tau / n)


def ok(pipeline, session=None):
    result = (session or Session()).eval(pipeline)
    assert result["ok"], result
    return result["scene"]


def size(scene):
    return scene["bbox"]["size"]


# Booleans

def test_cut_through_hole():
    scene = ok('box(20,20,4,name="plate") | cut("plate", cylinder(3, 10))')
    assert scene["volume"] == pytest.approx(1600 - polygon_area(3) * 4)
    assert scene["watertight"] and scene["parts"] == ["plate"] and not scene["warnings"]


def test_union_merges_and_clears_the_overlap_warning():
    session = Session()
    before = ok('box(2,2,2,name="a") | box(2,2,2,name="b") | translate("b", x=1)', session)
    assert "intersect (shared volume 4" in before["warnings"][0]
    after = ok('union("a", "b")', session)
    assert after["parts"] == ["a"] and after["volume"] == pytest.approx(12)
    assert after["watertight"] and not after["warnings"]


def test_union_of_a_group():
    scene = ok('group(box(2,2,2), box(2,2,2) | translate(x=1), name="g") | union("g")')
    assert scene["parts"] == ["g"] and scene["volume"] == pytest.approx(12)


def test_intersect_and_boolean_inside_a_shape():
    scene = ok('box(2,2,2) | intersect("box1", box(2,2,2) | translate(x=1))')
    assert scene["volume"] == pytest.approx(4)
    scene = ok('group(box(4,4,4) | cut(box(2,2,6)), name="frame")')
    assert scene["volume"] == pytest.approx(64 - 16)


def test_boolean_reports_what_it_did():
    result = Session().eval('box(10,10,4) | cut("box1", box(2,2,1), face="top")')
    record = result["outputs"][0]
    assert record["anchor"] == [0, 0, 2]
    assert record["volume_before"] - record["volume_after"] == pytest.approx(4)


# Selectors

def test_face_selectors():
    pocket = ok('box(10,10,4,name="p") | cut("p", box(2,2,1), face="top", pos=[3, 0])')
    assert pocket["volume"] == pytest.approx(400 - 4) and size(pocket) == [10, 10, 4]
    boss = ok('box(10,10,4,name="p") | union("p", box(2,2,3), face="top")')
    assert boss["volume"] == pytest.approx(412) and boss["bbox"]["max"][2] == 5
    assert not boss["warnings"]  # one solid body
    side = ok('box(10,10,4,name="p") | union("p", box(2,2,2), face="left")')
    assert side["bbox"]["min"][0] == -7
    centered = ok('box(10,10,4,name="p") | translate("p", x=20) | cut("p", box(2,2,9), pos="center")')
    assert centered["volume"] == pytest.approx(400 - 16)


# Failures roll back

@pytest.mark.parametrize("pipeline, expected", [
    ('cut("a", box(1,1,1) | translate(x=10))', "does not intersect"),
    ('cut("a", box(1,1,1) | translate(x=1.5))', "does not intersect"),  # only touching
    ('cut("a", box(9,9,9))', "remove all"),
    ('intersect("a", box(1,1,1) | translate(x=10))', "does not overlap"),
    ('cut("a", "a")', "both target and tool"),
    ('cut("a", "ghost")', "no part named"),
    ('union("a")', "needs a tool"),
    ('cut("a", box(1,1,1), face="lid")', "unknown face"),
    ('cut("a", box(1,1,1), face="top", pos=[1])', "pos must be"),
    ('cut("a", 5)', "a tool is a shape"),
    ('shell("a", t=1.5)', "too thick"),
    ('array("a", x=3, gap=-2)', "same spot"),
])
def test_bad_operation_changes_nothing(pipeline, expected):
    session = Session()
    before = ok('box(2,2,2,name="a")', session)
    result = session.eval(f'box(1,1,1,name="extra") | {pipeline}')
    assert not result["ok"] and expected in result["error"], result
    assert result["stage"] == 2
    assert ok("history()", session) == before


def test_failed_cut_is_not_saved(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path))
    assert Session("s").eval('box(2,2,2,name="a")')["ok"]
    saved = (tmp_path / "scenes" / "s.json").read_text()
    assert not Session("s").eval('cut("a", box(1,1,1) | translate(x=9))')["ok"]
    assert (tmp_path / "scenes" / "s.json").read_text() == saved


def test_saved_scene_replays_booleans_and_packs(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLMESH_HOME", str(tmp_path))
    first = ok('units("mm") | enclosure(40, 30, name="case") '
               '| cut("case.lid", vent_grille(20, 15), face="top")', Session("s"))
    assert ok("history()", Session("s")) == first


# Shell, array, mirror, primitives

def test_shell_box():
    opened = ok('box(10,10,10) | shell("box1", t=1, open="top")')
    assert opened["volume"] == pytest.approx(1000 - 8 * 8 * 9)
    assert opened["watertight"] and not opened["warnings"]
    tube = ok('box(10,10,10) | shell("box1", t=1, open=["top", "bottom"])')
    assert tube["volume"] == pytest.approx(1000 - 8 * 8 * 10)
    closed = ok('box(10,10,10) | shell("box1", t=1)')
    assert closed["volume"] == pytest.approx(1000 - 512)
    assert "sealed internal cavity" in closed["warnings"][0]


def test_shell_cylinder():
    scene = ok('cylinder(10, 20) | shell("cylinder1", t=1, open="top")')
    apothem = 10 * math.cos(math.pi / 64)
    inner = polygon_area(10) * ((apothem - 1) / apothem) ** 2
    assert scene["volume"] == pytest.approx(polygon_area(10) * 20 - inner * 19)
    assert size(scene)[2] == 20


def test_shell_non_convex():
    base = 'box(10,10,4,name="a") | union("a", box(4,4,4), face="top")'
    closed = ok(base + ' | shell("a", t=1)')
    assert closed["watertight"] and closed["volume"] < 464
    result = Session().eval(base + ' | shell("a", t=1, open="top")')
    assert not result["ok"] and "convex" in result["error"]


def test_array_and_mirror():
    row = ok('box(1,1,1,name="p") | array("p", x=3, gap=0.5)')
    assert row["parts"] == ["p.1", "p.2", "p.3"] and size(row) == [4, 1, 1]
    pair = ok('box(1,1,1,name="m") | translate("m", x=2) | mirror("m")')
    assert pair["parts"] == ["m.1", "m.2"] and size(pair) == [5, 1, 1]
    assert pair["volume"] == pytest.approx(2) and pair["watertight"]  # winding stays outward
    moved = ok('box(1,1,1,name="m") | translate("m", x=2) | mirror("m", keep=False)')
    assert moved["parts"] == ["m"] and moved["bbox"]["max"][0] == -1.5
    inside = ok('group(box(1,1,1) | array(y=2, gap=1) | mirror("z", at=3), name="g")')
    assert len(inside["parts"]) == 4


@pytest.mark.parametrize("call, expected", [
    ("rounded_box(10,8,6,1)", [10, 8, 6]),
    ("rounded_cylinder(5,10,1)", [10, 10, 10]),
    ("sphere(2)", [4, 4, 4]),
    ("cone(3, 5)", [6, 6, 5]),
    ("cone(3, 5, top=1)", [6, 6, 5]),
])
def test_primitives(call, expected):
    scene = ok(call)
    assert size(scene) == pytest.approx(expected, abs=1e-4)
    assert scene["watertight"] and scene["volume"] > 0 and not scene["warnings"]


def test_shell_of_a_lopsided_convex_part():
    # The centroid of a cone is outside a thick cavity, which takes the fallback path.
    scene = ok('cone(10, 20) | shell("cone1", t=2.5)')
    assert scene["watertight"] and 0 < scene["volume"]


def test_small_volumes_in_meters_are_not_rounded_away():
    scene = ok("box(0.005, 0.005, 0.005)")
    assert scene["volume"] == pytest.approx(1.25e-7)


def test_keyword_tool():
    scene = ok('box(4,4,4,name="a") | cut(target="a", tool=box(2,2,6))')
    assert scene["volume"] == pytest.approx(48)


# Packs

def test_enclosure():
    scene = ok('units("mm") | enclosure(80, 50, name="case")')
    assert scene["parts"] == ["case.base", "case.lid"]
    assert scene["watertight"] and not scene["warnings"]  # lid and base do not collide
    assert size(scene) == pytest.approx([85, 55, 24])
    base = ok('units("mm") | enclosure(80, 50, lid=False)')
    assert base["volume"] == pytest.approx(85 * 55 * 22 - 81 * 51 * 20)


def test_pack_defaults_follow_the_unit():
    meters = ok("enclosure(0.08, 0.05)")
    assert size(meters) == pytest.approx([0.085, 0.055, 0.024])


def test_standoff_on_the_enclosure_floor():
    scene = ok('units("mm") | enclosure(40, 30, lid=False, name="c") '
               '| union("c.base", standoff(5) | translate(x=10))')
    assert scene["parts"] == ["c.base"] and scene["watertight"] and not scene["warnings"]
    post = ok('units("mm") | standoff(5)')
    assert post["bbox"]["min"][2] == 0
    assert post["volume"] == pytest.approx((polygon_area(3) - polygon_area(1.25)) * 5)


def test_gear():
    scene = ok('units("mm") | gear(24, bore=5)')
    assert size(scene) == pytest.approx([26, 26, 5], abs=1e-6)
    assert scene["watertight"] and not scene["warnings"]
    assert math.pi * 10.75**2 * 5 - 100 < scene["volume"] < math.pi * 13**2 * 5


def test_vent_grille_cuts_slots():
    scene = ok('units("mm") | box(40,30,2,name="p") | cut("p", vent_grille(20, 15), face="top")')
    slot = 1.5 * 13.5 + 0.5 * 16 * 0.75**2 * math.sin(math.tau / 16)
    assert scene["volume"] == pytest.approx(2400 - 7 * slot * 2)
    assert scene["watertight"] and not scene["warnings"]


def test_exploded_view():
    session = Session()
    ok('units("mm") | enclosure(40, 30, name="c")', session)
    ok("exploded_view(gap=10)", session)
    result = session.eval("history()")
    assert result["scene"]["bbox"]["max"][2] == pytest.approx(20 + 10 + 5)  # base top + gap + lid with lip


# Lazy loading

def test_packs_load_only_when_used():
    code = """
import json, sys
from nullmesh import Session
seen = []
def loaded():
    seen.append(sorted(m.rsplit(".", 1)[1] for m in sys.modules if m.startswith("nullmesh.packs.")))
s = Session()
loaded()
assert s.eval('box(1,1,1) | cut("box1", cylinder(0.2, 3))')["ok"]
assert not s.eval("nonsense()")["ok"]
loaded()
assert s.eval('gear(12)')["ok"]
loaded()
print(json.dumps(seen))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [[], [], ["cad"]]


def test_pack_manifest_matches_the_packs():
    import importlib

    from nullmesh.registry import COMMANDS, PACKS

    for pack in set(PACKS.values()):
        importlib.import_module(f"nullmesh.packs.{pack}")
        registered = {n for n, c in COMMANDS.items() if c.fn.__module__ == f"nullmesh.packs.{pack}"}
        assert registered == {n for n, p in PACKS.items() if p == pack}
