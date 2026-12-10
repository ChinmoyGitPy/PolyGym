"""Replay recorder and HTML viewer (polygym/viz)."""
import json
import os
import re

import pytest

from polygym.engine.enums import ImprovementType, TribeType, UnitType
from polygym.engine.gamedata import DATA
from polygym.viz import ReplayRecorder, export_html, play_bot_game, tech_tree
from polygym.viz.replay import encode_tile, viewer_template

DEMO_TRIBES = ["bardur", "imperius", "xinxi", "oumaji"]


@pytest.fixture(scope="module")
def replay():
    return play_bot_game(DEMO_TRIBES, seed=5, max_turns=8, map_width=14)


def test_deltas_rebuild_every_frame(replay):
    """Applying the per-frame tile deltas from frame 0 reproduces the full map the recorder last saw."""
    d = json.loads(replay.to_json())
    tiles = {}
    for fr in d["frames"]:
        tiles.update(fr["tiles"])
    assert len(tiles) == d["meta"]["width"] * d["meta"]["height"]
    assert [tiles[str(i)] for i in range(len(tiles))] == replay._prev


def test_replay_contents(replay):
    d = replay.to_dict()
    assert [p["tribe"] for p in d["players"]] == DEMO_TRIBES
    assert d["frames"][0]["kind"] == "start"
    kinds = {f["kind"] for f in d["frames"]}
    assert {"move", "end", "train"} <= kinds
    for f in d["frames"]:
        assert set(f["stats"]) == {"1", "2", "3", "4"}
        for c in f["cells"]:
            assert 0 <= c[0] < d["meta"]["width"] and 0 <= c[1] < d["meta"]["height"]
    assert len(d["tile_fields"]) == len(d["frames"][0]["tiles"]["0"])


@pytest.mark.parametrize("tribe", [TribeType.Bardur, TribeType.Imperius, TribeType.Xinxi, TribeType.Oumaji])
def test_tech_tree_covers_all_26_techs(tribe):
    tree = tech_tree(tribe)
    assert len(tree) == 26
    roots = [k for k, v in tree.items() if v["tier"] == 0]
    assert len(roots) == 1
    children = {c for v in tree.values() for c in v["children"]}
    assert set(int(k) for k in tree) - children == {int(roots[0])}        # one connected tree


def _sprite_keys(block_name):
    html = viewer_template()
    start = html.index(f"const {block_name}={{")
    body = html[start:html.index("\n};", start)]
    return set(re.findall(r"^\s{2}(\w+):", body, re.M))


def test_every_reachable_unit_and_building_has_a_sprite():
    """All units and persistent buildings the four demo tribes can get have their own polygon sprite."""
    units = _sprite_keys("UNIT_SPRITES")
    imps = _sprite_keys("IMPROVEMENT_SPRITES") | {"city", "road"}
    resources = _sprite_keys("RESOURCE_SPRITES")
    for name in DEMO_TRIBES:
        tribe = next(t for t, d in DATA.tribes.items() if d.key == name)
        for t, node in tech_tree(tribe).items():
            for u in node["units"]:
                assert UnitType(u).name.lower() in units, UnitType(u).name
            for i in node["improvements"]:
                imp = DATA.improvements[ImprovementType(i)]
                consumed = any(a.name == "Consumed" for a in imp.abilities)
                if not consumed:
                    assert ImprovementType(i).name.lower() in imps, ImprovementType(i).name
    # units that appear without being trained, and the map's own features
    for extra in ("giant", "dagger", "transportship", "juggernaut", "pirate", "cloak_boat"):
        assert extra in units
    for extra in ("ruin", "lighthouse", "monument1", "monument7"):
        assert extra in imps
    for r in ("game", "fruit", "crop", "fish", "whale", "metal", "starfish"):
        assert r in resources


def test_export_html_embeds_the_replay(replay, tmp_path):
    out = tmp_path / "r.html"
    replay.save_html(str(out), title="t")
    html = out.read_text(encoding="utf-8")
    assert "/*__REPLAY_DATA__*/" not in html and '"format":"polygym-replay"' in html
    m = re.search(r'<script id="replay-data" type="application/json">(.*?)</script>', html, re.S)
    assert json.loads(m.group(1).replace("<\\/", "</"))["players"][0]["tribe"] == "bardur"


def test_recorder_attaches_to_an_engine_episode():
    from polygym import EngineConfig, PyEngine
    eng = PyEngine(EngineConfig(tribes=("imperius", "oumaji"), controllers=("agent", "bot:easy"), max_turns=3))
    rec = ReplayRecorder({"seed": 1})
    eng.add_command_listener(rec)
    eng.reset(1)
    rec.start(eng._state)                                   # seat 1 moves first: nothing played yet
    while not eng.is_terminal() and not eng.is_truncated():
        eng.step(eng.end_turn_action)
    assert any(f["player"] == 2 for f in rec.frames)        # the engine-run bot's commands are recorded


def test_start_after_opponents_moved_keeps_their_frames():
    """Seat 2 learner: the bot moves during reset, the recorder starts itself, and a later start() keeps it."""
    import gymnasium as gym
    import polygym.envs  # noqa: F401
    env = gym.make("PolyGym-v0", learner_seat=1, opponents="bot:easy", max_turns=2, invalid_action="end_turn")
    eng = env.unwrapped.engine
    rec = ReplayRecorder()
    eng.add_command_listener(rec)
    env.reset(seed=3)
    before = len(rec.frames)
    rec.start(eng)
    assert before > 1 and len(rec.frames) == before
    assert any(f["player"] == 1 for f in rec.frames[1:])
