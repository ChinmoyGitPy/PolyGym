"""Replay recording and export for the HTML viewer (polygym/viz/viewer.html).

A replay is JSON:
    meta     map size, mode, preset, seed, version
    players  id, tribe key, display name, colour
    techs    the tech tree of each tribe (tiers, children, unlocked units / buildings / abilities)
    names    lookup tables from enum values to names (terrain, resource, improvement, unit, tech)
    frames   frame 0 holds every tile; later frames hold only tiles that changed. Each frame has the turn,
             the acting player, a readable label, highlight cells and per-player stats.

Tile encoding (list of ints, see TILE_FIELDS): terrain, resource, improvement, improvement level, owner,
unit type, unit owner, unit hp, unit max hp, unit flags, passenger type, road, explored bitmask (bit p-1 for
player p), capital-of, city flags.

Usage:
    from polygym.viz import ReplayRecorder, play_bot_game
    rec = play_bot_game(["bardur", "imperius", "xinxi", "oumaji"], seed=1, max_turns=30)
    rec.save_html("game.html")          # self-contained viewer with the replay embedded
"""
import json
import os
from typing import Dict, List, Optional

from ..engine import commands as C
from ..engine import rules as R
from ..engine.enums import (NATURE_PLAYER_ID, CityReward, GameStateState, ImprovementType, ResourceType, TechType,
                            Terrain, UnitEffect, UnitType)
from ..engine.gamedata import DATA

TILE_FIELDS = ("terrain", "resource", "improvement", "level", "owner", "unit", "unit_owner", "hp", "max_hp",
               "unit_flags", "passenger", "road", "explored", "capital_of", "city_flags")
UNIT_FLAG_BITS = {"moved": 1, "attacked": 2, "veteran": 4, "invisible": 8, "frozen": 16, "poisoned": 32,
                  "swift": 64}
CITY_FLAG_BITS = {"wall": 1, "connected": 2, "park": 4, "workshop": 8}

# Viewer palette for the demo tribes (original colours chosen for the viewer, not taken from the game data).
TRIBE_COLOURS = {"bardur": "#2a9d8f", "imperius": "#7b61d1", "xinxi": "#d1495b", "oumaji": "#e9a23b"}
FALLBACK_COLOURS = ["#4c8bd6", "#7fb069", "#c86b98", "#8d6e63", "#5c7c8a", "#b5a642"]
DISPLAY = {"xinxi": "Xin-xi"}


def _display(key):
    return DISPLAY.get(key, key.capitalize())


def encode_tile(state, t, n_players) -> List[int]:
    imp = t.improvement
    u = t.unit
    flags = 0
    if u is not None:
        flags = (int(u.moved) * 1 | int(u.attacked) * 2 | int(u.promotion_level > 0) * 4 |
                 int(u.has_effect(UnitEffect.Invisible)) * 8 | int(u.has_effect(UnitEffect.Frozen)) * 16 |
                 int(u.has_effect(UnitEffect.Poisoned)) * 32 | int(u.has_effect(UnitEffect.Swift)) * 64)
    explored = 0
    for pid in t.explorers:
        if 1 <= pid <= n_players:
            explored |= 1 << (pid - 1)
    city_flags = 0
    if imp is not None and imp.type == ImprovementType.City:
        city_flags = (int(CityReward.CityWall in imp.rewards) * 1 | int(R.is_connected(t)) * 2 |
                      int(CityReward.Park in imp.rewards) * 4 | int(CityReward.Workshop in imp.rewards) * 8)
    return [int(t.terrain), int(t.resource) if t.resource else 0, int(imp.type) if imp else 0,
            int(imp.level) if imp else 0, int(t.owner), int(u.type) if u else 0, int(u.owner) if u else 0,
            int(u.health) if u else 0, int(R.max_health(u)) if u else 0, flags,
            int(u.passenger.type) if (u is not None and u.passenger is not None) else 0, int(t.has_road), explored,
            int(t.capital_of), city_flags]


def player_stats(state, p) -> Dict:
    techs = 0
    for t in p.available_tech:
        techs |= 1 << int(t)
    return {"stars": p.currency, "score": p.score, "cities": p.cities, "alive": R.is_alive(state, p),
            "kills": p.kills, "units": R.count_units(state, p.id), "techs": str(techs),
            "income": R.income_for(state, p)}


def _unit_name(state, unit_id):
    u = state.find_unit(unit_id)
    return _pretty(u.type.name) if u is not None else "unit"


def _pretty(name):
    out = []
    for i, ch in enumerate(name.replace("_", " ")):
        if ch.isupper() and i and name[i - 1].islower():
            out.append(" ")
        out.append(ch)
    return "".join(out)


def describe(state, cmd):
    """-> (kind, label, highlight cells [[x, y], ...])."""
    t = type(cmd)
    if t is C.MoveCommand:
        return "move", f"moves {_unit_name(state, cmd.unit_id)} {tuple(cmd.frm)} → {tuple(cmd.to)}", [cmd.frm, cmd.to]
    if t is C.AttackCommand:
        return "attack", f"{_unit_name(state, cmd.unit_id)} attacks {tuple(cmd.target)}", [cmd.origin, cmd.target]
    if t is C.TrainCommand:
        return "train", f"trains {_pretty(cmd.unit_type.name)} at {tuple(cmd.coords)}", [cmd.coords]
    if t is C.BuildCommand:
        return "build", f"builds {_pretty(cmd.improvement.name)} at {tuple(cmd.coords)}", [cmd.coords]
    if t is C.ResearchCommand:
        return "research", f"researches {_pretty(cmd.tech.name)}", []
    if t is C.CaptureCommand:
        return "capture", f"captures the city at {tuple(cmd.coords)}", [cmd.coords]
    if t is C.CityRewardCommand:
        return "reward", f"chooses {_pretty(cmd.reward.name)} for {tuple(cmd.coords)}", [cmd.coords]
    if t is C.UpgradeCommand:
        return "upgrade", f"upgrades to {_pretty(cmd.unit_type.name)} at {tuple(cmd.coords)}", [cmd.coords]
    if t is C.EndTurnCommand:
        return "end", "ends the turn", []
    coords = getattr(cmd, "coords", None)
    name = _pretty(t.__name__.replace("Command", ""))
    if coords is not None:
        return "other", f"{name.lower()} at {tuple(coords)}", [coords]
    if hasattr(cmd, "opponent_id"):
        return "diplomacy", f"{name.lower()} with player {cmd.opponent_id}", []
    return "other", name.lower(), []


def tech_tree(tribe) -> Dict:
    """The tribe's tech tree for display: tiers, children, and what each tech unlocks."""
    out = {}
    for tt in DATA.all_tech_for_tribe(tribe):
        d = DATA.techs[tt]
        units = [DATA.unit_override(u, tribe) for u in d.unit_unlocks]
        units = [u for u in units if not DATA.units[u].hidden]
        imps = [DATA.improvement_override(i, tribe) for i in d.improvement_unlocks]
        imps = [i for i in imps if not DATA.improvements[i].hidden]
        out[str(int(tt))] = {
            "name": _pretty(tt.name), "tier": d.cost,
            "children": [int(DATA.tech_override(c, tribe)) for c in d.tech_unlocks],
            "units": [int(u) for u in units], "improvements": [int(i) for i in imps],
            "abilities": [_pretty(a.name) for a in d.ability_unlocks],
            "movement": [t.name.lower() for t in d.movement_unlocks],
            "defence": [t.name.lower() for t in d.defence_bonus_unlocks],
        }
    return out


class ReplayRecorder:
    """Records a game frame by frame. Attach with `engine.add_command_listener(rec)` (or
    `game.listeners.append(rec)`) right after reset; call `start(state)` first."""

    def __init__(self, meta: Optional[Dict] = None):
        self.meta = dict(meta or {})
        self.frames = []
        self._prev = None
        self.players = []
        self.techs = {}

    def start(self, state):
        """Take the opening frame. `state` may be a GameState or an engine. Safe to call after reset even if
        bots already moved (recording then began at their first command and is kept)."""
        state = getattr(state, "_state", state)
        if getattr(self, "_auto_started", False):
            self._auto_started = False
            return self
        self.n = state.player_count
        self.players = []
        for i, p in enumerate(state.players):
            if p.id == NATURE_PLAYER_ID:
                continue
            key = DATA.tribes[p.tribe].key
            self.players.append({"id": p.id, "tribe": key, "name": _display(key),
                                 "colour": TRIBE_COLOURS.get(key, FALLBACK_COLOURS[i % len(FALLBACK_COLOURS)]),
                                 "start": list(p.start_tile) if p.start_tile else None})
            self.techs[key] = tech_tree(p.tribe)
        self.meta.update({"width": state.map.width, "height": state.map.height, "version": state.version,
                          "mode": state.settings.game_mode.name, "preset": state.settings.map_preset.name})
        tiles = [encode_tile(state, t, self.n) for t in state.map.tiles]
        self._prev = tiles
        self.frames = [{"turn": state.current_turn, "player": state.current_player.id, "kind": "start",
                        "label": "game starts", "cells": [], "tiles": {str(i): v for i, v in enumerate(tiles)},
                        "stats": self._stats(state)}]
        return self

    def _stats(self, state):
        return {str(p.id): player_stats(state, p) for p in state.players if p.id != NATURE_PLAYER_ID}

    def __call__(self, state, cmd):
        if self._prev is None:
            self._auto_started = False
            self.start(state)
            self._auto_started = True
        if cmd.player_id == NATURE_PLAYER_ID:
            return                               # Nature's automatic end of turn adds nothing to watch
        tiles = [encode_tile(state, t, self.n) for t in state.map.tiles]
        delta = {str(i): v for i, (v, old) in enumerate(zip(tiles, self._prev)) if v != old}
        self._prev = tiles
        kind, label, cells = describe(state, cmd)
        frame = {"turn": state.current_turn, "player": cmd.player_id, "kind": kind, "label": label,
                 "cells": [list(c) for c in cells], "tiles": delta, "stats": self._stats(state)}
        if state.state in (GameStateState.FinalTurn, GameStateState.Ended):
            frame["winner"] = int(getattr(state, "winner_id", 0) or 0)
        self.frames.append(frame)

    # ---- export -----------------------------------------------------------------------------------
    def names(self):
        return {
            "terrain": {int(t): t.name.lower() for t in Terrain},
            "resource": {int(r): r.name.lower() for r in ResourceType},
            "improvement": {int(i): i.name.lower() for i in ImprovementType},
            "unit": {int(u): u.name.lower() for u in UnitType},
            "tech": {int(t): _pretty(t.name) for t in TechType},
            "unit_pretty": {int(u): _pretty(u.name) for u in UnitType},
            "improvement_pretty": {int(i): _pretty(i.name) for i in ImprovementType},
        }

    def to_dict(self):
        return {"format": "polygym-replay", "format_version": 1, "meta": self.meta, "players": self.players,
                "techs": self.techs, "names": self.names(), "tile_fields": list(TILE_FIELDS),
                "frames": self.frames}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    def save_json(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_json())
        return path

    def save_html(self, path, title="PolyGym replay"):
        return export_html(self.to_json(), path, title)


def viewer_template() -> str:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.html"), encoding="utf-8") as fh:
        return fh.read()


def export_html(replay_json: str, path, title="PolyGym replay"):
    """Write the viewer with `replay_json` embedded, as one self-contained HTML file."""
    html = viewer_template()
    safe = replay_json.replace("</", "<\\/")
    html = html.replace("/*__REPLAY_DATA__*/null", safe, 1).replace("<title>PolyGym viewer</title>",
                                                                     f"<title>{title}</title>", 1)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path


def play_bot_game(tribes, seed=0, max_turns=30, map_width=14, map_preset="continents", game_mode="domination",
                  difficulty="normal", meta=None) -> ReplayRecorder:
    """Record a game where the built-in bot plays every seat. Seat 1 stays non-AutoPlay (driven by the bot
    too) so the game is not ended at once by the 'no real players' rule (spec 09 §6)."""
    from ..engine.api import EngineConfig, PyEngine
    from ..engine.bot import bot_command
    n = len(tribes)
    controllers = ["agent"] + [f"bot:{difficulty}"] * (n - 1)
    eng = PyEngine(EngineConfig(tribes=tuple(tribes), map_width=map_width, map_preset=map_preset,
                                game_mode=game_mode, controllers=controllers, max_turns=max_turns))
    rec = ReplayRecorder(dict(meta or {}, seed=seed, max_turns=max_turns, difficulty=difficulty))
    eng.add_command_listener(rec)
    eng.reset(seed)                       # seat 1 moves first, so nothing is played before start()
    rec.start(eng._state)
    eng._state.player(1).handicap = {"easy": 0, "normal": 1, "hard": 2, "crazy": 4}.get(difficulty, 1)
    while not eng.is_terminal() and not eng.is_truncated():
        eng.step_bot()
    return rec
