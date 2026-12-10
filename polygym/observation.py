"""Observations from one player's point of view.

Fog follows the game: a tile is visible once explored (`TileData.explorers`, permanent) and units on
explored tiles are visible unless they are invisible enemies (`TileData.GetUnit(includeHidden = false)`).
Owners are relative: 0 = nobody, 1 = the observer, 2.. = the other seats in turn order after the observer,
n_players + 1 = Nature.

`tiles` is int16 (PLANES, W, W), indexed [plane, y, x]. Categorical planes hold raw enum values so a model
can embed or one-hot them; 0 is "none / unknown".
"""
import numpy as np

from . import rules as R
from .commands import pending_trigger
from .enums import NATURE_PLAYER_ID, DiplomacyRelationState, TechType, TileEffect, UnitEffect

TILE_PLANES = (
    "explored", "terrain", "resource", "improvement", "improvement_level", "owner", "capital",
    "city_xp", "city_production", "road", "route", "tile_effects",
    "unit_type", "unit_owner", "unit_health", "unit_flags", "unit_effects", "unit_passenger",
)
PLANE = {name: i for i, name in enumerate(TILE_PLANES)}
SELF_FEATURES = ("stars", "score", "cities", "kills", "casualties", "turn", "income",
                 "trigger_type", "trigger_x", "trigger_y")
OPPONENT_FEATURES = ("present", "alive", "known", "score", "cities", "relation", "embassy_in_theirs",
                     "embassy_in_mine")
TECHS = list(TechType)


def seat_order(state, observer_id):
    """Real players in turn order starting with the observer."""
    real = [p.id for p in state.players if p.id != NATURE_PLAYER_ID]
    i = real.index(observer_id)
    return real[i:] + real[:i]


def relative_ids(state, observer_id):
    order = seat_order(state, observer_id)
    rel = {pid: k + 1 for k, pid in enumerate(order)}
    rel[NATURE_PLAYER_ID] = len(order) + 1
    rel[0] = 0
    return rel


def _bits(values):
    b = 0
    for v in values:
        b |= 1 << int(v)
    return b


def encode_tiles(state, observer_id) -> np.ndarray:
    W, H = state.map.width, state.map.height
    out = np.zeros((len(TILE_PLANES), H, W), dtype=np.int16)
    rel = relative_ids(state, observer_id)
    for t in state.map.tiles:
        if not t.get_explored(observer_id):
            continue
        y, x = t.y, t.x
        out[PLANE["explored"], y, x] = 1
        out[PLANE["terrain"], y, x] = int(t.terrain)
        out[PLANE["resource"], y, x] = int(t.resource) if t.resource else 0
        out[PLANE["owner"], y, x] = rel.get(t.owner, 0)
        out[PLANE["road"], y, x] = int(t.has_road)
        out[PLANE["route"], y, x] = int(t.has_route)
        out[PLANE["tile_effects"], y, x] = _bits(t.effects)
        imp = t.improvement
        if imp is not None:
            out[PLANE["improvement"], y, x] = int(imp.type)
            out[PLANE["improvement_level"], y, x] = imp.level
            if t.is_city:
                out[PLANE["capital"], y, x] = int(t.capital_of != 0)
                out[PLANE["city_xp"], y, x] = imp.xp
                out[PLANE["city_production"], y, x] = imp.production
        u = R.visible_unit(state, t, observer_id)
        if u is not None:
            out[PLANE["unit_type"], y, x] = int(u.type)
            out[PLANE["unit_owner"], y, x] = rel.get(u.owner, 0)
            out[PLANE["unit_health"], y, x] = u.health
            out[PLANE["unit_flags"], y, x] = int(u.moved) | int(u.attacked) << 1 | int(u.promotion_level > 0) << 2
            out[PLANE["unit_effects"], y, x] = _bits(u.effects)
            out[PLANE["unit_passenger"], y, x] = int(u.passenger.type) if u.passenger is not None else 0
    return out


def encode_self(state, observer_id) -> np.ndarray:
    p = state.player(observer_id)
    trig = pending_trigger(state, observer_id)
    tx, ty = (trig.coordinates if trig is not None and trig.coordinates is not None else (-1, -1))
    vals = [p.currency, p.score, p.cities, p.kills, p.casualties, state.current_turn, R.income_for(state, p),
            int(trig.type) if trig is not None else 0, tx, ty]
    return np.asarray(vals, dtype=np.int32)


def encode_techs(state, observer_id) -> np.ndarray:
    have = set(state.player(observer_id).available_tech)
    return np.asarray([t in have for t in TECHS], dtype=np.int8)


def encode_opponents(state, observer_id, max_opponents) -> np.ndarray:
    """One row per other seat, in turn order after the observer. Score and cities are public in the game's
    leaderboard only for players you have met; unmet rows show zeros apart from `present` and `alive`."""
    me = state.player(observer_id)
    out = np.zeros((max_opponents, len(OPPONENT_FEATURES)), dtype=np.int32)
    for k, pid in enumerate(seat_order(state, observer_id)[1:max_opponents + 1]):
        o = state.player(pid)
        known = me.knows(pid)
        rel = me.relations.get(pid)
        out[k] = [1, int(R.is_alive(state, o)), int(known), o.score if known else 0, o.cities if known else 0,
                  int(rel.state) if rel is not None else int(DiplomacyRelationState.Neutral),
                  R.embassy_level(o, observer_id), R.embassy_level(me, pid)]
    return out


def observe(state, observer_id, max_opponents):
    return {
        "tiles": encode_tiles(state, observer_id),
        "self": encode_self(state, observer_id),
        "techs": encode_techs(state, observer_id),
        "opponents": encode_opponents(state, observer_id, max_opponents),
    }


def render_ascii(state, observer_id) -> str:
    """Text map from the observer's view: terrain, cities (C own / c other / v village), units (U own /
    E enemy), ? unexplored."""
    glyph = {1: "~", 2: "=", 3: ".", 4: "^", 5: "f", 6: "#"}
    rows = []
    for y in range(state.map.height - 1, -1, -1):
        row = []
        for x in range(state.map.width):
            t = state.tile((x, y))
            if not t.get_explored(observer_id):
                row.append("?")
                continue
            u = R.visible_unit(state, t, observer_id)
            if u is not None:
                row.append("U" if u.owner == observer_id else "E")
            elif t.is_city:
                row.append("C" if t.owner == observer_id else ("v" if t.owner == 0 else "c"))
            elif t.improvement is not None:
                row.append("R" if int(t.improvement.type) == 2 else "i")
            else:
                row.append(glyph.get(int(t.terrain), "?"))
        rows.append("".join(row))
    return "\n".join(rows)
