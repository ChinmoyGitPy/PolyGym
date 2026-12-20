"""Observations from one player's point of view.

Fog follows the game: a tile is visible once explored (`TileData.explorers`, permanent) and units on explored
tiles are visible unless they are invisible enemies (`TileData.GetUnit(includeHidden = false)`). Ownership is
relative to the observer: seat 0 = the observer, then the other seats in turn order after the observer.

Only what the observer's own screen shows is encoded:
- a resource shows as `TileData.GetResource` gives it: not under an improvement, and only once the observer's
  technologies reveal its kind (`IsResourceVisibleToPlayer`: an unlocked improvement, or one a tech the
  observer can research next unlocks, needs it);
- another player's unit shows its type, owner, health, veteran mark, status effects and whether it carries a
  unit (which its type implies), but not whether it has moved or attacked, its double-attack readiness
  (`DoubleReady`) or the type of the unit it carries;
- another player's city shows its level, capital mark, population progress and production, but not whether
  it is connected to its owner's capital.

Two formats:

"onehot" (default), for CNN/MLP policies:
    map    float32 (H, W, C): channels listed in `map_channel_names(n_players)` (one-hot categoricals, 0/1
           flags, a few scalars such as unit HP ratio). Unexplored tiles are all zeros.
    global float32 (G,):      names in `global_feature_names(n_players)`: stars, income (stars per turn), turn,
           score, cities, kills, the pending trigger, 50 tech bits, then per-opponent rows.

"compact": categorical int16 planes `tiles` (P, H, W) with raw enum values, plus int vectors `self`,
    `techs`, `opponents` (smaller; embed or one-hot them in the model).
"""
import numpy as np

from . import rules as R
from .commands import pending_trigger
from .enums import (NATURE_PLAYER_ID, CommandTriggerType, DiplomacyRelationState, ImprovementType, ResourceType,
                    TechType, Terrain, TileEffect, UnitEffect, UnitType)

TECHS = list(TechType)
TERRAINS = [t for t in Terrain if t.value != 0]
RESOURCES = [r for r in ResourceType if r.value != 0]
IMPROVEMENTS = [i for i in ImprovementType if i.value != 0]
UNITS = [u for u in UnitType if u.value != 0]
TILE_EFFECTS = [e for e in TileEffect if e.value != 0]
UNIT_EFFECTS = list(UnitEffect)
RELATIONS = list(DiplomacyRelationState)
TRIGGERS = list(CommandTriggerType)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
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


def visible_resources(state, observer_id):
    """The resource kinds the observer's technologies reveal (`IsResourceVisibleToPlayer`), computed once per
    observation: a tile then shows its resource as `TileData.GetResource` does, if it has no improvement and
    its kind is in this set."""
    p = state.player(observer_id)
    if p is None:
        return frozenset()
    return frozenset(r for r in RESOURCES if R.is_resource_visible(state, p, r))


def shown_resource(tile, visible):
    """`TileData.GetResource` for an explored tile, given `visible_resources`: None when hidden."""
    r = tile.resource
    if not r or tile.improvement is not None or r not in visible:
        return None
    return r


def shown_effects(unit, observer_id):
    """A unit's status effects as the observer sees them: another player's unit hides its DoubleReady flag."""
    if unit.owner == observer_id:
        return list(unit.effects)
    return [e for e in unit.effects if e != UnitEffect.DoubleReady]


# ------------------------------------------------------------------------------------------------
# one-hot format
# ------------------------------------------------------------------------------------------------
def map_channel_names(n_players):
    names = ["explored"]
    names += [f"terrain_{t.name.lower()}" for t in TERRAINS]
    names += [f"resource_{r.name.lower()}" for r in RESOURCES]
    names += [f"improvement_{i.name.lower()}" for i in IMPROVEMENTS]
    names += ["improvement_level", "city", "capital", "city_xp", "city_production", "city_connected"]
    names += [f"owner_seat{k}" for k in range(n_players)]
    names += ["road", "route"]
    names += [f"effect_{e.name.lower()}" for e in TILE_EFFECTS]
    names += [f"unit_{u.name.lower()}" for u in UNITS]
    names += [f"unit_owner_seat{k}" for k in range(n_players)] + ["unit_owner_nature"]
    names += ["unit_hp_ratio", "unit_hp", "unit_moved", "unit_attacked", "unit_veteran", "unit_passenger"]
    names += [f"unit_effect_{e.name.lower()}" for e in UNIT_EFFECTS]
    return names


OPPONENT_ROW = (["present", "alive", "known", "score", "cities"] + [f"relation_{r.name.lower()}" for r in RELATIONS]
                + ["embassy_in_theirs", "embassy_in_mine"])


def global_feature_names(n_players):
    names = ["stars", "income", "turn", "score", "cities", "kills", "casualties", "units"]
    names += [f"trigger_{t.name.lower()}" for t in TRIGGERS] + ["trigger_x", "trigger_y"]
    names += [f"tech_{t.name.lower()}" for t in TECHS]
    for k in range(1, n_players):
        names += [f"opp{k}_{f}" for f in OPPONENT_ROW]
    return names


def _index(names):
    return {n: i for i, n in enumerate(names)}


_CACHE = {}


def _layout(n_players):
    if n_players not in _CACHE:
        mc = map_channel_names(n_players)
        _CACHE[n_players] = (mc, _index(mc), global_feature_names(n_players))
    return _CACHE[n_players]


def encode_onehot(state, observer_id, n_players):
    mc, idx, gnames = _layout(n_players)
    W, H = state.map.width, state.map.height
    m = np.zeros((H, W, len(mc)), dtype=np.float32)
    rel = relative_ids(state, observer_id)
    t_off = idx["terrain_" + TERRAINS[0].name.lower()]
    r_off = idx["resource_" + RESOURCES[0].name.lower()]
    i_off = idx["improvement_" + IMPROVEMENTS[0].name.lower()]
    o_off = idx["owner_seat0"]
    e_off = idx["effect_" + TILE_EFFECTS[0].name.lower()]
    u_off = idx["unit_" + UNITS[0].name.lower()]
    uo_off = idx["unit_owner_seat0"]
    ue_off = idx["unit_effect_" + UNIT_EFFECTS[0].name.lower()]
    visible = visible_resources(state, observer_id)
    for t in state.map.tiles:
        if not t.get_explored(observer_id):
            continue
        cell = m[t.y, t.x]
        cell[0] = 1.0
        cell[t_off + int(t.terrain) - 1] = 1.0
        res = shown_resource(t, visible)
        if res is not None:
            cell[r_off + int(res) - 1] = 1.0
        imp = t.improvement
        if imp is not None:
            cell[i_off + IMPROVEMENTS.index(imp.type)] = 1.0
            cell[idx["improvement_level"]] = imp.level
            if t.is_city:
                cell[idx["city"]] = 1.0
                cell[idx["capital"]] = float(t.capital_of != 0)
                cell[idx["city_xp"]] = imp.xp
                cell[idx["city_production"]] = imp.production
                if t.owner == observer_id:            # shown to the city's owner only
                    cell[idx["city_connected"]] = float(R.is_connected(t))
        if t.owner and t.owner != NATURE_PLAYER_ID:
            cell[o_off + rel[t.owner] - 1] = 1.0
        cell[idx["road"]] = float(t.has_road)
        cell[idx["route"]] = float(t.has_route)
        for e in t.effects:
            if int(e):
                cell[e_off + int(e) - 1] = 1.0
        u = R.visible_unit(state, t, observer_id)
        if u is not None:
            cell[u_off + UNITS.index(u.type)] = 1.0
            cell[uo_off + rel.get(u.owner, n_players + 1) - 1] = 1.0
            mh = R.max_health(u)
            cell[idx["unit_hp_ratio"]] = u.health / mh if mh else 0.0
            cell[idx["unit_hp"]] = u.health / 10.0
            if u.owner == observer_id:                # another player's unit does not show these
                cell[idx["unit_moved"]] = float(u.moved)
                cell[idx["unit_attacked"]] = float(u.attacked)
            cell[idx["unit_veteran"]] = float(u.promotion_level > 0)
            cell[idx["unit_passenger"]] = float(u.passenger is not None)
            for e in shown_effects(u, observer_id):
                cell[ue_off + int(e)] = 1.0
    g = np.zeros(len(gnames), dtype=np.float32)
    p = state.player(observer_id)
    trig = pending_trigger(state, observer_id)
    vals = [p.currency, R.income_for(state, p), state.current_turn, p.score, p.cities, p.kills, p.casualties,
            R.count_units(state, observer_id)]
    g[:len(vals)] = vals
    k = len(vals)
    if trig is not None:
        g[k + TRIGGERS.index(trig.type)] = 1.0
    else:
        g[k + TRIGGERS.index(CommandTriggerType(0))] = 1.0
    k += len(TRIGGERS)
    tx, ty = trig.coordinates if (trig is not None and trig.coordinates is not None) else (-1, -1)
    g[k], g[k + 1] = tx, ty
    k += 2
    have = set(p.available_tech)
    for i, t in enumerate(TECHS):
        g[k + i] = float(t in have)
    k += len(TECHS)
    for pid in seat_order(state, observer_id)[1:]:
        row = _opponent_row(state, p, pid)
        g[k:k + len(row)] = row
        k += len(OPPONENT_ROW)
    return {"map": m, "global": g}


def _opponent_row(state, me, pid):
    """Score and cities are public in the game's leaderboard only for met players."""
    o = state.player(pid)
    known = me.knows(pid)
    rel = me.relations.get(pid)
    rstate = rel.state if rel is not None else DiplomacyRelationState.Neutral
    row = [1.0, float(R.is_alive(state, o)), float(known), o.score if known else 0.0, o.cities if known else 0.0]
    row += [float(rstate == r) for r in RELATIONS]
    row += [float(R.embassy_level(o, me.id)), float(R.embassy_level(me, pid))]
    return row


# ------------------------------------------------------------------------------------------------
# compact format (categorical planes)
# ------------------------------------------------------------------------------------------------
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


def encode_compact(state, observer_id, n_players):
    W, H = state.map.width, state.map.height
    tiles = np.zeros((len(TILE_PLANES), H, W), dtype=np.int16)
    rel = relative_ids(state, observer_id)
    visible = visible_resources(state, observer_id)
    for t in state.map.tiles:
        if not t.get_explored(observer_id):
            continue
        y, x = t.y, t.x
        tiles[PLANE["explored"], y, x] = 1
        tiles[PLANE["terrain"], y, x] = int(t.terrain)
        res = shown_resource(t, visible)
        tiles[PLANE["resource"], y, x] = int(res) if res is not None else 0
        tiles[PLANE["owner"], y, x] = rel.get(t.owner, 0)
        tiles[PLANE["road"], y, x] = int(t.has_road)
        tiles[PLANE["route"], y, x] = int(t.has_route)
        tiles[PLANE["tile_effects"], y, x] = _bits(t.effects)
        imp = t.improvement
        if imp is not None:
            tiles[PLANE["improvement"], y, x] = int(imp.type)
            tiles[PLANE["improvement_level"], y, x] = imp.level
            if t.is_city:
                tiles[PLANE["capital"], y, x] = int(t.capital_of != 0)
                tiles[PLANE["city_xp"], y, x] = imp.xp
                tiles[PLANE["city_production"], y, x] = imp.production
        u = R.visible_unit(state, t, observer_id)
        if u is not None:
            tiles[PLANE["unit_type"], y, x] = int(u.type)
            tiles[PLANE["unit_owner"], y, x] = rel.get(u.owner, 0)
            tiles[PLANE["unit_health"], y, x] = u.health
            own = u.owner == observer_id
            # moved / attacked (bits 0-1) and the carried unit's type show to the unit's owner only
            flags = int(u.promotion_level > 0) << 2
            if own:
                flags |= int(u.moved) | int(u.attacked) << 1
            tiles[PLANE["unit_flags"], y, x] = flags
            tiles[PLANE["unit_effects"], y, x] = _bits(shown_effects(u, observer_id))
            tiles[PLANE["unit_passenger"], y, x] = int(u.passenger.type) if (own and u.passenger is not None) else 0
    p = state.player(observer_id)
    trig = pending_trigger(state, observer_id)
    tx, ty = trig.coordinates if (trig is not None and trig.coordinates is not None) else (-1, -1)
    me = np.asarray([p.currency, p.score, p.cities, p.kills, p.casualties, state.current_turn,
                     R.income_for(state, p), int(trig.type) if trig is not None else 0, tx, ty], dtype=np.int32)
    techs = np.asarray([t in set(p.available_tech) for t in TECHS], dtype=np.int8)
    opps = np.zeros((max(1, n_players - 1), len(OPPONENT_FEATURES)), dtype=np.int32)
    for k, pid in enumerate(seat_order(state, observer_id)[1:]):
        o = state.player(pid)
        known = p.knows(pid)
        rel_ = p.relations.get(pid)
        opps[k] = [1, int(R.is_alive(state, o)), int(known), o.score if known else 0, o.cities if known else 0,
                   int(rel_.state) if rel_ is not None else 0, R.embassy_level(o, observer_id),
                   R.embassy_level(p, pid)]
    return {"tiles": tiles, "self": me, "techs": techs, "opponents": opps}


# ------------------------------------------------------------------------------------------------
def observe(state, observer_id, n_players, fmt="onehot"):
    if fmt == "onehot":
        return encode_onehot(state, observer_id, n_players)
    if fmt == "compact":
        return encode_compact(state, observer_id, n_players)
    raise ValueError(f"unknown observation format {fmt!r}")


def observation_shapes(fmt, width, n_players):
    if fmt == "onehot":
        mc, _, g = _layout(n_players)
        return {"map": ((width, width, len(mc)), np.float32), "global": ((len(g),), np.float32)}
    return {"tiles": ((len(TILE_PLANES), width, width), np.int16), "self": ((len(SELF_FEATURES),), np.int32),
            "techs": ((len(TECHS),), np.int8), "opponents": ((max(1, n_players - 1), len(OPPONENT_FEATURES)), np.int32)}


def render_ascii(state, observer_id) -> str:
    """Text map from the observer's view: terrain, cities (C own / c other / v village), units (U own /
    E enemy), ? unexplored. North (high y) is at the top."""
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
