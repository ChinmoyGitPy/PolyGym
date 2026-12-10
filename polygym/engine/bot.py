"""The built-in CPU opponent: `AI` and `OpinionManager` (spec 08), ported from the decompiled code.

Entry points
    bot_command(state, player)  -> the command the game's bot would issue now (pending triggers first:
                                   CommandTriggerUtils.TryGetTriggerCommand, spec 08 §8.1).
    get_move(state, player)     -> AI.GetMove 0x02745098.
    get_opinion(state, p, opp)  -> OpinionManager.GetOpinion; get_aggression = (int)(opinion * -1000).

Faithfulness notes
- Order matters and follows the binary: map-index scans, the bot's unit order (PlayerMapData, map order),
  candidate list order, and .NET's unstable `List.Sort` (polygym/dotnet_sort.py) for every sort.
- Noise is `StupidFactor` from GameState.RandomHash and CurrentCommand (zero for Hard/Crazy).
- Scores are kept as Python floats and rounded to float32 where the game stores them (candidate scores,
  missions, hit list, opinions). Intermediate arithmetic is double precision, so near-ties may break
  differently from the device in rare cases.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import commands as C
from . import legal as L
from . import rules as R
from .dotnet_sort import list_capacity, sort_list_desc_by
from .enums import (NATURE_PLAYER_ID, CommandTriggerType, CommandType, DiplomacyRelationState, GameMode,
                    GameStateState, ImprovementAbility, ImprovementType, PlayerAbility, ResourceType, TaskType,
                    TechType, Terrain, TileEffect, TribeAbility, TribeType, UnitAbility, UnitEffect, UnitType)
from .gamedata import DATA
from .state import chebyshev

LOVE_LIMIT = 2.0
HATE_LIMIT = -2.0
LONGSIGHT = 4
BREAK_PEACE_LIMIT = 0.0
HIGH_AGGRESSION = 5000


def f32(x) -> float:
    return float(np.float32(x))


def fdiv(a, b):
    """C# float division (no exception on zero)."""
    if b == 0:
        if a == 0 or a != a:
            return float("nan")
        return math.copysign(float("inf"), a) * (math.copysign(1.0, b))
    return a / b


# =================================================================================================
# Military stats (MilitaryStats)
# =================================================================================================
@dataclass
class MilitaryStats:
    defense: float = 0.0
    attack: float = 0.0
    movement: float = 0.0
    range: float = 0.0
    normalized: Optional["MilitaryStats"] = None

    def update_normal(self):
        """MilitaryStats.UpdateNormal: clamp at 0 and divide by the largest of the four (if > 0)."""
        n = MilitaryStats(max(self.defense, 0.0), max(self.attack, 0.0), max(self.movement, 0.0),
                          max(self.range, 0.0))
        m = max(n.attack, n.defense, n.movement, n.range)
        if m > 0.0:
            n.movement, n.range, n.defense, n.attack = n.movement / m, n.range / m, n.defense / m, n.attack / m
        self.normalized = n


def collect_military_stats(state, stats: Dict[int, MilitaryStats], tile):
    """AI.CollectMilitaryStatsFromTile 0x027460e0."""
    u = tile.unit
    if u is None:
        return
    s = stats.setdefault(u.owner, MilitaryStats())
    s.defense = f32(s.defense + R.get_defence(state, u) * 0.01)
    s.attack = f32(s.attack + R.get_attack(state, u) * 0.01)
    m = R.get_movement(state, u) - 1
    s.movement = f32(s.movement + m + m)
    r = u.data.range - 1
    s.range = f32(s.range + r + r)


# =================================================================================================
# Opinions (OpinionManager, spec 08 §7)
# =================================================================================================
POSITIVE = ("Brave", "Like", "Embassy", "Peaceful", "CommonRelation", "Powerful")
NEGATIVE = ("Threatening", "Aggression", "DifferentRelation", "Weak", "Winning", "Intrusive")


@dataclass
class OpinionState:
    total: float = 0.0
    reasons: Dict[str, float] = field(default_factory=dict)

    def add(self, amount, kind):
        self.reasons[kind] = f32(self.reasons.get(kind, 0.0) + amount)
        self.total = f32(self.total + amount)

    def get(self, kind):
        return self.reasons.get(kind, 0.0)


class OpinionManager:
    """Per-player opinion model. Recomputed lazily: the game marks every player's opinions dirty at the end of
    each command (EndCommandAction), so the first read after a command recomputes them."""

    def __init__(self):
        self.opinions: Dict[int, OpinionState] = {}
        self.clean_at = None
        self.tiles = []
        self.military: Dict[int, MilitaryStats] = {}
        self.ranked = []


def _manager(player) -> OpinionManager:
    m = getattr(player, "opinion_manager", None)
    if m is None:
        m = OpinionManager()
        player.opinion_manager = m
    return m


def win_hate(state, opp, winner, ranked_count):
    """OpinionManager.GetWinHateForPlayer."""
    mode = state.settings.game_mode
    rules = state.settings.rules
    if mode == GameMode.Might:
        return R.count_capitals(state, opp) / ranked_count
    if mode == GameMode.Perfection:
        return state.current_turn / rules.turn_limit if rules.turn_limit else 0.0
    if mode == GameMode.Domination:
        return R.count_capitals(state, winner) / state.player_count
    if mode == GameMode.Glory:
        return float(opp.score // rules.score_limit) if rules.score_limit else 0.0
    return 0.0


def judgement(state, player, opp):
    """OpinionManager.GetJudgementForOpponent."""
    j = 0.0
    for k in state.players:
        if k is player or k is opp:
            continue
        if R.has_war_with(state, player, k):
            if R.has_war_with(state, opp, k):
                j += 2.0
            if R.has_peace_with(opp, k.id):
                j -= 1.0
        elif R.has_peace_with(player, k.id):
            if R.has_war_with(state, opp, k):
                j -= 2.0
            if R.has_peace_with(opp, k.id):
                j += 1.0
    rel = player.relation(opp.id)
    if rel.last_peace_broken_turn > 0:
        j -= LONGSIGHT / (float(state.current_turn - rel.last_peace_broken_turn) + 1.0)
    return min(j, 2.0)


def military_advantage(stats, pid, oid):
    """OpinionManager.GetMilitaryAdvantage."""
    def w(s):
        return f32(s.defense * 9.0 + s.attack * 10.0 + s.movement * 7.0 + s.range * 7.0)
    me = w(stats[pid]) if pid in stats else 0.0
    them = w(stats[oid]) if oid in stats else 0.0
    if them == 0.0 and me == 0.0:
        return 1.0
    return min(2.0, me / max(1.0, them))


def _update_opinion(state, mgr, player, opp):
    """OpinionManager.UpdateOpinion."""
    if player is opp or player.id == NATURE_PLAYER_ID or opp.id == NATURE_PLAYER_ID or not R.is_alive(state, opp):
        return
    if player.relation(opp.id).first_meet < 0 and opp.relation(player.id).last_attack_turn < 0:
        return
    tmp = OpinionState()
    ranked = R.players_sorted_by_rank(state)
    winner = ranked[0]
    w = win_hate(state, opp, winner, float(len(ranked)))
    if winner is not opp and winner is not player and R.has_war_with(state, opp, winner):
        tmp.add(w * w, "Brave")
    if opp in mgr.ranked:
        idx = mgr.ranked.index(opp)
        tmp.add((w * w * 4.0) / (float(idx + 1) * float(idx + 1)), "Winning")
    j = judgement(state, player, opp)
    if j > 0.0:
        tmp.add(j, "CommonRelation")
    if j < 0.0:
        tmp.add(-j, "DifferentRelation")
    last = opp.relation(player.id).last_attack_turn
    fm = player.relation(opp.id).first_meet
    if last < fm:
        last = fm - LONGSIGHT
    t = float(int((state.current_turn - last) - LONGSIGHT)) / LONGSIGHT
    if t <= 0.0:
        tmp.add(t * -2.0, "Aggression")
    else:
        tmp.add(min(t, 2.0) * 0.5, "Peaceful")
    if R.embassy_level(opp, player.id) > 0:
        tmp.add(1.0, "Embassy")
    if R.embassy_level(player, opp.id) > 0:
        tmp.add(1.0, "Embassy")
    for tile in mgr.tiles:
        u = R.visible_unit(state, tile, player.id)
        if u is not None and u.owner == opp.id:
            peace = R.has_peace_with(player, u.owner)
            if tile.owner == player.id:
                tmp.add(0.2 if peace else 1.0, "Threatening")
                if tile.is_city:
                    tmp.add(2.0, "Threatening")
            elif not peace:
                tmp.add(0.5, "Threatening")
        if tile.owner == opp.id:
            tmp.add(0.1, "Intrusive")
    if not opp.auto_play and 2 - player.handicap > 0:
        v = float(2 - player.handicap)
        tmp.add(v + v, "Like")
    adv = military_advantage(mgr.military, player.id, opp.id)
    if adv < 1.0:
        tmp.add(-(adv - 1.0), "Powerful")
    elif adv > 1.0:
        tmp.add(adv - 1.0, "Weak")
    st = state.tile(player.start_tile)
    if st is not None and st.owner == opp.id:
        tmp.add(2.0, "Intrusive")
    final = OpinionState()
    for k in POSITIVE:
        final.add(tmp.get(k), k)
    for k in NEGATIVE:
        final.add(-tmp.get(k), k)
    mgr.opinions[opp.id] = final


def update_opinions(state, player):
    """OpinionManager.UpdateOpinions 0x02751034."""
    mgr = _manager(player)
    key = (state.current_command, len(state.command_stack))
    if mgr.clean_at == key:
        return mgr
    mgr.clean_at = key
    mgr.ranked = R.players_sorted_by_rank(state)
    mgr.tiles = []
    seen = set()
    mgr.military = {}
    for tile in state.map.tiles:
        collect_military_stats(state, mgr.military, tile)
        if tile.get_explored(player.id) and tile.is_city and tile.owner == player.id:
            for t in state.area(tile.coordinates, tile.improvement.border_size, True, True):
                if t.owner == player.id:
                    for t2 in state.area(t.coordinates, 1, True, True):
                        if t2.coordinates not in seen:
                            seen.add(t2.coordinates)
                            mgr.tiles.append(t2)
    alive = peace = 0.0
    for p in state.players:
        if R.is_alive(state, p) and p.id != player.id:
            _update_opinion(state, mgr, player, p)
            alive += 1.0
            if R.has_peace_with(player, p.id):
                peace += 1.0
    denom = max(1.0, alive)
    lowest = None
    for oid, op in mgr.opinions.items():
        if not R.has_peace_with(player, oid):
            op.add(-peace / denom, "Dislike")
        if lowest is None or op.total < lowest.total:
            lowest = op
    if lowest is not None:
        lowest.add(-0.5, "Dislike")
    return mgr


def get_opinion(state, player, opp_id) -> float:
    mgr = update_opinions(state, player)
    op = mgr.opinions.get(opp_id)
    return op.total if op is not None else 0.0


def get_aggression(state, player, other_id) -> int:
    """PlayerExtensions.GetAggression 0x027e785c (v >= 60): (int)(opinion * -1000), truncated."""
    v = f32(get_opinion(state, player, other_id) * -1000.0)
    if v != v:
        return 0
    if v == float("inf"):
        return -2147483648
    return int(v)


# =================================================================================================
# AI state
# =================================================================================================
@dataclass
class Mission:
    type: int            # 0 None, 1 Capture
    tile: object
    score: float


@dataclass
class UnitTarget:
    unit: object
    score: float


@dataclass
class ScoredCommand:
    command: object
    score: float


class AIState:
    def __init__(self):
        self.clear()

    def clear(self):
        """AIState.Clear."""
        self.missions: List[Mission] = []
        self.hit_list: List[UnitTarget] = []
        self.upgradeable_cities = []
        self.blocked_tiles: Dict[tuple, float] = {}
        self.player_military_stats: Dict[int, MilitaryStats] = {}
        self.military_needs = MilitaryStats()
        self.enemy_cities = 0
        self.enemy_population = 0
        self.rough_terrain = 0.0
        self.explored_tiles = 0.0
        self.frozen_tile_count = 0
        self.unit_need = 0.0
        self.units = []
        self.empire_tiles = []
        self.city_tiles = []


def ai_state(player) -> AIState:
    s = getattr(player, "ai_state", None)
    if s is None:
        s = AIState()
        player.ai_state = s
    return s


def stupidity(player) -> int:
    """PlayerState.GetStupidity 0x027b8518."""
    return max(0, 2 - player.handicap) if player.auto_play else 0


def stupid_factor(state, player, c1, c2) -> float:
    """AI.StupidFactor 0x02748360."""
    s = stupidity(player)
    if s == 0:
        return 0.0
    v = float(state.random_hash.value(state.current_command * 1000, c1, c2))
    return f32(f32(v - 0.5) * s * 50.0)


def price_factor(price, player) -> float:
    """AI.getPriceFactor 0x0274eb04."""
    cur = max(float(player.currency), 1.0)
    return f32(1.0 / max(f32(f32(f32(price) / cur) * 0.1 * price), 1.0))


def load_map_data(state, player, ai):
    """AI.PlayerMapData: own units, empire tiles and city tiles in map order."""
    ai.units = [t.unit for t in state.map.tiles if t.unit is not None and t.unit.owner == player.id]
    ai.empire_tiles = [t for t in state.map.tiles if t.owner == player.id]
    ai.city_tiles = [t for t in state.map.tiles if t.owner == player.id and t.is_city]


# =================================================================================================
# Ratings (spec 08 §4)
# =================================================================================================
def rate_battle(state, attacker, defending_tile) -> float:
    """AI.RateBattle 0x027483f4."""
    if attacker.has(UnitAbility.Infiltrate) and defending_tile.is_city and \
            defending_tile.owner not in (0, attacker.owner):
        return 1000.0
    d = defending_tile.unit
    if d is None:
        return 0.0
    r = R.battle_results(state, attacker, d, True, False, need_move=False)
    atk, ret = r.attack_damage, r.retaliation_damage
    score = float(R.full_cost(d) * atk)
    if ret > 0:
        score -= float(R.full_cost(attacker) * ret)
    score = f32(score * 0.05)
    ad = attacker.data
    if atk < d.health:
        if d.data.has(UnitAbility.Poison) and not attacker.has_effect(UnitEffect.Poisoned):
            score -= 5.0
        if attacker.has(UnitAbility.Convert):
            return f32(float(d.data.cost) * 50.0)
    else:
        score += 10.0 + (5.0 if ad.has(UnitAbility.Eat) else 0.0)
        if ad.has(UnitAbility.Poison) and not d.has_effect(UnitEffect.Poisoned):
            score -= 5.0
        if ad.has(UnitAbility.Persist):
            score += 10.0
    if ad.health <= ret:
        score -= 2.0
    atile = state.tile(attacker.coordinates)
    if atk < d.health and atile is not None and atile.is_city:
        score -= 2.0
    if not attacker.has(UnitAbility.Convert) and d.has_follower:
        score -= 20.0
    if ad.has(UnitAbility.Poison) and not d.has_effect(UnitEffect.Poisoned):
        score += float(R.get_defence(state, d))
    owner = state.player(attacker.owner)
    if d.has_effect(UnitEffect.Poisoned) and owner is not None and \
            R.is_resource_visible(state, owner, ResourceType.Spores):
        score += 2.0
        if d.health <= atk and atile is not None and (atile.owner == attacker.owner or atile.is_water):
            score += 5.0
    if attacker.has(UnitAbility.Poison):
        return f32(score)
    if not attacker.has(UnitAbility.Freeze) and atk < 1:
        return f32(score - 10.0)
    return f32(score)


def best_attack_for_position(state, player, tile, unit) -> float:
    """AI.GetBestAttackForPosition 0x0274fef8."""
    best = 0.0
    for c in R.attack_options_at(state, player.id, tile.coordinates, unit.data.range, False, None, False):
        t = state.tile(c)
        if t.unit is None:
            v = 0.0
        else:
            v = rate_battle(state, unit, t) * float(get_aggression(state, player, tile.owner)) * 0.001
        if v > best:
            best = v
    return best


def city_threat_level(state, tile) -> float:
    """AI.GetCityThreatLevel 0x0274e440."""
    if not tile.is_city:
        return 0.0
    owner = tile.owner
    threat = 0.0
    for t in state.area(tile.coordinates, 3, True, False):
        u = t.unit
        if t.get_explored(owner) and u is not None and u.owner != owner:
            if chebyshev(tile.coordinates, t.coordinates) <= R.get_movement(state, u) + (1 if u.has(UnitAbility.Dash) else 0):
                threat = f32(threat + (u.health / R.max_health(u)) * R.get_attack(state, u) * 0.01)
    return threat


def threatened_unguarded_city_count(state, city_tiles) -> int:
    return sum(1 for t in city_tiles if t.unit is None and city_threat_level(state, t) > 0.0)


def can_ally_capture(state, player, tile, ai) -> bool:
    for u in ai.units:
        if chebyshev(u.coordinates, tile.coordinates) <= 1 and u.can_move() and \
                R.can_capture(state, u, tile, True, False):
            return True
    return False


def position_score_for_missions(state, player, tile, unit, ai) -> float:
    """AI.GetPositionScoreForMissions."""
    s = 0.0
    for m in ai.missions:
        if m.type == 1 and not R.can_capture(state, unit, m.tile, True, False):
            continue
        d = max(1, abs(tile.x - m.tile.x) + abs(tile.y - m.tile.y))
        s = s + (m.score if m.tile is tile else 0.0) + m.score / d
    return s


def position_score_for_improvement(state, player, tile, unit, hate, ai) -> float:
    """AI.GetPositionScoreForImprovement 0x02750378."""
    s = 0.0
    if tile.is_city:
        if tile.owner == player.id:
            threat = city_threat_level(state, tile)
            s = -10.0
            if threat > 0.0:
                guard = threatened_unguarded_city_count(state, ai.city_tiles) * 2 + 2
                urgent = (not R.can_city_support_unit(state, tile.coordinates)) or player.currency <= guard
                mh = R.max_health(unit)
                hp_part = unit.health // mh if mh else 0
                bonus = R.get_defence_bonus(state, unit)
                def_part = R.get_defence(state, unit) // bonus if bonus else 0
                if urgent:
                    s = 300.0
                else:
                    s = fdiv(float(len(ai.units)), float(len(ai.city_tiles))) + float(player.currency // guard) * -10.0
                s = (float(hp_part) - 5.0 + float(def_part - 20)) * 0.2 + 0.0 + s
        else:
            if not R.can_capture(state, unit, tile, True, False) and can_ally_capture(state, player, tile, ai):
                s = -50.0
            else:
                s = float(hate) * 0.1 + 0.0
    imp = tile.improvement
    if imp is not None and imp.data.has(ImprovementAbility.Poison) and \
            not DATA.tribes[player.tribe].has(TribeAbility.PoisonResist):
        s -= 20.0
        if not unit.has_effect(UnitEffect.Poisoned):
            s -= 50.0
        if unit.health <= 20:
            s -= 100.0
    return s


def is_detecting_hidden(state, unit) -> bool:
    return any(t.unit is not None and R.is_invisible(state, t.unit, unit.owner) for t in state.neighbors(unit.coordinates))


def rate_position(state, player, unit, tile, can_attack) -> float:
    """AI.RatePosition 0x02747838."""
    ai = ai_state(player)
    if tile.owner != 0 and R.has_peace_with(player, tile.owner) and get_opinion(state, player, tile.owner) < 0.0:
        return -1000.0
    score = 0.0
    if can_attack:
        score = best_attack_for_position(state, player, tile, unit) + 0.0
    freezer = unit.has(UnitAbility.AutoFreeze) or unit.has(UnitAbility.FreezeArea)
    k = 1.0
    if can_attack:
        k = 0.099999964 if unit.has(UnitAbility.Escape) else 0.7
    danger = 0.0
    enemies = 0
    for n in state.area(tile.coordinates, 1, True, False):
        if not n.get_explored(player.id):
            score += 2.0
            continue
        nu = R.visible_unit(state, n, player.id)
        if nu is None:
            continue
        if nu.owner == player.id or R.has_peace_with(player, nu.owner):
            if is_detecting_hidden(state, nu):
                score += 20.0
        else:
            enemies += 1
            danger -= k * rate_battle(state, nu, tile)
            if nu.has(UnitAbility.FreezeArea) and not unit.has(UnitAbility.Dash) and \
                    not unit.has_effect(UnitEffect.Invisible):
                score -= 30.0
            if freezer and R.is_freezable(state, n, player, False):
                score += 5.0
            if nu.has(UnitAbility.Convert):
                score += -20.0 + 10.0 if can_attack else -20.0
    if unit.has_effect(UnitEffect.Invisible):
        score -= float(enemies * 3)
    elif enemies > 0:
        score += danger / enemies
    missions = position_score_for_missions(state, player, tile, unit, ai)
    hate = 0
    if tile.owner != 0 and tile.owner != player.id and not R.has_peace_with(player, tile.owner):
        hate = get_aggression(state, player, tile.owner)
    score += missions
    if tile.improvement is not None:
        score += position_score_for_improvement(state, player, tile, unit, hate, ai)
    if tile.has_effect(TileEffect.Tentacle):
        from .actions import tentacle_owner
        tt = tentacle_owner(state, tile, player)
        if tt is not None:
            r = R.battle_results(state, tt.unit, unit, True, False, need_move=False)
            score -= float(r.attack_damage << 1)
            if r.attack_damage > unit.health:
                score -= 100.0
    if unit.has(UnitAbility.Skate) and tile.terrain != Terrain.Ice:
        score -= 20.0
    if unit.has(UnitAbility.Amphibious) and tile.is_land and not tile.has_effect(TileEffect.Flooded):
        score -= 10.0
    if hate < 0:
        score += score * float(-((-hate) // 1000))
    return f32(score + stupid_factor(state, player, tile.x, tile.y))


# =================================================================================================
# Situation analysis (spec 08 §3)
# =================================================================================================
def make_missions_for_city(state, tile, player, ai):
    """AI.MakeMissionsForCity 0x027471b0."""
    owner = tile.owner
    if owner == 0:
        if tile.unit is None:
            ai.missions.append(Mission(1, tile, 50.0))
        return
    if owner != player.id:
        if R.has_peace_with(player, owner):
            return
        if get_opinion(state, player, owner) < 0.0:
            ai.enemy_cities += 1
            ai.enemy_population += min(tile.improvement.population, 5)
        factor = 0.06 if (tile.unit is None or tile.unit.owner == player.id) else 0.005
        ai.missions.append(Mission(1, tile, f32(float(get_aggression(state, player, owner)) * factor)))
        return
    if tile.unit is None or tile.unit.owner == owner:
        return
    ai.missions.append(Mission(0, tile, 200.0))


def update_hitlist_for_unit(state, tile, player, ai):
    """AI.UpdateHitlistForUnit 0x027474d4."""
    e = tile.unit
    if tile.is_city:
        score = 100.0 if tile.owner == player.id else (15.0 if tile.owner != 0 else 20.0)
    else:
        score = 20.0 if tile.has_improvement(ImprovementType.Ruin) else 0.0
    reach = e.data.range + (R.get_movement(state, e) if e.has(UnitAbility.Dash) else 0)
    best = 0.0
    for c in R.attack_options(state, e, rng=reach):
        t = state.tile(c)
        if t.unit is not None and t.unit.owner == player.id:
            v = rate_battle(state, e, t)
            if best < v:
                best = v
    moves = R.move_options(state, e)
    score += best / 5.0
    for c in moves:
        t = state.tile(c)
        if t.is_city:
            if t.owner == player.id:
                score += 30.0
            elif t.owner == 0:
                score += 10.0
    if score > 0.0:
        ai.hit_list.append(UnitTarget(e, f32(score)))


def can_city_be_upgraded(state, city) -> bool:
    """TileData.CanCityBeUpgraded 0x027a7728, including its per-turn cache (keyed on CurrentTurn plus the
    action-stack size, so it goes stale within a turn exactly as in the game)."""
    imp = city.improvement
    if imp is None or imp.type != ImprovementType.City:
        return False
    key = len(state.action_stack) + state.current_turn
    if city.last_population_check <= key:
        city.available_population = 0
        owner = state.player(city.owner)
        limited: Dict[int, int] = {}
        if owner is not None:
            unlocked = DATA.unlocked_improvements(owner)
            for t in state.area(city.coordinates, imp.border_size, True, False):
                if t.improvement is not None or t.ruling_city != city.coordinates:
                    continue
                for i in unlocked:
                    d = DATA.improvements[i]
                    if R.can_build(state, t, owner, d):
                        pop = population_at(state, t, d)
                        if d.has(ImprovementAbility.Limited):
                            if limited.get(i, 0) < pop:
                                limited[i] = pop
                        else:
                            city.available_population += pop
        for v in limited.values():
            city.available_population += v
        city.last_population_check = key + 1
    return city.population_needed_to_upgrade() <= city.available_population


def population_at(state, tile, data) -> int:
    """ActionUtils.GetPopulationAt 0x0274f8f0."""
    pop = data.population_reward
    return pop + sum(g.population for g in data.growth_rewards) * R.adjacency_bonus(state, tile, data)


def manual_improvements_for_resource(resource):
    """GameLogicData.GetImprovementForResource 0x0280972c: all improvements requiring the resource."""
    return [d for d in DATA.improvements.values() if any(r.resource == resource for r in d.terrain_requirements)]


def adjust_military_needs(state, player, ai):
    """AI.AdjustMilitaryNeeds 0x02747ec0."""
    needs = ai.military_needs
    mine = MilitaryStats()
    for oid, s in ai.player_military_stats.items():
        if oid == player.id:
            mine = s
            continue
        o = state.player(oid)
        w = 0.0 if R.has_peace_with(player, oid) else 1.0
        if R.has_war_with(state, player, o):
            w = 2.0
        needs.movement = f32(needs.movement + w * max(0.0, s.range))
        needs.range = f32(needs.range + w * max(0.0, s.defense) * 0.5)
        needs.attack = f32(needs.attack + w * max(0.0, s.defense))
        needs.defense = f32(needs.defense + w * max(0.0, s.movement))
        needs.defense = f32(needs.defense + w * max(0.0, s.attack) * 0.25)
    needs.movement -= mine.movement
    needs.range -= mine.range
    needs.defense -= mine.defense
    needs.attack -= mine.attack
    needs.update_normal()


def analyze_situation(state, player):
    """AI.AnalyzeSituation 0x027462c0 (run on every GetMove)."""
    ai = ai_state(player)
    units, empire, cities = ai.units, ai.empire_tiles, ai.city_tiles
    ai.clear()
    ai.units, ai.empire_tiles, ai.city_tiles = units, empire, cities
    if player.id == NATURE_PLAYER_ID:
        return ai
    frontier = []
    rough = explored = 0
    for tile in state.map.tiles:
        if not tile.get_explored(player.id):
            continue
        ai.explored_tiles += 1.0
        if tile.terrain in (Terrain.Mountain, Terrain.Forest):
            rough += 1
        if R.can_be_accessed_by_player(state, tile, player):
            r = 2 if tile.terrain == Terrain.Mountain else 1
            n = sum(1 for t in state.area(tile.coordinates, r, True, False) if not t.get_explored(player.id))
            if n > 1:
                frontier.append(Mission(0, tile, float(n * 5)))
        if tile.has_improvement(ImprovementType.Ruin) and tile.unit is None:
            ai.missions.append(Mission(0, tile, 30.0))
        if tile.is_city:
            make_missions_for_city(state, tile, player, ai)
            if can_city_be_upgraded(state, tile):
                ai.upgradeable_cities.append(tile.coordinates)
        if tile.resource is not None and R.is_resource_visible(state, player, tile.resource):
            unlocked = DATA.unlocked_improvements(player)
            for d in manual_improvements_for_resource(tile.resource):
                if d.has(ImprovementAbility.Manual) and d.type in unlocked:
                    ai.missions.append(Mission(0, tile, 30.0))
        explored += 1
        if tile.unit is not None:
            collect_military_stats(state, ai.player_military_stats, tile)
            if tile.unit.owner == player.id:
                for n in state.neighbors(tile.coordinates):
                    v = rate_position(state, player, tile.unit, n, False)
                    ai.blocked_tiles[n.coordinates] = f32(ai.blocked_tiles.get(n.coordinates, 0.0) + v + v)
            else:
                update_hitlist_for_unit(state, tile, player, ai)
    sort_list_desc_by(frontier, lambda m: m.score)
    keep = max(1, len(ai.city_tiles) * 3)
    ai.missions.extend(frontier[:keep])
    ai.rough_terrain = fdiv(float(rough), float(explored))
    adjust_military_needs(state, player, ai)
    for i, m in enumerate(ai.missions):
        m.score = f32(m.score + stupid_factor(state, player, 501 + i, 0))
    base = 501 + len(ai.missions)
    for j, h in enumerate(ai.hit_list):
        h.score = f32(h.score + stupid_factor(state, player, base + j, 0))
    sort_list_desc_by(ai.missions, lambda m: m.score)
    sort_list_desc_by(ai.hit_list, lambda h: h.score)
    return ai


# =================================================================================================
# Unit decisions (spec 08 §4)
# =================================================================================================
def can_perform_any_ability(state, u) -> bool:
    """UnitDataExtensions.CanPerformAnyAbility 0x027efec4."""
    if R.can_recover(state, u):
        return True
    tile = state.tile(u.coordinates)
    if R.can_heal_others(state, u) and R.heal_options(state, tile, u.owner):
        return True
    if R.can_be_promoted(state, u) or R.can_freeze_area(state, u, 1) or R.can_break_ice(state, u) \
            or R.can_explode(state, u):
        return True
    p = state.player(u.owner)
    if p is not None and DATA.has_player_ability(p, PlayerAbility.Disband) and not u.moved and not u.attacked:
        return True
    if u.has(UnitAbility.Grow) or p is None:
        return False
    return any(p.currency >= DATA.units[x].cost for x in DATA.unlocked_upgrades_for_unit(p, state, u.type))


def can_perform_any_action(state, u) -> bool:
    """UnitDataExtensions.CanPerformAnyAction 0x027e719c."""
    if can_perform_any_ability(state, u):
        return True
    if u.attacked:
        dash = False
    elif u.moved:
        dash = u.has(UnitAbility.Dash)
    else:
        return True
    if u.moved and not dash and not R.can_be_promoted(state, u):
        return False
    if u.moved:
        return len(R.attack_options(state, u)) > 0
    return True


def add_attack_options(state, player, unit, current, cmds):
    """AI.AddAttackOptions 0x027487d0."""
    ai = ai_state(player)
    for c in R.attack_options(state, unit):
        t = state.tile(c)
        score = rate_battle(state, unit, t)
        d = t.unit
        for h in ai.hit_list:
            if h.unit is d:
                score += h.score
        if d is not None:
            r = R.battle_results(state, unit, d, True, False)
            if r.move_to_defeated_tile:
                score += (rate_position(state, player, unit, t, False) - current) * 0.3
        if score > 0.0:
            agg = None
            if d is not None:
                agg = get_aggression(state, player, d.owner)
            elif unit.has(UnitAbility.Infiltrate) and t.is_city and t.owner not in (0, player.id):
                agg = get_aggression(state, player, t.owner)
            if agg is not None:
                score = score + score * float(agg) * 0.001
        if score > 0.0:
            cmds.append(ScoredCommand(C.AttackCommand(player.id, unit.id, unit.coordinates, c), f32(score)))


def add_unit_move_options(state, player, unit, tile, current, cmds):
    """AI.AddUnitMoveOptions 0x02748c34."""
    cmds.append(ScoredCommand(C.StayCommand(player.id, unit.coordinates), f32(current * 0.8)))
    can_attack = unit.can_attack()
    for c in R.move_options(state, unit, R.get_movement(state, unit)):
        dest = state.tile(c)
        score = rate_position(state, player, unit, dest, can_attack)
        if unit.data.has(UnitAbility.Carry) and tile.is_water and not dest.is_water:
            score += float(unit.data.cost) * -10.0
        cmds.append(ScoredCommand(C.MoveCommand(player.id, unit.id, unit.coordinates, c), f32(score + 5.0)))


def add_unit_action_options(state, player, unit, tile, current, cmds):
    """AI.AddUnitActionOptions 0x02749030."""
    ai = ai_state(player)
    for cmd in L.unit_actions(state, player, tile, False):
        t = type(cmd)
        if t is C.CaptureCommand:
            agg = get_aggression(state, player, tile.owner)
            cmds.append(ScoredCommand(cmd, float(int(agg / 2) + 400)))
        elif t is C.ExamineRuinsCommand:
            cmds.append(ScoredCommand(cmd, 500.0))
        elif t is C.RecoverCommand:
            amount = R.unit_heal_amount(state, unit, tile)
            cmds.append(ScoredCommand(cmd, f32(amount * 0.1 + current)))
        elif t is C.HealOthersCommand:
            s = 0.0
            for h in R.heal_options(state, tile, unit.owner, False):
                s += R.unit_heal_amount(state, h.unit, h) * 0.1
            if s > 0.0:
                cmds.append(ScoredCommand(cmd, f32(s * 50.0)))
        elif t is C.PromoteCommand:
            cmds.append(ScoredCommand(cmd, 5000.0))
        elif t is C.FreezeAreaCommand:
            n = sum(1 for x in state.area(unit.coordinates, 1, True, True) if R.is_freezable(state, x, player))
            cmds.append(ScoredCommand(cmd, float(n * 50)))
        elif t is C.BreakIceCommand:
            if player.tribe != TribeType.Polaris:
                n = sum(1 for x in state.area(unit.coordinates, 1, True, False)
                        if R.has_breakable_ice(state, x, player.id))
                cmds.append(ScoredCommand(cmd, float(n * 50)))
        elif t is C.ExplodeCommand:
            s = ai.blocked_tiles.get(tile.coordinates, 0.0) + 0.0 if tile.is_water else 0.0
            if unit.has_leader:
                s -= 1.0
            if unit.has_follower:
                s -= 2.0
            if tile.resource != ResourceType.Spores:
                s += 2.0
            for x in state.area(unit.coordinates, 1, True, False):
                d = R.visible_unit(state, x, player.id)
                if d is not None and d.owner != unit.owner:
                    r = R.battle_results(state, unit, d, True, False, need_move=False)
                    s += (r.attack_damage / R.max_health(d)) * float(d.data.cost)
            if s > 0.0:
                s -= (unit.health / R.max_health(unit)) * float(unit.data.cost)
                if s > 0.0:
                    cmds.append(ScoredCommand(cmd, f32(s * 100.0)))
        elif t in (C.BoostCommand, C.SwarmCommand):
            n = len(R.boost_options(state, tile, player.id))
            if n > 0:
                cmds.append(ScoredCommand(cmd, float(n * 50)))
        elif t is C.BuildCommand:
            s = improvement_score(state, DATA.improvements[cmd.improvement], tile, player)
            if s > 0.0:
                cmds.append(ScoredCommand(cmd, f32(s * 10.0)))


def pick_best_possible_command(state, cmds, player):
    """AI.PickBestPossibleCommand 0x0274a524: add noise, unstable sort descending, return the top command if
    it is valid, else None (star saving)."""
    if not cmds:
        return None
    for i, sc in enumerate(cmds):
        sc.score = f32(sc.score + stupid_factor(state, player, 101 + i, 0))
    sort_list_desc_by(cmds, lambda sc: sc.score)
    best = cmds[0].command
    return best if best.is_valid(state)[0] else None


def best_unit_move(state, unit, player):
    """AI.GetBestUnitMove 0x02745928."""
    tile = state.tile(unit.coordinates)
    current = rate_position(state, player, unit, tile, False)
    cmds: List[ScoredCommand] = []
    if unit.can_attack():
        add_attack_options(state, player, unit, current, cmds)
    if unit.can_move():
        add_unit_move_options(state, player, unit, tile, current, cmds)
    add_unit_action_options(state, player, unit, tile, current, cmds)
    return pick_best_possible_command(state, cmds, player)


# =================================================================================================
# Empire decisions (spec 08 §5)
# =================================================================================================
@dataclass
class UnitStats:
    defence: float = 0.0
    attack: float = 0.0
    movement: float = 0.0
    range: float = 0.0
    abilities: Dict[int, float] = field(default_factory=dict)


def tribe_has_unit_ability(tribe, ability) -> bool:
    """TribeDataExtensions.HasUnitAbility 0x027eee1c."""
    for t in DATA.all_tech_for_tribe(tribe):
        for u in DATA.techs[t].unit_unlocks:
            if DATA.units[DATA.unit_override(u, tribe)].has(ability):
                return True
    return False


def desired_unit_stats(state, player, tile) -> UnitStats:
    """AI.GetDesiredUnitStats 0x0274dd70."""
    ai = ai_state(player)
    us = UnitStats()
    if tile is not None and tribe_has_unit_ability(player.tribe, UnitAbility.Freeze):
        fa = 0
        ice = 0
        for t in state.area(tile.coordinates, 3, True, True):
            if not t.get_explored(player.id):
                continue
            if (t.climate != player.climate and t.owner == 0) or t.is_water:
                fa += 2
            if t.unit is not None and t.unit.owner == player.id and t.unit.has(UnitAbility.FreezeArea):
                fa -= 80
            if t.terrain == Terrain.Ice:
                ice += 1
        us.abilities[UnitAbility.FreezeArea] = float(fa)
        us.abilities[UnitAbility.Skate] = float(ice * 5)
    needs = ai.military_needs
    if needs.normalized is None:
        needs.update_normal()
    n = needs.normalized
    dA, dD, dM, dR = n.attack * 20.0, n.defense * 20.0, n.movement * 20.0, n.range * 20.0
    us.attack, us.defence, us.movement, us.range = dA, dD, dM, dR
    for a, v in ((UnitAbility.Dash, 0.5 * dA), (UnitAbility.Fortify, 0.5 * dD), (UnitAbility.Escape, 0.5 * dM),
                 (UnitAbility.Tentacles, dD), (UnitAbility.Creep, dM), (UnitAbility.Swarm, 2.0 * dM),
                 (UnitAbility.Poison, dA), (UnitAbility.Stomp, dA), (UnitAbility.DoubleAttack, dA),
                 (UnitAbility.Splash, dR)):
        us.abilities[a] = f32(v)
    infiltrators = sum(1 for u in ai.units if u.has(UnitAbility.Infiltrate))
    us.abilities[UnitAbility.Infiltrate] = f32((ai.enemy_population * 0.2) / (infiltrators + 1.0))
    return us


def build_unit_score(state, player, unit_data, desired: UnitStats, tile) -> float:
    """AI.GetBuildUnitScore 0x0274e6bc."""
    ai = ai_state(player)
    s = (desired.attack * unit_data.attack * 0.1 + desired.defence * unit_data.defence * 0.1 +
         desired.movement * unit_data.movement + desired.range * unit_data.range)
    for a, w in desired.abilities.items():
        if unit_data.has(a):
            s += w
    if tile is not None:
        from .state import UnitState
        hypo = UnitState(id=0, owner=player.id, type=unit_data.type, coordinates=tile.coordinates,
                         home=None if unit_data.has(UnitAbility.Independent) else tile.coordinates,
                         health=unit_data.health, created_turn=state.current_turn, moved=False, attacked=False)
        s += rate_position(state, player, hypo, tile, False) * 0.5
    return f32(s + ai.unit_need * 20.0)


def connection_score(state, player, coords, rng) -> float:
    """AI.GetConnectionScore 0x0274f6ac."""
    total = 0.0
    any_connected = False
    for t in state.area(coords, rng, True, False):
        if t.is_city and t.owner == player.id:
            connected = R.is_connected(t) or t.coordinates == player.start_tile
            any_connected = any_connected or connected
            total += 1.0 + (0.5 if (not R.is_connected(t) and t.coordinates != player.start_tile) else 0.0)
    return (1.0 if any_connected else 0.1) * 5.0 * total * total


def improvement_ability_score(state, player, data, tile) -> float:
    """AI.GetImprovementAbilityScore 0x0274f280."""
    ai = ai_state(player)
    s = 0.0
    algae = False
    for c in data.creates:
        if c.resource:
            s += 20.0
        algae = algae or c.effect == TileEffect.Algae
    if data.has(ImprovementAbility.Embark) or data.has(ImprovementAbility.Bridge) or algae:
        if tile.coordinates in ai.blocked_tiles:
            s += ai.blocked_tiles[tile.coordinates]
    if data.has(ImprovementAbility.Network):
        s += connection_score(state, player, tile.coordinates, data.range)
    return s


def improvement_score(state, data, tile, player) -> float:
    """AI.GetImprovementScore 0x0274ad60."""
    ai = ai_state(player)
    if not R.can_build(state, tile, player, data):
        return 0.0
    pop = data.population_reward
    if data.has(ImprovementAbility.Patina):
        pop += R.max_level(state, data, player) * sum(g.population for g in data.growth_rewards)
    s = float(pop * 25) + float(data.currency_reward << 1) + float(data.work * 20)
    unit = next((c.unit for c in data.creates if c.unit), None)
    if unit:
        s += build_unit_score(state, player, DATA.units[unit], desired_unit_stats(state, player, tile), tile)
    if data.adjacency_improvements:
        adj = R.adjacency_bonus(state, tile, data)
        if any(r.improvement == ImprovementType.PolarisClimate for r in data.adjacency_improvements):
            adj += ai.frozen_tile_count // 20
        growth = sum(g.population for g in data.growth_rewards)
        s += float(adj * 20 * growth) + float(adj * 20 * data.work)
    if tile.ruling_city is not None:
        city = state.tile(tile.ruling_city)
        imp = city.improvement
        if imp is not None and imp.type == ImprovementType.City and imp.level < pop + imp.xp:
            s += float(200 // max(data.cost, 1))
        if data.is_route_opener:
            blocked = any(n.improvement is not None and n.improvement.data.is_route_opener
                          for n in state.area(city.coordinates, 1, True, False))
            if not blocked:
                if not R.is_connected(city):
                    s += 30.0
                if city.coordinates == player.start_tile and player.cities > 1:
                    s += 80.0
    if state.settings.game_mode == GameMode.Perfection:
        s += data.score_reward / 10.0
    s += improvement_ability_score(state, player, data, tile)
    if data.type != ImprovementType.Road:
        res = R.get_resource(state, tile, player.id)
        if res is not None and not any(r.resource == res for r in data.terrain_requirements):
            s *= 0.5
    return f32(s)


def tech_that_unlocks_terrain(terrain):
    for t in DATA.techs.values():
        if terrain in t.movement_unlocks:
            return t.type
    return None


def tech_that_unlocks_improvement(imp, tribe):
    original = imp
    for a, b in DATA.tribes[tribe].improvement_overrides.items():
        if b == imp:
            original = a
    for t in DATA.techs.values():
        if original in t.improvement_unlocks:
            return t.type
    return None


def check_for_tech_needs(state, player):
    """AI.CheckForTechNeeds 0x0274b4c0."""
    needed: Dict[int, int] = {}
    unconnected = field_forest = 0
    unlocked = DATA.unlocked_improvements(player)
    for tile in state.map.tiles:
        if not tile.get_explored(player.id):
            continue
        if tile.owner == player.id:
            if tile.is_city and not R.is_connected(tile):
                unconnected += 1
            if tile.terrain in (Terrain.Forest, Terrain.Field):
                field_forest += 1
        if not R.can_be_accessed_by_player(state, tile, player):
            t = tech_that_unlocks_terrain(tile.terrain)
            if t is not None:
                needed[t] = needed.get(t, 0) + 1
        if tile.resource is not None and R.is_resource_visible(state, player, tile.resource):
            for d in manual_improvements_for_resource(tile.resource):
                if d.has(ImprovementAbility.Freelance) and d.type not in unlocked:
                    t = tech_that_unlocks_improvement(d.type, player.tribe)
                    if t is not None:
                        needed[t] = needed.get(t, 0) + 5
    if field_forest >= 1:
        needed[TechType.Roads] = field_forest + field_forest * unconnected
    return needed


def can_tech_upgrade_city(city, tech) -> bool:
    """TileData.CanTechUpgradeCity 0x027a7650."""
    if tech not in city.upgrade_tech:
        return False
    return float(city.population_needed_to_upgrade()) < city.upgrade_tech[tech]


def add_possible_research_commands(state, player, needed, cmds):
    """AI.AddPossibleResearchCommands 0x0274b7f4."""
    ai = ai_state(player)
    for t in ai.empire_tiles:
        t.upgrade_tech = {}
    desired = desired_unit_stats(state, player, None)
    for tech in DATA.unlockable_tech(player):
        td = DATA.techs[tech]
        score = float(needed[tech] * 3) if tech in needed else 0.0
        units = 0.0
        for u in td.unit_unlocks:
            units += build_unit_score(state, player, DATA.units[u], desired, None) * float(player.cities)
        score += units
        for i in td.improvement_unlocks:
            data = DATA.improvements[i]
            total = 0.0
            if not data.hidden:
                for t in ai.empire_tiles:
                    v = improvement_score(state, data, t, player)
                    if v != 0.0:
                        total += v
                        pop = population_at(state, t, data)
                        if t.ruling_city is not None and fdiv(float(data.cost), float(pop)) < 5.0:
                            city = state.tile(t.ruling_city)
                            city.upgrade_tech[tech] = f32(city.upgrade_tech.get(tech, 0.0) + float(pop))
            if data.has(ImprovementAbility.Limited):
                total *= float(len(ai.city_tiles))
            score += total / 5.0
        score += float(len(td.ability_unlocks) * 5)
        for c in ai.city_tiles:
            if can_tech_upgrade_city(c, tech):
                score += 20.0
        score = f32(score * price_factor(DATA.tech_price(tech, player), player))
        cmds.append(ScoredCommand(C.ResearchCommand(player.id, tech), score))


def add_possible_train_unit_commands(state, player, cmds):
    """AI.AddPossibleTrainUnitCommands 0x0274c118."""
    for tile in state.map.tiles:
        if not tile.get_explored(player.id):
            continue
        trains = L.trainable_units(state, player, tile, False)
        desired = desired_unit_stats(state, player, tile)
        if trains:
            threat = city_threat_level(state, tile)
            bonus = 0.0
            if tile.owner == player.id and threat > 0.0:
                bonus = 100.0
                desired.defence = desired.defence + threat * 20.0
            for cmd in trains:
                ud = DATA.units[cmd.unit_type]
                s = build_unit_score(state, player, ud, desired, tile)
                b = bonus if cmd.is_valid(state)[0] else 0.0
                v = f32((s + b) * price_factor(ud.cost, player))
                if v > 0.0:
                    cmds.append(ScoredCommand(cmd, v))
        if tile.unit is not None and tile.unit.owner == player.id:
            base = tile.unit.type
            for cmd in L.unit_actions(state, player, tile, False):
                if type(cmd) is not C.UpgradeCommand:
                    continue
                for up in DATA.unlocked_upgrades_for_unit(player, state, base):
                    ud = DATA.units[up]
                    v = f32(build_unit_score(state, player, ud, desired, tile) * price_factor(ud.cost, player))
                    cmds.append(ScoredCommand(cmd, v))


def add_possible_improvement_commands(state, player, cmds):
    """AI.AddPossibleImprovementCommands 0x0274cb90."""
    ai = ai_state(player)
    for tile in ai.empire_tiles:
        if tile.improvement is not None:
            continue
        for cmd in L.buildable_improvements(state, player, tile, True):
            data = DATA.improvements[cmd.improvement]
            s = improvement_score(state, data, tile, player)
            growth = sum(g.population for g in data.growth_rewards)
            if (s > 0.0 and data.population_reward >= 1) or growth > 0:
                city = state.tile(tile.ruling_city) if tile.ruling_city is not None else None
                if city is not None and city.coordinates in ai.upgradeable_cities and city.is_city:
                    need = city.population_needed_to_upgrade()
                    if need > 0:
                        s += fdiv(float(growth + data.population_reward), float(data.cost)) * float(140 // need)
            s = f32(s * price_factor(data.cost, player))
            if s > 1.0:
                cmds.append(ScoredCommand(cmd, s))


def embassy_score(state, player, opp_id) -> float:
    """AI.GetEmbassyScore 0x0274edd4."""
    income = DATA.diplomacy["embassyIncome"]
    pf = price_factor(R.embassy_cost(state, player), player)
    agg = get_aggression(state, player, opp_id)
    base = float(income * 5) if R.has_peace_with(player, opp_id) else 0.0
    if agg < 5001 and not R.has_war_with(state, player, state.player(opp_id)):
        return f32(base + pf * float(income) + float(agg) * -0.001)
    return 0.0


def add_possible_diplomacy_commands(state, player, cmds):
    """AI.AddPossibleDiplomacyCommands 0x0274d188."""
    found = []
    for oid in player.known_players:
        found.extend(L.diplomacy_commands(state, player, oid, False))
    for cmd in found:
        t = type(cmd)
        if t is C.EstablishEmbassyCommand:
            s = embassy_score(state, player, cmd.opponent_id)
            if s > 0.0:
                cmds.append(ScoredCommand(cmd, s))
        elif t is C.PeaceTreatyCommand:
            x, y = cmd.coords if cmd.coords is not None else (0, 0)
            r = float(state.random_hash.range_float(0.0, 1.0, x, y, state.current_command))
            if r * get_opinion(state, player, cmd.opponent_id) > LOVE_LIMIT:
                cmds.append(ScoredCommand(cmd, 1000.0))
        elif t is C.BreakPeaceCommand:
            op = get_opinion(state, player, cmd.opponent_id)
            if op < BREAK_PEACE_LIMIT:
                inside = sum(1 for tl in state.map.tiles if tl.owner == cmd.opponent_id and tl.unit is not None
                             and tl.unit.owner == player.id)
                s = op * -500.0 - float(inside * 200)
                if s > 0.0:
                    cmds.append(ScoredCommand(cmd, f32(s)))


def city_potential(state, city, player) -> int:
    """MapDataExtensions.GetCityPotential 0x027c3cec."""
    imp = city.improvement
    if imp is None or imp.type != ImprovementType.City:
        return 0
    v = imp.level * 10
    for t in state.area(city.coordinates, imp.border_size, True, True):
        if R.get_resource(state, t, player.id) is not None and t.improvement is None:
            v += 10
    return v


def add_possible_road_building_commands(state, player, cmds):
    """AI.AddPossibleRoadBuildingCommands 0x0274d864."""
    ai = ai_state(player)
    start = state.tile(player.start_tile)
    if start is None:
        return
    road_unlocked = ImprovementType.Road in DATA.unlocked_improvements(player)
    for city in ai.city_tiles:
        if R.is_connected(city):
            continue
        s = R.PathSettings(unit=None, player=player, allowed_terrain=[Terrain.Forest, Terrain.Field],
                           port_required_for_water=True, allow_occupied=True, allow_enemy_tiles=False,
                           allow_allies_tiles=False, follow_transport_paths=True, allow_old_routes=False)
        route = R.get_path(state, start.coordinates, city.coordinates, 1000, settings=s)
        if not route:
            continue
        route = [c for c in route if not state.tile(c).road_present]
        pot = city_potential(state, city, player)
        if route and road_unlocked:
            score = f32(float(pot) / float(len(route)))
            for c in route:
                cmds.append(ScoredCommand(C.BuildCommand(player.id, ImprovementType.Road, c), score))


def get_tile_commands(state, player, specific=None):
    """AI.GetTileCommands 0x02745c28."""
    ai = ai_state(player)
    cmds: List[ScoredCommand] = []
    needed = check_for_tech_needs(state, player)
    add_possible_research_commands(state, player, needed, cmds)
    explore_need = max(0.0, (float(player.cities * 20 + 25) - ai.explored_tiles) / 10.0)
    need = (explore_need + len(ai.hit_list) + len(ai.missions) - len(ai.units)) / 3.0 + 1.0
    ai.unit_need = f32(need + need if need < 0.0 else need)
    ai.frozen_tile_count = sum(1 for t in state.map.tiles if t.owner == player.id and t.terrain == Terrain.Ice)
    add_possible_train_unit_commands(state, player, cmds)
    add_possible_improvement_commands(state, player, cmds)
    add_possible_diplomacy_commands(state, player, cmds)
    add_possible_road_building_commands(state, player, cmds)
    if specific is not None:
        cmds = [c for c in cmds if c.command.type == specific]
    return pick_best_possible_command(state, cmds, player)


# =================================================================================================
# Entry points
# =================================================================================================
def end_command(state, player):
    """AI.EndCommand: EndMatch in the final turn, else EndTurn."""
    if state.state == GameStateState.FinalTurn:
        return C.EndTurnCommand(player.id)     # EndMatchCommand is not modelled; the env stops at FinalTurn.
    return C.EndTurnCommand(player.id)


def get_move(state, player, specific=None):
    """AI.GetMove 0x02745098."""
    if state.state == GameStateState.FinalTurn or player.handicap == -1:
        return end_command(state, player)
    ai = ai_state(player)
    load_map_data(state, player, ai)
    analyze_situation(state, player)
    for u in list(ai.units):
        if (u.data.range > 1 or u.has(UnitAbility.Surprise)) and can_perform_any_action(state, u):
            cmd = best_unit_move(state, u, player)
            if cmd is not None:
                return cmd
    for u in list(ai.units):
        if can_perform_any_action(state, u):
            cmd = best_unit_move(state, u, player)
            if cmd is not None:
                return cmd
    cmd = get_tile_commands(state, player, specific)
    return cmd if cmd is not None else end_command(state, player)


def choose_city_reward(state, tile, rewards):
    """AI.ChooseCityReward 0x0274fa60."""
    from .enums import CityReward
    h = state.random_hash.get_hash(tile.x, tile.y, state.current_command)
    if CityReward.BorderGrowth in rewards:
        return CityReward.BorderGrowth
    if CityReward.SuperUnit in rewards:
        return CityReward.SuperUnit
    return rewards[(h & 0xFFFFFFFF) >> 31]


def should_accept_peace(state, player, opp_id) -> bool:
    """AI.ShouldAcceptPeace 0x0274fe38."""
    return get_opinion(state, player, opp_id) > LOVE_LIMIT


def trigger_command(state, player):
    """CommandTriggerUtils.TryGetTriggerCommand 0x027bbeac."""
    trig = C.pending_trigger(state, player.id)
    if trig is None:
        return None
    if trig.type == CommandTriggerType.CityLevelUp:
        tile = state.tile(trig.coordinates)
        rewards = list(R.city_rewards_for_level(tile.improvement.level - 1))
        cmd = C.CityRewardCommand(player.id, choose_city_reward(state, tile, rewards), trig.coordinates)
        return cmd if cmd.is_valid(state)[0] else None
    if trig.type == CommandTriggerType.PeaceRequest:
        return C.PeaceRequestResponseCommand(player.id, trig.opponent_id,
                                             should_accept_peace(state, player, trig.opponent_id))
    return None


def bot_command(state, player=None):
    """What the game's bot plays next for `player` (default: the current player)."""
    player = player or state.current_player
    cmd = trigger_command(state, player)
    return cmd if cmd is not None else get_move(state, player)
