"""Read-only game rules: diplomacy predicates, unit stats, combat maths, movement and pathfinding, economy.

Every function names the binary method it ports and the spec section that documents it. Nothing here
mutates the game state; state changes live in actions.py.
"""
import heapq
import math
from dataclasses import dataclass, field
from typing import List, Optional

from .enums import (NATURE_PLAYER_ID, TribeType, CityReward, DeathCondition, DiplomacyRelationState, GameType,
                    GridDirection, ImprovementAbility, ImprovementEffect, ImprovementType, PlayerAbility,
                    ResourceType, TaskType, Terrain, TileEffect, TribeAbility, UnitAbility, UnitEffect, UnitType)
from .gamedata import DATA
from .primitives import battle_round, _cdiv

# ScoreSheet..cctor (spec 07 §1)
TILE_VALUE = 20
CITY_LEVEL_SCORE = 50
CITY_STARVATION_PENALTY = 100
CITY_XP_SCORE = 5
EXPLORE_VALUE = 5

COST_BLOCK = 1000


# =================================================================================================
# Diplomacy (spec 06 §1)
# =================================================================================================
def _rel_state(p, other_id):
    r = p.relations.get(other_id)
    return r.state if r is not None else DiplomacyRelationState.Neutral


def visible_resource(state, pid, tile):
    """The reference engine's infiltrate.rs visible_resource: the resource player `pid` sees on the tile; None on a tile it
    has not explored, with an improvement, without a resource, or of a kind its technology does not reveal."""
    if (pid != NATURE_PLAYER_ID and not tile.get_explored(pid)) or tile.improvement is not None:
        return None
    r = tile.resource
    p = state.player(pid)
    if r is None or p is None or not is_resource_visible(state, p, r):
        return None
    return r


def has_peace_with(p, other_id) -> bool:
    """PlayerDiplomacyExtensions.HasPeaceWith: other != 0 and relation state == Peace."""
    return p is not None and other_id != 0 and _rel_state(p, other_id) == DiplomacyRelationState.Peace


def in_cooldown_with(p, other_id) -> bool:
    return p is not None and other_id != 0 and _rel_state(p, other_id) == DiplomacyRelationState.CoolDown


def has_made_current_turn(state, p) -> bool:
    """HasMadeCurrentTurn(a) = IndexOfPlayer(a) < CurrentPlayerIndex (spec 06 §1)."""
    return state.index_of_player(p.id) < state.current_player_index


def attacked_within_turn(state, a, b_id) -> bool:
    """DidPlayerAttackOpponentWithinTurn: d < 1 -> true; d == 1 -> !a.HasMadeCurrentTurn."""
    r = a.relations.get(b_id)
    last = r.last_attack_turn if r is not None else -100
    d = state.current_turn - last
    if d < 1:
        return True
    if d == 1:
        return not has_made_current_turn(state, a)
    return False


def has_war_with(state, p, o) -> bool:
    """HasWarWith 0x027e6388: derived from recent attacks, never stored."""
    if p is None or o is None:
        return False
    return not has_peace_with(p, o.id) and (attacked_within_turn(state, p, o.id) or attacked_within_turn(state, o, p.id))


def has_active_peace_treaty(state, unit, player) -> bool:
    """UnitState.HasActivePeaceTreaty 0x027b91d8 (v >= 100): own unit, peace partner, or CoolDown."""
    if player is None:
        return False
    if unit.owner == player.id or has_peace_with(player, unit.owner):
        return True
    return unit.owner != 0 and in_cooldown_with(player, unit.owner)


def embassy_level(host, visitor_id) -> int:
    r = host.relations.get(visitor_id)
    return r.embassy_level if r is not None else 0


def has_active_embassy_with(state, visitor, host) -> bool:
    """HasActiveEmbassyWith(visitor, host): host's relation to visitor has EmbassyLevel >= 1, no war."""
    return embassy_level(host, visitor.id) >= 1 and not has_war_with(state, visitor, host)


def embassy_count(p) -> int:
    """PlayerDiplomacyExtensions.GetEmbassyCount: relations of the player with EmbassyLevel > 0."""
    return sum(1 for r in p.relations.values() if r.embassy_level > 0)


def embassy_cost(state, p) -> int:
    """DiplomacyData.GetEmbassyCostForPlayer 0x02802eb0 (v > 113): 4 + 2 for each player in whose capital `p`
    already has an embassy (the reference engine's step.rs embassy_cost)."""
    return 4 + 2 * sum(1 for host in state.players if embassy_level(host, p.id) > 0)


def income_from_embassy(state, host, visitor) -> int:
    """GetIncomeFromEmbassy 0x027e65b8: embassyIncome * level, doubled with peace."""
    if host is None or visitor is None or host.id == visitor.id:
        return 0
    if not has_active_embassy_with(state, visitor, host):
        return 0
    inc = DATA.diplomacy["embassyIncome"] * embassy_level(host, visitor.id)
    return inc << (1 if has_peace_with(host, visitor.id) else 0)


def is_alive(state, p) -> bool:
    """PlayerExtensions.IsAlive 0x027e62fc."""
    if p.id == NATURE_PLAYER_ID:
        return True
    if state.settings.rules.death_condition == DeathCondition.Units:
        return p.cities > 0 and count_units(state, p.id) > 0
    return p.cities > 0


def count_units(state, pid) -> int:
    return sum(1 for _ in state.units(pid))


def owns_their_capital(state, p) -> bool:
    t = state.tile(p.start_tile)
    return t is not None and t.owner == p.id and t.is_city


def current_capital(state, p):
    """PlayerExtensions.GetCurrentCapitalCoordinates 0x027e6a18: startTile while owned, else the player's
    first city tile in map order, else NULL."""
    if owns_their_capital(state, p):
        return p.start_tile
    for t in state.map.tiles:
        if t.owner == p.id and t.is_city:
            return t.coordinates
    return None


# =================================================================================================
# Visibility (spec 03 §6, spec 04 §5)
# =================================================================================================
def is_invisible(state, unit, viewer_id) -> bool:
    """UnitState.IsInvisible: Invisible effect, not the viewer's, and no peace between them."""
    if not unit.has_effect(UnitEffect.Invisible) or unit.owner == viewer_id:
        return False
    viewer = state.player(viewer_id)
    return not has_peace_with(viewer, unit.owner)


def visible_unit(state, tile, viewer_id, include_hidden=False):
    """TileData.GetUnit(state, playerId, includeHidden): None on unexplored tiles or invisible enemies."""
    u = tile.unit
    if u is None:
        return None
    if include_hidden:
        return u
    if not tile.get_explored(viewer_id):
        return None
    if is_invisible(state, u, viewer_id):
        return None
    return u


# =================================================================================================
# Unit stats (spec 03 §1, spec 04 §1-§2)
# =================================================================================================
def get_attack(state, unit) -> int:
    """GetAttack(UnitState) 0x027ef170: attack * 10, +50 with Boosted."""
    a = unit.data.attack * 10
    return a + 50 if unit.has_effect(UnitEffect.Boosted) else a


def get_defence_bonus(state, unit) -> int:
    """UnitDataExtensions.GetDefenceBonus 0x027ef274 (x10 scale)."""
    tile = state.tile(unit.coordinates)
    if tile is None:
        bonus = 10
    else:
        bonus = 10
        if unit.owner != 0:
            p = state.player(unit.owner)
            if p is not None and DATA.terrain_defence_bonus(p, tile.terrain) > 1:
                bonus = 15
        if tile.is_city and tile.owner == unit.owner and unit.has(UnitAbility.Fortify):
            bonus = 40 if tile.improvement.has_reward(CityReward.CityWall) else 15
    if state.version >= 115 and unit.has_effect(UnitEffect.Poisoned):
        bonus >>= 1
    return bonus


def get_defence(state, unit) -> int:
    """GetDefence 0x027ef1f8 = unitData.defence * GetDefenceBonus."""
    return unit.data.defence * get_defence_bonus(state, unit)


def max_health(unit) -> int:
    """GetMaxHealth 0x027ef59c: the passenger's stats unless the carrier has Protect."""
    u = unit
    if unit.passenger is not None and not unit.has(UnitAbility.Protect):
        u = unit.passenger
    return u.data.health + u.promotion_level * 50


def get_movement(state, unit) -> int:
    """GetMovement 0x027e4bc4."""
    m = unit.data.movement
    if unit.has_effect(UnitEffect.Boosted):
        m += 1
    if unit.has_effect(UnitEffect.Swift) or unit.has_effect(UnitEffect.Bubble):
        m += 1
    if state.version >= 115 and unit.has_effect(UnitEffect.Poisoned) and m > 0:
        m = max(1, m - 1)
    return m


def full_cost(unit) -> int:
    """UnitState.GetFullCost 0x027b95ec: cost plus the passenger's cost."""
    c = unit.data.cost
    if unit.passenger is not None:
        c += unit.passenger.data.cost
    return c


def unit_score(state, unit) -> int:
    """ScoreSheet.GetUnitScore 0x027a9834 (v > 100): GetFullCost * 5."""
    return full_cost(unit) * 5


def unit_age(state, unit) -> int:
    return state.current_turn - unit.created_turn


def allowed_terrain(state, unit) -> List[Terrain]:
    """GetAllowedTerrain (spec 04 §2), as the reference engine's movement.rs profile_with: every terrain for a flyer;
    otherwise the owner's unlocked movements when the unit's data names no movementTerrain (boats and amphibious
    units included), its own list with Navigate, or its own list limited to the unlocked ones; a swimmer adds Water."""
    if unit.has(UnitAbility.Fly):
        return [Terrain(t) for t in range(1, 9)]
    p = state.player(unit.owner)
    unlocked = DATA.unlocked_movements(p) if p is not None else []
    own = unit.data.movement_terrain
    if not own:
        out = list(dict.fromkeys(unlocked))
    elif unit.has(UnitAbility.Navigate):
        out = list(own)
    else:
        out = [t for t in own if t in unlocked]
    if unit.has(UnitAbility.Swim) and Terrain.Water not in out:
        out.append(Terrain.Water)
    return out


def promotion_limit(state, player) -> int:
    """UnitData.getPromotionLimit 0x0280d134: 2 with Discipline, else 3."""
    return 2 if DATA.has_player_ability(player, PlayerAbility.Discipline) else 3


# =================================================================================================
# Combat (spec 03 §2)
# =================================================================================================
@dataclass
class BattleResults:
    attack_damage: int = 0
    retaliation_damage: int = -1
    move_to_defeated_tile: bool = False
    reset_pacifist: bool = False

    def floored_half_attack_damage(self) -> int:
        """GetFlooredHalfAttackDamage: floor(attackDamage / 20) * 10."""
        return (self.attack_damage // 20) * 10


def can_defender_retaliate(state, attacker, defender, attack_damage) -> bool:
    """BattleHelpers.CanDefenderRetaliate (spec 03 §2.3), v > 119 branch."""
    if attack_damage >= defender.health:
        return False
    if defender.has(UnitAbility.Stiff):
        return False
    if attacker.has(UnitAbility.Convert) or attacker.has(UnitAbility.Surprise):
        return False
    if defender.has_effect(UnitEffect.Frozen):
        return False
    if attacker.has(UnitAbility.Freeze):
        return False
    opts = attack_options_at(state, defender.owner, defender.coordinates, defender.data.range,
                             include_hidden_tiles=False, unit=defender, ignore_diplomacy=True)
    return attacker.coordinates in opts


def battle_results(state, attacker, defender, account_for_peace=True, simple_data=False, need_move=True) -> BattleResults:
    """BattleHelpers.GetBattleResults 0x0279f1cc. `need_move=False` skips the advance-path search for callers
    that only read the damage numbers (pure speed-up, no other effect)."""
    res = BattleResults()
    if account_for_peace and has_active_peace_treaty(state, defender, state.player(attacker.owner)):
        return res
    atk = get_attack(state, attacker)
    if attacker.has(UnitAbility.Tentacles):
        atk = attacker.data.defence * 10
    atk_max, def_max = max_health(attacker), max_health(defender)
    deff = get_defence(state, defender)
    def_bonus = get_defence_bonus(state, defender)
    if atk_max <= 0 or def_max <= 0:
        return res
    attack_force = _cdiv(atk * attacker.health * 100, atk_max)
    defense_force = _cdiv(deff * defender.health * 100, def_max)
    total = attack_force + defense_force
    if total <= 0:
        return res
    res.attack_damage = battle_round(_cdiv(atk * attack_force * 450, total * 1000))
    killed = res.attack_damage >= defender.health
    if killed:
        res.retaliation_damage = 0
        if attacker.data.range == 1 and need_move:
            s = settings_for_unit(state, attacker)
            s.allow_occupied = True             # BattleHelpers.c: CreateForUnit, then shouldAllowOccupiedTiles
            if get_path(state, attacker.coordinates, defender.coordinates, get_movement(state, attacker),
                        settings=s) is not None:
                res.move_to_defeated_tile = True
    elif can_defender_retaliate(state, attacker, defender, res.attack_damage) and def_bonus > 0:
        res.retaliation_damage = battle_round(_cdiv(defense_force * deff * 4500, total * 1000 * def_bonus))
    else:
        res.retaliation_damage = -1
    res.reset_pacifist = res.attack_damage >= 1 and not defender.has_effect(UnitEffect.Invisible)
    return res


def is_resource_visible(state, player, resource) -> bool:
    """GameLogicData.IsResourceVisibleToPlayer 0x028066f4: an unlocked improvement, or one from a tech the
    player can research next, requires the resource."""
    if resource is None or int(resource) == 0:
        return False
    for i in DATA.unlocked_improvements(player):
        if any(r.resource == resource for r in DATA.improvements[i].terrain_requirements):
            return True
    for t in DATA.unlockable_tech(player):
        for i in DATA.techs[t].improvement_unlocks:
            i = DATA.improvement_override(i, player.tribe)
            if not DATA.improvements[i].hidden and \
                    any(r.resource == resource for r in DATA.improvements[i].terrain_requirements):
                return True
    return False


def get_resource(state, tile, pid):
    """TileData.GetResource 0x027a59dc: explored, no improvement on the tile, and visible to the player."""
    if not tile.get_explored(pid) or tile.resource is None or tile.improvement is not None:
        return None
    p = state.player(pid)
    if p is None or not is_resource_visible(state, p, tile.resource):
        return None
    return tile.resource


def is_connected(tile) -> bool:
    """TileData.get_IsConnected 0x027a7d8c (city tiles)."""
    imp = tile.improvement
    if imp is None or imp.type != ImprovementType.City:
        return False
    return tile.owner != 0 and (imp.connected_to_capital_of == tile.owner or tile.capital_of == tile.owner)


def can_be_accessed_by_player(state, tile, player) -> bool:
    """TileData.CanBeAccessedByPlayer 0x027a5b88: terrain unlocked for movement, or a Bridge improvement."""
    if tile.terrain in DATA.unlocked_movements(player):
        return True
    return tile.improvement is not None and tile.improvement.data.has(ImprovementAbility.Bridge)


def is_being_captured(state, tile) -> bool:
    """TileData.IsBeingCaptured: a city with an occupying foreign unit, owned by a player."""
    return tile.is_city and tile.unit is not None and tile.unit.owner != tile.owner and tile.owner != 0


def is_floodable(tile) -> bool:
    return tile.terrain in (Terrain.Field, Terrain.Forest) and not tile.has_effect(TileEffect.Flooded)


def attack_options_at(state, player_id, pos, rng, include_hidden_tiles=False, unit=None, ignore_diplomacy=False):
    """UnitDataExtensions.GetAttackOptionsAtPosition 0x027efa0c (spec 03 §2)."""
    out = []
    player = state.player(player_id)
    for t in state.area(pos, rng, True, False):
        if not t.get_explored(player_id) and not include_hidden_tiles:
            continue
        # the reference engine's attack.rs options_at: an infiltrator targets other players' cities, not at peace, not
        # captured or robbed, and not in cool-down unless diplomacy is ignored
        if unit is not None and unit.has(UnitAbility.Infiltrate):
            if t.is_city and t.owner != player_id and t.owner != 0 and not has_peace_with(player, t.owner) \
                    and not is_being_captured(state, t) and ImprovementEffect.robbed not in t.improvement.effects \
                    and (ignore_diplomacy or not in_cooldown_with(player, t.owner)):
                out.append(t.coordinates)
            continue
        # Drench adds a floodable tile; any other tile still offers its enemy unit
        if unit is not None and unit.has(UnitAbility.Drench) and is_floodable(t):
            out.append(t.coordinates)
            continue
        target = visible_unit(state, t, player_id)
        if target is None or target.owner == player_id:
            continue
        if not ignore_diplomacy and has_active_peace_treaty(state, target, player):
            continue
        out.append(t.coordinates)
    return out


def attack_options(state, unit, ignore_diplomacy=False, rng=None):
    """UnitDataExtensions.GetAttackOptions 0x027ef8e0: none for followers or zero-attack units. Note the
    binary passes no custom unit to GetAttackOptionsAtPosition, so Infiltrate/Drench targeting comes from
    the unit at the position."""
    if unit.has_leader:
        return []
    if unit.data.attack * 10 == 0 and not unit.has(UnitAbility.Convert) and not unit.has(UnitAbility.Infiltrate):
        return []
    return attack_options_at(state, unit.owner, unit.coordinates, unit.data.range if rng is None else rng,
                             False, unit, ignore_diplomacy)


# =================================================================================================
# Movement & pathfinding (spec 04 §3, spec 10 §4)
# =================================================================================================
@dataclass
class PathSettings:
    unit: object = None
    player: object = None
    allowed_terrain: list = field(default_factory=list)
    port_required_for_water: bool = True
    allow_occupied: bool = False
    allow_enemy_tiles: bool = True
    allow_allies_tiles: bool = False
    follow_transport_paths: bool = False
    allow_old_routes: bool = False


def settings_for_unit(state, unit) -> PathSettings:
    """PathFinderSettings.CreateForUnit (spec 10 §4.1)."""
    return PathSettings(unit=unit, player=state.player(unit.owner), allowed_terrain=allowed_terrain(state, unit),
                        port_required_for_water=not unit.has(UnitAbility.Swim) and not unit.has(UnitAbility.Fly))


def settings_for_router(state, player, allowed) -> PathSettings:
    """PathFinderSettings.CreateRouterSettings (spec 11 §11)."""
    return PathSettings(unit=None, player=player, allowed_terrain=list(allowed), port_required_for_water=True,
                        allow_occupied=True, allow_enemy_tiles=False, allow_allies_tiles=True,
                        follow_transport_paths=True, allow_old_routes=True)


def can_player_embark(player) -> bool:
    """ActionUtils.CanPlayerEmbark: an unlocked improvement has the Embark ability (Port)."""
    return any(DATA.improvements[i].has(ImprovementAbility.Embark) for i in DATA.unlocked_improvements(player))


def has_embark_improvement(tile) -> bool:
    return tile.improvement is not None and tile.improvement.data.has(ImprovementAbility.Embark)


def will_unit_embark(state, unit, target) -> int:
    """ActionUtils.WillUnitEmbark: 1 = embark, 2 = disembark, 0 = neither (spec 04 §3.1)."""
    player = state.player(unit.owner)
    # the reference engine's step.rs move_action: a land unit embarks on a wet or water tile with an embark improvement on
    # its own or a peaceful player's tile; a carrier lands on a city or dry land (Field, Mountain, Forest, Ice)
    if not unit.data.is_aquatic and not unit.has(UnitAbility.Fly) and not unit.has_follower and not unit.has_leader:
        if (target.is_water or target.is_wet()) and has_embark_improvement(target) and player is not None \
                and can_player_embark(player) and \
                (target.owner == unit.owner or (target.owner != 0 and has_peace_with(player, target.owner))):
            return 1
    if unit.data.is_vehicle and (target.is_city or (target.terrain in (Terrain.Field, Terrain.Mountain, Terrain.Forest,
                                                                       Terrain.Ice) and not target.is_wet())):
        return 2
    return 0


def has_road_to(state, to_tile, from_tile, owner_id) -> bool:
    """TileData.HasRoadTo (spec 04 §3.9)."""
    def connectable(t):
        return t.has_road or t.is_city or t.has_improvement(ImprovementType.Bridge)
    if not (connectable(to_tile) and connectable(from_tile)):
        return False
    p = state.player(owner_id)
    for t in (to_tile, from_tile):
        if t.owner not in (0, owner_id) and not has_peace_with(p, t.owner):
            return False
    return True


def movement_cost(state, to_tile, from_tile, s: PathSettings) -> int:
    """TileData.getMovementCostDefault 0x027a6be8 (spec 04 §3), x10 scale."""
    u = s.unit
    if u is not None and will_unit_embark(state, u, to_tile) != 0:
        return COST_BLOCK
    if u is None:
        if s.follow_transport_paths and (to_tile.has_road or to_tile.has_improvement(ImprovementType.Bridge)
                                         or to_tile.is_city or to_tile.has_route):
            return 5
        return 10
    if not s.allow_occupied and not u.has(UnitAbility.Sneak) and not u.has(UnitAbility.Hide) \
            and not u.has_effect(UnitEffect.Invisible):
        mover = state.player(u.owner)
        for n in state.neighbors(to_tile.coordinates):
            e = n.unit
            if e is not None and e.owner != u.owner and not has_peace_with(mover, e.owner) \
                    and not e.has_effect(UnitEffect.Invisible) and not e.has_leader:
                return COST_BLOCK
    if u.has(UnitAbility.Fly):
        return 10
    if u.has(UnitAbility.Skate):
        return 10 if to_tile.terrain == Terrain.Ice else COST_BLOCK
    if to_tile.terrain == Terrain.Ice and s.player is not None and \
            DATA.has_player_ability(s.player, PlayerAbility.Glide):
        return 9
    if to_tile.terrain not in (Terrain.Water, Terrain.Ocean) and not to_tile.has_effect(TileEffect.Flooded) \
            and u.has(UnitAbility.Swim):
        return COST_BLOCK
    if to_tile.terrain != Terrain.Mountain and u.has(UnitAbility.Creep):
        return 10
    if not (u.has(UnitAbility.Skate) or u.has(UnitAbility.Creep) or u.has(UnitAbility.Swim)) \
            and to_tile.terrain != Terrain.Ice and has_road_to(state, to_tile, from_tile, u.owner):
        return 5
    if to_tile.improvement is not None and to_tile.improvement.data.has(ImprovementAbility.Slow):
        return COST_BLOCK
    if to_tile.terrain in (Terrain.Mountain, Terrain.Forest):
        return COST_BLOCK
    if (to_tile.has_effect(TileEffect.Flooded) and u.data.is_water_bound) or \
            (to_tile.has_effect(TileEffect.Algae) and u.data.is_land_bound):
        return COST_BLOCK
    return 10


def is_tile_accessible(state, tile, origin, s: PathSettings) -> bool:
    """PathFinder.IsTileAccessible 0x027e3b8c (spec 10 §4.3)."""
    me = s.player.id if s.player is not None else 0
    if not ((s.allow_allies_tiles and has_peace_with(s.player, tile.owner)) or s.allow_enemy_tiles):
        if tile.owner not in (0, me):
            return False
    if not tile.get_explored(me):
        return False
    vu = visible_unit(state, tile, me)
    if vu is not None and not s.allow_occupied:
        if vu.owner != me and not has_peace_with(s.player, vu.owner):
            if s.unit is None or not s.unit.has(UnitAbility.Hide):
                return False
    if s.unit is not None and s.unit.has(UnitAbility.Fly):
        return True
    if tile.improvement is not None and tile.improvement.data.has(ImprovementAbility.Bridge):
        if tile.improvement.type != ImprovementType.Bridge or tile.terrain in s.allowed_terrain or origin is None:
            return True
        # the reference engine's movement.rs / routes.rs accessible: the bridge's axes come from its anchors (the
        # neighbours that are not Water or Ocean) when it is crossed; land north and south refuses a step from the
        # west or east, else land west and east refuses one from the north or south. Diagonal steps pass.
        def anchor(dx, dy):
            n = state.tile((tile.x + dx, tile.y + dy))
            return n is not None and n.terrain not in (Terrain.Water, Terrain.Ocean)
        north_south = anchor(0, -1) and anchor(0, 1)
        west_east = not north_south and anchor(-1, 0) and anchor(1, 0)
        dx, dy = origin.x - tile.x, origin.y - tile.y
        return not ((north_south and dy == 0 and dx != 0) or (west_east and dx == 0 and dy != 0))
    # the reference engine's movement.rs accessible: a wet tile (Flooded or Algae, forest included) takes a Wetland mover
    wet = Terrain.Wetland in s.allowed_terrain and tile.is_wet()
    if not tile.is_water:
        return tile.is_city or tile.terrain in s.allowed_terrain or wet
    if wet:
        return True
    if s.port_required_for_water:
        # the reference engine: a unit needs a port for every step onto water (movement.rs accessible), the router only
        # for a step from dry land (routes.rs accessible); the port's tile is the mover's or a peaceful player's
        if s.unit is not None:
            needs_port = True
        else:
            needs_port = origin is None or (origin.terrain in (Terrain.Field, Terrain.Mountain, Terrain.Forest,
                                                               Terrain.Ice) and not origin.is_wet())
        if needs_port:
            u = s.unit
            if not has_embark_improvement(tile):
                return False
            if tile.owner != me and not has_peace_with(s.player, tile.owner):
                return False
            if s.player is None or not can_player_embark(s.player):
                return False
            if u is not None and (u.has_follower or u.has_leader):
                return False
    return tile.is_city or tile.terrain in s.allowed_terrain or wet


def is_allowed_to_finish(state, tile, s: PathSettings) -> bool:
    """PathFinder.IsAllowedToFinishOnTile 0x027e4e74 (spec 10 §4.4)."""
    me = s.player.id if s.player is not None else 0
    if not s.allow_occupied and visible_unit(state, tile, me) is not None:
        return False
    if tile.is_city and tile.owner not in (0, me):
        if s.unit is not None and s.unit.has(UnitAbility.Infiltrate):
            return False
        if has_peace_with(s.player, tile.owner) or in_cooldown_with(s.player, tile.owner):
            return False
    return True


def valid_neighbors(state, tile, s):
    return [n for n in state.neighbors(tile.coordinates) if is_tile_accessible(state, n, tile, s)]


def move_options(state, unit, max_cost=None):
    """PathFinder.GetMoveOptions 0x027e4634 (spec 10 §4.2): FIFO relaxation, first discovery wins."""
    if unit.has_leader:
        return []
    if max_cost is None:
        max_cost = get_movement(state, unit)
    if unit.has_follower:
        f = state.find_unit(unit.follower)
        if f is not None:
            max_cost = min(max_cost, get_movement(state, f))
    s = settings_for_unit(state, unit)
    start = state.tile(unit.coordinates)
    cost = {start.coordinates: 0}
    seen = {start.coordinates}
    out = []
    queue = [start]
    pops = 0
    limit = max_cost * 10
    while queue and pops < 1000:
        frm = queue.pop(0)
        pops += 1
        for n in valid_neighbors(state, frm, s):
            c = cost[frm.coordinates] + movement_cost(state, n, frm, s)
            old = cost.get(n.coordinates, 0)
            if old < 1 or c < old:
                cost[n.coordinates] = c
                if n.coordinates not in seen:
                    seen.add(n.coordinates)
                    if is_allowed_to_finish(state, n, s):
                        out.append(n.coordinates)
                if c < limit:
                    queue.append(n)
    return out


def get_path(state, start, dest, max_moves, unit=None, settings=None):
    """PathFinder.GetPath 0x027e503c: A* (priority = cost + Euclidean distance), costs x10, expansion only
    while costSoFar < maxCost * 10, at most 1000 pops, destination must pass IsAllowedToFinishOnTile.
    Returns the list of coordinates (start included) or None."""
    s = settings or settings_for_unit(state, unit)
    if start == dest:
        return [start]
    dt = state.tile(dest)
    if dt is None:
        return None
    if not is_allowed_to_finish(state, dt, s):
        return None
    limit = max_moves * 10
    cost = {}
    came = {}
    counter = 0
    heap = [(float(abs(start[0] - dest[0]) + abs(start[1] - dest[1])), counter, start)]
    pops = 0
    while heap:
        _, _, cur = heapq.heappop(heap)
        if cur == dest:
            path = [dest]
            while path[-1] != start:
                path.append(came[path[-1]])
            return list(reversed(path))
        pops += 1
        if pops >= 1000:
            return None
        cur_cost = cost.get(cur, 0)
        if cur_cost >= limit:
            continue
        ct = state.tile(cur)
        for n in state.neighbors(cur):
            if not is_tile_accessible(state, n, ct, s):
                continue
            c = cur_cost + movement_cost(state, n, ct, s)
            old = cost.get(n.coordinates, 0)
            if old < 1 or c < old:
                cost[n.coordinates] = c
                came[n.coordinates] = cur
                counter += 1
                d = math.hypot(n.x - dest[0], n.y - dest[1])
                heapq.heappush(heap, (d + c, counter, n.coordinates))
    return None


# =================================================================================================
# Economy: work, improvement levels, scores (spec 05 §3, §6)
# =================================================================================================
def improvement_score(state, tile) -> int:
    """ScoreExtensions.CalculateImprovementScore 0x027e86b4 (+ GetPatinaScore), as the reference engine's economy.rs
    improvement_score: 0 on a tile no player owns; a starving city's score is clamped at 0."""
    imp = tile.improvement
    if imp is None or tile.owner in (0, NATURE_PLAYER_ID):
        return 0
    data = imp.data
    if imp.type == ImprovementType.City:
        s = CITY_LEVEL_SCORE * imp.level + CITY_LEVEL_SCORE + imp.xp * CITY_XP_SCORE + imp.base_score
        if state.version >= 115 and imp.xp < 0:
            s = max(0, s + imp.xp * CITY_STARVATION_PENALTY)
    else:
        s = imp.base_score
    if data.has(ImprovementAbility.Patina):
        s += max(0, imp.level) * sum(g.score for g in data.growth_rewards)
    return s


def level_up_score(imp) -> int:
    """CalculateLevelUpScore 0x027edc48: 50 - 5 * level (post LevelUp level)."""
    return CITY_LEVEL_SCORE - imp.level * CITY_XP_SCORE


def population_at_level(data, level) -> int:
    """CalculateImprovementPopulationAtLevel 0x027b71a0."""
    p = data.population_reward
    if data.max_level >= 1:
        p += level * sum(g.population for g in data.growth_rewards)
    return p


def max_level(state, data, player) -> int:
    """ImprovementExtensions.MaxLevel: maxLevel, +1 for Fungi with Microbes."""
    m = data.max_level
    if data.type == ImprovementType.Fungi and player is not None and \
            DATA.has_player_ability(player, PlayerAbility.Microbes):
        m += 1
    return m


def adjacency_bonus(state, tile, data) -> int:
    """ActionUtils.GetAdjacencyBonusAt 0x0274ef48 (spec 11 §12)."""
    total = 0
    seen = set()
    for n in state.neighbors(tile.coordinates):
        if n.owner != tile.owner:
            continue
        for req in data.adjacency_improvements:
            match = None
            if req.improvement and n.improvement is not None and n.improvement.type == req.improvement:
                match = ("i", req.improvement, max(1, n.improvement.level))
            elif req.resource and n.improvement is None and n.resource == req.resource:
                match = ("r", req.resource, 1)
            if match is None:
                continue
            if data.has(ImprovementAbility.Picky):
                if match[:2] not in seen:
                    seen.add(match[:2])
                    total += 1
            elif data.has(ImprovementAbility.Simple):
                total += 1
            else:
                total += match[2]
    return total


def count_ice_tiles(state) -> int:
    """The reference engine's polaris.rs ice_bank_level: the tiles that are ice, or land (not water) of the Polaris
    climate."""
    polaris = int(TribeType.Polaris)
    return sum(1 for t in state.map.tiles
               if t.terrain == Terrain.Ice or (t.terrain not in (Terrain.Water, Terrain.Ocean) and t.climate == polaris))


def calculate_improvement_level(state, tile) -> int:
    """ActionUtils.CalculateImprovementLevel 0x02759f3c (spec 05 §3.3), as the reference engine's economy.rs level_for:
    a Lighthouse's level is its explorers + 1, a patina improvement's its age / growth rate, an adjacency
    improvement's its adjacency bonus; then capped by maxLevel (+1 for a Fungi whose owner has Microbes) when
    maxLevel > 0."""
    imp = tile.improvement
    data = imp.data
    if imp.type == ImprovementType.IceBank:
        return min(count_ice_tiles(state) // 20, data.max_level)
    level = len(tile.explorers) + 1 if imp.type == ImprovementType.LightHouse else imp.level
    if data.has(ImprovementAbility.Patina):
        level = (state.current_turn - imp.founded) // data.growth_rate if data.growth_rate > 0 else 0
    elif data.adjacency_improvements:
        level = adjacency_bonus(state, tile, data)
    if data.max_level > 0:
        level = min(level, max_level(state, data, state.player(tile.owner)))
    return level


def is_improvement_doubled(state, tile, data) -> bool:
    if not data.has(ImprovementAbility.Doubled):
        return False
    return any(n.has_improvement(ImprovementType.Port) and n.owner == tile.owner for n in state.neighbors(tile.coordinates))


def calculate_work(state, tile, level) -> int:
    """TileDataExtensions.CalculateWork (3-arg, owned tile) 0x027edfa4 (spec 05 §3.2)."""
    imp = tile.improvement
    if imp is None:
        return 0
    if imp.type == ImprovementType.City:
        if tile.owner != 0 and tile.unit is not None and tile.unit.owner != tile.owner:
            return 0
        if ImprovementEffect.robbed in imp.effects:
            return 0
        work = level + imp.production - 1
        owner = state.player(tile.owner)
        if owner is not None and tile.coordinates == owner.start_tile:
            work += owner.handicap
            for p in state.players:
                work += income_from_embassy(state, owner, p)
        work += min(0, imp.xp)
        return max(0, work)
    data = imp.data
    if data.work < 1:
        return 0
    val = max(0, data.work * level)
    if is_improvement_doubled(state, tile, data):
        val *= 2
    return val


def calculate_work_foreign(state, tile, player) -> int:
    """CalculateWork 4-arg 0x027ed73c for a tile the player does not own: embassy income at an opponent's
    original capital that is not occupied by the player's units."""
    if tile.owner == player.id:
        return calculate_work(state, tile, tile.improvement.level if tile.improvement else 0)
    # the reference engine's turns.rs player_work: any unit there of someone but the capital's owner (Nature aside) stops it
    if tile.owner != 0 and tile.capital_of == tile.owner and not (
            tile.unit is not None and tile.unit.owner not in (NATURE_PLAYER_ID, tile.owner)):
        return income_from_embassy(state, state.player(tile.owner), player)
    return 0


def raw_production(state, tile) -> int:
    """TileDataExtensions.CalculateRawProduction as the reference engine's infiltrate.rs raw_production has it: a city's
    level plus production, less 1 unless it is its owner's capital (start tile); an improvement with work and
    adjacency improvements yields work x level."""
    imp = tile.improvement
    if imp is None:
        return 0
    result = 0
    if tile.is_city and tile.owner != 0:
        p = state.player(tile.owner)
        if p is None:
            return 0
        result = imp.level + imp.production - (1 if p.start_tile != tile.coordinates else 0)
    data = imp.data
    if data.work > 0 and data.adjacency_improvements:
        result = max(0, data.work * imp.level)
    return result


def placement_accessible(state, unit, tile) -> bool:
    """The reference engine's movement.rs placement_accessible: the unit's search profile accepts the tile, as its own
    origin."""
    return is_tile_accessible(state, tile, tile, settings_for_unit(state, unit))


def income_for(state, player) -> int:
    """ResourceDataUtils.CalculateIncomeFor 0x027ed6a0 (UI/AI helper; turn start uses StartTurnAction)."""
    total = 0
    for t in state.map.tiles:
        if t.improvement is not None:
            if t.owner == player.id:
                total += calculate_work(state, t, calculate_improvement_level(state, t))
            else:
                total += calculate_work_foreign(state, t, player)
    return total


def city_rewards_for_level(level: int):
    """ImprovementDataExtensions.GetCityRewardsForLevel 0x027b6d00, called with city.level - 1."""
    table = [CityReward.Workshop, CityReward.Explorer, CityReward.CityWall, CityReward.Resources,
             CityReward.PopulationGrowth, CityReward.BorderGrowth, CityReward.Park, CityReward.SuperUnit]
    k = min(max(level - 1, 0), 3)
    return table[2 * k], table[2 * k + 1]


def city_unit_count(state, city_coords) -> int:
    """MapDataExtensions.GetCityUnitCount: units homed in the city."""
    if city_coords is None:
        return 0
    return sum(1 for u in state.units() if u.home == city_coords)


def can_city_support_unit(state, coords) -> bool:
    """CommandValidation.CanCitySupportUnit 0x0278c7e8: units homed there <= city.level."""
    tile = state.tile(coords)
    city = state.tile(tile.ruling_city) if tile.ruling_city is not None else None
    if city is None or not city.is_city:
        return False
    return city_unit_count(state, city.coordinates) <= city.improvement.level


def has_unit_terrain(state, coords, unit_data) -> bool:
    """CommandValidation.HasUnitTerrain 0x0278ac94: any of the 8 neighbours matches movementTerrain."""
    if not unit_data.movement_terrain:
        return True
    return any(n.matches_terrain(unit_data.movement_terrain) for n in state.neighbors(coords))


# =================================================================================================
# Building (spec 05 §2.1)
# =================================================================================================
def has_improvement_within_city_borders(state, city_coords, imp_type) -> bool:
    if city_coords is None:
        return False
    return any(t.ruling_city == city_coords and t.has_improvement(imp_type) for t in state.map.tiles)


def possible_bridge_direction(state, tile, player):
    """TileData.GetPossibleBridgeDirection (simplified): a water tile between two land tiles on one axis."""
    if tile.terrain != Terrain.Water:
        return GridDirection.NONE
    def land(c):
        t = state.tile(c)
        return t is not None and t.is_land
    if land((tile.x - 1, tile.y)) and land((tile.x + 1, tile.y)):
        return GridDirection.E
    if land((tile.x, tile.y - 1)) and land((tile.x, tile.y + 1)):
        return GridDirection.N
    return GridDirection.NONE


def meets_requirement(state, tile, data, player) -> bool:
    """GameLogicData.MeetsRequirement 0x0280a9dc."""
    terrain_reqs = [r for r in data.terrain_requirements if r.terrain != Terrain(0)]
    if terrain_reqs:
        ok = False
        for r in terrain_reqs:
            if r.terrain == tile.terrain:
                ok = True
            elif r.terrain == Terrain.Wetland and tile.is_wetland():
                ok = True
            elif r.terrain == Terrain.Mangrove and tile.has_effect(TileEffect.Flooded) and tile.terrain == Terrain.Forest:
                ok = True
            elif r.terrain == Terrain.Field and not tile.is_land and \
                    DATA.has_player_ability(player, PlayerAbility.Pontoon) and data.type not in (
                    ImprovementType.Road, ImprovementType.GrowForest, ImprovementType.Temple, ImprovementType.Canal):
                ok = True
            elif r.terrain == Terrain.Field and tile.terrain == Terrain.Forest and \
                    DATA.has_player_ability(player, PlayerAbility.Treehouse):
                ok = True
            if ok:
                break
        if not ok:
            return False
    res_reqs = [r for r in data.terrain_requirements if r.resource != ResourceType(0)]
    if res_reqs and not any(tile.resource == r.resource for r in res_reqs):
        return False
    return True


def meets_adjacency_requirement(state, tile, reqs) -> bool:
    """GameLogicData.MeetsAdjacencyRequirement 0x0280ada4 as the reference engine's menu.rs adjacency has it: some neighbour
    (x outer, y inner) of the tile's own owner matches any requirement."""
    if not reqs:
        return True
    x0, y0 = tile.coordinates
    for x in (x0 - 1, x0, x0 + 1):
        for y in (y0 - 1, y0, y0 + 1):
            n = state.tile((x, y))
            if (x, y) == (x0, y0) or n is None or n.owner != tile.owner:
                continue
            for r in reqs:
                if r.improvement and n.improvement is not None and n.improvement.type == r.improvement:
                    return True
                if r.terrain and n.terrain == r.terrain:
                    return True
                if r.resource and n.resource == r.resource:
                    return True
    return False


def can_build(state, tile, player, data) -> bool:
    """GameLogicData.CanBuild 0x0280a380 (spec 05 §2.1)."""
    if data.hidden:
        return False
    if data.type == ImprovementType.Road:
        if tile.road_present or tile.owner not in (0, player.id):
            return False
    elif tile.owner != player.id:
        if not data.has(ImprovementAbility.Freelance):
            return False
        if tile.owner != 0 and not data.has(ImprovementAbility.Manual):
            return False
    if data.type != ImprovementType.Road and tile.improvement is not None and not data.has(ImprovementAbility.Discrete):
        return False
    if data.type == ImprovementType.Bridge:
        if possible_bridge_direction(state, tile, player) == GridDirection.NONE or tile.has_effect(TileEffect.Flooded):
            return False
    unit = visible_unit(state, tile, player.id)
    if unit is None:
        if data.has(ImprovementAbility.Manual):
            return False
    elif unit.owner != player.id and not has_peace_with(player, unit.owner):
        return False
    if data.has(ImprovementAbility.Limited) and has_improvement_within_city_borders(state, tile.ruling_city, data.type):
        return False
    if data.has(ImprovementAbility.Unique) and data.type in player.built_unique_improvements:
        return False
    for c in data.creates:
        if c.resource and tile.resource == c.resource:
            return False
        if c.effect and tile.has_effect(c.effect):
            return False
        if c.terrain and c.terrain == tile.terrain and not c.resource:
            return False
    if data.has(ImprovementAbility.Flood) and tile.has_effect(TileEffect.Flooded):
        return False
    if data.has(ImprovementAbility.Fill):
        if not (tile.has_effect(TileEffect.Flooded) or tile.has_effect(TileEffect.Algae)):
            return False
        if unit is not None and ((unit.has(UnitAbility.Water) and tile.has_effect(TileEffect.Flooded)) or
                                 (unit.has(UnitAbility.Land) and tile.has_effect(TileEffect.Algae))):
            return False
    return meets_requirement(state, tile, data, player) and \
        meets_adjacency_requirement(state, tile, data.adjacency_requirements)


def can_destroy(state, tile, player) -> bool:
    """TileData.CanDestroy 0x0280c2e8."""
    imp = tile.improvement
    if imp is None or imp.type in (ImprovementType.City, ImprovementType.Ruin, ImprovementType.LightHouse):
        return False
    if tile.owner not in (NATURE_PLAYER_ID, player.id):
        return False
    if imp.data.has(ImprovementAbility.Bridge) and tile.unit is not None:
        return False
    u = visible_unit(state, tile, player.id)
    if u is not None and u.owner != player.id and not has_peace_with(player, u.owner):
        return False
    return True


# =================================================================================================
# Unit capability predicates (spec 02 §3, spec 10 §1.1, §3)
# =================================================================================================
def can_capture(state, unit, tile, include_next_turn=False, only_on_tile=True) -> bool:
    """UnitDataExtensions.CanCapture 0x027f056c (spec 10 §3)."""
    if unit.owner == NATURE_PLAYER_ID:
        return False
    if not include_next_turn and not (unit.can_move() and unit.can_attack()):
        return False
    if only_on_tile and tile.coordinates != unit.coordinates:
        return False
    if unit.has_leader:
        return False
    p = state.player(unit.owner)
    if tile.owner != 0 and (has_peace_with(p, tile.owner) or in_cooldown_with(p, tile.owner)):
        return False
    return tile.improvement is not None and tile.owner != unit.owner and tile.is_city


def can_examine_ruins(state, unit, tile) -> bool:
    return (unit.can_move() and unit.can_attack() and tile.unit is unit and not unit.has_leader
            and unit.owner != NATURE_PLAYER_ID and tile.has_improvement(ImprovementType.Ruin))


def can_recover(state, unit) -> bool:
    return (not unit.has_leader and (unit.health < max_health(unit) or unit.has_effect(UnitEffect.Poisoned))
            and unit.can_move() and unit.can_attack())


def heal_options(state, tile, owner_id, include_center=False):
    """TileDataExtensions.GetHealOptions: friendly units in radius 1 that are damaged or poisoned."""
    out = []
    for t in state.area(tile.coordinates, 1, True, include_center):
        u = t.unit
        if u is not None and u.owner == owner_id and (u.health < max_health(u) or u.has_effect(UnitEffect.Poisoned)):
            out.append(t)
    return out


def can_heal_others(state, unit) -> bool:
    return (unit.has(UnitAbility.Heal) and unit.can_move() and unit.can_attack()
            and len(heal_options(state, state.tile(unit.coordinates), unit.owner)) > 0)


def can_be_promoted(state, unit) -> bool:
    """UnitDataExtensions.CanBePromoted (spec 02 §3)."""
    u = unit.passenger if unit.passenger is not None else unit
    if u.has(UnitAbility.Static) or u.data.hidden:
        return False
    p = state.player(unit.owner)
    limit = promotion_limit(state, p)
    return limit >= 1 and u.xp >= limit and u.promotion_level == 0


def can_disband(state, unit, player) -> bool:
    """UnitDataExtensions.CanDisband 0x027f0a2c."""
    return (not unit.attacked and not unit.moved and DATA.has_player_ability(player, PlayerAbility.Disband)
            and not unit.has_leader)


def can_unit_build(unit) -> bool:
    """UnitDataExtensions.CanBuild(UnitState) 0x027f0aa8."""
    return unit.can_attack() and not unit.moved and not unit.has_effect(UnitEffect.Frozen)


def can_disembark(state, unit) -> bool:
    """UnitDataExtensions.CanDisembark 0x027f0848: a carrier standing on a wetland or a bridge."""
    if unit.passenger is None:
        return False
    tile = state.tile(unit.coordinates)
    if tile.is_wet():                               # the reference engine's menu.rs: aquarion.rs wetland
        return True
    return tile.improvement is not None and tile.improvement.data.has(ImprovementAbility.Bridge)


def is_freezable_unit(state, unit, player) -> bool:
    """The reference engine's polaris.rs freezable: not the player's, not at peace or in cool-down with it, not frozen."""
    return not has_active_peace_treaty(state, unit, player) and not unit.has_effect(UnitEffect.Frozen)


def is_freezable(state, tile, player, only_owned=False) -> bool:
    """TileData.IsFreezable 0x027a508c (spec 11 §12): explored, and water, flooded, another climate or skin
    (v >= 112), or a freezable visible unit."""
    if only_owned and tile.owner != player.id:
        return False
    if not tile.get_explored(player.id):
        return False
    if tile.is_water or tile.has_effect(TileEffect.Flooded):
        return True
    if tile.climate != player.climate or tile.skin != player.skin:
        return True
    u = visible_unit(state, tile, player.id)
    return u is not None and is_freezable_unit(state, u, player)


def can_freeze_area(state, unit, size=1) -> bool:
    """UnitDataExtensions.CanFreezeArea 0x027f02d0."""
    if unit.moved or unit.attacked or not unit.has(UnitAbility.FreezeArea):
        return False
    p = state.player(unit.owner)
    return p is not None and any(is_freezable(state, t, p) for t in state.area(unit.coordinates, size, True, False))


def has_breakable_ice(state, tile, pid) -> bool:
    """TileData.HasBreakableIce 0x027a5374 (v >= 116)."""
    if tile.terrain != Terrain.Ice:
        return False
    if tile.has_effect(TileEffect.Algae) or tile.has_improvement(ImprovementType.Bridge):
        return True
    u = tile.unit
    return u is None or u.has(UnitAbility.Swim) or u.has(UnitAbility.Fly) or is_invisible(state, u, pid)


def can_break_ice(state, unit) -> bool:
    """UnitDataExtensions.CanBreakIce 0x027f02e8 (v >= 99)."""
    if unit.has_leader or (unit.moved and not unit.has(UnitAbility.Dash)) or unit.attacked \
            or unit.has(UnitAbility.AutoFreeze):
        return False
    return any(has_breakable_ice(state, t, unit.owner) for t in state.area(unit.coordinates, 1, True, False))


def can_explode(state, unit) -> bool:
    """UnitDataExtensions.CanExplode 0x027f04bc (v > 114)."""
    if not unit.has(UnitAbility.Explode):
        return False
    old_enough = unit_age(state, unit) != 0 or unit.leader != 0
    return old_enough and not unit.has_effect(UnitEffect.Frozen)


def boost_options(state, tile, pid):
    """TileDataExtensions.GetBoostOptions: own units in radius 1 (centre excluded) without Boosted, Swift or
    a leader."""
    out = []
    for t in state.area(tile.coordinates, 1, True, False):
        u = t.unit
        if u is not None and u.owner == pid and not u.has_effect(UnitEffect.Boosted) \
                and not u.has_effect(UnitEffect.Swift) and not u.has_leader:
            out.append(t)
    return out


def unit_heal_amount(state, unit, tile) -> int:
    """ActionUtils.GetHealAmount 0x0274ac48 (spec 11 §6)."""
    p = state.player(unit.owner)
    amount = 40 if (tile.owner == unit.owner or (p is not None and has_peace_with(p, tile.owner))) else 20
    return max(0, min(amount, max_health(unit) - unit.health))


# =================================================================================================
# Score & victory (spec 07)
# =================================================================================================
def difficulty_bonus_multiplier(state) -> float:
    """ScoreSheet.GetDifficultyBonusMultiplier 0x027a9944 (v > 103)."""
    from .primitives import F32
    table = [0.0, 1.0, 2.0, 4.0, -1.0]
    if state.settings.game_type == GameType.WeeklyChallenge:
        return 0.0
    opp = state.player_count - 1
    m = F32(F32(table[int(state.settings.difficulty)]) / F32(5.0))
    if opp >= 2:
        s = 0.0
        for k in range(1, opp):
            s += float(F32(F32(0.2) / F32(k)))
        m = F32(m + F32(s))
    return float(m)


def end_score(state, p) -> int:
    """PlayerExtensions.GetScore: score + round_half_even(score * multiplier)."""
    import numpy as np
    from .primitives import F32
    m = F32(difficulty_bonus_multiplier(state))
    return int(p.score + int(np.round(np.float64(F32(m * F32(p.score))))))


def count_capitals(state, p) -> int:
    """PlayerExtensions.CountCapitals 0x027e6c94: real players whose start tile `p` owns."""
    n = 0
    for q in state.players:
        if q.id == NATURE_PLAYER_ID:
            continue
        t = state.tile(q.start_tile)
        if t is not None and t.owner == p.id:
            n += 1
    return n


def _cmp_desc(a, b):
    return -1 if a > b else (1 if a < b else 0)


def players_sorted_by_rank(state):
    """GameState.GetPlayersSortedByRank 0x027af944: sort a copy of PlayerStates by cities (Domination),
    capitals (Might) or score, ties by score, with .NET's unstable List.Sort; then the players still in the
    game, the eliminated ones (latest elimination first) and Nature last."""
    from .dotnet_sort import introsort
    from .enums import GameMode
    players = list(state.players)
    mode = state.settings.game_mode
    caps = {p.id: count_capitals(state, p) for p in players}
    if mode == GameMode.Domination:
        cmp = lambda a, b: _cmp_desc(a.cities, b.cities) or _cmp_desc(a.score, b.score)
    elif mode == GameMode.Might:
        cmp = lambda a, b: _cmp_desc(caps[a.id], caps[b.id]) or _cmp_desc(a.score, b.score)
    else:
        cmp = lambda a, b: _cmp_desc(a.score, b.score)
    introsort(players, cmp, capacity=len(players))
    nature = None
    alive, gone = [], []
    for p in players:
        if p.id == NATURE_PLAYER_ID:
            nature = p
        elif p.wiped_at_command_index == -1:
            alive.append(p)
        else:
            gone.append(p)

    def elim_index(p):
        return p.resigned_at_command_index if p.resigned_at_command_index > -1 else p.wiped_at_command_index
    introsort(gone, lambda a, b: (elim_index(b) > elim_index(a)) - (elim_index(b) < elim_index(a)),
              capacity=len(gone))
    out = alive + gone
    if nature is not None:
        out.append(nature)
    return out


def count_real_alive_players(state) -> int:
    return sum(1 for p in state.players if p.id != NATURE_PLAYER_ID and not p.auto_play and is_alive(state, p))


def count_alive_players(state) -> int:
    return sum(1 for p in state.players if p.id != NATURE_PLAYER_ID and is_alive(state, p))


def try_get_winner(state):
    """GameState.TryGetWinnerDefault 0x027af7a4 (spec 07 §2). Returns the winner's id or None."""
    ranked = players_sorted_by_rank(state)
    if not ranked:
        return None
    winner = ranked[0]
    rules = state.settings.rules
    real = count_real_alive_players(state)
    if real <= 1:
        if real == 0 or state.settings.game_type in (GameType.Multiplayer, GameType.Competitive):
            return winner.id
    if rules.win_by_extermination and count_alive_players(state) == 1:
        return winner.id
    if rules.turn_limit >= 1:
        return winner.id if state.current_turn >= rules.turn_limit else None
    if rules.win_by_capital and count_capitals(state, winner) == state.player_count:
        return winner.id
    if rules.score_limit >= 1 and winner.score >= rules.score_limit:
        return winner.id
    return None
