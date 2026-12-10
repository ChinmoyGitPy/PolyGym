"""Actions: the state changes commands push onto GameState.ActionStack (spec 02, spec 11).

The stack is LIFO: `push(state, a)` then `push(state, b)` runs `b` first. `push_sub(state, [a, b])` models
ActionBase.CommitSubActionsToStack, which runs sub-actions in insertion order (spec 11 §0).
`drain(state)` is ActionManager.Update: pop the last action, run it if `is_valid`, repeat.
"""
from .enums import (NATURE_PLAYER_ID, TribeType, DeathCondition, CityReward, GridDirection, PlayerAbility, TileEffect, CommandTriggerType, DiplomacyMessageType, DiplomacyRelationState,
                    GameStateState, ImprovementAbility, ImprovementEffect, ImprovementType, MoveReason, ResourceType,
                    RuinsReward, TaskType, TechType, Terrain, TileEffect, TribeAbility, UnitAbility, UnitEffect,
                    UnitType)
from .gamedata import DATA
from .state import (DIRECTION_OFFSETS, CommandTrigger, DiplomacyMessage, ImprovementState, Task, UnitState,
                    chebyshev, direction_between)
from . import rules as R

MAX_ACTIONS_PER_DRAIN = 200000


def push(state, action):
    state.action_stack.append(action)


def push_sub(state, actions):
    """CommitSubActionsToStack 0x027531e8: sub-actions run in insertion order."""
    for a in reversed(actions):
        state.action_stack.append(a)


def drain(state):
    """ActionManager.Update 0x027539e4: LIFO, IsValid checked when popped."""
    n = 0
    while state.action_stack:
        a = state.action_stack.pop()
        if a.is_valid(state):
            a.execute(state)
        n += 1
        if n > MAX_ACTIONS_PER_DRAIN:
            raise RuntimeError("action stack did not settle")


class Action:
    def __init__(self, player_id):
        self.player_id = player_id

    def is_valid(self, state) -> bool:
        return True

    def execute(self, state):
        raise NotImplementedError

    def __repr__(self):
        fields = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())
        return f"{type(self).__name__}({fields})"


# =================================================================================================
# Bookkeeping
# =================================================================================================
class IncreaseCurrencyAction(Action):
    def __init__(self, player_id, amount=1):
        super().__init__(player_id)
        self.amount = amount

    def execute(self, state):
        p = state.player(self.player_id)
        if p is not None:
            p.currency += self.amount


class IncreaseScoreAction(Action):
    def __init__(self, player_id, amount):
        super().__init__(player_id)
        self.amount = amount

    def execute(self, state):
        p = state.player(self.player_id)
        if p is not None:
            p.score = max(0, p.score + self.amount)


class DecreaseScoreAction(IncreaseScoreAction):
    def execute(self, state):
        p = state.player(self.player_id)
        if p is not None:
            p.score = max(0, p.score - self.amount)


def add_score(state, pid, amount):
    p = state.player(pid)
    if p is not None:
        p.score = max(0, p.score + amount)


class GameOverAction(Action):
    """Sets CurrentState = FinalTurn; invalid once the game is in FinalTurn or Ended."""

    def __init__(self, player_id, winner_id):
        super().__init__(player_id)
        self.winner_id = winner_id

    def is_valid(self, state):
        return state.state not in (GameStateState.FinalTurn, GameStateState.Ended)

    def execute(self, state):
        state.state = GameStateState.FinalTurn
        state.winner_id = self.winner_id


def push_game_over_if_won(state, pid):
    w = R.try_get_winner(state)
    if w is not None:
        push(state, GameOverAction(pid, w))


# =================================================================================================
# Tasks (spec 06 §3)
# =================================================================================================
def enable_task(state, player, ttype):
    if player is None or player.get_task(ttype) is not None:
        return
    player.tasks.append(Task(ttype, started=True))


def task_completed_now(state, player, task) -> bool:
    t = task.type
    if t == TaskType.Pacifist:
        return task.counter >= 5
    if t == TaskType.Genius:
        return all(player.has_tech(x) for x in DATA.all_tech_for_tribe(player.tribe))
    if t == TaskType.Network:
        return sum(1 for tl in state.map.tiles if tl.is_city and tl.owner == player.id
                   and tl.coordinates != player.start_tile
                   and tl.improvement.connected_to_capital_of == player.id) >= 5
    if t == TaskType.Wealth:
        return player.currency >= 100
    if t == TaskType.Killer:
        return player.kills >= 10
    if t == TaskType.Metropolis:
        return any(tl.is_city and tl.owner == player.id and tl.improvement.level >= 5 for tl in state.map.tiles)
    if t == TaskType.Explorer:
        return all(tl.get_explored(player.id) for tl in state.map.tiles)
    if t == TaskType.ExploreLighthouses:
        corners = [(0, 0), (0, state.map.height - 1), (state.map.width - 1, 0),
                   (state.map.width - 1, state.map.height - 1)]
        return all(state.tile(c).get_explored(player.id) for c in corners)
    return False


def check_task(state, player, ttype):
    """GameState.CheckTask 0x027b0528: evaluate a started task; completion is recorded."""
    if player is None:
        return
    task = player.get_task(ttype)
    if task is None or not task.started or task.completed:
        return
    if task_completed_now(state, player, task):
        task.completed = True


def reset_pacifist(state, player):
    task = player.get_task(TaskType.Pacifist) if player is not None else None
    if task is not None:
        task.counter = 0


# =================================================================================================
# Exploration & meeting (spec 04 §5, spec 06 §1)
# =================================================================================================
def explore_tile(state, pid, tile, use_actions=True):
    """ActionUtils.ExploreTile: reveal, flag route update, +5 score, first-meet discovery."""
    if tile.get_explored(pid):
        return
    tile.set_explored(pid)
    state.flag_update_routes = True
    player = state.player(pid)
    if use_actions:
        push(state, IncreaseScoreAction(pid, R.EXPLORE_VALUE))
    else:
        add_score(state, pid, R.EXPLORE_VALUE)
    if player is None or pid == NATURE_PLAYER_ID:
        return
    u = R.visible_unit(state, tile, pid)
    if u is not None and u.owner != pid and u.owner != NATURE_PLAYER_ID and not player.knows(u.owner):
        if use_actions:
            push(state, MeetAction(pid, u.owner, tile.coordinates))
    if tile.is_city and tile.owner not in (0, pid) and not player.knows(tile.owner):
        if use_actions:
            push(state, MeetAction(pid, tile.owner, tile.coordinates))
    if tile.has_improvement(ImprovementType.LightHouse):
        task = player.get_task(TaskType.ExploreLighthouses)
        cap = R.current_capital(state, player)
        if use_actions:
            if cap is not None:
                push(state, IncreasePopulationAction(pid, tile.coordinates, cap))
            push(state, ImprovementLevelUpAction(pid, tile.coordinates))
        if task is None:
            enable_task(state, player, TaskType.ExploreLighthouses)
        check_task(state, player, TaskType.ExploreLighthouses)


def explore_from_tile(state, pid, tile, sight, use_actions=True):
    """ActionUtils.ExploreFromTile: Mountain observers see radius 2 (spec 04 §5.2)."""
    if tile.terrain == Terrain.Mountain:
        sight = 2
    for t in state.area_sorted(tile.coordinates, sight, True, True):
        explore_tile(state, pid, t, use_actions)


class ExploreAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def is_valid(self, state):
        t = state.tile(self.coords)
        return t is not None and not t.get_explored(self.player_id)

    def execute(self, state):
        explore_tile(state, self.player_id, state.tile(self.coords), True)


class MeetAction(Action):
    """MeetAction.ExecuteDefault 0x0277b694: knownPlayers, FirstMeet, first-meet stars."""

    def __init__(self, player_id, other_id, coords):
        super().__init__(player_id)
        self.other_id = other_id
        self.coords = coords

    def is_valid(self, state):
        p = state.player(self.player_id)
        return p is not None and not p.knows(self.other_id) and self.other_id not in (0, self.player_id)

    def execute(self, state):
        p, o = state.player(self.player_id), state.player(self.other_id)
        if o is None:
            return
        p.known_players.append(self.other_id)
        p.relation(self.other_id).first_meet = state.current_turn
        stars = 2 * min(5, -(-o.score // 1000)) + (3 if (state.version >= 123 and state.player_count == 2
                                                        and o.id == 1) else 1)
        p.currency += stars
        if DATA.has_player_ability(p, PlayerAbility.CapitalVision):
            cap = state.tile(o.start_tile)
            if cap is not None and not cap.get_explored(p.id):
                push(state, ExploreAction(p.id, cap.coordinates))


# =================================================================================================
# Population, levels, rewards (spec 05 §3.4, spec 11 §3)
# =================================================================================================
class IncreasePopulationAction(Action):
    def __init__(self, player_id, source, target):
        super().__init__(player_id)
        self.source = source
        self.target = target

    def execute(self, state):
        city = state.tile(self.target)
        if city is None or not city.is_city:
            return
        before = R.improvement_score(state, city)
        city.improvement.add_population(1)
        push(state, IncreaseScoreAction(self.player_id, R.improvement_score(state, city) - before))
        if city.owner == state.current_player.id and city.improvement.should_level_up():
            push(state, CityLevelUpAction(self.player_id, self.target))


class DecreasePopulationAction(Action):
    def __init__(self, player_id, target):
        super().__init__(player_id)
        self.target = target

    def execute(self, state):
        city = state.tile(self.target)
        if city is None or not city.is_city:
            return
        before = R.improvement_score(state, city)
        city.improvement.add_population(-1)
        add_score(state, city.owner, R.improvement_score(state, city) - before)


class CityLevelUpAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        city = state.tile(self.coords)
        if city is None or not city.is_city or not city.improvement.should_level_up():
            return
        level_up_city(state, self.player_id, city)
        check_task(state, state.player(city.owner), TaskType.Metropolis)


def level_up_city(state, pid, city):
    """ActionUtils.LevelUpCity 0x0275a618."""
    imp = city.improvement
    imp.level_up()
    push(state, IncreaseScoreAction(city.owner, R.level_up_score(imp)))
    enable_task(state, state.player(city.owner), TaskType.Metropolis)
    state.pending_triggers.append(CommandTrigger(city.owner, CommandTriggerType.CityLevelUp, city.coordinates))


class ModifyProductionAction(Action):
    def __init__(self, player_id, coords, amount):
        super().__init__(player_id)
        self.coords = coords
        self.amount = amount

    def execute(self, state):
        state.tile(self.coords).improvement.production += self.amount


class CityRewardAction(Action):
    """CityRewardAction.Execute 0x027633a0."""

    def __init__(self, player_id, coords, reward):
        super().__init__(player_id)
        self.coords = coords
        self.reward = reward

    def execute(self, state):
        city = state.tile(self.coords)
        imp = city.improvement
        imp.rewards.append(self.reward)
        r = self.reward
        if r in (CityReward.Workshop, CityReward.Park):
            push(state, ModifyProductionAction(self.player_id, self.coords, 1))
        if r == CityReward.Park:
            imp.base_score += 250
            push(state, IncreaseScoreAction(self.player_id, 250))
        elif r == CityReward.BorderGrowth:
            imp.border_size += 1
            push(state, UpdateCityConnectionsAction(self.player_id, [p.id for p in state.players]))
            push(state, UpdateRoutesAction(self.player_id))
            push(state, RuleAreaAction(self.player_id, self.coords))
            if state.player(self.player_id).tribe == TribeType.Polaris:    # AddBorderGrowthActions 0x027639c8
                push(state, FreezeAreaAction(self.player_id, self.coords, imp.border_size, False, True))
        elif r == CityReward.SuperUnit:
            train_on_occupied_space(state, self.player_id, self.coords,
                                    DATA.unit_override(UnitType.Giant, state.player(self.player_id).tribe))
        elif r == CityReward.Resources:
            for _ in range(5):
                push(state, IncreaseCurrencyAction(self.player_id, 1))
        elif r == CityReward.PopulationGrowth:
            for _ in range(3):
                push(state, IncreasePopulationAction(self.player_id, self.coords, self.coords))
        elif r == CityReward.Explorer:
            push(state, ScoutMoveAction(self.player_id, state.next_unit_id(), 12,
                                        state.random_hash.get_hash(city.x, city.y), self.coords, []))


class ImprovementLevelUpAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def is_valid(self, state):
        t = state.tile(self.coords)
        return t is not None and t.improvement is not None and \
            t.improvement.level < R.calculate_improvement_level(state, t)

    def execute(self, state):
        t = state.tile(self.coords)
        t.improvement.level += 1
        for g in t.improvement.data.growth_rewards:
            if t.ruling_city is not None:
                for _ in range(g.population):
                    push(state, IncreasePopulationAction(self.player_id, self.coords, t.ruling_city))
            if g.score > 0:
                push(state, IncreaseScoreAction(t.owner or self.player_id, g.score))


class ImprovementLevelDownAction(Action):
    def __init__(self, player_id, coords, amount=1):
        super().__init__(player_id)
        self.coords = coords
        self.amount = amount

    def is_valid(self, state):
        t = state.tile(self.coords)
        return t is not None and t.improvement is not None and \
            t.improvement.level > R.calculate_improvement_level(state, t)

    def execute(self, state):
        t = state.tile(self.coords)
        t.improvement.level -= self.amount
        for g in t.improvement.data.growth_rewards:
            if t.ruling_city is not None:
                for _ in range(g.population):
                    push(state, DecreasePopulationAction(self.player_id, t.ruling_city))
            if g.score > 0:
                add_score(state, t.owner, -g.score)


def update_improvement_level(state, pid, tile) -> int:
    """ActionUtils.UpdateImprovementLevel 0x02759d30: push level changes; returns the target level."""
    target = R.calculate_improvement_level(state, tile)
    cur = tile.improvement.level
    if tile.improvement.type != ImprovementType.City:
        for _ in range(max(0, target - cur)):
            push(state, ImprovementLevelUpAction(pid, tile.coordinates))
        for _ in range(max(0, cur - target)):
            push(state, ImprovementLevelDownAction(pid, tile.coordinates, 1))
    return target


def check_surrounding_area(state, pid, tile):
    """ActionUtils.CheckSurroundingArea 0x02759bf4."""
    for t in state.area(tile.coordinates, 1, True, True):
        if t.improvement is not None and t.improvement.data.growth_rewards:
            update_improvement_level(state, pid, t)


# =================================================================================================
# Territory, capture, connections (spec 11 §1, §2, §4, §11)
# =================================================================================================
def city_area_sorted(state, city):
    """ActionUtils.GetCityAreaSorted 0x0275936c."""
    return [t for t in state.area_sorted(city.coordinates, city.improvement.border_size, True, True)
            if t.ruling_city is None or t.ruling_city == city.coordinates]


def rule_area(state, pid, city, use_actions=True):
    """ActionUtils.RuleArea 0x027596f0 (spec 11 §2)."""
    player = state.player(pid)
    for t in state.area(city.coordinates, city.improvement.border_size, True, True):
        if t.ruling_city is None or t.ruling_city == city.coordinates:
            prev = t.owner
            t.owner = pid
            t.ruling_city = city.coordinates
            if t.is_city:
                # cities += 1, then the previous owner (possibly the claimer itself) loses one, so a re-claim
                # of an own city nets to zero (spec 11 §2).
                player.cities += 1
                prevp = state.player(prev) if prev != 0 else None
                if prevp is not None:
                    prevp.cities -= 1
                    if use_actions and prevp.id != pid and not R.is_alive(state, prevp):
                        push(state, WipePlayerAction(pid, prevp.id))
            if prev != pid:
                s = R.TILE_VALUE + (R.improvement_score(state, t) if t.improvement is not None else 0)
                if use_actions:
                    push(state, IncreaseScoreAction(pid, s))
                    if prev not in (0, NATURE_PLAYER_ID) and state.player(prev) is not None:
                        push(state, DecreaseScoreAction(prev, s))
                else:
                    add_score(state, pid, s)
                    if prev not in (0, NATURE_PLAYER_ID):
                        add_score(state, prev, -s)
            explore_tile(state, pid, t, use_actions)
        else:
            explore_tile(state, pid, t, use_actions)
        if use_actions:
            check_surrounding_area(state, pid, t)


class RuleAreaAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        rule_area(state, self.player_id, state.tile(self.coords), True)


class CaptureCityAction(Action):
    """CaptureCityAction.ExecuteDefault 0x02761718 (spec 11 §1)."""

    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        pid, C = self.player_id, state.tile(self.coords)
        player = state.player(pid)
        if C.unit is not None and not C.unit.has(UnitAbility.Independent):
            C.unit.home = C.coordinates
        for u in state.units():
            if u.owner != pid and u.home == C.coordinates:
                u.home = None
        player.cities += 1
        old = C.owner
        oldp = state.player(old) if old != 0 else None
        if oldp is not None:
            oldp.cities -= 1
        area = list(reversed(city_area_sorted(state, C)))
        queued, new_tiles = [], []
        for t in area:
            if t.owner != pid:
                s = R.TILE_VALUE + (R.improvement_score(state, t) if (t.improvement is not None and t is not C) else 0)
                queued.append(IncreaseScoreAction(pid, s))
                if t.owner == 0:
                    new_tiles.append(t)
                else:
                    queued.append(DecreaseScoreAction(t.owner, s))
            t.owner = pid
            t.ruling_city = C.coordinates
        if C.improvement.level > 1:
            enable_task(state, player, TaskType.Metropolis)
            check_task(state, player, TaskType.Metropolis)
        state.action_stack.extend(queued)
        for t in new_tiles:
            if t.improvement is not None and t is not C:
                for _ in range(R.population_at_level(t.improvement.data, t.improvement.level)):
                    push(state, IncreasePopulationAction(pid, t.coordinates, C.coordinates))
        push_game_over_if_won(state, pid)
        if oldp is not None and not R.is_alive(state, oldp):
            push(state, WipePlayerAction(pid, oldp.id))
        score = R.improvement_score(state, C)
        add_score(state, pid, score)
        if old != 0:
            push(state, DecreaseScoreAction(old, score))
        spread = DATA.tribes[player.tribe].has(TribeAbility.Spread)
        for t in reversed(city_area_sorted(state, C)):
            if spread and player.tribe == TribeType.Polaris:   # other Spread tribes change climate (cosmetic)
                push(state, FreezeTileAction(pid, t.coordinates))
            check_surrounding_area(state, pid, t)
        for t in state.area(C.coordinates, C.improvement.border_size, True, True):
            if not t.get_explored(pid):
                push(state, ExploreAction(pid, t.coordinates))
        if C.capital_of != 0:
            cap_owner = state.player(C.capital_of)
            if cap_owner is not None:
                for p in state.players:
                    if R.embassy_level(cap_owner, p.id) > 0:
                        push(state, DestroyEmbassyAction(p.id, cap_owner.id))
        if old != 0 and oldp is not None:
            modify_relations_from_attack(state, player, old)
        C.terrain = Terrain.Field
        if state.player(pid) and DATA.tribes[player.tribe].has(TribeAbility.Flooded):
            C.flood()
        else:
            C.drain()


def connected_cities(state, player):
    """MapDataExtensions.FindConnectedCities 0x027c52f8: stack DFS over HasMatchingTransportPath."""
    start = state.tile(player.start_tile)
    if start is None or start.owner != player.id:
        return []

    def connectable(t):
        return t.has_road or (t.improvement is not None and (t.is_city or t.improvement.data.is_route_opener))

    visited, out, stack, pops = set(), [], [start], 0
    while stack and pops < 10000:
        u = stack.pop()
        pops += 1
        if u.coordinates in visited:
            continue
        visited.add(u.coordinates)
        if u.is_city and u is not start:
            out.append(u.coordinates)
        for v in state.neighbors(u.coordinates):
            if v.coordinates in visited:
                continue
            if v.owner not in (0, u.owner) and not R.has_peace_with(state.player(u.owner), v.owner):
                continue
            if (connectable(u) and connectable(v)) or (u.has_route and v.has_route):
                stack.append(v)
    return out


class UpdateCityConnectionsAction(Action):
    """ActionUtils.UpdateCityConnections 0x0275a768 per listed player (spec 11 §11)."""

    def __init__(self, player_id, player_ids):
        super().__init__(player_id)
        self.player_ids = list(player_ids)

    def execute(self, state):
        for pid in self.player_ids:
            p = state.player(pid)
            if p is None or pid == NATURE_PLAYER_ID:
                continue
            conn = set(connected_cities(state, p))
            for t in state.map.tiles:
                if not t.is_city or t.owner != pid or t.coordinates == p.start_tile:
                    continue
                rec = t.improvement.connected_to_capital_of
                if t.coordinates in conn:
                    if rec == 0:
                        push(state, ConnectCityAction(pid, t.coordinates))
                    elif rec != pid:
                        push(state, ChangeCityConnectionAction(pid, t.coordinates))
                else:
                    push(state, DisconnectCityAction(pid, t.coordinates))


class ConnectCityAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def is_valid(self, state):
        t = state.tile(self.coords)
        return t is not None and t.is_city and t.improvement.connected_to_capital_of != self.player_id

    def execute(self, state):
        p = state.player(self.player_id)
        enable_task(state, p, TaskType.Network)
        push(state, IncreasePopulationAction(self.player_id, self.coords, p.start_tile))
        push(state, IncreasePopulationAction(self.player_id, self.coords, self.coords))
        state.tile(self.coords).improvement.connected_to_capital_of = self.player_id
        check_task(state, p, TaskType.Network)


class ChangeCityConnectionAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def is_valid(self, state):
        t = state.tile(self.coords)
        return t is not None and t.is_city and t.improvement.connected_to_capital_of not in (0, self.player_id)

    def execute(self, state):
        t = state.tile(self.coords)
        prev = state.player(t.improvement.connected_to_capital_of)
        p = state.player(self.player_id)
        push(state, IncreasePopulationAction(self.player_id, self.coords, p.start_tile))
        if prev is not None:
            push(state, DecreasePopulationAction(self.player_id, prev.start_tile))
        t.improvement.connected_to_capital_of = self.player_id
        check_task(state, p, TaskType.Network)


class DisconnectCityAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def is_valid(self, state):
        t = state.tile(self.coords)
        return t is not None and t.is_city and t.improvement.connected_to_capital_of != 0

    def execute(self, state):
        t = state.tile(self.coords)
        rec = state.player(t.improvement.connected_to_capital_of)
        if rec is not None:
            push(state, DecreasePopulationAction(self.player_id, rec.start_tile))
        push(state, DecreasePopulationAction(self.player_id, self.coords))
        t.improvement.connected_to_capital_of = 0


def find_path_between_routers(state, player, a, b, moves):
    """FindPathBetweenRouters 0x027c4d80 (spec 11 §11)."""
    ad = a.improvement.data
    if chebyshev(a.coordinates, b.coordinates) > ad.range:
        return []
    bd = b.improvement.data
    allowed = [t for t in ad.routes if (t in bd.routes and t in moves) or b.is_city]
    if not allowed:
        return []
    s = R.settings_for_router(state, player, allowed)
    path = R.get_path(state, a.coordinates, b.coordinates, ad.range, settings=s)
    return path or []


class UpdateRoutesAction(Action):
    """MapDataExtensions.UpdateRoutes 0x027c4344."""

    def execute(self, state):
        for t in state.map.tiles:
            t.had_route = t.has_route
            t.has_route = False
        for p in state.players:
            if p.id == NATURE_PLAYER_ID:
                continue
            routers = [t for t in state.map.tiles if t.owner == p.id and t.improvement is not None
                       and t.improvement.data.is_route_opener]
            cities = [t for t in state.map.tiles if t.owner == p.id and t.is_city]
            moves = DATA.unlocked_movements(p)
            for i, a in enumerate(routers):
                for b in routers[i + 1:]:
                    for c in find_path_between_routers(state, p, a, b, moves):
                        state.tile(c).has_route = True
                if a.improvement.data.has(ImprovementAbility.Network):
                    for c_tile in cities:
                        for c in find_path_between_routers(state, p, a, c_tile, moves):
                            state.tile(c).has_route = True


class RunDeferredAction(Action):
    """RunDeferredAction.Execute 0x02781ea8: only while HasFlaggedNeedForUpdateRoutes."""

    def is_valid(self, state):
        return state.flag_update_routes

    def execute(self, state):
        push(state, UpdateCityConnectionsAction(self.player_id, [self.player_id]))
        push(state, UpdateRoutesAction(self.player_id))
        state.flag_update_routes = False


# =================================================================================================
# Diplomacy actions (spec 06 §1)
# =================================================================================================
def modify_relations_from_attack(state, attacker, opp_id):
    """ModifyDiplomacyRelationsFromAttack 0x027e5c14."""
    if opp_id in (0, NATURE_PLAYER_ID) or state.player(opp_id) is None:
        return
    opp = state.player(opp_id)
    r = attacker.relation(opp_id)
    r.previous_attack_turn = r.last_attack_turn
    r.last_attack_turn = state.current_turn
    opp.relation(attacker.id).previous_attack_turn = state.current_turn
    push(state, DestroyEmbassyAction(attacker.id, opp_id))
    push(state, DestroyEmbassyAction(opp_id, attacker.id))


class DestroyEmbassyAction(Action):
    """Removes the embassy `player_id` holds in `other_id`'s capital (valid only while it exists)."""

    def __init__(self, player_id, other_id):
        super().__init__(player_id)
        self.other_id = other_id

    def is_valid(self, state):
        host = state.player(self.other_id)
        return host is not None and R.embassy_level(host, self.player_id) > 0

    def execute(self, state):
        state.player(self.other_id).relation(self.player_id).embassy_level = 0


class EstablishEmbassyAction(Action):
    def __init__(self, player_id, other_id):
        super().__init__(player_id)
        self.other_id = other_id

    def execute(self, state):
        p, o = state.player(self.player_id), state.player(self.other_id)
        p.currency -= R.embassy_cost(state, p)
        r = o.relation(p.id)
        r.embassy_level = 1
        r.embassy_build_turn = state.current_turn
        for t in state.area(o.start_tile, 1, True, True):
            if not t.get_explored(p.id):
                push(state, ExploreAction(p.id, t.coordinates))


class PeaceTreatyAction(Action):
    def __init__(self, player_id, other_id):
        super().__init__(player_id)
        self.other_id = other_id

    def execute(self, state):
        o = state.player(self.other_id)
        o.messages.append(DiplomacyMessage(DiplomacyMessageType.PeaceRequest, self.player_id))


class PeaceRequestResponseAction(Action):
    def __init__(self, player_id, other_id, accepted):
        super().__init__(player_id)
        self.other_id = other_id
        self.accepted = accepted

    def execute(self, state):
        p = state.player(self.player_id)
        p.messages = [m for m in p.messages if not (m.type == DiplomacyMessageType.PeaceRequest
                                                     and m.sender == self.other_id)]
        if self.accepted:
            o = state.player(self.other_id)
            p.relation(o.id).state = DiplomacyRelationState.Peace
            o.relation(p.id).state = DiplomacyRelationState.Peace


class BreakPeaceAction(Action):
    def __init__(self, player_id, other_id):
        super().__init__(player_id)
        self.other_id = other_id

    def execute(self, state):
        p, o = state.player(self.player_id), state.player(self.other_id)
        for a, b in ((p, o), (o, p)):
            r = a.relation(b.id)
            r.state = DiplomacyRelationState.CoolDown
            r.last_peace_broken_turn = state.current_turn
        for t in state.map.tiles:
            u = t.unit
            if u is not None and u.owner == p.id:
                if t.owner == o.id:
                    push(state, DisbandUnitAction(p.id, t.coordinates, get_paid=False))
                else:
                    u.make_exhausted()


class ReceiveDiplomacyMessageAction(Action):
    def __init__(self, player_id, sender):
        super().__init__(player_id)
        self.sender = sender

    def execute(self, state):
        state.pending_triggers.append(CommandTrigger(self.player_id, CommandTriggerType.PeaceRequest,
                                                     None, self.sender))


# =================================================================================================
# Units: train, move, attack, kill, heal (spec 03, spec 04 §4, spec 05 §5)
# =================================================================================================
def new_unit(state, pid, utype, coords, home=None):
    data = DATA.units[utype]
    return UnitState(id=state.next_unit_id(), owner=pid, type=utype, coordinates=coords, home=home,
                     health=data.health, created_turn=state.current_turn, moved=True, attacked=True,
                     previous_turn_end_coordinates=coords)


def train_unit(state, pid, utype, tile, home=None):
    """ActionUtils.TrainUnit 0x027557b0: units start exhausted; a trained vehicle carries a Warrior."""
    unit = new_unit(state, pid, utype, tile.coordinates, home)
    if unit.data.is_vehicle:
        tribe = state.player(pid).tribe
        unit.passenger = new_unit(state, pid, DATA.unit_override(UnitType.Warrior, tribe), tile.coordinates, home)
    tile.unit = unit
    return unit


class TrainAction(Action):
    """TrainAction.ExecuteDefault 0x02786ab4."""

    def __init__(self, player_id, utype, coords, cost, home=Ellipsis):
        super().__init__(player_id)
        self.utype = utype
        self.coords = coords
        self.cost = cost
        self.home = home

    def execute(self, state):
        p = state.player(self.player_id)
        tile = state.tile(self.coords)
        if tile.unit is not None:
            return
        p.currency -= self.cost
        home = (tile.ruling_city if tile.ruling_city is not None else self.coords) if self.home is Ellipsis else self.home
        unit = train_unit(state, self.player_id, self.utype, tile, home)
        unit.direction = direction_between(self.coords, (state.map.width // 2, state.map.height // 2))
        push(state, IncreaseScoreAction(self.player_id, R.unit_score(state, unit)))
        if unit.has(UnitAbility.Stomp):
            area_damage(state, unit)
        if unit.has(UnitAbility.Tentacles):
            update_tentacles(state)
        explore_from_tile(state, self.player_id, tile, unit.data.sight_range, True)
        check_surrounding_area(state, self.player_id, tile)


def train_on_occupied_space(state, pid, coords, utype):
    """ActionUtils.TrainUnitOnOccupiedSpace 0x02754f34: TrainAction first pushed, then push/kill the
    occupant (LIFO: the push runs first)."""
    tile = state.tile(coords)
    push(state, TrainAction(pid, utype, coords, 0))
    if tile.unit is not None:
        try_push_unit(state, pid, tile)


def try_push_unit(state, pid, tile):
    """ActionUtils.TryPushUnitDefault 0x027552bc (spec 10 §4.5)."""
    occ = tile.unit
    d0 = int(occ.direction) if int(occ.direction) < 8 else 0
    if occ.owner != pid:
        d0 = (d0 + 4) % 8
    fallback = None
    for i in range(1, 9):
        s = 1 if i % 2 else -1
        d = GridDirection((d0 + s * (i >> 1)) % 8)
        dx, dy = DIRECTION_OFFSETS[d]
        cand = state.tile((tile.x + dx, tile.y + dy))
        if cand is None or cand.unit is not None:
            continue
        if occ.data.is_vehicle and tile.is_water and cand.is_land:
            if fallback is None:
                fallback = cand
            continue
        path = R.get_path(state, tile.coordinates, cand.coordinates, 1, occ)
        if path is not None:
            push(state, MoveAction(occ.owner, occ.id, path, MoveReason.Push))
            return
    if fallback is not None:
        path = R.get_path(state, tile.coordinates, fallback.coordinates, 1, occ)
        if path is not None:
            push(state, MoveAction(occ.owner, occ.id, path, MoveReason.Push))
            return
    push(state, KillUnitAction(pid, tile.coordinates))


class MoveAction(Action):
    """MoveAction.ExecuteDefault (spec 04 §4)."""

    def __init__(self, player_id, unit_id, path, reason=MoveReason.Command):
        super().__init__(player_id)
        self.unit_id = unit_id
        self.path = list(path)
        self.reason = reason

    def execute(self, state):
        src, dst = state.tile(self.path[0]), state.tile(self.path[-1])
        unit = src.unit
        if unit is None or unit.id != self.unit_id or (dst.unit is not None and dst.unit is not unit):
            return
        if not (unit.has(UnitAbility.Escape) and self.reason == MoveReason.Attack):
            unit.moved = True
        if unit.has(UnitAbility.Skate) and dst.terrain != Terrain.Ice:
            unit.make_exhausted()
        src.unit = None
        dst.unit = unit
        unit.coordinates = dst.coordinates
        if len(self.path) >= 2:
            unit.direction = direction_between(self.path[-2], self.path[-1])
        if unit.passenger is not None:
            unit.passenger.coordinates = dst.coordinates
        owner = state.player(unit.owner)
        if dst.has_effect(TileEffect.Tentacle) and owner is not None:      # tentacle ambush 0x0277e1cc
            tt = tentacle_owner(state, dst, owner)
            if tt is not None:
                r = R.battle_results(state, tt.unit, unit, True, False, need_move=False)
                push(state, AttackAction(tt.unit.owner, tt.coordinates, dst.coordinates, r.attack_damage))
        if unit.has(UnitAbility.AutoHeal) and self.reason != MoveReason.Push:
            push(state, HealAction(unit.owner, dst.coordinates, 0))
        check_step_on_poison(state, unit, dst)
        check_bubble_step(state, unit, dst)
        if unit.has(UnitAbility.Tentacles):
            update_tentacles(state)
        if unit.has(UnitAbility.AutoFreeze) and self.reason != MoveReason.Push:
            push(state, FreezeAreaAction(unit.owner, dst.coordinates, 1, True, False))
        if unit.has(UnitAbility.Stomp) and self.reason != MoveReason.Push:
            area_damage(state, unit)
        if unit.has(UnitAbility.AutoFlood):
            push(state, FloodTileAction(unit.owner, dst.coordinates))
        if unit.has(UnitAbility.Algae):
            for c in self.path:
                pt = state.tile(c)
                if pt.is_water and not pt.has_effect(TileEffect.Algae):
                    push(state, BuildAction(unit.owner, ImprovementType.AlgaeSpawn, c, deduct_cost=False))
        if unit.has_follower and len(self.path) >= 2:                   # pull the centipede body along
            f = state.find_unit(unit.follower)
            if f is not None and chebyshev(f.coordinates, dst.coordinates) >= 2:
                push(state, MoveAction(f.owner, f.id, [f.coordinates, self.path[-2]], MoveReason.Command))
        emb = R.will_unit_embark(state, unit, dst)
        if emb == 1:
            push(state, EmbarkAction(unit.owner, dst.coordinates))
        elif emb == 2:
            push(state, DisembarkAction(unit.owner, dst.coordinates))
        sight = unit.data.sight_range
        for c in self.path:
            explore_from_tile(state, unit.owner, state.tile(c), sight, True)


class EmbarkAction(Action):
    """EmbarkAction.ExecuteDefault 0x0276a0e8: land unit -> boat carrying it."""

    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        tile = state.tile(self.coords)
        land = tile.unit
        if land is None or land.passenger is not None or land.data.is_vehicle:
            return
        if land.type == UnitType.Giant:
            ctype = UnitType.Juggernaut
        elif land.type == UnitType.Dagger:
            ctype = UnitType.Pirate
        elif land.has(UnitAbility.Hide):
            ctype = UnitType.Cloak_Boat
        else:
            ctype = UnitType.Transportship
        carrier = new_unit(state, land.owner, ctype, self.coords, land.home)
        carrier.passenger = land
        if not carrier.has(UnitAbility.Protect):
            carrier.health = land.health
        carrier.direction = land.direction
        carrier.effects = list(land.effects)
        carrier.make_exhausted()
        tile.unit = carrier
        if carrier.has(UnitAbility.Stomp):
            area_damage(state, carrier)


class DisembarkAction(Action):
    """DisembarkAction.ExecuteDefault 0x02768df4: boat -> its passenger on land."""

    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        tile = state.tile(self.coords)
        boat = tile.unit
        if boat is None or boat.passenger is None:
            return
        land = boat.passenger
        if not boat.has(UnitAbility.Protect):
            land.health = boat.health
        land.direction = boat.direction
        land.coordinates = self.coords
        land.make_exhausted()
        tile.unit = land
        delta = R.unit_score(state, land) - R.unit_score(state, boat)
        if delta:
            add_score(state, land.owner, delta)


class AttackAction(Action):
    """AttackAction.Execute 0x0275c480 -> ActionUtils.PerformAttack (spec 03 §4, spec 11 §7)."""

    def __init__(self, player_id, origin, target, damage, move_to=False):
        super().__init__(player_id)
        self.origin = origin
        self.target = target
        self.damage = damage
        self.move_to = move_to

    def execute(self, state):
        perform_attack(state, self.player_id, self.origin, self.target, self.damage)


def perform_attack(state, pid, origin, target, damage):
    ttile = state.tile(target)
    defender = ttile.unit
    otile = state.tile(origin) if origin is not None else None
    attacker = otile.unit if otile is not None else None
    if defender is None:
        if attacker is not None and attacker.has(UnitAbility.Drench) and R.is_floodable(ttile):
            push(state, FloodTileAction(pid, target))
        return
    if attacker is not None and origin != target:
        pid = attacker.owner
        attacker.direction = direction_between(origin, target)
        defender.direction = direction_between(target, origin)
        attacker.remove_effect(UnitEffect.Boosted)
    defender.remove_effect(UnitEffect.Boosted)
    defender.remove_effect(UnitEffect.Swift)
    defender.remove_effect(UnitEffect.Bubble)
    dmg = min(damage, defender.health)
    defender.health -= dmg
    ap, vp = state.player(pid), state.player(defender.owner)
    if defender.health == 0:
        if defender.owner != NATURE_PLAYER_ID and ap is not None:
            ap.kills += 1
            enable_task(state, ap, TaskType.Killer)
            check_task(state, ap, TaskType.Killer)
            if attacker is not None and origin is not None and not attacker.data.is_vehicle \
                    and not attacker.data.hidden and not attacker.has(UnitAbility.Static):
                attacker.xp += 1
        if vp is not None:
            vp.casualties += 1
        push(state, KillUnitAction(pid, target))
    elif attacker is not None and attacker.has(UnitAbility.Poison):
        push(state, PoisonUnitAction(pid, origin, target))
    if attacker is not None and attacker.has(UnitAbility.Drench) and R.is_floodable(ttile):
        push(state, FloodTileAction(pid, target))


class KillUnitAction(Action):
    """ActionUtils.KillUnit (spec 03 §4)."""

    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        tile = state.tile(self.coords)
        u = tile.unit
        if u is None:
            return
        u.health = 0
        if u.follower:                                   # unlink the centipede chain
            f = state.find_unit(u.follower)
            if f is not None:
                f.leader = 0
        if u.leader:
            lead = state.find_unit(u.leader)
            if lead is not None:
                lead.follower = 0
        if u.has_effect(UnitEffect.Poisoned):
            spawn_spore_resource(state, self.player_id, tile)
        push(state, DecreaseScoreAction(u.owner, R.unit_score(state, u)))
        tile.unit = None
        if u.has(UnitAbility.Tentacles):
            update_tentacles(state)
        owner = state.player(u.owner)
        if owner is not None and state.settings.rules.death_condition == DeathCondition.Units \
                and not R.is_alive(state, owner):
            push(state, WipePlayerAction(self.player_id, owner.id))


class HealAction(Action):
    """HealAction.ExecuteDefault 0x02771d60 (spec 11 §6)."""

    def __init__(self, player_id, coords, fixed=0):
        super().__init__(player_id)
        self.coords = coords
        self.fixed = fixed

    def execute(self, state):
        tile = state.tile(self.coords)
        u = tile.unit
        if u is None:
            return
        if u.has_effect(UnitEffect.Poisoned):
            for x in (u, u.passenger):
                if x is not None:
                    x.remove_effect(UnitEffect.Poisoned)
                    x.remove_effect(UnitEffect.Charmed)
            return
        amount = self.fixed if self.fixed > 0 else R.unit_heal_amount(state, u, tile)
        u.health = min(u.health + amount, R.max_health(u))


class HealOthersAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        for t in R.heal_options(state, state.tile(self.coords), self.player_id, include_center=False):
            push(state, HealAction(self.player_id, t.coordinates, 0))


class PromoteAction(Action):
    """PromoteAction.ExecuteDefault 0x0278050c."""

    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        u = state.tile(self.coords).unit
        if u is None:
            return
        target = u.passenger if u.passenger is not None else u
        target.promotion_level += 1
        u.health = R.max_health(u)


class UpgradeAction(Action):
    """UpgradeAction.ExecuteDefault 0x02788104."""

    def __init__(self, player_id, coords, utype, cost):
        super().__init__(player_id)
        self.coords = coords
        self.utype = utype
        self.cost = cost

    def execute(self, state):
        tile = state.tile(self.coords)
        old = tile.unit
        if old is None:
            return
        p = state.player(self.player_id)
        p.currency -= self.cost
        before = R.unit_score(state, old)
        old_max, old_hp = R.max_health(old), old.health
        old.type = self.utype
        new_max = R.max_health(old)
        if not old.has(UnitAbility.Carry):
            old.health = new_max - min(old_max - old_hp, new_max - 1)
        add_score(state, old.owner, R.unit_score(state, old) - before)


class ConvertAction(Action):
    """ConvertAction.ExecuteDefault 0x027655ac (spec 03 §3.5)."""

    def __init__(self, player_id, origin, target):
        super().__init__(player_id)
        self.origin = origin
        self.target = target

    def execute(self, state):
        conv = state.tile(self.origin).unit
        victim = state.tile(self.target).unit
        if victim is None or victim.owner == self.player_id:
            return
        if conv is not None:
            conv.attacked = True
            conv.moved = not conv.has(UnitAbility.Escape)
        old = victim.owner
        victim.owner = self.player_id
        victim.make_exhausted()
        if not victim.has(UnitAbility.Independent):
            victim.home = R.current_capital(state, state.player(self.player_id))
        if victim.passenger is not None:
            victim.passenger.owner = self.player_id
            victim.passenger.home = victim.home
        sc = R.unit_score(state, victim)
        push(state, IncreaseScoreAction(self.player_id, sc))
        push(state, DecreaseScoreAction(old, sc))
        explore_from_tile(state, self.player_id, state.tile(self.target), victim.data.sight_range, True)


class DisbandUnitAction(Action):
    """DisbandUnitAction.ExecuteDefault 0x02767c94."""

    def __init__(self, player_id, coords, get_paid=True):
        super().__init__(player_id)
        self.coords = coords
        self.get_paid = get_paid

    def execute(self, state):
        tile = state.tile(self.coords)
        u = tile.unit
        if u is None:
            return
        tile.unit = None
        add_score(state, u.owner, -R.unit_score(state, u))
        cost = R.full_cost(u)
        if self.get_paid and cost >= 2:
            for _ in range(cost // 2):
                push(state, IncreaseCurrencyAction(self.player_id, 1))


def area_damage(state, attacker):
    """ActionUtils.AreaDamageDefault (Stomp, v >= 121; spec 03 §6, spec 11 §12)."""
    ap = state.player(attacker.owner)
    for t in state.neighbors(attacker.coordinates):
        d = t.unit
        if d is None or R.has_active_peace_treaty(state, d, ap):
            continue
        r = R.battle_results(state, attacker, d, True, False)
        if r.reset_pacifist:
            modify_relations_from_attack(state, ap, d.owner)
            reset_pacifist(state, ap)
        dmg = r.attack_damage if attacker.has(UnitAbility.Tentacles) else r.floored_half_attack_damage()
        push(state, AttackAction(attacker.owner, attacker.coordinates, t.coordinates, dmg))


class RevealAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        u = state.tile(self.coords).unit
        if u is not None:
            u.remove_effect(UnitEffect.Invisible)


class HideAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        u = state.tile(self.coords).unit
        if u is not None:
            u.attacked = True
            u.add_effect(UnitEffect.Invisible)


# =================================================================================================
# Improvements (spec 05 §2.2, spec 11 §5)
# =================================================================================================
class BuildAction(Action):
    """BuildAction.ExecuteDefault 0x0275eb78 (spec 11 §5); sub-actions run in insertion order."""

    def __init__(self, player_id, itype, coords, deduct_cost=True):
        super().__init__(player_id)
        self.itype = itype
        self.coords = coords
        self.deduct_cost = deduct_cost

    def execute(self, state):
        pid, tile = self.player_id, state.tile(self.coords)
        data = DATA.improvements[self.itype]
        p = state.player(pid)
        subs = []
        is_road = self.itype == ImprovementType.Road
        if not is_road and not data.has(ImprovementAbility.Discrete) and not data.has(ImprovementAbility.Consumed):
            tile.improvement = ImprovementState(type=self.itype, owner=tile.owner or pid, founder=pid, level=0,
                                                xp=0, border_size=data.border_size, production=1,
                                                founded=state.current_turn, base_score=data.score_reward)
            if data.has(ImprovementAbility.Patina):
                tile.improvement.level = R.calculate_improvement_level(state, tile)
            sc = R.improvement_score(state, tile)
            if sc > 0:
                subs.append(IncreaseScoreAction(pid, sc))
        if self.itype == ImprovementType.Bridge:
            tile.bridge_horizontal = R.possible_bridge_direction(state, tile, p) == GridDirection.E
        if data.has(ImprovementAbility.Consumed) and tile.resource is not None and self.itype != ImprovementType.Canal:
            subs.append(DestroyResourceAction(pid, self.coords))
        if is_road:
            subs.append(BuildRoadAction(pid, self.coords))
        terrain_change = any(c.terrain or c.effect for c in data.creates)
        if is_road or data.is_route_opener or self.itype == ImprovementType.Bridge \
                or data.has(ImprovementAbility.Fill) or terrain_change:
            if not is_road:
                subs.append(UpdateRoutesAction(pid))
            subs.append(UpdateCityConnectionsAction(pid, [pid]))
        for _ in range(data.currency_reward):
            subs.append(IncreaseCurrencyAction(pid, 1))
        if self.deduct_cost:
            p.currency -= data.cost
        if tile.ruling_city is not None and state.tile(tile.ruling_city).is_city:
            for _ in range(data.population_reward):
                subs.append(IncreasePopulationAction(pid, self.coords, tile.ruling_city))
        if data.has(ImprovementAbility.Fill):
            tile.drain()
        for c in data.creates:
            if c.terrain:
                tile.terrain = c.terrain
                tile.resource = None
                tile.update_altitude()
            if c.resource and tile.resource is None:
                subs.append(CreateResourceAction(pid, self.coords, c.resource))
            if c.unit:
                subs.append(TrainAction(pid, c.unit, self.coords, 0))
            if c.effect:
                tile.add_effect(c.effect)
        if data.has(ImprovementAbility.Manual) and tile.unit is not None:
            tile.unit.make_exhausted()
        check_surrounding_area(state, pid, tile)
        if data.has(ImprovementAbility.Unique):
            p.built_unique_improvements.append(self.itype)
        push_sub(state, subs)


class BuildRoadAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        state.tile(self.coords).has_road = True


class DestroyResourceAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        state.tile(self.coords).resource = None


class CreateResourceAction(Action):
    def __init__(self, player_id, coords, resource):
        super().__init__(player_id)
        self.coords = coords
        self.resource = resource

    def execute(self, state):
        state.tile(self.coords).resource = self.resource


class DestroyImprovementAction(Action):
    """DestroyImprovementAction.ExecuteDefault 0x02766c48."""

    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        tile = state.tile(self.coords)
        imp = tile.improvement
        if imp is None:
            return
        data = imp.data
        push(state, DecreaseScoreAction(tile.owner or self.player_id, R.improvement_score(state, tile)))
        if tile.ruling_city is not None:
            for _ in range(R.population_at_level(data, imp.level)):
                push(state, DecreasePopulationAction(self.player_id, tile.ruling_city))
        res_reqs = [r.resource for r in data.terrain_requirements if r.resource]
        if res_reqs and not data.has(ImprovementAbility.Consumed):
            tile.resource = res_reqs[0]
        tile.improvement = None
        if data.is_route_opener or data.type == ImprovementType.Bridge:
            push(state, UpdateCityConnectionsAction(self.player_id, [p.id for p in state.players]))
            push(state, UpdateRoutesAction(self.player_id))


# =================================================================================================
# Research (spec 05 §1)
# =================================================================================================
def learn_tech(state, player, tech, cost, use_actions=True):
    """ActionUtils.LearnTech 0x027548f0."""
    if tech in player.available_tech:
        return
    player.available_tech.append(tech)
    player.currency -= cost
    td = DATA.techs[tech]
    if use_actions:
        push(state, IncreaseScoreAction(player.id, td.cost * 100))
    else:
        add_score(state, player.id, td.cost * 100)
    for t in td.task_unlocks:
        enable_task(state, player, t)
    check_task(state, player, TaskType.Genius)


class ResearchAction(Action):
    def __init__(self, player_id, tech, cost):
        super().__init__(player_id)
        self.tech = tech
        self.cost = cost

    def execute(self, state):
        learn_tech(state, state.player(self.player_id), self.tech, self.cost, True)


# =================================================================================================
# Ruins (spec 06 §2, spec 11 §8)
# =================================================================================================
class ExamineRuinsAction(Action):
    def __init__(self, player_id, coords, reward):
        super().__init__(player_id)
        self.coords = coords
        self.reward = reward

    def execute(self, state):
        pid, tile = self.player_id, state.tile(self.coords)
        p = state.player(pid)
        tile.improvement = None
        if tile.unit is not None:
            tile.unit.make_exhausted()
        r = self.reward
        if r == RuinsReward.Resources:
            for _ in range(10):
                push(state, IncreaseCurrencyAction(pid, 1))
        elif r == RuinsReward.PopulationGrowth:
            cap = R.current_capital(state, p)
            if cap is not None:
                for _ in range(3):
                    push(state, IncreasePopulationAction(pid, self.coords, cap))
        elif r == RuinsReward.Explorer:
            push(state, ScoutMoveAction(pid, state.next_unit_id(), 12,
                                        state.random_hash.get_hash(tile.x, tile.y), self.coords, []))
        elif r == RuinsReward.FreeTech:
            techs = DATA.unlockable_tech(p)
            if techs:
                i = state.random_hash.range_int(0, len(techs), tile.x, tile.y)
                push(state, ResearchAction(pid, techs[i], 0))
        elif r == RuinsReward.Battleship:
            push(state, PromoteAction(pid, self.coords))
            train_on_occupied_space(state, pid, self.coords, DATA.unit_override(UnitType.Rammership, p.tribe))
        elif r == RuinsReward.Swordsman:
            push(state, PromoteAction(pid, self.coords))
            train_on_occupied_space(state, pid, self.coords, DATA.unit_override(UnitType.Swordsman, p.tribe))
        elif r == RuinsReward.SuperUnit:
            train_on_occupied_space(state, pid, self.coords, DATA.unit_override(UnitType.Giant, p.tribe))
        elif r == RuinsReward.City:                    # Aquarion lost city (v >= 107, spec 11 §8)
            for n in state.neighbors(self.coords):
                if n.terrain != Terrain.Ice:
                    n.terrain = Terrain.Water
                    n.update_altitude()
            tile.improvement = ImprovementState(type=ImprovementType.City, owner=0, level=1, founded=0,
                                                border_size=1, production=1)
            tile.terrain = Terrain.Field
            tile.update_altitude()
            tile.flood()
            # The game also seeds resources around the new city with MapGenerator.AddResource(RandomHash);
            # that resource seeding is not ported.
            push(state, UpdateCityConnectionsAction(pid, [pid]))
            push(state, UpdateRoutesAction(pid))
            push(state, CaptureCityAction(pid, self.coords))


class ScoutMoveAction(Action):
    """ScoutMoveAction (spec 11 §9): a virtual scout that only reveals fog."""

    def __init__(self, player_id, unit_id, remaining, seed, frm, path):
        super().__init__(player_id)
        self.unit_id = unit_id
        self.remaining = remaining
        self.seed = seed
        self.frm = frm
        self.path = path

    def execute(self, state):
        from .scout import next_target
        if not self.path:
            self.path.append(self.frm)
        tile = next_target(state, state.player(self.player_id), self.frm, self.path, self.seed)
        if tile is None:
            self.remaining = 0
            return
        sight = 2 if tile.terrain == Terrain.Mountain else 1
        self.path.append(tile.coordinates)
        if self.remaining >= 2:
            push(state, ScoutMoveAction(self.player_id, self.unit_id, self.remaining - 1,
                                        state.random_hash.get_hash_uints(self.seed), tile.coordinates, self.path))
        explore_from_tile(state, self.player_id, tile, sight, True)


# =================================================================================================
# Turn structure (spec 06 §4, spec 09 §5)
# =================================================================================================
class StartTurnAction(Action):
    """StartTurnAction.ExecuteDefault 0x027856ec."""

    def execute(self, state):
        pid = self.player_id
        p = state.player(pid)
        for t in state.map.tiles:
            imp = t.improvement
            if t.owner == pid:
                if imp is not None and state.current_turn != 0:
                    data = imp.data
                    if data.has(ImprovementAbility.Attract) and data.growth_rate:
                        age = state.current_turn - imp.founded
                        if age % data.growth_rate == 0:
                            for n in state.area(t.coordinates, 1, True, False):
                                if n.owner == pid and n.terrain == Terrain.Forest and n.resource is None \
                                        and n.improvement is None:
                                    push(state, CreateResourceAction(pid, n.coordinates, ResourceType.Game))
                                    break
                    if imp.should_level_up() and t.owner == state.current_player.id:
                        push(state, CityLevelUpAction(pid, t.coordinates))
                    lvl = update_improvement_level(state, pid, t)
                    w = R.calculate_work(state, t, lvl)
                    if w > 0:
                        push(state, IncreaseCurrencyAction(pid, w))
            elif imp is not None:
                w = R.calculate_work_foreign(state, t, p)
                if w > 0:
                    push(state, IncreaseCurrencyAction(pid, w))
        if p is not None and pid != NATURE_PLAYER_ID:
            task = p.get_task(TaskType.Pacifist)
            if task is not None and state.current_turn != 0:
                task.counter += 1
            check_task(state, p, TaskType.Pacifist)
            check_task(state, p, TaskType.Explorer)
            check_task(state, p, TaskType.Wealth)
            check_diplomacy(state, p)


def check_diplomacy(state, p):
    """StartTurnAction.CheckDiplomacy 0x02785e20 (messages and CoolDown expiry)."""
    for m in list(p.messages):
        if m.type == DiplomacyMessageType.PeaceRequest:
            sender = state.player(m.sender)
            if sender is None or not R.is_alive(state, sender):
                p.messages.remove(m)
                continue
            if not any(tr.type == CommandTriggerType.PeaceRequest and tr.player_id == p.id and tr.opponent_id == m.sender
                       for tr in state.pending_triggers):
                push(state, ReceiveDiplomacyMessageAction(p.id, m.sender))
    for oid, r in p.relations.items():
        if r.state == DiplomacyRelationState.CoolDown:
            o = state.player(oid)
            limit = r.last_peace_broken_turn + (1 if (o is not None and o.id > p.id) else 0)
            if state.current_turn > limit:
                r.state = DiplomacyRelationState.Neutral


class EndTurnAction(Action):
    """EndTurnAction.Execute 0x0276a9d8."""

    def execute(self, state):
        ending = state.player(self.player_id)
        if state.current_player.id == self.player_id:
            end_player_turn(state)
        w = R.try_get_winner(state)
        if w is not None:
            push(state, GameOverAction(self.player_id, w))
        push(state, StartTurnAction(state.current_player.id))
        for t in state.map.tiles:
            if t.owner == self.player_id and t.improvement is not None:
                if ImprovementEffect.robbed in t.improvement.effects:
                    t.improvement.effects.remove(ImprovementEffect.robbed)
        for r in ending.relations.values():
            if r.state == DiplomacyRelationState.CoolDown:
                r.state = DiplomacyRelationState.Neutral


def end_player_turn(state):
    """GameState.EndPlayerTurn 0x027afcf4: next alive player; wrapping increments CurrentTurn."""
    n = len(state.players)
    i = state.current_player_index
    for _ in range(n):
        i += 1
        if i >= n:
            i = 0
            state.current_turn += 1
        if R.is_alive(state, state.players[i]):
            break
    state.current_player_index = i


class WipePlayerAction(Action):
    """WipePlayerAction.ExecuteDefault 0x0278945c."""

    def __init__(self, player_id, victim_id):
        super().__init__(player_id)
        self.victim_id = victim_id

    def is_valid(self, state):
        v = state.player(self.victim_id)
        return v is not None and v.killed_turn == 0 and not R.is_alive(state, v)

    def execute(self, state):
        killer, v = state.player(self.player_id), state.player(self.victim_id)
        if killer is not None:
            killer.wipe_outs += 1
        v.killed_turn = state.current_turn
        v.killer_id = self.player_id
        v.wiped_at_command_index = len(state.command_stack) - 1
        for t in state.map.tiles:
            if t.unit is not None and t.unit.owner == v.id:
                push(state, DisbandUnitAction(v.id, t.coordinates, get_paid=True))
        for o in state.players:
            if o.id != v.id:
                push(state, DestroyEmbassyAction(v.id, o.id))
                push(state, DestroyEmbassyAction(o.id, v.id))


# =================================================================================================
# Special-tribe mechanics (spec 02 §3, spec 03 §6, spec 04 §4, spec 11 §12)
# =================================================================================================
def update_tentacles(state):
    """ActionUtils.UpdateTentacles (v >= 105): clear every Tentacle effect, then mark the 8 neighbours of
    every unfrozen Tentacles unit."""
    for t in state.map.tiles:
        t.remove_effect(TileEffect.Tentacle)
    for t in state.map.tiles:
        u = t.unit
        if u is not None and u.has(UnitAbility.Tentacles) and not u.has_effect(UnitEffect.Frozen):
            for n in state.neighbors(t.coordinates):
                n.add_effect(TileEffect.Tentacle)


def tentacle_owner(state, tile, player):
    """ActionUtils.getTentacleOwner: a hostile Tentacles unit next to `tile`."""
    for n in state.neighbors(tile.coordinates):
        u = n.unit
        if u is not None and u.has(UnitAbility.Tentacles) and not u.has_effect(UnitEffect.Frozen) \
                and u.owner != player.id and not R.has_peace_with(player, u.owner):
            return n
    return None


def spawn_spore_resource(state, pid, tile):
    """ActionUtils.SpawnSporeResource: Spores on the tile, plus Algae on water."""
    push(state, CreateResourceAction(pid, tile.coordinates, ResourceType.Spores))
    if tile.is_water:
        push(state, BuildAction(pid, ImprovementType.Algae, tile.coordinates, deduct_cost=False))


def check_step_on_poison(state, unit, tile):
    """ActionUtils.CheckStepOnPoison: improvements with the Poison ability poison units stepping on them."""
    if tile.improvement is None or not tile.improvement.data.has(ImprovementAbility.Poison):
        return
    owner = state.player(unit.owner)
    if (owner is not None and DATA.tribes[owner.tribe].has(TribeAbility.PoisonResist)) or unit.has(UnitAbility.Fly):
        return
    unit.add_effect(UnitEffect.Poisoned)


def check_bubble_step(state, unit, tile):
    """ActionUtils.CheckBubbleStep / RemoveBubble."""
    owner = state.player(unit.owner)
    if owner is not None and DATA.has_player_ability(owner, PlayerAbility.Bubble) and \
            unit.has(UnitAbility.Amphibious) and tile.has_effect(TileEffect.Flooded):
        unit.add_effect(UnitEffect.Bubble)
    elif tile.is_land and not tile.is_wetland() and unit.has(UnitAbility.Amphibious):
        unit.remove_effect(UnitEffect.Bubble)


def check_ice_bank_levels(state, pid):
    """ActionUtils.CheckIceBankLevels: refresh every Ice Bank's level."""
    for t in state.map.tiles:
        if t.has_improvement(ImprovementType.IceBank):
            update_improvement_level(state, pid, t)


class PoisonUnitAction(Action):
    def __init__(self, player_id, origin, target):
        super().__init__(player_id)
        self.origin = origin
        self.target = target

    def execute(self, state):
        u = state.tile(self.target).unit
        if u is not None:
            u.add_effect(UnitEffect.Poisoned)
            if u.passenger is not None:
                u.passenger.add_effect(UnitEffect.Poisoned)


class FloodTileAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        t = state.tile(self.coords)
        if not R.is_floodable(t):
            return
        t.flood()
        push(state, UpdateCityConnectionsAction(self.player_id, [self.player_id]))
        push(state, UpdateRoutesAction(self.player_id))
        if t.unit is not None:
            check_bubble_step(state, t.unit, t)


class FreezeTileAction(Action):
    """ActionUtils.FreezeTile 0x02758c40."""

    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        t = state.tile(self.coords)
        p = state.player(self.player_id)
        if not R.is_freezable(state, t, p):
            return
        if t.is_water:
            t.terrain = Terrain.Ice
        if t.has_effect(TileEffect.Flooded):
            t.remove_effect(TileEffect.Swamped)
        t.climate, t.skin = p.climate, p.skin
        check_ice_bank_levels(state, self.player_id)


class FreezeUnitAction(Action):
    """FreezeUnitAction (v >= 82, spec 11 §12)."""

    def __init__(self, player_id, origin, target, damage=0):
        super().__init__(player_id)
        self.origin = origin
        self.target = target
        self.damage = damage

    def execute(self, state):
        tt = state.tile(self.target)
        if tt.unit is None:
            return
        p = state.player(self.player_id)
        modify_relations_from_attack(state, p, tt.unit.owner)
        if self.origin is not None:
            perform_attack(state, self.player_id, self.origin, self.target, self.damage)
        u = tt.unit
        if u is not None and u.health > 0:
            u.make_exhausted()
            u.add_effect(UnitEffect.Frozen)
            reset_pacifist(state, p)
            if u.has(UnitAbility.Tentacles):
                update_tentacles(state)


class FreezeAreaAction(Action):
    """FreezeAreaAction: refresh connections, then freeze tiles and enemy units in the area."""

    def __init__(self, player_id, coords, radius=1, freeze_units=True, only_owned=False):
        super().__init__(player_id)
        self.coords = coords
        self.radius = radius
        self.freeze_units = freeze_units
        self.only_owned = only_owned

    def execute(self, state):
        p = state.player(self.player_id)
        push(state, UpdateCityConnectionsAction(self.player_id, [self.player_id]))
        push(state, UpdateRoutesAction(self.player_id))
        for t in state.area_sorted(self.coords, self.radius, True, True):
            if R.is_freezable(state, t, p, self.only_owned):
                push(state, FreezeTileAction(self.player_id, t.coordinates))
            u = R.visible_unit(state, t, p.id)
            if self.freeze_units and u is not None and R.is_freezable_unit(state, u, p):
                push(state, FreezeUnitAction(self.player_id, None, t.coordinates, 0))


class BreakIceAction(Action):
    """BreakIceAction.ExecuteDefault: Ice becomes Ocean, or Water next to non-ice land; a hidden unit on the
    tile is revealed instead."""

    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        t = state.tile(self.coords)
        if t.terrain != Terrain.Ice:
            return
        if t.unit is not None and R.is_invisible(state, t.unit, self.player_id):
            push(state, RevealAction(self.player_id, self.coords))
            return
        orth = [state.tile((t.x + dx, t.y + dy)) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        near_land = any(n is not None and n.terrain != Terrain.Ice and n.is_land for n in orth)
        t.terrain = Terrain.Water if near_land else Terrain.Ocean
        t.climate = 0
        t.update_altitude()
        check_ice_bank_levels(state, self.player_id)


class BreakIceAreaAction(Action):
    def __init__(self, player_id, coords, radius=1):
        super().__init__(player_id)
        self.coords = coords
        self.radius = radius

    def execute(self, state):
        push(state, UpdateCityConnectionsAction(self.player_id, [self.player_id]))
        push(state, UpdateRoutesAction(self.player_id))
        for t in state.area(self.coords, self.radius, True, False):
            if R.has_breakable_ice(state, t, self.player_id):
                push(state, BreakIceAction(self.player_id, t.coordinates))


class ExplodeUnitAction(Action):
    """ExplodeUnitAction (v >= 95, spec 11 §12)."""

    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        tile = state.tile(self.coords)
        u = tile.unit
        if u is None:
            return
        p = state.player(self.player_id)
        if u.follower:
            f = state.find_unit(u.follower)
            if f is not None:
                push(state, ExplodeUnitAction(self.player_id, f.coordinates))
        if u.leader:
            lead = state.find_unit(u.leader)
            if lead is not None:
                lead.follower = 0
            u.leader = 0
        spawn_spore_resource(state, self.player_id, tile)
        for t in state.area_sorted(self.coords, 1, True, True):
            d = t.unit
            if d is None or d is u or R.has_active_peace_treaty(state, d, p):
                continue
            r = R.battle_results(state, u, d, True, False, need_move=False)
            dmg = r.floored_half_attack_damage()
            if dmg < d.health:
                push(state, PoisonUnitAction(self.player_id, self.coords, t.coordinates))
            push(state, AttackAction(self.player_id, self.coords, t.coordinates, dmg))
            if r.reset_pacifist:
                modify_relations_from_attack(state, p, d.owner)
                reset_pacifist(state, p)
        if u.owner == self.player_id:
            add_score(state, u.owner, -R.unit_score(state, u))
        tile.unit = None


class BoostAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        u = state.tile(self.coords).unit
        if u is not None:
            u.add_effect(UnitEffect.Swift)


class BoostOthersAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        for t in R.boost_options(state, state.tile(self.coords), self.player_id):
            push(state, BoostAction(self.player_id, t.coordinates))


class DecomposeAction(Action):
    def __init__(self, player_id, coords):
        super().__init__(player_id)
        self.coords = coords

    def execute(self, state):
        imp = state.tile(self.coords).improvement
        if imp is not None and ImprovementEffect.decomposing not in imp.effects:
            imp.effects.append(ImprovementEffect.decomposing)


class ClearTileEffectAction(Action):
    def __init__(self, player_id, coords, effect):
        super().__init__(player_id)
        self.coords = coords
        self.effect = effect

    def execute(self, state):
        t = state.tile(self.coords)
        t.remove_effect(self.effect)
        if self.effect == TileEffect.Algae:
            t.remove_effect(TileEffect.Foam)
        if self.effect == TileEffect.Flooded:
            t.remove_effect(TileEffect.Swamped)
        push(state, UpdateCityConnectionsAction(self.player_id, [self.player_id]))
        push(state, UpdateRoutesAction(self.player_id))
        if t.unit is not None:
            t.unit.make_exhausted()


class EatAction(Action):
    """EatAction (v >= 120): a new Segment led by the eater on the first empty accessible neighbour, trying
    the direction opposite the eater's facing, then -1, +1, -2, +2, ..."""

    def __init__(self, player_id, eater_id):
        super().__init__(player_id)
        self.eater_id = eater_id

    def execute(self, state):
        tail = state.find_unit(self.eater_id)
        if tail is None:
            return
        d0 = (int(tail.direction) + 4) % 8 if int(tail.direction) < 8 else 0
        settings = R.settings_for_unit(state, tail)
        origin = state.tile(tail.coordinates)
        for i in range(1, 9):
            s = 1 if i % 2 else -1
            d = GridDirection((d0 + s * (i >> 1)) % 8)
            dx, dy = DIRECTION_OFFSETS[d]
            t = state.tile((tail.coordinates[0] + dx, tail.coordinates[1] + dy))
            if t is None or t.unit is not None or not R.is_tile_accessible(state, t, origin, settings):
                continue
            seg = new_unit(state, tail.owner, UnitType.Segment, t.coordinates, tail.home)
            seg.leader = tail.id
            tail.follower = seg.id
            t.unit = seg
            add_score(state, tail.owner, R.unit_score(state, seg))
            return
