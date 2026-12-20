"""Commands: what a player (agent) submits. Each has `is_valid(state) -> (ok, error)` and `execute(state)`,
mirroring CommandBase.IsValid / Execute (spec 02 §3). `execute` only pushes actions; the caller drains.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

from . import actions as A
from . import rules as R
from .enums import (NATURE_PLAYER_ID, CityReward, CommandTriggerType, CommandType, DiplomacyMessageType,
                    GameStateState, ImprovementAbility, ImprovementEffect, ImprovementType, MoveReason, PlayerAbility,
                    RuinsReward, TechType, Terrain, TribeAbility, UnitAbility, UnitEffect, UnitType)
from .gamedata import DATA

Coords = Tuple[int, int]

ERR_PLAYER_MISMATCH = "VALIDATION_ERROR_PLAYER_MISMATCH"
ERR_TRIGGER_EXISTS = "VALIDATION_ERROR_COMMAND_TRIGGER_EXISTS"
ERR_MISSING_TRIGGER = "VALIDATION_ERROR_MISSING_COMMAND_TRIGGER"


def pending_trigger(state, pid):
    """CommandTriggerUtils / GameState.TryGetPendingCommandTrigger: last pending trigger of the player."""
    for t in reversed(state.pending_triggers):
        if t.player_id == pid:
            return t
    return None


def passes_basic_validation(state, pid) -> Tuple[bool, str]:
    """CommandValidation.PassesBasicValidation (spec 02 §1)."""
    if state.state not in (GameStateState.Started,):
        return False, "game not running"
    if pid != state.current_player.id:
        return False, ERR_PLAYER_MISMATCH
    if pending_trigger(state, pid) is not None:
        return False, ERR_TRIGGER_EXISTS
    return True, ""


class Command:
    type = CommandType(0)
    player_id: int

    def is_valid(self, state) -> Tuple[bool, str]:
        raise NotImplementedError

    def execute(self, state):
        raise NotImplementedError


def _own_unit_at(state, pid, coords):
    t = state.tile(coords)
    if t is None or t.unit is None or t.unit.owner != pid:
        return None
    return t.unit


@dataclass
class MoveCommand(Command):
    player_id: int
    unit_id: int
    frm: Coords
    to: Coords
    type = CommandType.Move

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        u = _own_unit_at(state, self.player_id, self.frm)
        if u is None or u.id != self.unit_id or state.tile(self.to) is None:
            return False, "no such unit"
        if not u.can_move():
            return False, "unit cannot move"
        path = R.get_path(state, self.frm, self.to, R.get_movement(state, u), u)
        if path is None or len(path) <= 1:
            return False, "no path"
        return True, ""

    def execute(self, state):
        """MoveCommand.Execute 0x0279b014."""
        u = state.tile(self.frm).unit
        dst = state.tile(self.to)
        u.moved = True
        if dst.unit is not None:                    # blocked by an invisible unit: bump-reveal
            u.moved = False
            A.push(state, A.RevealAction(self.player_id, self.to))
            return
        path = R.get_path(state, self.frm, self.to, R.get_movement(state, u), u)
        A.push(state, A.MoveAction(self.player_id, u.id, path, MoveReason.Command))
        if u.has(UnitAbility.Hide) and not u.has_effect(UnitEffect.Invisible):
            A.push(state, A.HideAction(self.player_id, self.frm))


@dataclass
class AttackCommand(Command):
    player_id: int
    unit_id: int
    origin: Coords
    target: Coords
    type = CommandType.Attack

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        u = _own_unit_at(state, self.player_id, self.origin)
        if u is None or u.id != self.unit_id:
            return False, "no such unit"
        if not u.can_attack():
            return False, "unit cannot attack"
        if self.target not in R.attack_options(state, u):
            return False, "invalid target"
        return True, ""

    def execute(self, state):
        """AttackCommand.ExecuteDefault 0x02792000 (spec 03 §3)."""
        pid = self.player_id
        player = state.player(pid)
        atk = state.tile(self.origin).unit
        ttile = state.tile(self.target)
        dfd = ttile.unit
        if atk.has(UnitAbility.Consumed):
            A.push(state, A.KillUnitAction(pid, self.origin))
        if atk.has(UnitAbility.Infiltrate) or (atk.passenger is not None and atk.passenger.has(UnitAbility.Infiltrate)):
            # the reference engine's attack.rs attack_command: the Infiltrate action, then the attack's diplomacy on top of it
            A.push(state, A.InfiltrateAction(pid, self.origin, self.target))
            atk.attacked = True
            atk.moved = True
            A.modify_relations_from_attack(state, player, ttile.owner)
            return
        # the reference engine's attack.rs attack_command: only a defender not at peace (nor the attacker's own) is fought,
        # with the attack's diplomacy; otherwise (an empty or peaceful drenched tile) the attack still runs with no
        # damage, so a Drench still floods the tile, and the kill flag stays set as the engine leaves it
        dealt, back, advance, reset, kill = 0, 0, False, False, True
        fought = dfd is not None and not R.has_active_peace_treaty(state, dfd, player)
        if fought:
            A.modify_relations_from_attack(state, player, dfd.owner)
            res = R.battle_results(state, atk, dfd, True, False)
            dealt, back, advance = res.attack_damage, res.retaliation_damage, res.move_to_defeated_tile
            reset = res.reset_pacifist
            kill = dealt >= dfd.health
            if atk.has(UnitAbility.Convert) and not kill and dfd.owner != NATURE_PLAYER_ID:
                # the Convert goes first, then the rest of the attack (the hit runs first)
                A.push(state, A.ConvertAction(pid, self.origin, self.target))
        atk.moved = not atk.has(UnitAbility.Escape)
        if atk.has(UnitAbility.Skate) and atk.has(UnitAbility.Escape):
            t = ttile if advance else state.tile(self.origin)
            atk.moved = t.terrain != Terrain.Ice
        if atk.has_effect(UnitEffect.DoubleReady):
            atk.remove_effect(UnitEffect.DoubleReady)
            atk.attacked = False
        else:
            atk.attacked = True
        if kill and atk.has(UnitAbility.Persist):
            # Persist: another target in range from where the unit ends up keeps it able to attack (hidden tiles
            # count when its range is within its sight)
            others = R.attack_options_at(state, pid, self.target if advance else self.origin,
                                         atk.data.range, atk.data.range <= atk.data.sight_range, atk)
            if any(o != self.target for o in others):
                atk.attacked = False
        # Push order from AttackCommand.ExecuteDefault: Eat, then retaliation XOR kill-advance (or the Freeze
        # action), then splash, then the primary attack, then Reveal (LIFO runs them in reverse).
        if fought and kill and atk.has(UnitAbility.Eat) and dfd.owner != NATURE_PLAYER_ID:
            tail = atk
            while tail.has_follower and state.find_unit(tail.follower) is not None:
                tail = state.find_unit(tail.follower)
            A.push(state, A.EatAction(pid, tail.id))
        if atk.has(UnitAbility.Freeze):
            A.push(state, A.FreezeUnitAction(pid, self.origin, self.target, dealt))
            if atk.has_effect(UnitEffect.Invisible):
                A.push(state, A.RevealAction(pid, self.origin))
            if reset:
                A.reset_pacifist(state, player)
            return
        if advance:
            A.push(state, A.MoveAction(pid, atk.id, [self.origin, self.target], MoveReason.Attack))
        elif back >= 1:
            A.push(state, A.AttackAction(dfd.owner, self.target, self.origin, back))
        if atk.has(UnitAbility.Splash) and atk.data.range > 1:
            for t in state.area(self.target, 1, True, False):
                if t.unit is None or R.has_active_peace_treaty(state, t.unit, player):
                    continue
                if atk.has(UnitAbility.Poison):
                    A.push(state, A.PoisonUnitAction(pid, self.origin, t.coordinates))
                    continue
                sr = R.battle_results(state, atk, t.unit, True, True)
                A.push(state, A.AttackAction(pid, self.origin, t.coordinates, sr.floored_half_attack_damage()))
        A.push(state, A.AttackAction(pid, self.origin, self.target, dealt, advance))
        if atk.has_effect(UnitEffect.Invisible):
            A.push(state, A.RevealAction(pid, self.origin))
        if reset:
            A.reset_pacifist(state, player)


@dataclass
class TrainCommand(Command):
    player_id: int
    unit_type: UnitType
    coords: Coords
    type = CommandType.Train

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        p = state.player(self.player_id)
        tile = state.tile(self.coords)
        if tile is None or self.unit_type not in DATA.units:
            return False, "bad arguments"
        data = DATA.units[self.unit_type]
        if p.currency < data.cost:
            return False, "cannot afford"
        if self.unit_type not in DATA.unlocked_units(p, state):
            return False, "unit not unlocked"
        if not tile.is_city or tile.owner != p.id:
            return False, "not an own city"
        if not R.has_unit_terrain(state, self.coords, data):
            return False, "no terrain for unit"
        if tile.unit is not None:
            return False, "VALIDATION_ERROR_TILE_OCCUPIED"
        if not R.can_city_support_unit(state, self.coords):
            return False, "city cannot support more units"
        return True, ""

    def execute(self, state):
        A.push(state, A.TrainAction(self.player_id, self.unit_type, self.coords, DATA.units[self.unit_type].cost))


@dataclass
class BuildCommand(Command):
    player_id: int
    improvement: ImprovementType
    coords: Coords
    type = CommandType.Build

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        p = state.player(self.player_id)
        tile = state.tile(self.coords)
        if tile is None or self.improvement not in DATA.improvements:
            return False, "bad arguments"
        data = DATA.improvements[self.improvement]
        if self.improvement not in DATA.unlocked_improvements(p):
            return False, "improvement not unlocked"
        if p.currency < data.cost:
            return False, "cannot afford"
        if not R.can_build(state, tile, p, data):
            return False, "cannot build here"
        return True, ""

    def execute(self, state):
        A.push(state, A.BuildAction(self.player_id, self.improvement, self.coords, True))


@dataclass
class ResearchCommand(Command):
    player_id: int
    tech: TechType
    type = CommandType.Research

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        p = state.player(self.player_id)
        if self.tech not in DATA.techs or p.has_tech(self.tech):
            return False, "tech unavailable"
        if self.tech not in DATA.unlockable_tech(p):
            return False, "tech not unlockable"
        if p.currency < DATA.tech_price(self.tech, p):
            return False, "cannot afford"
        return True, ""

    def execute(self, state):
        p = state.player(self.player_id)
        A.push(state, A.ResearchAction(self.player_id, self.tech, DATA.tech_price(self.tech, p)))


@dataclass
class CaptureCommand(Command):
    player_id: int
    unit_id: int
    coords: Coords
    type = CommandType.Capture

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        u = _own_unit_at(state, self.player_id, self.coords)
        if u is None or u.id != self.unit_id:
            return False, "no such unit"
        if not R.can_capture(state, u, state.tile(self.coords), False, True):
            return False, "cannot capture"
        return True, ""

    def execute(self, state):
        """CaptureCommand.ExecuteDefault 0x02795830."""
        tile = state.tile(self.coords)
        u = tile.unit
        A.make_exhausted(state, u)
        A.push(state, A.UpdateCityConnectionsAction(self.player_id, [self.player_id, tile.owner]))
        A.push(state, A.UpdateRoutesAction(self.player_id))
        A.push(state, A.CaptureCityAction(self.player_id, self.coords))
        if u.has_effect(UnitEffect.Invisible):
            A.push(state, A.RevealAction(self.player_id, self.coords))


@dataclass
class CityRewardCommand(Command):
    player_id: int
    reward: CityReward
    coords: Coords
    type = CommandType.CityReward

    def is_valid(self, state):
        if self.player_id != state.current_player.id or state.state != GameStateState.Started:
            return False, ERR_PLAYER_MISMATCH
        t = pending_trigger(state, self.player_id)
        if t is None or t.type != CommandTriggerType.CityLevelUp or t.coordinates != self.coords:
            return False, ERR_MISSING_TRIGGER
        tile = state.tile(self.coords)
        if not tile.is_city or tile.owner != self.player_id:
            return False, "not an own city"
        if self.reward not in R.city_rewards_for_level(tile.improvement.level - 1):
            return False, "reward not offered at this level"
        return True, ""

    def execute(self, state):
        t = pending_trigger(state, self.player_id)
        state.pending_triggers.remove(t)
        A.push(state, A.CityRewardAction(self.player_id, self.coords, self.reward))


@dataclass
class RecoverCommand(Command):
    player_id: int
    coords: Coords
    type = CommandType.Recover

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        u = _own_unit_at(state, self.player_id, self.coords)
        if u is None or not R.can_recover(state, u):
            return False, "cannot recover"
        return True, ""

    def execute(self, state):
        state.tile(self.coords).unit.make_exhausted()
        A.push(state, A.HealAction(self.player_id, self.coords, 0))


@dataclass
class HealOthersCommand(Command):
    player_id: int
    coords: Coords
    type = CommandType.HealOthers

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        u = _own_unit_at(state, self.player_id, self.coords)
        if u is None or not R.can_heal_others(state, u):
            return False, "cannot heal others"
        return True, ""

    def execute(self, state):
        state.tile(self.coords).unit.make_exhausted()
        A.push(state, A.HealOthersAction(self.player_id, self.coords))


@dataclass
class PromoteCommand(Command):
    player_id: int
    coords: Coords
    type = CommandType.Promote

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        u = _own_unit_at(state, self.player_id, self.coords)
        if u is None or not R.can_be_promoted(state, u):
            return False, "cannot be promoted"
        return True, ""

    def execute(self, state):
        u = state.tile(self.coords).unit
        target = u.passenger if u.passenger is not None else u
        if target.data.promotes_to is not None:
            A.push(state, A.UpgradeAction(self.player_id, self.coords, target.data.promotes_to, 0))
        else:
            A.push(state, A.PromoteAction(self.player_id, self.coords))


def valid_lost_city_location(state, tile) -> bool:
    """ExamineRuinsCommand.ValidLostCityLocation 0x02798968."""
    W, H = state.map.width, state.map.height
    if min(tile.x, W - 1 - tile.x, tile.y, H - 1 - tile.y) < 1 or tile.owner != 0 or tile.terrain != Terrain.Ocean:
        return False
    for t in state.area(tile.coordinates, 2, True, False):
        if t.improvement is not None and t.improvement.type in (ImprovementType.City, ImprovementType.Ruin):
            return False
    return True


def ruins_reward(state, pid, tile) -> RuinsReward:
    """ExamineRuinsCommand.GetRuinsRewardDefault (spec 06 §2)."""
    player = state.player(pid)
    if tile.is_water and DATA.tribes[player.tribe].has(TribeAbility.Flooded) and valid_lost_city_location(state, tile):
        return RuinsReward.City
    rewards = [RuinsReward.Resources, RuinsReward.PopulationGrowth, RuinsReward.Swordsman,
               RuinsReward.Battleship, RuinsReward.Explorer, RuinsReward.FreeTech]
    n = len(rewards)
    for i in range(n - 1):
        j = state.random_hash.range_int(i, n, tile.x, tile.y, i)
        rewards[i], rewards[j] = rewards[j], rewards[i]
    for r in rewards:
        if ruins_reward_valid(state, player, tile, r):
            return r
    return RuinsReward.Resources


def ruins_reward_valid(state, player, tile, reward) -> bool:
    """Whether a ruin's reward may be given (the reference engine's ruins.rs select_reward): the Swordsman on land while any
    other player, Nature included, lives; the Battleship on water to a player who moves on Ocean; the Explorer with
    a neighbour the player can move on (or a bridge) and an unexplored tile within two; a free tech while one is
    left to learn."""
    pid = player.id
    if reward == RuinsReward.Swordsman:
        return not tile.is_water and any(o.id != pid and R.is_alive(state, o) for o in state.players)
    if reward == RuinsReward.Battleship:
        return tile.is_water and Terrain.Ocean in DATA.unlocked_movements(player)
    if reward == RuinsReward.Explorer:
        moves = DATA.unlocked_movements(player)
        passable = any(n.terrain in moves or (n.improvement is not None and n.improvement.data.has(ImprovementAbility.Bridge))
                       for n in state.area(tile.coordinates, 1, True, False))
        return passable and any(not t.get_explored(pid) for t in state.area(tile.coordinates, 2, True, False))
    if reward == RuinsReward.FreeTech:
        return bool(DATA.unlockable_tech(player))
    return True


@dataclass
class ExamineRuinsCommand(Command):
    player_id: int
    coords: Coords
    type = CommandType.ExamineRuins

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        u = _own_unit_at(state, self.player_id, self.coords)
        if u is None or not R.can_examine_ruins(state, u, state.tile(self.coords)):
            return False, "cannot examine ruins"
        return True, ""

    def execute(self, state):
        reward = ruins_reward(state, self.player_id, state.tile(self.coords))
        A.push(state, A.ExamineRuinsAction(self.player_id, self.coords, reward))
        u = state.tile(self.coords).unit           # the reference engine's ruins.rs: an invisible examiner is revealed first
        if u is not None and u.has_effect(UnitEffect.Invisible):
            A.push(state, A.RevealAction(self.player_id, self.coords))


@dataclass
class UpgradeCommand(Command):
    player_id: int
    unit_type: UnitType
    coords: Coords
    type = CommandType.Upgrade

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        u = _own_unit_at(state, self.player_id, self.coords)
        p = state.player(self.player_id)
        if u is None or self.unit_type not in DATA.units:
            return False, "no such unit"
        target = DATA.units[self.unit_type]
        if p.currency < target.cost:
            return False, "cannot afford"
        if u.has(UnitAbility.Grow):                     # it grows by itself (the reference engine's menu.rs)
            return False, "a growing unit"
        owner = state.tile(self.coords).owner          # own or a peaceful player's territory (menu.rs)
        if owner != self.player_id and not R.has_peace_with(p, owner):
            return False, "not in own or peaceful territory"
        if target.upgrades_from != u.type:
            return False, "not an upgrade of this unit"
        if self.unit_type not in DATA.unlocked_upgrades_for_unit(p, state, u.type):
            return False, "upgrade not unlocked"
        return True, ""

    def execute(self, state):
        A.push(state, A.UpgradeAction(self.player_id, self.coords, self.unit_type, DATA.units[self.unit_type].cost))


@dataclass
class DisbandCommand(Command):
    player_id: int
    coords: Coords
    type = CommandType.Disband

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        u = _own_unit_at(state, self.player_id, self.coords)
        if u is None or not R.can_disband(state, u, state.player(self.player_id)):
            return False, "cannot disband"
        return True, ""

    def execute(self, state):
        A.push(state, A.DisbandUnitAction(self.player_id, self.coords, True))


@dataclass
class DestroyCommand(Command):
    player_id: int
    coords: Coords
    type = CommandType.Destroy

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        p = state.player(self.player_id)
        tile = state.tile(self.coords)
        if tile is None or not DATA.has_player_ability(p, PlayerAbility.Destroy) or tile.owner != p.id:
            return False, "cannot destroy"
        if not R.can_destroy(state, tile, p):
            return False, "cannot destroy"
        return True, ""

    def execute(self, state):
        A.push(state, A.DestroyImprovementAction(self.player_id, self.coords))


@dataclass
class EndTurnCommand(Command):
    player_id: int
    type = CommandType.EndTurn

    def is_valid(self, state):
        return passes_basic_validation(state, self.player_id)

    def execute(self, state):
        """EndTurnCommand.ExecuteDefault 0x02797894 (spec 06 §4)."""
        pid = self.player_id
        A.push(state, A.EndTurnAction(pid))
        for t in state.map.tiles:
            u = t.unit
            if u is not None and u.owner == pid:
                if R.can_recover(state, u):
                    A.push(state, A.HealAction(pid, t.coordinates, 0))
                if u.has(UnitAbility.Grow) and u.data.growth_rate and R.unit_age(state, u) >= u.data.growth_rate:
                    nxt = [x for x in DATA.units.values() if x.upgrades_from == u.type]
                    if nxt:
                        A.push(state, A.UpgradeAction(pid, t.coordinates, nxt[0].type, 0))
                u.moved = False
                u.attacked = False
                u.remove_effect(UnitEffect.Frozen)
                u.remove_effect(UnitEffect.Petrified)
                u.previous_turn_end_coordinates = u.coordinates
                if u.has(UnitAbility.DoubleAttack):
                    u.add_effect(UnitEffect.DoubleReady)
            if t.owner == pid and t.improvement is not None:
                data = t.improvement.data
                if data.has(ImprovementAbility.Heal):
                    opts = R.heal_options(state, t, pid, include_center=True)
                    if t in opts:
                        A.push(state, A.HealAction(pid, t.coordinates, 40))
                    if opts:
                        A.push(state, A.HealOthersAction(pid, t.coordinates))
                if ImprovementEffect.decomposing in t.improvement.effects and \
                        (t.unit is None or not data.has(ImprovementAbility.Bridge)):
                    for _ in range(data.cost):
                        A.push(state, A.IncreaseCurrencyAction(pid, 1))
                    A.push(state, A.DestroyImprovementAction(pid, t.coordinates))


@dataclass
class PeaceTreatyCommand(Command):
    player_id: int
    opponent_id: int
    coords: Optional[Coords] = None
    type = CommandType.PeaceTreaty

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        p, o = state.player(self.player_id), state.player(self.opponent_id)
        if o is None or o.id == NATURE_PLAYER_ID or not DATA.has_player_ability(p, PlayerAbility.PeaceTreaty):
            return False, "peace treaty unavailable"
        if R.has_peace_with(p, o.id) or o.has_message(DiplomacyMessageType.PeaceRequest, p.id):
            return False, "already at peace or requested"
        if not p.knows(o.id) or not R.is_alive(state, o):
            return False, "unknown or dead opponent"
        return True, ""

    def execute(self, state):
        A.push(state, A.PeaceTreatyAction(self.player_id, self.opponent_id))


@dataclass
class PeaceRequestResponseCommand(Command):
    player_id: int
    opponent_id: int
    accepted: bool
    type = CommandType.PeaceRequestResponse

    def is_valid(self, state):
        if self.player_id != state.current_player.id:
            return False, ERR_PLAYER_MISMATCH
        t = pending_trigger(state, self.player_id)
        if t is None or t.type != CommandTriggerType.PeaceRequest or t.opponent_id != self.opponent_id:
            return False, ERR_MISSING_TRIGGER
        return True, ""

    def execute(self, state):
        t = pending_trigger(state, self.player_id)
        state.pending_triggers.remove(t)
        if self.accepted:
            A.push(state, A.UpdateCityConnectionsAction(self.player_id, [self.player_id, self.opponent_id]))
            A.push(state, A.UpdateRoutesAction(self.player_id))
        A.push(state, A.PeaceRequestResponseAction(self.player_id, self.opponent_id, self.accepted))


@dataclass
class BreakPeaceCommand(Command):
    player_id: int
    opponent_id: int
    coords: Optional[Coords] = None
    type = CommandType.BreakPeace

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        if not R.has_peace_with(state.player(self.player_id), self.opponent_id):
            return False, "not at peace"
        return True, ""

    def execute(self, state):
        A.push(state, A.UpdateCityConnectionsAction(self.player_id, [self.player_id, self.opponent_id]))
        A.push(state, A.UpdateRoutesAction(self.player_id))
        A.push(state, A.UpdateRoutesAction(self.opponent_id))
        A.push(state, A.BreakPeaceAction(self.player_id, self.opponent_id))


@dataclass
class EstablishEmbassyCommand(Command):
    player_id: int
    opponent_id: int
    coords: Optional[Coords] = None
    type = CommandType.EstablishEmbassy

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        p, o = state.player(self.player_id), state.player(self.opponent_id)
        if o is None or o.id == NATURE_PLAYER_ID or not p.knows(o.id):
            return False, "unknown opponent"
        if not DATA.has_player_ability(p, PlayerAbility.Embassy):
            return False, "embassy not unlocked"
        if p.currency < R.embassy_cost(state, p):
            return False, "cannot afford"
        if R.embassy_level(o, p.id) > 0:
            return False, "embassy exists"
        if not R.owns_their_capital(state, o):
            return False, "opponent lost their capital"
        return True, ""

    def execute(self, state):
        # the reference engine's step.rs: the embassy, then the host's Meet with the builder on top (it runs first)
        A.push(state, A.EstablishEmbassyAction(self.player_id, self.opponent_id))
        o = state.player(self.opponent_id)
        if o is not None:
            A.push(state, A.MeetAction(self.opponent_id, self.player_id, o.start_tile))


@dataclass
class HideCommand(Command):
    player_id: int
    coords: Coords
    type = CommandType.Hide

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        u = _own_unit_at(state, self.player_id, self.coords)
        if u is None or not u.has(UnitAbility.Hide) or u.has_effect(UnitEffect.Invisible) or u.attacked:
            return False, "cannot hide"
        return True, ""

    def execute(self, state):
        A.push(state, A.HideAction(self.player_id, self.coords))


@dataclass
class DestroyEmbassyCommand(Command):
    player_id: int
    opponent_id: int
    coords: Optional[Coords] = None
    type = CommandType.DestroyEmbassy

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        p, o = state.player(self.player_id), state.player(self.opponent_id)
        if o is None or not R.has_active_embassy_with(state, p, o):
            return False, "no active embassy"
        return True, ""

    def execute(self, state):
        A.push(state, A.DestroyEmbassyAction(self.player_id, self.opponent_id))


class _UnitAbilityCommand(Command):
    """Commands acting with the own unit on `coords`."""

    def _unit(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return None, err
        u = _own_unit_at(state, self.player_id, self.coords)
        if u is None:
            return None, "no own unit"
        return u, ""


@dataclass
class StayCommand(_UnitAbilityCommand):
    """Bot-only: the unit stays and is exhausted (StayCommand.Execute)."""
    player_id: int
    coords: Coords
    type = CommandType.Stay

    def is_valid(self, state):
        if self.player_id != state.current_player.id:
            return False, ERR_PLAYER_MISMATCH
        if pending_trigger(state, self.player_id) is not None:
            return False, ERR_TRIGGER_EXISTS
        return True, ""

    def execute(self, state):
        u = state.tile(self.coords).unit
        if u is not None:
            u.make_exhausted()


@dataclass
class DisembarkCommand(_UnitAbilityCommand):
    player_id: int
    coords: Coords
    type = CommandType.Disembark

    def is_valid(self, state):
        u, err = self._unit(state)
        if u is None or not R.can_disembark(state, u):
            return False, err or "cannot disembark"
        return True, ""

    def execute(self, state):
        A.push(state, A.DisembarkAction(self.player_id, self.coords))


@dataclass
class FreezeAreaCommand(_UnitAbilityCommand):
    player_id: int
    coords: Coords
    type = CommandType.FreezeArea

    def is_valid(self, state):
        u, err = self._unit(state)
        if u is None or not R.can_freeze_area(state, u, 1):
            return False, err or "cannot freeze"
        return True, ""

    def execute(self, state):
        state.tile(self.coords).unit.make_exhausted()
        A.push(state, A.FreezeAreaAction(self.player_id, self.coords, 1, True, False))


@dataclass
class BreakIceCommand(_UnitAbilityCommand):
    player_id: int
    coords: Coords
    type = CommandType.BreakIce

    def is_valid(self, state):
        u, err = self._unit(state)
        if u is None or not R.can_break_ice(state, u):
            return False, err or "cannot break ice"
        return True, ""

    def execute(self, state):
        u = state.tile(self.coords).unit
        u.make_exhausted()
        if u.has_effect(UnitEffect.Invisible):
            A.push(state, A.RevealAction(self.player_id, self.coords))
        A.push(state, A.BreakIceAreaAction(self.player_id, self.coords, 1))


@dataclass
class ExplodeCommand(_UnitAbilityCommand):
    player_id: int
    coords: Coords
    type = CommandType.Explode

    def is_valid(self, state):
        u, err = self._unit(state)
        if u is None or not R.can_explode(state, u):
            return False, err or "cannot explode"
        return True, ""

    def execute(self, state):
        A.push(state, A.ExplodeUnitAction(self.player_id, self.coords))


@dataclass
class BoostCommand(_UnitAbilityCommand):
    player_id: int
    coords: Coords
    type = CommandType.Boost
    ability = UnitAbility.Boost

    def is_valid(self, state):
        u, err = self._unit(state)
        if u is None or not u.has(self.ability) or not u.can_attack() or \
                not R.boost_options(state, state.tile(self.coords), self.player_id):
            return False, err or "cannot boost"
        return True, ""

    def execute(self, state):
        state.tile(self.coords).unit.make_exhausted()
        A.push(state, A.BoostOthersAction(self.player_id, self.coords))


@dataclass
class SwarmCommand(BoostCommand):
    player_id: int
    coords: Coords
    type = CommandType.Swarm
    ability = UnitAbility.Swarm


@dataclass
class DecomposeCommand(Command):
    player_id: int
    coords: Coords
    type = CommandType.Decompose

    def is_valid(self, state):
        ok, err = passes_basic_validation(state, self.player_id)
        if not ok:
            return ok, err
        t = state.tile(self.coords)
        p = state.player(self.player_id)
        if t is None or t.improvement is None or not DATA.has_player_ability(p, PlayerAbility.Decompose) \
                or not R.can_destroy(state, t, p) or ImprovementEffect.decomposing in t.improvement.effects:
            return False, "cannot decompose"
        return True, ""

    def execute(self, state):
        if state.tile(self.coords).owner == self.player_id:
            A.push(state, A.DecomposeAction(self.player_id, self.coords))


@dataclass
class ClearTileEffectCommand(_UnitAbilityCommand):
    player_id: int
    coords: Coords
    effect: int
    type = CommandType.ClearTileEffect

    def is_valid(self, state):
        u, err = self._unit(state)
        if u is None or not state.tile(self.coords).has_effect(self.effect):
            return False, err or "no such effect"
        return True, ""

    def execute(self, state):
        A.push(state, A.ClearTileEffectAction(self.player_id, self.coords, self.effect))
