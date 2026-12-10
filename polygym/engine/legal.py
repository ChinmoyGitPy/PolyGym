"""Legal-command enumeration for action masking (spec 10 §5).

Built from the same enumerators the game uses (CommandUtils.GetUnitActions / GetTrainableUnits /
GetBuildableImprovements / GetImprovementAbilities / GetDiplomacyCommandsForOpponent, plus move, attack and
research), each filtered through the command's own `is_valid` (CommandUtils.AddCommand with
includeUnavailable = false). The bot (polygym/bot.py) calls the same enumerators.
"""
from typing import List

from . import commands as C
from . import rules as R
from .enums import NATURE_PLAYER_ID, CommandTriggerType, ImprovementAbility, PlayerAbility, UnitAbility
from .gamedata import DATA


def _add(out, state, cmd, include_unavailable=False):
    if include_unavailable or cmd.is_valid(state)[0]:
        out.append(cmd)


def unit_actions(state, player, tile, include_unavailable=False):
    """CommandUtils.GetUnitActions 0x0278b434 (spec 10 §1.1), in the game's order."""
    out = []
    u = tile.unit
    if u is None or u.owner != player.id:
        return out
    pid, xy = player.id, tile.coordinates
    if R.can_capture(state, u, tile):
        _add(out, state, C.CaptureCommand(pid, u.id, xy), include_unavailable)
    if R.can_examine_ruins(state, u, tile):
        _add(out, state, C.ExamineRuinsCommand(pid, xy), include_unavailable)
    if R.can_recover(state, u):
        _add(out, state, C.RecoverCommand(pid, xy), include_unavailable)
    if R.can_heal_others(state, u):
        _add(out, state, C.HealOthersCommand(pid, xy), include_unavailable)
    if R.can_disembark(state, u):
        _add(out, state, C.DisembarkCommand(pid, xy), include_unavailable)
    if R.can_be_promoted(state, u):
        _add(out, state, C.PromoteCommand(pid, xy), include_unavailable)
    if R.can_freeze_area(state, u):
        _add(out, state, C.FreezeAreaCommand(pid, xy), include_unavailable)
    if R.can_break_ice(state, u) and any(R.has_breakable_ice(state, t, pid) for t in state.area(xy, 1, True, False)):
        _add(out, state, C.BreakIceCommand(pid, xy), include_unavailable)
    if not u.has(UnitAbility.Grow):
        for t in DATA.unlocked_upgrades_for_unit(player, state, u.type):
            _add(out, state, C.UpgradeCommand(pid, t, xy), include_unavailable)
    if u.can_attack() and pid == state.current_player.id:
        if R.can_disband(state, u, player):
            _add(out, state, C.DisbandCommand(pid, xy), include_unavailable)
        if u.has(UnitAbility.Boost):
            _add(out, state, C.BoostCommand(pid, xy), include_unavailable)
        if u.has(UnitAbility.Swarm):
            _add(out, state, C.SwarmCommand(pid, xy), include_unavailable)
    if R.can_explode(state, u):
        _add(out, state, C.ExplodeCommand(pid, xy), include_unavailable)
    if R.can_unit_build(u):
        for i in DATA.unlocked_improvements(player):
            d = DATA.improvements[i]
            if d.has(ImprovementAbility.Manual) and R.can_build(state, tile, player, d):
                _add(out, state, C.BuildCommand(pid, i, xy), include_unavailable)
    from .enums import TileEffect, TribeAbility
    if (u.can_attack() or u.can_move()) and tile.has_effect(TileEffect.Algae) and \
            (u.has(UnitAbility.Amphibious) or u.has(UnitAbility.Swim) or u.has(UnitAbility.Fly)):
        _add(out, state, C.ClearTileEffectCommand(pid, xy, TileEffect.Algae), include_unavailable)
    if u.can_attack() and u.can_move() and tile.has_effect(TileEffect.Flooded) and \
            not DATA.tribes[player.tribe].has(TribeAbility.Flooded) and \
            not (u.has(UnitAbility.Swim) and not u.has(UnitAbility.Amphibious)):
        _add(out, state, C.ClearTileEffectCommand(pid, xy, TileEffect.Flooded), include_unavailable)
    return out


def trainable_units(state, player, tile, include_unavailable=False):
    """CommandUtils.GetTrainableUnits 0x0278a968."""
    out = []
    if player.id != state.current_player.id or tile.owner != player.id or tile.unit is not None or not tile.is_city:
        return out
    for ut in DATA.unlocked_units(player, state):
        if R.has_unit_terrain(state, tile.coordinates, DATA.units[ut]):
            _add(out, state, C.TrainCommand(player.id, ut, tile.coordinates), include_unavailable)
    return out


def buildable_improvements(state, player, tile, include_unavailable=False):
    """CommandUtils.GetBuildableImprovements 0x0278ae34: unlocked non-Manual improvements with CanBuild."""
    out = []
    if player.id != state.current_player.id:
        return out
    for i in DATA.unlocked_improvements(player):
        d = DATA.improvements[i]
        if not d.has(ImprovementAbility.Manual) and R.can_build(state, tile, player, d):
            _add(out, state, C.BuildCommand(player.id, i, tile.coordinates), include_unavailable)
    return out


def improvement_abilities(state, player, tile, include_unavailable=False):
    """CommandUtils.GetImprovementAbilities 0x0278b198."""
    out = []
    if player.id != state.current_player.id or not R.can_destroy(state, tile, player):
        return out
    if DATA.has_player_ability(player, PlayerAbility.Destroy):
        _add(out, state, C.DestroyCommand(player.id, tile.coordinates), include_unavailable)
    from .enums import ImprovementEffect
    if DATA.has_player_ability(player, PlayerAbility.Decompose) and \
            ImprovementEffect.decomposing not in tile.improvement.effects:
        _add(out, state, C.DecomposeCommand(player.id, tile.coordinates), include_unavailable)
    return out


def diplomacy_commands(state, player, opponent_id, include_unavailable=False):
    """CommandUtils.GetDiplomacyCommandsForOpponent 0x0278c364."""
    out = []
    o = state.player(opponent_id)
    if o is None or opponent_id == NATURE_PLAYER_ID or not player.knows(opponent_id) or not R.is_alive(state, o):
        return out
    cap = R.current_capital(state, o)
    if R.has_peace_with(player, opponent_id):
        _add(out, state, C.BreakPeaceCommand(player.id, opponent_id, cap), include_unavailable)
    elif DATA.has_player_ability(player, PlayerAbility.PeaceTreaty):
        _add(out, state, C.PeaceTreatyCommand(player.id, opponent_id, cap), include_unavailable)
    if R.owns_their_capital(state, o) and DATA.has_player_ability(player, PlayerAbility.Embassy):
        _add(out, state, C.EstablishEmbassyCommand(player.id, opponent_id, cap), include_unavailable)
        _add(out, state, C.DestroyEmbassyCommand(player.id, opponent_id, cap), include_unavailable)
    return out


def trigger_commands(state, player):
    trig = C.pending_trigger(state, player.id)
    out = []
    if trig is None:
        return out
    if trig.type == CommandTriggerType.CityLevelUp:
        city = state.tile(trig.coordinates)
        for r in R.city_rewards_for_level(city.improvement.level - 1):
            _add(out, state, C.CityRewardCommand(player.id, r, trig.coordinates))
    elif trig.type == CommandTriggerType.PeaceRequest:
        for acc in (True, False):
            _add(out, state, C.PeaceRequestResponseCommand(player.id, trig.opponent_id, acc))
    return out


def legal_commands(state) -> List[C.Command]:
    p = state.current_player
    pid = p.id
    if C.pending_trigger(state, pid) is not None:          # spec 10 §5.1: only the trigger's answers
        return trigger_commands(state, p)
    out: List[C.Command] = []
    for tile in state.map.tiles:
        u = tile.unit
        if u is not None and u.owner == pid:
            out.extend(unit_actions(state, p, tile))
            if u.has(UnitAbility.Hide):
                _add(out, state, C.HideCommand(pid, tile.coordinates))
            if u.can_move():
                for dest in R.move_options(state, u):
                    _add(out, state, C.MoveCommand(pid, u.id, tile.coordinates, dest))
            if u.can_attack():
                for tgt in R.attack_options(state, u):
                    _add(out, state, C.AttackCommand(pid, u.id, tile.coordinates, tgt))
        if tile.owner == pid and tile.is_city and tile.unit is None:
            out.extend(trainable_units(state, p, tile))
        if tile.owner == pid or (tile.owner == 0 and tile.get_explored(pid)):
            out.extend(buildable_improvements(state, p, tile))
        if tile.owner == pid:
            out.extend(improvement_abilities(state, p, tile))
    for t in DATA.unlockable_tech(p):
        _add(out, state, C.ResearchCommand(pid, t))
    for oid in p.known_players:
        out.extend(diplomacy_commands(state, p, oid))
    _add(out, state, C.EndTurnCommand(pid))
    return out
