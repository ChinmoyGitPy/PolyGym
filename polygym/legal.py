"""Legal-command enumeration for action masking (spec 10 §5).

Built from the same enumerators the game uses (CommandUtils.GetUnitActions / GetTrainableUnits /
GetBuildableImprovements / GetImprovementAbilities, plus move, attack, research and diplomacy), each filtered
through the command's own `is_valid` (CommandUtils.AddCommand with includeUnavailable = false).
"""
from typing import List

from . import commands as C
from . import rules as R
from .enums import NATURE_PLAYER_ID, CommandTriggerType, ImprovementAbility, PlayerAbility, UnitAbility
from .gamedata import DATA


def _add(out, state, cmd):
    ok, _ = cmd.is_valid(state)
    if ok:
        out.append(cmd)


def legal_commands(state) -> List[C.Command]:
    p = state.current_player
    pid = p.id
    out: List[C.Command] = []
    trig = C.pending_trigger(state, pid)
    if trig is not None:                                     # spec 10 §5.1: only the trigger's answers
        if trig.type == CommandTriggerType.CityLevelUp:
            city = state.tile(trig.coordinates)
            for r in R.city_rewards_for_level(city.improvement.level - 1):
                _add(out, state, C.CityRewardCommand(pid, r, trig.coordinates))
        elif trig.type == CommandTriggerType.PeaceRequest:
            for acc in (True, False):
                _add(out, state, C.PeaceRequestResponseCommand(pid, trig.opponent_id, acc))
        return out

    unlocked_imps = DATA.unlocked_improvements(p)
    for tile in state.map.tiles:
        u = tile.unit
        if u is not None and u.owner == pid:                 # GetUnitActions 0x0278b434
            xy = tile.coordinates
            if R.can_capture(state, u, tile):
                _add(out, state, C.CaptureCommand(pid, u.id, xy))
            if R.can_examine_ruins(state, u, tile):
                _add(out, state, C.ExamineRuinsCommand(pid, xy))
            if R.can_recover(state, u):
                _add(out, state, C.RecoverCommand(pid, xy))
            if R.can_heal_others(state, u):
                _add(out, state, C.HealOthersCommand(pid, xy))
            if R.can_be_promoted(state, u):
                _add(out, state, C.PromoteCommand(pid, xy))
            if not u.has(UnitAbility.Grow):
                for t in DATA.unlocked_upgrades_for_unit(p, state, u.type):
                    _add(out, state, C.UpgradeCommand(pid, t, xy))
            if u.can_attack() and R.can_disband(state, u, p):
                _add(out, state, C.DisbandCommand(pid, xy))
            if R.can_unit_build(u):
                for i in unlocked_imps:
                    d = DATA.improvements[i]
                    if d.has(ImprovementAbility.Manual) and R.can_build(state, tile, p, d):
                        _add(out, state, C.BuildCommand(pid, i, xy))
            if u.has(UnitAbility.Hide):
                _add(out, state, C.HideCommand(pid, xy))
            if u.can_move():
                for dest in R.move_options(state, u):
                    _add(out, state, C.MoveCommand(pid, u.id, xy, dest))
            if u.can_attack():
                for tgt in R.attack_options(state, u):
                    _add(out, state, C.AttackCommand(pid, u.id, xy, tgt))
        if tile.owner == pid and tile.is_city and tile.unit is None:    # GetTrainableUnits 0x0278a968
            for ut in DATA.unlocked_units(p, state):
                if R.has_unit_terrain(state, tile.coordinates, DATA.units[ut]):
                    _add(out, state, C.TrainCommand(pid, ut, tile.coordinates))
        if tile.owner == pid or (tile.owner == 0 and tile.get_explored(pid)):   # GetBuildableImprovements
            for i in unlocked_imps:
                d = DATA.improvements[i]
                if not d.has(ImprovementAbility.Manual) and p.currency >= d.cost and R.can_build(state, tile, p, d):
                    _add(out, state, C.BuildCommand(pid, i, tile.coordinates))
        if tile.owner == pid and R.can_destroy(state, tile, p) and DATA.has_player_ability(p, PlayerAbility.Destroy):
            _add(out, state, C.DestroyCommand(pid, tile.coordinates))

    for t in DATA.unlockable_tech(p):
        _add(out, state, C.ResearchCommand(pid, t))
    for oid in p.known_players:                              # GetDiplomacyCommandsForOpponent 0x0278c364
        o = state.player(oid)
        if o is None or oid == NATURE_PLAYER_ID or not R.is_alive(state, o):
            continue
        if R.has_peace_with(p, oid):
            _add(out, state, C.BreakPeaceCommand(pid, oid))
        else:
            _add(out, state, C.PeaceTreatyCommand(pid, oid))
        _add(out, state, C.EstablishEmbassyCommand(pid, oid))
    _add(out, state, C.EndTurnCommand(pid))
    return out
