"""The game as text, for language models: a player's view of the state and its legal actions in plain English.

Everything here reads the engine through its public API plus `engine._state` (a Python copy of the game on
either backend), so it shows exactly what the player could see: fog of war, invisible enemy units and unknown
opponents' scores are hidden as in the observations.

    describe_state(engine, player_id)    -> str          the player's view: economy, map, cities, units, rivals
    legal_actions(engine)                 -> [(id, str)]  every legal action id with a description
    describe_action(engine, action_id)    -> str          one action id in words
    format_actions(engine, player_id)     -> str          the legal actions grouped by unit / city / topic
"""
from typing import Dict, List, Optional, Tuple

from ..engine import commands as C
from ..engine import rules as R
from ..engine.codec import ActionCodec
from ..engine.enums import (NATURE_PLAYER_ID, CityReward, CommandTriggerType, DiplomacyRelationState, GameMode,
                            ImprovementType, Terrain, UnitEffect)
from ..engine.gamedata import DATA

TERRAIN_GLYPH = {Terrain.Water: "~", Terrain.Ocean: "=", Terrain.Field: ".", Terrain.Mountain: "^",
                 Terrain.Forest: "f", Terrain.Ice: "#"}
MAP_LEGEND = ("terrain: . field, f forest, ^ mountain, ~ shallow water, = ocean, # ice, ? unexplored; "
              "on top: C your city, X enemy city, v unclaimed village, R ruins, U your unit, E enemy unit "
              "(a unit in a city shows the unit)")

REWARD_TEXT = {
    CityReward.Workshop: "+1 star of production per turn",
    CityReward.Explorer: "a free explorer reveals the map around the city",
    CityReward.CityWall: "city walls (defence bonus x4 for units in the city)",
    CityReward.Resources: "+5 stars now",
    CityReward.PopulationGrowth: "+3 population now",
    CityReward.BorderGrowth: "the city's borders grow by one tile",
    CityReward.Park: "+1 production and +250 score",
    CityReward.SuperUnit: "a free Giant (super unit) in the city",
}

MODE_TEXT = {
    GameMode.Domination: "Domination: win by capturing every enemy city (eliminating all opponents)",
    GameMode.Might: "Might: win by holding every capital",
    GameMode.Glory: "Glory: the first player to reach the score limit wins",
    GameMode.Perfection: "Perfection: the highest score at the turn limit wins",
}


def pretty(name: str) -> str:
    """'MindBender' -> 'Mind Bender', 'Cloak_Boat' -> 'Cloak Boat'."""
    out = []
    for i, ch in enumerate(name.replace("_", " ")):
        if ch.isupper() and i and name[i - 1].islower():
            out.append(" ")
        out.append(ch)
    return "".join(out)


def _hp(v) -> str:
    """Health is stored x10 (a Warrior has 100 = 10 HP)."""
    return f"{v / 10:g}"


def _xy(c) -> str:
    return f"({c[0]},{c[1]})"


def _tribe(state, pid) -> str:
    p = state.player(pid)
    return pretty(p.tribe.name) if p is not None else "?"


def _relation(me, oid) -> str:
    r = me.relations.get(oid)
    st = r.state if r is not None else DiplomacyRelationState.Neutral
    return {DiplomacyRelationState.Peace: "at peace", DiplomacyRelationState.CoolDown: "peace just broken",
            DiplomacyRelationState.War: "at war"}.get(st, "neutral")


def unit_label(state, u) -> str:
    return f"{pretty(u.type.name)} #{u.id}"


def unit_status(state, u, owner_view=True) -> str:
    parts = [f"{_hp(u.health)}/{_hp(R.max_health(u))} HP"]
    if owner_view:
        if u.can_move():
            parts.append("can move")
        if u.can_attack():
            parts.append("can attack")
        if not u.can_move() and not u.can_attack():
            parts.append("done this turn")
    if u.promotion_level > 0:
        parts.append("veteran")
    if u.passenger is not None:          # another player's ship does not show which unit it carries
        parts.append(f"carrying {pretty(u.passenger.type.name)}" if owner_view else "carrying a unit")
    effects = [pretty(e.name).lower() for e in u.effects if e != UnitEffect.DoubleReady]
    if effects:
        parts.append(", ".join(effects))
    return ", ".join(parts)


def unit_stats(data) -> str:
    return (f"attack {data.attack / 10:g}, defence {data.defence / 10:g}, move {data.movement}, "
            f"range {data.range}, {_hp(data.health)} HP")


# ------------------------------------------------------------------------------------------------------------
# State
# ------------------------------------------------------------------------------------------------------------
def describe_map(state, pid) -> str:
    W, H = state.map.width, state.map.height
    header = "    " + "".join(str(x % 10) for x in range(W))
    rows = [f"x:  {''.join(str(x // 10) if x >= 10 else ' ' for x in range(W))}".rstrip(), header]
    for y in range(H - 1, -1, -1):
        row = []
        for x in range(W):
            t = state.tile((x, y))
            if not t.get_explored(pid):
                row.append("?")
                continue
            u = R.visible_unit(state, t, pid)
            if u is not None:
                row.append("U" if u.owner == pid else "E")
            elif t.is_city:
                row.append("C" if t.owner == pid else ("v" if t.owner == 0 else "X"))
            elif t.has_improvement(ImprovementType.Ruin):
                row.append("R")
            else:
                row.append(TERRAIN_GLYPH.get(t.terrain, "?"))
        rows.append(f"{y:>3} {''.join(row)}")
    return "\n".join(rows)


def describe_state(engine, player_id: int, state=None) -> str:
    """The player's view of the game as text (what a human would see on screen, as lists)."""
    st = state if state is not None else engine._state
    pid = player_id
    me = st.player(pid)
    lines = []
    mode = st.settings.game_mode
    rules = st.settings.rules
    lines.append(f"Turn {st.current_turn}. You are player {pid} ({pretty(me.tribe.name)}).")
    goal = MODE_TEXT.get(mode, pretty(mode.name))
    limit = getattr(engine.config, "max_turns", 0) or rules.turn_limit
    lines.append(f"Game mode: {goal}." + (f" The game is cut off at turn {limit}; then the highest score "
                                         "leads." if limit else ""))
    income = R.income_for(st, me)
    n_units = R.count_units(st, pid)
    lines.append(f"Stars: {me.currency} (+{income} per turn). Score: {me.score}. Cities: {me.cities}. "
                 f"Units: {n_units}.")
    techs = [pretty(t.name) for t in me.available_tech]
    lines.append("Researched: " + (", ".join(techs) if techs else "nothing"))
    trig = C.pending_trigger(st, pid)
    if trig is not None:
        if trig.type == CommandTriggerType.CityLevelUp:
            lines.append(f"DECISION PENDING: your city at {_xy(trig.coordinates)} levelled up; choose its reward.")
        elif trig.type == CommandTriggerType.PeaceRequest:
            lines.append(f"DECISION PENDING: player {trig.opponent_id} ({_tribe(st, trig.opponent_id)}) "
                         "offers peace; accept or reject.")
    lines.append("")
    lines.append(f"Map ({st.map.width}x{st.map.height}). x grows to the right, y grows upward; the left "
                 "column is y. " + MAP_LEGEND + ".")
    lines.append(describe_map(st, pid))
    lines.append("")

    own_cities, other_cities, ruins, resources = [], [], [], []
    own_units, enemy_units = [], []
    for t in st.map.tiles:
        if not t.get_explored(pid):
            continue
        xy = t.coordinates
        if t.is_city:
            imp = t.improvement
            if t.owner == pid:
                need = t.population_needed_to_upgrade()
                work = R.calculate_work(st, t, R.calculate_improvement_level(st, t))
                extra = []
                if t.capital_of == pid or xy == me.start_tile:
                    extra.append("capital")
                if CityReward.CityWall in imp.rewards:
                    extra.append("walls")
                if R.is_connected(t) and xy != me.start_tile:
                    extra.append("connected to the capital")
                units_home = R.city_unit_count(st, xy)
                own_cities.append(
                    f"- {_xy(xy)} level {imp.level}" + (f" ({', '.join(extra)})" if extra else "") +
                    f": {need} more population to level up, +{work} stars per turn, supports "
                    f"{units_home}/{imp.level + 1} units")
            else:
                who = "unclaimed village" if t.owner == 0 else f"player {t.owner} ({_tribe(st, t.owner)})"
                cap = " capital" if t.capital_of and t.capital_of == t.owner else ""
                other_cities.append(f"- {_xy(xy)} {who}{cap}, level {imp.level}")
        elif t.has_improvement(ImprovementType.Ruin):
            ruins.append(_xy(xy))
        res = R.get_resource(st, t, pid)
        if res is not None and t.owner in (0, pid):
            resources.append(f"{pretty(res.name).lower()} {_xy(xy)}")
        u = R.visible_unit(st, t, pid)
        if u is not None:
            if u.owner == pid:
                own_units.append(f"- {unit_label(st, u)} at {_xy(xy)}: {unit_status(st, u)}")
            else:
                who = "Nature" if u.owner == NATURE_PLAYER_ID else f"player {u.owner} ({_tribe(st, u.owner)})"
                enemy_units.append(f"- {unit_label(st, u)} of {who} at {_xy(xy)}: "
                                   f"{unit_status(st, u, owner_view=False)}")
    lines.append("Your cities:")
    lines.extend(own_cities or ["- none"])
    lines.append("Your units:")
    lines.extend(own_units or ["- none"])
    lines.append("Visible enemy units:")
    lines.extend(enemy_units or ["- none"])
    lines.append("Other cities you have seen:")
    lines.extend(other_cities or ["- none"])
    if ruins:
        lines.append("Ruins (move a unit there, then examine them for a reward): " + ", ".join(ruins))
    if resources:
        lines.append("Resources you can use (in your land or unclaimed): " + ", ".join(resources))
    lines.append("Opponents:")
    for o in st.players:
        if o.id in (pid, NATURE_PLAYER_ID):
            continue
        alive = R.is_alive(st, o)
        if me.knows(o.id):
            lines.append(f"- player {o.id} ({pretty(o.tribe.name)}): {'alive' if alive else 'eliminated'}, "
                         f"score {o.score}, {o.cities} cities, {_relation(me, o.id)}")
        else:
            lines.append(f"- player {o.id}: not met yet" + ("" if alive else " (eliminated)"))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------------
# Actions
# ------------------------------------------------------------------------------------------------------------
def _codec(state) -> ActionCodec:
    return ActionCodec(state.map.width)


def _unit_at(state, xy):
    t = state.tile(xy)
    return t.unit if t is not None else None


def _tech_unlocks(tech, tribe) -> str:
    d = DATA.techs[tech]
    units = [pretty(DATA.unit_override(u, tribe).name) for u in d.unit_unlocks
             if not DATA.units[DATA.unit_override(u, tribe)].hidden]
    imps = [pretty(DATA.improvement_override(i, tribe).name) for i in d.improvement_unlocks
            if not DATA.improvements[DATA.improvement_override(i, tribe)].hidden]
    abil = [pretty(a.name) for a in d.ability_unlocks]
    moves = [pretty(t.name).lower() for t in d.movement_unlocks]
    parts = []
    if units:
        parts.append("units " + ", ".join(units))
    if imps:
        parts.append("buildings " + ", ".join(imps))
    if abil:
        parts.append("abilities " + ", ".join(abil))
    if moves:
        parts.append("movement on " + ", ".join(moves))
    return "; ".join(parts)


def describe_command(cmd, state, player_id) -> str:
    """One legal command in plain English, with the numbers a player would look at (cost, damage, ...)."""
    st = state
    me = st.player(player_id)
    t = type(cmd)
    if t is C.MoveCommand:
        dest = st.tile(cmd.to)
        note = ""
        if dest.is_city and dest.owner != player_id:
            note = " (into an unclaimed village)" if dest.owner == 0 else f" (into player {dest.owner}'s city)"
        elif dest.has_improvement(ImprovementType.Ruin):
            note = " (onto ruins)"
        elif dest.terrain in TERRAIN_GLYPH:
            note = f" ({pretty(dest.terrain.name).lower()})"
        return f"move to {_xy(cmd.to)}{note}"
    if t is C.AttackCommand:
        atk = _unit_at(st, cmd.origin)
        dfd = _unit_at(st, cmd.target)
        if dfd is None:
            return f"attack {_xy(cmd.target)}"
        r = R.battle_results(st, atk, dfd, need_move=False)
        who = "Nature" if dfd.owner == NATURE_PLAYER_ID else f"player {dfd.owner}"
        outcome = f"deals {_hp(r.attack_damage)} damage"
        if r.attack_damage >= dfd.health:
            outcome += ", kills it"
        elif r.retaliation_damage > 0:
            outcome += f", takes {_hp(r.retaliation_damage)} back"
        return f"attack {unit_label(st, dfd)} of {who} at {_xy(cmd.target)} ({_hp(dfd.health)} HP left): {outcome}"
    if t is C.CaptureCommand:
        tile = st.tile(cmd.coords)
        what = "the unclaimed village" if tile.owner == 0 else f"player {tile.owner}'s city"
        return f"capture {what} here (it becomes your city)"
    if t is C.ExamineRuinsCommand:
        return "examine the ruins here (random reward: stars, tech, population, a unit or an explorer)"
    if t is C.RecoverCommand:
        u = _unit_at(st, cmd.coords)
        return f"recover (heal {_hp(R.unit_heal_amount(st, u, st.tile(cmd.coords)))} HP; uses the unit's turn)"
    if t is C.HealOthersCommand:
        return "heal adjacent friendly units"
    if t is C.PromoteCommand:
        return "promote to veteran (full heal, +5 max HP)"
    if t is C.UpgradeCommand:
        return f"upgrade to {pretty(cmd.unit_type.name)} for {DATA.units[cmd.unit_type].cost} stars"
    if t is C.DisbandCommand:
        return "disband the unit (refunds half its cost)"
    if t is C.HideCommand:
        return "become invisible"
    if t is C.DisembarkCommand:
        return "disembark here"
    if t is C.FreezeAreaCommand:
        return "freeze the surrounding area"
    if t is C.BreakIceCommand:
        return "break the surrounding ice"
    if t is C.ExplodeCommand:
        return "explode, damaging and poisoning adjacent units"
    if t in (C.BoostCommand, C.SwarmCommand):
        return "boost adjacent friendly units"
    if t is C.ClearTileEffectCommand:
        return f"clear the {pretty(cmd.effect.name).lower()} from this tile"
    if t is C.TrainCommand:
        d = DATA.units[cmd.unit_type]
        return (f"train {pretty(cmd.unit_type.name)} in the city at {_xy(cmd.coords)} for {d.cost} stars "
                f"({unit_stats(d)})")
    if t is C.BuildCommand:
        d = DATA.improvements[cmd.improvement]
        gains = []
        if d.population_reward:
            gains.append(f"+{d.population_reward} population")
        if d.currency_reward:
            gains.append(f"+{d.currency_reward} stars")
        if d.work:
            gains.append(f"+{d.work} stars per turn per level")
        cost = f"for {d.cost} stars" if d.cost else "free"
        return (f"build {pretty(cmd.improvement.name)} at {_xy(cmd.coords)} {cost}" +
                (f" ({', '.join(gains)})" if gains else ""))
    if t is C.DestroyCommand:
        return f"destroy the {pretty(st.tile(cmd.coords).improvement.type.name)} at {_xy(cmd.coords)}"
    if t is C.DecomposeCommand:
        return f"decompose the building at {_xy(cmd.coords)} (refund over time)"
    if t is C.ResearchCommand:
        price = DATA.tech_price(cmd.tech, me)
        unlocks = _tech_unlocks(cmd.tech, me.tribe)
        return f"research {pretty(cmd.tech.name)} for {price} stars" + (f" (unlocks {unlocks})" if unlocks else "")
    if t is C.PeaceTreatyCommand:
        return f"offer peace to player {cmd.opponent_id} ({_tribe(st, cmd.opponent_id)})"
    if t is C.BreakPeaceCommand:
        return f"break the peace with player {cmd.opponent_id} ({_tribe(st, cmd.opponent_id)})"
    if t is C.EstablishEmbassyCommand:
        return (f"build an embassy in player {cmd.opponent_id}'s capital for {R.embassy_cost(st, me)} stars "
                "(income for both while there is no war)")
    if t is C.DestroyEmbassyCommand:
        return f"destroy player {cmd.opponent_id}'s embassy in your capital"
    if t is C.CityRewardCommand:
        return f"choose {pretty(cmd.reward.name)}: {REWARD_TEXT.get(cmd.reward, '')}".rstrip(": ")
    if t is C.PeaceRequestResponseCommand:
        return f"{'accept' if cmd.accepted else 'reject'} peace with player {cmd.opponent_id}"
    if t is C.EndTurnCommand:
        return "end your turn"
    return repr(cmd)


def _decoded(engine, state) -> List[Tuple[int, C.Command]]:
    codec = _codec(state)
    return [(int(a), codec.decode(int(a), state)) for a in engine.get_legal_actions()]


_UNIT_COMMANDS = (C.MoveCommand, C.AttackCommand, C.CaptureCommand, C.ExamineRuinsCommand, C.RecoverCommand,
                  C.HealOthersCommand, C.PromoteCommand, C.UpgradeCommand, C.DisbandCommand, C.HideCommand,
                  C.DisembarkCommand, C.FreezeAreaCommand, C.BreakIceCommand, C.ExplodeCommand, C.BoostCommand,
                  C.SwarmCommand, C.ClearTileEffectCommand)


def _unit_xy(cmd):
    if not isinstance(cmd, _UNIT_COMMANDS):
        return None
    return getattr(cmd, "frm", None) or getattr(cmd, "origin", None) or cmd.coords


def label_command(cmd, state, player_id) -> str:
    """describe_command prefixed with the acting unit, e.g. 'Warrior #3 at (2,3): move to (3,4) (field)'."""
    text = describe_command(cmd, state, player_id)
    xy = _unit_xy(cmd)
    u = _unit_at(state, xy) if xy is not None else None
    return f"{unit_label(state, u)} at {_xy(xy)}: {text}" if u is not None else text


def describe_action(engine, action: int, player_id: Optional[int] = None, state=None) -> str:
    """One action id of the current player in plain English."""
    st = state if state is not None else engine._state
    pid = player_id if player_id is not None else engine.current_player()
    return label_command(_codec(st).decode(int(action), st), st, pid)


def legal_actions(engine, player_id: Optional[int] = None, state=None) -> List[Tuple[int, str]]:
    """[(action id, description)] for every legal action of the current player, in id order."""
    st = state if state is not None else engine._state
    pid = player_id if player_id is not None else engine.current_player()
    return [(a, label_command(cmd, st, pid)) for a, cmd in _decoded(engine, st)]


def format_actions(engine, player_id: Optional[int] = None, state=None) -> str:
    """The legal actions grouped for reading: one block per unit, then cities, buildings, research,
    diplomacy and decisions. Each line starts with the action id to answer with."""
    st = state if state is not None else engine._state
    pid = player_id if player_id is not None else engine.current_player()
    groups: Dict[str, List[str]] = {}
    order: List[str] = []

    def add(group, line):
        if group not in groups:
            groups[group] = []
            order.append(group)
        groups[group].append(line)

    decoded = _decoded(engine, st)
    # units first, in map order, so a unit's options sit together
    for a, cmd in sorted(decoded, key=lambda ac: ac[0]):
        text = describe_command(cmd, st, pid)
        xy = _unit_xy(cmd)
        if xy is not None:
            u = _unit_at(st, xy)
            head = f"{unit_label(st, u)} at {_xy(xy)} ({unit_status(st, u)})" if u is not None else f"unit at {_xy(xy)}"
            add(head, f"[{a}] {text}")
        elif isinstance(cmd, C.TrainCommand):
            add("Train units", f"[{a}] {text}")
        elif isinstance(cmd, (C.BuildCommand, C.DestroyCommand, C.DecomposeCommand)):
            add("Build", f"[{a}] {text}")
        elif isinstance(cmd, C.ResearchCommand):
            add("Research", f"[{a}] {text}")
        elif isinstance(cmd, (C.CityRewardCommand, C.PeaceRequestResponseCommand)):
            add("Decision", f"[{a}] {text}")
        elif isinstance(cmd, C.EndTurnCommand):
            add("End turn", f"[{a}] {text}")
        else:
            add("Diplomacy", f"[{a}] {text}")
    unit_groups = [g for g in order if g not in ("Train units", "Build", "Research", "Decision", "Diplomacy",
                                                 "End turn")]
    final = unit_groups + [g for g in ("Decision", "Train units", "Build", "Research", "Diplomacy", "End turn")
                           if g in groups]
    blocks = []
    for g in final:
        blocks.append(g + ":")
        blocks.extend("  " + line for line in groups[g])
    return "\n".join(blocks)
