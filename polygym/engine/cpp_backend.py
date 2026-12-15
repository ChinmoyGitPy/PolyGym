"""The C++ engine (`polygym._core`, built from cpp/src) behind the same API as `PyEngine`.

`CppEngine` implements every public method and property of `polygym.engine.api.PyEngine` with the same
signatures, array shapes and dtypes, and gives identical results for the same config and seed: the C++ code is a
line-by-line port of the Python engine and bot, including .NET's unstable sort and every float32 rounding step
(tests/test_cpp_parity.py plays both side by side and compares the full state after every command).

Snapshots from `get_state` are C++ snapshots: restore them with `set_state` on a CppEngine.

Tooling that needs Python objects gets them on demand: `engine._state` builds a read-only Python `GameState`
copy of the current game, and command listeners receive `(GameState copy, Command)` after every command (both are
built only when a listener is attached, so they cost nothing otherwise).
"""
import pickle
from typing import List, Optional

import numpy as np

from .. import _core
from . import commands as C
from .api import (STREAM_POLICY, EngineConfig, IllegalAction, controller_handicap, derive_seed, resolve_config,
                  _enum)
from .enums import (BotDifficulty, CityReward, CommandTriggerType, CommandType, DeathCondition, DiplomacyRelationState,
                    GameMode, GameStateState, GameType, ImprovementEffect, ImprovementType, MapPreset, ResourceType,
                    TaskType, TechType, Terrain, TileEffect, TribeType, UnitEffect, UnitType)
from .observation import observation_shapes
from .state import (CommandTrigger, DiplomacyMessage, DiplomacyRelation, GameRules, GameSettings, GameState,
                    ImprovementState, MapData, PlayerState, Task, TileData, UnitState)

_COORD_COMMANDS = {
    CommandType.Recover: C.RecoverCommand, CommandType.HealOthers: C.HealOthersCommand,
    CommandType.Promote: C.PromoteCommand, CommandType.ExamineRuins: C.ExamineRuinsCommand,
    CommandType.Disband: C.DisbandCommand, CommandType.Destroy: C.DestroyCommand, CommandType.Hide: C.HideCommand,
    CommandType.Stay: C.StayCommand, CommandType.Disembark: C.DisembarkCommand,
    CommandType.FreezeArea: C.FreezeAreaCommand, CommandType.BreakIce: C.BreakIceCommand,
    CommandType.Explode: C.ExplodeCommand, CommandType.Boost: C.BoostCommand, CommandType.Swarm: C.SwarmCommand,
    CommandType.Decompose: C.DecomposeCommand,
}
_DIPLOMACY_COMMANDS = {
    CommandType.PeaceTreaty: C.PeaceTreatyCommand, CommandType.BreakPeace: C.BreakPeaceCommand,
    CommandType.EstablishEmbassy: C.EstablishEmbassyCommand, CommandType.DestroyEmbassy: C.DestroyEmbassyCommand,
}
OPINION_KINDS = ("Brave", "Like", "Embassy", "Peaceful", "CommonRelation", "Powerful", "Threatening", "Aggression",
                 "DifferentRelation", "Weak", "Winning", "Intrusive", "Dislike")


def _xy(x, y):
    return None if (x, y) == (-1, -1) else (x, y)


def command_from_tuple(t) -> C.Command:
    """The Python Command for a C++ command tuple (type, player, unit id, ax, ay, bx, by, arg, accepted)."""
    ctype, pid, uid, ax, ay, bx, by, arg, accepted = t
    ct = CommandType(ctype)
    a, b = _xy(ax, ay), _xy(bx, by)
    if ct == CommandType.Move:
        return C.MoveCommand(pid, uid, a, b)
    if ct == CommandType.Attack:
        return C.AttackCommand(pid, uid, a, b)
    if ct == CommandType.Train:
        return C.TrainCommand(pid, UnitType(arg), a)
    if ct == CommandType.Build:
        return C.BuildCommand(pid, ImprovementType(arg), a)
    if ct == CommandType.Research:
        return C.ResearchCommand(pid, TechType(arg))
    if ct == CommandType.Capture:
        return C.CaptureCommand(pid, uid, a)
    if ct == CommandType.CityReward:
        return C.CityRewardCommand(pid, CityReward(arg), a)
    if ct == CommandType.Upgrade:
        return C.UpgradeCommand(pid, UnitType(arg), a)
    if ct in _DIPLOMACY_COMMANDS:
        return _DIPLOMACY_COMMANDS[ct](pid, arg, a)
    if ct == CommandType.PeaceRequestResponse:
        return C.PeaceRequestResponseCommand(pid, arg, bool(accepted))
    if ct == CommandType.ClearTileEffect:
        return C.ClearTileEffectCommand(pid, a, TileEffect(arg))
    if ct == CommandType.EndTurn:
        return C.EndTurnCommand(pid)
    if ct in _COORD_COMMANDS:
        return _COORD_COMMANDS[ct](pid, a)
    raise ValueError(f"unknown command type {ctype}")


# ---------------------------------------------------------------------------------------------------------------
# C++ state dump -> Python GameState (for replays, tooling and the parity tests)
# ---------------------------------------------------------------------------------------------------------------
def _unit_from_dump(u) -> Optional[UnitState]:
    if u is None:
        return None
    return UnitState(id=u["id"], owner=u["owner"], type=UnitType(u["type"]), coordinates=u["coordinates"],
                     home=u["home"], health=u["health"], promotion_level=u["promotion_level"], xp=u["xp"],
                     moved=u["moved"], attacked=u["attacked"], direction=_direction(u["direction"]),
                     created_turn=u["created_turn"], effects=[UnitEffect(e) for e in u["effects"]],
                     leader=u["leader"], follower=u["follower"], passenger=_unit_from_dump(u["passenger"]),
                     previous_turn_end_coordinates=u["previous_turn_end_coordinates"],
                     is_temporary_explorer=u["is_temporary_explorer"])


def _direction(d):
    from .enums import GridDirection
    return GridDirection(d)


def state_from_dump(d) -> GameState:
    """Build a Python GameState equal to a C++ `Engine.dump_state()`."""
    s = d["settings"]
    r = s["rules"]
    rules = GameRules(turn_limit=r["turn_limit"], score_limit=r["score_limit"], win_by_capital=r["win_by_capital"],
                      win_by_extermination=r["win_by_extermination"], allow_mirror_pick=r["allow_mirror_pick"],
                      allow_special_tribes=r["allow_special_tribes"], allow_tech_sharing=r["allow_tech_sharing"],
                      death_condition=DeathCondition(r["death_condition"]))
    settings = GameSettings(game_mode=GameMode(s["game_mode"]), game_type=GameType(s["game_type"]),
                            map_preset=MapPreset(s["map_preset"]), map_width=s["map_width"],
                            difficulty=BotDifficulty(s["difficulty"]), rules=rules)
    st = GameState(settings, seed=d["seed"], version=d["version"])
    st.current_turn = d["current_turn"]
    st.current_player_index = d["current_player_index"]
    st.current_unit_id = d["current_unit_id"]
    st.state = GameStateState(d["state"])
    tiles = []
    for t in d["tiles"]:
        imp = None
        if t["improvement"] is not None:
            i = t["improvement"]
            imp = ImprovementState(type=ImprovementType(i["type"]), owner=i["owner"], founder=i["founder"],
                                   level=i["level"], founded=i["founded"], xp=i["xp"], population=i["population"],
                                   production=i["production"], base_score=i["base_score"],
                                   border_size=i["border_size"], upgrade=i["upgrade"],
                                   connected_to_capital_of=i["connected_to_capital_of"],
                                   rewards=[CityReward(x) for x in i["rewards"]],
                                   effects=[ImprovementEffect(x) for x in i["effects"]])
        tiles.append(TileData(x=t["x"], y=t["y"], terrain=Terrain(t["terrain"]), climate=t["climate"], skin=t["skin"],
                              effects=[TileEffect(e) for e in t["effects"]], altitude=t["altitude"], owner=t["owner"],
                              capital_of=t["capital_of"], explorers=list(t["explorers"]),
                              ruling_city=t["ruling_city"], improvement=imp,
                              resource=ResourceType(t["resource"]) if t["resource"] is not None else None,
                              unit=_unit_from_dump(t["unit"]), has_road=t["has_road"], has_route=t["has_route"],
                              had_route=t["had_route"], continent=t["continent"],
                              bridge_horizontal=t["bridge_horizontal"],
                              last_population_check=t["last_population_check"],
                              available_population=t["available_population"]))
    st.map = MapData(d["width"], d["height"], tiles)
    for p in d["players"]:
        ps = PlayerState(id=p["id"], tribe=TribeType(p["tribe"]), auto_play=p["auto_play"], start_tile=p["start_tile"],
                         climate=p["climate"], skin=p["skin"], handicap=p["handicap"], resigned_turn=p["resigned_turn"],
                         available_tech=[TechType(x) for x in p["available_tech"]],
                         tasks=[Task(TaskType(a), started=b, completed=c, counter=k) for a, b, c, k in p["tasks"]],
                         known_players=list(p["known_players"]),
                         built_unique_improvements=[ImprovementType(x) for x in p["built_unique_improvements"]],
                         messages=[DiplomacyMessage(a, b) for a, b in p["messages"]], currency=p["currency"],
                         score=p["score"], end_score=p["end_score"], cities=p["cities"], kills=p["kills"],
                         casualties=p["casualties"], wipe_outs=p["wipe_outs"], killer_id=p["killer_id"],
                         killed_turn=p["killed_turn"], resigned_at_command_index=p["resigned_at_command_index"],
                         wiped_at_command_index=p["wiped_at_command_index"])
        for oid, v in p["relations"].items():
            ps.relations[oid] = DiplomacyRelation(DiplomacyRelationState(v[0]), *v[1:])
        om = p["opinion_manager"]
        if om is not None:
            from .bot import OpinionManager, OpinionState
            mgr = OpinionManager()
            mgr.clean_at = tuple(om["clean_at"]) if om["clean_at"] is not None else None
            for oid, total, reasons in om["opinions"]:
                mgr.opinions[oid] = OpinionState(total=total, reasons={OPINION_KINDS[k]: v for k, v in
                                                                      enumerate(reasons) if v is not None})
            ps.opinion_manager = mgr
        st.players.append(ps)
    st.current_command = d["current_command"]
    st.command_stack = [None] * d["command_count"]
    st.pending_triggers = [CommandTrigger(a, CommandTriggerType(b), c, k) for a, b, c, k in d["pending_triggers"]]
    st.flag_update_routes = d["flag_update_routes"]
    if d["winner_id"] is not None:
        st.winner_id = d["winner_id"]
    return st


# ---------------------------------------------------------------------------------------------------------------
class CppEngine:
    """C++ backend (see the module docstring)."""

    backend = "cpp"

    def __init__(self, config: Optional[EngineConfig] = None):
        self.config = config or EngineConfig()
        self._n, self._width, self._controllers = resolve_config(self.config)
        tribes = self.config.tribes
        spec = dict(
            tribes=[] if isinstance(tribes, str) else [int(_enum(TribeType, t)) for t in tribes],
            random_pool={"random": 1, "random_regular": 2}.get(tribes, 0) if isinstance(tribes, str) else 0,
            n_players=self._n, map_width=self._width,
            map_preset=int(_enum(MapPreset, self.config.map_preset)),
            game_mode=int(_enum(GameMode, self.config.game_mode)),
            is_agent=[1 if c == "agent" else 0 for c in self._controllers],
            handicaps=[controller_handicap(c) for c in self._controllers],
            max_turns=int(self.config.max_turns),
            obs_format=0 if self.config.obs_format == "onehot" else 1,
        )
        self._e = _core.Engine(spec)
        self._blocks = {name: (start, size) for name, start, size in self._e.action_blocks()}
        self._listeners = []
        self._mask = None
        self.tribes = None
        self.seed = None

    # ---- static description ----------------------------------------------------------------------
    @property
    def num_actions(self) -> int:
        return self._e.num_actions

    @property
    def map_width(self) -> int:
        return self._width

    @property
    def n_players(self) -> int:
        return self._n

    @property
    def player_ids(self) -> List[int]:
        return list(range(1, self._n + 1))

    @property
    def end_turn_action(self) -> int:
        return self._blocks["end_turn"][0]

    def controller(self, player_id: int) -> str:
        return self._controllers[player_id - 1]

    def agent_ids(self) -> List[int]:
        return [pid for pid in self.player_ids if self.controller(pid) == "agent"]

    def observation_shapes(self):
        return observation_shapes(self.config.obs_format, self._width, self._n)

    def action_blocks(self):
        return dict(self._blocks)

    # ---- episode ----------------------------------------------------------------------------------
    def reset(self, seed: int) -> None:
        seed = int(seed)
        self._mask = None
        self._e.reset(seed & 0xFFFFFFFF)
        self.tribes = [TribeType(t).name.lower() for t in self._e.tribes()]
        self.seed = seed
        self._mask = None

    def policy_seed(self, player_id: int) -> int:
        return derive_seed(self.seed, STREAM_POLICY + player_id)

    # ---- snapshots --------------------------------------------------------------------------------
    def get_state(self) -> bytes:
        return pickle.dumps(("polygym-cpp", self._e.save(), self.seed), protocol=pickle.HIGHEST_PROTOCOL)

    def set_state(self, snapshot: bytes) -> None:
        tag, blob, seed = pickle.loads(snapshot)
        if tag != "polygym-cpp":
            raise ValueError("not a CppEngine snapshot")
        self._e.load(blob)
        self.tribes = [TribeType(t).name.lower() for t in self._e.tribes()]
        self.seed = seed
        self._mask = None

    def clone(self) -> "CppEngine":
        e = CppEngine(self.config)
        e.set_state(self.get_state())
        return e

    # ---- queries ----------------------------------------------------------------------------------
    @property
    def _state(self) -> GameState:
        """A Python copy of the current game (read-only: changing it does not change the engine)."""
        return state_from_dump(self._e.dump_state())

    def current_player(self) -> int:
        return self._e.current_player()

    def turn(self) -> int:
        return self._e.turn()

    def is_terminal(self) -> bool:
        return self._e.is_terminal()

    def is_truncated(self) -> bool:
        return self._e.is_truncated()

    def winner(self) -> int:
        return self._e.winner()

    def is_alive(self, player_id: int) -> bool:
        return self._e.is_alive(player_id)

    def score(self, player_id: int) -> int:
        return self._e.score(player_id)

    def stars(self, player_id: int) -> int:
        return self._e.stars(player_id)

    def set_handicap(self, player_id: int, handicap: int) -> None:
        self._e.set_handicap(int(player_id), int(handicap))
        self._mask = None

    # ---- actions ----------------------------------------------------------------------------------
    def action_mask(self) -> np.ndarray:
        if self._mask is None:
            self._mask = self._e.action_mask()
        return self._mask

    def get_legal_actions(self) -> np.ndarray:
        return self._e.legal_actions()

    def add_command_listener(self, fn) -> None:
        self._listeners.append(fn)
        self._e.set_listener(self._notify)

    def _notify(self, cmd_tuple):
        state = state_from_dump(self._e.dump_state())
        cmd = command_from_tuple(cmd_tuple)
        for fn in self._listeners:
            fn(state, cmd)

    def describe_action(self, action: int) -> str:
        return repr(command_from_tuple(self._e.decode(int(action))))

    def step(self, action: int) -> None:
        self._mask = None
        try:
            self._e.step(int(action))
        except _core.IllegalActionError as e:
            raise IllegalAction(str(e)) from None

    def step_bot(self) -> None:
        self._mask = None
        try:
            self._e.step_bot()
        except _core.IllegalActionError as e:
            raise IllegalAction(str(e)) from None

    def bot_action_command(self, player_id: Optional[int] = None) -> str:
        return repr(command_from_tuple(self._e.bot_command(int(player_id) if player_id else 0)))

    # ---- observations -----------------------------------------------------------------------------
    def observe(self, player_id: int):
        if self.config.obs_format not in ("onehot", "compact"):
            raise ValueError(f"unknown observation format {self.config.obs_format!r}")
        return self._e.observe(int(player_id))

    def render(self, player_id: int) -> str:
        return self._e.render(int(player_id))
