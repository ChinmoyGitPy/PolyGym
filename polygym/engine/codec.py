"""Fixed-size discrete action space for a map of width W (square, W x W tiles).

Every engine command maps to exactly one integer, and `mask(state)` marks the integers whose command is
legal for the current player (built from `legal.legal_commands`, so it carries the game's own `IsValid`).

Layout, in order (N = W * W tiles, D = (2R + 1)^2 target offsets with R = MAX_REACH):

| block          | size                     | meaning                                                   |
|----------------|--------------------------|-----------------------------------------------------------|
| move           | N * D                    | unit on tile i moves to tile i + offset                   |
| attack         | N * D                    | unit on tile i attacks tile i + offset                    |
| unit_action    | N * len(UNIT_ACTIONS)    | capture, ruins, recover, heal, promote, disband, hide, ability |
| upgrade        | N * len(UnitType)        | upgrade the unit on tile i to a unit type                 |
| train          | N * len(UnitType)        | train a unit type in the city on tile i                   |
| build          | N * len(ImprovementType) | build an improvement on tile i                            |
| destroy        | N                        | destroy the improvement on tile i                         |
| research       | len(TechType)            | research a tech                                           |
| diplomacy      | MAX_PLAYER_ID * 4        | peace treaty / break peace / embassy / destroy embassy    |
| city_reward    | len(CITY_REWARDS)        | answer a pending city level-up                            |
| peace_response | 2                        | accept / reject a pending peace request                   |
| end_turn       | 1                        |                                                           |
"""
from typing import Dict, List, Tuple

import numpy as np

from . import commands as C
from . import rules as R
from .enums import CityReward, ImprovementType, TechType, TileEffect, UnitType
from .legal import legal_commands

MAX_REACH = 8        # tiles: 4 movement (3 + Swift/Bubble) on roads (cost 5) is the farthest a move can go
MAX_PLAYER_ID = 16
UNIT_ACTIONS = (C.CaptureCommand, C.ExamineRuinsCommand, C.RecoverCommand, C.HealOthersCommand,
                C.PromoteCommand, C.DisbandCommand, C.HideCommand, C.DisembarkCommand, C.FreezeAreaCommand,
                C.BreakIceCommand, C.ExplodeCommand, C.BoostCommand, C.SwarmCommand, C.DecomposeCommand,
                "clear_algae", "clear_flood")
DIPLOMACY = (C.PeaceTreatyCommand, C.BreakPeaceCommand, C.EstablishEmbassyCommand, C.DestroyEmbassyCommand)
CITY_REWARDS = (CityReward.Workshop, CityReward.Explorer, CityReward.CityWall, CityReward.Resources,
                CityReward.PopulationGrowth, CityReward.BorderGrowth, CityReward.Park, CityReward.SuperUnit)

UNITS = list(UnitType)
IMPROVEMENTS = list(ImprovementType)
TECHS = list(TechType)
_UNIT_IDX = {u: i for i, u in enumerate(UNITS)}
_IMP_IDX = {t: i for i, t in enumerate(IMPROVEMENTS)}
_TECH_IDX = {t: i for i, t in enumerate(TECHS)}
_REWARD_IDX = {r: i for i, r in enumerate(CITY_REWARDS)}


class ActionCodec:
    def __init__(self, width: int, reach: int = MAX_REACH):
        self.width = width
        self.reach = reach
        self.n_tiles = width * width
        self.span = 2 * reach + 1
        self.n_offsets = self.span * self.span
        sizes = [
            ("move", self.n_tiles * self.n_offsets),
            ("attack", self.n_tiles * self.n_offsets),
            ("unit_action", self.n_tiles * len(UNIT_ACTIONS)),
            ("upgrade", self.n_tiles * len(UNITS)),
            ("train", self.n_tiles * len(UNITS)),
            ("build", self.n_tiles * len(IMPROVEMENTS)),
            ("destroy", self.n_tiles),
            ("research", len(TECHS)),
            ("diplomacy", MAX_PLAYER_ID * len(DIPLOMACY)),
            ("city_reward", len(CITY_REWARDS)),
            ("peace_response", 2),
            ("end_turn", 1),
        ]
        self.blocks: Dict[str, Tuple[int, int]] = {}
        start = 0
        for name, size in sizes:
            self.blocks[name] = (start, size)
            start += size
        self.n = start

    # ---- helpers ----------------------------------------------------------------------------------
    def _tile(self, xy) -> int:
        return xy[1] * self.width + xy[0]

    def _xy(self, i: int):
        return (i % self.width, i // self.width)

    def _offset(self, frm, to) -> int:
        dx, dy = to[0] - frm[0], to[1] - frm[1]
        if abs(dx) > self.reach or abs(dy) > self.reach:
            raise ValueError(f"target {to} is beyond reach {self.reach} of {frm}")
        return (dy + self.reach) * self.span + (dx + self.reach)

    def _target(self, frm, off: int):
        dx, dy = off % self.span - self.reach, off // self.span - self.reach
        return (frm[0] + dx, frm[1] + dy)

    def _at(self, block, index) -> int:
        start, size = self.blocks[block]
        if not 0 <= index < size:
            raise ValueError(f"index {index} out of range for block {block}")
        return start + index

    def block_of(self, action: int) -> Tuple[str, int]:
        for name, (start, size) in self.blocks.items():
            if start <= action < start + size:
                return name, action - start
        raise ValueError(f"action {action} out of range 0..{self.n - 1}")

    # ---- command -> int ---------------------------------------------------------------------------
    def encode(self, cmd: C.Command) -> int:
        t = type(cmd)
        if t is C.MoveCommand:
            return self._at("move", self._tile(cmd.frm) * self.n_offsets + self._offset(cmd.frm, cmd.to))
        if t is C.AttackCommand:
            return self._at("attack", self._tile(cmd.origin) * self.n_offsets + self._offset(cmd.origin, cmd.target))
        if t is C.ClearTileEffectCommand:
            slot = "clear_algae" if cmd.effect == TileEffect.Algae else "clear_flood"
            return self._at("unit_action", self._tile(cmd.coords) * len(UNIT_ACTIONS) + UNIT_ACTIONS.index(slot))
        if t in UNIT_ACTIONS:
            return self._at("unit_action", self._tile(cmd.coords) * len(UNIT_ACTIONS) + UNIT_ACTIONS.index(t))
        if t is C.UpgradeCommand:
            return self._at("upgrade", self._tile(cmd.coords) * len(UNITS) + _UNIT_IDX[cmd.unit_type])
        if t is C.TrainCommand:
            return self._at("train", self._tile(cmd.coords) * len(UNITS) + _UNIT_IDX[cmd.unit_type])
        if t is C.BuildCommand:
            return self._at("build", self._tile(cmd.coords) * len(IMPROVEMENTS) + _IMP_IDX[cmd.improvement])
        if t is C.DestroyCommand:
            return self._at("destroy", self._tile(cmd.coords))
        if t is C.ResearchCommand:
            return self._at("research", _TECH_IDX[cmd.tech])
        if t in DIPLOMACY:
            return self._at("diplomacy", (cmd.opponent_id - 1) * len(DIPLOMACY) + DIPLOMACY.index(t))
        if t is C.CityRewardCommand:
            return self._at("city_reward", _REWARD_IDX[cmd.reward])
        if t is C.PeaceRequestResponseCommand:
            return self._at("peace_response", 0 if cmd.accepted else 1)
        if t is C.EndTurnCommand:
            return self._at("end_turn", 0)
        raise ValueError(f"no encoding for {cmd!r}")

    # ---- int -> command ---------------------------------------------------------------------------
    def decode(self, action: int, state) -> C.Command:
        """Build the command for `action` as the current player. Fields the integer does not carry (unit ids,
        the trigger's city or opponent) are read from the state. The result may still be illegal: check
        `is_valid` or the mask."""
        pid = state.current_player.id
        block, i = self.block_of(int(action))
        if block in ("move", "attack"):
            frm = self._xy(i // self.n_offsets)
            to = self._target(frm, i % self.n_offsets)
            u = state.tile(frm).unit if state.tile(frm) is not None else None
            uid = u.id if u is not None else -1
            return C.MoveCommand(pid, uid, frm, to) if block == "move" else C.AttackCommand(pid, uid, frm, to)
        if block == "unit_action":
            xy = self._xy(i // len(UNIT_ACTIONS))
            cls = UNIT_ACTIONS[i % len(UNIT_ACTIONS)]
            if cls is C.CaptureCommand:
                u = state.tile(xy).unit
                return C.CaptureCommand(pid, u.id if u is not None else -1, xy)
            if cls == "clear_algae":
                return C.ClearTileEffectCommand(pid, xy, TileEffect.Algae)
            if cls == "clear_flood":
                return C.ClearTileEffectCommand(pid, xy, TileEffect.Flooded)
            return cls(pid, xy)
        if block == "upgrade":
            return C.UpgradeCommand(pid, UNITS[i % len(UNITS)], self._xy(i // len(UNITS)))
        if block == "train":
            return C.TrainCommand(pid, UNITS[i % len(UNITS)], self._xy(i // len(UNITS)))
        if block == "build":
            return C.BuildCommand(pid, IMPROVEMENTS[i % len(IMPROVEMENTS)], self._xy(i // len(IMPROVEMENTS)))
        if block == "destroy":
            return C.DestroyCommand(pid, self._xy(i))
        if block == "research":
            return C.ResearchCommand(pid, TECHS[i])
        if block == "diplomacy":
            opp = i // len(DIPLOMACY) + 1
            o = state.player(opp)
            cap = R.current_capital(state, o) if o is not None else None
            return DIPLOMACY[i % len(DIPLOMACY)](pid, opp, cap)
        if block == "city_reward":
            trig = C.pending_trigger(state, pid)
            return C.CityRewardCommand(pid, CITY_REWARDS[i], trig.coordinates if trig else None)
        if block == "peace_response":
            trig = C.pending_trigger(state, pid)
            return C.PeaceRequestResponseCommand(pid, trig.opponent_id if trig else 0, i == 0)
        return C.EndTurnCommand(pid)

    # ---- mask -------------------------------------------------------------------------------------
    def legal(self, state) -> List[Tuple[int, C.Command]]:
        return [(self.encode(c), c) for c in legal_commands(state)]

    def mask(self, state, legal=None) -> np.ndarray:
        m = np.zeros(self.n, dtype=bool)
        for a, _ in (legal if legal is not None else self.legal(state)):
            m[a] = True
        return m
