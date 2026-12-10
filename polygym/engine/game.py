"""High-level game driver: validate, record, execute and drain one command at a time (spec 02 intro)."""
from typing import List, Optional, Sequence

from . import actions as A
from . import commands as C
from . import rules as R
from .enums import NATURE_PLAYER_ID, GameStateState, TribeType
from .legal import legal_commands
from .setup import create_game
from .state import GameSettings, GameState


class InvalidCommand(Exception):
    pass


class Game:
    def __init__(self, state: GameState, auto_end_nature_turn: bool = True):
        self.state = state
        self.auto_end_nature_turn = auto_end_nature_turn
        self.listeners = []        # callables(state, command) run after every command (tools, replays)

    @classmethod
    def new(cls, tribes: Sequence[TribeType], map_seed: int, seed: int = 0,
            settings: Optional[GameSettings] = None, **kw) -> "Game":
        return cls(create_game(tribes, map_seed, seed, settings), **kw)

    # ---- queries ----------------------------------------------------------------------------------
    @property
    def current_player(self):
        return self.state.current_player

    @property
    def is_over(self) -> bool:
        return self.state.state in (GameStateState.FinalTurn, GameStateState.Ended)

    @property
    def winner(self) -> Optional[int]:
        return getattr(self.state, "winner_id", None)

    def legal_commands(self) -> List[C.Command]:
        if self.is_over:
            return []
        return legal_commands(self.state)

    def clone(self) -> "Game":
        return Game(self.state.clone(), self.auto_end_nature_turn)

    # ---- transitions ------------------------------------------------------------------------------
    def step(self, cmd: C.Command):
        """ActionManager.ExecuteCommand: IsValid, record, Execute, drain the stack."""
        st = self.state
        ok, err = cmd.is_valid(st)
        if not ok:
            raise InvalidCommand(f"{cmd}: {err}")
        st.command_stack.append(cmd)
        st.current_command += 1
        A.push(st, A.RunDeferredAction(cmd.player_id))      # runs after the command's own actions
        cmd.execute(st)
        A.drain(st)
        self._notify(cmd)
        if self.auto_end_nature_turn:
            self._run_nature()

    def _notify(self, cmd):
        for fn in self.listeners:
            fn(self.state, cmd)

    def _run_nature(self):
        """Nature (Id 255, AutoPlay) takes a turn every round and normally ends it at once (spec 06 §4)."""
        st = self.state
        while not self.is_over and st.current_player.id == NATURE_PLAYER_ID:
            cmd = C.EndTurnCommand(NATURE_PLAYER_ID)
            st.command_stack.append(cmd)
            st.current_command += 1
            cmd.execute(st)
            A.drain(st)
            self._notify(cmd)
