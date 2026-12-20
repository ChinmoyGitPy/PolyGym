"""Many games of one configuration stepped together in C++ on several threads.

`VecEngine` is the batched counterpart of `CppEngine`: one call steps every game, the games run in parallel on a
thread pool with the GIL released, and each game's next legal actions (and, on request, its observation) are worked
out in the same parallel pass. Games are independent and identical to `CppEngine` games: the same config, seed and
actions give the same game.

    from polygym.engine.api import EngineConfig
    from polygym.engine.vec import VecEngine

    v = VecEngine(EngineConfig(map_width=11), n_games=256, threads=6)
    v.reset(range(256))
    offsets, legal = v.legal_actions()          # game g's legal action ids: legal[offsets[g]:offsets[g + 1]]
    v.step(actions)                             # one action id per game, -1 to leave a game as it is
    obs = v.observe()                           # compact observations, one row per game (the player to move)
    done = v.status() != 0                      # 0 playing, 1 over, 2 cut off at max_turns
    v.reset(new_seeds, games=np.flatnonzero(done))
"""
import os
from typing import Iterable, Optional

import numpy as np

from .api import EngineConfig, _enum, controller_handicap, resolve_config
from .enums import GameMode, MapPreset, TribeType

try:
    from .. import _core
except ImportError:                       # pragma: no cover - the extension is optional
    _core = None


class VecEngine:
    """`n_games` games of `config`, stepped together on `threads` threads (default: every CPU)."""

    def __init__(self, config: Optional[EngineConfig] = None, n_games: int = 64, threads: Optional[int] = None):
        if _core is None or not hasattr(_core, "VecEngine"):
            raise RuntimeError("VecEngine needs the C++ engine (polygym._core); build it with `pip install -e .`")
        self.config = config or EngineConfig()
        if self.config.obs_format != "compact":
            # one format for the whole batch; the batched encoder writes the compact one
            self.config = EngineConfig(**{**self.config.__dict__, "obs_format": "compact"})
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
            obs_format=1,
        )
        self._v = _core.VecEngine(spec, int(n_games), int(threads or os.cpu_count() or 1))

    # ---- description -----------------------------------------------------------------------------
    @property
    def n_games(self) -> int:
        return self._v.n

    @property
    def threads(self) -> int:
        return self._v.threads

    @property
    def num_actions(self) -> int:
        return self._v.num_actions

    @property
    def n_players(self) -> int:
        return self._n

    @property
    def map_width(self) -> int:
        return self._width

    # ---- running ---------------------------------------------------------------------------------
    def reset(self, seeds: Iterable[int], games: Optional[Iterable[int]] = None) -> None:
        """Start new games: every game with `seeds` (one each), or `games[k]` with `seeds[k]` (an empty `games`
        resets nothing)."""
        seeds = [int(s) & 0xFFFFFFFF for s in seeds]
        if games is None:
            self._v.reset(seeds, [])
            return
        games = [int(g) for g in games]
        if len(games) != len(seeds):
            raise ValueError("one seed per game to reset")
        if games:
            self._v.reset(seeds, games)

    def step(self, actions) -> None:
        """Apply one action id per game (-1 leaves a game as it is). Raises IllegalAction for an illegal one."""
        from .api import IllegalAction
        try:
            self._v.step(np.asarray(actions, dtype=np.int64))
        except _core.IllegalActionError as e:
            raise IllegalAction(str(e)) from None

    def legal_actions(self):
        """(offsets, actions): game g's legal action ids, sorted, are actions[offsets[g]:offsets[g + 1]]."""
        return self._v.legal_actions()

    def action_masks(self) -> np.ndarray:
        """[n_games, num_actions] bool legality masks (large on big maps: prefer legal_actions)."""
        offsets, flat = self._v.legal_actions()
        mask = np.zeros((self.n_games, self.num_actions), dtype=bool)
        rows = np.repeat(np.arange(self.n_games), np.diff(offsets))
        mask[rows, flat] = True
        return mask

    def observe(self) -> dict:
        """The compact observation of each game's player to move: arrays with a leading game axis."""
        return self._v.observe()

    def status(self) -> np.ndarray:
        """Per game: 0 playing, 1 over, 2 cut off at max_turns."""
        return self._v.status()

    def current_players(self) -> np.ndarray:
        return self._v.current_players()

    def turns(self) -> np.ndarray:
        return self._v.turns()

    def winners(self) -> np.ndarray:
        return self._v.winners()

    def scores(self) -> np.ndarray:
        """[n_games, n_players] scores, players in seat order."""
        return self._v.scores()

    def get_state(self, game: int) -> bytes:
        return self._v.save(int(game))

    def set_state(self, game: int, snapshot: bytes) -> None:
        self._v.load(int(game), snapshot)
