"""The engine boundary: the only interface the RL wrappers (polygym/envs) use.

Everything crossing it is an int, a str, bytes or a NumPy array, so a compiled backend can replace `PyEngine`
without touching the envs, training scripts or tools. A backend must implement every public method and property
of `PyEngine` with the same signatures, array shapes and dtypes, and give identical results for the same config
and seed. `CppEngine` (polygym/engine/cpp_backend.py, the C++ engine in cpp/src built as polygym._core) is such
a backend; `make_engine(backend="auto")` picks it whenever it is built.

Determinism: `reset(seed)` fixes the whole game from that one integer. The game itself has two independent sources
(spec 09 §7): the map generator's System.Random(mapSeed) and the stateless RandomHash = xxHash(GameState.Seed)
behind ruins, scouts and bot noise. As the reference engine does, `System.Random(seed)` draws the game's hash seed, then
the candidate map seeds of the game's fairness loop (`setup.create_game_from_seed`), so a seed and tribes give that
engine's new game. The random tribe draw and any env-side policy seeds come from `derive_seed(seed, stream)`,
which is xxHash32 and therefore portable.
"""
import pickle
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from . import commands as C
from . import rules as R
from .codec import ActionCodec
from .enums import NATURE_PLAYER_ID, GameMode, GameStateState, MapPreset, TribeType, by_lower_name
from .game import Game, InvalidCommand
from .observation import observe, observation_shapes, render_ascii
from .primitives import XXHash
from .setup import PLAYER_DEFAULT_HANDICAP, create_game_from_seed, minimum_map_size
from .state import GameSettings

PLAYABLE_TRIBES = tuple(t for t in TribeType if t.value >= 2)
REGULAR_TRIBES = tuple(t for t in PLAYABLE_TRIBES
                       if t not in (TribeType.Aquarion, TribeType.Elyrion, TribeType.Polaris, TribeType.Cymanti))
HANDICAP_BY_DIFFICULTY = {"easy": 0, "normal": 1, "hard": 2, "crazy": 4, "frozen": -1}
MAX_BOT_COMMANDS_PER_ADVANCE = 50000
MAX_PLAYERS = len(PLAYABLE_TRIBES)                 # 16, one per tribe

# Seed streams for derive_seed (fixed numbers: part of the reproducibility contract). STREAM_MAP and STREAM_GAME are
# no longer drawn (the map and game seeds come from System.Random(seed), as the reference engine draws them) but stay
# reserved so the other streams keep their numbers.
STREAM_MAP, STREAM_GAME, STREAM_TRIBES, STREAM_POLICY = 1, 2, 3, 100


class IllegalAction(ValueError):
    pass


def derive_seed(seed: int, stream: int) -> int:
    """A non-negative 31-bit seed for `stream`, from xxHash32(seed)(stream)."""
    return XXHash(int(seed) & 0xFFFFFFFF).get_hash(int(stream)) & 0x7FFFFFFF


def _enum(cls, v):
    return v if isinstance(v, cls) else by_lower_name(cls, str(v))


def resolve_config(config: "EngineConfig"):
    """Validate a config -> (n_players, map width, controllers). Shared by every backend."""
    n = config.resolved_n_players()
    if not 2 <= n <= MAX_PLAYERS:
        raise ValueError(f"a game has 2 to {MAX_PLAYERS} players, not {n}")
    pool = {"random": PLAYABLE_TRIBES, "random_regular": REGULAR_TRIBES}.get(config.tribes) \
        if isinstance(config.tribes, str) else None
    if pool is not None and n > len(pool):
        raise ValueError(f"tribes={config.tribes!r} draws from {len(pool)} tribes, not enough for {n} players")
    width = max(config.map_width, minimum_map_size(n))
    ctrl = list(config.controllers) if config.controllers is not None else ["agent"] * n
    if len(ctrl) != n:
        raise ValueError("one controller per seat")
    for c in ctrl:
        if c != "agent" and not (c == "bot" or (c.startswith("bot:") and c[4:] in HANDICAP_BY_DIFFICULTY)):
            raise ValueError(f"unknown controller {c!r}")
    return n, width, ctrl


def controller_handicap(controller: str) -> int:
    """The handicap a seat plays with: the player default (1) for agents, as for a human player, and the
    difficulty's for bots ("bot" = normal): easy 0, normal 1, hard 2, crazy 4."""
    if controller == "agent":
        return PLAYER_DEFAULT_HANDICAP
    return HANDICAP_BY_DIFFICULTY[controller.split(":")[1] if ":" in controller else "normal"]


@dataclass
class EngineConfig:
    """Everything that defines a game except the seed.

    tribes: a tribe per seat (names or TribeType), or "random" / "random_regular" with `n_players`.
    controllers: per seat, "agent" (actions come through `step`) or "bot", "bot:easy|normal|hard|crazy"
        (the built-in AI, run inside the engine). Default: every seat is an agent.
    max_turns: the engine stops running bots once CurrentTurn reaches it (0 = no limit); envs truncate there.
    obs_format: "onehot" (map (H, W, C) float32 + global float32 vector) or "compact" (categorical planes).
    """
    tribes: Union[str, Sequence] = ("imperius", "bardur")
    n_players: Optional[int] = None
    map_width: int = 11
    map_preset: Union[str, MapPreset] = "lakes"
    game_mode: Union[str, GameMode] = "domination"
    controllers: Optional[Sequence[str]] = None
    max_turns: int = 0
    obs_format: str = "onehot"

    def resolved_n_players(self) -> int:
        if isinstance(self.tribes, str):
            if self.tribes not in ("random", "random_regular") or not self.n_players:
                raise ValueError("tribes must be a list, or 'random'/'random_regular' with n_players")
            return int(self.n_players)
        return len(self.tribes)


class PyEngine:
    """Reference (pure Python) backend."""

    backend = "python"

    def __init__(self, config: Optional[EngineConfig] = None):
        self.config = config or EngineConfig()
        self._n, self._width, self._controllers = resolve_config(self.config)
        self._codec = ActionCodec(self._width)
        self._game: Optional[Game] = None
        self._mask_cache = None
        self._listeners = []

    # ---- static description ----------------------------------------------------------------------
    @property
    def num_actions(self) -> int:
        return self._codec.n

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
        return self._codec.blocks["end_turn"][0]

    def controller(self, player_id: int) -> str:
        return self._controllers[player_id - 1]

    def agent_ids(self) -> List[int]:
        return [pid for pid in self.player_ids if self.controller(pid) == "agent"]

    def observation_shapes(self):
        """{name: (shape, dtype)} of `observe`'s arrays."""
        return observation_shapes(self.config.obs_format, self._width, self._n)

    def action_blocks(self):
        """{block name: (first action id, size)}: the layout documented in polygym/engine/codec.py."""
        return dict(self._codec.blocks)

    # ---- episode ----------------------------------------------------------------------------------
    def reset(self, seed: int) -> None:
        seed = int(seed)
        if isinstance(self.config.tribes, str):
            pool = list(PLAYABLE_TRIBES if self.config.tribes == "random" else REGULAR_TRIBES)
            h = XXHash(derive_seed(seed, STREAM_TRIBES))
            for i in range(len(pool) - 1):                 # Fisher-Yates with HashFunction.Range
                j = h.range_int(i, len(pool), i)
                pool[i], pool[j] = pool[j], pool[i]
            tribes = pool[:self._n]
        else:
            tribes = [_enum(TribeType, t) for t in self.config.tribes]
        handicaps = [controller_handicap(c) for c in self._controllers]
        settings = GameSettings(game_mode=_enum(GameMode, self.config.game_mode),
                                map_preset=_enum(MapPreset, self.config.map_preset), map_width=self._width)
        # the reference engine's seeding (reset.rs): the same seed and tribes give its game
        self._game = Game(create_game_from_seed(tribes, seed & 0xFFFFFFFF, settings))
        self._game.listeners = self._listeners
        for pid, c in zip(self.player_ids, self._controllers):
            p = self._game.state.player(pid)
            p.handicap = handicaps[pid - 1]
            p.auto_play = c != "agent"                     # GameStateUtils.AddAIOpponent / CreateAIOpponent
        self.tribes = [t.name.lower() for t in tribes]
        self.seed = seed
        self._mask_cache = None
        self._advance_bots()

    def policy_seed(self, player_id: int) -> int:
        """Seed for an env-side policy playing `player_id` this episode."""
        return derive_seed(self.seed, STREAM_POLICY + player_id)

    # ---- snapshots --------------------------------------------------------------------------------
    def get_state(self) -> bytes:
        """Opaque snapshot of the full game (restorable with `set_state` on the same backend)."""
        return pickle.dumps((self._game.state, self.tribes, self.seed), protocol=pickle.HIGHEST_PROTOCOL)

    def set_state(self, snapshot: bytes) -> None:
        state, self.tribes, self.seed = pickle.loads(snapshot)
        self._game = Game(state)
        self._game.listeners = self._listeners
        self._mask_cache = None

    def clone(self) -> "PyEngine":
        e = PyEngine(self.config)
        e.set_state(self.get_state())
        return e

    # ---- queries ----------------------------------------------------------------------------------
    @property
    def _state(self):
        if self._game is None:
            raise RuntimeError("call reset(seed) first")
        return self._game.state

    def current_player(self) -> int:
        return self._state.current_player.id

    def turn(self) -> int:
        return self._state.current_turn

    def is_terminal(self) -> bool:
        return self._state.state in (GameStateState.FinalTurn, GameStateState.Ended)

    def is_truncated(self) -> bool:
        return not self.is_terminal() and self.config.max_turns > 0 and self.turn() >= self.config.max_turns

    def winner(self) -> int:
        return int(getattr(self._state, "winner_id", 0) or 0)

    def is_alive(self, player_id: int) -> bool:
        return R.is_alive(self._state, self._state.player(player_id))

    def score(self, player_id: int) -> int:
        return int(self._state.player(player_id).score)

    def stars(self, player_id: int) -> int:
        return int(self._state.player(player_id).currency)

    def set_handicap(self, player_id: int, handicap: int) -> None:
        """Change a seat's handicap (bot strength and capital income) in the running game."""
        self._state.player(player_id).handicap = int(handicap)
        self._mask_cache = None

    # ---- actions ----------------------------------------------------------------------------------
    def action_mask(self) -> np.ndarray:
        """Bool mask over [0, num_actions) for the current player (all False when the game is over)."""
        if self._mask_cache is None:
            if self.is_terminal():
                self._mask_cache = (np.zeros(self.num_actions, dtype=bool), [])
            else:
                legal = self._codec.legal(self._state)
                self._mask_cache = (self._codec.mask(self._state, legal), legal)
        return self._mask_cache[0]

    def get_legal_actions(self) -> np.ndarray:
        return np.flatnonzero(self.action_mask()).astype(np.int64)

    def add_command_listener(self, fn) -> None:
        """Optional tooling hook (replays): `fn(state, command)` after every executed command, bot and
        Nature commands included. Survives `reset`. Not part of the array API a compiled backend must match;
        such a backend can expose a serialized-event stream instead."""
        self._listeners.append(fn)

    def describe_action(self, action: int) -> str:
        return repr(self._codec.decode(int(action), self._state))

    def step(self, action: int) -> None:
        """Play `action` for the current player, then let bot seats (and Nature) move until an agent seat is
        to act, the game ends, or `max_turns` is reached."""
        if self.is_terminal():
            raise IllegalAction("the game is over")
        action = int(action)
        mask = self.action_mask()
        if not (0 <= action < self.num_actions and mask[action]):
            raise IllegalAction(f"action {action} is not legal now")
        legal = dict(self._mask_cache[1])
        self._game.step(legal[action])
        self._mask_cache = None
        self._advance_bots()

    def step_bot(self) -> None:
        """Let the built-in bot play one command for the current seat (any controller), then let bot seats
        move as in `step`. Useful for bot-vs-bot games and demos."""
        from .bot import bot_command
        if self.is_terminal():
            raise IllegalAction("the game is over")
        st = self._state
        self._game.step(bot_command(st, st.current_player))
        self._mask_cache = None
        self._advance_bots()

    def bot_action_command(self, player_id: Optional[int] = None) -> str:
        """What the built-in bot would play now (for inspection; bots run inside `step`)."""
        from .bot import bot_command
        st = self._state
        return repr(bot_command(st, st.player(player_id) if player_id else st.current_player))

    def _advance_bots(self):
        from .bot import bot_command
        st = self._state
        n = 0
        while not self.is_terminal() and not self.is_truncated():
            pid = st.current_player.id
            if pid == NATURE_PLAYER_ID or self.controller(pid) == "agent":
                break
            self._game.step(bot_command(st, st.current_player))
            n += 1
            if n > MAX_BOT_COMMANDS_PER_ADVANCE:
                raise RuntimeError("bots did not end their turns")
        self._mask_cache = None

    # ---- observations -----------------------------------------------------------------------------
    def observe(self, player_id: int):
        return observe(self._state, player_id, self._n, self.config.obs_format)

    def render(self, player_id: int) -> str:
        return render_ascii(self._state, player_id)


def cpp_available() -> bool:
    """True when the compiled C++ engine (polygym._core) is importable."""
    try:
        from .cpp_backend import CppEngine  # noqa: F401
    except ImportError:
        return False
    return True


def make_engine(config: Optional[EngineConfig] = None, backend: str = "auto"):
    """Factory the envs use. backend: "auto" (C++ if it was built, else Python), "cpp" or "python".

    Both backends give identical results for the same config and seed (tests/test_cpp_parity.py)."""
    if backend == "auto":
        backend = "cpp" if cpp_available() else "python"
    if backend == "python":
        return PyEngine(config)
    if backend == "cpp":
        try:
            from .cpp_backend import CppEngine
        except ImportError as e:
            raise ImportError("the C++ engine is not built: reinstall polygym with a C++17 compiler, or run "
                              "`python setup.py build_ext --inplace` in a checkout") from e
        return CppEngine(config)
    raise ValueError(f"unknown engine backend {backend!r}")
