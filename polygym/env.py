"""Gymnasium environment: one learning seat, scripted opponents in the other seats.

    import gymnasium as gym
    import polygym.env                      # registers "PolyGym-v0"
    env = gym.make("PolyGym-v0", tribes=("imperius", "bardur"), map_width=11)
    obs, info = env.reset(seed=0)
    action = env.unwrapped.sample_legal_action()        # or a policy using info["action_mask"]
    obs, reward, terminated, truncated, info = env.step(action)

One `step` is one command (move one unit, train, research, end turn, ...), not one game turn. After the
learner's command, opponents act until it is the learner's turn again or the game ends.

Action space: `Discrete(codec.n)` with a legality mask (`info["action_mask"]`, `env.action_masks()` for
sb3-contrib's MaskablePPO). Observation: see polygym.observation.

Rewards (`reward_mode`):
- "score" (default): change in the learner's score / 1000 per step, plus +1 / -1 when the game ends with the
  learner winning / losing (or the learner is eliminated).
- "win": only the terminal +1 / -1.
"""
from typing import Callable, Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import rules as R
from .codec import ActionCodec
from .commands import EndTurnCommand
from .enums import GameMode, MapPreset, TribeType, by_lower_name
from .game import Game
from .observation import OPPONENT_FEATURES, SELF_FEATURES, TECHS, TILE_PLANES, observe, render_ascii
from .policies import RandomPolicy
from .setup import minimum_map_size
from .state import GameSettings

PLAYABLE_TRIBES = tuple(t for t in TribeType if t.value >= 2)
REGULAR_TRIBES = tuple(t for t in PLAYABLE_TRIBES
                       if t not in (TribeType.Aquarion, TribeType.Elyrion, TribeType.Polaris, TribeType.Cymanti))
MAX_OPPONENT_ACTIONS = 20000


def _tribe(t):
    return t if isinstance(t, TribeType) else by_lower_name(TribeType, str(t))


def _enum(cls, v):
    return v if isinstance(v, cls) else by_lower_name(cls, str(v))


def observation_space(width, n_players):
    big = np.iinfo(np.int32).max
    return spaces.Dict({
        "tiles": spaces.Box(-32768, 32767, shape=(len(TILE_PLANES), width, width), dtype=np.int16),
        "self": spaces.Box(-big, big, shape=(len(SELF_FEATURES),), dtype=np.int32),
        "techs": spaces.MultiBinary(len(TECHS)),
        "opponents": spaces.Box(-big, big, shape=(max(1, n_players - 1), len(OPPONENT_FEATURES)), dtype=np.int32),
    })


class PolytopiaEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, tribes: Sequence = ("imperius", "bardur"), n_players: Optional[int] = None,
                 map_width: int = 11, map_preset="lakes", game_mode="domination", learner_seat: int = 0,
                 opponents=None, reward_mode: str = "score", max_turns: int = 50,
                 invalid_action: str = "raise", render_mode: Optional[str] = None):
        """
        tribes: tribe per seat, or "random" / "random_regular" to draw `n_players` distinct tribes per reset.
        opponents: one policy for every other seat, a list (one per other seat), or None (RandomPolicy).
        invalid_action: "raise" (ValueError), "end_turn" (play EndTurn instead, or the first legal
            command while a trigger is pending), or "penalty" (reward -0.1, state unchanged).
        """
        if isinstance(tribes, str):
            assert tribes in ("random", "random_regular") and n_players, "random tribes need n_players"
            self.tribe_pool = PLAYABLE_TRIBES if tribes == "random" else REGULAR_TRIBES
            self.fixed_tribes = None
        else:
            self.fixed_tribes = [_tribe(t) for t in tribes]
            n_players = len(self.fixed_tribes)
        assert n_players and n_players >= 2, "at least two players"
        assert 0 <= learner_seat < n_players
        assert reward_mode in ("score", "win") and invalid_action in ("raise", "end_turn", "penalty")
        self.n_players = n_players
        self.width = max(map_width, minimum_map_size(n_players))
        self.map_preset = _enum(MapPreset, map_preset)
        self.game_mode = _enum(GameMode, game_mode)
        self.learner_seat = learner_seat
        self.learner_id = learner_seat + 1
        if opponents is None:
            self.opponents = [RandomPolicy() for _ in range(n_players - 1)]
        elif callable(opponents):
            self.opponents = [opponents] * (n_players - 1)
        else:
            self.opponents = list(opponents)
            assert len(self.opponents) == n_players - 1
        self.reward_mode = reward_mode
        self.max_turns = max_turns
        self.invalid_action = invalid_action
        self.render_mode = render_mode
        self.codec = ActionCodec(self.width)
        self.action_space = spaces.Discrete(self.codec.n)
        self.observation_space = observation_space(self.width, n_players)
        self.game: Optional[Game] = None
        self._legal = []
        self._mask = None

    # ---- helpers ----------------------------------------------------------------------------------
    def _policy_for(self, player_id):
        seat = player_id - 1
        return self.opponents[seat if seat < self.learner_seat else seat - 1]

    def _refresh_legal(self):
        if self.game.is_over or self.game.current_player.id != self.learner_id:
            self._legal, self._mask = [], np.zeros(self.codec.n, dtype=bool)
        else:
            self._legal = self.codec.legal(self.game.state)
            self._mask = self.codec.mask(self.game.state, self._legal)

    def _obs(self):
        return observe(self.game.state, self.learner_id, self.n_players - 1)

    def _info(self):
        st = self.game.state
        return {"action_mask": self._mask, "turn": st.current_turn, "score": st.player(self.learner_id).score,
                "winner": self.game.winner, "legal_commands": [c for _, c in self._legal]}

    def _learner_dead(self):
        return not R.is_alive(self.game.state, self.game.state.player(self.learner_id))

    def _done(self):
        return self.game.is_over or self._learner_dead()

    def _run_opponents(self):
        n = 0
        while not self._done() and self.game.current_player.id != self.learner_id \
                and self.game.state.current_turn < self.max_turns:
            pid = self.game.current_player.id
            self.game.step(self._policy_for(pid)(self.game, pid))
            n += 1
            if n > MAX_OPPONENT_ACTIONS:
                raise RuntimeError("opponents did not end their turn")

    # ---- gymnasium API ----------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        if self.fixed_tribes is not None:
            tribes = list(self.fixed_tribes)
        else:
            idx = rng.choice(len(self.tribe_pool), size=self.n_players, replace=False)
            tribes = [self.tribe_pool[i] for i in idx]
        map_seed = int(options.get("map_seed", rng.integers(0, 2 ** 31 - 1)))
        game_seed = int(options.get("game_seed", rng.integers(0, 2 ** 31 - 1)))
        for p in self.opponents:
            if hasattr(p, "seed"):
                p.seed(int(rng.integers(0, 2 ** 31 - 1)))
        settings = GameSettings(game_mode=self.game_mode, map_preset=self.map_preset, map_width=self.width)
        self.game = Game.new(tribes, map_seed=map_seed, seed=game_seed, settings=settings)
        self.tribes = tribes
        self.map_seed, self.game_seed = map_seed, game_seed
        self._run_opponents()
        self._prev_score = self.game.state.player(self.learner_id).score
        self._refresh_legal()
        return self._obs(), self._info()

    def action_masks(self) -> np.ndarray:
        """For sb3-contrib MaskablePPO."""
        return self._mask

    def sample_legal_action(self) -> int:
        return int(self.np_random.choice(np.flatnonzero(self._mask)))

    def step(self, action):
        assert self.game is not None, "call reset() first"
        if self._done():
            raise RuntimeError("episode is over; call reset()")
        action = int(action)
        reward = 0.0
        if 0 <= action < self.codec.n and self._mask[action]:
            cmd = self.codec.decode(action, self.game.state)
        elif self.invalid_action == "raise":
            raise ValueError(f"illegal action {action} ({self.codec.block_of(action)[0] if 0 <= action < self.codec.n else 'out of range'})")
        elif self.invalid_action == "end_turn":
            cmds = [c for _, c in self._legal]
            cmd = next((c for c in cmds if isinstance(c, EndTurnCommand)), cmds[0])
        else:
            return self._obs(), -0.1, False, False, self._info()
        self.game.step(cmd)
        self._run_opponents()

        st = self.game.state
        score = st.player(self.learner_id).score
        if self.reward_mode == "score":
            reward += (score - self._prev_score) / 1000.0
        self._prev_score = score
        terminated = self._done()
        if terminated:
            won = self.game.winner == self.learner_id and not self._learner_dead()
            reward += 1.0 if won else -1.0
        truncated = not terminated and st.current_turn >= self.max_turns
        self._refresh_legal()
        return self._obs(), reward, terminated, truncated, self._info()

    def render(self):
        if self.render_mode == "ansi" and self.game is not None:
            return render_ascii(self.game.state, self.learner_id)
        return None


gym.register(id="PolyGym-v0", entry_point="polygym.env:PolytopiaEnv")
