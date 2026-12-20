"""Gymnasium environment: one learning seat; the other seats are the built-in bot or env-side policies.

    import gymnasium as gym
    import polygym.envs                       # registers "PolyGym-v0"
    env = gym.make("PolyGym-v0", tribes=("imperius", "bardur"), opponents="bot:hard")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.unwrapped.sample_legal_action())

One `step` is one command (move one unit, train, research, end turn, ...), not a whole turn. After the
learner's command the other seats play until it is the learner's turn again or the episode ends.

Spaces
- action: `Discrete(n)` with a legality mask in `info["action_mask"]` and `env.action_masks()` (sb3-contrib
  MaskablePPO); set `mask_in_obs=True` to also put it in the observation under "action_mask".
  `env.legal_actions()` gives the legal action ids alone (sorted), without a pass over the mask.
- observation (`obs_format="onehot"`, default): {"map": float32 (H, W, C), "global": float32 (G,)}; see
  polygym/engine/observation.py for the channel and feature names (`env.unwrapped.map_channels`,
  `env.unwrapped.global_features`). `obs_format="compact"` gives categorical int planes instead.

Rewards (`reward_mode`): "score" = change in the learner's score / 1000 per step, plus +1 / -1 when the game
ends with the learner winning / losing (or being eliminated); "win" = only the terminal +1 / -1.

The env only uses the engine API (polygym/engine/api.py); `backend=` selects the implementation.
"""
from typing import Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..engine.api import EngineConfig, IllegalAction, make_engine
from ..engine.observation import global_feature_names, map_channel_names
from ..policies import make_policy


OBS_BOUND = 1e7      # loose finite bound for float features (scores, stars, counts, 0/1 flags)


def observation_space(engine, mask_in_obs=False):
    d = {}
    for name, (shape, dtype) in engine.observation_shapes().items():
        if np.issubdtype(dtype, np.floating):
            d[name] = spaces.Box(-OBS_BOUND, OBS_BOUND, shape=shape, dtype=dtype)
        else:
            info = np.iinfo(dtype)
            d[name] = spaces.Box(info.min, info.max, shape=shape, dtype=dtype)
    if mask_in_obs:
        d["action_mask"] = spaces.Box(0, 1, shape=(engine.num_actions,), dtype=np.int8)
    return spaces.Dict(d)


def split_opponents(opponents, n_players, learner_seat):
    """-> (engine controllers per seat, env-side policies keyed by seat index)."""
    others = [s for s in range(n_players) if s != learner_seat]
    if isinstance(opponents, (list, tuple)):
        specs = list(opponents)
        if len(specs) != len(others):
            raise ValueError("one opponent spec per other seat")
    else:
        specs = [opponents] * len(others)
    controllers = ["agent"] * n_players
    policies = {}
    for seat, spec in zip(others, specs):
        if isinstance(spec, str) and spec.split(":")[0] == "bot":
            controllers[seat] = spec
        else:
            policies[seat] = make_policy(spec)
    return controllers, policies


class PolytopiaEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, tribes: Sequence = ("imperius", "bardur"), n_players: Optional[int] = None,
                 map_width: int = 11, map_preset="lakes", game_mode="domination", learner_seat: int = 0,
                 opponents="random", reward_mode: str = "score", max_turns: int = 50,
                 invalid_action: str = "raise", obs_format: str = "onehot", mask_in_obs: bool = False,
                 render_mode: Optional[str] = None, backend: str = "auto"):
        """
        tribes: tribe per seat, or "random" / "random_regular" (with n_players) for a fresh draw each reset.
        opponents: for every other seat (or a list, one per other seat): "bot", "bot:easy|normal|hard|crazy"
            (the game's AI, run by the engine), "random", "passive", "sb3:<model.zip>", a trained model object,
            an `OpponentPool`, or a callable `policy(engine, pid) -> int` (see polygym/policies.py).
        invalid_action: "raise", "end_turn" (play end turn, or the first legal action while a choice is
            pending) or "penalty" (reward -0.1, state unchanged).
        """
        if reward_mode not in ("score", "win") or invalid_action not in ("raise", "end_turn", "penalty"):
            raise ValueError("bad reward_mode or invalid_action")
        n = len(tribes) if not isinstance(tribes, str) else int(n_players or 0)
        if not 0 <= learner_seat < max(n, 1):
            raise ValueError("learner_seat out of range")
        controllers, self.policies = split_opponents(opponents, n, learner_seat)
        self.engine = make_engine(EngineConfig(tribes=tribes, n_players=n_players, map_width=map_width,
                                               map_preset=map_preset, game_mode=game_mode,
                                               controllers=controllers, max_turns=max_turns,
                                               obs_format=obs_format), backend)
        self.learner_id = learner_seat + 1
        self.reward_mode = reward_mode
        self.invalid_action = invalid_action
        self.mask_in_obs = mask_in_obs
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(self.engine.num_actions)
        self.observation_space = observation_space(self.engine, mask_in_obs)
        self.map_channels = map_channel_names(self.engine.n_players)
        self.global_features = global_feature_names(self.engine.n_players)
        self._mask = np.zeros(self.engine.num_actions, dtype=bool)
        self._legal = np.zeros(0, dtype=np.int64)     # the learner's legal action ids (sorted), as in _mask
        self._started = False

    # ---- helpers ----------------------------------------------------------------------------------
    def _done(self):
        e = self.engine
        return e.is_terminal() or not e.is_alive(self.learner_id)

    def _run_others(self):
        e, learner, policies = self.engine, self.learner_id, self.policies
        while True:   # the checks of _done(), then truncation, then whose turn it is, in that order
            if e.is_terminal() or not e.is_alive(learner) or e.is_truncated():
                return
            pid = e.current_player()
            if pid == learner:
                return
            e.step(policies[pid - 1](e, pid))

    def _refresh(self, done=None):
        """The learner's legal actions now (none while the episode is over or another seat is to move). The mask
        is the env's own array, built from the legal ids (no copy of the engine's). `done`: _done(), if known."""
        e = self.engine
        if (self._done() if done is None else done) or e.current_player() != self.learner_id:
            self._legal = np.zeros(0, dtype=np.int64)
            self._mask = np.zeros(e.num_actions, dtype=bool)
        else:
            self._legal = e.get_legal_actions()
            self._mask = np.zeros(e.num_actions, dtype=bool)
            self._mask[self._legal] = True

    def _obs(self):
        o = self.engine.observe(self.learner_id)
        if self.mask_in_obs:
            o["action_mask"] = self._mask.view(np.int8).copy()   # the 0/1 bytes of the bool mask
        return o

    def _info(self):
        e = self.engine
        return {"action_mask": self._mask.copy(), "turn": e.turn(), "score": e.score(self.learner_id),
                "winner": e.winner(), "episode_seed": e.seed, "tribes": list(e.tribes)}

    # ---- gymnasium API ----------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        episode_seed = int(options.get("episode_seed", self.np_random.integers(0, 2 ** 31 - 1)))
        self.engine.reset(episode_seed)
        for seat, pol in self.policies.items():
            if hasattr(pol, "seed"):
                pol.seed(self.engine.policy_seed(seat + 1))
        self._run_others()
        self._prev_score = self.engine.score(self.learner_id)
        self._refresh()
        self._started = True
        return self._obs(), self._info()

    def action_masks(self) -> np.ndarray:
        return self._mask

    def legal_actions(self) -> np.ndarray:
        """The learner's legal action ids, sorted (the True entries of `action_masks()`): far cheaper than
        scanning the mask when an agent does not need it whole."""
        return self._legal.copy()

    def sample_legal_action(self) -> int:
        return int(self.np_random.choice(self._legal))

    def describe_action(self, action: int) -> str:
        return self.engine.describe_action(action)

    def step(self, action):
        if not self._started:
            raise RuntimeError("call reset() first")
        if self._done() or self.engine.is_truncated():
            raise RuntimeError("episode is over; call reset()")
        action = int(action)
        if not (0 <= action < self._mask.size and self._mask[action]):
            if self.invalid_action == "raise":
                raise IllegalAction(f"illegal action {action}: choose from info['action_mask'] / env.action_masks(), "
                                    "or create the env with invalid_action='end_turn' or 'penalty'")
            if self.invalid_action == "penalty":
                return self._obs(), -0.1, False, False, self._info()
            end = self.engine.end_turn_action
            action = end if self._mask[end] else int(self._legal[0])
        self.engine.step(action)
        self._run_others()
        e = self.engine
        score = e.score(self.learner_id)
        reward = (score - self._prev_score) / 1000.0 if self.reward_mode == "score" else 0.0
        self._prev_score = score
        terminated = self._done()
        if terminated:
            won = e.winner() == self.learner_id and e.is_alive(self.learner_id)
            reward += 1.0 if won else -1.0
        truncated = not terminated and e.is_truncated()
        self._refresh(done=terminated)
        return self._obs(), reward, terminated, truncated, self._info()

    def render(self):
        if self.render_mode == "ansi" and self._started:
            return self.engine.render(self.learner_id)
        return None
