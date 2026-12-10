"""PettingZoo AEC (turn-based multi-agent) environment for self-play: every seat is an agent.

    from polygym.pz_env import env as make_env
    e = make_env(tribes=("imperius", "bardur"))
    e.reset(seed=0)
    for agent in e.agent_iter():
        obs, reward, termination, truncation, info = e.last()
        action = None if termination or truncation else e.action_space(agent).sample(obs["action_mask"])
        e.step(action)

The selected agent is always the player whose turn it is, so the same agent acts many times in a row (one
command per step) until it ends its turn. Observations follow the PettingZoo masking convention:
{"observation": <polygym.observation dict>, "action_mask": int8 array}.
Rewards: change in each player's score / 1000 every step, +1 / -1 at the end (winner / others), -1 on
elimination. Truncation at `max_turns`.
"""
from typing import Optional, Sequence

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from . import rules as R
from .codec import ActionCodec
from .enums import GameMode, MapPreset, NATURE_PLAYER_ID
from .env import _enum, _tribe, observation_space
from .game import Game
from .observation import observe, render_ascii
from .setup import minimum_map_size
from .state import GameSettings


class PolytopiaAECEnv(AECEnv):
    metadata = {"name": "polygym_v0", "render_modes": ["ansi"], "is_parallelizable": False}

    def __init__(self, tribes: Sequence = ("imperius", "bardur"), map_width: int = 11, map_preset="lakes",
                 game_mode="domination", max_turns: int = 50, render_mode: Optional[str] = None):
        super().__init__()
        self.tribe_list = [_tribe(t) for t in tribes]
        self.n_players = len(self.tribe_list)
        self.width = max(map_width, minimum_map_size(self.n_players))
        self.map_preset = _enum(MapPreset, map_preset)
        self.game_mode = _enum(GameMode, game_mode)
        self.max_turns = max_turns
        self.render_mode = render_mode
        self.codec = ActionCodec(self.width)
        self.possible_agents = [f"player_{i + 1}" for i in range(self.n_players)]
        obs_space = observation_space(self.width, self.n_players)
        self._obs_space = spaces.Dict({"observation": obs_space, "action_mask": spaces.MultiBinary(self.codec.n)})
        self._act_space = spaces.Discrete(self.codec.n)
        self.game = None

    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space

    @staticmethod
    def _pid(agent):
        return int(agent.split("_")[1])

    def _agent(self, pid):
        return f"player_{pid}"

    def observe(self, agent):
        pid = self._pid(agent)
        mask = np.zeros(self.codec.n, dtype=np.int8)
        if self.game is not None and not self.game.is_over and self.game.current_player.id == pid:
            mask[self.codec.mask(self.game.state)] = 1
        return {"observation": observe(self.game.state, pid, self.n_players - 1), "action_mask": mask}

    def reset(self, seed=None, options=None):
        rng = np.random.default_rng(seed)
        options = options or {}
        map_seed = int(options.get("map_seed", rng.integers(0, 2 ** 31 - 1)))
        game_seed = int(options.get("game_seed", rng.integers(0, 2 ** 31 - 1)))
        settings = GameSettings(game_mode=self.game_mode, map_preset=self.map_preset, map_width=self.width)
        self.game = Game.new(self.tribe_list, map_seed=map_seed, seed=game_seed, settings=settings)
        self.agents = list(self.possible_agents)
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self._scores = {a: self.game.state.player(self._pid(a)).score for a in self.agents}
        self.agent_selection = self._agent(self.game.current_player.id)

    def step(self, action):
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            if self.agents and not self._deads_pending():
                self.agent_selection = self._agent(self.game.current_player.id)
            return
        self._cumulative_rewards[agent] = 0.0
        legal = dict(self.codec.legal(self.game.state))
        if action is None or int(action) not in legal:
            raise ValueError(f"illegal action {action} for {agent}")
        self.game.step(legal[int(action)])

        st = self.game.state
        for a in self.agents:
            score = st.player(self._pid(a)).score
            self.rewards[a] = (score - self._scores[a]) / 1000.0
            self._scores[a] = score
        for a in self.agents:
            if not self.terminations[a] and not R.is_alive(st, st.player(self._pid(a))):
                self.terminations[a] = True
                self.rewards[a] -= 1.0
        if self.game.is_over:
            for a in self.agents:
                if not self.terminations[a]:
                    self.terminations[a] = True
                    self.rewards[a] += 1.0 if self.game.winner == self._pid(a) else -1.0
        elif st.current_turn >= self.max_turns:
            for a in self.agents:
                self.truncations[a] = True
        self._accumulate_rewards()
        if self._deads_pending():
            self._deads_step_first()
        else:
            self.agent_selection = self._agent(self.game.current_player.id)

    def _deads_pending(self):
        return any(self.terminations[a] or self.truncations[a] for a in self.agents)

    def render(self):
        if self.render_mode == "ansi" and self.game is not None:
            return render_ascii(self.game.state, self.game.current_player.id
                                if self.game.current_player.id != NATURE_PLAYER_ID else 1)
        return None

    def close(self):
        pass


def env(**kwargs):
    return PolytopiaAECEnv(**kwargs)
