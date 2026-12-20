"""PettingZoo AEC (turn-based multi-agent) environment for self-play.

    from polygym.envs import aec_env
    env = aec_env(tribes=("imperius", "bardur", "oumaji", "xinxi"))
    env.reset(seed=0)
    for agent in env.agent_iter():
        obs, reward, termination, truncation, info = env.last()
        action = None if termination or truncation else env.action_space(agent).sample(obs["action_mask"])
        env.step(action)

Agents are the seats with controller "agent"; `controllers=` can hand seats to the built-in bot
("bot:hard", ...), which the engine plays between agent turns. The selected agent is always the player
whose turn it is, so one agent acts several times in a row (one command per step) until it ends its turn.
Observations follow the PettingZoo masking convention {"observation": ..., "action_mask": int8}.
Rewards: change in each agent's score / 1000 every step, +1 / -1 at the end (winner / others), -1 on
elimination. Truncation at `max_turns`. Only the engine API is used (`backend=`).
"""
from typing import Optional, Sequence

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from ..engine.api import EngineConfig, IllegalAction, make_engine
from .gym_env import observation_space


class PolytopiaAECEnv(AECEnv):
    metadata = {"name": "polygym_v0", "render_modes": ["ansi"], "render_fps": 4, "is_parallelizable": False}

    def __init__(self, tribes: Sequence = ("imperius", "bardur"), n_players: Optional[int] = None,
                 map_width: int = 11, map_preset="lakes", game_mode="domination", controllers=None,
                 max_turns: int = 50, obs_format: str = "onehot", render_mode: Optional[str] = None,
                 backend: str = "auto"):
        super().__init__()
        self.engine = make_engine(EngineConfig(tribes=tribes, n_players=n_players, map_width=map_width,
                                               map_preset=map_preset, game_mode=game_mode, controllers=controllers,
                                               max_turns=max_turns, obs_format=obs_format), backend)
        self.render_mode = render_mode
        self.possible_agents = [f"player_{pid}" for pid in self.engine.agent_ids()]
        if not self.possible_agents:
            raise ValueError("at least one seat must be an agent")
        # agent name <-> player id, worked out once (they are looked up several times every step)
        self._pid_of = {f"player_{pid}": pid for pid in self.engine.player_ids}
        self._agent_of = {pid: name for name, pid in self._pid_of.items()}
        inner = observation_space(self.engine)
        self._obs_space = spaces.Dict({"observation": inner,
                                       "action_mask": spaces.Box(0, 1, shape=(self.engine.num_actions,), dtype=np.int8)})
        self._act_space = spaces.Discrete(self.engine.num_actions)

    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space

    @staticmethod
    def _pid(agent):
        return int(agent.split("_")[1])

    def _agent(self, pid):
        name = self._agent_of.get(pid)
        return name if name is not None else f"player_{pid}"

    def observe(self, agent):
        pid = self._pid_of.get(agent) or self._pid(agent)
        e = self.engine
        mask = np.zeros(e.num_actions, dtype=np.int8)
        if not e.is_terminal() and not e.is_truncated() and e.current_player() == pid:
            mask[e.get_legal_actions()] = 1                 # the legal ids: no pass over the whole bool mask
        return {"observation": e.observe(pid), "action_mask": mask}

    def reset(self, seed=None, options=None):
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2 ** 31 - 1))
        self.engine.reset(int(seed))
        self.agents = list(self.possible_agents)
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self._scores = {a: self.engine.score(self._pid_of[a]) for a in self.agents}
        self._settle()
        if self.agents and not self._deads_pending():
            self.agent_selection = self._agent(self.engine.current_player())

    def _deads_pending(self):
        return any(self.terminations[a] or self.truncations[a] for a in self.agents)

    def _settle(self):
        """Rewards, deaths, game end and truncation after the engine moved."""
        e, pid_of = self.engine, self._pid_of
        for a in self.agents:
            s = e.score(pid_of[a])
            self.rewards[a] = (s - self._scores[a]) / 1000.0
            self._scores[a] = s
        for a in self.agents:
            if not self.terminations[a] and not e.is_alive(pid_of[a]):
                self.terminations[a] = True
                self.rewards[a] -= 1.0
        if e.is_terminal():
            for a in self.agents:
                if not self.terminations[a]:
                    self.terminations[a] = True
                    self.rewards[a] += 1.0 if e.winner() == pid_of[a] else -1.0
        elif e.is_truncated():
            for a in self.agents:
                self.truncations[a] = True
        if self._deads_pending():
            self.agent_selection = next(a for a in self.agents if self.terminations[a] or self.truncations[a])

    def step(self, action):
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            if self.agents and not self._deads_pending():
                self.agent_selection = self._agent(self.engine.current_player())
            elif self.agents:
                self._deads_step_first()
            return
        self._cumulative_rewards[agent] = 0.0
        if action is None:
            raise IllegalAction(f"{agent} must act")
        self.engine.step(int(action))
        self._settle()
        self._accumulate_rewards()
        if not self._deads_pending():
            self.agent_selection = self._agent(self.engine.current_player())

    def render(self):
        if self.render_mode == "ansi":
            pid = self.engine.current_player()
            return self.engine.render(pid if pid in self.engine.player_ids else self.engine.player_ids[0])
        return None

    def close(self):
        pass


def env(**kwargs):
    return PolytopiaAECEnv(**kwargs)
