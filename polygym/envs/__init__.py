"""RL wrappers. Importing this package registers the Gymnasium id "PolyGym-v0"."""
import gymnasium as gym

from .gym_env import PolytopiaEnv
from ..policies import (ObservationPolicy, OpponentPool, PassivePolicy, RandomPolicy, SB3Policy,
                        load_policy)

ENV_ID = "PolyGym-v0"
if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point="polygym.envs.gym_env:PolytopiaEnv")


def aec_env(**kwargs):
    """PettingZoo AEC env (requires pettingzoo)."""
    from .aec import PolytopiaAECEnv
    return PolytopiaAECEnv(**kwargs)


__all__ = ["PolytopiaEnv", "RandomPolicy", "PassivePolicy", "ObservationPolicy", "SB3Policy", "OpponentPool",
           "load_policy", "aec_env", "ENV_ID"]
