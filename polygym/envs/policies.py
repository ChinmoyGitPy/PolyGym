"""Kept for compatibility: the policies live in polygym/policies.py (no Gymnasium dependency)."""
from ..policies import *  # noqa: F401,F403
from ..policies import (ObservationPolicy, OpponentPool, PassivePolicy, RandomPolicy, SB3Policy,  # noqa: F401
                        load_policy, make_policy)
