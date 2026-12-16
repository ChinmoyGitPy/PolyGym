"""Reinforcement-learning helpers for PolyGym (need the `train` extra: pip install "polygym[train]").

- `MapPolicy`: a map-shaped MaskablePPO policy, fast enough to train on a CPU.
- `SparseMaskDictRolloutBuffer`: stores each rollout step's legal action ids instead of its mask.
"""
from .buffers import SparseMaskDictRolloutBuffer
from .policy import MapPolicy, PolyNet

__all__ = ["MapPolicy", "PolyNet", "SparseMaskDictRolloutBuffer"]
