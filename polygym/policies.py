"""Policies: anything that picks actions for a seat. A policy is any callable `policy(engine, player_id) -> int`
that only uses the engine API (polygym/engine/api.py), so it works with any backend. Optional `seed(int)` is
called at the start of every episode.

Built in:
- `RandomPolicy`, `PassivePolicy`: baselines.
- `ObservationPolicy(fn)`: adapts `fn(obs, mask) -> int` (what an RL agent sees) to a policy.
- `SB3Policy(model)`: a trained Stable-Baselines3 / sb3-contrib model (MaskablePPO, PPO, DQN, ...).
- `OpponentPool([...])`: picks one policy per episode (self-play against past snapshots).
- `load_policy(spec)`: turns a spec into a policy: "random", "passive", "sb3:path/to/model.zip",
  "llm[:<model>[:<effort>]]" (a Claude player, see polygym/llm), a model object with `.predict`, or a callable.

The game's own AI is not a policy object: give a seat "bot" / "bot:easy|normal|hard|crazy" and the engine
runs it internally (as a compiled backend would).
"""
import inspect
import random

import numpy as np


class RandomPolicy:
    """Uniform over legal actions other than end turn; ends the turn with probability `end_turn_prob`
    (or when nothing else is legal)."""

    def __init__(self, seed=None, end_turn_prob=0.1):
        self.rng = random.Random(seed)
        self.end_turn_prob = end_turn_prob

    def seed(self, seed):
        self.rng.seed(seed)

    def __call__(self, engine, player_id):
        # on a Python list (the ids are few, and NumPy calls on tiny arrays cost more than the work); the ids are
        # sorted and unique, so "the others" are the list without end turn, in order
        legal = engine.get_legal_actions().tolist()
        end = engine.end_turn_action
        can_end = end in legal
        n_others = len(legal) - 1 if can_end else len(legal)
        if n_others == 0 or (can_end and self.rng.random() < self.end_turn_prob):
            return int(end) if can_end else int(legal[0])
        k = self.rng.randrange(n_others)
        if can_end and k >= legal.index(end):
            k += 1                                        # skip end turn
        return int(legal[k])


class PassivePolicy:
    """Ends the turn whenever it can (answers pending triggers with the first option)."""

    def seed(self, seed):
        pass

    def __call__(self, engine, player_id):
        legal = engine.get_legal_actions().tolist()
        end = engine.end_turn_action
        return int(end) if end in legal else int(legal[0])


def _fallback(engine, mask):
    """End the turn if possible, else the first legal action."""
    end = engine.end_turn_action
    return int(end) if mask[end] else int(np.flatnonzero(mask)[0])


class ObservationPolicy:
    """Wraps `fn(obs: dict, mask: bool ndarray) -> int` so it can play a seat. `obs` is exactly what the
    Gymnasium env gives a learner at that seat (`engine.observe(player_id)`; add the mask under
    "action_mask" with `mask_in_obs=True`). An illegal choice is replaced by end turn (counted in
    `self.illegal`)."""

    def __init__(self, fn, mask_in_obs=False):
        self.fn = fn
        self.mask_in_obs = mask_in_obs
        self.illegal = 0

    def seed(self, seed):
        if hasattr(self.fn, "seed"):
            self.fn.seed(seed)

    def __call__(self, engine, player_id):
        mask = engine.action_mask()
        obs = engine.observe(player_id)
        if self.mask_in_obs:
            obs = dict(obs, action_mask=mask.astype(np.int8))
        a = int(self.fn(obs, mask))
        if not (0 <= a < mask.size and mask[a]):
            self.illegal += 1
            return _fallback(engine, mask)
        return a


class SB3Policy(ObservationPolicy):
    """A Stable-Baselines3 / sb3-contrib model as a policy. Uses the legality mask when the model's
    `predict` accepts `action_masks` (MaskablePPO); models trained with `mask_in_obs=True` get the mask in
    their observation automatically. The model must have been trained with the same map width, player
    count and `obs_format` as the game it plays."""

    def __init__(self, model, deterministic=True):
        self.model = model
        self.deterministic = deterministic
        space = getattr(model, "observation_space", None)
        mask_in_obs = hasattr(space, "spaces") and "action_mask" in space.spaces
        self.maskable = "action_masks" in inspect.signature(model.predict).parameters
        super().__init__(self._predict, mask_in_obs=mask_in_obs)

    def __call__(self, engine, player_id):
        if getattr(self, "_checked_engine", None) is not engine:
            self.check_compatible(engine)
            self._checked_engine = engine
        return super().__call__(engine, player_id)

    def check_compatible(self, engine):
        """Raise a clear error if the model was trained for another map width, player count or obs format."""
        space = getattr(self.model, "observation_space", None)
        if hasattr(space, "spaces"):
            for k, (shape, _) in engine.observation_shapes().items():
                if k not in space.spaces or tuple(space.spaces[k].shape) != tuple(shape):
                    want = tuple(space.spaces[k].shape) if k in space.spaces else "nothing"
                    raise ValueError(f"model expects observation {k!r} of shape {want} but this game gives "
                                     f"{tuple(shape)}: it was trained with a different map width, number of "
                                     "players or obs_format")
        n = getattr(getattr(self.model, "action_space", None), "n", None)
        if n is not None and int(n) != engine.num_actions:
            raise ValueError(f"model has {n} actions but this game has {engine.num_actions}: it was trained on "
                             "a different map width")

    def _predict(self, obs, mask):
        if self.maskable:
            a, _ = self.model.predict(obs, action_masks=mask, deterministic=self.deterministic)
        else:
            a, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(np.asarray(a).reshape(-1)[0])

    @classmethod
    def load(cls, path, deterministic=True, device="cpu"):
        """Load a saved model: tries sb3-contrib MaskablePPO first, then Stable-Baselines3 PPO."""
        errors = []
        try:
            from sb3_contrib import MaskablePPO
            return cls(MaskablePPO.load(path, device=device), deterministic)
        except Exception as ex:  # noqa: BLE001 - wrong class or sb3-contrib missing
            errors.append(ex)
        try:
            from stable_baselines3 import PPO
            return cls(PPO.load(path, device=device), deterministic)
        except Exception as ex:  # noqa: BLE001
            errors.append(ex)
        if all(isinstance(e, ImportError) for e in errors):
            raise ImportError("loading trained models needs Stable-Baselines3 / sb3-contrib: "
                              "pip install \"polygym[train]\"") from errors[0]
        raise ValueError(f"could not load {path!r} as MaskablePPO or PPO: {errors}")


class OpponentPool:
    """Plays a different member each episode (chosen when the env seeds it at reset), e.g. past snapshots of
    the agent being trained. `add` new members while training; with `latest_weight` the newest member is
    picked with that probability, otherwise members are drawn uniformly."""

    def __init__(self, policies=(), seed=None, latest_weight=None):
        self.policies = [load_policy(p) for p in policies]
        self.rng = random.Random(seed)
        self.latest_weight = latest_weight
        self.current = self.policies[0] if self.policies else None

    def add(self, policy):
        """Add a member; every pool made with `spawn` sees it too."""
        self.policies.append(load_policy(policy))

    def spawn(self, seed=None):
        """A pool sharing this pool's member list but choosing on its own: give each parallel env its own
        spawn, so one env's reset does not swap the opponent of another env mid-game."""
        other = OpponentPool(seed=seed, latest_weight=self.latest_weight)
        other.policies = self.policies
        other.current = self.current
        return other

    def seed(self, seed):
        self.rng.seed(seed)
        if not self.policies:
            raise ValueError("OpponentPool is empty")
        if self.latest_weight is not None and len(self.policies) > 1 and self.rng.random() < self.latest_weight:
            self.current = self.policies[-1]
        else:
            self.current = self.policies[self.rng.randrange(len(self.policies))]
        if hasattr(self.current, "seed"):
            self.current.seed(seed)

    def __call__(self, engine, player_id):
        return self.current(engine, player_id)


def _llm_policy(spec):
    """'llm' | 'llm:<model>' | 'llm:<model>:<effort>' -> a Claude player (polygym.llm)."""
    from .llm import DEFAULT_MODEL, AnthropicLLM, LLMPolicy
    parts = spec.split(":")
    model = parts[1] if len(parts) > 1 and parts[1] else DEFAULT_MODEL
    kwargs = {"effort": parts[2]} if len(parts) > 2 and parts[2] else {}
    return LLMPolicy(AnthropicLLM(model, **kwargs))


def load_policy(spec):
    """'random' | 'passive' | 'sb3:<path>' | 'llm[:<model>[:<effort>]]' | a model with .predict | a callable
    policy -> policy. Policies made from a string carry it as `.name`."""
    if spec is None or spec == "random":
        pol = RandomPolicy()
    elif spec == "passive":
        pol = PassivePolicy()
    elif isinstance(spec, str) and spec.startswith("sb3:"):
        pol = SB3Policy.load(spec[4:])
    elif isinstance(spec, str) and spec.endswith(".zip"):
        pol = SB3Policy.load(spec)
    elif isinstance(spec, str) and (spec == "llm" or spec.startswith("llm:")):
        pol = _llm_policy(spec)
    else:
        pol = None
    if pol is not None:
        pol.name = spec or "random"
        return pol
    if not callable(spec) and hasattr(spec, "predict"):
        return SB3Policy(spec)
    if callable(spec):
        return spec
    raise ValueError(f"unknown policy {spec!r} (use 'random', 'passive', 'bot[:difficulty]', 'sb3:<model.zip>', "
                     "'llm[:<model>]', a trained model or a callable)")


make_policy = load_policy
