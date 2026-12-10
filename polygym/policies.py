"""Simple scripted opponents. A policy is any callable `policy(game, player_id) -> Command`.

These are stand-ins until the built-in bot (spec 08) is ported.
"""
import random

from .commands import EndTurnCommand


class RandomPolicy:
    """Uniform over legal non-end-turn commands; ends the turn with probability `end_turn_prob` (or when
    nothing else is legal). Seeded for reproducibility."""

    def __init__(self, seed=None, end_turn_prob=0.1):
        self.rng = random.Random(seed)
        self.end_turn_prob = end_turn_prob

    def seed(self, seed):
        self.rng.seed(seed)

    def __call__(self, game, player_id):
        cmds = game.legal_commands()
        others = [c for c in cmds if not isinstance(c, EndTurnCommand)]
        ends = [c for c in cmds if isinstance(c, EndTurnCommand)]
        if not others or (ends and self.rng.random() < self.end_turn_prob):
            return ends[0] if ends else self.rng.choice(cmds)
        return self.rng.choice(others)


class PassivePolicy:
    """Answers pending triggers with the first option, otherwise ends the turn."""

    def seed(self, seed):
        pass

    def __call__(self, game, player_id):
        cmds = game.legal_commands()
        for c in cmds:
            if isinstance(c, EndTurnCommand):
                return c
        return cmds[0]
