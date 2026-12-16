"""A MaskablePPO rollout buffer that stores each step's legal action ids instead of its mask.

sb3-contrib keeps every mask as float32, one value per action id: 376 KB per step on an 11x11 map (94,142
ids), 1.5 GB for a 4,096-step rollout, and the policy then has to find the legal ids again in every minibatch.
Only a hundred or so ids are legal at a time, so this buffer keeps just those and hands minibatches to the
policy as a padded tensor of ids (-1 = padding), which `MapPolicy` understands. Use it with `MapPolicy` only.
"""
import numpy as np
import torch as th
from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer, MaskableDictRolloutBufferSamples


class SparseMaskDictRolloutBuffer(MaskableDictRolloutBuffer):
    def reset(self) -> None:
        self.mask_dims = int(self.action_space.n)
        self.action_masks = None                       # never allocate the float masks sb3-contrib would
        super(MaskableDictRolloutBuffer, self).reset()
        self.legal = [[None] * self.n_envs for _ in range(self.buffer_size)]
        self._flat_legal = None

    def add(self, *args, action_masks=None, **kwargs) -> None:
        if action_masks is None:
            raise ValueError("SparseMaskDictRolloutBuffer needs action masks")
        m = np.asarray(action_masks).reshape(self.n_envs, -1)
        for e in range(self.n_envs):
            self.legal[self.pos][e] = np.flatnonzero(m[e]).astype(np.int64)
        # skip MaskableDictRolloutBuffer.add (it writes float masks); go straight to DictRolloutBuffer.add
        super(MaskableDictRolloutBuffer, self).add(*args, **kwargs)

    def get(self, batch_size=None):
        if self._flat_legal is None:                   # same order as swap_and_flatten: env-major
            self._flat_legal = [self.legal[s][e] for e in range(self.n_envs) for s in range(self.buffer_size)]
        # the parent swaps and flattens every array named in its list; give it a placeholder for the masks
        self.action_masks = np.zeros((self.buffer_size, self.n_envs, 1), dtype=np.uint8)
        yield from super().get(batch_size)

    def _get_samples(self, batch_inds, env=None) -> MaskableDictRolloutBufferSamples:
        rows = [self._flat_legal[i] for i in batch_inds]
        width = max(max(len(r) for r in rows), 1)
        ids = np.full((len(rows), width), -1, dtype=np.int64)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = r
        return MaskableDictRolloutBufferSamples(
            observations={key: self.to_torch(obs[batch_inds]) for (key, obs) in self.observations.items()},
            actions=self.to_torch(self.actions[batch_inds]),
            old_values=self.to_torch(self.values[batch_inds].flatten()),
            old_log_prob=self.to_torch(self.log_probs[batch_inds].flatten()),
            advantages=self.to_torch(self.advantages[batch_inds].flatten()),
            returns=self.to_torch(self.returns[batch_inds].flatten()),
            action_masks=th.as_tensor(ids, device=self.device),
        )
