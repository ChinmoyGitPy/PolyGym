"""A map-shaped policy for MaskablePPO.

The default MlpPolicy ends in one fully connected layer with an output per action id (94,142 on an 11x11
map): about 35M weights, nearly all of them in that layer, and too slow to train on a CPU. This policy keeps
the board's shape instead. A small residual CNN reads the map; every per-tile block of the action space
(move, attack, unit actions, upgrade, train, build, destroy) is a 1x1 convolution over its features, and the
rest (research, diplomacy, city rewards, peace answers, end turn) comes from a pooled summary. Moves and
attacks score the unit's tile and offset, plus a learned value of the target tile. The logits are laid out
exactly as `polygym.engine.codec.ActionCodec`, so masking and the environment need no changes.

The policy is also sparse: only a hundred or so of the 94,142 ids are legal at any moment, so it computes
logits, sampling, log-probabilities and entropy over the legal ids only, never the full vector: an id's logit
is its tile's features times its head channel's weights, plus the target tile's value for moves and attacks.
Without a mask (an ablation) it scores every id, which is slow.

    from sb3_contrib import MaskablePPO
    from polygym.rl import MapPolicy, SparseMaskDictRolloutBuffer
    model = MaskablePPO(MapPolicy, env, rollout_buffer_class=SparseMaskDictRolloutBuffer)

About 0.2M weights with the defaults (32 channels).
"""
from typing import Any, Dict

import torch as th
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn
from torch.nn import functional as F

from polygym.engine.codec import ActionCodec

TILE_BLOCKS = ("move", "attack", "unit_action", "upgrade", "train", "build", "destroy")
GLOBAL_BLOCKS = ("research", "diplomacy", "city_reward", "peace_response", "end_turn")


def symlog(x):
    return th.sign(x) * th.log1p(th.abs(x))


class _ResBlock(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.g = nn.Linear(ch, ch)           # whole-board context, added to every tile

    def forward(self, x):
        h = F.relu(self.c1(F.relu(x)))
        h = h + self.g(x.mean(dim=(2, 3)))[:, :, None, None]
        return x + self.c2(F.relu(h))


class PolyNet(BaseFeaturesExtractor):
    """The network: observation -> tile features, global logits, target-tile values and value features
    (`trunk`); `MapPolicy` turns them into logits for the legal ids."""

    def __init__(self, observation_space: spaces.Dict, n_actions: int, channels: int = 32,
                 dilations=(1, 2, 4, 1), hidden: int = 256):
        map_shape = observation_space["map"].shape           # (H, W, C), indexed [y, x]
        n_global = observation_space["global"].shape[0]
        super().__init__(observation_space, features_dim=n_actions + hidden)
        h, w, c = map_shape
        if h != w:
            raise ValueError("MapPolicy needs a square map")
        codec = ActionCodec(w)
        if codec.n != n_actions:
            raise ValueError(f"action space has {n_actions} ids, the codec for width {w} has {codec.n}")
        self.width, self.n_actions, self.hidden = w, n_actions, hidden
        self.reach, self.span = codec.reach, codec.span
        self.tile_k = {b: codec.blocks[b][1] // codec.n_tiles for b in TILE_BLOCKS}
        self.global_k = {b: codec.blocks[b][1] for b in GLOBAL_BLOCKS}
        order = [b for b in codec.blocks]
        if order != list(TILE_BLOCKS) + list(GLOBAL_BLOCKS):
            raise ValueError(f"unexpected action block order {order}")

        self.stem = nn.Conv2d(c, channels, 1)
        self.g_in = nn.Linear(n_global, channels)
        self.blocks = nn.ModuleList(_ResBlock(channels, d) for d in dilations)
        self.tile_heads = nn.Conv2d(channels, sum(self.tile_k.values()), 1)
        self.dst_heads = nn.Conv2d(channels, 2, 1)           # value of a tile as a move / attack target
        pooled = 2 * channels + channels
        self.g_trunk = nn.Sequential(nn.Linear(pooled, hidden), nn.ReLU())
        self.g_heads = nn.Linear(hidden, sum(self.global_k.values()))
        self.v_trunk = nn.Sequential(nn.Linear(pooled, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        for head in (self.tile_heads, self.dst_heads, self.g_heads):   # start near uniform over legal actions
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def index_tables(self):
        """For every action id: its tile (N for none), its channel in `tile_heads` (Ktot for none), its slot in
        the global head (G for none) and the target-tile value added to it (2N for none)."""
        n, w, r, span = self.width * self.width, self.width, self.reach, self.span
        codec = ActionCodec(w)
        k_tot = sum(self.tile_k.values())
        g_tot = sum(self.global_k.values())
        tile = th.full((self.n_actions,), n, dtype=th.long)
        chan = th.full((self.n_actions,), k_tot, dtype=th.long)
        glob = th.full((self.n_actions,), g_tot, dtype=th.long)
        dst = th.full((self.n_actions,), 2 * n, dtype=th.long)
        ch0 = 0
        for name in TILE_BLOCKS:
            start, size = codec.blocks[name]
            k = self.tile_k[name]
            local = th.arange(size)
            t, kk = local // k, local % k
            tile[start:start + size] = t
            chan[start:start + size] = ch0 + kk
            if name in ("move", "attack"):
                x, y = t % w, t // w
                tx, ty = x + kk % span - r, y + kk // span - r
                on = (tx >= 0) & (tx < w) & (ty >= 0) & (ty < w)
                j = 0 if name == "move" else 1
                dst[start:start + size] = th.where(on, j * n + ty * w + tx, th.full_like(tx, 2 * n))
            ch0 += k
        g0 = 0
        for name in GLOBAL_BLOCKS:
            start, size = codec.blocks[name]
            glob[start:start + size] = g0 + th.arange(size)
            g0 += size
        return tile, chan, glob, dst

    def trunk(self, obs: Dict[str, th.Tensor]):
        """-> tile features (B, N + 1, C) with a zero row last, global logits (B, G + 1) with a zero last,
        target values (B, 2N + 1) with a zero last, value features (B, hidden)."""
        m = symlog(obs["map"]).permute(0, 3, 1, 2)            # (B, C, H, W)
        g = symlog(obs["global"])
        ge = F.relu(self.g_in(g))
        x = self.stem(m) + ge[:, :, None, None]
        for blk in self.blocks:
            x = blk(x)
        x = F.relu(x)
        pooled = th.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3)), ge], dim=1)
        b, c = x.shape[:2]
        feats = th.cat([x.flatten(2).transpose(1, 2), x.new_zeros(b, 1, c)], dim=1)
        glog = th.cat([self.g_heads(self.g_trunk(pooled)), x.new_zeros(b, 1)], dim=1)
        dst = th.cat([self.dst_heads(x).reshape(b, -1), x.new_zeros(b, 1)], dim=1)
        return feats, glog, dst, self.v_trunk(pooled)

    def forward(self, obs):                                    # unused by MapPolicy; kept for SB3's interface
        return self.trunk(obs)[3]


class _SparseCategorical:
    """A categorical distribution over each row's legal ids only. `idx` (B, L) holds the legal ids, padded;
    `valid` (B, L) marks the real ones."""

    def __init__(self, logits, idx, valid):
        self.idx, self.valid = idx, valid
        self.logits = logits.masked_fill(~valid, -1e9)
        self.logp = th.log_softmax(self.logits, dim=1)

    def sample(self, deterministic=False):
        if deterministic:
            pos = self.logits.argmax(dim=1)
        else:
            u = th.rand_like(self.logits).clamp_(1e-10, 1.0)
            pos = (self.logits - th.log(-th.log(u))).argmax(dim=1)          # Gumbel-max
        return self.idx.gather(1, pos[:, None])[:, 0], self.logp.gather(1, pos[:, None])[:, 0]

    def entropy(self):
        p = self.logp.exp() * self.valid
        return -(p * self.logp).sum(dim=1)


def _legal_index(masks, n_actions, device):
    """masks (B, n) bool/0-1 (numpy or tensor) or None -> idx (B, L) long, valid (B, L) bool."""
    if masks is None:
        return None, None
    if th.is_tensor(masks) and masks.dtype == th.long:        # padded legal ids from SparseMaskDictRolloutBuffer
        return masks.clamp(min=0), masks >= 0
    m = th.as_tensor(masks, device=device).reshape(-1, n_actions).bool()
    if m.all():                     # MaskablePPO with use_masking=False still passes all-ones masks
        return None, None
    rows, cols = m.nonzero(as_tuple=True)
    counts = m.sum(dim=1)
    width = max(int(counts.max().item()) if len(counts) else 1, 1)
    starts = th.cumsum(counts, 0) - counts
    pos = th.arange(len(rows), device=device) - starts[rows]
    idx = th.zeros(m.shape[0], width, dtype=th.long, device=device)
    valid = th.zeros(m.shape[0], width, dtype=th.bool, device=device)
    idx[rows, pos] = cols
    valid[rows, pos] = True
    return idx, valid


class MapPolicy(MaskableActorCriticPolicy):
    """MaskablePPO policy built on `PolyNet`, computing its distribution over legal actions only. Keyword
    arguments: channels (32), dilations ((1, 2, 4, 1)), hidden (256)."""

    def __init__(self, observation_space, action_space, lr_schedule, channels: int = 32,
                 dilations=(1, 2, 4, 1), hidden: int = 256, **kwargs: Any):
        kwargs.pop("features_extractor_class", None)
        kwargs.pop("ortho_init", None)
        fe_kwargs = dict(n_actions=int(action_space.n), channels=channels, dilations=tuple(dilations), hidden=hidden)
        kwargs["features_extractor_kwargs"] = fe_kwargs
        super().__init__(observation_space, action_space, lr_schedule, features_extractor_class=PolyNet,
                         ortho_init=False, **kwargs)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()
        fe = data.pop("features_extractor_kwargs")
        data.pop("features_extractor_class", None)
        data.update(channels=fe["channels"], dilations=fe["dilations"], hidden=fe["hidden"])
        return data

    def _build(self, lr_schedule) -> None:
        fe = self.features_extractor
        for name, t in zip(("_tile_idx", "_chan_idx", "_glob_idx", "_dst_idx"), fe.index_tables()):
            self.register_buffer(name, t, persistent=False)
        self.mlp_extractor = nn.Identity()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(fe.hidden, 1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    # ---- core -------------------------------------------------------------------------------------
    def _run(self, obs):
        obs = {k: v.float() for k, v in obs.items()}             # SB3 has already made them tensors
        feats, glog, dst, vf = self.features_extractor.trunk(obs)
        return (feats, glog, dst), self.value_net(vf)

    def _logits_at(self, heads, ids):
        """Logits of the action ids `ids` (B, L) or (B,): a dot product of the id's tile features with its
        head channel, plus its global logit and its target tile's value (each 0 where it has none)."""
        feats, glog, dst = heads
        squeeze = ids.dim() == 1
        if squeeze:
            ids = ids[:, None]
        conv = self.features_extractor.tile_heads
        w = th.cat([conv.weight.flatten(1), conv.weight.new_zeros(1, conv.weight.shape[1])])   # (Ktot + 1, C)
        bias = th.cat([conv.bias, conv.bias.new_zeros(1)])
        t, k = self._tile_idx[ids], self._chan_idx[ids]
        f = feats.gather(1, t[..., None].expand(-1, -1, feats.shape[2]))                         # (B, L, C)
        out = (f * w[k]).sum(-1) + bias[k] + glog.gather(1, self._glob_idx[ids]) + dst.gather(1, self._dst_idx[ids])
        return out[:, 0] if squeeze else out

    def _all_logits(self, heads):
        """Logits of every id, for training without a mask (an ablation)."""
        feats, glog, dst = heads
        conv = self.features_extractor.tile_heads
        w = th.cat([conv.weight.flatten(1), conv.weight.new_zeros(1, conv.weight.shape[1])])
        bias = th.cat([conv.bias, conv.bias.new_zeros(1)])
        cells = (feats @ w.T + bias).flatten(1)                                                  # (B, (N+1)(K+1))
        flat = self._tile_idx * w.shape[0] + self._chan_idx
        # index_select, not x[:, idx]: its backward is a fast index_add instead of a serial accumulating scatter
        return (cells.index_select(1, flat) + glog.index_select(1, self._glob_idx)
                + dst.index_select(1, self._dst_idx))

    def _dist(self, heads, masks):
        idx, valid = _legal_index(masks, self.action_space.n, heads[0].device)
        if idx is None:                                        # no mask (an ablation): every id is a candidate
            logits = self._all_logits(heads)
            idx = th.arange(self.action_space.n, device=logits.device).expand(logits.shape[0], -1)
            return _SparseCategorical(logits, idx, th.ones_like(idx, dtype=th.bool))
        return _SparseCategorical(self._logits_at(heads, idx), idx, valid)

    # ---- the interface MaskablePPO uses -----------------------------------------------------------
    def forward(self, obs, deterministic: bool = False, action_masks=None):
        heads, values = self._run(obs)
        actions, log_prob = self._dist(heads, action_masks).sample(deterministic)
        return actions, values, log_prob

    def evaluate_actions(self, obs, actions, action_masks=None):
        heads, values = self._run(obs)
        d = self._dist(heads, action_masks)
        actions = actions.long().reshape(-1)
        log_prob = self._logits_at(heads, actions) - th.logsumexp(d.logits, dim=1)
        return values, log_prob, d.entropy()

    def predict_values(self, obs):
        return self._run(obs)[1]

    def _predict(self, observation, deterministic: bool = False, action_masks=None):
        heads, _ = self._run(observation)
        return self._dist(heads, action_masks).sample(deterministic)[0]

    def get_distribution(self, obs, action_masks=None):
        raise NotImplementedError("MapPolicy has no full distribution object; use predict / evaluate_actions")
