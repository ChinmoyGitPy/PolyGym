"""MapPolicy: its sparse logits match the action codec, rollout and update agree, and it trains, saves and loads."""
import numpy as np
import pytest

th = pytest.importorskip("torch")
pytest.importorskip("sb3_contrib")
from sb3_contrib import MaskablePPO  # noqa: E402

from polygym.engine.codec import ActionCodec  # noqa: E402
from polygym.envs.gym_env import PolytopiaEnv  # noqa: E402
from polygym.rl import MapPolicy, SparseMaskDictRolloutBuffer  # noqa: E402
from polygym.rl.policy import GLOBAL_BLOCKS, TILE_BLOCKS  # noqa: E402

W = 11


@pytest.fixture(scope="module")
def env():
    return PolytopiaEnv(tribes=("imperius", "bardur"), map_width=W, opponents="random", max_turns=5)


@pytest.fixture(scope="module")
def model(env):
    return MaskablePPO(MapPolicy, env, n_steps=32, batch_size=16, n_epochs=1, device="cpu", seed=0,
                       rollout_buffer_class=SparseMaskDictRolloutBuffer)


def _steps(env, n, seed=0):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    out = []
    for _ in range(n):
        m = env.action_masks()
        out.append((obs, m))
        obs, _, term, trunc, _ = env.step(int(rng.choice(np.flatnonzero(m))))
        if term or trunc:
            obs, _ = env.reset()
    return out


def test_sparse_logits_match_a_dense_reference(env, model):
    pol, fe, codec = model.policy, model.policy.features_extractor, ActionCodec(W)
    obs, _ = _steps(env, 1)[0]
    o = {k: th.as_tensor(v)[None] for k, v in obs.items()}
    n = W * W
    with th.no_grad():
        heads, _ = pol._run(o)
        feats, glog, dst = heads
        x = feats[:, :-1].transpose(1, 2).reshape(1, -1, W, W)
        tiles = fe.tile_heads(x)[0]
        ref = np.zeros(codec.n, dtype=np.float32)
        k0 = 0
        for name in TILE_BLOCKS:
            start, _ = codec.blocks[name]
            k = fe.tile_k[name]
            for t in range(n):
                for kk in range(k):
                    v = float(tiles[k0 + kk, t // W, t % W])
                    if name in ("move", "attack"):
                        tx, ty = t % W + kk % codec.span - codec.reach, t // W + kk // codec.span - codec.reach
                        if 0 <= tx < W and 0 <= ty < W:
                            v += float(dst[0, (0 if name == "move" else n) + ty * W + tx])
                    ref[start + t * k + kk] = v
            k0 += k
        g0 = 0
        for name in GLOBAL_BLOCKS:
            start, size = codec.blocks[name]
            ref[start:start + size] = glog[0, g0:g0 + size].numpy()
            g0 += size
        sparse = pol._logits_at(heads, th.arange(codec.n)[None])[0].numpy()
        dense = pol._all_logits(heads)[0].numpy()
    np.testing.assert_allclose(sparse, ref, atol=1e-5)
    np.testing.assert_allclose(dense, ref, atol=1e-5)


def test_rollout_and_update_agree(env, model):
    pol = model.policy
    data = _steps(env, 24, seed=3)
    obs = {k: th.as_tensor(np.stack([d[0][k] for d in data])) for k in data[0][0]}
    masks = np.stack([d[1] for d in data])
    ids = np.full((len(masks), int(masks.sum(1).max())), -1)
    for i, m in enumerate(masks):
        nz = np.flatnonzero(m)
        ids[i, :len(nz)] = nz
    with th.no_grad():
        actions, values, logp = pol(obs, action_masks=masks)
        v_ids, logp_ids, ent = pol.evaluate_actions(obs, actions, action_masks=th.as_tensor(ids))
        v_mask, logp_mask, _ = pol.evaluate_actions(obs, actions, action_masks=th.as_tensor(masks))
    assert all(masks[i, int(a)] for i, a in enumerate(actions))
    assert th.allclose(logp, logp_ids, atol=1e-5) and th.allclose(logp, logp_mask, atol=1e-5)
    assert th.allclose(values, v_ids)
    assert (ent <= th.as_tensor(np.log(masks.sum(1))) + 1e-4).all()


def test_learns_saves_and_loads(env, model, tmp_path):
    model.learn(64)
    path = tmp_path / "m.zip"
    model.save(path)
    loaded = MaskablePPO.load(path, device="cpu")
    for obs, mask in _steps(env, 5, seed=7):
        a, _ = model.predict(obs, action_masks=mask, deterministic=True)
        b, _ = loaded.predict(obs, action_masks=mask, deterministic=True)
        assert int(a) == int(b) and mask[int(a)]
