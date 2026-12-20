"""VecEngine: many C++ games stepped together on threads give exactly the games CppEngine gives."""
import numpy as np
import pytest

from polygym.engine.api import EngineConfig, IllegalAction, make_engine

vec = pytest.importorskip("polygym.engine.vec")
try:
    from polygym import _core  # noqa: F401
    HAVE_CPP = hasattr(_core, "VecEngine")
except ImportError:
    HAVE_CPP = False
pytestmark = pytest.mark.skipif(not HAVE_CPP, reason="needs the C++ engine")

CONFIGS = [EngineConfig(tribes=("imperius", "bardur"), map_width=11, game_mode="domination", max_turns=40),
           EngineConfig(tribes=("aquarion", "polaris", "cymanti"), map_width=14, map_preset="waterworld",
                        game_mode="might", max_turns=40)]


def pick(rng, legal, end_turn):
    if len(legal) == 0:
        return -1
    if end_turn in legal and rng.random() < 0.15:
        return end_turn
    return int(legal[rng.integers(len(legal))])


@pytest.mark.parametrize("cfg", CONFIGS)
@pytest.mark.parametrize("threads", [1, 4])
def test_a_vec_engine_plays_the_games_cpp_engine_plays(cfg, threads):
    n, steps = 6, 250
    v = vec.VecEngine(EngineConfig(**{**cfg.__dict__, "obs_format": "compact"}), n_games=n, threads=threads)
    singles = [make_engine(EngineConfig(**{**cfg.__dict__, "obs_format": "compact"}), backend="cpp") for _ in range(n)]
    seeds = [1000 + 37 * g for g in range(n)]
    v.reset(seeds)
    for e, s in zip(singles, seeds):
        e.reset(s)
    end_turn = singles[0].end_turn_action
    rng = np.random.default_rng(7)
    for _ in range(steps):
        offsets, flat = v.legal_actions()
        actions = np.full(n, -1, dtype=np.int64)
        for g, e in enumerate(singles):
            over = e.is_terminal() or e.is_truncated()
            assert v.status()[g] == (0 if not over else (1 if e.is_terminal() else 2))
            mine = flat[offsets[g]:offsets[g + 1]]
            if over:
                assert len(mine) == 0
                continue
            assert np.array_equal(mine, e.get_legal_actions())
            actions[g] = pick(rng, mine, end_turn)
        obs = v.observe()
        for g, e in enumerate(singles):
            if v.status()[g] == 0:
                o = e.observe(e.current_player())
                for k in ("tiles", "self", "techs", "opponents"):
                    assert np.array_equal(obs[k][g], o[k]), k
        v.step(actions)
        for g, e in enumerate(singles):
            if actions[g] >= 0:
                e.step(int(actions[g]))
        assert np.array_equal(v.current_players(), [e.current_player() for e in singles])
        assert np.array_equal(v.scores(), [[e.score(p) for p in e.player_ids] for e in singles])
    for g, e in enumerate(singles):
        assert v.get_state(g) == e._e.save()


def test_threads_do_not_change_the_games():
    cfg = CONFIGS[1]
    runs = []
    for threads in (1, 3, 8):
        v = vec.VecEngine(cfg, n_games=9, threads=threads)
        v.reset(range(9))
        rng = np.random.default_rng(3)
        end_turn = None
        for _ in range(200):
            offsets, flat = v.legal_actions()
            acts = np.array([pick(rng, flat[offsets[g]:offsets[g + 1]], -2) for g in range(9)], dtype=np.int64)
            v.step(acts)
        runs.append([v.get_state(g) for g in range(9)])
    assert runs[0] == runs[1] == runs[2]


def test_skips_resets_illegal_actions_and_snapshots():
    v = vec.VecEngine(CONFIGS[0], n_games=3, threads=2)
    v.reset([5, 6, 7])
    before = [v.get_state(g) for g in range(3)]
    offsets, flat = v.legal_actions()
    v.step([flat[offsets[0]], -1, -1])                 # only game 0 moves
    assert v.get_state(1) == before[1] and v.get_state(2) == before[2] and v.get_state(0) != before[0]
    v.reset([6], games=[0])                            # game 0 again from seed 6 equals game 1
    assert v.get_state(0) == v.get_state(1)
    with pytest.raises(IllegalAction, match="game 2"):
        v.step([-1, -1, v.num_actions + 5])
    snap = v.get_state(1)
    offsets, flat = v.legal_actions()
    v.step([-1, flat[offsets[1] + 1], -1])
    v.set_state(1, snap)
    o2, f2 = v.legal_actions()
    assert v.get_state(1) == snap and np.array_equal(f2[o2[1]:o2[2]], flat[offsets[1]:offsets[2]])
    masks = v.action_masks()
    assert masks.shape == (3, v.num_actions) and masks.sum() == len(f2)


def test_a_reset_names_each_game_once():
    v = vec.VecEngine(CONFIGS[0], n_games=3, threads=2)
    with pytest.raises(ValueError, match="named twice"):
        v.reset([1, 2], games=[1, 1])
    with pytest.raises(ValueError, match="no game 3"):
        v.reset([1], games=[3])
    with pytest.raises(ValueError, match="one seed per game"):
        v.reset([1, 2])
    v.reset([4, 5, 6])
    before = [v.get_state(g) for g in range(3)]
    v.reset([], games=[])                               # nothing to reset
    v.reset(np.array([], dtype=np.int64), games=np.array([], dtype=np.int64))
    assert [v.get_state(g) for g in range(3)] == before
    with pytest.raises(ValueError, match="one seed per game"):
        v.reset([1], games=[])


def test_a_finished_game_must_be_reset_before_it_moves():
    v = vec.VecEngine(EngineConfig(tribes=("imperius", "bardur"), map_width=11, max_turns=2), n_games=2, threads=2)
    v.reset([3, 4])
    for _ in range(100):
        offsets, flat = v.legal_actions()
        if (v.status() != 0).all():
            break
        acts = np.full(2, -1, dtype=np.int64)
        for g in range(2):
            if v.status()[g] == 0:
                acts[g] = flat[offsets[g + 1] - 1]          # the highest id: end_turn when nothing else is chosen
        v.step(acts)
    assert (v.status() == 2).all()                     # cut off at max_turns
    offsets, flat = v.legal_actions()
    assert len(flat) == 0
    with pytest.raises(IllegalAction, match="game 1"):
        v.step([-1, 0])
    v.reset([9], games=[1])
    assert v.status()[1] == 0 and v.status()[0] == 2


def test_bot_seats_play_inside_the_batch_as_in_single_games():
    cfg = EngineConfig(tribes=("oumaji", "hoodrick", "polaris"), map_width=14, controllers=("agent", "bot:hard", "bot"),
                       max_turns=25, obs_format="compact")
    n = 6
    v = vec.VecEngine(cfg, n_games=n, threads=4)
    singles = [make_engine(cfg, backend="cpp") for _ in range(n)]
    v.reset(range(50, 50 + n))
    for g, e in enumerate(singles):
        e.reset(50 + g)
    rng = np.random.default_rng(11)
    for _ in range(150):
        offsets, flat = v.legal_actions()
        acts = np.array([pick(rng, flat[offsets[g]:offsets[g + 1]], singles[0].end_turn_action) for g in range(n)],
                        dtype=np.int64)
        v.step(acts)
        for g, e in enumerate(singles):
            if acts[g] >= 0:
                e.step(int(acts[g]))
    assert [v.get_state(g) for g in range(n)] == [e._e.save() for e in singles]
    assert (v.turns() > 3).all()
