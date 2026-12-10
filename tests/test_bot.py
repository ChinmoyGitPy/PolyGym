"""Built-in bot (spec 08), each test citing the section and binary address it checks."""
import random

import pytest

from polygym import Game, GameSettings
from polygym.engine import bot as B
from polygym.engine.commands import CaptureCommand, EndTurnCommand, ResearchCommand, StayCommand
from polygym.engine.dotnet_sort import float_compare, introsort, sort_list_desc_by
from polygym.engine.enums import CityReward, GameMode, ImprovementType, MapPreset, TechType, TribeType, UnitType
from polygym.engine.state import ImprovementState
from tests.builder import add_city, add_unit, blank_state
from tests.test_playthrough import invariants


def test_price_factor():
    """Spec 08 §1.2 AI.getPriceFactor 0x0274eb04: 1 / max(1, price / max(1, stars) * 0.1 * price)."""
    st = blank_state()
    p = st.player(1)
    p.currency = 10
    assert B.price_factor(5, p) == 1.0
    p.currency = 5
    assert B.price_factor(20, p) == pytest.approx(1 / 8.0)
    p.currency = 0
    assert B.price_factor(10, p) == pytest.approx(0.1)


def test_stupidity_and_noise():
    """Spec 08 §1.1 GetStupidity 0x027b8518 / StupidFactor 0x02748360: AutoPlay ? max(0, 2 - handicap) : 0;
    noise = (RandomHash.Value(CurrentCommand * 1000, c1, c2) - 0.5) * stupidity * 50."""
    st = blank_state()
    p = st.player(1)
    p.auto_play, p.handicap = False, 0
    assert B.stupidity(p) == 0 and B.stupid_factor(st, p, 3, 4) == 0.0
    p.auto_play = True
    for h, s in ((0, 2), (1, 1), (2, 0), (4, 0)):
        p.handicap = h
        assert B.stupidity(p) == s
    p.handicap = 0
    v = B.stupid_factor(st, p, 3, 4)
    expect = (float(st.random_hash.value(0, 3, 4)) - 0.5) * 2 * 50
    assert v == pytest.approx(expect, abs=1e-4) and -50 <= v < 50
    st.current_command = 7
    assert B.stupid_factor(st, p, 3, 4) != v                  # changes with every command (review fix)


def test_aggression_is_minus_thousand_times_opinion():
    """Spec 08 §1.2 GetAggression 0x027e785c: (int)(opinion * -1000) with truncation."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    p = st.player(1)
    mgr = B.update_opinions(st, p)
    mgr.opinions[2] = B.OpinionState(total=0.0015)
    assert B.get_aggression(st, p, 2) == -1
    mgr.opinions[2] = B.OpinionState(total=-2.5)
    assert B.get_aggression(st, p, 2) == 2500


def test_bot_likes_human_players_by_difficulty():
    """Spec 08 §7.2 item 6: Like += 2 * (2 - handicap) towards a non-AutoPlay opponent."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    bot, human = st.player(1), st.player(2)
    bot.auto_play, bot.handicap = True, 0
    human.auto_play = False
    bot.relation(2).first_meet = 0
    mgr = B.update_opinions(st, bot)
    assert mgr.opinions[2].get("Like") == 4.0


def test_city_reward_choice():
    """Spec 08 §6 ChooseCityReward 0x0274fa60: BorderGrowth, else SuperUnit, else rewards[hash >> 31]."""
    st = blank_state()
    t = add_city(st, 1, (2, 2), capital=True)
    assert B.choose_city_reward(st, t, [CityReward.PopulationGrowth, CityReward.BorderGrowth]) == CityReward.BorderGrowth
    assert B.choose_city_reward(st, t, [CityReward.Park, CityReward.SuperUnit]) == CityReward.SuperUnit
    h = st.random_hash.get_hash(2, 2, st.current_command)
    pair = [CityReward.Workshop, CityReward.Explorer]
    assert B.choose_city_reward(st, t, pair) == pair[h >> 31]


def test_peace_acceptance_threshold():
    """Spec 08 §5.5 ShouldAcceptPeace 0x0274fe38: opinion > LoveLimit (2.0)."""
    st = blank_state()
    p = st.player(1)
    mgr = B.update_opinions(st, p)
    mgr.opinions[2] = B.OpinionState(total=2.0)
    assert not B.should_accept_peace(st, p, 2)
    mgr.opinions[2] = B.OpinionState(total=2.01)
    assert B.should_accept_peace(st, p, 2)


def test_star_saving_returns_none_when_best_is_unaffordable():
    """Spec 08 §5 PickBestPossibleCommand 0x0274a524: if the top command fails IsValid the bot saves."""
    st = blank_state()
    add_city(st, 1, (2, 2), capital=True)
    p = st.player(1)
    p.currency = 0
    cmds = [B.ScoredCommand(ResearchCommand(1, TechType.Riding), 10.0),
            B.ScoredCommand(EndTurnCommand(1), 1.0)]
    assert B.pick_best_possible_command(st, cmds, p) is None
    p.currency = 50
    cmds = [B.ScoredCommand(ResearchCommand(1, TechType.Riding), 10.0)]
    assert isinstance(B.pick_best_possible_command(st, cmds, p), ResearchCommand)


def test_bot_captures_village_it_stands_on():
    """Spec 08 §4.5: Capture scores 400 + aggression / 2, above staying or moving on an empty map."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    st.tile((4, 4)).improvement = ImprovementState(ImprovementType.City, owner=0, level=1)
    u = add_unit(st, 1, UnitType.Warrior, (4, 4), home=(1, 1))
    cmd = B.get_move(st, st.player(1))
    assert isinstance(cmd, CaptureCommand) and cmd.unit_id == u.id


def test_bot_ends_turn_in_final_turn_and_when_frozen():
    """Spec 08 §2 step 1: EndCommand when CurrentState == FinalTurn or the bot is Frozen (handicap -1)."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_unit(st, 1, UnitType.Warrior, (2, 2))
    p = st.player(1)
    p.handicap = -1
    assert isinstance(B.get_move(st, p), EndTurnCommand)


def _bot_game(seed, turns=12, tribes=(TribeType.Imperius, TribeType.Bardur, TribeType.Oumaji)):
    g = Game.new(list(tribes), map_seed=seed, seed=seed,
                 settings=GameSettings(map_preset=MapPreset.Lakes, map_width=11, game_mode=GameMode.Domination))
    for p in g.state.players[:-1]:
        p.auto_play, p.handicap = p.id != 1, 1
    played = []
    while not g.is_over and g.state.current_turn < turns:
        cmd = B.bot_command(g.state, g.state.current_player)
        assert cmd.is_valid(g.state)[0], cmd                  # the bot only issues valid commands
        g.step(cmd)
        assert not invariants(g.state)
        played.append(repr(cmd))
    return g, played


def test_bot_games_are_valid_and_deterministic():
    """Spec 09 §7: with fixed seeds the bot (StupidFactor from RandomHash) replays identically."""
    g1, a = _bot_game(4242)
    g2, b = _bot_game(4242)
    assert a == b and len(a) > 50
    kinds = {s.split("(")[0] for s in a}
    assert {"MoveCommand", "EndTurnCommand", "TrainCommand"} <= kinds


@pytest.mark.parametrize("tribe", [TribeType.Polaris, TribeType.Aquarion, TribeType.Elyrion, TribeType.Cymanti])
def test_bot_plays_special_tribes(tribe):
    _bot_game(77, turns=10, tribes=(tribe, TribeType.Imperius))


def test_env_bot_opponents():
    pytest.importorskip("gymnasium")
    from polygym.envs import PolytopiaEnv
    env = PolytopiaEnv(opponents="bot:hard", max_turns=6)
    env.reset(seed=2)
    bot_seat = env.engine._state.player(2)
    assert bot_seat.auto_play and bot_seat.handicap == 2
    done = False
    while not done:
        _, _, term, trunc, info = env.step(env.sample_legal_action())
        done = term or trunc


# ---- .NET introsort (polygym/dotnet_sort.py) ---------------------------------------------------------
def test_introsort_orders_and_is_a_permutation():
    rng = random.Random(1)
    for n in (0, 1, 2, 3, 5, 16, 17, 40, 300):
        xs = [rng.randint(0, 9) for _ in range(n)]
        ys = list(xs)
        introsort(ys, lambda a, b: (a > b) - (a < b), capacity=max(n, 1))
        assert ys == sorted(xs)


def test_introsort_small_partitions_keep_ties_in_order():
    """Partitions of <= 16 use insertion sort (strict `<`), so equal keys keep their order."""
    items = [(1, "a"), (0, "b"), (1, "c"), (0, "d"), (1, "e")]
    sort_list_desc_by(items, lambda it: it[0])
    assert items == [(1, "a"), (1, "c"), (1, "e"), (0, "b"), (0, "d")]


def test_introsort_large_partitions_are_unstable():
    """Above 16 elements the median-of-three quicksort reorders equal keys, as .NET does."""
    items = [(i % 2, i) for i in range(20)]
    sort_list_desc_by(items, lambda it: it[0])
    assert [k for k, _ in items] == [1] * 10 + [0] * 10
    assert [i for k, i in items if k == 1] != sorted(i for k, i in items if k == 1)


def test_float_compare_matches_single_compareto():
    assert float_compare(1.0, 2.0) == -1 and float_compare(2.0, 1.0) == 1 and float_compare(3.0, 3.0) == 0
    nan = float("nan")
    assert float_compare(nan, 1.0) == -1 and float_compare(1.0, nan) == 1 and float_compare(nan, nan) == 0
