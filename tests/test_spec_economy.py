"""Economy, tech, cities and building rules (spec 05, spec 11)."""
from polygym.engine import actions as A
from polygym.engine import rules as R
from polygym.engine.commands import BuildCommand, CityRewardCommand, EndTurnCommand, ResearchCommand, TrainCommand
from polygym.engine.enums import (CityReward, CommandTriggerType, ImprovementEffect, ImprovementType, ResourceType, TechType,
                           Terrain, UnitType)
from polygym.engine.gamedata import DATA
from polygym.engine.primitives import tech_price
from tests.builder import add_city, add_unit, blank_state, game


def test_tech_price_formula():
    """Spec 05 §1 GetTechPrice 0x0280a094: tier * cities + 4, Literacy x0.66666 ceil."""
    assert tech_price(1, 1, False) == 5 and tech_price(2, 3, False) == 10 and tech_price(3, 1, False) == 7
    assert tech_price(1, 1, True) == 4 and tech_price(3, 4, True) == 11


def test_research_deducts_price_and_awards_tier_score():
    """Spec 05 §1 / §5 ResearchAction + LearnTech: currency -= price, score += tier * 100."""
    st = blank_state()
    add_city(st, 1, (2, 2), capital=True)
    p = st.player(1)
    p.currency, p.score = 10, 0
    game(st).step(ResearchCommand(1, TechType.Riding))
    assert p.has_tech(TechType.Riding) and p.currency == 5 and p.score == 100


def test_unlockable_tech_follows_tree():
    """GetUnlockableTect_default: children of owned techs (Imperius starts with Basic + Organization)."""
    st = blank_state()
    techs = DATA.unlockable_tech(st.player(1))
    assert TechType.Farming in techs and TechType.Riding in techs and TechType.Organization not in techs


def test_city_level_up_trigger_and_reward_pairs():
    """Spec 05 §3.4 / spec 11 §3: xp > level levels the city up (level += 1, xp -= level) and pushes a
    CityLevelUp trigger; level 2 offers {Workshop, Explorer}."""
    st = blank_state()
    city = add_city(st, 1, (2, 2), capital=True)
    A.push(st, A.IncreasePopulationAction(1, (2, 2), (2, 2)))
    A.push(st, A.IncreasePopulationAction(1, (2, 2), (2, 2)))
    A.drain(st)
    assert city.improvement.level == 2 and city.improvement.xp == 0
    assert st.pending_triggers and st.pending_triggers[0].type == CommandTriggerType.CityLevelUp
    assert R.city_rewards_for_level(city.improvement.level - 1) == (CityReward.Workshop, CityReward.Explorer)
    assert R.city_rewards_for_level(2) == (CityReward.CityWall, CityReward.Resources)
    assert R.city_rewards_for_level(3) == (CityReward.PopulationGrowth, CityReward.BorderGrowth)
    assert R.city_rewards_for_level(7) == (CityReward.Park, CityReward.SuperUnit)


def test_pending_trigger_blocks_other_commands():
    """Spec 02 §1: while a CityLevelUp trigger is pending only CityRewardCommand passes validation."""
    st = blank_state()
    city = add_city(st, 1, (2, 2), capital=True)
    for _ in range(2):
        A.push(st, A.IncreasePopulationAction(1, (2, 2), (2, 2)))
    A.drain(st)
    ok, err = EndTurnCommand(1).is_valid(st)
    assert not ok and err == "VALIDATION_ERROR_COMMAND_TRIGGER_EXISTS"
    g = game(st)
    g.step(CityRewardCommand(1, CityReward.Workshop, (2, 2)))
    assert city.improvement.production == 2 and not st.pending_triggers


def test_workshop_and_park_production():
    """Spec 05 §3.4 (review addition 0x027a1cfc): Workshop and Park both give +1 production on v124."""
    st = blank_state()
    city = add_city(st, 1, (2, 2), capital=True)
    A.push(st, A.CityRewardAction(1, (2, 2), CityReward.Park))
    A.drain(st)
    assert city.improvement.production == 2 and city.improvement.base_score == 250


def test_city_work_capital_handicap_and_starvation():
    """Spec 05 §3.2 CalculateWork 0x027edfa4: level + production - 1, + handicap at the capital,
    + min(0, xp) for every city, clamped at 0; robbed and occupied cities yield 0."""
    st = blank_state()
    cap = add_city(st, 1, (2, 2), capital=True, level=2)
    st.player(1).handicap = 1
    assert R.calculate_work(st, cap, 2) == 2 + 1 - 1 + 1
    cap.improvement.xp = -1
    assert R.calculate_work(st, cap, 2) == 2
    cap.improvement.effects.append(ImprovementEffect.robbed)
    assert R.calculate_work(st, cap, 2) == 0
    cap.improvement.effects.clear()
    add_unit(st, 2, UnitType.Warrior, (2, 2))
    assert R.calculate_work(st, cap, 2) == 0


def test_no_income_on_turn_zero_and_income_on_turn_one():
    """Spec 09 §8 step 7: StartTurnAction skips income while CurrentTurn == 0."""
    st = blank_state()
    add_city(st, 1, (2, 2), capital=True)
    add_city(st, 2, (6, 6), capital=True)
    p1 = st.player(1)
    p1.known_players.append(2)        # already met: no first-meeting stars at turn start
    p1.currency = 0
    A.push(st, A.StartTurnAction(1))
    A.drain(st)
    assert p1.currency == 0
    st.current_turn = 1
    A.push(st, A.StartTurnAction(1))
    A.drain(st)
    assert p1.currency == 1


def test_farm_builds_at_level_zero_and_grows_city():
    """Spec 11 §5 (review fix 0x0275eb78): new improvements start at level 0, cost is deducted and the
    population reward (Farm: 2) goes to the ruling city."""
    st = blank_state(techs=[TechType.Basic, TechType.Organization, TechType.Farming])
    city = add_city(st, 1, (2, 2), capital=True)
    st.tile((3, 2)).resource = ResourceType.Crop
    p = st.player(1)
    p.currency = 5
    game(st).step(BuildCommand(1, ImprovementType.Farm, (3, 2)))
    farm = st.tile((3, 2)).improvement
    assert farm.type == ImprovementType.Farm and farm.level == 0
    assert p.currency == 0
    assert city.improvement.level == 2                       # 2 population -> level up
    assert st.pending_triggers


def test_harvest_fruit_consumes_resource():
    """Spec 11 §5 step 3: a Consumed improvement removes the resource and leaves no improvement."""
    st = blank_state()
    city = add_city(st, 1, (2, 2), capital=True)
    st.tile((2, 3)).resource = ResourceType.Fruit
    st.player(1).currency = 5
    game(st).step(BuildCommand(1, ImprovementType.HarvestFruit, (2, 3)))
    t = st.tile((2, 3))
    assert t.resource is None and t.improvement is None and city.improvement.xp == 1


def test_unit_support_is_level_plus_one():
    """Spec 05 §5 CanCitySupportUnit 0x0278c7e8: units homed in a city <= city.level."""
    st = blank_state()
    add_city(st, 1, (2, 2), capital=True, level=1)
    st.player(1).currency = 100
    add_unit(st, 1, UnitType.Warrior, (3, 3), home=(2, 2))
    ok, _ = TrainCommand(1, UnitType.Warrior, (2, 2)).is_valid(st)
    assert ok
    add_unit(st, 1, UnitType.Warrior, (1, 1), home=(2, 2))
    ok, err = TrainCommand(1, UnitType.Warrior, (2, 2)).is_valid(st)
    assert not ok and "support" in err


def test_trained_unit_starts_exhausted():
    """Spec 02 §3 (TrainAction): all new units start moved = attacked = true; cost deducted."""
    st = blank_state()
    add_city(st, 1, (2, 2), capital=True)
    p = st.player(1)
    p.currency = 5
    game(st).step(TrainCommand(1, UnitType.Warrior, (2, 2)))
    u = st.tile((2, 2)).unit
    assert u.type == UnitType.Warrior and u.moved and u.attacked and p.currency == 3 and u.home == (2, 2)


def test_market_level_from_adjacent_sawmill():
    """Spec 05 §3.3 / spec 11 §12 GetAdjacencyBonusAt: max(1, neighbour level) per matching neighbour."""
    st = blank_state()
    add_city(st, 1, (4, 4), capital=True, border=2)
    from polygym.engine.state import ImprovementState
    st.tile((4, 5)).improvement = ImprovementState(ImprovementType.Market, owner=1, level=0)
    st.tile((4, 6)).improvement = ImprovementState(ImprovementType.Sawmill, owner=1, level=3)
    assert R.calculate_improvement_level(st, st.tile((4, 5))) == 3


def test_city_score_formula():
    """Spec 07 §1 CalculateImprovementScore 0x027e86b4: 50 * level + 50 + baseScore + 5 * xp
    (+ 100 * xp when xp < 0)."""
    st = blank_state()
    c = add_city(st, 1, (2, 2), capital=True, level=3)
    c.improvement.xp = 2
    assert R.improvement_score(st, c) == 150 + 50 + 10
    c.improvement.xp = -1
    assert R.improvement_score(st, c) == 150 + 50 - 5 - 100
