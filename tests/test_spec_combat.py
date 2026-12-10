"""Combat rules, each test citing the spec section and the binary address it checks."""
import pytest

from polygym.engine import rules as R
from polygym.engine.commands import AttackCommand
from polygym.engine.enums import CityReward, TechType, Terrain, UnitEffect, UnitType
from polygym.engine.primitives import battle_damage, battle_round
from tests.builder import add_city, add_unit, blank_state, game


def test_warrior_vs_warrior_on_field_deals_5_each_way():
    """Spec 03 §2 / primitives self-test: GetBattleResults 0x0279f1cc. Warrior (atk 200) vs Warrior on Field
    (def 20 x bonus 10 = 200), both at 100/100: 4.5 -> 5 HP each way."""
    assert battle_damage(200, 100, 100, 200, 100, 100, 10) == (50, 50)
    st = blank_state()
    a = add_unit(st, 1, UnitType.Warrior, (2, 2))
    d = add_unit(st, 2, UnitType.Warrior, (3, 2))
    r = R.battle_results(st, a, d)
    assert (r.attack_damage, r.retaliation_damage) == (50, 50)


def test_round_is_nearest_ten_half_up():
    """Spec 03 §2.4 BattleHelpers.Round: rem >= 5 rounds up (also covered by 321 binary vectors)."""
    assert [battle_round(x) for x in (44, 45, 0, 99, 105)] == [40, 50, 0, 100, 110]


def test_defence_bonus_terrain_requires_tech():
    """Spec 03 §1 GetDefenceBonus 0x027ef274: 15 only when the owner's tech gives the terrain bonus >= 2."""
    st = blank_state()
    st.tile((4, 4)).terrain = Terrain.Forest
    d = add_unit(st, 2, UnitType.Warrior, (4, 4))
    assert R.get_defence_bonus(st, d) == 10
    st.player(2).available_tech.append(TechType.Archery)       # defenceBonusUnlocks forest: 15
    assert R.get_defence_bonus(st, d) == 15
    assert R.get_defence(st, d) == 20 * 15


def test_fortify_city_and_wall_bonus():
    """Spec 03 §1: own city + Fortify -> 15, with CityWall -> 40; units without Fortify get only terrain."""
    st = blank_state()
    city = add_city(st, 2, (4, 4), capital=True)
    d = add_unit(st, 2, UnitType.Warrior, (4, 4))
    assert R.get_defence_bonus(st, d) == 15
    city.improvement.rewards.append(CityReward.CityWall)
    assert R.get_defence_bonus(st, d) == 40
    st.tile((4, 4)).unit = None
    sw = add_unit(st, 2, UnitType.Swordsman, (4, 4))          # Swordsman has no Fortify
    assert R.get_defence_bonus(st, sw) == 10


def test_poison_halves_defence_bonus():
    """Spec 03 §1: v >= 115 Poisoned halves the bonus with LSR #1 (15 -> 7)."""
    st = blank_state()
    add_city(st, 2, (4, 4), capital=True)
    d = add_unit(st, 2, UnitType.Warrior, (4, 4))
    d.add_effect(UnitEffect.Poisoned)
    assert R.get_defence_bonus(st, d) == 7


def test_veteran_max_health():
    """Spec 03 §1 GetMaxHealth 0x027ef59c: health + promotionLevel * 50."""
    st = blank_state()
    u = add_unit(st, 1, UnitType.Warrior, (2, 2))
    u.promotion_level = 1
    assert R.max_health(u) == 150


def test_stiff_defender_never_retaliates():
    """Spec 03 §2.3: Stiff (Catapult) -> no retaliation, sentinel -1 while it survives."""
    st = blank_state()
    a = add_unit(st, 1, UnitType.Warrior, (2, 2))
    d = add_unit(st, 2, UnitType.Catapult, (3, 2))
    d.health = 100
    r = R.battle_results(st, a, d)
    assert r.attack_damage < d.health and r.retaliation_damage == -1


def test_kill_means_zero_retaliation_and_melee_advances():
    """Spec 03 §2.3: on a kill retaliation is 0 and a range-1 attacker with a path advances."""
    st = blank_state()
    a = add_unit(st, 1, UnitType.Warrior, (2, 2))
    d = add_unit(st, 2, UnitType.Warrior, (3, 2))
    d.health = 10
    r = R.battle_results(st, a, d)
    assert r.retaliation_damage == 0 and r.move_to_defeated_tile


def test_out_of_range_defender_cannot_retaliate():
    """Spec 03 §2.3: no retaliation when the defender's own attack options do not include the attacker."""
    st = blank_state()
    a = add_unit(st, 1, UnitType.Archer, (2, 2))
    d = add_unit(st, 2, UnitType.Warrior, (4, 2))
    r = R.battle_results(st, a, d)
    assert r.retaliation_damage == -1


def test_attack_command_applies_damage_and_stamina():
    """Spec 03 §3 (review fix 0x0279274c): after attacking, moved = !Escape and attacked = true."""
    st = blank_state()
    a = add_unit(st, 1, UnitType.Warrior, (2, 2))
    d = add_unit(st, 2, UnitType.Warrior, (3, 2))
    g = game(st)
    g.step(AttackCommand(1, a.id, (2, 2), (3, 2)))
    assert d.health == 50 and a.health == 50
    assert a.moved and a.attacked


def test_rider_escape_keeps_move_after_attack():
    """Spec 03 §3: Escape units (Rider) keep `moved = false` after attacking."""
    st = blank_state(techs=[TechType.Basic, TechType.Riding])
    a = add_unit(st, 1, UnitType.Rider, (2, 2))
    add_unit(st, 2, UnitType.Warrior, (3, 2))
    game(st).step(AttackCommand(1, a.id, (2, 2), (3, 2)))
    assert not a.moved and a.attacked


def test_kill_awards_xp_kills_and_casualties():
    """Spec 03 §4 / spec 11 §7: attacker xp += 1 and kills += 1, victim casualities += 1."""
    st = blank_state()
    a = add_unit(st, 1, UnitType.Warrior, (2, 2))
    d = add_unit(st, 2, UnitType.Warrior, (3, 2))
    d.health = 10
    game(st).step(AttackCommand(1, a.id, (2, 2), (3, 2)))
    assert st.tile((3, 2)).unit is a                         # advanced into the tile
    assert a.xp == 1 and st.player(1).kills == 1 and st.player(2).casualties == 1


def test_knight_persist_reattacks_after_kill():
    """Spec 03 §3: Persist clears `attacked` only if another valid target exists after a kill."""
    st = blank_state(techs=[TechType.Basic, TechType.Riding, TechType.Roads, TechType.Chivalry])
    k = add_unit(st, 1, UnitType.Knight, (2, 2))
    d = add_unit(st, 2, UnitType.Warrior, (3, 2))
    d.health = 10
    add_unit(st, 2, UnitType.Warrior, (4, 3))
    game(st).step(AttackCommand(1, k.id, (2, 2), (3, 2)))
    assert not k.attacked


def test_hidden_cloak_cannot_be_targeted():
    """Spec 03 §2 target enumeration: GetUnit(includeHidden=false) hides invisible enemies."""
    st = blank_state()
    a = add_unit(st, 1, UnitType.Warrior, (2, 2))
    c = add_unit(st, 2, UnitType.Cloak, (3, 2))
    c.add_effect(UnitEffect.Invisible)
    assert (3, 2) not in R.attack_options(st, a)
    c.remove_effect(UnitEffect.Invisible)
    assert (3, 2) in R.attack_options(st, a)
