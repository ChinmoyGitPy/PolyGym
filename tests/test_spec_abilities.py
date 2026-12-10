"""Special-tribe unit abilities (spec 02 §3, spec 03 §6, spec 04 §4, spec 11 §12)."""
from polygym.engine import actions as A
from polygym.engine import rules as R
from polygym.engine.commands import (AttackCommand, BreakIceCommand, ExplodeCommand, FreezeAreaCommand, MoveCommand,
                              SwarmCommand, TrainCommand)
from polygym.engine.enums import (ImprovementType, ResourceType, TechType, Terrain, TileEffect, TribeType, UnitEffect,
                           UnitType)
from tests.builder import add_city, add_unit, blank_state, game


def test_freeze_area_freezes_water_and_enemies():
    """Spec 02 §3 FreezeAreaCommand: exhausts the unit; water in radius 1 becomes Ice and enemy units get
    Frozen (moved = attacked = true)."""
    st = blank_state(tribes=(TribeType.Polaris, TribeType.Bardur))
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    for c in ((4, 5), (5, 5)):
        st.tile(c).terrain = Terrain.Water
    g = add_unit(st, 1, UnitType.Gaami, (4, 4))
    e = add_unit(st, 2, UnitType.Warrior, (3, 4))
    game(st).step(FreezeAreaCommand(1, (4, 4)))
    assert st.tile((4, 5)).terrain == Terrain.Ice and st.tile((5, 5)).terrain == Terrain.Ice
    assert e.has_effect(UnitEffect.Frozen) and e.moved and e.attacked
    assert g.moved and g.attacked
    assert not e.can_move() and not e.can_attack()


def test_break_ice_turns_ice_back_into_water():
    """Spec 02 §3 BreakIceAction: Ice becomes Water next to land (Ocean otherwise)."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    st.tile((5, 4)).terrain = Terrain.Ice
    u = add_unit(st, 1, UnitType.Warrior, (4, 4))
    assert R.can_break_ice(st, u)
    game(st).step(BreakIceCommand(1, (4, 4)))
    assert st.tile((5, 4)).terrain == Terrain.Water and u.moved and u.attacked


def test_explode_damages_neighbours_and_poisons_survivors():
    """Spec 11 §12 ExplodeUnitAction: floor(attackDamage/2) to every non-peace neighbour, survivors
    poisoned, spores left on the tile, the exploder removed."""
    st = blank_state(tribes=(TribeType.Cymanti, TribeType.Bardur))
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    d = add_unit(st, 1, UnitType.Doomux, (4, 4))
    d.created_turn = -1                                  # CanExplode needs age != 0
    e = add_unit(st, 2, UnitType.Defender, (5, 4))
    hp = e.health
    game(st).step(ExplodeCommand(1, (4, 4)))
    assert st.tile((4, 4)).unit is None
    assert e.health < hp and e.has_effect(UnitEffect.Poisoned)
    assert st.tile((4, 4)).resource == ResourceType.Spores


def test_swarm_gives_swift_to_neighbours():
    """Spec 02 §3 Boost/Swarm: neighbours gain Swift (+1 movement, v > 114); the caster is exhausted."""
    st = blank_state(tribes=(TribeType.Cymanti, TribeType.Bardur))
    add_city(st, 1, (1, 1), capital=True)
    s = add_unit(st, 1, UnitType.Shaman, (4, 4))
    w = add_unit(st, 1, UnitType.Warrior, (5, 4))
    base = R.get_movement(st, w)
    game(st).step(SwarmCommand(1, (4, 4)))
    assert w.has_effect(UnitEffect.Swift) and R.get_movement(st, w) == base + 1
    assert s.moved and s.attacked


def test_tentacles_mark_neighbours_when_trained():
    """Spec 03 §6 UpdateTentacles: every unfrozen Tentacles unit marks its 8 neighbours."""
    st = blank_state()
    add_city(st, 1, (4, 4), capital=True)
    j = add_unit(st, 1, UnitType.Jelly, (4, 4))
    A.update_tentacles(st)
    assert all(t.has_effect(TileEffect.Tentacle) for t in st.neighbors((4, 4)))
    j.add_effect(UnitEffect.Frozen)
    A.update_tentacles(st)
    assert not any(t.has_effect(TileEffect.Tentacle) for t in st.neighbors((4, 4)))


def test_poisoned_unit_leaves_spores_when_killed():
    """Spec 03 §4 KillUnit: a poisoned victim spawns a Spores resource on its tile."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    a = add_unit(st, 1, UnitType.Warrior, (4, 4))
    d = add_unit(st, 2, UnitType.Warrior, (5, 4))
    d.health = 10
    d.add_effect(UnitEffect.Poisoned)
    game(st).step(AttackCommand(1, a.id, (4, 4), (5, 4)))
    assert st.tile((5, 4)).resource == ResourceType.Spores


def test_poison_attack_poisons_survivor():
    """Spec 03 §4: Poison attackers poison a surviving defender (halving its defence bonus)."""
    st = blank_state(tribes=(TribeType.Cymanti, TribeType.Bardur))
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    a = add_unit(st, 1, UnitType.Kiton, (4, 4))
    d = add_unit(st, 2, UnitType.Defender, (5, 4))
    game(st).step(AttackCommand(1, a.id, (4, 4), (5, 4)))
    assert d.health > 0 and d.has_effect(UnitEffect.Poisoned)


def test_drench_floods_target_tile():
    """Spec 03 §4: Drench floods the defender's tile when it is floodable."""
    st = blank_state(tribes=(TribeType.Aquarion, TribeType.Bardur))
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    st.tile((4, 4)).terrain = Terrain.Water
    a = add_unit(st, 1, UnitType.Aquapult, (4, 4))
    add_unit(st, 2, UnitType.Warrior, (6, 4))
    game(st).step(AttackCommand(1, a.id, (4, 4), (6, 4)))
    assert st.tile((6, 4)).has_effect(TileEffect.Flooded)


def test_centipede_eats_into_a_segment():
    """Spec 03 §3 / spec 11 §12 EatAction: a kill by an Eat unit adds a Segment that follows it."""
    st = blank_state(tribes=(TribeType.Cymanti, TribeType.Bardur))
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    c = add_unit(st, 1, UnitType.Centipede, (4, 4))
    d = add_unit(st, 2, UnitType.Warrior, (5, 4))
    d.health = 10
    game(st).step(AttackCommand(1, c.id, (4, 4), (5, 4)))
    seg = st.find_unit(c.follower)
    assert seg is not None and seg.type == UnitType.Segment and seg.leader == c.id


def test_polaris_capture_freezes_territory():
    """Spec 11 §1 step 13: Polaris (Spread) captures push FreezeTileAction over the claimed area."""
    from polygym.engine.commands import CaptureCommand
    from polygym.engine.state import ImprovementState
    st = blank_state(tribes=(TribeType.Polaris, TribeType.Bardur))
    add_city(st, 1, (1, 1), capital=True)
    st.tile((4, 4)).improvement = ImprovementState(ImprovementType.City, owner=0, level=1)
    st.tile((4, 5)).terrain = Terrain.Water
    u = add_unit(st, 1, UnitType.Mooni, (4, 4))
    game(st).step(CaptureCommand(1, u.id, (4, 4)))
    assert st.tile((4, 5)).terrain == Terrain.Ice
    assert st.tile((3, 3)).climate == st.player(1).climate
