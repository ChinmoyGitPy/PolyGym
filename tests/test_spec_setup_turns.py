"""Setup, turn order, capture and victory (spec 01 §8, spec 06 §4, spec 07 §2, spec 09, spec 10 §3, spec 11 §1)."""
import pytest

from polygym import Game, GameSettings
from polygym.engine import rules as R
from polygym.engine.commands import CaptureCommand, EndTurnCommand, MoveCommand
from polygym.engine.enums import GameMode, GameStateState, MapPreset, NATURE_PLAYER_ID, TechType, TribeType, UnitType
from polygym.engine.gamedata import DATA
from polygym.engine.setup import minimum_map_size
from tests.builder import add_city, add_unit, blank_state, game


def new_game(tribes=(TribeType.Imperius, TribeType.Bardur), **kw):
    return Game.new(list(tribes), map_seed=12345, seed=7,
                    settings=GameSettings(map_preset=MapPreset.Lakes, map_width=11, **kw))


def test_minimum_map_size():
    """Spec 09 §3 GetMinimumMapSize (also 41 binary vectors)."""
    assert [minimum_map_size(p) for p in (1, 2, 4, 5, 16)] == [11, 11, 11, 11, 14]


def test_starting_state():
    """Spec 01 §8 / spec 09 §8: tribe starting stars, starting unit can act on turn 0, starting techs,
    turn 0, player index 0, Nature appended last with AutoPlay."""
    g = new_game((TribeType.Imperius, TribeType.Luxidoor))
    st = g.state
    imp, lux, nature = st.players
    assert nature.id == NATURE_PLAYER_ID and nature.auto_play and st.player_count == 2
    assert imp.currency == 5 and lux.currency == 2
    assert st.current_turn == 0 and st.current_player_index == 0 and st.state == GameStateState.Started
    u = st.tile(imp.start_tile).unit
    assert u.type == UnitType.Warrior and not u.moved and not u.attacked
    assert TechType.Organization in imp.available_tech
    assert st.tile(lux.start_tile).improvement.level == 3            # Luxidoor bonus CityLevel3
    assert all(st.tile(imp.start_tile).get_explored(imp.id) for _ in [0])


def test_turn_order_and_first_income():
    """Spec 06 §4 / spec 09 §5: EndPlayerTurn walks to the next alive player; Nature takes a turn; the
    wrap increments CurrentTurn and income first arrives on turn 1."""
    g = new_game()
    st = g.state
    p1, p2 = st.players[0], st.players[1]
    g.step(EndTurnCommand(1))
    assert st.current_player.id == 2 and st.current_turn == 0
    c2 = p2.currency
    g.step(EndTurnCommand(2))                   # Nature runs automatically, turn wraps
    assert st.current_player.id == 1 and st.current_turn == 1
    assert p1.currency == 5 + 1 + p1.handicap
    assert p2.currency == c2


def test_capture_village_flow():
    """Spec 10 §3 CanCapture + spec 11 §1 CaptureCityAction: a unit starting its turn on a village can
    capture it; cities count and ownership transfer, unit exhausted."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    from polygym.engine.state import ImprovementState
    from polygym.engine.enums import ImprovementType
    st.tile((4, 4)).improvement = ImprovementState(ImprovementType.City, owner=0, level=1)
    u = add_unit(st, 1, UnitType.Warrior, (4, 4))
    g = game(st)
    g.step(CaptureCommand(1, u.id, (4, 4)))
    t = st.tile((4, 4))
    assert t.owner == 1 and st.player(1).cities == 2 and u.moved and u.attacked
    assert all(n.owner == 1 for n in st.area((4, 4), 1, True, True))


def test_capture_requires_unmoved_unit():
    """Spec 10 §3: CanMove requires !moved, so a unit cannot move onto a city and capture the same turn."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    from polygym.engine.state import ImprovementState
    from polygym.engine.enums import ImprovementType
    st.tile((4, 4)).improvement = ImprovementState(ImprovementType.City, owner=0, level=1)
    u = add_unit(st, 1, UnitType.Warrior, (3, 4))
    g = game(st)
    g.step(MoveCommand(1, u.id, (3, 4), (4, 4)))
    assert not CaptureCommand(1, u.id, (4, 4)).is_valid(st)[0]


def test_domination_ends_when_last_rival_city_falls():
    """Spec 07 §2 TryGetWinnerDefault: WinByExtermination with one alive player -> GameOver (FinalTurn).
    Here the defeated player has no cities left, so p1 is the only alive non-Nature player."""
    st = blank_state(settings=GameSettings(game_mode=GameMode.Domination))
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (6, 6), capital=True)
    u = add_unit(st, 1, UnitType.Warrior, (6, 6))
    g = game(st)
    g.step(CaptureCommand(1, u.id, (6, 6)))
    assert st.player(2).cities == 0 and not R.is_alive(st, st.player(2))
    assert st.state == GameStateState.FinalTurn and g.winner == 1
    assert st.player(2).killer_id == 1 and st.player(1).wipe_outs == 1


def test_perfection_turn_limit():
    """Spec 07 §2 rule 3: with TurnLimit > 0 only CurrentTurn >= TurnLimit ends the game."""
    st = blank_state(settings=GameSettings(game_mode=GameMode.Perfection))
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (6, 6), capital=True)
    st.current_turn = 29
    assert R.try_get_winner(st) is None
    st.current_turn = 30
    assert R.try_get_winner(st) is not None


def test_end_turn_refreshes_and_heals_idle_units():
    """Spec 06 §4 EndTurnCommand 0x02797894: idle damaged units heal (4 HP in own territory) and every
    own unit gets moved = attacked = false."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    idle = add_unit(st, 1, UnitType.Warrior, (1, 2))
    idle.health = 50
    busy = add_unit(st, 1, UnitType.Warrior, (5, 5))
    busy.health = 50
    busy.moved = True
    g = game(st)
    g.step(EndTurnCommand(1))
    assert idle.health == 90 and busy.health == 50
    assert not busy.moved and not busy.attacked


def test_first_meet_grants_stars():
    """Spec 06 §1 MeetAction.GetReward: 2 * min(5, ceil(score / 1000)) + (3 if v >= 123, two players and
    the other is player 1, else 1)."""
    st = blank_state(explored=False)
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    st.player(1).score = 1500
    p2 = st.player(2)
    p2.currency = 0
    from polygym.engine import actions as A
    A.push(st, A.MeetAction(2, 1, (1, 1)))
    A.drain(st)
    assert p2.currency == 2 * 2 + 3 and p2.knows(1)


@pytest.mark.parametrize("tribe", [t for t in TribeType if t.value >= 2])
def test_every_tribe_sets_up(tribe):
    """Spec 01 §8: every playable tribe creates a valid started game with its starting unit and stars."""
    other = TribeType.Imperius if tribe != TribeType.Imperius else TribeType.Bardur
    g = new_game((tribe, other))
    p = g.state.players[0]
    td = DATA.tribes[tribe]
    assert p.currency == td.starting_stars
    assert g.state.tile(p.start_tile).unit.type == td.starting_unit
    assert g.legal_commands()
