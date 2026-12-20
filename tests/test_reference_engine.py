"""Behaviour pinned to the reference engine (rules version 124), the
reference these rules follow: it replays 1,097 recorded online games decision by decision. Each test names the
engine source it follows. tests/data/reference_maps.json holds new games exactly as that engine builds them
(every tile, fog-free), written by research tooling from the engine itself."""
import json
import os

import pytest

from polygym.engine import rules as R
from polygym.engine.api import EngineConfig, make_engine
from polygym.engine.enums import GameMode, MapPreset, NATURE_PLAYER_ID, TribeType
from polygym.engine.setup import create_game
from polygym.engine.state import GameSettings

REFERENCE = json.load(open(os.path.join(os.path.dirname(__file__), "data", "reference_maps.json"), encoding="utf-8"))
PRESETS = {1: MapPreset.Dryland, 2: MapPreset.Lakes, 3: MapPreset.Continents, 4: MapPreset.Archipelago,
           5: MapPreset.WaterWorld, 6: MapPreset.Pangea}
MODES = {1: GameMode.Perfection, 2: GameMode.Domination, 3: GameMode.Glory, 4: GameMode.Might}


def reference_game(ref):
    settings = GameSettings(game_mode=MODES[ref["mode"]], map_preset=PRESETS[ref["map"]], map_width=ref["size"])
    return create_game([TribeType(t) for t in ref["tribes"]], ref["map_seed"], ref["gameplay_seed"], settings)


@pytest.mark.parametrize("ref", REFERENCE["games"],
                         ids=[f"w{g['size']}-map{g['map']}-seed{g['seed']}-{'_'.join(map(str, g['tribes']))}"
                              for g in REFERENCE["games"]])
def test_new_game_equals_the_reference_engine_on_every_tile(ref):
    """reset.rs + mapgen/candidate.rs: Aquacrop starts at 0.3 on every tribe's continent (apply_tribe), the
    starfish amount is tiles * wetness / 25 (populate), the four map corners end unexplored (populate), a
    player's climate is its tribe id (player_climate) and Nature learns its starting techs (start_match)."""
    st = reference_game(ref)
    width = ref["size"]
    wrong = []
    for i, (terrain, resource, improvement, level, climate, owner, capital_of, explorers) in enumerate(ref["tiles"]):
        t = st.tile((i % width, i // width))
        got = (int(t.terrain), int(t.resource or 0), int(t.improvement.type) if t.improvement else 0,
               t.improvement.level if t.improvement else 0, t.climate, t.owner, t.capital_of, sorted(set(t.explorers)))
        want = (terrain, resource, improvement, level, climate, owner, capital_of, explorers)
        if got != want:
            wrong.append(((t.x, t.y), got, want))
    assert not wrong, f"{len(wrong)} tiles differ, first: {wrong[:3]}"
    for p in ref["players"]:
        mine = st.player(p["id"])
        assert (mine.currency, mine.score, mine.handicap, mine.climate) == \
            (p["stars"], p["score"], p["handicap"], p["climate"]), f"player {p['id']}"


def test_an_agent_seat_plays_with_the_player_default_handicap():
    """reset.rs: every seat is created with handicap 1, the game's player default, which CalculateWork adds at
    the capital: a new player earns 2 stars a turn, not 1."""
    e = make_engine(EngineConfig(tribes=("imperius", "bardur")), backend="python")
    e.reset(1)
    st = e._state
    p = st.player(1)
    assert p.handicap == 1
    assert R.income_for(st, p) == 2


@pytest.mark.parametrize("controller, handicap", [("bot:easy", 0), ("bot:normal", 1), ("bot:hard", 2),
                                                  ("bot:crazy", 4)])
def test_a_bot_seat_keeps_its_difficulty_handicap(controller, handicap):
    """GameSettings.HandicapFromDifficulty: the built-in AI plays with its difficulty's handicap."""
    e = make_engine(EngineConfig(tribes=("imperius", "bardur"), controllers=["agent", controller], max_turns=1),
                    backend="python")
    e.reset(1)
    assert e._state.player(2).handicap == handicap


def test_nature_plays_with_the_default_settings_difficulty():
    """reset.rs: Nature takes the settings difficulty's handicap, and a new game's settings difficulty is the
    default, Easy (0)."""
    st = create_game([TribeType.Imperius, TribeType.Bardur], 12345, 7, GameSettings(map_width=11))
    assert st.player(NATURE_PLAYER_ID).handicap == 0


# ---- economy and score ------------------------------------------------------------------------------------------
from polygym.engine.commands import DestroyCommand  # noqa: E402
from polygym.engine.enums import ImprovementType, TechType  # noqa: E402
from polygym.engine.primitives import tech_price  # noqa: E402
from polygym.engine.state import ImprovementState  # noqa: E402
from tests.builder import add_city, blank_state, game  # noqa: E402


def test_literacy_scales_a_tech_price_by_0_66666():
    """menu.rs tech_price: Literacy multiplies by 0.66666f (bits 0x3f2aaa3b), not by 2/3 rounded; the first price
    where the two differ is tier 1 with 49,786 cities (base 49,790)."""
    assert tech_price(1, 49786, True) == 33193


@pytest.mark.parametrize("level, xp, score", [(1, -1, 0), (3, -3, 0), (2, -1, 45), (2, 1, 155)])
def test_a_starving_city_scores_no_less_than_zero(level, xp, score):
    """economy.rs improvement_score: (level + 1) * 50 + xp * 5, then with xp below zero xp * 100 more, clamped at
    0: a level-1 city one population short is worth 0, not -5."""
    st = blank_state()
    t = add_city(st, 1, (4, 4), level=level, capital=True)
    t.improvement.xp = xp
    assert R.improvement_score(st, t) == score


def test_an_unowned_village_scores_nothing():
    """economy.rs improvement_score: a tile with no owner (or Nature's) scores 0."""
    st = blank_state()
    st.tile((4, 4)).improvement = ImprovementState(ImprovementType.City, owner=0, level=1)
    assert R.improvement_score(st, st.tile((4, 4))) == 0


def test_the_embassy_price_counts_the_buyers_own_embassies():
    """step.rs embassy_cost: 4 + 2 for each player in whose capital the buyer already has an embassy. Embassies
    others keep in the buyer's capital do not count."""
    st = blank_state(tribes=(TribeType.Imperius, TribeType.Bardur, TribeType.Oumaji))
    a, b = st.player(1), st.player(2)
    a.relation(b.id).embassy_level = 1          # Bardur's embassy in Imperius's capital
    assert R.embassy_cost(st, a) == 4
    b.relation(a.id).embassy_level = 1          # Imperius's embassy in Bardur's capital
    assert R.embassy_cost(st, a) == 6


def test_destroying_a_lumber_hut_lowers_the_sawmill_beside_it():
    """economy.rs destroy: after the improvement goes, the adjacency improvements around it are re-levelled
    (surrounding): a Sawmill beside two Lumber Huts drops from level 2 to 1, so the city loses the hut's
    population and the Sawmill's level."""
    st = blank_state(techs=[TechType.Basic, TechType.Hunting, TechType.Mathematics, TechType.Chivalry,
                            TechType.Construction])
    city = add_city(st, 1, (4, 4), level=3, capital=True)
    city.improvement.population = 5
    for xy in ((3, 3), (3, 5)):
        st.tile(xy).improvement = ImprovementState(ImprovementType.LumberHut, owner=1, founder=1, level=1)
    st.tile((3, 4)).improvement = ImprovementState(ImprovementType.Sawmill, owner=1, founder=1, level=2)
    g = game(st)
    g.step(DestroyCommand(1, (3, 3)))
    assert st.tile((3, 4)).improvement.level == 1
    assert city.improvement.population == 3


def test_microbes_let_a_fungi_grow_a_second_level():
    """economy.rs level_for: a Fungi's cap is its maxLevel + 1 when its owner has Microbes (Recycling), for its
    patina growth too: founded two turns ago, it is level 2."""
    st = blank_state(tribes=(TribeType.Cymanti, TribeType.Bardur),
                     techs=[TechType.Basic, TechType.Recycling])
    add_city(st, 1, (4, 4), capital=True)
    t = st.tile((3, 4))
    t.improvement = ImprovementState(ImprovementType.Fungi, owner=1, founder=1, level=1, founded=0)
    st.current_turn = 2
    assert R.calculate_improvement_level(st, t) == 2


# ---- movement, pushes, homes -------------------------------------------------------------------------------------
from polygym.engine import actions as A  # noqa: E402
from polygym.engine.commands import MoveCommand  # noqa: E402
from polygym.engine.enums import Terrain, TileEffect, UnitType  # noqa: E402
from tests.builder import add_unit  # noqa: E402


def water_columns(st, xs):
    for t in st.map.tiles:
        if t.x in xs:
            t.terrain = Terrain.Water


def loaded_boat(st, xy, owner=1):
    boat = add_unit(st, owner, UnitType.Scoutship, xy)
    boat.passenger = A.new_unit(st, owner, UnitType.Warrior, xy)
    return boat


def test_a_loaded_boat_lands_its_unit_on_the_shore():
    """movement.rs profile_with: a unit whose data names no movementTerrain may enter every terrain its owner has
    unlocked, a boat too; stepping onto dry land disembarks and ends the move (step_cost)."""
    st = blank_state(techs=[TechType.Basic, TechType.Fishing, TechType.Sailing])
    water_columns(st, range(0, 5))
    add_city(st, 1, (7, 4), capital=True)
    boat = loaded_boat(st, (3, 4))
    options = R.move_options(st, boat)
    assert (5, 4) in options                      # two tiles: one water step, then the shore
    assert (6, 4) not in options                  # landing ends the move
    game(st).step(MoveCommand(1, boat.id, (3, 4), (5, 4)))
    landed = st.tile((5, 4)).unit
    assert landed is not None and landed.type == UnitType.Warrior and landed.owner == 1


def test_an_amphibious_unit_steps_onto_land():
    """movement.rs: a swimmer without a movementTerrain list (the Aquarion mermaids) may enter its owner's unlocked
    land; a step onto dry land ends its move."""
    st = blank_state(tribes=(TribeType.Aquarion, TribeType.Bardur))
    water_columns(st, range(0, 5))
    add_city(st, 1, (7, 4), capital=True)
    mermaid = add_unit(st, 1, UnitType.MermaidWarrior, (4, 4))
    assert (5, 4) in R.move_options(st, mermaid)


def test_a_boat_stops_on_a_flooded_field():
    """movement.rs step_cost: a swimmer that carries is water-bound, so a flooded tile ends its move; it may still
    end there (the flooded field is wetland, so no disembarking)."""
    st = blank_state(techs=[TechType.Basic, TechType.Fishing, TechType.Sailing])
    water_columns(st, range(0, 4))
    st.tile((4, 4)).add_effect(TileEffect.Flooded)
    add_city(st, 1, (7, 7), capital=True)
    boat = loaded_boat(st, (3, 4))
    options = R.move_options(st, boat)
    assert (4, 4) in options
    assert (5, 4) not in options


def test_a_pushed_unit_keeps_its_turn():
    """step.rs move: `moved` is set for a command move or an attack advance, never for a push. A Giant spawned in
    an occupied city pushes the unit there, which can still move."""
    st = blank_state()
    add_city(st, 1, (4, 4), level=5, capital=True)
    w = add_unit(st, 1, UnitType.Warrior, (4, 4))
    A.train_on_occupied_space(st, 1, (4, 4), UnitType.Giant)
    A.drain(st)
    assert st.tile((4, 4)).unit.type == UnitType.Giant
    assert w.coordinates != (4, 4) and not w.moved and not w.attacked


@pytest.mark.parametrize("utype, xy, home", [(UnitType.Swordsman, (5, 5), None), (UnitType.Warrior, (4, 4), (4, 4)),
                                            (UnitType.Dagger, (4, 4), None)])
def test_a_new_unit_is_homed_only_in_a_city(utype, xy, home):
    """units.rs create_unit: a unit made on a city tile belongs to that city unless it is independent; one made
    anywhere else (a ruin's swordsman) has no home city."""
    st = blank_state()
    add_city(st, 1, (4, 4), level=3, capital=True)
    A.push(st, A.TrainAction(1, utype, xy, 0))
    A.drain(st)
    assert st.tile(xy).unit.home == home


def bridge_over_a_river(st):
    for x in range(2, 7):
        st.tile((x, 4)).terrain = Terrain.Water
    st.tile((4, 4)).improvement = ImprovementState(ImprovementType.Bridge, owner=0, level=0)


def test_a_bridge_is_entered_diagonally():
    """movement.rs accessible: a bridge refuses only a step along its closed axis (land north and south: no step
    from the west or east); a diagonal step onto it is allowed."""
    st = blank_state()
    bridge_over_a_river(st)
    add_city(st, 1, (7, 7), capital=True)
    w = add_unit(st, 1, UnitType.Warrior, (3, 3))
    assert (4, 4) in R.move_options(st, w)


def test_a_bridge_refuses_a_step_along_its_closed_axis():
    """movement.rs accessible: the bridge's axes come from its anchors (land tiles) at the time of the step."""
    st = blank_state()
    bridge_over_a_river(st)
    st.tile((3, 4)).terrain = Terrain.Field          # land to the west as well: north and south still win
    add_city(st, 1, (7, 7), capital=True)
    w = add_unit(st, 1, UnitType.Warrior, (3, 4))
    assert (4, 4) not in R.move_options(st, w)


# ---- capture, turn start, diplomacy, ruins ----------------------------------------------------------------------
from polygym.engine.commands import CaptureCommand  # noqa: E402
from polygym.engine.enums import DiplomacyMessageType, RuinsReward  # noqa: E402
from polygym.engine.state import DiplomacyMessage  # noqa: E402


def test_capturing_a_city_relevels_the_adjacency_improvements_it_takes():
    """polaris.rs claim_area (capture): every tile of the taken area re-levels its surroundings. A Sawmill next to
    two Lumber Huts its old owner keeps drops to level 0 under the new owner."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 4), capital=True)
    add_city(st, 2, (4, 4), level=2)
    st.tile((5, 4)).improvement = ImprovementState(ImprovementType.Sawmill, owner=2, founder=2, level=2)
    for xy in ((6, 3), (6, 5)):
        st.tile(xy).improvement = ImprovementState(ImprovementType.LumberHut, owner=2, founder=2, level=1)
    w = add_unit(st, 1, UnitType.Warrior, (4, 4))
    game(st).step(CaptureCommand(1, w.id, (4, 4)))
    assert st.tile((5, 4)).owner == 1
    assert st.tile((5, 4)).improvement.level == 0


def start_turn(st, pid):
    A.push(st, A.StartTurnAction(pid))
    A.drain(st)


def test_turn_start_meets_a_player_whose_city_is_in_sight():
    """turns.rs tribe_connection: at turn start a player meets every unknown player whose unit or city stands on
    a tile it has explored."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    assert 2 not in st.player(1).known_players
    start_turn(st, 1)
    assert 2 in st.player(1).known_players


def own_view_only(st, pid, center, radius=2):
    for t in st.area(center, radius, True, True):
        t.set_explored(pid)


def test_a_peace_request_from_an_unknown_player_introduces_it():
    """turns.rs diplomacy: delivering a message from a player one has not met meets it."""
    st = blank_state(explored=False)
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    own_view_only(st, 1, (1, 1))
    st.player(1).messages.append(DiplomacyMessage(DiplomacyMessageType.PeaceRequest, 2))
    start_turn(st, 1)
    assert 2 in st.player(1).known_players


def test_capital_vision_reveals_known_capitals_every_turn():
    """turns.rs start_turn: a player with capital vision (Diplomacy) explores every known player's capital."""
    st = blank_state(explored=False, techs=[TechType.Basic, TechType.Diplomacy])
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    own_view_only(st, 1, (1, 1))
    st.player(1).known_players.append(2)
    start_turn(st, 1)
    assert st.tile((7, 7)).get_explored(1)


def test_researching_diplomacy_reveals_known_capitals_at_once():
    """step.rs research: a tech that unlocks capital vision explores each known player's capital."""
    st = blank_state(explored=False, techs=[TechType.Basic])
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    own_view_only(st, 1, (1, 1))
    st.player(1).known_players.append(2)
    A.learn_tech(st, st.player(1), TechType.Diplomacy, 0, True)
    A.drain(st)
    assert st.tile((7, 7)).get_explored(1)


def test_a_battleship_from_ruins_needs_ocean_movement():
    """ruins.rs select_reward: the Battleship is valid on water only for a player who can move on Ocean."""
    from polygym.engine.commands import ruins_reward_valid
    st = blank_state(techs=[TechType.Basic, TechType.Fishing])
    st.tile((4, 4)).terrain = Terrain.Water
    assert not ruins_reward_valid(st, st.player(1), st.tile((4, 4)), RuinsReward.Battleship)
    st.player(1).available_tech.append(TechType.Sailing)
    assert ruins_reward_valid(st, st.player(1), st.tile((4, 4)), RuinsReward.Battleship)


def test_an_explorer_from_ruins_needs_a_passable_neighbour():
    """ruins.rs select_reward: the Explorer needs a neighbouring tile the player can move on (or a bridge), as well
    as an unexplored tile within two."""
    from polygym.engine.commands import ruins_reward_valid
    st = blank_state(explored=False, techs=[TechType.Basic])
    for t in st.area((4, 4), 1, True, False):
        t.terrain = Terrain.Water                      # no water movement without Fishing
    st.tile((4, 4)).set_explored(1)
    assert not ruins_reward_valid(st, st.player(1), st.tile((4, 4)), RuinsReward.Explorer)
    st.tile((3, 3)).terrain = Terrain.Field
    assert ruins_reward_valid(st, st.player(1), st.tile((4, 4)), RuinsReward.Explorer)


def test_a_swordsman_from_ruins_counts_nature_as_alive():
    """ruins.rs select_reward: the Swordsman needs a land ruin and any other player alive, and Nature always is."""
    from polygym.engine.commands import ruins_reward_valid
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)              # player 2 owns no city: it is not alive
    assert ruins_reward_valid(st, st.player(1), st.tile((4, 4)), RuinsReward.Swordsman)


def test_turn_start_restores_a_polaris_climate_on_owned_land():
    """polaris.rs restore_climate (turn start): a player who does not spread takes back its own climate on owned
    land that carries a spreading tribe's (Polaris's) climate; ice keeps it."""
    st = blank_state()
    add_city(st, 1, (4, 4), capital=True)
    st.player(1).climate = int(TribeType.Imperius)
    st.tile((5, 4)).climate = int(TribeType.Polaris)
    st.tile((5, 5)).climate = int(TribeType.Polaris)
    st.tile((5, 5)).terrain = Terrain.Ice
    start_turn(st, 1)
    assert st.tile((5, 4)).climate == int(TribeType.Imperius)
    assert st.tile((5, 5)).climate == int(TribeType.Polaris)


# ---- pending choices pause the action queue ----------------------------------------------------------------------
from polygym.engine.commands import BuildCommand, CityRewardCommand, EndTurnCommand, PeaceRequestResponseCommand  # noqa: E402
from polygym.engine.enums import CityReward, ResourceType  # noqa: E402


def test_a_city_level_up_pauses_the_rest_of_the_command():
    """step.rs submit: the action stack stops while the player to move has a pending choice, and the rest runs after
    the answer. A Farm's second population waits behind the level-up its first one causes."""
    st = blank_state(techs=[TechType.Basic, TechType.Organization, TechType.Farming])
    city = add_city(st, 1, (4, 4), level=1, capital=True)
    city.improvement.population, city.improvement.xp = 1, 1
    st.player(1).currency = 20
    st.tile((5, 4)).resource = ResourceType.Crop
    g = game(st)
    g.step(BuildCommand(1, ImprovementType.Farm, (5, 4)))
    assert city.improvement.level == 2
    assert city.improvement.population == 2          # the second population is still queued
    assert st.action_stack
    g.step(CityRewardCommand(1, CityReward.Workshop, (4, 4)))
    assert city.improvement.population == 3
    assert not st.action_stack


def test_a_peace_request_pauses_the_turn_start_income():
    """step.rs submit / turns.rs start_turn: a peace request delivered at turn start is a pending choice, so the turn's
    income waits until it is answered."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    p1, p2 = st.player(1), st.player(2)
    p1.known_players.append(2)
    p2.known_players.append(1)
    p1.messages.append(DiplomacyMessage(DiplomacyMessageType.PeaceRequest, 2))
    st.current_player_index = 1                       # player 2 is to move
    st.current_turn = 3
    p1.currency = 0
    g = game(st)
    g.step(EndTurnCommand(2))                         # Nature's turn, then player 1's turn starts
    assert st.current_player.id == 1
    assert p1.currency == 0                           # income queued behind the choice
    g.step(PeaceRequestResponseCommand(1, 2, False))
    assert p1.currency == 1 + p1.handicap             # a level-1 capital's work: 1, plus the handicap


@pytest.mark.skipif(not __import__("polygym").cpp_available(), reason="needs the C++ engine")
def test_a_cpp_snapshot_taken_during_a_choice_resumes_the_paused_actions():
    """A pending choice leaves actions on the stack between decisions, so a C++ snapshot must carry them: a restored
    copy answers the choice and plays on exactly like the original."""
    import random
    from tests.parity import canonical
    e = make_engine(EngineConfig(tribes=("imperius", "bardur"), max_turns=40), backend="cpp")
    rng = random.Random(3)
    for seed in range(1, 40):
        e.reset(seed)
        for _ in range(3000):
            if e.is_terminal() or e.turn() >= 40:
                break
            if e._state.pending_triggers:
                copy = make_engine(EngineConfig(tribes=("imperius", "bardur"), max_turns=40), backend="cpp")
                copy.set_state(e.get_state())
                for _ in range(60):
                    if e.is_terminal():
                        break
                    legal = [int(a) for a in e.get_legal_actions()]
                    a = legal[rng.randrange(len(legal))]
                    e.step(a)
                    copy.step(a)
                    assert canonical(copy._state) == canonical(e._state)
                return
            legal = [int(a) for a in e.get_legal_actions()]
            e.step(legal[rng.randrange(len(legal))])
    pytest.fail("no pending choice reached")


# ---- the engine's own seeding: the same seed gives the same game ----------------------------------------------------
TRIBE_NAMES = {int(t): t.name.lower() for t in TribeType}
PRESET_NAMES = {1: "dryland", 2: "lakes", 3: "continents", 4: "archipelago", 5: "waterworld", 6: "pangea"}
MODE_NAMES = {1: "perfection", 2: "domination", 3: "glory", 4: "might"}


def assert_board_equals_reference(st, ref):
    width = ref["size"]
    wrong = []
    for i, (terrain, resource, improvement, level, climate, owner, capital_of, explorers) in enumerate(ref["tiles"]):
        t = st.tile((i % width, i // width))
        got = (int(t.terrain), int(t.resource or 0), int(t.improvement.type) if t.improvement else 0,
               t.improvement.level if t.improvement else 0, t.climate, t.owner, t.capital_of, sorted(set(t.explorers)))
        if got != (terrain, resource, improvement, level, climate, owner, capital_of, explorers):
            wrong.append(((t.x, t.y), got))
    assert not wrong, f"{len(wrong)} tiles differ, first: {wrong[:3]}"
    for p in ref["players"]:
        mine = st.player(p["id"])
        assert (mine.currency, mine.score) == (p["stars"], p["score"]), f"player {p['id']}"


@pytest.mark.parametrize("ref", REFERENCE["games"],
                         ids=[f"w{g['size']}-map{g['map']}-seed{g['seed']}" for g in REFERENCE["games"]])
def test_a_seed_gives_the_reference_engines_game(ref):
    """reset.rs + mapgen/select.rs: System.Random(seed) gives the gameplay seed, the village-name seed, then the
    candidate map seeds; the first candidate fairer than 1.01 (or the fairest of 50) is kept."""
    from polygym.engine.setup import create_game_from_seed
    settings = GameSettings(game_mode=MODES[ref["mode"]], map_preset=PRESETS[ref["map"]], map_width=ref["size"])
    st = create_game_from_seed([TribeType(t) for t in ref["tribes"]], ref["seed"], settings)
    assert_board_equals_reference(st, ref)


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_an_engine_reset_plays_the_reference_engines_game(backend):
    """EngineConfig + reset(seed) builds the game the reference engine builds from the same seed, on either backend."""
    if backend == "cpp" and not __import__("polygym").cpp_available():
        pytest.skip("needs the C++ engine")
    for ref in REFERENCE["games"][:4]:
        cfg = EngineConfig(tribes=tuple(TRIBE_NAMES[t] for t in ref["tribes"]), map_width=ref["size"],
                           map_preset=PRESET_NAMES[ref["map"]], game_mode=MODE_NAMES[ref["mode"]])
        e = make_engine(cfg, backend=backend)
        e.reset(ref["seed"])
        assert_board_equals_reference(e._state, ref)


# ---- what the harness found next ------------------------------------------------------------------------------------
from polygym.engine.commands import DestroyEmbassyCommand, HideCommand, UpgradeCommand  # noqa: E402
from polygym.engine.legal import legal_commands  # noqa: E402


def test_a_land_unit_needs_a_port_for_every_water_step():
    """movement.rs accessible: a unit that needs a port needs one for every step onto water, so a Rider on a bridge
    cannot step off it onto open water."""
    st = blank_state(techs=[TechType.Basic, TechType.Riding, TechType.Fishing])
    water_columns(st, range(4, 7))
    st.tile((4, 4)).improvement = ImprovementState(ImprovementType.Bridge, owner=0, level=0)
    add_city(st, 1, (1, 1), capital=True)
    rider = add_unit(st, 1, UnitType.Rider, (3, 4))
    options = R.move_options(st, rider)
    assert (4, 4) in options
    assert (5, 4) not in options


def boat_on_water(st, xy, owner=1, utype=UnitType.Transportship):
    st.tile(xy).terrain = Terrain.Water
    return loaded_boat_of(st, xy, owner, utype)


def loaded_boat_of(st, xy, owner, utype):
    boat = add_unit(st, owner, utype, xy)
    boat.passenger = A.new_unit(st, owner, UnitType.Warrior, xy)
    return boat


def test_a_unit_upgrades_only_in_its_own_or_a_peaceful_territory():
    """menu.rs unit actions: Upgrade is offered only on a tile the mover owns, or one a player at peace with it owns."""
    st = blank_state(techs=[TechType.Basic, TechType.Fishing, TechType.Sailing])
    add_city(st, 1, (2, 2), capital=True)
    st.player(1).currency = 50
    inside = boat_on_water(st, (3, 3))
    outside = boat_on_water(st, (6, 6))
    upgrades = {c.coords for c in legal_commands(st) if isinstance(c, UpgradeCommand)}
    assert (3, 3) in upgrades and (6, 6) not in upgrades


def test_a_growing_unit_is_not_upgraded_by_command():
    """menu.rs unit actions: a unit with Grow (a Dragon Egg) is never offered an Upgrade; it grows by itself."""
    st = blank_state(tribes=(TribeType.Elyrion, TribeType.Bardur))
    add_city(st, 1, (4, 4), capital=True)
    st.player(1).currency = 50
    add_unit(st, 1, UnitType.DragonEgg, (4, 5))
    assert not any(isinstance(c, UpgradeCommand) for c in legal_commands(st))


def test_an_upgraded_unit_is_a_new_unit_that_looks_around():
    """units.rs upgrade: the new unit keeps the old one's id, home, flags, effects and passenger (and, for a boat, its
    health) but starts unpromoted with no kills, and explores with its own sight (a Scoutship sees 2)."""
    st = blank_state(explored=False, techs=[TechType.Basic, TechType.Fishing, TechType.Sailing])
    add_city(st, 1, (2, 2), capital=True)
    own_view_only(st, 1, (2, 2), radius=1)
    st.player(1).currency = 50
    boat = boat_on_water(st, (3, 3))
    boat.promotion_level, boat.xp, boat.health = 1, 3, 60
    st.tile((3, 3)).set_explored(1)
    game(st).step(UpgradeCommand(1, UnitType.Scoutship, (3, 3)))
    u = st.tile((3, 3)).unit
    assert (u.type, u.id, u.health, u.promotion_level, u.xp) == (UnitType.Scoutship, boat.id, 60, 0, 0)
    assert u.passenger is not None and u.passenger.type == UnitType.Warrior
    assert st.tile((5, 5)).get_explored(1)


def test_hide_and_destroy_embassy_are_never_commands():
    """batch KINDS / menu.rs: the game offers no Hide command (a Cloak hides as it moves) and no Destroy Embassy
    command (embassies fall to attacks)."""
    st = blank_state(techs=[TechType.Basic, TechType.Diplomacy])
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (7, 7), capital=True)
    st.player(1).known_players.append(2)
    st.player(2).relation(1).embassy_level = 1          # player 1's embassy in player 2's capital
    add_unit(st, 1, UnitType.Cloak, (2, 2))
    commands = legal_commands(st)
    assert not any(isinstance(c, (HideCommand, DestroyEmbassyCommand)) for c in commands)


# ---- city connections (the reference engine's routes.rs) -------------------------------------------------------------------
def roads(st, tiles):
    for xy in tiles:
        st.tile(xy).has_road = True


def connect(st, pid):
    A.push(st, A.UpdateCityConnectionsAction(pid, [pid]))
    A.drain(st)


def test_a_connection_passes_from_an_unowned_road_into_its_own_territory():
    """routes.rs owners_allow: a step onto another owner's tile needs peace, but a step from an unowned tile has no
    owner to ask and is always allowed."""
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    city = add_city(st, 1, (5, 1))
    roads(st, [(2, 1), (3, 1), (4, 1)])
    assert st.tile((3, 1)).owner == 0
    connect(st, 1)
    assert city.improvement.connected_to_capital_of == 1


def test_the_connection_search_is_the_game_queue_with_its_cap():
    """routes.rs visited_from: the game's search is a first-in-first-out queue that marks a tile visited when it is
    dequeued, queues each open neighbour not yet visited on every dequeue, and stops after 10,000 dequeues. On a
    board of roads 11 wide that reaches the middle but not the far corner."""
    st = blank_state(width=11)
    add_city(st, 1, (1, 1), capital=True)
    near = add_city(st, 1, (5, 5))
    far = add_city(st, 1, (10, 10))
    for t in st.map.tiles:
        t.owner = 1
        t.has_road = True
    connect(st, 1)
    assert near.improvement.connected_to_capital_of == 1
    assert far.improvement.connected_to_capital_of == 0


def test_a_capital_connected_to_another_player_is_disconnected():
    """routes.rs update_city_connections: the capital is never one of its own connected cities, so a connection it
    kept from another owner is dropped (with its population)."""
    st = blank_state()
    add_city(st, 2, (7, 7), capital=True)
    capital = add_city(st, 1, (1, 1), capital=True)
    capital.improvement.connected_to_capital_of = 2
    capital.improvement.population = capital.improvement.xp = 1
    connect(st, 1)
    assert capital.improvement.connected_to_capital_of == 0
    assert capital.improvement.population == 0


def test_a_unit_trained_onto_an_occupied_tile_pushes_the_occupant_aside():
    """units.rs train: on an occupied tile the cost is paid and train_on_occupied queues a free Train of the
    tribe's unit after pushing the occupant to a neighbour (or killing it); an Enchant Animal on a tile a unit
    stands on still makes its Polytaur."""
    st = blank_state()
    add_city(st, 1, (4, 4), capital=True)
    old = add_unit(st, 1, UnitType.Warrior, (4, 5))
    A.push(st, A.TrainAction(1, UnitType.Warrior, (4, 5), 0))
    A.drain(st)
    new = st.tile((4, 5)).unit
    assert new is not None and new.id != old.id
    moved_to = [t.coordinates for t in st.map.tiles if t.unit is old]
    assert len(moved_to) == 1 and max(abs(moved_to[0][0] - 4), abs(moved_to[0][1] - 5)) == 1


# ---- facing (the reference engine's units.rs facing, step.rs facing_direction) ---------------------------------------------
from polygym.engine.enums import GridDirection, ImprovementType, ResourceType, TileEffect, UnitEffect  # noqa: E402
from polygym.engine.state import facing_direction  # noqa: E402


@pytest.mark.parametrize("xy, facing", [((11, 8), GridDirection.W), ((7, 7), GridDirection.SW),
                                        ((2, 2), GridDirection.NE), ((7, 1), GridDirection.N)])
def test_a_new_unit_faces_the_map_centre_by_the_weighted_best_of_eight(xy, facing):
    """units.rs facing: of the eight directions, the best dot product with the vector to the centre (w/2, h/2),
    straight ones weighted 1393 and diagonal ones 985; the first best wins, SW when none scores."""
    st = blank_state(width=14)
    A.push(st, A.TrainAction(1, UnitType.Warrior, xy, 0))
    A.drain(st)
    assert st.tile(xy).unit.direction == facing


def test_facing_a_tile_is_its_vector_when_adjacent_and_weighted_beyond():
    assert facing_direction((1, 1), (2, 2)) == GridDirection.NE
    assert facing_direction((1, 1), (1, 1)) == GridDirection.NONE
    assert facing_direction((1, 1), (4, 2)) == GridDirection.E          # sign-based would say NE


def test_an_attack_turns_both_units_by_the_weighted_best_of_eight():
    """attack.rs perform_attack: the attacker faces the target, the defender the attacker."""
    st = blank_state()
    archer = add_unit(st, 1, UnitType.Archer, (1, 1))
    target = add_unit(st, 2, UnitType.Warrior, (4, 2))
    A.push(st, A.AttackAction(1, (1, 1), (4, 2), 10))
    A.drain(st)
    assert (archer.direction, target.direction) == (GridDirection.E, GridDirection.W)


# ---- what a build does (the reference engine's economy.rs build) -----------------------------------------------------------
def test_a_canal_floods_its_tile():
    """economy.rs build: an improvement with Flood queues a Flood of its tile."""
    st = blank_state()
    add_city(st, 1, (4, 4), capital=True)
    A.push(st, A.BuildAction(1, ImprovementType.Canal, (4, 5), deduct_cost=False))
    A.drain(st)
    assert st.tile((4, 5)).has_effect(TileEffect.Flooded)


def test_a_manual_build_reveals_an_invisible_builder():
    """economy.rs build: the unit a Manual improvement spends is revealed if it was Invisible."""
    st = blank_state()
    add_city(st, 1, (4, 4), capital=True)
    cloak = add_unit(st, 1, UnitType.Cloak, (4, 5))
    cloak.add_effect(UnitEffect.Invisible)
    A.push(st, A.BuildAction(1, ImprovementType.Canal, (4, 5), deduct_cost=False))
    A.drain(st)
    assert not cloak.has_effect(UnitEffect.Invisible)


@pytest.mark.parametrize("explored, resource", [(False, ResourceType.Fruit), (True, ResourceType.Fish)])
def test_algae_replaces_a_resource_its_builder_cannot_see(explored, resource):
    """economy.rs build: a created resource is made unless the player already sees one there."""
    st = blank_state(explored=False, techs=[TechType.Basic, TechType.Fishing])
    add_city(st, 1, (4, 4), capital=True)
    tile = st.tile((7, 7))                       # outside the capital's explored area
    tile.terrain, tile.resource = Terrain.Water, ResourceType.Fish
    if explored:
        tile.set_explored(1)
    A.push(st, A.BuildAction(1, ImprovementType.Algae, (7, 7), deduct_cost=False))
    A.drain(st)
    assert tile.resource == resource


def test_a_trained_jelly_strikes_its_enemy_neighbours():
    """units.rs train: a Tentacles unit deals its area damage as it is made."""
    st = blank_state()
    st.tile((4, 4)).terrain = Terrain.Water
    enemy = add_unit(st, 2, UnitType.Warrior, (5, 4))
    A.push(st, A.TrainAction(1, UnitType.Jelly, (4, 4), 0))
    A.drain(st)
    assert enemy.health < 100


def test_infiltration_daggers_face_the_city_and_have_no_home():
    """infiltrate.rs: the daggers are trained facing the city (Train direction_target); a Dagger is Independent,
    so it has no home city."""
    from polygym.engine.commands import AttackCommand
    st = blank_state()
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (5, 5), level=3, capital=True)
    cloak = add_unit(st, 1, UnitType.Cloak, (4, 4))
    AttackCommand(1, cloak.id, (4, 4), (5, 5)).execute(st)
    A.drain(st)
    daggers = [t.unit for t in st.map.tiles if t.unit is not None and t.unit.type == UnitType.Dagger]
    assert daggers
    for d in daggers:
        assert d.home is None
        assert d.direction == facing_direction(d.coordinates, (5, 5))


# ---- infiltration (the reference engine's infiltrate.rs) -------------------------------------------------------------------
from polygym.engine.commands import AttackCommand  # noqa: E402


def infiltration(techs=(TechType.Basic,)):
    st = blank_state(techs=list(techs))
    add_city(st, 1, (1, 1), capital=True)
    city = add_city(st, 2, (5, 5), level=3, capital=True)
    cloak = add_unit(st, 1, UnitType.Cloak, (4, 5))
    return st, city, cloak


def infiltrate_now(st, cloak):
    AttackCommand(1, cloak.id, cloak.coordinates, (5, 5)).execute(st)
    A.drain(st)


def test_the_cloak_dies_first_so_its_own_tile_can_take_a_dagger():
    """infiltrate.rs infiltrate: the infiltrator is killed at once and the reward queued, so the reward's candidate
    tiles include the tile the cloak stood on."""
    st, city, cloak = infiltration()
    for xy in [(4, 4), (4, 6), (5, 4), (5, 6), (6, 4), (6, 5), (6, 6)]:
        add_unit(st, 2, UnitType.Warrior, xy)
    add_unit(st, 2, UnitType.Defender, (5, 5))
    infiltrate_now(st, cloak)
    u = st.tile((4, 5)).unit
    assert u is not None and (u.owner, u.type) == (1, UnitType.Dagger)


def test_infiltration_puts_pirates_on_free_water():
    """infiltrate.rs reward: with Water movement a free water tile is a candidate for a Pirate profile, and the dagger
    trained there embarks."""
    st, city, cloak = infiltration(techs=(TechType.Basic, TechType.Fishing))
    for xy in [(4, 4), (4, 6), (5, 4), (5, 6), (6, 4), (6, 5), (6, 6)]:
        st.tile(xy).terrain = Terrain.Water
    infiltrate_now(st, cloak)
    pirates = [t.unit for t in st.map.tiles if t.unit is not None and t.unit.type == UnitType.Pirate]
    assert pirates and all(p.owner == 1 and st.tile(p.coordinates).is_water for p in pirates)


def test_infiltration_strikes_the_city_defender():
    """infiltrate.rs reward: the city's defender takes the infiltrator's attack (a full-health profile of it)."""
    st, city, cloak = infiltration()
    defender = add_unit(st, 2, UnitType.Defender, (5, 5))
    infiltrate_now(st, cloak)
    assert defender.health < 150


def test_infiltrating_a_capital_robs_its_whole_production():
    """infiltrate.rs raw_production: a city's level plus production, less 1 unless it is its owner's capital."""
    st, city, cloak = infiltration()
    city.improvement.level, city.improvement.production = 2, 1
    before = st.player(1).currency
    infiltrate_now(st, cloak)
    assert st.player(1).currency - before == 3


# ---- tasks (the reference engine's step.rs task_completed, EnableTask, IncreaseCurrency; attack.rs convert) ----------------
from polygym.engine.enums import TaskType  # noqa: E402


def test_wealth_completes_as_soon_as_the_stars_reach_100():
    """step.rs IncreaseCurrency: the currency never drops below 0, and the Wealth task is checked on every gain."""
    st = blank_state()
    p = st.player(1)
    A.enable_task(st, p, TaskType.Wealth)
    p.currency = 99
    A.push(st, A.IncreaseCurrencyAction(1, 1))
    A.drain(st)
    assert p.get_task(TaskType.Wealth).completed


def test_a_task_is_checked_when_it_is_enabled():
    """step.rs EnableTask: a new task is evaluated at once (Trade's Wealth with 100 stars in hand completes)."""
    st = blank_state()
    p = st.player(1)
    p.currency = 120
    A.enable_task(st, p, TaskType.Wealth)
    assert p.get_task(TaskType.Wealth).completed


def test_three_conversions_complete_the_convert_task():
    """attack.rs convert: with the Convert task started, each conversion of another player's unit counts; three
    complete it. Nature's units do not count."""
    st = blank_state(tribes=(TribeType.Imperius, TribeType.Bardur))
    p = st.player(1)
    A.enable_task(st, p, TaskType.Convert)
    add_unit(st, 1, UnitType.MindBender, (3, 3))
    for k, xy in enumerate([(4, 3), (4, 4), (3, 4)]):
        add_unit(st, 2, UnitType.Warrior, xy)
        A.push(st, A.ConvertAction(1, (3, 3), xy))
        A.drain(st)
        assert p.get_task(TaskType.Convert).completed == (k == 2)


# ---- ice (the reference engine's polaris.rs break_ice_area, break_ice, freeze_area) ----------------------------------------
from polygym.engine.commands import BreakIceCommand  # noqa: E402
from polygym.engine.enums import DiplomacyRelationState  # noqa: E402


def ice(st, tiles, climate=16, skin=5):
    for xy in tiles:
        t = st.tile(xy)
        t.terrain, t.climate, t.skin = Terrain.Ice, climate, skin


def test_breaking_ice_also_breaks_the_breakers_own_tile():
    """polaris.rs break_ice_area: the sorted area includes its centre, so a swimmer standing on ice breaks it too."""
    st = blank_state()
    ice(st, [(3, 3), (4, 3)])
    add_unit(st, 1, UnitType.Amphibian, (3, 3))
    BreakIceCommand(1, (3, 3)).execute(st)
    A.drain(st)
    assert st.tile((3, 3)).terrain != Terrain.Ice and st.tile((4, 3)).terrain != Terrain.Ice


def test_broken_ice_keeps_its_climate_and_takes_the_default_skin():
    """polaris.rs break_ice: Ocean, or Water beside Field, Mountain or Forest; the skin goes back to 0."""
    st = blank_state()
    ice(st, [(3, 3)])
    A.push(st, A.BreakIceAction(1, (3, 3)))
    A.drain(st)
    t = st.tile((3, 3))
    assert (t.terrain, t.climate, t.skin) == (Terrain.Water, 16, 0)


def test_ice_beside_only_wetland_breaks_into_ocean():
    st = blank_state()
    for xy in [(2, 3), (4, 3), (3, 2), (3, 4)]:
        st.tile(xy).terrain = Terrain.Wetland
    ice(st, [(3, 3)])
    A.push(st, A.BreakIceAction(1, (3, 3)))
    A.drain(st)
    assert st.tile((3, 3)).terrain == Terrain.Ocean


def test_a_break_waits_for_breakable_ice_when_it_runs():
    """polaris.rs break_ice: the ice breaks only if it is still breakable (no land unit standing on it)."""
    st = blank_state()
    ice(st, [(3, 3)])
    add_unit(st, 1, UnitType.Warrior, (3, 3))
    A.push(st, A.BreakIceAction(1, (3, 3)))
    A.drain(st)
    assert st.tile((3, 3)).terrain == Terrain.Ice


def test_freezing_an_area_freezes_unseen_enemies_but_not_players_in_cool_down():
    """polaris.rs freeze_area: FreezeUnit on any unit there, seen or not, unless it is the actor's or its owner is at
    peace or in cool-down with the actor."""
    st = blank_state(tribes=(TribeType.Polaris, TribeType.Bardur, TribeType.Imperius))
    cloak = add_unit(st, 2, UnitType.Cloak, (4, 3))
    cloak.add_effect(UnitEffect.Invisible)
    cooled = add_unit(st, 3, UnitType.Warrior, (2, 3))
    st.player(1).relation(3).state = DiplomacyRelationState.CoolDown
    A.push(st, A.FreezeAreaAction(1, (3, 3), 1, True, False))
    A.drain(st)
    assert cloak.has_effect(UnitEffect.Frozen)
    assert not cooled.has_effect(UnitEffect.Frozen)


# ---- moves (the reference engine's step.rs move_action) --------------------------------------------------------------------
def test_entering_another_players_city_is_an_attack_on_its_owner():
    """step.rs move_action: a unit that ends on another player's city starts the attack diplomacy with its owner:
    both players' embassies with each other fall and the attack turns are written."""
    st = blank_state(techs=[TechType.Basic, TechType.Diplomacy])
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (5, 5), capital=True)
    st.player(2).relation(1).embassy_level = 1
    st.current_turn = 7
    w = add_unit(st, 1, UnitType.Warrior, (4, 5))
    A.push(st, A.MoveAction(1, w.id, [(4, 5), (5, 5)]))
    A.drain(st)
    assert st.player(2).relation(1).embassy_level == 0
    assert st.player(1).relation(2).last_attack_turn == 7


def test_a_tentacles_unit_strikes_its_neighbours_whenever_it_moves():
    """step.rs move_action: Stomp or Tentacles deals area damage after any move but a push."""
    st = blank_state()
    for xy in [(3, 3), (4, 3)]:
        st.tile(xy).terrain = Terrain.Water
    jelly = add_unit(st, 1, UnitType.Jelly, (3, 3))
    enemy = add_unit(st, 2, UnitType.Warrior, (5, 3))
    A.push(st, A.MoveAction(1, jelly.id, [(3, 3), (4, 3)]))
    A.drain(st)
    assert enemy.health < 100


# ---- embassies (the reference engine's step.rs EstablishEmbassy) -----------------------------------------------------------
from polygym.engine.commands import EstablishEmbassyCommand  # noqa: E402


def embassy_game():
    st = blank_state(explored=False, techs=[TechType.Basic, TechType.Diplomacy])
    add_city(st, 1, (1, 1), capital=True)
    add_city(st, 2, (6, 6), capital=True)
    st.player(1).known_players.append(2)
    st.player(1).currency = 10
    return st


def test_an_embassy_makes_its_host_meet_the_builder():
    """step.rs EstablishEmbassy command: a Meet of the host with the builder goes on top (it runs first), so a host
    that did not know the builder meets it, with the first-meeting stars."""
    st = embassy_game()
    host = st.player(2)
    before = host.currency
    EstablishEmbassyCommand(1, 2).execute(st)
    A.drain(st)
    assert host.knows(1) and host.currency > before


def test_an_embassy_explores_around_the_host_capital_but_not_the_capital():
    """step.rs EstablishEmbassy action: the builder explores the eight tiles around the host's original capital."""
    st = embassy_game()
    EstablishEmbassyCommand(1, 2).execute(st)
    A.drain(st)
    around = [(x, y) for x in (5, 6, 7) for y in (5, 6, 7) if (x, y) != (6, 6)]
    assert all(st.tile(xy).get_explored(1) for xy in around)
    assert not st.tile((6, 6)).get_explored(1)


# ---- the score limit (the reference engine's step.rs add_score) ------------------------------------------------------------
from polygym.engine.enums import GameStateState  # noqa: E402


def test_reaching_the_score_limit_ends_the_match_at_once():
    """step.rs add_score: when a score added reaches the score limit while the match is on and the match is decided,
    GameOver follows for the scorer."""
    st = blank_state()
    st.settings.rules.score_limit = 10000
    st.state = GameStateState.Started
    st.player(1).score = 9990
    A.push(st, A.IncreaseScoreAction(1, 20))
    A.drain(st)
    assert st.state == GameStateState.FinalTurn and st.winner_id == 1


def test_an_adjacency_requirement_counts_only_neighbours_of_the_same_owner():
    """menu.rs adjacency: a neighbour of another owner never meets a requirement, terrain included (a Sanctuary
    needs a forest of its own owner beside it)."""
    from polygym.engine.gamedata import DATA
    st = blank_state()
    add_city(st, 1, (2, 2), capital=True)          # owns (1..3, 1..3)
    site = st.tile((3, 2))
    forest = st.tile((4, 2))
    forest.terrain = Terrain.Forest
    assert forest.owner == 0
    data = DATA.improvements[ImprovementType.Sanctuary]
    assert not R.meets_adjacency_requirement(st, site, data.adjacency_requirements)
    forest.owner = 1
    assert R.meets_adjacency_requirement(st, site, data.adjacency_requirements)


def test_an_ice_bank_counts_polaris_land_as_well_as_ice():
    """polaris.rs ice_bank_level: one level per 20 tiles that are ice, or land (not water) of the Polaris climate."""
    st = blank_state(tribes=(TribeType.Polaris, TribeType.Bardur))
    add_city(st, 1, (4, 4), capital=True)
    bank = st.tile((4, 5))
    bank.improvement = ImprovementState(ImprovementType.IceBank, owner=1, level=0)
    land = [t for t in st.map.tiles if t.is_land][:20]
    for t in land:
        t.climate = int(TribeType.Polaris)
    assert R.calculate_improvement_level(st, bank) == 1



# ---- disembarking (the reference engine's units.rs disembark) --------------------------------------------------------------
def test_a_passenger_comes_ashore_with_the_boats_effects():
    """units.rs embark/disembark: the vehicle takes the passenger's effect list itself, so an effect the boat gained
    (a Cloak boat hidden as it moved) is the passenger's when it lands."""
    st = blank_state()
    st.tile((3, 3)).terrain = Terrain.Water
    boat = loaded_boat_of(st, (3, 3), 1, UnitType.Transportship)
    boat.add_effect(UnitEffect.Invisible)
    A.push(st, A.DisembarkAction(1, (3, 3)))
    A.drain(st)
    assert st.tile((3, 3)).unit.has_effect(UnitEffect.Invisible)


def test_an_egg_older_than_two_turns_comes_ashore_grown():
    """units.rs disembark: a Grow passenger older than two turns is upgraded to the first next stage its owner can
    train."""
    st = blank_state(tribes=(TribeType.Elyrion, TribeType.Bardur))
    st.tile((3, 3)).terrain = Terrain.Water
    boat = add_unit(st, 1, UnitType.Transportship, (3, 3))
    boat.passenger = A.new_unit(st, 1, UnitType.DragonEgg, (3, 3))
    st.current_turn = 5
    boat.passenger.created_turn = 2
    A.push(st, A.DisembarkAction(1, (3, 3)))
    A.drain(st)
    assert st.tile((3, 3)).unit.type == UnitType.BabyDragon


def test_clearing_algae_spends_the_unit_and_its_double_ready_and_boost():
    """aquarion.rs clear_tile_effect with units.rs make_exhausted: the clearing unit is spent and loses DoubleReady
    and Boosted; a cleared Flood leaves Swamped alone."""
    st = blank_state()
    t = st.tile((3, 3))
    t.terrain = Terrain.Water
    t.add_effect(TileEffect.Algae)
    u = add_unit(st, 1, UnitType.Amphibian, (3, 3))
    u.add_effect(UnitEffect.DoubleReady)
    u.add_effect(UnitEffect.Boosted)
    A.push(st, A.ClearTileEffectAction(1, (3, 3), TileEffect.Algae))
    A.drain(st)
    assert u.moved and u.attacked
    assert not u.has_effect(UnitEffect.DoubleReady) and not u.has_effect(UnitEffect.Boosted)


# ---- healing others (the reference engine's step.rs MoveEffect::HealOthers, TurnEffect::Heal) ------------------------------
def test_healing_others_heals_each_neighbour_by_40():
    """step.rs MoveEffect::HealOthers: a Heal of fixed 40 on each heal option, whatever the territory."""
    st = blank_state()
    friend = add_unit(st, 1, UnitType.Warrior, (4, 4))
    friend.health = 30
    assert st.tile((4, 4)).owner == 0
    A.push(st, A.HealOthersAction(1, (3, 4)))
    A.drain(st)
    assert friend.health == 70


# ---- exploring (the reference engine's explore.rs explore_from) ------------------------------------------------------------
def test_a_move_queues_its_exploring_as_explore_actions():
    """explore.rs explore_from: an Explore action per unexplored tile of the sorted area, from its far end, so a
    tile is explored (and scored) only when its action runs; a pending choice can leave them waiting."""
    st = blank_state(explored=False)
    w = add_unit(st, 1, UnitType.Warrior, (4, 4))
    st.tile((4, 4)).set_explored(1)
    A.MoveAction(1, w.id, [(4, 4), (5, 4)]).execute(st)
    assert not st.tile((6, 4)).get_explored(1)
    assert any(isinstance(a, A.ExploreAction) and a.coords == (6, 4) for a in st.action_stack)
    A.drain(st)
    assert st.tile((6, 4)).get_explored(1)
    st.action_stack.clear()
    A.explore_from_tile(st, 1, st.tile((1, 7)), 1, True)
    assert [a.coords for a in st.action_stack][-1] == (1, 7)          # the centre is queued last: it runs first


def test_a_wetland_unit_may_enter_a_flooded_forest():
    """movement.rs accessible: a flooded or algae tile is wet for movement, a forest included (only a build's
    wetland requirement leaves forests out), so a Shark may enter a flooded forest."""
    st = blank_state(tribes=(TribeType.Aquarion, TribeType.Bardur))
    st.tile((3, 3)).terrain = Terrain.Water
    forest = st.tile((4, 3))
    forest.terrain = Terrain.Forest
    forest.add_effect(TileEffect.Flooded)
    shark = add_unit(st, 1, UnitType.Shark, (3, 3))
    assert R.is_tile_accessible(st, forest, st.tile((3, 3)), R.settings_for_unit(st, shark))


# ---- ruins (the reference engine's ruins.rs) -------------------------------------------------------------------------------
from polygym.engine.commands import ExamineRuinsCommand  # noqa: E402
from polygym.engine.enums import RuinsReward  # noqa: E402


def test_an_invisible_unit_examining_ruins_is_revealed():
    """ruins.rs examine_command: a Reveal goes on top of the Ruins action when the examining unit is invisible."""
    st = blank_state()
    st.tile((4, 4)).improvement = ImprovementState(ImprovementType.Ruin, owner=0, level=0)
    cloak = add_unit(st, 1, UnitType.Cloak, (4, 4))
    cloak.add_effect(UnitEffect.Invisible)
    ExamineRuinsCommand(1, (4, 4)).execute(st)
    A.drain(st)
    assert not cloak.has_effect(UnitEffect.Invisible)


def test_a_lost_city_floods_only_its_four_cardinal_neighbours():
    """ruins.rs lost_city: the tiles across from the city (not the diagonal ones) become water, unless ice."""
    st = blank_state(width=11, tribes=(TribeType.Aquarion, TribeType.Bardur))
    for t in st.map.tiles:
        t.terrain = Terrain.Ocean
    st.tile((4, 4)).terrain = Terrain.Field          # a diagonal neighbour that must stay land
    A.push(st, A.ExamineRuinsAction(1, (5, 5), RuinsReward.City))
    A.drain(st)
    assert all(st.tile(xy).terrain == Terrain.Water for xy in [(5, 4), (5, 6), (4, 5), (6, 5)])
    assert st.tile((4, 4)).terrain == Terrain.Field and st.tile((6, 6)).terrain == Terrain.Ocean
    assert st.tile((5, 5)).is_city


# ---- disbanding (the reference engine's step.rs disband) -------------------------------------------------------------------
def test_disbanding_a_tentacles_unit_clears_its_tentacle_zone():
    """step.rs disband: a Tentacles unit's tentacle tiles are refreshed when it goes."""
    st = blank_state()
    st.tile((4, 4)).terrain = Terrain.Water
    add_unit(st, 1, UnitType.Jelly, (4, 4))
    A.update_tentacles(st)
    assert st.tile((5, 4)).has_effect(TileEffect.Tentacle)
    A.push(st, A.DisbandUnitAction(1, (4, 4)))
    A.drain(st)
    assert not st.tile((5, 4)).has_effect(TileEffect.Tentacle)


def test_disbanding_a_chain_head_disbands_its_follower():
    """step.rs disband: the follower is disbanded too (paid), and a leader lets the unit go."""
    st = blank_state(tribes=(TribeType.Cymanti, TribeType.Bardur))
    head = add_unit(st, 1, UnitType.Centipede, (4, 4))
    body = add_unit(st, 1, UnitType.Segment, (4, 5))
    head.follower, body.leader = body.id, head.id
    A.push(st, A.DisbandUnitAction(1, (4, 4)))
    A.drain(st)
    assert st.tile((4, 4)).unit is None and st.tile((4, 5)).unit is None


def test_an_embassy_earns_nothing_while_another_players_unit_holds_the_capital():
    """turns.rs player_work: a player's embassy income from a foreign capital stops while a unit of anyone but the
    capital's owner (Nature aside) stands on it."""
    st = blank_state(tribes=(TribeType.Imperius, TribeType.Bardur, TribeType.Oumaji))
    add_city(st, 2, (6, 6), capital=True)
    st.player(2).relation(1).embassy_level = 1
    cap = st.tile((6, 6))
    assert R.calculate_work_foreign(st, cap, st.player(1)) > 0
    add_unit(st, 3, UnitType.Warrior, (6, 6))
    assert R.calculate_work_foreign(st, cap, st.player(1)) == 0


def test_an_eaten_victim_grows_a_segment_with_no_home_that_explores():
    """linked.rs eat: the Segment is made like any new unit (a home only on a city tile), linked behind the eater,
    explores around it and scores."""
    st = blank_state(explored=False, tribes=(TribeType.Cymanti, TribeType.Bardur))
    head = add_unit(st, 1, UnitType.Centipede, (4, 4), home=(1, 1))
    head.direction = GridDirection.E
    for t in st.area((4, 4), 1, True, True):
        t.set_explored(1)
    A.push(st, A.EatAction(1, head.id))
    A.drain(st)
    seg = st.tile((3, 4)).unit                     # opposite of facing East
    assert seg is not None and seg.type == UnitType.Segment and seg.leader == head.id
    assert seg.home is None
    assert st.tile((2, 4)).get_explored(1)


def test_a_converting_unit_still_strikes_before_it_converts():
    """attack.rs attack_command: a Convert attacker queues the Convert and then the rest of the attack, so the target
    takes the hit first and joins the attacker wounded (a Cymanti Shaman)."""
    st = blank_state(tribes=(TribeType.Cymanti, TribeType.Bardur))
    shaman = add_unit(st, 1, UnitType.Shaman, (3, 4))
    warrior = add_unit(st, 2, UnitType.Warrior, (4, 5))
    AttackCommand(1, shaman.id, (3, 4), (4, 5)).execute(st)
    A.drain(st)
    assert warrior.owner == 1 and warrior.health < 100


# ---- attack targets (the reference engine's attack.rs options_at) ----------------------------------------------------------
def test_an_infiltrator_cannot_target_a_city_of_a_player_in_cool_down():
    """attack.rs options_at: a city target is refused at peace, captured, robbed, or in cool-down (unless diplomacy is
    ignored)."""
    st = blank_state()
    add_city(st, 2, (5, 4), capital=True)
    cloak = add_unit(st, 1, UnitType.Cloak, (5, 3))
    st.player(1).relation(2).state = DiplomacyRelationState.CoolDown
    assert (5, 4) not in R.attack_options(st, cloak)
    assert (5, 4) in R.attack_options(st, cloak, ignore_diplomacy=True)


def test_a_drench_unit_may_still_target_units_on_tiles_it_cannot_flood():
    """attack.rs options_at: Drench adds the floodable tiles; any other tile still offers its enemy unit."""
    st = blank_state(tribes=(TribeType.Aquarion, TribeType.Bardur))
    st.tile((4, 4)).terrain = Terrain.Water
    aquapult = add_unit(st, 1, UnitType.Aquapult, (3, 4))
    boat = loaded_boat_of(st, (4, 4), 2, UnitType.Transportship)
    assert (4, 4) in R.attack_options(st, aquapult)


def test_a_unit_of_a_player_in_cool_down_is_not_freezable():
    """polaris.rs freezable / at_peace: a visible unit makes its tile freezable unless it is the actor's or its owner is
    at peace or in cool-down with the actor."""
    st = blank_state(tribes=(TribeType.Polaris, TribeType.Bardur))
    p = st.player(1)
    for t in st.map.tiles:
        t.climate, t.skin = p.climate, p.skin
    add_unit(st, 2, UnitType.Catapult, (4, 2))
    p.relation(2).state = DiplomacyRelationState.CoolDown
    assert not R.is_freezable(st, st.tile((4, 2)), p)


def test_drenching_a_tile_with_a_friendly_unit_still_floods_it():
    """attack.rs attack_command: a defender of the attacker's own (or at peace) is not fought, but the attack still
    runs with no damage, so a Drench floods the tile; no attack diplomacy is written."""
    st = blank_state(tribes=(TribeType.Aquarion, TribeType.Bardur))
    st.tile((2, 1)).terrain = Terrain.Water
    aquapult = add_unit(st, 1, UnitType.Aquapult, (2, 1))
    friend = add_unit(st, 1, UnitType.Warrior, (2, 3))
    AttackCommand(1, aquapult.id, (2, 1), (2, 3)).execute(st)
    A.drain(st)
    assert st.tile((2, 3)).has_effect(TileEffect.Flooded)
    assert friend.health == 100
