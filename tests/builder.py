"""Hand-built positions for rule tests: an all-Field map, fully explored, with explicit cities and units."""
from polygym.engine import actions as A
from polygym.engine.enums import (NATURE_PLAYER_ID, GameStateState, ImprovementType, TechType, Terrain, TribeType,
                           UnitType)
from polygym.engine.game import Game
from polygym.engine.gamedata import DATA
from polygym.engine.state import GameSettings, GameState, ImprovementState, MapData, PlayerState, TileData


def blank_state(width=9, tribes=(TribeType.Imperius, TribeType.Bardur), techs=None, settings=None, explored=True):
    st = GameState(settings or GameSettings(), seed=1234)
    for i, t in enumerate(tribes):
        p = PlayerState(id=i + 1, tribe=t, climate=DATA.tribes[t].climate)
        p.available_tech = list(techs) if techs is not None else list(DATA.tribes[t].starting_tech)
        st.players.append(p)
    st.players.append(PlayerState(id=NATURE_PLAYER_ID, tribe=TribeType.Nature, auto_play=True))
    tiles = [TileData(x=i % width, y=i // width, terrain=Terrain.Field, altitude=1) for i in range(width * width)]
    if explored:
        for t in tiles:
            t.explorers = [p.id for p in st.players if p.id != NATURE_PLAYER_ID]
    st.map = MapData(width, width, tiles)
    st.state = GameStateState.Started
    return st


def add_city(st, owner, xy, level=1, capital=False, border=1):
    t = st.tile(xy)
    t.improvement = ImprovementState(type=ImprovementType.City, owner=owner, founder=owner, level=level,
                                     border_size=border)
    if capital:
        t.capital_of = owner
        st.player(owner).start_tile = xy
    if owner:
        A.rule_area(st, owner, t, use_actions=False)
    return t


def add_unit(st, owner, utype, xy, fresh=True, home=None):
    t = st.tile(xy)
    u = A.new_unit(st, owner, utype, xy, home=home)
    if DATA.units[utype].is_vehicle and u.passenger is None:
        pass
    if fresh:
        u.moved = u.attacked = False
    t.unit = u
    return u


def game(st):
    return Game(st)
