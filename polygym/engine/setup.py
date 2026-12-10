"""Match setup: GameStateUtils.CreateLocalGame + StartMatchCommand (spec 01 §8, spec 09 §8).

A gym needs two seeds (spec 09 §7): `map_seed` feeds MapGenerator.GenerateInternal (System.Random) and
`seed` becomes GameState.Seed (the XXHash behind RandomHash). The game's own fairness loop draws map seeds
from a crypto RNG, so it is not reproduced; pass the map seed you want.
"""
import math
from typing import List, Optional, Sequence

from . import actions as A
from . import rules as R
from .enums import (NATURE_PLAYER_ID, GameMode, GameStateState, ImprovementType, MapPreset, ResourceType, Terrain,
                    TileEffect, TribeType)
from .gamedata import DATA
from .mapgen import MapGen, Settings as MapSettings
from .state import GameSettings, GameState, ImprovementState, MapData, PlayerState, TileData


def minimum_map_size(player_count: int) -> int:
    """MapDataExtensions.GetMinimumMapSize: clamp(ceil(sqrt(p)) * 3 + 2, 11, 30)."""
    return min(30, max(11, math.ceil(math.sqrt(player_count)) * 3 + 2))


def _improvement_from_mapgen(imp, owner):
    from .mapgen import CITY, LIGHTHOUSE
    t = ImprovementType(imp.type)
    return ImprovementState(type=t, owner=owner, founder=owner, level=imp.level, founded=imp.founded,
                            border_size=imp.borderSize, production=imp.production, name=imp.name,
                            base_score=DATA.improvements[t].score_reward if t not in (ImprovementType.City,) else 0)


def create_game(tribes: Sequence[TribeType], map_seed: int, seed: int = 0, settings: Optional[GameSettings] = None,
                handicaps: Optional[Sequence[int]] = None) -> GameState:
    """Build a started game. Every seat is agent-controlled (AutoPlay = false, spec 09 §6)."""
    settings = settings or GameSettings()
    state = GameState(settings, seed=seed)
    handicaps = list(handicaps) if handicaps is not None else [0] * len(tribes)
    for i, tribe in enumerate(tribes):
        td = DATA.tribes[TribeType(tribe)]
        state.players.append(PlayerState(id=i + 1, tribe=TribeType(tribe), auto_play=False, climate=td.climate,
                                         handicap=handicaps[i]))
    state.players.append(PlayerState(id=NATURE_PLAYER_ID, tribe=TribeType.Nature, auto_play=True,
                                     climate=int(TribeType.Nature), handicap=settings.handicap))
    width = max(settings.map_width, minimum_map_size(state.player_count))

    preset = MapPreset(settings.map_preset).name if settings.map_preset != MapPreset(0) else "Continents"
    gen_players = [(DATA.tribes[p.tribe].key, p.climate, 0) for p in state.players if p.id != NATURE_PLAYER_ID]
    gen = MapGen(map_seed, width, gen_players, MapSettings.preset(preset), DATA.raw).generate(preset)

    tiles = []
    for gt in gen.tiles:
        t = TileData(x=gt.x, y=gt.y, terrain=Terrain(gt.terrain), climate=gt.climate, skin=gt.skin,
                     effects=[TileEffect(e) for e in gt.effects], altitude=gt.altitude, owner=0,
                     capital_of=gt.capitalOf, resource=ResourceType(gt.resource) if gt.resource else None)
        if gt.improvement is not None:
            t.improvement = _improvement_from_mapgen(gt.improvement, 0)
        tiles.append(t)
    state.map = MapData(width, width, tiles)

    # SetTileAsCapital (spec 01 §8.2): ownership, RuleArea(shouldUseActions=false) and a radius-2 reveal.
    for gp, p in zip(gen.players, [p for p in state.players if p.id != NATURE_PLAYER_ID]):
        p.start_tile = tuple(gp["startTile"])
        cap = state.tile(p.start_tile)
        cap.capital_of = p.id
        cap.improvement.owner = p.id
        cap.improvement.founder = p.id
        p.cities = 0
        A.rule_area(state, p.id, cap, use_actions=False)
        A.explore_from_tile(state, p.id, cap, 2, use_actions=False)

    # CreateLocalGame step 6: starting stars and the starting unit (can act on turn 0).
    for p in state.players:
        if p.id == NATURE_PLAYER_ID:
            continue
        td = DATA.tribes[p.tribe]
        p.currency = td.starting_stars
        cap = state.tile(p.start_tile)
        u = A.train_unit(state, p.id, td.starting_unit, cap, home=p.start_tile)
        u.moved = u.attacked = False
        A.add_score(state, p.id, R.unit_score(state, u))

    # StartMatchAction.ExecuteDefault (v > 99): starting techs at cost 0, then State = Started.
    for p in state.players:
        if p.id == NATURE_PLAYER_ID:
            continue
        for tech in DATA.tribes[p.tribe].starting_tech:
            A.learn_tech(state, p, tech, 0, use_actions=False)
    state.action_stack.clear()
    state.flag_update_routes = False
    state.state = GameStateState.Started
    state.current_turn = 0
    state.current_player_index = 0
    return state
