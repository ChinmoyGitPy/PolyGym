"""Match setup: GameStateUtils.CreateLocalGame + StartMatchCommand (spec 01 §8, spec 09 §8).

`create_game_from_seed(tribes, seed)` builds the game the reference engine builds from the same seed (reset.rs):
System.Random(seed) draws the gameplay seed (GameState.Seed, the XXHash behind RandomHash), the village-name seed,
then the candidate map seeds of the game's fairness loop (mapgen/select.rs), which keeps the first candidate
fairer than the limit, or the fairest. `create_game(tribes, map_seed, seed)` builds from an explicit map seed and
gameplay seed instead.
"""
import heapq
import math
from typing import List, Optional, Sequence

from . import actions as A
from . import rules as R
from .enums import (NATURE_PLAYER_ID, GameMode, GameStateState, ImprovementType, MapPreset, ResourceType, Terrain,
                    TileEffect, TribeType)
from .gamedata import DATA
from .mapgen import MapGen, Settings as MapSettings
from .primitives import F32, DotNetRandom
from .state import GameSettings, GameState, ImprovementState, MapData, PlayerState, TileData


PLAYER_DEFAULT_HANDICAP = 1         # PlayerState's default handicap: a seat's capital earns one extra star


def _unexplore_map_corners(state):
    """The map generator's last step (the reference engine's candidate.rs `populate`): no one has explored the four map
    corners, where the lighthouses stand, so a lighthouse is always discovered in play (with its reward). Undoes a
    capital's starting reveal of a corner: the tile, its exploration score and the lighthouse task it started."""
    from .enums import TaskType
    w, h = state.map.width, state.map.height
    for c in ((0, 0), (0, h - 1), (w - 1, 0), (w - 1, h - 1)):
        t = state.tile(c)
        for pid in list(t.explorers):
            t.explorers.remove(pid)
            p = state.player(pid)
            if p is not None:
                p.score -= R.EXPLORE_VALUE
                p.tasks = [k for k in p.tasks if k.type != TaskType.ExploreLighthouses]


# ---- the fairness loop (the reference engine mapgen/select.rs) -----------------------------------------------------------
def _turf_score(look, width, cost):
    """select.rs turf_score, in float32: a city near the capital is worth most, a ruin a little, land a bonus."""
    water, mountain, land, city, ruin = look
    factor = F32(F32(F32(cost) - F32(3.0)) / F32(F32(F32(width) * F32(0.8)) - F32(3.0)))
    factor = F32(min(max(float(factor), 0.0), 1.0))
    if city:
        score = F32(F32(F32(F32(-90.0) * factor) + F32(100.0)) + F32(0.1))
        if cost == 3:
            score = F32(score + F32(40.0))
        elif cost == 4:
            score = F32(score + F32(20.0))
    elif ruin:
        score = F32(F32(F32(F32(-3.0) * factor) + F32(5.0)) + F32(0.1))
        if cost < 5:
            score = F32(score + F32(5.0))
    else:
        score = F32(0.1)
    if land:
        score = F32(score + F32(F32(1.5) - factor))
    return score


def map_inequality(gen, width, starts):
    """select.rs inequality: every tile goes to the capital that reaches it most cheaply (mountain 4, land 1, water
    from water 4, from land 1000, from a city 8 at a capital or 16), each player scores its tiles; the result is the
    richest player's score over the poorest's."""
    from .mapgen import CITY, RUIN
    look = []
    for t in gen.tiles:
        imp = t.improvement.type if t.improvement is not None else 0
        look.append((t.terrain in (1, 2), t.terrain == 4, 3 <= t.terrain <= 6, imp == CITY, imp == RUIN))
    n = len(gen.tiles)
    seats = len(starts)
    scores = [F32(0.0)] * seats
    visited = [False] * n
    entry = [None] * n            # (cost, seat, order added)
    waiting = []
    added = 0
    start_set = set(starts)

    def expand(index, seat, cost):
        nonlocal added
        origin = look[index]
        cx, cy = index % width, index // width
        for x in range(cx - 1, cx + 2):
            for y in range(cy - 1, cy + 2):
                if not (0 <= x < width and 0 <= y < width):
                    continue
                i = y * width + x
                if visited[i] or i == index:
                    continue
                target = look[i]
                if target[1]:
                    step = 4
                elif not target[0]:
                    step = 1
                elif origin[0]:
                    step = 4
                elif not origin[3]:
                    step = 1000
                elif (cx, cy) in start_set:
                    step = 8
                else:
                    step = 16
                nxt = (cost + step, seat)
                e = entry[i]
                if e is not None:
                    if nxt < (e[0], e[1]):
                        if nxt[0] < e[0]:
                            heapq.heappush(waiting, (nxt[0], e[2], i))
                        entry[i] = (nxt[0], nxt[1], e[2])
                else:
                    entry[i] = (nxt[0], nxt[1], added)
                    heapq.heappush(waiting, (nxt[0], added, i))
                    added += 1

    for seat, (sx, sy) in enumerate(starts):
        i = sy * width + sx
        visited[i] = True
        scores[seat] = _turf_score(look[i], width, 0)
        expand(i, seat, 0)
    while waiting:
        cost, _, i = heapq.heappop(waiting)
        e = entry[i]
        if e is None or e[0] != cost:
            continue
        entry[i] = None
        visited[i] = True
        scores[e[1]] = F32(scores[e[1]] + _turf_score(look[i], width, cost))
        expand(i, e[1], cost)
    if not all(visited):
        raise RuntimeError("fairness did not visit every tile")
    lowest, highest = min(scores), max(scores)
    return F32(highest / (lowest if lowest > 0.0 else F32(0.001)))


def select_map(next_seed, width, gen_players, preset):
    """select.rs select: draw candidates until one is fairer than the limit or the iterations run out, and keep the
    fairest. Returns (map seed, generated map)."""
    settings = MapSettings.preset(preset)
    limit, best_score, best = settings.equalityIterations, None, None
    retries = 0 if limit == 1 else 15
    attempts, last = 0, None
    while attempts < limit:
        seed = next_seed()
        gen = MapGen(seed, width, gen_players, MapSettings.preset(preset), DATA.raw).generate(preset)
        last = (seed, gen)
        attempts += 1
        score = map_inequality(gen, width, [tuple(p["startTile"]) for p in gen.players])
        if score >= -999.0:
            if best_score is None or score < best_score:
                best, best_score = last, score
            if score < F32(settings.equalityLimit):
                best = last
                break
        else:
            retries -= 1
            if retries > 0:
                limit += 1
    return last if limit == 1 else best


def create_game_from_seed(tribes: Sequence[TribeType], seed: int, settings: Optional[GameSettings] = None,
                          handicaps: Optional[Sequence[int]] = None) -> GameState:
    """The game the reference engine's reset.rs builds from `seed`: System.Random(seed) gives the gameplay seed, the
    village-name seed (names are not modelled), then the fairness loop's candidate map seeds."""
    r = DotNetRandom(int(seed))
    gameplay, _village = r.next(), r.next()
    return create_game(tribes, None, gameplay, settings, handicaps, next_map_seed=r.next)


def minimum_map_size(player_count: int) -> int:
    """MapDataExtensions.GetMinimumMapSize: clamp(ceil(sqrt(p)) * 3 + 2, 11, 30)."""
    return min(30, max(11, math.ceil(math.sqrt(player_count)) * 3 + 2))


def _improvement_from_mapgen(imp, owner):
    from .mapgen import CITY, LIGHTHOUSE
    t = ImprovementType(imp.type)
    return ImprovementState(type=t, owner=owner, founder=owner, level=imp.level, founded=imp.founded,
                            border_size=imp.borderSize, production=imp.production, name=imp.name,
                            base_score=DATA.improvements[t].score_reward if t not in (ImprovementType.City,) else 0)


def create_game(tribes: Sequence[TribeType], map_seed: Optional[int], seed: int = 0,
                settings: Optional[GameSettings] = None, handicaps: Optional[Sequence[int]] = None,
                next_map_seed=None) -> GameState:
    """Build a started game. Every seat is agent-controlled (AutoPlay = false, spec 09 §6)."""
    settings = settings or GameSettings()
    state = GameState(settings, seed=seed)
    # A player's climate is its tribe id, Nature's 0 (the reference engine's reset.rs / candidate.rs player_climate); every
    # seat starts with the player default handicap, 1, which CalculateWork adds at the capital.
    handicaps = list(handicaps) if handicaps is not None else [PLAYER_DEFAULT_HANDICAP] * len(tribes)
    for i, tribe in enumerate(tribes):
        state.players.append(PlayerState(id=i + 1, tribe=TribeType(tribe), auto_play=False, climate=int(tribe),
                                         handicap=handicaps[i]))
    state.players.append(PlayerState(id=NATURE_PLAYER_ID, tribe=TribeType.Nature, auto_play=True,
                                     climate=0, handicap=settings.handicap))
    width = max(settings.map_width, minimum_map_size(state.player_count))

    preset = MapPreset(settings.map_preset).name if settings.map_preset != MapPreset(0) else "Continents"
    gen_players = [(DATA.tribes[p.tribe].key, p.climate, 0) for p in state.players if p.id != NATURE_PLAYER_ID]
    if next_map_seed is not None:            # the fairness loop picks the map from the candidates it draws
        map_seed, gen = select_map(next_map_seed, width, gen_players, preset)
    else:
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
    _unexplore_map_corners(state)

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

    # StartMatchAction.ExecuteDefault (v > 99): every player, Nature included, learns its tribe's starting techs at
    # cost 0 (with their score: Nature's Climbing gives it 100), then State = Started.
    for p in state.players:
        for tech in DATA.tribes[p.tribe].starting_tech:
            A.learn_tech(state, p, tech, 0, use_actions=False)
    state.action_stack.clear()
    state.flag_update_routes = False
    state.state = GameStateState.Started
    state.current_turn = 0
    state.current_player_index = 0
    return state
