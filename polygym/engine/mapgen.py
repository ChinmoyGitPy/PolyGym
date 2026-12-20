"""
Reference port of MapGenerator.GenerateInternal (libil2cpp.so 0x027c7ea8) for game version >= 115:
the noise generator (Dryland, Lakes, Archipelago, WaterWorld) and the island generator
(TryGenerateMapFromIslands 0x027c9d3c, tried first by Continents and Pangea, with the noise fallback).
See spec 12.

Status: transcribed from the decompiled ARM64 code (every function listed below was read in full;
branch structure was checked in assembly wherever the decompiler was ambiguous). It has not been run
against a live game, so treat any divergence from a real map as a porting bug. Build a
seed -> map golden test from a real client before relying on it.

usage:
    from mapgen import generate_map, PRESETS
    m = generate_map(seed=123, width=16, players=[("imperius", 7, 5), ("bardur", 4, 3)],
                     preset="Lakes")
    print(m.ascii())

`players` are the non-Nature seats in PlayerStates order: (tribe json key, climate TribeType,
skin SkinType). The climate is normally the tribe's own TribeType and the skin its default skin.
"""
import json
import math
import os
from dataclasses import dataclass, field
from typing import List, Optional

from .primitives import (F32, DotNetRandom, XXHash, fcvtzs32, mathf_round_to_int, rgu_range_float,
                        rgu_range_int, rgu_range_max, rgu_value)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "game_logic_data_v28.json")

# enums (spec/data/enums.json)
WATER, OCEAN, FIELD, MOUNTAIN, FOREST, ICE = 1, 2, 3, 4, 5, 6
TERRAIN = {"water": 1, "ocean": 2, "field": 3, "mountain": 4, "forest": 5, "ice": 6, "wetland": 7,
           "mangrove": 8}
RES = {"none": 0, "game": 1, "crop": 2, "fish": 3, "whale": 4, "metal": 5, "fruit": 6, "spores": 7,
       "starfish": 8, "aquacrop": 9}
CITY, RUIN, FUNGI, LIGHTHOUSE = 1, 2, 37, 47
POLARIS = 16
ALTITUDE = {WATER: -1, OCEAN: -2, FIELD: 1, MOUNTAIN: 2, FOREST: 1}  # TileData.updateAltitude table 0xf82e5c

PRESETS = {  # MapGeneratorSettings.CreateFromPreset 0x027d72cc (defaults then overrides)
    "Dryland": dict(wetness=0.0, smoothIterations=0, preTerrainCityDensity=0.0, minSuburbCount=0, maxSuburbCount=0),
    "Lakes": dict(wetness=0.3, smoothIterations=2, surroundingSpaceValue=1.0),
    "Continents": dict(wetness=0.5, smoothIterations=1, surroundingSpaceValue=1.0),
    "Archipelago": dict(wetness=0.65, smoothIterations=0),
    "WaterWorld": dict(wetness=0.85, smoothIterations=2, preTerrainCityDensity=0.1, minSuburbCount=0, maxSuburbCount=0),
    "Pangea": dict(wetness=0.5, smoothIterations=1, surroundingSpaceValue=0.0),
}


@dataclass
class Settings:
    wetness: float = 0.45
    richness: float = 1.0
    smoothIterations: int = 2
    preTerrainCityDensity: float = 0.3
    postTerrainCityDensity: float = 1.0
    minSuburbCount: int = 1
    maxSuburbCount: int = 2
    surroundingSpaceValue: float = 0.5
    shallowPercentOfWater: float = 0.0
    equalityIterations: int = 50        # the fairness loop's candidates (no preset changes them)
    equalityLimit: float = 1.01         # f32 0x3f8147ae: a candidate fairer than this is kept at once

    @staticmethod
    def preset(name):
        s = Settings()
        for k, v in PRESETS[name].items():
            setattr(s, k, v)
        return s


@dataclass
class Improvement:
    type: int
    level: int = 1
    founded: int = 0
    borderSize: int = 1
    production: int = 1
    name: str = ""


@dataclass
class Tile:
    x: int
    y: int
    terrain: int = WATER
    altitude: int = -1
    climate: int = 0
    skin: int = 0
    owner: int = 0
    improvement: Optional[Improvement] = None
    resource: Optional[int] = None
    continent: Optional["Continent"] = None
    capitalOf: int = 0
    rulingCity: Optional[tuple] = None
    effects: List[int] = field(default_factory=list)
    explored_by: set = field(default_factory=set)

    @property
    def is_water(self):  # TileData.get_IsWater 0x027a5020
        return self.terrain in (WATER, OCEAN)

    def update_altitude(self):
        if self.terrain in ALTITUDE:
            self.altitude = ALTITUDE[self.terrain]


class Continent:
    """WorldContinent (ctor 0x027f16b8, SetPlayer 0x027f16e0)."""

    def __init__(self):
        self.metal, self.forest, self.ice, self.field, self.mountain = (F32(0.8), F32(0.4), F32(0.5),
                                                                         F32(0.5), F32(0.15))
        self.fruit = self.game = self.crop = self.fish = F32(0.5)
        self.water = self.ocean = self.whale = self.spores = self.aquacrop = F32(0.0)
        self.tiles = []          # List<WorldCoordinates>
        self.land_tile_count = 0
        self.climate = 0
        self.skin = 0
        self.has_alien_climate = False

    def set_player(self, tribe_rec, climate, skin, start, requires_fallback):
        """The player's part of a continent (the reference engine's candidate.rs apply_tribe): the alien-climate flag,
        Aquacrop's base chance of 0.3 for every tribe, then the tribe's terrain and resource modifiers, each
        multiplying a non-zero default or replacing a zero one."""
        self.has_alien_climate = "alienclimate" in tribe_rec.get("tribeAbilities", [])
        alien_fallback = self.has_alien_climate and requires_fallback
        self.climate = 7 if alien_fallback else climate          # Imperius
        self.skin = 0 if alien_fallback else skin
        self.aquacrop = F32(0.3)

        def modify(cur, v):
            return F32(cur * v) if cur > 0.0 else v

        terrains = {WATER: "water", OCEAN: "ocean", FIELD: "field", MOUNTAIN: "mountain", FOREST: "forest",
                    ICE: "ice"}
        for k, v in tribe_rec.get("terrainModifier", {}).items():  # SetTerrainModifiers 0x027f18b0
            t = TERRAIN[k]
            if t in terrains:
                setattr(self, terrains[t], modify(getattr(self, terrains[t]), F32(v)))
        names = {1: "game", 2: "crop", 3: "fish", 4: "whale", 5: "metal", 6: "fruit", 7: "spores", 9: "aquacrop"}
        for k, v in tribe_rec.get("resourceModifier", {}).items():  # SetResourceModifiers 0x027f1ac8
            r = RES[k]
            if r in names:
                setattr(self, names[r], modify(getattr(self, names[r]), F32(v)))
        self.tiles.append(start)

    def terrain_mod(self, t):
        return {WATER: self.water, OCEAN: self.ocean, FIELD: self.field, MOUNTAIN: self.mountain,
                FOREST: self.forest, ICE: self.ice}.get(t, F32(0.0))

    def resource_mod(self, r):
        return {1: self.game, 2: self.crop, 3: self.fish, 4: self.whale, 5: self.metal, 6: self.fruit,
                7: self.spores, 9: self.aquacrop}.get(r, F32(0.0))


def cdiv(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


# ---- pure helpers shared with the capital-grid code (also checked against the binary) --------------
def domain_size(width, players):
    """MapGenerator.DomainSize 0x027d47a8: width / ceil(sqrt(players)) (FCVTPS)."""
    g = math.ceil(math.sqrt(players))
    return cdiv(width, g) if g else 0


def min_capital_distance(width, players):
    """MapGenerator.MinCapitalDistance 0x027d076c."""
    return 4 if domain_size(width - 1, players) > 4 else 3


def add_distance_to_probability_table(prob, width, cx, cy, domain):
    """MapGenerator.AddDistanceToProbabilityTable 0x027d4814 (in place)."""
    half = cdiv(domain, 2)
    for i in range(len(prob)):
        d = max(1, half - max(abs(i % width - cx), abs(i // width - cy)))
        v = d * d * d
        prob[i] = max(prob[i], v) if prob[i] != 0 else v


def probability_in_range(prob, width, sx, ex, sy, ey):
    """MapGenerator.CalculateProbabilityInRange 0x027d496c."""
    return sum(max(1, prob[y * width + x]) for y in range(sy, ey) for x in range(sx, ex))


def index_for_probability_value(prob, width, value, sx, ex, sy, ey):
    """MapGenerator.IndexForProbabilityValueInRange 0x027d4a9c."""
    acc = 0
    for y in range(sy, ey):
        for x in range(sx, ex):
            acc += max(1, prob[y * width + x])
            if value < acc:
                return y * width + x
    raise ValueError("Could not find index for value")


class MapGen:
    def __init__(self, seed, width, players, settings, data=None):
        if data is None:
            with open(DATA, encoding="utf-8") as fh:
                data = json.load(fh)
        self.data = data
        self.rng = DotNetRandom(seed)
        self.W = self.H = width
        self.players = [dict(id=i + 1, tribe=t, climate=c, skin=s, startTile=None, cities=0)
                        for i, (t, c, s) in enumerate(players)]
        self.s = settings
        self.tiles = [Tile(i % width, i // width) for i in range(width * width)]   # ClearMapData
        self.continents = []
        # GameLogicData.GetAllResources: dictionary insertion order (assumed = JSON order, incl. "none")
        self.resources = [(RES[k], [TERRAIN[t] for t in v.get("resourceTerrainRequirements", [])])
                          for k, v in self.data["resourceData"].items()]

    # ---- coordinates -------------------------------------------------------------------------
    def tile(self, x, y):
        if 0 <= x < self.W and 0 <= y < self.H:
            return self.tiles[y * self.W + x]
        return None

    def area(self, cx, cy, r, include_center):
        """MapDataExtensions.GetAreaPreallocated (0x027c2930): x outer, y inner, in-bounds only."""
        out = []
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx == 0 and dy == 0 and not include_center:
                    continue
                t = self.tile(cx + dx, cy + dy)
                if t is not None:
                    out.append(t)
        return out

    def dist_to_edge(self, t):
        return min(min(t.x, self.W - 1 - t.x), min(t.y, self.H - 1 - t.y))

    @staticmethod
    def cheb(ax, ay, bx, by):
        return max(abs(ax - bx), abs(ay - by))

    def shuffle(self, lst):  # MapGenerator.Shuffle 0x027cdd14
        n = len(lst)
        for i in range(0, n - 1):
            j = rgu_range_int(self.rng, i, n)
            lst[i], lst[j] = lst[j], lst[i]

    # ---- capitals ----------------------------------------------------------------------------
    def capital_positions(self, P):  # GeneratePlayerCapitalPositions 0x027ce300
        W = self.W
        g = math.ceil(math.sqrt(P))       # FCVTPS(sqrt((double)P)): ceil, not floor
        D = domain_size(W, P)
        if D < 3:
            raise ValueError("domain size too small")
        cells = list(range(g * g))
        rem = W - D * g
        prob = [0] * (W * W)
        for row in range(g):
            for col in range(g):
                ox = min(rem, max(1, min(rem, col) - 1))
                oy = min(rem, max(1, min(rem, row) - 1))
                cx, cy = ox + (D >> 1) + D * col, D * row + oy + (D >> 1)
                add_distance_to_probability_table(prob, W, cx, cy, D)
        lo_off = 2 if D > 4 else 1
        hi_off = -2 if D >= 5 else -1
        caps = []
        for _ in range(P):
            j = rgu_range_int(self.rng, 0, len(cells))
            c = cells.pop(j)
            gx, gy = c % g, c // g
            ox = min(rem, max(1, min(rem, gx) - 1)) + D * gx
            oy = min(rem, max(1, min(rem, gy) - 1)) + D * gy
            sx, ex = max(2, lo_off + ox), min(W - 2, hi_off + ox + D)
            sy, ey = max(2, lo_off + oy), min(W - 2, hi_off + oy + D)
            total = probability_in_range(prob, W, sx, ex, sy, ey)
            v = rgu_range_int(self.rng, 0, total)
            caps.append(index_for_probability_value(prob, W, v, sx, ex, sy, ey))
        return caps

    # ---- suburbs, cities, land bridges -------------------------------------------------------
    def within_range(self, x, y, indices, r):  # IsWithinRangeOfIndices 0x027d4c4c
        W = self.W
        return any(abs(x - i % W) <= r and abs(y - i // W) <= r for i in indices)

    def remove_near(self, indices, index, r):  # RemoveIndicesNearIndex 0x027d520c (sorted list)
        W = self.W
        cx, cy = index % W, index // W
        for y in range(cy - r, cy + r + 1):
            for x in range(cx - r, cx + r + 1):
                v = x + W * y                   # unchecked: x may wrap into a neighbouring row
                try:
                    indices.remove(v)           # List.BinarySearch + RemoveAt on a sorted list
                except ValueError:
                    pass

    def land_between(self, fx, fy, to_index, land):  # AddLandIndicesBetweenTiles 0x027d4e6c
        W = self.W
        bx, by = to_index % W, to_index // W
        cx, cy = fx, fy
        for _ in range(1000):
            if (cx, cy) == (bx, by):
                return
            i = cx + cy * W
            if i not in land:
                land.append(i)
            dx, dy = bx - cx, by - cy
            if abs(dx) + abs(dy) == 1:
                return
            sx = (dx > 0) - (dx < 0)
            sy = (dy > 0) - (dy < 0)
            m = rgu_range_int(self.rng, 1, 4)
            if m & 1:
                if sx == 0:
                    sx = -1 if rgu_value(self.rng) <= 0.5 else 1
                cx = min(W - 1, max(0, cx + sx))
            if m & 2:
                if sy == 0:
                    sy = -1 if rgu_value(self.rng) <= 0.5 else 1
                cy = min(W - 1, max(0, cy + sy))

    def suburbs(self, caps, count, land):  # GenerateSuburbs 0x027d27c4
        W, H, P = self.W, self.H, len(self.players)
        allsub = []
        per = [[] for _ in range(P)]
        for _ in range(count):
            for p in range(P):
                sub = per[p]
                cx, cy = caps[p] % W, caps[p] // W
                r = 3
                if not (F32(W) * F32(0.6) > 3.0):
                    continue
                while True:
                    cand = []
                    y0, y1 = cy - r, cy + r
                    for y in range(y0, y1 + 1):
                        if y >= H - 1:
                            break
                        if y > 0:
                            for k in range(0, 2 * r + 1):
                                x = cx - r + k
                                if x >= W - 1:
                                    break
                                if x > 0 and (k == 0 or k == 2 * r or y == y0 or y == y1):
                                    if not (self.within_range(x, y, caps, 2) or self.within_range(x, y, allsub, 2)
                                            or self.within_range(x, y, sub, 2)):
                                        cand.append(x + y * W)
                    if cand:
                        pick = cand[rgu_range_int(self.rng, 0, len(cand))]
                        sub.append(pick)
                        allsub.append(pick)
                        self.remove_near(cand, pick, 2)
                        break
                    r += 1
                    if not (F32(r) < F32(W) * F32(0.6)):
                        break
        for p in range(P):
            sub, cap = per[p], caps[p]
            cx, cy = cap % W, cap // W
            if len(sub) != count:
                for _ in range(count):       # connect to the nearest foreign suburbs / capitals
                    best, bestd = -1, W
                    for lst in (allsub, caps):
                        for i in lst:
                            if i != cap and i not in sub:
                                d = self.cheb(cx, cy, i % W, i // W)
                                if d < bestd:
                                    best, bestd = i, d
                    if best < 0:
                        break
                    sub.append(best)
            sx, sy = cx, cy
            for i in sub:
                sx, sy = sx + i % W, sy + i // W
            mx, my = cdiv(sx, len(sub) + 1), cdiv(sy, len(sub) + 1)
            self.land_between(mx, my, cap, land)
            for i in sub:
                self.land_between(mx, my, i, land)
        return allsub

    def pre_terrain_cities(self, cities, count):  # GeneratePreTerrainCities 0x027d3928
        W, H = self.W, self.H
        idx = [x + W * y for y in range(1, H - 1) for x in range(1, W - 1)]
        for c in list(cities):
            self.remove_near(idx, c, 2)
        for _ in range(count):
            if not idx:
                return
            c = idx[rgu_range_int(self.rng, 0, len(idx))]
            cities.append(c)
            self.remove_near(idx, c, 2)

    # ---- noise -------------------------------------------------------------------------------
    def make_noise(self, land, wetness):  # GenerateNoise 0x027cde18
        wet = F32(wetness)
        out = []
        landset = set(land)
        for i in range(self.W * self.H):
            v = rgu_value(self.rng)
            out.append(F32(F32(F32(1.0) - wet) * v + wet) if i in landset else v)
        return out

    def smooth(self, noise, land, iters, ssv):  # SmoothNoise 0x027cdf24
        W, H, ssv = self.W, self.H, F32(ssv)
        for _ in range(iters):
            tmp = [F32(0.0)] * len(noise)
            for i in range(len(noise)):
                cx, cy = i % W, i // W
                s = F32(0.0)
                for y in range(cy - 1, cy + 2):        # WorldCoordinates.GetAreaPreallocated: y outer
                    for x in range(cx - 1, cx + 2):
                        s = F32(s + (noise[x + y * W] if 0 <= x < W and 0 <= y < H else ssv))
                tmp[i] = F32(s / F32(9.0))
            for li in land:
                tmp[li] = noise[li]
            noise[:] = tmp

    # ---- tiles -------------------------------------------------------------------------------
    def set_city(self, t):  # SetTileAsCity 0x027cfb78
        t.owner, t.terrain, t.resource = 0, FIELD, None
        t.improvement = Improvement(CITY)

    def set_capital(self, p, t):  # SetTileAsCapital 0x027d0bb0 (GenerateCityName/explore omitted)
        tribe = self.data["tribeData"][p["tribe"]]
        p["cities"], p["startTile"] = 0, (t.x, t.y)
        t.terrain, t.climate, t.altitude, t.skin, t.resource = FIELD, p["climate"], 1, p["skin"], None
        t.improvement = Improvement(CITY)
        t.capitalOf = p["id"]
        if tribe.get("bonus", 0) == 1:       # CityLevel3 (Luxidoor): level 3 for v > 113
            t.improvement.level = 3
        # ActionUtils.RuleArea(state, player, tile, shouldUseActions=false): claim the 3x3
        for a in self.area(t.x, t.y, 1, True):
            if a.rulingCity is None or a.rulingCity == (t.x, t.y):
                prev = a.owner
                a.owner, a.rulingCity = p["id"], (t.x, t.y)
                if a.improvement and a.improvement.type == CITY:
                    p["cities"] += 1
        for a in self.area(t.x, t.y, 2, True):   # ExploreFromTile(..., 2, false)
            a.explored_by.add(p["id"])

    def terrain_from_noise(self, noise, cities, caps, land, wetness, shallows):  # 0x027d410c
        srt = sorted(noise)
        n = len(noise)
        wi = mathf_round_to_int(F32(F32(n - 1) * F32(wetness)))   # (Length - 1) * wetness, 0x027d4248
        water_thr = srt[wi]
        si = mathf_round_to_int(F32(F32(F32(1.0) - F32(shallows)) * F32(wi)))
        shallow_thr = srt[si]
        cityset = set(cities)
        for i, t in enumerate(self.tiles):
            if i not in cityset:
                v = noise[i]
                if v >= shallow_thr:
                    t.terrain, t.altitude = (FIELD, 1) if v >= water_thr else (WATER, -1)
                else:
                    t.terrain, t.altitude = OCEAN, -2
            else:
                j = caps.index(i) if i in caps else -1
                if j < 0:
                    self.set_city(t)
                else:
                    self.set_capital(self.players[j], t)
        for li in land:
            self.tiles[li].altitude, self.tiles[li].terrain = 1, FIELD

    def valid_city_location(self, t):  # IsValidCityLocation 0x027d54a8
        if t.is_water or self.dist_to_edge(t) < 1:
            return False
        return all(a.improvement is None for a in self.area(t.x, t.y, 2, True))

    def post_terrain_cities(self, count):  # AddPostTerrainCities 0x027d45d4
        spots = [i for i, t in enumerate(self.tiles) if self.valid_city_location(t)]
        for _ in range(count):
            if not spots:
                return
            t = self.tiles[spots[rgu_range_int(self.rng, 0, len(spots))]]
            self.set_city(t)
            for y in range(t.y - 2, t.y + 3):
                for x in range(t.x - 2, t.x + 3):
                    v = x + y * self.W            # GetIndexUnsafe: unchecked
                    if v in spots:
                        spots.remove(v)

    # ---- climates / terrain ------------------------------------------------------------------
    def add_climates(self):  # AddClimates 0x027cfc00
        tribes = self.data["tribeData"]
        normal_exists = any("alienclimate" not in tribes[p["tribe"]].get("tribeAbilities", [])
                            for p in self.players)
        requires_fallback = not normal_exists
        n = len(self.players)
        self.continents = []
        for p in self.players:
            c = Continent()
            c.set_player(tribes[p["tribe"]], p["climate"], p["skin"], p["startTile"], requires_fallback)
            if self.s.wetness == 0.0:
                c.water = c.ocean = c.fish = c.whale = F32(0.0)
            self.continents.append(c)
        total = len(self.tiles)
        if not (n < total):
            return
        budget, assigned = total * 10, n
        if budget < 1:
            return
        while True:
            j = 0
            while j < n and assigned < total and budget > 0:
                c = self.continents[j]
                if len(c.tiles) == 0 or (not requires_fallback and c.has_alien_climate):
                    budget -= 1
                    j += 1
                    continue
                k = rgu_range_int(self.rng, 0, len(c.tiles))
                cx, cy = c.tiles[k]
                t = self.tile(cx, cy)
                nb = self.area(t.x, t.y, 1, False)
                cand = [a for a in nb if a.climate == 0 and a.altitude >= 0]
                if not cand:
                    cand = [a for a in nb if a.climate == 0]
                    if not cand:
                        c.tiles.remove((t.x, t.y))
                        budget -= 1
                        continue           # same continent again (j unchanged)
                pk = cand[rgu_range_int(self.rng, 0, len(cand))]
                pk.continent, pk.climate, pk.skin = c, c.climate, c.skin
                if pk.altitude >= 0:
                    pk.resource, pk.altitude, pk.terrain = None, 1, FIELD
                c.tiles.append((pk.x, pk.y))
                assigned += 1
                j += 1
            if not (assigned < total and budget >= 1):
                break

    def add_terrain(self):  # AddTerrain 0x027ca724 (+ patchContinents 0x027d6de0)
        for c in self.continents:
            c.land_tile_count, c.tiles = 0, []
        for t in self.tiles:
            if t.continent is not None:
                t.continent.tiles.append((t.x, t.y))
                if not t.is_water and t.improvement is None:
                    t.continent.land_tile_count += 1
        for c in self.continents:
            f, fo, m = c.terrain_mod(FIELD), c.terrain_mod(FOREST), c.terrain_mod(MOUNTAIN)
            s = F32(F32(f + fo) + m)
            bag = []
            for t, mod in ((FIELD, f), (MOUNTAIN, m), (FOREST, fo)):
                cnt = F32(F32(mod / s) * F32(c.land_tile_count))
                if cnt > 0.0:
                    k = 1
                    while True:
                        bag.append(t)
                        if not (F32(k) < cnt):
                            break
                        k += 1
            for (x, y) in c.tiles:
                t = self.tile(x, y)
                if not t.is_water and t.improvement is None:
                    t.resource = None
                    if not bag:
                        break
                    i = rgu_range_int(self.rng, 0, len(bag))
                    t.terrain = bag.pop(i)
                    t.update_altitude()

    def make_ocean(self, convert_shallows):  # MakeOcean 0x027cadc0
        W, H = self.W, self.H
        for i, t in enumerate(self.tiles):
            if not t.is_water:
                continue
            below = i < (H - 1) * W and not self.tiles[i + W].is_water
            above = i > W and not self.tiles[i - W].is_water          # note: i == W is not tested
            left = i % W != 0 and not self.tiles[i - 1].is_water
            right = i % W < W - 1 and not self.tiles[i + 1].is_water
            land = below or above or left or right
            if land or convert_shallows:
                t.terrain, t.altitude = (WATER, -1) if land else (OCEAN, -2)
            if t.resource is not None:
                req = dict(self.resources).get(t.resource, [])
                if req and t.terrain not in req:
                    t.resource = None

    # ---- resources ---------------------------------------------------------------------------
    def add_resource(self, t):  # AddResource 0x027d5874
        h = XXHash(fcvtzs32(F32(rgu_value(self.rng) * F32(1000.0))))
        if t.improvement is not None:
            return None
        if t.continent is None:
            t.terrain = ICE                       # error marker in the original code
            return None
        cands, i = [], 0
        for r, req in self.resources:
            m = t.continent.resource_mod(r)
            hv = h.value(t.x, t.y, i)
            i += 1
            if m == 0.0 or hv > m:
                continue
            if r == RES["whale"]:
                if any(a.resource == RES["whale"] or (a.improvement and a.improvement.type == CITY)
                       for a in self.area(t.x, t.y, 1, False)):
                    continue
            if not req or t.terrain in req:
                cands.append(r)
        if not cands:
            return None
        k = h.range_int(0, len(cands), t.x, t.y, i)
        t.improvement, t.resource = None, cands[k]
        return cands[k]

    def add_resources(self):  # AddResources 0x027cb130
        rich = F32(self.s.richness)
        visited, cities = set(), []
        for t in self.tiles:
            if t.improvement and t.improvement.type == CITY:
                for a in self.area(t.x, t.y, 1, False):
                    v = rgu_value(self.rng)
                    if v < rich and id(a) not in visited and a.resource is None and a.improvement is None:
                        self.add_resource(a)
                    visited.add(id(a))
                cities.append(t)
        third = F32(rich / F32(3.0))
        for c in cities:
            for a in self.area(c.x, c.y, 2, False):
                if a.improvement is None:
                    v = rgu_value(self.rng)
                    if v < third and id(a) not in visited and a.resource is None:
                        self.add_resource(a)
                visited.add(id(a))

    def starting_resources(self, p):  # getStartingResourcesForPlayer 0x027cb708
        tribe = self.data["tribeData"][p["tribe"]]
        res = [RES[r] for r in tribe.get("startingResource", [])]
        if res:
            return res
        raise NotImplementedError("tribe without startingResource: port GetResourceForTech (spec 12 §2.9)")

    def add_starting_resources(self, p, res):  # addStartingResourcesToCapital 0x027ccaf8
        req = dict(self.resources)
        cx, cy = p["startTile"]
        area = self.area(cx, cy, 1, False)
        self.shuffle(area)
        i = 0
        while i < len(area):               # 1) an existing matching resource satisfies a requirement
            t = area[i]
            if t.resource is not None and res:
                for k in range(len(res)):
                    if res[k] == t.resource:
                        res.pop(k)
                        area.pop(i)
                        i -= 1
                        break
            i += 1
        for mode in ("match", "convert", "force"):
            if not res:
                return
            i = 0
            while i < len(res):
                terr = req[res[i]][rgu_range_max(self.rng, len(req[res[i]]))]
                if mode == "force":
                    if area:
                        area[0].terrain, area[0].resource = terr, res[i]
                        res.pop(i)
                        area.pop(0)
                        i -= 1
                    i += 1
                    continue
                for k in range(len(area)):
                    t = area[k]
                    if (mode == "match" and t.terrain == terr) or (mode == "convert" and not t.is_water):
                        if mode == "convert":
                            t.terrain = terr
                        t.resource = res[i]
                        res.pop(i)
                        area.pop(k)
                        i -= 1
                        break
                i += 1

    # ---- ruins / starfish / misc -------------------------------------------------------------
    def corners(self):  # ExploreLightHouseTask.GetCorners 0x027ba310
        W, H = self.W, self.H
        return [(W - 1, H - 1), (0, 0), (0, H - 1), (W - 1, 0)]

    def near(self, t, r, center, pred):
        return any(pred(a) for a in self.area(t.x, t.y, r, center))

    def valid_lost_city(self, t):  # ExamineRuinsCommand.ValidLostCityLocation 0x02798968
        if self.dist_to_edge(t) < 1 or t.owner != 0 or t.terrain != OCEAN:
            return False
        return not self.near(t, 2, False, lambda a: a.improvement and a.improvement.type in (CITY, RUIN))

    def add_ruins(self, amount):  # AddRuins 0x027cd3d8
        lst = list(self.tiles)
        corners = set(self.corners())
        self.shuffle(lst)
        water, placed = 0, 0
        for t in lst:
            if (t.x, t.y) in corners:
                continue
            if t.is_water and amount < water:
                continue
            if self.near(t, 1, True, lambda a: a.improvement and a.improvement.type == CITY):
                continue
            if self.near(t, 2, True, lambda a: a.improvement and a.improvement.type == RUIN):
                continue
            if self.near(t, 2, True, lambda a: a.improvement and a.owner != 0 and a.improvement.type == CITY):
                continue
            if t.is_water and not self.valid_lost_city(t):
                continue
            t.improvement = Improvement(RUIN, level=1, founded=0, borderSize=0, production=1)
            placed += 1
            water += 1 if t.is_water else 0
            if not (placed <= amount):
                return

    def add_starfish(self, amount):  # AddStarfish 0x027cd7bc
        if amount <= 0.0:
            return
        n, placed = len(self.tiles), 0
        for _ in range(n):
            t = self.tiles[rgu_range_max(self.rng, n)]
            if t.is_water and t.improvement is None:
                if not self.near(t, 1, False, lambda a: (a.improvement and a.improvement.type == CITY)
                                 or a.resource == RES["starfish"]):
                    t.resource = RES["starfish"]
                    placed += 1
                    if amount <= F32(placed):
                        return

    # ---- island generator (Continents / Pangea) ------------------------------------------------
    def area_orth(self, cx, cy):
        """GetArea(map, c, 1, allowDiagonal=false, includeCenter=false): x outer, y inner."""
        return [t for t in (self.tile(cx - 1, cy), self.tile(cx, cy - 1), self.tile(cx, cy + 1),
                            self.tile(cx + 1, cy)) if t is not None]

    def domain(self, width, P):  # MapGenerator.DomainSize 0x027d47a8
        return domain_size(width, P)

    def expand_continent(self, c, ctx):  # <AddContinents>g__expandContinent 0x027d1e38
        W = self.W
        lst = list(c.tiles)
        self.shuffle(lst)
        for (x, y) in lst:
            if x + y * W in ctx["broken"]:
                continue
            nb = self.area_orth(x, y)
            self.shuffle(nb)
            best, bs = None, F32(0.0)
            for t in nb:
                if t.continent is not None:
                    continue
                s = F32(ctx["noise"][t.x + t.y * W] + F32(1.0))
                d = self.dist_to_edge(t)
                if ctx["mapType"] == "Continents":
                    s = F32(s + F32(F32(d) / F32(-5.0)))
                elif ctx["mapType"] == "Pangea":
                    s = F32(s + (F32(-1.0) / F32(d) if d != 0 else F32(-np_inf())))
                for a in self.area(t.x, t.y, 1, False):
                    if a.continent is None or a.continent is c:
                        continue
                    if a.altitude >= 0:
                        s = F32(s - rgu_range_float(self.rng, 0.5, 3.0))
                        if a.x == t.x or a.y == t.y:
                            s = F32(s + F32(-10.0))
                    else:
                        s = F32(s - rgu_range_float(self.rng, 0.0, 0.5))
                if s > bs:
                    bs, best = s, t
            if best is not None:
                best.continent, best.altitude, best.terrain, best.resource = c, 1, FIELD, None
                ctx["completed"] += 1
                c.tiles.append((best.x, best.y))
                return
            ctx["broken"].add(x + y * W)
        ctx["panic"] -= 1

    def add_continents(self, seeds, noise, populated, map_type):  # AddContinents 0x027ceb58
        n, P, N = len(seeds), len(self.players), len(self.tiles)
        self.continents = []
        for i in seeds:
            t = self.tiles[i]
            c = Continent()
            c.number_of_capitals = 0
            t.continent, t.altitude, t.terrain = c, 1, FIELD
            c.tiles.append((t.x, t.y))
            self.continents.append(c)
        T = F32(F32(F32(1.0) - F32(self.s.wetness)) * F32(N))
        if n >= 2:
            T = F32(F32(F32(0.5) / F32(n) + F32(1.0)) * T)
        j = 0
        for _p in self.players:
            self.continents[j].number_of_capitals += 1
            j = j + 1 if j + 1 < populated else 0
        per_cap = F32(F32(T * F32(0.5)) / F32(P))
        base = F32(F32(T - F32(T * F32(0.5))) / F32(n))
        ctx = dict(noise=noise, broken=set(), panic=1000, completed=n, mapType=map_type)
        for c in self.continents:
            it = 0
            while F32(len(c.tiles)) < F32(base + F32(per_cap * F32(c.number_of_capitals))) and it < 1000:
                it += 1
                self.expand_continent(c, ctx)

    def is_good_city_location(self, t):  # IsGoodCityLocation 0x027d078c
        return (self.valid_city_location(t) and self.dist_to_edge(t) > 1
                and min(t.x, self.W - 1 - t.x) != 3 and min(t.y, self.H - 1 - t.y) != 3)

    def forced_city_location(self, t):  # IsValidForcedCityLocationOnSameContinent 0x027d1c58
        if self.dist_to_edge(t) <= 0:
            return False
        found = False
        for a in self.area(t.x, t.y, 1, False):
            if a.altitude >= 0:
                if a.continent is t.continent:
                    found = True
                else:
                    return False
        return found and all(a.improvement is None for a in self.area(t.x, t.y, 2, True))

    def add_city_to_continent(self, c):  # AddCityToContinent 0x027d03e4
        if len(c.tiles) < 2:
            return False
        lst = list(c.tiles)
        self.shuffle(lst)
        for (x, y) in lst:
            t = self.tile(x, y)
            if self.is_good_city_location(t):
                self.set_city(t)
                return True
        for (x, y) in lst:
            t = self.tile(x, y)
            if self.forced_city_location(t):
                self.set_city(t)
                return False
        return False

    def add_cities_to_continents(self):  # AddCitiesToContintents 0x027cf15c
        n = len(self.continents)
        fails, i = 0, 0
        while fails < n:
            ok = self.add_city_to_continent(self.continents[i])
            fails = 0 if ok else fails + 1
            i = 0 if i + 1 >= n else i + 1

    def is_near_capital(self, t, r):  # IsNearCapital(map, t, r, includeCenter=true)
        return self.near(t, r, True, lambda a: a.improvement is not None and a.owner != 0
                         and a.improvement.type == CITY)

    def capital_radius(self):
        return 3 if self.domain(self.W - 1, len(self.players)) > 4 else 2

    def valid_capital_location(self, t):  # IsValidCapitalLocation 0x027d06d8
        return self.is_good_city_location(t) and not self.is_near_capital(t, self.capital_radius())

    def best_city_coordinates(self, coords, capitals):  # GetBestCityCoordinates 0x027d1260
        min_d = 4 if self.domain(self.W - 1, len(self.players)) > 4 else 3   # MinCapitalDistance
        best, bs = None, F32(0.0)
        for (x, y) in coords:
            t = self.tile(x, y)
            if not (t.improvement and t.improvement.type == CITY and t.owner == 0):
                continue
            d = F32(20.0)
            for c in capitals:
                cd = F32(self.cheb(t.x, t.y, c.x, c.y))
                if cd < d:
                    d = cd
            if F32(min_d) <= d:
                water = sum(1 for a in self.area(t.x, t.y, 1, False) if a.is_water)
                s = d
                if water > 1:
                    s = F32(d + F32(1.0))
                    if water > 6:
                        s = F32(s + F32(-1.0))
                if self.dist_to_edge(t) > 1 and bs < s:
                    bs, best = s, (t.x, t.y)
        return best

    def capital_position_possible(self, t):  # IsCapitalPositionPossible 0x027d19e8
        if self.dist_to_edge(t) < 2:
            return False
        if any(a.improvement is not None for a in self.area(t.x, t.y, 2, True)):
            return False
        return not self.is_near_capital(t, self.capital_radius())

    def emergency_city_position(self):  # GetEmergencyCityPosition 0x027d1738
        spots = [i for i, t in enumerate(self.tiles) if self.valid_capital_location(t)]
        if spots:
            t = self.tiles[spots[rgu_range_int(self.rng, 0, len(spots))]]
            return (t.x, t.y)
        for t in self.tiles:
            if self.capital_position_possible(t):
                return (t.x, t.y)
        return None

    def try_add_capital_to_continent(self, p, c, capitals):  # TryAddCapitalToContinent 0x027d1004
        a = self.best_city_coordinates(c.tiles, capitals) if c is not None else None
        if a is None:
            a = self.emergency_city_position()
            if a is None:
                return False
        t = self.tile(*a)
        self.set_city(t)
        t.owner = p["id"]                # temporary marker read back by the caller
        capitals.append(t)
        return True

    def player_by_id(self, pid):
        return next(p for p in self.players if p["id"] == pid)

    def try_add_capitals_to_continents(self, populated):  # TryAddCapitalsToContintents 0x027cf1e8
        capitals, j = [], 0
        for p in self.players:
            if not self.try_add_capital_to_continent(p, self.continents[j], capitals):
                return False
            j = j + 1 if j + 1 < populated else 0
        for t in list(capitals):          # re-place every capital once, now that all exist
            if t.continent is not None:
                p = self.player_by_id(t.owner)
                t.owner = 0
                capitals.remove(t)
                if not self.try_add_capital_to_continent(p, t.continent, capitals):
                    return False
        for t in capitals:
            p = self.player_by_id(t.owner)
            t.owner = 0
            self.set_capital(p, t)
        return True

    def try_add_capitals_tight(self):  # TryAddCapitalsToContentsTight 0x027cf77c
        capitals, k = [], 0
        for p in self.players:
            while True:
                if k >= len(self.tiles):
                    return False
                if self.valid_capital_location(self.tiles[k]):
                    break
                k += 1
            t = self.tiles[k]
            self.set_city(t)
            t.owner = p["id"]
            capitals.append(t)
        for t in capitals:
            p = self.player_by_id(t.owner)
            t.owner = 0
            self.set_capital(p, t)
        return True

    def try_islands(self, map_type):  # TryGenerateMapFromIslands 0x027c9d3c
        s, W, N, P = self.s, self.W, len(self.tiles), len(self.players)
        noise = self.make_noise([], s.wetness)
        self.smooth(noise, [], s.smoothIterations, s.surroundingSpaceValue)
        seeds = []
        if map_type == "Continents":
            cand = []
            for k in range(2, 8):
                f = F32(F32(F32(1.0) - F32(s.wetness)) * F32(cdiv(N, k)))
                if not (f > 200.0 or f < 30.0):
                    cand.append(k)
            k = cand[rgu_range_int(self.rng, 0, len(cand))]
            seeds = self.capital_positions(k)
        if map_type == "Pangea":
            seeds.append((W >> 1) + (self.H >> 1) * W)
        c = len(seeds)
        if c >= 2:
            while True:
                f = F32(F32(P) / F32(c))
                if f < 1.0:
                    f = F32(1.0)
                if f >= 2.0 or f == 1.0:
                    break
                if c <= 2:
                    c = 1
                    break
                c -= 1
        populated = c
        self.add_continents(seeds, noise, populated, map_type)
        self.add_cities_to_continents()
        if not self.try_add_capitals_to_continents(populated):
            for t in self.tiles:              # ClearCitiesFromMap
                t.improvement, t.owner = None, 0
            if not self.try_add_capitals_tight():
                return False
            self.add_cities_to_continents()
        lst = list(self.tiles)                # extra one-tile villages in open water
        self.shuffle(lst)
        n = fcvtzs32(F32(F32(F32(s.wetness) * F32(N)) / F32(50.0)))
        for t in lst:
            if not t.is_water or t.improvement is not None or self.dist_to_edge(t) < 1:
                continue
            if any(not a.is_water for a in self.area(t.x, t.y, 1, False)):
                continue
            if self.near(t, 2, True, lambda a: a.improvement is not None and a.improvement.type == CITY):
                continue
            self.set_city(t)
            n -= 1
            if not (n > 0):
                break
        self.add_climates()
        return True

    # ---- pipeline ----------------------------------------------------------------------------
    def generate(self, map_type="Lakes"):
        if map_type in ("Continents", "Pangea"):
            if self.try_islands(map_type):
                return self.finish()
            # "Can't fit players": landIndices.Clear(), ClearMapData, then the noise generator
            for p in self.players:
                p["startTile"], p["cities"] = None, 0
            self.tiles = [Tile(i % self.W, i // self.W) for i in range(self.W * self.H)]
        return self.generate_noise()

    def generate_noise(self):
        s, W, P = self.s, self.W, len(self.players)
        land = []
        caps = self.capital_positions(P)
        k = fcvtzs32(F32(W) * F32(0.33))
        domain = k * k - len(caps)
        total_cities = fcvtzs32(F32(s.postTerrainCityDensity) * F32(domain))
        sub_count = max(s.minSuburbCount, min(s.maxSuburbCount, cdiv(total_cities, P)))
        subs = self.suburbs(caps, sub_count, land)
        cities = list(caps) + subs
        city_count = fcvtzs32(F32(s.preTerrainCityDensity) * F32(domain - len(subs)))
        self.pre_terrain_cities(cities, city_count)
        land.extend(cities)
        noise_land = list(land) + [c + d for c in caps for d in (1, -1, W, -W)]
        noise = self.make_noise(noise_land, s.wetness)
        self.smooth(noise, land, s.smoothIterations, s.surroundingSpaceValue)
        self.terrain_from_noise(noise, cities, caps, land, s.wetness, s.shallowPercentOfWater)
        self.post_terrain_cities(total_cities - city_count)
        self.add_climates()
        return self.finish()

    def finish(self):
        """GenerateInternal after the generator branch (spec 12 §2 steps 3-13)."""
        s = self.s
        self.add_terrain()
        self.make_ocean(s.shallowPercentOfWater == 0.0)
        for (x, y) in self.corners():          # AddLightHouseImprovements (ShouldUseLighthouseTasks == true)
            t = self.tile(x, y)
            t.improvement = Improvement(LIGHTHOUSE, level=1, founded=0, borderSize=0, production=0)
            if not t.is_water:
                t.terrain = FIELD
        self.add_resources()
        for p in self.players:
            self.add_starting_resources(p, self.starting_resources(p))
            cx, cy = p["startTile"]
            for a in self.area(cx, cy, 1, False):
                a.climate, a.skin = p["climate"], p["skin"]
        self.make_ocean(s.shallowPercentOfWater == 0.0)
        tribes = self.data["tribeData"]
        for p in self.players:                 # Flooded tribes (Aquarion)
            if "flooded" in tribes[p["tribe"]].get("tribeAbilities", []):
                cap = self.tile(*p["startTile"])
                for t in self.tiles:
                    if t.climate == cap.climate and t.skin == cap.skin and t.terrain in (FOREST, FIELD):
                        t.effects.append(1)      # TileData.Flood: EffectType.Flooded
        self.add_ruins(cdiv(len(self.tiles), 40))
        self.add_starfish(F32(F32(F32(len(self.tiles)) * F32(s.wetness)) / F32(25.0)))   # tiles * wetness / 25
        for p in self.players:                 # PrepareAlienClimates
            tr = tribes[p["tribe"]]
            if "alienclimate" in tr.get("tribeAbilities", []) and tr.get("idx") == POLARIS:
                for a in self.area(*p["startTile"], 1, True):
                    if a.is_water:
                        a.terrain = ICE
        return self

    def ascii(self):
        ch = {WATER: "~", OCEAN: "=", FIELD: ".", MOUNTAIN: "^", FOREST: "f", ICE: "#"}
        rows = []
        for y in range(self.H):
            row = ""
            for x in range(self.W):
                t = self.tile(x, y)
                c = ch.get(t.terrain, "?")
                if t.improvement:
                    c = {CITY: "C" if t.capitalOf else "v", RUIN: "R", LIGHTHOUSE: "L"}.get(t.improvement.type, "I")
                elif t.resource:
                    c = "*"
                row += c
            rows.append(row)
        return "\n".join(rows)


def np_inf():
    return float("inf")


def generate_map(seed, width, players, preset="Lakes", data=None):
    """Map for `preset`: Continents/Pangea use the island generator (falling back to noise)."""
    return MapGen(seed, width, players, Settings.preset(preset), data).generate(preset)


if __name__ == "__main__":
    m = generate_map(seed=12345, width=16, players=[("imperius", 7, 5), ("bardur", 4, 3)], preset="Lakes")
    print(m.ascii())
