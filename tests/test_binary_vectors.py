"""Replays the 2,523 input/output vectors recorded by running the game's own ARM64 functions
(libil2cpp.so, game version 124) in Ghidra's p-code emulator against the engine's primitives
and map-generator helpers.

Source: spec/reference/testdata/binary_vectors.txt, produced by
work/re2/ghidra_scripts/EmulatePrimitives.java (spec/reference/README.md, "Executable references").
Every vector must match bit for bit.
"""
import math
import os
import struct
from collections import defaultdict

import pytest

from polygym.engine.mapgen import (MapGen, Tile, add_distance_to_probability_table, domain_size,
                            index_for_probability_value, min_capital_distance, probability_in_range)
from polygym.engine.primitives import (F32, DotNetRandom, XXHash, battle_round, rgu_range_float,
                                rgu_range_int, rgu_range_max, rgu_value)
from polygym.engine.scout import fog_score

VECTORS = os.path.join(os.path.dirname(__file__), "data", "binary_vectors.txt")


def f32_bits(x):
    return struct.unpack("<i", struct.pack("<f", float(F32(x))))[0]


def bits_f32(b):
    return F32(struct.unpack("<f", struct.pack("<i", int(b)))[0])


def f64_bits(x):
    return struct.unpack("<q", struct.pack("<d", float(x)))[0]


def ints(s):
    return [int(v) for v in s.split(",")] if s else []


def _load():
    fam = defaultdict(list)
    with open(VECTORS, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line:
                fam[line.split("|")[0]].append(line)
    return fam


FAMILIES = _load()
EXPECTED_COUNTS = {"domain": 384, "fog": 200, "gethash2": 300, "minmap": 41, "ocean": 40, "prob": 12,
                   "range3": 300, "rangef1": 300, "rnd": 25, "round": 321, "value3": 300, "xxh": 300}


def test_vector_file_is_complete():
    assert {k: len(v) for k, v in FAMILIES.items()} == EXPECTED_COUNTS
    assert sum(EXPECTED_COUNTS.values()) == 2523


def _check(name, line):
    parts = line.split("|")
    a, b, c = (parts[1:] + ["", "", ""])[:3]
    if name in ("xxh", "gethash2"):          # XXHash.GetHash(int[]) / HashFunction.GetHash(x, y)
        return XXHash(int(a)).get_hash(*ints(b)) == int(c)
    if name == "value3":                     # HashFunction.Value(x, y, z) 0x027ecdb4
        return f32_bits(XXHash(int(a)).value(*ints(b))) == int(c)
    if name == "range3":                     # HashFunction.Range(int, int, x, y, z) 0x027ece24
        lo, hi, x, y, z = ints(b)
        return XXHash(int(a)).range_int(lo, hi, x, y, z) == int(c)
    if name == "rangef1":                    # HashFunction.Range(float, float, x) 0x027ecf8c
        flo, fhi, x = ints(b)
        return f32_bits(XXHash(int(a)).range_float(bits_f32(flo), bits_f32(fhi), x)) == int(c)
    if name == "rnd":                        # System.Random 0x043e1ab4 + RandomGeneratorUtils
        rng = DotNetRandom(int(a))
        for op in b.split(";"):
            kind, vals = op.split(":")
            v = ints(vals)
            if kind == "N":
                got, exp = rng.next(), v[0]
            elif kind == "NAB":
                got, exp = rng.next(v[0], v[1]), v[2]
            elif kind == "NM":
                got, exp = rng.next(v[0]), v[1]
            elif kind == "ND":
                got, exp = f64_bits(rng.next_double()), v[0]
            elif kind == "UV":
                got, exp = f32_bits(rgu_value(rng)), v[0]
            elif kind == "URAB":
                got, exp = rgu_range_int(rng, v[0], v[1]), v[2]
            elif kind == "URM":
                got, exp = rgu_range_max(rng, v[0]), v[1]
            else:  # URF
                got, exp = f32_bits(rgu_range_float(rng, bits_f32(v[0]), bits_f32(v[1]))), v[2]
            if got != exp:
                return False
        return True
    if name == "domain":                     # MapGenerator.DomainSize / MinCapitalDistance
        w, p = ints(a)
        d, m = ints(c)
        return domain_size(w, p) == d and min_capital_distance(w, p) == m
    if name == "round":                      # BattleHelpers.Round
        return battle_round(int(a)) == int(c)
    if name == "minmap":                     # MapDataExtensions.GetMinimumMapSize (spec 09 §3)
        from polygym.engine.setup import minimum_map_size
        return minimum_map_size(int(a)) == int(c) == min(30, max(11, math.ceil(math.sqrt(int(a))) * 3 + 2))
    if name == "prob":                       # capital probability-table helpers (spec 01 §7.5)
        w = int(a)
        prob = [0] * (w * w)
        for cen in b.split(";"):
            cx, cy, dd = ints(cen)
            add_distance_to_probability_table(prob, w, cx, cy, dd)
        sx, ex, sy, ey, total, value, idx = ints(parts[4])
        return (prob == ints(c) and probability_in_range(prob, w, sx, ex, sy, ey) == total
                and index_for_probability_value(prob, w, value, sx, ex, sy, ey) == idx)
    if name == "ocean":                      # MapGenerator.MakeOcean 0x027cadc0
        w, h, conv = ints(a)
        m = MapGen.__new__(MapGen)
        m.W, m.H = w, h
        m.resources = []
        m.tiles = [Tile(i % w, i // w, terrain=t) for i, t in enumerate(ints(b))]
        for t in m.tiles:
            t.altitude = -1 if t.terrain == 1 else (-2 if t.terrain == 2 else 1)
        m.make_ocean(bool(conv))
        return [t.terrain for t in m.tiles] == ints(parts[3]) and [t.altitude for t in m.tiles] == ints(parts[4])
    if name == "fog":                        # FastPath.GetScoreFromSurroundingFogTiles (spec 11 §9)
        idx, r = ints(a)
        return fog_score(ints(b), idx, r) == int(c)
    raise AssertionError(f"unknown vector family {name}")


@pytest.mark.parametrize("family", sorted(EXPECTED_COUNTS))
def test_family_matches_binary(family):
    bad = [line[:160] for line in FAMILIES[family] if not _check(family, line)]
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"
