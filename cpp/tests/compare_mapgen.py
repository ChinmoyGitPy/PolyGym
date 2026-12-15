"""Differential test: the C++ map generator (cpp/tests/mapgen_main.cpp) against polygym/engine/mapgen.py.

    python cpp/tests/compare_mapgen.py --exe build/dev_mapgen/mapgen_main.exe [--maps 2500] [--seed 1]

Both generators get exactly what setup.py's create_game passes: the map seed, width (at least
minimum_map_size(players)), the preset name (MapPreset(x).name, None -> "Continents") and the players
[(tribe key, tribe climate, skin 0)]. Every tile field the generator produces is compared (terrain, altitude,
climate, skin, owner, improvement, resource, continent, capital, ruling city, effects, explored-by) plus the start
tiles. Continents are numbered in creation order on both sides.
"""
import argparse
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from polygym.engine import mapgen as MG  # noqa: E402
from polygym.engine.enums import MapPreset, TribeType  # noqa: E402
from polygym.engine.gamedata import DATA  # noqa: E402
from polygym.engine.setup import minimum_map_size  # noqa: E402

PLAYABLE = [int(t) for t in TribeType if int(t) >= 2]
SPECIAL = [int(TribeType.Aquarion), int(TribeType.Polaris), int(TribeType.Cymanti), int(TribeType.Elyrion),
           int(TribeType.Luxidoor)]

# Number Continent objects in creation order (the C++ side indexes its continent pool the same way).
_COUNTER = [0]
_ORIG_INIT = MG.Continent.__init__


def _numbered_init(self):
    _ORIG_INIT(self)
    self._cid = _COUNTER[0]
    _COUNTER[0] += 1


MG.Continent.__init__ = _numbered_init


def py_map(job):
    seed, width, preset, tribes = job
    _COUNTER[0] = 0
    name = MapPreset(preset).name if preset != 0 else "Continents"
    players = [(DATA.tribes[TribeType(t)].key, DATA.tribes[TribeType(t)].climate, 0) for t in tribes]
    try:
        g = MG.MapGen(seed, width, players, MG.Settings.preset(name), DATA.raw).generate(name)
    except Exception as e:  # noqa: BLE001 - any generator failure must fail on both sides
        return ["ERROR " + type(e).__name__]
    out = []
    for t in g.tiles:
        imp = "-"
        if t.improvement is not None:
            i = t.improvement
            imp = f"{i.type},{i.level},{i.founded},{i.borderSize},{i.production}"
        ruling = "-" if t.rulingCity is None else f"{t.rulingCity[0]},{t.rulingCity[1]}"
        if t.resource == 0:
            res = "ZERO"            # never expected: 0 would be indistinguishable from None in C++
        else:
            res = str(t.resource) if t.resource is not None else "0"
        cont = t.continent._cid if t.continent is not None else -1
        effects = 0
        for e in set(t.effects):
            effects |= 1 << int(e)
        explored = 0
        for p in t.explored_by:
            explored |= 1 << int(p)
        out.append(f"T {t.x} {t.y} {t.terrain} {t.altitude} {t.climate} {t.skin} {t.owner} {imp} {res} {cont} "
                   f"{t.capitalOf} {ruling} {effects} {explored}")
    for p in g.players:
        st = p["startTile"]
        out.append(f"S {st[0]} {st[1]}" if st is not None else "S -1 -1")
    return out


def make_jobs(n_maps, rng):
    jobs = []
    presets = [0, 1, 2, 3, 4, 5, 6]
    for k in range(n_maps):
        preset = presets[k % len(presets)]
        n = rng.randint(2, 16)
        lo = max(11, minimum_map_size(n))
        width = rng.randint(lo, 30)
        if rng.random() < 0.1:
            tribes = [rng.choice(PLAYABLE) for _ in range(n)]          # duplicates allowed (mirror picks)
        else:
            tribes = rng.sample(PLAYABLE, n)
        if rng.random() < 0.35:                                        # put special tribes in small games too
            specials = rng.sample(SPECIAL, min(n, rng.randint(1, 2)))
            for i, s in enumerate(specials):
                if s not in tribes:
                    tribes[i] = s
        r = rng.random()
        if r < 0.05:
            seed = rng.choice([0, 1, 2, 7, 2147483647, -1, -12345, -2147483648])
        else:
            seed = rng.randrange(0, 2 ** 31)
        jobs.append((seed, width, preset, tribes))
    # a few fixed extremes
    jobs.append((12345, 16, 2, [7, 4]))
    jobs.append((1, 30, 3, PLAYABLE[:16]))
    jobs.append((2, 30, 6, PLAYABLE[:16]))
    jobs.append((3, 11, 0, [3, 16]))
    jobs.append((4, 14, 5, PLAYABLE[:16]))
    jobs.append((5, 11, 1, [16, 16]))
    jobs.append((6, 11, 6, [3, 3, 3]))
    return jobs


def cpp_maps(exe, jobs):
    payload = "".join(f"{s} {w} {p} {' '.join(str(t) for t in tr)}\n" for s, w, p, tr in jobs)
    res = subprocess.run([exe, "--batch"], input=payload, capture_output=True, text=True, check=True)
    blocks, cur = [], []
    for line in res.stdout.splitlines():
        if line == "END":
            blocks.append(cur)
            cur = []
        else:
            cur.append(line)
    if len(blocks) != len(jobs):
        raise RuntimeError(f"harness returned {len(blocks)} maps for {len(jobs)} jobs")
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "dev_mapgen", "mapgen_main.exe"))
    ap.add_argument("--maps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    jobs = make_jobs(args.maps, rng)
    t0 = time.perf_counter()
    cpp = cpp_maps(args.exe, jobs)
    t1 = time.perf_counter()
    with mp.Pool(args.workers) as pool:
        py = pool.map(py_map, jobs, chunksize=8)
    t2 = time.perf_counter()
    per_preset, errors, bad = Counter(), Counter(), []
    for job, a, b in zip(jobs, py, cpp):
        preset_name = MapPreset(job[2]).name
        per_preset[preset_name] += 1
        pa = a[0].split()[0] if a and a[0].startswith("ERROR") else None
        pb = b[0].split()[0] if b and b[0].startswith("ERROR") else None
        if pa or pb:
            errors[preset_name] += 1
            if (pa is None) != (pb is None):
                bad.append((job, a[:1], b[:1]))
            continue
        expected_lines = job[1] * job[1] + len(job[3])
        if len(a) != expected_lines:
            bad.append((job, [f"{len(a)} lines, expected {expected_lines}"], b[:1]))
            continue
        if a != b:
            diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            bad.append((job, a[diff:diff + 1], b[diff:diff + 1]))
    print(f"compared {len(jobs)} maps (C++ {t1 - t0:.1f}s, Python {t2 - t1:.1f}s)")
    for k in sorted(per_preset):
        print(f"  {k:12s} {per_preset[k]:5d} maps, {errors[k]} generator errors on both sides")
    if bad:
        print(f"{len(bad)} MISMATCHES; first ones:")
        for job, a, b in bad[:10]:
            seed, w, p, tr = job
            print(f"  job: seed={seed} width={w} preset={p} tribes={tr}")
            print(f"    python: {a}")
            print(f"    c++   : {b}")
        sys.exit(1)
    print("no mismatches")


if __name__ == "__main__":
    main()
