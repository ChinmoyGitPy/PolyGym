"""Explorer scout target selection: ScoutMoveAction.GetNextTargetDefault 0x02783e7c (spec 11 §9).

The scout works on an 11 x 11 window (radius 5) centred on its tile. `fog_score` is
FastPath.GetScoreFromSurroundingFogTiles, checked against 200 binary vectors.
"""
from .enums import ImprovementAbility, ImprovementType, Terrain
from .gamedata import DATA
from . import rules as R

W = 11
RADIUS = 5
CENTER = 60

VALID, CAN_MOVE_OVER, CAN_END_MOVE_ON, FOG, CHECK_FROM_TO, LIGHTHOUSE, MOUNTAIN, READ_ONLY = 1, 2, 4, 8, 16, 32, 64, 128
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def fog_score(look, index, r, width=W):
    """FastPath.GetScoreFromSurroundingFogTiles: rows/cols clamped to the window."""
    row, col = index // width, index % width
    rows = len(look) // width
    n, lh = 0, False
    for y in range(max(0, row - r), min(row + r, rows - 1) + 1):
        for x in range(max(0, col - r), min(col + r, width - 1) + 1):
            f = look[y * width + x]
            n += (f >> 3) & 1
            lh = lh or (f & 0x28) == 0x28
    s = (40 if lh else 73) - 10 * min(n, 4)
    return 9999 if (r == 2 and n == 0 and not lh) else s


def _window_tile(state, frm, i):
    x = frm[0] - RADIUS + i % W
    y = frm[1] - RADIUS + i // W
    return state.tile((x, y))


def next_target(state, player, frm, path, seed):
    moves = DATA.unlocked_movements(player)
    pid = player.id
    look = [0] * (W * W)
    for i in range(W * W):
        t = _window_tile(state, frm, i)
        if t is None:
            continue
        bridge = t.improvement is not None and t.improvement.data.has(ImprovementAbility.Bridge)
        city = t.is_city
        walk = city if bridge else (city or t.terrain in moves)
        f = VALID | (CHECK_FROM_TO if bridge else 0)
        explored = t.get_explored(pid)
        if not explored:
            f |= FOG
        if walk:
            f |= CAN_MOVE_OVER | CAN_END_MOVE_ON
        if t.has_improvement(ImprovementType.LightHouse):
            f |= LIGHTHOUSE
        if explored and t.terrain == Terrain.Mountain:
            f |= MOUNTAIN
        look[i] = f

    dist = [1000 if look[i] & CAN_MOVE_OVER else 9999 for i in range(W * W)]
    queue = [i for i in range(W * W) if look[i] & FOG]
    for i in queue:
        dist[i] = 0
    for i in range(W * W):                       # checkMountains (v != 115)
        if look[i] & (MOUNTAIN | FOG | CAN_MOVE_OVER) == MOUNTAIN | CAN_MOVE_OVER:
            s = fog_score(look, i, 2)
            if s != 9999:
                dist[i] = s + 100
                queue.append(i)
                look[i] |= READ_ONLY
    scout_settings = R.PathSettings(unit=None, player=player, allowed_terrain=moves, port_required_for_water=False,
                                    allow_occupied=True, allow_enemy_tiles=True)
    k = 0
    while queue:
        u = queue[k]
        col = u % W
        step = dist[u] + 100
        r = 1 if col < 10 else 9999
        l = -1 if col > 0 else -9999
        for v in (u + W, u - W, u + r, u + l, u + W + l, u + W + r, u - W + l, u - W + r):
            if v < 0 or v >= W * W or dist[v] <= step or look[v] & READ_ONLY:
                continue
            ok = False
            if look[v] & CHECK_FROM_TO:
                tv, tu = _window_tile(state, frm, v), _window_tile(state, frm, u)
                ok = tv is not None and tu is not None and R.is_tile_accessible(state, tv, tu, scout_settings)
            if look[v] & (VALID | CAN_MOVE_OVER) == VALID | CAN_MOVE_OVER:
                ok = True
            if not ok:
                continue
            s = step
            if step == 100:
                s = 100 if look[v] & FOG else fog_score(look, v, 1) + 100
            dist[v] = s
            queue.append(v)
        if not (k + 1 < len(queue) and k != 498):
            break
        k += 1

    w, kk = 1, 0                                 # ApplyBacktrackingPenalty (v >= 115)
    for p in path:
        dx, dy = p[0] - (frm[0] - RADIUS), p[1] - (frm[1] - RADIUS)
        if 0 <= dx < W and 0 <= dy < W:
            dist[dx + dy * W] += w
        if len(path) < 9:
            w += 1
        else:
            w += kk & 1
            kk += 1

    best, cand = 0x7FFFFFFF, []
    for d, (dx, dy) in enumerate(DIRS):
        v = dist[CENTER + dx + dy * W]
        if v < best:
            best, cand = v, [d]
        elif v == best:
            cand.append(d)
    if best >= 9999:
        return None
    pick = cand[0] if len(cand) == 1 else cand[state.random_hash.range_int(0, len(cand), seed)]
    return state.tile((frm[0] + DIRS[pick][0], frm[1] + DIRS[pick][1]))
