// Port of polygym/engine/scout.py.
#include "scout.hpp"

#include <algorithm>

#include "rules.hpp"

namespace pg {

namespace {
constexpr int W = 11;
constexpr int RADIUS = 5;
constexpr int CENTER = 60;
constexpr int VALID = 1, CAN_MOVE_OVER = 2, CAN_END_MOVE_ON = 4, FOG = 8, CHECK_FROM_TO = 16, LIGHTHOUSE = 32,
              MOUNTAIN = 64, READ_ONLY = 128;
constexpr int DIRS[8][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}, {1, 1}};

Tile* window_tile(GameState& st, XY frm, int i) {
    int x = frm.x - RADIUS + i % W;
    int y = frm.y - RADIUS + i / W;
    return st.tile(x, y);
}
}  // namespace

int scout_fog_score(const int* look, int n, int index, int r, int width) {
    int row = index / width, col = index % width;
    int rows = n / width;
    int cnt = 0;
    bool lh = false;
    for (int y = std::max(0, row - r); y <= std::min(row + r, rows - 1); ++y) {
        for (int x = std::max(0, col - r); x <= std::min(col + r, width - 1); ++x) {
            int f = look[y * width + x];
            cnt += (f >> 3) & 1;
            lh = lh || (f & 0x28) == 0x28;
        }
    }
    int s = (lh ? 40 : 73) - 10 * std::min(cnt, 4);
    return (r == 2 && cnt == 0 && !lh) ? 9999 : s;
}

int scout_next_target(GameState& st, const Player& player, XY frm, const std::vector<XY>& path, uint32_t seed) {
    std::vector<int> moves = R::unlocked_movements(player);
    int pid = player.id;
    int look[W * W] = {0};
    for (int i = 0; i < W * W; ++i) {
        const Tile* t = window_tile(st, frm, i);
        if (t == nullptr) continue;
        bool bridge = t->has_imp && t->imp.data().has(ImprovementAbility::Bridge);
        bool city = t->is_city();
        bool walk = bridge ? city : (city || std::find(moves.begin(), moves.end(), t->terrain) != moves.end());
        int f = VALID | (bridge ? CHECK_FROM_TO : 0);
        bool explored = t->get_explored(pid);
        if (!explored) f |= FOG;
        if (walk) f |= CAN_MOVE_OVER | CAN_END_MOVE_ON;
        if (t->has_improvement(ImprovementType::LightHouse)) f |= LIGHTHOUSE;
        if (explored && t->terrain == Terrain::Mountain) f |= MOUNTAIN;
        look[i] = f;
    }
    int dist[W * W];
    for (int i = 0; i < W * W; ++i) dist[i] = (look[i] & CAN_MOVE_OVER) ? 1000 : 9999;
    std::vector<int> queue;
    for (int i = 0; i < W * W; ++i)
        if (look[i] & FOG) queue.push_back(i);
    for (int i : queue) dist[i] = 0;
    for (int i = 0; i < W * W; ++i) {   // checkMountains (v != 115)
        if ((look[i] & (MOUNTAIN | FOG | CAN_MOVE_OVER)) == (MOUNTAIN | CAN_MOVE_OVER)) {
            int s = scout_fog_score(look, W * W, i, 2);
            if (s != 9999) {
                dist[i] = s + 100;
                queue.push_back(i);
                look[i] |= READ_ONLY;
            }
        }
    }
    R::PathSettings scout_settings;
    scout_settings.unit = nullptr;
    scout_settings.player = &player;
    scout_settings.allowed_terrain = moves;
    scout_settings.port_required_for_water = false;
    scout_settings.allow_occupied = true;
    scout_settings.allow_enemy_tiles = true;
    size_t k = 0;
    while (!queue.empty()) {
        int u = queue[k];
        int col = u % W;
        int step = dist[u] + 100;
        int r = col < 10 ? 1 : 9999;
        int l = col > 0 ? -1 : -9999;
        int nbrs[8] = {u + W, u - W, u + r, u + l, u + W + l, u + W + r, u - W + l, u - W + r};
        for (int v : nbrs) {
            if (v < 0 || v >= W * W || dist[v] <= step || (look[v] & READ_ONLY)) continue;
            bool ok = false;
            if (look[v] & CHECK_FROM_TO) {
                Tile* tv = window_tile(st, frm, v);
                Tile* tu = window_tile(st, frm, u);
                ok = tv != nullptr && tu != nullptr && R::is_tile_accessible(st, *tv, tu, scout_settings);
            }
            if ((look[v] & (VALID | CAN_MOVE_OVER)) == (VALID | CAN_MOVE_OVER)) ok = true;
            if (!ok) continue;
            int s = step;
            if (step == 100) s = (look[v] & FOG) ? 100 : scout_fog_score(look, W * W, v, 1) + 100;
            dist[v] = s;
            queue.push_back(v);
        }
        if (!(k + 1 < queue.size() && k != 498)) break;
        ++k;
    }
    // ApplyBacktrackingPenalty (v >= 115)
    int w = 1, kk = 0;
    for (XY p : path) {
        int dx = p.x - (frm.x - RADIUS), dy = p.y - (frm.y - RADIUS);
        if (dx >= 0 && dx < W && dy >= 0 && dy < W) dist[dx + dy * W] += w;
        if (path.size() < 9) {
            w += 1;
        } else {
            w += kk & 1;
            kk += 1;
        }
    }
    int best = 0x7FFFFFFF;
    std::vector<int> cand;
    for (int d = 0; d < 8; ++d) {
        int v = dist[CENTER + DIRS[d][0] + DIRS[d][1] * W];
        if (v < best) {
            best = v;
            cand.assign(1, d);
        } else if (v == best) {
            cand.push_back(d);
        }
    }
    if (best >= 9999) return -1;
    int pick = cand.size() == 1 ? cand[0]
                                : cand[st.random_hash.range_int(0, static_cast<int>(cand.size()),
                                                                {static_cast<int32_t>(seed)})];
    const Tile* t = st.tile(frm.x + DIRS[pick][0], frm.y + DIRS[pick][1]);
    return t == nullptr ? -1 : st.tile_index(t->xy());
}

}  // namespace pg
