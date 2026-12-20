// Port of polygym/engine/setup.py.
#include "setup.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <queue>
#include <stdexcept>
#include <tuple>

#include "actions.hpp"
#include "mapgen.hpp"
#include "profile.hpp"

namespace pg {

int minimum_map_size(int player_count) {
    int v = static_cast<int>(std::ceil(std::sqrt(double(player_count)))) * 3 + 2;
    return std::min(30, std::max(11, v));
}

// ---- the fairness loop (the reference engine mapgen/select.rs) ----------------------------------------------------------
namespace {

struct Look {
    bool water = false, mountain = false, land = false, city = false, ruin = false;
};

// select.rs turf_score, in float32 (one operation per statement: nothing is fused).
float turf_score(const Look& l, int width, int cost) {
    float num = static_cast<float>(cost);
    num = num - 3.0f;
    float den = static_cast<float>(width);
    den = den * 0.8f;
    den = den - 3.0f;
    float factor = num / den;
    factor = std::min(std::max(factor, 0.0f), 1.0f);
    float score;
    if (l.city) {
        score = -90.0f * factor;
        score = score + 100.0f;
        score = score + 0.1f;
        if (cost == 3)
            score = score + 40.0f;
        else if (cost == 4)
            score = score + 20.0f;
    } else if (l.ruin) {
        score = -3.0f * factor;
        score = score + 5.0f;
        score = score + 0.1f;
        if (cost < 5) score = score + 5.0f;
    } else {
        score = 0.1f;
    }
    if (l.land) {
        float bonus = 1.5f - factor;
        score = score + bonus;
    }
    return score;
}

// select.rs inequality: every tile goes to the capital that reaches it most cheaply; the richest player's score over
// the poorest's.
float map_inequality(const MapGenResult& gen, int width) {
    PG_PROF("select: map_inequality");
    const int n = static_cast<int>(gen.tiles.size());
    std::vector<Look> look(n);
    for (int i = 0; i < n; ++i) {
        const GenTile& t = gen.tiles[i];
        const int imp = t.has_imp ? t.imp.type : 0;
        look[i].water = t.terrain == Terrain::Water || t.terrain == Terrain::Ocean;
        look[i].mountain = t.terrain == Terrain::Mountain;
        look[i].land = t.terrain >= Terrain::Field && t.terrain <= Terrain::Ice;
        look[i].city = imp == ImprovementType::City;
        look[i].ruin = imp == ImprovementType::Ruin;
    }
    const std::vector<XY>& starts = gen.start_tiles;
    const int seats = static_cast<int>(starts.size());
    std::vector<float> scores(seats, 0.0f);
    std::vector<char> visited(n, 0);
    struct Entry {
        bool present = false;
        int cost = 0, seat = 0;
        uint32_t order = 0;
    };
    std::vector<Entry> entry(n);
    // The queue orders by (cost, the order the tile was first reached). That pair is unique among queued items (a
    // tile is queued again only at a strictly lower cost; each tile has its own order), so one 64-bit key, cost
    // above order, pops in the same sequence; the tile is looked up from its order.
    std::vector<uint64_t> waiting;
    waiting.reserve(static_cast<size_t>(n) * 2);
    std::vector<int> tile_of_order(n);
    auto push = [&](int cost, uint32_t order) {
        waiting.push_back((uint64_t(uint32_t(cost)) << 32) | order);
        std::push_heap(waiting.begin(), waiting.end(), std::greater<uint64_t>());
    };
    uint32_t added = 0;
    auto is_start = [&](int x, int y) {
        for (const XY& s : starts)
            if (s.x == x && s.y == y) return true;
        return false;
    };
    auto expand = [&](int index, int seat, int cost) {
        const Look origin = look[index];
        const int cx = index % width, cy = index / width;
        for (int x = cx - 1; x <= cx + 1; ++x) {
            for (int y = cy - 1; y <= cy + 1; ++y) {
                if (x < 0 || y < 0 || x >= width || y >= width) continue;
                const int i = y * width + x;
                if (visited[i] || i == index) continue;
                const Look& target = look[i];
                int step;
                if (target.mountain)
                    step = 4;
                else if (!target.water)
                    step = 1;
                else if (origin.water)
                    step = 4;
                else if (!origin.city)
                    step = 1000;
                else if (is_start(cx, cy))
                    step = 8;
                else
                    step = 16;
                const int nc = cost + step;
                Entry& e = entry[i];
                if (e.present) {
                    if (std::make_pair(nc, seat) < std::make_pair(e.cost, e.seat)) {
                        if (nc < e.cost) push(nc, e.order);
                        e.cost = nc;
                        e.seat = seat;
                    }
                } else {
                    e.present = true;
                    e.cost = nc;
                    e.seat = seat;
                    e.order = added;
                    tile_of_order[added] = i;
                    push(nc, added);
                    ++added;
                }
            }
        }
    };
    for (int s = 0; s < seats; ++s) {
        const int i = starts[s].y * width + starts[s].x;
        visited[i] = 1;
        scores[s] = turf_score(look[i], width, 0);
        expand(i, s, 0);
    }
    while (!waiting.empty()) {
        std::pop_heap(waiting.begin(), waiting.end(), std::greater<uint64_t>());
        const uint64_t top = waiting.back();
        waiting.pop_back();
        const int cost = static_cast<int>(top >> 32);
        const int i = tile_of_order[static_cast<uint32_t>(top)];
        Entry& e = entry[i];
        if (!e.present || e.cost != cost) continue;
        e.present = false;
        visited[i] = 1;
        const int seat = e.seat;
        scores[seat] = scores[seat] + turf_score(look[i], width, cost);
        expand(i, seat, cost);
    }
    for (char v : visited)
        if (!v) throw std::runtime_error("fairness did not visit every tile");
    const float lowest = *std::min_element(scores.begin(), scores.end());
    const float highest = *std::max_element(scores.begin(), scores.end());
    return highest / (lowest > 0.0f ? lowest : 0.001f);
}

// select.rs select: candidates until one is fairer than the limit or the iterations run out; the fairest is kept.
MapGenResult select_map(DotNetRandom& r, int width, const std::vector<MapGenPlayer>& players, int preset) {
    PG_PROF("select: select_map");
    int limit = 50;                                           // MapGeneratorSettings.equalityIterations
    int retries = limit == 1 ? 0 : 15;
    const float equality_limit = static_cast<float>(1.01);   // equalityLimit, f32 0x3f8147ae
    bool have_best = false;
    float best_score = 0.0f;
    MapGenResult best, last;
    int attempts = 0;
    while (attempts < limit) {
        const int seed = r.next();
        last = generate_map(seed, width, players, preset);
        ++attempts;
        const float score = map_inequality(last, width);
        if (score >= -999.0f) {
            // a candidate becomes the best by a swap: `last` is overwritten by the next candidate before it is read
            // again (limit starts at 50, so the `limit == 1` return of `last` below cannot happen)
            if (!have_best || score < best_score) {
                std::swap(best, last);
                best_score = score;
                have_best = true;
                if (score < equality_limit) break;
            } else if (score < equality_limit) {
                std::swap(best, last);
                break;
            }
        } else {
            --retries;
            if (retries > 0) ++limit;
        }
    }
    return limit == 1 ? last : best;
}

}  // namespace

// The map generator's last step (the reference engine's candidate.rs `populate`): no one has explored the four map corners,
// where the lighthouses stand. Undoes a capital's starting reveal of a corner: the tile, its exploration score and
// the lighthouse task it started.
static void unexplore_map_corners(GameState& st) {
    const int w = st.width, h = st.height;
    const XY corners[4] = {XY(0, 0), XY(0, h - 1), XY(w - 1, 0), XY(w - 1, h - 1)};
    for (const XY& c : corners) {
        Tile& t = st.at(c);
        for (int pid = 0; pid < 32; ++pid) {
            if (!((t.explorers >> pid) & 1u)) continue;
            t.explorers &= ~(1u << pid);
            Player* p = st.player(pid);
            if (p == nullptr) continue;
            p->score -= R::EXPLORE_VALUE;
            for (int i = 0; i < p->n_tasks; ++i) {
                if (p->tasks[i].type != TaskType::ExploreLighthouses) continue;
                for (int j = i + 1; j < p->n_tasks; ++j) p->tasks[j - 1] = p->tasks[j];
                --p->n_tasks;
                break;
            }
        }
    }
}

GameState create_game_from_seed(const std::vector<int>& tribes, int32_t seed, const GameSettings& settings) {
    DotNetRandom r(seed);
    const uint32_t gameplay = static_cast<uint32_t>(r.next());
    r.next();   // the village-name seed (names are not modelled)
    return create_game(tribes, 0, gameplay, settings, &r);
}

GameState create_game(const std::vector<int>& tribes, int32_t map_seed, uint32_t seed, const GameSettings& settings,
                      DotNetRandom* candidates) {
    PG_PROF("setup: create_game");
    GameState st;
    st.settings = settings;
    st.seed = seed;
    st.random_hash = XXHash(seed);
    st.version = GAME_VERSION;
    st.state = GameStateState::Lobby;
    for (size_t i = 0; i < tribes.size(); ++i) {
        Player p;
        p.id = static_cast<int>(i) + 1;
        p.tribe = tribes[i];
        p.auto_play = false;
        p.climate = tribes[i];                     // a player's climate is its tribe id
        p.handicap = PLAYER_DEFAULT_HANDICAP;
        st.players.push_back(p);
    }
    {
        Player n;
        n.id = NATURE_PLAYER_ID;
        n.tribe = TribeType::Nature;
        n.auto_play = true;
        n.climate = 0;
        n.handicap = settings.handicap();
        st.players.push_back(n);
    }
    st.reindex_players();
    int width = std::max(settings.map_width, minimum_map_size(st.player_count()));

    std::vector<MapGenPlayer> gen_players;
    for (const auto& p : st.players) {
        if (p.id == NATURE_PLAYER_ID) continue;
        MapGenPlayer g;
        g.tribe = p.tribe;
        g.climate = p.climate;
        g.skin = 0;
        gen_players.push_back(g);
    }
    MapGenResult gen = candidates != nullptr ? select_map(*candidates, width, gen_players, settings.map_preset)
                                             : generate_map(map_seed, width, gen_players, settings.map_preset);

    st.width = width;
    st.height = width;
    st.tiles.resize(gen.tiles.size());
    for (size_t i = 0; i < gen.tiles.size(); ++i) {
        const GenTile& gt = gen.tiles[i];
        Tile& t = st.tiles[i];
        t.x = static_cast<int16_t>(gt.x);
        t.y = static_cast<int16_t>(gt.y);
        t.terrain = gt.terrain;
        t.climate = gt.climate;
        t.skin = gt.skin;
        t.effects = gt.effects;
        t.altitude = static_cast<int8_t>(gt.altitude);
        t.owner = 0;
        t.capital_of = gt.capital_of;
        t.resource = gt.resource;
        if (gt.has_imp) {
            Improvement imp;
            imp.type = gt.imp.type;
            imp.owner = 0;
            imp.founder = 0;
            imp.level = gt.imp.level;
            imp.founded = gt.imp.founded;
            imp.border_size = gt.imp.border_size;
            imp.production = gt.imp.production;
            imp.base_score = gt.imp.type != ImprovementType::City ? DATA.improvements[gt.imp.type].score_reward : 0;
            t.set_improvement(imp);
        }
    }

    // SetTileAsCapital (spec 01 §8.2): ownership, RuleArea(shouldUseActions=false) and a radius-2 reveal.
    size_t k = 0;
    for (auto& p : st.players) {
        if (p.id == NATURE_PLAYER_ID) continue;
        if (k >= gen.start_tiles.size()) break;
        p.start_tile = gen.start_tiles[k++];
        Tile& cap = st.at(p.start_tile);
        cap.capital_of = p.id;
        cap.imp.owner = p.id;
        cap.imp.founder = p.id;
        p.cities = 0;
        A::rule_area(st, p.id, cap, false);
        A::explore_from_tile(st, p.id, cap, 2, false);
    }
    unexplore_map_corners(st);

    // CreateLocalGame step 6: starting stars and the starting unit (can act on turn 0).
    for (auto& p : st.players) {
        if (p.id == NATURE_PLAYER_ID) continue;
        const TribeData& td = DATA.tribes[p.tribe];
        p.currency = td.starting_stars;
        Tile& cap = st.at(p.start_tile);
        int ui = A::train_unit(st, p.id, td.starting_unit, cap, p.start_tile);
        st.units[ui].moved = false;
        st.units[ui].attacked = false;
        A::add_score(st, p.id, R::unit_score(st, st.units[ui]));
    }

    // StartMatchAction.ExecuteDefault (v > 99): every player, Nature included, learns its tribe's starting techs at
    // cost 0 (with their score: Nature's Climbing gives it 100), then State = Started.
    for (auto& p : st.players) {
        for (int tech : DATA.tribes[p.tribe].starting_tech) A::learn_tech(st, p, tech, 0, false);
    }
    st.action_stack.clear();
    st.flag_update_routes = false;
    st.state = GameStateState::Started;
    st.current_turn = 0;
    st.current_player_index = 0;
    return st;
}

}  // namespace pg
