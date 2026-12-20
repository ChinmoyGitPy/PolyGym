// Port of polygym/engine/actions.py (plus `infiltrate` from commands.py).
#include "actions.hpp"
#include "profile.hpp"

#include <algorithm>
#include <deque>
#include <stdexcept>

#include "dotnet_sort.hpp"
#include "scout.hpp"

namespace pg {
namespace A {

namespace {
inline int pymod(int a, int b) { return ((a % b) + b) % b; }

std::vector<int> all_player_ids(const GameState& st) {
    std::vector<int> ids;
    for (const auto& p : st.players) ids.push_back(p.id);
    return ids;
}
}  // namespace

// =================================================================================================
// Constructors
// =================================================================================================
Action make(AK kind, int pid) {
    Action a;
    a.kind = kind;
    a.pid = pid;
    return a;
}
Action increase_currency(int pid, int amount) {
    Action a = make(AK::IncreaseCurrency, pid);
    a.i0 = amount;
    return a;
}
Action increase_score(int pid, int amount) {
    Action a = make(AK::IncreaseScore, pid);
    a.i0 = amount;
    return a;
}
Action decrease_score(int pid, int amount) {
    Action a = make(AK::DecreaseScore, pid);
    a.i0 = amount;
    return a;
}
Action at(AK kind, int pid, XY coords) {
    Action a = make(kind, pid);
    a.a = coords;
    return a;
}
Action with_i0(AK kind, int pid, int v) {
    Action a = make(kind, pid);
    a.i0 = v;
    return a;
}
Action at_i0(AK kind, int pid, XY coords, int v) {
    Action a = at(kind, pid, coords);
    a.i0 = v;
    return a;
}
Action update_city_connections(int pid, const std::vector<int>& ids) {
    Action a = make(AK::UpdateCityConnections, pid);
    a.ids.assign(ids.begin(), ids.end());
    return a;
}
Action run_deferred(int pid) { return make(AK::RunDeferred, pid); }
Action train(int pid, int utype, XY coords, int cost) {
    Action a = at(AK::Train, pid, coords);
    a.i0 = utype;
    a.i1 = cost;
    a.f0 = false;
    return a;
}
Action infiltrate(int pid, XY origin, XY target) {
    Action a = at(AK::Infiltrate, pid, origin);
    a.b = target;
    return a;
}
Action train_facing(int pid, int utype, XY coords, int cost, XY facing_target) {
    Action a = train(pid, utype, coords, cost);
    a.f0 = true;
    a.b = facing_target;
    return a;
}
Action move(int pid, int unit_id, const std::vector<XY>& path, int reason) {
    Action a = make(AK::Move, pid);
    a.i0 = unit_id;
    a.path = path;
    a.i1 = reason;
    return a;
}
Action attack(int pid, XY origin, XY target, int damage, bool move_to) {
    Action a = make(AK::Attack, pid);
    a.a = origin;
    a.b = target;
    a.i0 = damage;
    a.f0 = move_to;
    return a;
}
Action build(int pid, int itype, XY coords, bool deduct_cost) {
    Action a = at(AK::Build, pid, coords);
    a.i0 = itype;
    a.f0 = deduct_cost;
    return a;
}
static Action increase_population(int pid, XY source, XY target) {
    Action a = make(AK::IncreasePopulation, pid);
    a.a = source;
    a.b = target;
    return a;
}
static Action decrease_population(int pid, XY target) {
    Action a = make(AK::DecreasePopulation, pid);
    a.b = target;
    return a;
}
static Action meet(int pid, int other, XY coords) { return at_i0(AK::Meet, pid, coords, other); }
static Action destroy_embassy(int pid, int other) { return with_i0(AK::DestroyEmbassy, pid, other); }
static Action game_over(int pid, int winner) { return with_i0(AK::GameOver, pid, winner); }
static Action disband(int pid, XY coords, bool get_paid) {
    Action a = at(AK::DisbandUnit, pid, coords);
    a.f0 = get_paid;
    return a;
}
static Action heal(int pid, XY coords, int fixed) { return at_i0(AK::Heal, pid, coords, fixed); }
static Action freeze_area(int pid, XY coords, int radius, bool freeze_units, bool only_owned) {
    Action a = at_i0(AK::FreezeArea, pid, coords, radius);
    a.f0 = freeze_units;
    a.f1 = only_owned;
    return a;
}
static Action freeze_unit(int pid, XY origin, XY target, int damage) {
    Action a = make(AK::FreezeUnit, pid);
    a.a = origin;
    a.b = target;
    a.i0 = damage;
    return a;
}
static Action poison_unit(int pid, XY origin, XY target) {
    Action a = make(AK::PoisonUnit, pid);
    a.a = origin;
    a.b = target;
    return a;
}
static Action scout_move(int pid, int unit_id, int remaining, uint32_t seed, XY frm, const std::vector<XY>& path) {
    Action a = at(AK::ScoutMove, pid, frm);
    a.i0 = unit_id;
    a.i1 = remaining;
    a.i2 = static_cast<int32_t>(seed);
    a.path = path;
    return a;
}

void push_sub(GameState& st, std::vector<Action>& actions) {
    for (auto it = actions.rbegin(); it != actions.rend(); ++it) st.action_stack.push_back(std::move(*it));
}

// =================================================================================================
// Bookkeeping
// =================================================================================================
// the reference engine's step.rs add_score: the score (never below 0 here; the engine's u32 would wrap), and when it reaches
// the score limit while the match is on and the match is decided, GameOver for the scorer after it.
void add_score(GameState& st, int pid, int amount) {
    Player* p = st.player(pid);
    if (p == nullptr) return;
    p->score = std::max(0, p->score + amount);
    const int limit = st.settings.rules.score_limit;
    if (limit > 0 && p->score >= limit && st.state == GameStateState::Started) {
        int w;
        if (R::try_get_winner(st, &w)) push(st, game_over(pid, w));
    }
}

void push_game_over_if_won(GameState& st, int pid) {
    int w;
    if (R::try_get_winner(st, &w)) push(st, game_over(pid, w));
}

// =================================================================================================
// Tasks (spec 06 §3)
// =================================================================================================
// the reference engine's step.rs EnableTask: a new task is started and evaluated at once.
void enable_task(GameState& st, Player* player, int ttype) {
    if (player == nullptr || player->get_task(ttype) != nullptr) return;
    Task t;
    t.type = ttype;
    t.started = true;
    player->tasks[player->n_tasks++] = t;
    check_task(st, player, ttype);
}

static bool task_completed_now(GameState& st, Player& player, Task& task) {
    switch (task.type) {
        case TaskType::Pacifist: return task.counter >= 5;
        case TaskType::Genius:
            for (int x : DATA.all_tech_for_tribe(player.tribe))
                if (!player.has_tech(x)) return false;
            return true;
        case TaskType::Network: {
            int n = 0;
            for (const auto& tl : st.tiles)
                if (tl.is_city() && tl.owner == player.id && tl.xy() != player.start_tile &&
                    tl.imp.connected_to_capital_of == player.id)
                    ++n;
            return n >= 5;
        }
        case TaskType::Wealth: return player.currency >= 100;
        case TaskType::Killer: return player.kills >= 10;
        case TaskType::Metropolis:
            for (const auto& tl : st.tiles)
                if (tl.is_city() && tl.owner == player.id && tl.imp.level >= 5) return true;
            return false;
        case TaskType::Explorer:
            for (const auto& tl : st.tiles)
                if (!tl.get_explored(player.id)) return false;
            return true;
        case TaskType::Convert: return task.counter >= 3;   // the reference engine's step.rs: three conversions
        case TaskType::ExploreLighthouses: {
            int W = st.width, H = st.height;
            XY corners[4] = {XY(0, 0), XY(0, H - 1), XY(W - 1, 0), XY(W - 1, H - 1)};
            for (XY c : corners)
                if (!st.tile(c)->get_explored(player.id)) return false;
            return true;
        }
        default: return false;
    }
}

void check_task(GameState& st, Player* player, int ttype) {
    if (player == nullptr) return;
    Task* task = player->get_task(ttype);
    if (task == nullptr || !task->started || task->completed) return;
    if (task_completed_now(st, *player, *task)) task->completed = true;
}

void reset_pacifist(GameState&, Player* player) {
    Task* task = player != nullptr ? player->get_task(TaskType::Pacifist) : nullptr;
    if (task != nullptr) task->counter = 0;
}

// =================================================================================================
// Exploration & meeting (spec 04 §5, spec 06 §1)
// =================================================================================================
void explore_tile(GameState& st, int pid, Tile& tile, bool use_actions) {
    if (tile.get_explored(pid)) return;
    tile.set_explored(pid);
    st.flag_update_routes = true;
    Player* player = st.player(pid);
    if (use_actions)
        push(st, increase_score(pid, R::EXPLORE_VALUE));
    else
        add_score(st, pid, R::EXPLORE_VALUE);
    if (player == nullptr || pid == NATURE_PLAYER_ID) return;
    Unit* u = R::visible_unit(st, tile, pid);
    if (u != nullptr && u->owner != pid && u->owner != NATURE_PLAYER_ID && !player->knows(u->owner)) {
        if (use_actions) push(st, meet(pid, u->owner, tile.xy()));
    }
    if (tile.is_city() && tile.owner != 0 && tile.owner != pid && !player->knows(tile.owner)) {
        if (use_actions) push(st, meet(pid, tile.owner, tile.xy()));
    }
    if (tile.has_improvement(ImprovementType::LightHouse)) {
        XY cap = R::current_capital(st, *player);
        if (use_actions) {
            if (!cap.null()) push(st, increase_population(pid, tile.xy(), cap));
            push(st, at(AK::ImprovementLevelUp, pid, tile.xy()));
        }
        enable_task(st, player, TaskType::ExploreLighthouses);
        check_task(st, player, TaskType::ExploreLighthouses);
    }
}

// ActionUtils.ExploreFromTile: Mountain observers see radius 2. With actions it is the reference engine's explore.rs
// explore_from: an Explore action for each unexplored tile of the sorted area, queued from its far end (the nearest runs
// first), so a tile is explored and scored only when its action runs.
void explore_from_tile(GameState& st, int pid, const Tile& tile, int sight, bool use_actions) {
    if (tile.terrain == Terrain::Mountain) sight = 2;
    const auto area = st.area_sorted(tile.xy(), sight, true, true);
    if (!use_actions) {
        for (int ti : area) explore_tile(st, pid, st.tiles[ti], false);
        return;
    }
    for (auto it = area.rbegin(); it != area.rend(); ++it)
        if (!st.tiles[*it].get_explored(pid)) push(st, at(AK::Explore, pid, st.tiles[*it].xy()));
}

// =================================================================================================
// Population, levels, rewards (spec 05 §3.4, spec 11 §3)
// =================================================================================================
static void level_up_city(GameState& st, int pid, Tile& city) {
    Improvement& imp = city.imp;
    imp.level_up();
    push(st, increase_score(city.owner, R::level_up_score(imp)));
    enable_task(st, st.player(city.owner), TaskType::Metropolis);
    CommandTrigger tr;
    tr.player_id = city.owner;
    tr.type = CommandTriggerType::CityLevelUp;
    tr.coordinates = city.xy();
    st.pending_triggers.push_back(tr);
}

static int update_improvement_level(GameState& st, int pid, Tile& tile) {
    int target = R::calculate_improvement_level(st, tile);
    int cur = tile.imp.level;
    if (tile.imp.type != ImprovementType::City) {
        for (int k = 0; k < std::max(0, target - cur); ++k) push(st, at(AK::ImprovementLevelUp, pid, tile.xy()));
        for (int k = 0; k < std::max(0, cur - target); ++k)
            push(st, at_i0(AK::ImprovementLevelDown, pid, tile.xy(), 1));
    }
    return target;
}

static void check_surrounding_area(GameState& st, int pid, const Tile& tile) {
    for (int ti : st.area(tile.xy(), 1, true, true)) {
        Tile& t = st.tiles[ti];
        if (t.has_imp && !t.imp.data().adjacency_improvements.empty()) update_improvement_level(st, pid, t);
    }
}

// =================================================================================================
// Territory, capture, connections (spec 11 §1, §2, §4, §11)
// =================================================================================================
static std::vector<int> city_area_sorted(GameState& st, const Tile& city) {
    std::vector<int> out;
    XY c = city.xy();
    for (int ti : st.area_sorted(c, city.imp.border_size, true, true)) {
        const Tile& t = st.tiles[ti];
        if (t.ruling_city.null() || t.ruling_city == c) out.push_back(ti);
    }
    return out;
}

// the reference engine's polaris.rs spreading: the climate is a tribe with the Spread ability (Polaris).
static bool spreading_climate(int climate) {
    return climate >= 0 && climate < TribeType::kCount && DATA.tribes[climate].has(TribeAbility::Spread);
}

// the reference engine's polaris.rs restore_climate: on a tile carrying a spreading tribe's climate, the player's own climate
// comes back on land (not ice) for a player who does not spread, or on land of another skin for one who does.
static bool restore_climate(Player& player, const Tile& tile, Action* out) {
    if (!spreading_climate(tile.climate)) return false;
    if (player.climate == 0) player.climate = player.tribe;
    const int mine = player.climate;
    const bool land = tile.terrain == Terrain::Field || tile.terrain == Terrain::Mountain ||
                      tile.terrain == Terrain::Forest || tile.terrain == Terrain::Ice;
    if (!spreading_climate(mine)) {
        if (!land || tile.terrain == Terrain::Ice) return false;
    } else if (!land || tile.skin == player.skin) {
        return false;
    }
    *out = at_i0(AK::ChangeClimate, player.id, tile.xy(), mine);
    return true;
}

// the reference engine's polaris.rs claim_area, over a taken city area from its far end: Polaris freezes each tile, a
// non-spreading player restores its climate on spread-climate tiles; then each tile re-levels the adjacency
// improvements around it.
static void claim_area(GameState& st, int pid, const std::vector<int>& tiles) {
    Player* player = st.player(pid);
    const bool spreads = DATA.tribes[player->tribe].has(TribeAbility::Spread);
    for (int ti : tiles) {
        Tile& t = st.tiles[ti];
        if (spreads) {
            if (player->tribe == TribeType::Polaris)
                push(st, at(AK::FreezeTile, pid, t.xy()));
            else
                push(st, at_i0(AK::ChangeClimate, pid, t.xy(), player->climate != 0 ? player->climate : player->tribe));
        } else {
            Action a;
            if (restore_climate(*player, t, &a)) push(st, std::move(a));
        }
        check_surrounding_area(st, pid, t);
    }
}

// With actions (a city's border growth) as the reference engine's reward.rs expand_city: a claimed tile's improvement is
// scored as it was before the claim (an unowned one scores nothing), then the area is claimed from its far end.
void rule_area(GameState& st, int pid, Tile& city, bool use_actions) {
    Player* player = st.player(pid);
    XY cc = city.xy();
    for (int ti : st.area(cc, city.imp.border_size, true, true)) {
        Tile& t = st.tiles[ti];
        if (t.ruling_city.null() || t.ruling_city == cc) {
            int prev = t.owner;
            const bool has_before = use_actions && t.has_imp;
            const int before = has_before ? R::improvement_score(st, t) : 0;
            t.owner = pid;
            t.ruling_city = cc;
            if (t.is_city()) {
                player->cities += 1;
                Player* prevp = prev != 0 ? st.player(prev) : nullptr;
                if (prevp != nullptr) {
                    prevp->cities -= 1;
                    if (use_actions && prevp->id != pid && !R::is_alive(st, *prevp))
                        push(st, with_i0(AK::WipePlayer, pid, prevp->id));
                }
            }
            if (prev != pid) {
                int s = R::TILE_VALUE + (has_before ? before : (t.has_imp ? R::improvement_score(st, t) : 0));
                if (use_actions) {
                    push(st, increase_score(pid, s));
                    if (prev != 0 && prev != NATURE_PLAYER_ID && st.player(prev) != nullptr)
                        push(st, decrease_score(prev, s));
                } else {
                    add_score(st, pid, s);
                    if (prev != 0 && prev != NATURE_PLAYER_ID) add_score(st, prev, -s);
                }
            }
            if (!use_actions) explore_tile(st, pid, t, false);
        } else if (!use_actions) {
            explore_tile(st, pid, t, false);
        }
    }
    if (use_actions) {
        std::vector<int> area = city_area_sorted(st, city);
        std::reverse(area.begin(), area.end());
        claim_area(st, pid, area);
        // the reference engine's capture.rs / reward.rs expand_city: last, an Explore for each unexplored tile of the square
        // (x outer, y inner), so they run first
        for (int ti : st.area(city.xy(), city.imp.border_size, true, true))
            if (!st.tiles[ti].get_explored(pid)) push(st, at(AK::Explore, pid, st.tiles[ti].xy()));
    }
}

void modify_relations_from_attack(GameState& st, Player& attacker, int opp_id) {
    if (opp_id == 0 || opp_id == NATURE_PLAYER_ID || st.player(opp_id) == nullptr) return;
    Player* opp = st.player(opp_id);
    DiplomacyRelation& r = attacker.relation(opp_id);
    r.previous_attack_turn = r.last_attack_turn;
    r.last_attack_turn = st.current_turn;
    opp->relation(attacker.id).previous_attack_turn = st.current_turn;
    push(st, destroy_embassy(attacker.id, opp_id));
    push(st, destroy_embassy(opp_id, attacker.id));
}

static void exec_capture_city(GameState& st, const Action& act) {
    int pid = act.pid;
    Tile& C = st.at(act.a);
    XY cc = C.xy();
    Player* player = st.player(pid);
    if (C.unit >= 0 && !st.units[C.unit].has(UnitAbility::Independent)) st.units[C.unit].home = cc;
    for (auto& t : st.tiles) {
        if (t.unit < 0) continue;
        Unit& u = st.units[t.unit];
        if (u.owner != pid && u.home == cc) u.home = NULL_XY;
    }
    player->cities += 1;
    int old = C.owner;
    Player* oldp = old != 0 ? st.player(old) : nullptr;
    if (oldp != nullptr) oldp->cities -= 1;
    std::vector<int> area = city_area_sorted(st, C);
    std::reverse(area.begin(), area.end());
    std::vector<Action> queued;
    std::vector<int> new_tiles;
    for (int ti : area) {
        Tile& t = st.tiles[ti];
        if (t.owner != pid) {
            int s = R::TILE_VALUE + ((t.has_imp && &t != &C) ? R::improvement_score(st, t) : 0);
            queued.push_back(increase_score(pid, s));
            if (t.owner == 0)
                new_tiles.push_back(ti);
            else
                queued.push_back(decrease_score(t.owner, s));
        }
        t.owner = pid;
        t.ruling_city = cc;
    }
    if (C.imp.level > 1) {
        enable_task(st, player, TaskType::Metropolis);
        check_task(st, player, TaskType::Metropolis);
    }
    for (auto& q : queued) st.action_stack.push_back(std::move(q));
    for (int ti : new_tiles) {
        Tile& t = st.tiles[ti];
        if (t.has_imp && &t != &C) {
            int n = R::population_at_level(t.imp.data(), t.imp.level);
            for (int k = 0; k < n; ++k) push(st, increase_population(pid, t.xy(), cc));
        }
    }
    push_game_over_if_won(st, pid);
    if (oldp != nullptr && !R::is_alive(st, *oldp)) push(st, with_i0(AK::WipePlayer, pid, oldp->id));
    int score = R::improvement_score(st, C);
    add_score(st, pid, score);
    if (old != 0) push(st, decrease_score(old, score));
    std::vector<int> area2 = city_area_sorted(st, C);
    std::reverse(area2.begin(), area2.end());
    claim_area(st, pid, area2);
    for (int ti : st.area(cc, C.imp.border_size, true, true)) {
        const Tile& t = st.tiles[ti];
        if (!t.get_explored(pid)) push(st, at(AK::Explore, pid, t.xy()));
    }
    if (C.capital_of != 0) {
        Player* cap_owner = st.player(C.capital_of);
        if (cap_owner != nullptr) {
            for (const auto& p : st.players)
                if (R::embassy_level(*cap_owner, p.id) > 0) push(st, destroy_embassy(p.id, cap_owner->id));
        }
    }
    if (old != 0 && oldp != nullptr) modify_relations_from_attack(st, *player, old);
    C.terrain = Terrain::Field;
    if (st.player(pid) != nullptr && DATA.tribes[player->tribe].has(TribeAbility::Flooded))
        C.flood();
    else
        C.drain();
}

constexpr int CONNECTION_SEARCH_CAP = 10000;   // the game's cap on dequeues in its connected-cities search

// MapDataExtensions.FindConnectedCities as the reference engine runs it (routes.rs `connected`, `visited_from`): from the
// capital, a first-in-first-out queue that marks a tile visited when it is dequeued and, on every dequeue, queues each
// open neighbour not yet visited, so a tile is queued once per neighbour dequeued before it was visited; it stops
// after 10,000 dequeues, which on a dense road network ends it before it reaches everything. A connection opens from
// a tile to a neighbour (in the order dx -1..1, dy -1..1) when the neighbour is unowned, the tile's own owner's, at
// peace with it, or the tile is unowned; and both are connectable (a road, a city or a route improvement) or both
// carry a route. Returns the tiles visited; `start_i` is the capital's index, or -1 when there is no search.
// Reused buffers for the search (one set per thread: games on different threads do not share them).
struct ConnectionScratch {
    std::vector<int8_t> connectable;   // -1 unknown, else 0/1
    std::vector<uint8_t> listed, waiting, n_open;
    std::vector<int> open;             // tile i's open neighbours: open[8 * i .. 8 * i + n_open[i])
    std::vector<int> queue;            // first in, first out from `head`
};
static thread_local ConnectionScratch g_connection_scratch;

static std::vector<uint8_t> connected_tiles(GameState& st, const Player& player, int& start_i) {
    const size_t n = st.tiles.size();
    std::vector<uint8_t> visited(n, 0);
    start_i = -1;
    const Tile* start = st.tile(player.start_tile);
    if (start == nullptr || start->owner != player.id) return visited;
    start_i = st.tile_index(start->xy());
    ConnectionScratch& S = g_connection_scratch;
    S.connectable.assign(n, -1);
    S.listed.assign(n, 0);
    S.waiting.assign(n, 0);
    S.n_open.assign(n, 0);
    if (S.open.size() < 8 * n) S.open.resize(8 * n);
    auto is_connectable = [&](int i) {
        if (S.connectable[i] < 0) {
            const Tile& t = st.tiles[i];
            S.connectable[i] = (t.has_road || (t.has_imp && (t.is_city() || t.imp.data().is_route_opener()))) ? 1 : 0;
        }
        return S.connectable[i] == 1;
    };
    auto open_neighbours = [&](int ui) {   // listed on first use (a tile's list depends only on the map)
        if (!S.listed[ui]) {
            S.listed[ui] = 1;
            const Tile& u = st.tiles[ui];
            const Player* owner = st.player(u.owner);
            int* out = &S.open[8 * size_t(ui)];
            int m = 0;
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    if (dx == 0 && dy == 0) continue;
                    const Tile* v = st.tile(u.x + dx, u.y + dy);
                    if (v == nullptr) continue;
                    const int to = v->owner;
                    if (!(to == 0 || to == u.owner || owner == nullptr || R::has_peace_with(owner, to))) continue;
                    const int vi = st.tile_index(v->xy());
                    if ((is_connectable(ui) && is_connectable(vi)) || (u.has_route && v->has_route)) out[m++] = vi;
                }
            }
            S.n_open[ui] = static_cast<uint8_t>(m);
        }
    };
    std::vector<uint8_t>& waiting = S.waiting;
    std::vector<int>& queue = S.queue;
    queue.clear();
    queue.push_back(start_i);
    size_t head = 0;
    waiting[start_i] = 1;
    int unvisited_waiting = 1;
    for (int k = 0; k < CONNECTION_SEARCH_CAP && head < queue.size(); ++k) {
        const int ui = queue[head++];
        if (!visited[ui]) {
            visited[ui] = 1;
            --unvisited_waiting;
        }
        open_neighbours(ui);
        const int* nb = &S.open[8 * size_t(ui)];
        for (int j = 0, m = S.n_open[ui]; j < m; ++j) {
            const int vi = nb[j];
            if (visited[vi]) continue;
            queue.push_back(vi);
            if (!waiting[vi]) {
                waiting[vi] = 1;
                ++unvisited_waiting;
            }
        }
        if (unvisited_waiting == 0) break;   // every neighbour of a visited tile is visited: nothing more to visit
    }
    return visited;
}

static void exec_update_city_connections(GameState& st, const Action& act) {
    for (int pid : act.ids) {
        Player* p = st.player(pid);
        if (p == nullptr || pid == NATURE_PLAYER_ID) continue;
        int start_i = -1;
        const std::vector<uint8_t> visited = connected_tiles(st, *p, start_i);
        for (size_t i = 0; i < st.tiles.size(); ++i) {
            const Tile& t = st.tiles[i];
            if (!t.is_city() || t.owner != pid) continue;
            const int rec = t.imp.connected_to_capital_of;
            // the capital is never one of its own connected cities: a connection it keeps is dropped
            const bool reached = start_i >= 0 && static_cast<int>(i) != start_i && visited[i];
            if (reached) {
                if (rec == 0)
                    push(st, at(AK::ConnectCity, pid, t.xy()));
                else if (rec != pid)
                    push(st, at(AK::ChangeCityConnection, pid, t.xy()));
            } else if (rec != 0) {
                push(st, at(AK::DisconnectCity, pid, t.xy()));
            }
        }
    }
}

static void find_path_between_routers(GameState& st, const Player& player, const Tile& a, const Tile& b,
                                      const std::vector<int>& moves, std::vector<XY>& out) {
    out.clear();
    const ImprovementData& ad = a.imp.data();
    if (chebyshev(a.xy(), b.xy()) > ad.range) return;
    const ImprovementData& bd = b.imp.data();
    std::vector<int> allowed;
    for (int t : ad.routes) {
        bool in_b = std::find(bd.routes.begin(), bd.routes.end(), t) != bd.routes.end();
        bool in_moves = std::find(moves.begin(), moves.end(), t) != moves.end();
        if ((in_b && in_moves) || b.is_city()) allowed.push_back(t);
    }
    if (allowed.empty()) return;
    R::PathSettings s = R::settings_for_router(st, &player, allowed);
    if (!R::get_path(st, a.xy(), b.xy(), ad.range, s, &out)) out.clear();
}

static void exec_update_routes(GameState& st) {
    for (auto& t : st.tiles) {
        t.had_route = t.has_route;
        t.has_route = false;
    }
    std::vector<XY> path;
    for (const auto& p : st.players) {
        if (p.id == NATURE_PLAYER_ID) continue;
        std::vector<int> routers, cities;
        for (size_t i = 0; i < st.tiles.size(); ++i) {
            const Tile& t = st.tiles[i];
            if (t.owner == p.id && t.has_imp && t.imp.data().is_route_opener()) routers.push_back(int(i));
            if (t.owner == p.id && t.is_city()) cities.push_back(int(i));
        }
        std::vector<int> moves = R::unlocked_movements(p);
        for (size_t i = 0; i < routers.size(); ++i) {
            const Tile& a = st.tiles[routers[i]];
            for (size_t j = i + 1; j < routers.size(); ++j) {
                find_path_between_routers(st, p, a, st.tiles[routers[j]], moves, path);
                for (XY c : path) st.at(c).has_route = true;
            }
            if (a.imp.data().has(ImprovementAbility::Network)) {
                for (int ci : cities) {
                    find_path_between_routers(st, p, a, st.tiles[ci], moves, path);
                    for (XY c : path) st.at(c).has_route = true;
                }
            }
        }
    }
}

// =================================================================================================
// Units: train, move, attack, kill, heal (spec 03, spec 04 §4, spec 05 §5)
// =================================================================================================
// the reference engine's units.rs make_exhausted (capture, ruins, a cleared tile effect): the unit is spent and loses
// DoubleReady and Boosted, and every unit following it in a chain is spent too.
void make_exhausted(GameState& st, Unit& unit) {
    unit.make_exhausted();
    unit.remove_effect(UnitEffect::DoubleReady);
    unit.remove_effect(UnitEffect::Boosted);
    std::vector<int32_t> seen;
    int32_t f = unit.follower;
    while (f) {
        Unit* nxt = st.find_unit(f);
        if (nxt == nullptr || nxt == &unit || std::find(seen.begin(), seen.end(), nxt->id) != seen.end()) break;
        seen.push_back(nxt->id);
        nxt->make_exhausted();
        f = nxt->follower;
    }
}

int new_unit(GameState& st, int pid, int utype, XY coords, XY home) {
    const UnitData& data = DATA.units[utype];
    Unit u;
    u.id = st.next_unit_id();
    u.owner = pid;
    u.type = utype;
    u.coordinates = coords;
    u.home = home;
    u.health = data.health;
    u.created_turn = st.current_turn;
    u.moved = true;
    u.attacked = true;
    u.previous_turn_end_coordinates = coords;
    u.direction = static_cast<int8_t>(facing_centre(st.width, st.height, coords));   // units.rs create_unit
    return st.add_unit(u);
}

int train_unit(GameState& st, int pid, int utype, Tile& tile, XY home) {
    int ui = new_unit(st, pid, utype, tile.xy(), home);
    if (st.units[ui].data().is_vehicle()) {
        int tribe = st.player(pid)->tribe;
        int pi = new_unit(st, pid, DATA.unit_override(UnitType::Warrior, tribe), tile.xy(), home);
        st.units[ui].passenger = pi;
    }
    tile.unit = ui;
    return ui;
}

// the reference engine's units.rs train: the cost is paid (never below 0). On an occupied tile train_on_occupied queues a free
// Train of the tribe's unit after pushing (or killing) the occupant. Otherwise the unit is made (facing the map's
// centre, or the facing target), a Tentacles unit strikes its neighbours, it explores, the area around it re-levels,
// and its score comes first (queued last).
static void exec_train(GameState& st, const Action& act) {
    Player* p = st.player(act.pid);
    Tile* tp = st.tile(act.a);
    if (p == nullptr || tp == nullptr) return;
    Tile& tile = *tp;
    p->currency = std::max<int>(0, p->currency - act.i1);
    if (tile.unit >= 0) {
        train_on_occupied_space(st, act.pid, act.a, DATA.unit_override(act.i0, p->tribe));
        return;
    }
    // units.rs create_unit: a unit made in a city belongs to it, unless independent; one made anywhere else has no
    // home city
    const bool independent = DATA.units[act.i0].has(UnitAbility::Independent);
    const XY home = tile.is_city() && !independent ? act.a : NULL_XY;
    const int ui = train_unit(st, act.pid, act.i0, tile, home);
    if (act.f0) st.units[ui].direction = static_cast<int8_t>(facing_direction(act.a, act.b));
    const int amount = R::unit_score(st, st.units[ui]);
    if (st.units[ui].has(UnitAbility::Tentacles)) {
        area_damage(st, ui);
        update_tentacles(st);
    }
    explore_from_tile(st, act.pid, tile, st.units[ui].data().sight_range(), true);
    check_surrounding_area(st, act.pid, tile);
    push(st, increase_score(act.pid, amount));
}

static void try_push_unit(GameState& st, int pid, Tile& tile) {
    const Unit& occ = st.units[tile.unit];
    int d0 = occ.direction < 8 ? occ.direction : 0;
    if (occ.owner != pid) d0 = (d0 + 4) % 8;
    const Tile* fallback = nullptr;
    std::vector<XY> path;
    for (int i = 1; i < 9; ++i) {
        int s = (i % 2) ? 1 : -1;
        int d = pymod(d0 + s * (i >> 1), 8);
        const Tile* cand = st.tile(tile.x + DIR_DX[d], tile.y + DIR_DY[d]);
        if (cand == nullptr || cand->unit >= 0) continue;
        if (occ.data().is_vehicle() && tile.is_water() && cand->is_land()) {
            if (fallback == nullptr) fallback = cand;
            continue;
        }
        if (R::get_path(st, tile.xy(), cand->xy(), 1, occ, &path)) {
            push(st, move(occ.owner, occ.id, path, MoveReason::Push));
            return;
        }
    }
    if (fallback != nullptr) {
        if (R::get_path(st, tile.xy(), fallback->xy(), 1, occ, &path)) {
            push(st, move(occ.owner, occ.id, path, MoveReason::Push));
            return;
        }
    }
    push(st, at(AK::KillUnit, pid, tile.xy()));
}

// ActionUtils.TrainUnitOnOccupiedSpace (the reference engine's units.rs train_on_occupied): the Train first pushed, then
// push/kill the occupant (LIFO: the push runs first); an Invisible occupant of a player not at peace is revealed
// before that.
void train_on_occupied_space(GameState& st, int pid, XY coords, int utype) {
    Tile& tile = st.at(coords);
    push(st, train(pid, utype, coords, 0));
    if (tile.unit >= 0) {
        const int occ_i = tile.unit;
        try_push_unit(st, pid, tile);
        const Unit& occ = st.units[occ_i];
        if (occ.has_effect(UnitEffect::Invisible) && occ.owner != pid &&
            !(occ.owner != 0 && R::has_peace_with(st.player(pid), occ.owner)))
            push(st, at(AK::Reveal, pid, coords));
    }
}

void update_tentacles(GameState& st) {
    for (auto& t : st.tiles) t.remove_effect(TileEffect::Tentacle);
    for (auto& t : st.tiles) {
        if (t.unit < 0) continue;
        const Unit& u = st.units[t.unit];
        if (u.has(UnitAbility::Tentacles) && !u.has_effect(UnitEffect::Frozen)) {
            for (int ni : st.neighbors(t.xy())) st.tiles[ni].add_effect(TileEffect::Tentacle);
        }
    }
}

int tentacle_owner(GameState& st, const Tile& tile, const Player& player) {
    for (int ni : st.neighbors(tile.xy())) {
        const Tile& n = st.tiles[ni];
        if (n.unit < 0) continue;
        const Unit& u = st.units[n.unit];
        if (u.has(UnitAbility::Tentacles) && !u.has_effect(UnitEffect::Frozen) && u.owner != player.id &&
            !R::has_peace_with(&player, u.owner))
            return ni;
    }
    return -1;
}

static void spawn_spore_resource(GameState& st, int pid, const Tile& tile) {
    push(st, at_i0(AK::CreateResource, pid, tile.xy(), ResourceType::Spores));
    if (tile.is_water()) push(st, build(pid, ImprovementType::Algae, tile.xy(), false));
}

static void check_step_on_poison(GameState& st, Unit& unit, const Tile& tile) {
    if (!tile.has_imp || !tile.imp.data().has(ImprovementAbility::Poison)) return;
    const Player* owner = st.player(unit.owner);
    if ((owner != nullptr && DATA.tribes[owner->tribe].has(TribeAbility::PoisonResist)) || unit.has(UnitAbility::Fly))
        return;
    unit.add_effect(UnitEffect::Poisoned);
}

static void check_bubble_step(GameState& st, Unit& unit, const Tile& tile) {
    const Player* owner = st.player(unit.owner);
    if (owner != nullptr && R::has_player_ability(*owner, PlayerAbility::Bubble) && unit.has(UnitAbility::Amphibious) &&
        tile.has_effect(TileEffect::Flooded))
        unit.add_effect(UnitEffect::Bubble);
    else if (tile.is_dry_land_terrain() && !tile.is_wet() && unit.has(UnitAbility::Swim) &&
             unit.data().movement_terrain.empty() && !unit.has(UnitAbility::Carry))
        unit.remove_effect(UnitEffect::Bubble);   // the reference engine's step.rs move_action: lost on dry land
}

// the reference engine's polaris.rs ice_bank_levels: every Ice Bank moves to the current level, one level action at a time,
// in tile order, for the tile's owner.
static void check_ice_bank_levels(GameState& st, int) {
    for (auto& t : st.tiles)
        if (t.has_improvement(ImprovementType::IceBank)) update_improvement_level(st, t.owner, t);
}

void area_damage(GameState& st, int attacker_index) {
    const Unit& attacker = st.units[attacker_index];
    Player* ap = st.player(attacker.owner);
    for (int dx = -1; dx <= 1; ++dx) {       // the reference engine's attack.rs area_damage: x outer, y inner
      for (int dy = -1; dy <= 1; ++dy) {
        if (dx == 0 && dy == 0) continue;
        const Tile* tp = st.tile(attacker.coordinates.x + dx, attacker.coordinates.y + dy);
        if (tp == nullptr) continue;
        const Tile& t = *tp;
        if (t.unit < 0) continue;
        const Unit& d = st.units[t.unit];
        if (R::has_active_peace_treaty(st, d, ap)) continue;
        R::BattleResults r = R::battle_results(st, attacker, d, true, false, false);
        if (r.reset_pacifist) {
            modify_relations_from_attack(st, *ap, d.owner);
            reset_pacifist(st, ap);
        }
        int dmg = attacker.has(UnitAbility::Tentacles) ? r.attack_damage : r.floored_half_attack_damage();
        push(st, attack(attacker.owner, attacker.coordinates, t.xy(), dmg));
      }
    }
}

static void exec_move(GameState& st, const Action& act) {
    const std::vector<XY>& path = act.path;
    Tile& src = st.at(path.front());
    Tile& dst = st.at(path.back());
    int ui = src.unit;
    if (ui < 0 || st.units[ui].id != act.i0 || (dst.unit >= 0 && dst.unit != ui)) return;
    Unit& unit = st.units[ui];
    int reason = act.i1;
    // the reference engine's step.rs: a command move, or an attack advance without Escape, spends the unit; a push does
    // not (nor does it exhaust a skater off the ice)
    if (reason == MoveReason::Command || (reason == MoveReason::Attack && !unit.has(UnitAbility::Escape)))
        unit.moved = true;
    if (unit.has(UnitAbility::Skate) && dst.terrain != Terrain::Ice && reason != MoveReason::Push)
        unit.make_exhausted();
    src.unit = -1;
    dst.unit = ui;
    unit.coordinates = dst.xy();
    if (path.size() >= 2) unit.direction = static_cast<int8_t>(facing_direction(path[path.size() - 2], path.back()));
    if (unit.passenger >= 0) st.units[unit.passenger].coordinates = dst.xy();
    Player* owner = st.player(unit.owner);
    const bool not_push = reason != MoveReason::Push;
    // the children in the reference engine's step.rs move_action's order (the last queued runs first)
    check_step_on_poison(st, unit, dst);
    check_bubble_step(st, unit, dst);
    if (dst.has_effect(TileEffect::Tentacle) && owner != nullptr) {
        int tt = tentacle_owner(st, dst, *owner);
        if (tt >= 0) {
            const Unit& tu = st.units[st.tiles[tt].unit];
            R::BattleResults r = R::battle_results(st, tu, unit, true, false, false);
            push(st, attack(tu.owner, st.tiles[tt].xy(), dst.xy(), r.attack_damage));
        }
    }
    if (unit.has(UnitAbility::AutoFreeze) && not_push) push(st, freeze_area(unit.owner, dst.xy(), 1, true, false));
    if ((unit.has(UnitAbility::Stomp) || unit.has(UnitAbility::Tentacles)) && not_push) area_damage(st, ui);
    if (unit.has(UnitAbility::AutoHeal) && not_push) push(st, at(AK::HealOthers, unit.owner, dst.xy()));
    if (unit.has(UnitAbility::AutoFlood) && not_push) push(st, at(AK::FloodTile, unit.owner, dst.xy()));
    if (unit.has(UnitAbility::Algae) && not_push) {
        for (XY c : path) {
            const Tile& pt = st.at(c);
            if (pt.is_water() && !pt.has_effect(TileEffect::Algae))
                push(st, build(unit.owner, ImprovementType::AlgaeSpawn, c, false));
        }
    }
    if (unit.has(UnitAbility::Tentacles)) update_tentacles(st);
    const int sight = unit.data().sight_range();
    const int owner_id = unit.owner;
    for (auto it = path.rbegin(); it != path.rend(); ++it)   // the engine's path is destination first
        explore_from_tile(st, owner_id, st.at(*it), sight, true);
    int emb = R::will_unit_embark(st, st.units[ui], dst);
    if (emb == 1)
        push(st, at(AK::Embark, owner_id, dst.xy()));
    else if (emb == 2)
        push(st, at(AK::Disembark, owner_id, dst.xy()));
    if (st.units[ui].has_follower() && path.size() >= 2) {   // pull the centipede body along
        Unit* f = st.find_unit(st.units[ui].follower);
        if (f != nullptr && chebyshev(f->coordinates, dst.xy()) >= 2)
            push(st, move(f->owner, f->id, {f->coordinates, path[path.size() - 2]}, MoveReason::Command));
    }
    // ending on another player's city is an attack on its owner (embassies fall both ways)
    Player* actor = st.player(act.pid);
    if (dst.is_city() && dst.owner != 0 && dst.owner != act.pid && actor != nullptr)
        modify_relations_from_attack(st, *actor, dst.owner);
}

static void exec_embark(GameState& st, const Action& act) {
    Tile& tile = st.at(act.a);
    int li = tile.unit;
    if (li < 0) return;
    {
        const Unit& land = st.units[li];
        if (land.passenger >= 0 || land.data().is_vehicle()) return;
    }
    int ctype;
    {
        const Unit& land = st.units[li];
        if (land.type == UnitType::Giant)
            ctype = UnitType::Juggernaut;
        else if (land.type == UnitType::Dagger)
            ctype = UnitType::Pirate;
        else if (land.has(UnitAbility::Hide))
            ctype = UnitType::Cloak_Boat;
        else
            ctype = UnitType::Transportship;
    }
    int ci = new_unit(st, st.units[li].owner, ctype, act.a, st.units[li].home);
    Unit& carrier = st.units[ci];
    const Unit& land = st.units[li];
    carrier.passenger = li;
    if (!carrier.has(UnitAbility::Protect)) carrier.health = land.health;
    carrier.direction = land.direction;
    carrier.effects = land.effects;
    carrier.make_exhausted();
    tile.unit = ci;
    if (carrier.has(UnitAbility::Stomp)) area_damage(st, ci);
}

static void exec_disembark(GameState& st, const Action& act) {
    Tile& tile = st.at(act.a);
    if (tile.unit < 0) return;
    int bi = tile.unit;
    if (st.units[bi].passenger < 0) return;
    int li = st.units[bi].passenger;
    Unit& boat = st.units[bi];
    Unit& land = st.units[li];
    if (!boat.has(UnitAbility::Protect)) land.health = boat.health;
    land.direction = boat.direction;
    // the reference engine's units.rs: the vehicle took the passenger's own effect list at embark, so the passenger lands
    // with every effect the boat gained (a Cloak boat hidden as it moved lands an invisible Cloak)
    land.effects = boat.effects;
    land.coordinates = act.a;
    land.make_exhausted();
    tile.unit = li;
    if (land.has(UnitAbility::Grow)) {   // a Grow passenger older than two turns comes ashore grown
        const Player* p = st.player(act.pid);
        if (p != nullptr) {
            const std::vector<int> ups = R::unlocked_upgrades_for_unit(st, *p, land.type);
            if (!ups.empty() && st.current_turn - land.created_turn > 2) {
                Action u = at(AK::Upgrade, act.pid, act.a);
                u.i0 = ups[0];
                u.i1 = 0;
                push(st, u);
            }
        }
    }
    int delta = R::unit_score(st, st.units[li]) - R::unit_score(st, st.units[bi]);
    if (delta) add_score(st, st.units[li].owner, delta);
}

static void perform_attack(GameState& st, int pid, XY origin, XY target, int damage) {
    Tile& ttile = st.at(target);
    Tile* otile = origin.null() ? nullptr : st.tile(origin);
    Unit* attacker = (otile != nullptr && otile->unit >= 0) ? &st.units[otile->unit] : nullptr;
    // the reference engine's attack.rs perform_attack: the unit at the origin turns to the target and loses Boosted, hit or
    // not; the actor is its owner unless it strikes its own tile
    if (attacker != nullptr) {
        attacker->direction = static_cast<int8_t>(facing_direction(origin, target));
        attacker->remove_effect(UnitEffect::Boosted);
        if (origin != target) pid = attacker->owner;
    }
    if (ttile.unit < 0) {
        if (attacker != nullptr && attacker->has(UnitAbility::Drench) && R::is_floodable(ttile))
            push(st, at(AK::FloodTile, pid, target));
        return;
    }
    Unit& defender = st.units[ttile.unit];
    defender.direction = static_cast<int8_t>(facing_direction(target, origin));   // a null origin is (-1, -1)
    defender.remove_effect(UnitEffect::Boosted);
    defender.remove_effect(UnitEffect::Swift);
    defender.remove_effect(UnitEffect::Bubble);
    int dmg = std::min(damage, defender.health);
    defender.health -= dmg;
    Player* ap = st.player(pid);
    Player* vp = st.player(defender.owner);
    if (defender.health == 0) {
        if (defender.owner != NATURE_PLAYER_ID && ap != nullptr) {
            ap->kills += 1;
            enable_task(st, ap, TaskType::Killer);
            check_task(st, ap, TaskType::Killer);
            if (attacker != nullptr && !origin.null() && !attacker->data().is_vehicle() && !attacker->data().hidden &&
                !attacker->has(UnitAbility::Static))
                attacker->xp += 1;
        }
        if (vp != nullptr) vp->casualties += 1;
        push(st, at(AK::KillUnit, pid, target));
    } else if (attacker != nullptr && attacker->has(UnitAbility::Poison)) {
        push(st, poison_unit(pid, origin, target));
    }
    if (attacker != nullptr && attacker->has(UnitAbility::Drench) && R::is_floodable(ttile))
        push(st, at(AK::FloodTile, pid, target));
}

static void exec_kill_unit(GameState& st, const Action& act) {
    Tile& tile = st.at(act.a);
    if (tile.unit < 0) return;
    Unit& u = st.units[tile.unit];
    u.health = 0;
    if (u.follower) {
        Unit* f = st.find_unit(u.follower);
        if (f != nullptr) f->leader = 0;
    }
    if (u.leader) {
        Unit* lead = st.find_unit(u.leader);
        if (lead != nullptr) lead->follower = 0;
    }
    if (u.has_effect(UnitEffect::Poisoned)) spawn_spore_resource(st, act.pid, tile);
    push(st, decrease_score(u.owner, R::unit_score(st, u)));
    tile.unit = -1;
    if (u.has(UnitAbility::Tentacles)) update_tentacles(st);
    Player* owner = st.player(u.owner);
    if (owner != nullptr && st.settings.rules.death_condition == DeathCondition::Units && !R::is_alive(st, *owner))
        push(st, with_i0(AK::WipePlayer, act.pid, owner->id));
}

static void exec_heal(GameState& st, const Action& act) {
    Tile& tile = st.at(act.a);
    if (tile.unit < 0) return;
    Unit& u = st.units[tile.unit];
    if (u.has_effect(UnitEffect::Poisoned)) {
        u.remove_effect(UnitEffect::Poisoned);
        u.remove_effect(UnitEffect::Charmed);
        if (u.passenger >= 0) {
            st.units[u.passenger].remove_effect(UnitEffect::Poisoned);
            st.units[u.passenger].remove_effect(UnitEffect::Charmed);
        }
        return;
    }
    int amount = act.i0 > 0 ? act.i0 : R::unit_heal_amount(st, u, tile);
    u.health = std::min(u.health + amount, R::max_health(st, u));
}

// the reference engine's units.rs upgrade: a new unit replaces the old one and keeps its id, home, flags, facing, follower,
// effects and passenger; it starts unpromoted with no kills; a boat keeps the old health, any other unit the old
// missing health; then it explores with its own sight.
static void exec_upgrade(GameState& st, const Action& act) {
    Tile& tile = st.at(act.a);
    if (tile.unit < 0) return;
    Unit& old = st.units[tile.unit];
    Player* p = st.player(act.pid);
    p->currency -= act.i1;
    const int before = R::unit_score(st, old);
    const int missing = R::max_health(st, old) - old.health;
    old.type = act.i0;
    old.promotion_level = 0;
    old.xp = 0;
    old.created_turn = st.current_turn;
    if (!old.has(UnitAbility::Carry)) {
        const int new_health = old.data().health;
        old.health = new_health - std::min(missing, new_health - 1);
    }
    push(st, increase_score(act.pid, R::unit_score(st, old) - before));
    explore_from_tile(st, act.pid, tile, old.data().sight_range(), true);
}

static void exec_convert(GameState& st, const Action& act) {
    Tile& ot = st.at(act.a);
    Tile& tt = st.at(act.b);
    if (tt.unit < 0) return;
    Unit& victim = st.units[tt.unit];
    if (victim.owner == act.pid) return;
    // the reference engine's attack.rs convert: a conversion of another player's unit counts for a started Convert task; a
    // converted chain member brings the rest of its chain along
    {
        Player* p = st.player(ot.unit >= 0 ? st.units[ot.unit].owner : act.pid);
        Task* task = (p != nullptr && victim.owner != NATURE_PLAYER_ID) ? p->get_task(TaskType::Convert) : nullptr;
        if (task != nullptr && task->started) {
            if (!task->completed) task->counter += 1;
            check_task(st, p, TaskType::Convert);
        }
        for (int linked : {victim.follower, victim.leader}) {
            Unit* lu = linked ? st.find_unit(linked) : nullptr;
            if (lu != nullptr && lu->owner != act.pid) {
                Action c = at(AK::Convert, act.pid, victim.coordinates);
                c.b = lu->coordinates;
                push(st, c);
            }
        }
    }
    if (ot.unit >= 0) {
        Unit& conv = st.units[ot.unit];
        conv.attacked = true;
        conv.moved = !conv.has(UnitAbility::Escape);
    }
    int old = victim.owner;
    victim.owner = act.pid;
    victim.make_exhausted();
    if (!victim.has(UnitAbility::Independent)) {
        victim.home = R::current_capital(st, *st.player(act.pid));
        if (victim.passenger >= 0) st.units[victim.passenger].home = victim.home;
    }
    if (victim.passenger >= 0) st.units[victim.passenger].owner = act.pid;
    int sc = R::unit_score(st, victim);
    push(st, increase_score(act.pid, sc));
    push(st, decrease_score(old, sc));
    explore_from_tile(st, act.pid, tt, victim.data().sight_range(), true);
}

// the reference engine's step.rs disband: a chain's follower is disbanded too (paid) and a leader lets the unit go; half the
// full cost comes back one star at a time when paid; the unit's score goes (queued); a Tentacles unit's tentacle tiles
// are refreshed.
static void exec_disband(GameState& st, const Action& act) {
    Tile& tile = st.at(act.a);
    if (tile.unit < 0) return;
    const int ui = tile.unit;
    if (st.units[ui].follower) {
        Unit* f = st.find_unit(st.units[ui].follower);
        if (f != nullptr) {
            Action d = at(AK::DisbandUnit, act.pid, f->coordinates);
            d.f0 = true;
            push(st, d);
        }
    }
    if (st.units[ui].leader) {
        Unit* lead = st.find_unit(st.units[ui].leader);
        if (lead != nullptr) lead->follower = 0;
    }
    const Unit& u = st.units[ui];
    const int cost = R::full_cost(st, u);
    if (act.f0 && cost >= 2)
        for (int k = 0; k < cost / 2; ++k) push(st, increase_currency(act.pid, 1));
    push(st, decrease_score(u.owner, cost * 5));
    tile.unit = -1;
    if (u.has(UnitAbility::Tentacles)) update_tentacles(st);
}

// =================================================================================================
// Improvements (spec 05 §2.2, spec 11 §5)
// =================================================================================================
static void exec_build(GameState& st, const Action& act) {
    int pid = act.pid;
    int itype = act.i0;
    XY coords = act.a;
    Tile& tile = st.at(coords);
    const ImprovementData& data = DATA.improvements[itype];
    Player* p = st.player(pid);
    std::vector<Action> subs;
    bool is_road = itype == ImprovementType::Road;
    if (!is_road && !data.has(ImprovementAbility::Discrete) && !data.has(ImprovementAbility::Consumed)) {
        Improvement imp;
        imp.type = itype;
        imp.owner = tile.owner != 0 ? tile.owner : pid;
        imp.founder = pid;
        imp.level = 0;
        imp.xp = 0;
        imp.border_size = data.border_size;
        imp.production = 1;
        imp.founded = st.current_turn;
        imp.base_score = data.score_reward;
        tile.set_improvement(imp);
        if (data.has(ImprovementAbility::Patina)) tile.imp.level = R::calculate_improvement_level(st, tile);
        int sc = R::improvement_score(st, tile);
        if (sc > 0) subs.push_back(increase_score(pid, sc));
    }
    if (itype == ImprovementType::Bridge)
        tile.bridge_horizontal = R::possible_bridge_direction(st, tile, p) == GridDirection::E;
    if (data.has(ImprovementAbility::Consumed) && tile.resource != 0 && itype != ImprovementType::Canal)
        subs.push_back(at(AK::DestroyResource, pid, coords));
    if (is_road) subs.push_back(at(AK::BuildRoad, pid, coords));
    bool terrain_change = false;
    for (const auto& c : data.creates)
        if (c.terrain || c.effect) terrain_change = true;
    if (is_road || data.is_route_opener() || itype == ImprovementType::Bridge || data.has(ImprovementAbility::Fill) ||
        terrain_change) {
        if (!is_road) subs.push_back(make(AK::UpdateRoutes, pid));
        subs.push_back(update_city_connections(pid, {pid}));
    }
    for (int k = 0; k < data.currency_reward; ++k) subs.push_back(increase_currency(pid, 1));
    if (act.f0) p->currency -= data.cost;
    if (!tile.ruling_city.null() && st.at(tile.ruling_city).is_city()) {
        for (int k = 0; k < data.population_reward; ++k)
            subs.push_back(increase_population(pid, coords, tile.ruling_city));
    }
    // the reference engine's economy.rs build: a Canal floods its tile
    if (data.has(ImprovementAbility::Flood)) subs.push_back(at(AK::FloodTile, pid, coords));
    if (data.has(ImprovementAbility::Fill)) tile.drain();
    for (const auto& c : data.creates) {
        if (c.terrain) {
            tile.terrain = c.terrain;
            tile.resource = 0;
            tile.update_altitude();
        }
        // a created resource is made unless the player already sees one there
        if (c.resource && R::visible_resource(st, pid, tile) == 0)
            subs.push_back(at_i0(AK::CreateResource, pid, coords, c.resource));
        if (c.unit) subs.push_back(train(pid, c.unit, coords, 0));
        if (c.effect) tile.add_effect(c.effect);
    }
    if (data.has(ImprovementAbility::Manual) && tile.unit >= 0) {
        // the builder is spent; an Invisible one is revealed
        if (st.units[tile.unit].has_effect(UnitEffect::Invisible)) subs.push_back(at(AK::Reveal, pid, coords));
        st.units[tile.unit].make_exhausted();
    }
    check_surrounding_area(st, pid, tile);
    if (data.has(ImprovementAbility::Unique)) p->built_unique |= uint64_t(1) << itype;
    push_sub(st, subs);
}

// the reference engine's economy.rs destroy. Queue (last runs first): the score, the surrounding re-levelling, the route
// updates, the population losses.
static void exec_destroy_improvement(GameState& st, const Action& act) {
    Tile& tile = st.at(act.a);
    if (!tile.has_imp) return;
    const ImprovementData& data = tile.imp.data();
    const int pid = act.pid;
    push(st, decrease_score(pid, R::improvement_score(st, tile)));
    const int population = R::population_at_level(data, tile.imp.level);
    const XY ruling = tile.ruling_city;
    for (const auto& r : data.terrain_requirements)
        if (r.resource) tile.resource = r.resource;
    const bool routes = data.is_route_opener() || data.has(ImprovementAbility::Bridge);
    if (routes) tile.has_road = false;
    tile.clear_improvement();
    check_surrounding_area(st, pid, tile);
    if (routes) {
        push(st, update_city_connections(pid, {pid}));
        push(st, make(AK::UpdateRoutes, pid));
    }
    if (!ruling.null())
        for (int k = 0; k < std::max(0, population); ++k) push(st, decrease_population(pid, ruling));
}

// =================================================================================================
// Research (spec 05 §1)
// =================================================================================================
// Capital vision (the reference engine's turns.rs start_turn and step.rs research): explore the capital of every known player
// `p` has not explored.
static void reveal_known_capitals(GameState& st, const Player& p) {
    if (!R::has_player_ability(p, PlayerAbility::CapitalVision)) return;
    for (const auto& o : st.players) {
        if (o.id == NATURE_PLAYER_ID || o.id == p.id || !p.knows(o.id) || o.start_tile.null()) continue;
        if (!st.at(o.start_tile).get_explored(p.id)) push(st, at(AK::Explore, p.id, o.start_tile));
    }
}

void learn_tech(GameState& st, Player& player, int tech, int cost, bool use_actions) {
    if (player.has_tech(tech)) return;
    player.add_tech(tech);
    player.currency -= cost;
    const TechData& td = DATA.techs[tech];
    if (use_actions)
        push(st, increase_score(player.id, td.cost * 100));
    else
        add_score(st, player.id, td.cost * 100);
    for (int t : td.task_unlocks) enable_task(st, &player, t);
    if (use_actions && std::find(td.ability_unlocks.begin(), td.ability_unlocks.end(),
                                 int(PlayerAbility::CapitalVision)) != td.ability_unlocks.end())
        reveal_known_capitals(st, player);
    check_task(st, &player, TaskType::Genius);
}

// =================================================================================================
// Ruins (spec 06 §2, spec 11 §8)
// =================================================================================================
static void exec_examine_ruins(GameState& st, const Action& act) {
    int pid = act.pid;
    Tile& tile = st.at(act.a);
    Player* p = st.player(pid);
    tile.clear_improvement();
    if (tile.unit >= 0) make_exhausted(st, st.units[tile.unit]);
    int r = act.i0;
    if (r == RuinsReward::Resources) {
        for (int k = 0; k < 10; ++k) push(st, increase_currency(pid, 1));
    } else if (r == RuinsReward::PopulationGrowth) {
        XY cap = R::current_capital(st, *p);
        if (!cap.null())
            for (int k = 0; k < 3; ++k) push(st, increase_population(pid, act.a, cap));
    } else if (r == RuinsReward::Explorer) {
        int uid = st.next_unit_id();
        uint32_t seed = st.random_hash.hash({tile.x, tile.y});
        push(st, scout_move(pid, uid, 12, seed, act.a, {}));
    } else if (r == RuinsReward::FreeTech) {
        std::vector<int> techs = R::unlockable_tech(*p);
        if (!techs.empty()) {
            int i = st.random_hash.range_int(0, static_cast<int>(techs.size()), {tile.x, tile.y});
            Action a = make(AK::Research, pid);
            a.i0 = techs[i];
            a.i1 = 0;
            push(st, std::move(a));
        }
    } else if (r == RuinsReward::Battleship) {
        push(st, at(AK::Promote, pid, act.a));
        train_on_occupied_space(st, pid, act.a, DATA.unit_override(UnitType::Rammership, p->tribe));
    } else if (r == RuinsReward::Swordsman) {
        push(st, at(AK::Promote, pid, act.a));
        train_on_occupied_space(st, pid, act.a, DATA.unit_override(UnitType::Swordsman, p->tribe));
    } else if (r == RuinsReward::SuperUnit) {
        train_on_occupied_space(st, pid, act.a, DATA.unit_override(UnitType::Giant, p->tribe));
    } else if (r == RuinsReward::City) {   // the reference engine's ruins.rs lost_city: the four cardinal tiles become water
        const int cross[4][2] = {{-1, 0}, {0, -1}, {0, 1}, {1, 0}};
        for (const auto& d : cross) {
            Tile* n = st.tile(act.a.x + d[0], act.a.y + d[1]);
            if (n != nullptr && n->terrain != Terrain::Ice) {
                n->terrain = Terrain::Water;
                n->update_altitude();
            }
        }
        Improvement imp;
        imp.type = ImprovementType::City;
        imp.owner = 0;
        imp.level = 1;
        imp.founded = 0;
        imp.border_size = 1;
        imp.production = 1;
        tile.set_improvement(imp);
        tile.terrain = Terrain::Field;
        tile.update_altitude();
        tile.flood();
        push(st, update_city_connections(pid, {pid}));
        push(st, make(AK::UpdateRoutes, pid));
        push(st, at(AK::CaptureCity, pid, act.a));
    }
}

static void exec_scout_move(GameState& st, const Action& act) {
    std::vector<XY> path = act.path;
    if (path.empty()) path.push_back(act.a);
    int ti = scout_next_target(st, *st.player(act.pid), act.a, path, static_cast<uint32_t>(act.i2));
    if (ti < 0) return;
    const Tile& tile = st.tiles[ti];
    int sight = tile.terrain == Terrain::Mountain ? 2 : 1;
    path.push_back(tile.xy());
    if (act.i1 >= 2)
        push(st, scout_move(act.pid, act.i0, act.i1 - 1, st.random_hash.hash_u({static_cast<uint32_t>(act.i2)}),
                            tile.xy(), path));
    explore_from_tile(st, act.pid, tile, sight, true);
}

// =================================================================================================
// Turn structure (spec 06 §4, spec 09 §5)
// =================================================================================================
// the reference engine's turns.rs tribe_connection: meet every unknown player whose unit (not hidden from `p`) or city stands
// on a tile `p` has explored, in tile order.
static void tribe_connection(GameState& st, Player& p) {
    int others = 0;
    for (const auto& q : st.players)
        if (q.id != NATURE_PLAYER_ID) ++others;
    if (p.n_known >= others) return;
    for (const auto& t : st.tiles) {
        if (!t.get_explored(p.id)) continue;
        int unit_owner = -1;
        if (t.unit >= 0 && !R::is_invisible(st, st.units[t.unit], p.id)) unit_owner = st.units[t.unit].owner;
        const bool unit_unknown =
            unit_owner >= 0 && unit_owner != p.id && unit_owner != NATURE_PLAYER_ID && !p.knows(unit_owner);
        const bool city_unknown = t.is_city() && t.owner != 0 && t.owner != p.id && !p.knows(t.owner);
        if (unit_unknown) push(st, at_i0(AK::Meet, p.id, t.xy(), unit_owner));
        if (city_unknown && (!unit_unknown || unit_owner != t.owner)) push(st, at_i0(AK::Meet, p.id, t.xy(), t.owner));
    }
}

// StartTurnAction.CheckDiplomacy, as the reference engine's turns.rs diplomacy: messages newest first; a message from a
// player `p` has not met introduces it.
static void check_diplomacy(GameState& st, Player& p) {
    std::vector<DiplomacyMessage> msgs(p.messages, p.messages + p.n_messages);
    std::reverse(msgs.begin(), msgs.end());
    for (const auto& m : msgs) {
        if (m.type != DiplomacyMessageType::PeaceRequest) continue;
        const Player* sender = st.player(m.sender);
        if (sender == nullptr || !R::is_alive(st, *sender)) {
            for (int i = 0; i < p.n_messages; ++i) {
                if (p.messages[i].type == m.type && p.messages[i].sender == m.sender) {
                    for (int j = i; j + 1 < p.n_messages; ++j) p.messages[j] = p.messages[j + 1];
                    --p.n_messages;
                    break;
                }
            }
            continue;
        }
        bool found = false;
        for (const auto& tr : st.pending_triggers)
            if (tr.type == CommandTriggerType::PeaceRequest && tr.player_id == p.id && tr.opponent_id == m.sender)
                found = true;
        if (!found) push(st, with_i0(AK::ReceiveDiplomacyMessage, p.id, m.sender));
        if (!p.knows(m.sender)) push(st, at_i0(AK::Meet, p.id, p.start_tile, m.sender));
    }
    for (int s = 0; s < PLAYER_SLOTS; ++s) {
        DiplomacyRelation& r = p.relations[s];
        if (r.state == DiplomacyRelationState::CoolDown) {
            const Player* o = st.player(slot_player(s));
            int limit = r.last_peace_broken_turn + ((o != nullptr && o->id > p.id) ? 1 : 0);
            if (st.current_turn > limit) r.state = DiplomacyRelationState::Neutral;
        }
    }
}

static void exec_start_turn(GameState& st, const Action& act) {
    int pid = act.pid;
    Player* p = st.player(pid);
    for (size_t i = 0; i < st.tiles.size(); ++i) {
        Tile& t = st.tiles[i];
        if (t.owner == pid) {
            if (t.has_imp && st.current_turn != 0) {
                const ImprovementData& data = t.imp.data();
                if (data.has(ImprovementAbility::Attract) && data.growth_rate) {
                    int age = st.current_turn - t.imp.founded;
                    if (pymod(age, data.growth_rate) == 0) {
                        for (int ni : st.area(t.xy(), 1, true, false)) {
                            const Tile& n = st.tiles[ni];
                            if (n.owner == pid && n.terrain == Terrain::Forest && n.resource == 0 && !n.has_imp) {
                                push(st, at_i0(AK::CreateResource, pid, n.xy(), ResourceType::Game));
                                break;
                            }
                        }
                    }
                }
                if (t.imp.should_level_up() && t.owner == st.current_player().id)
                    push(st, at(AK::CityLevelUp, pid, t.xy()));
                int lvl = update_improvement_level(st, pid, t);
                int w = R::calculate_work(st, t, lvl);
                if (w > 0) push(st, increase_currency(pid, w));
            }
            if (p != nullptr && pid != NATURE_PLAYER_ID) {   // the reference engine's turns.rs start_turn
                Action a;
                if (restore_climate(*p, t, &a)) push(st, std::move(a));
            }
        } else if (t.has_imp) {
            int w = R::calculate_work_foreign(st, t, *p);
            if (w > 0) push(st, increase_currency(pid, w));
        }
    }
    if (p != nullptr && pid != NATURE_PLAYER_ID) {
        Task* task = p->get_task(TaskType::Pacifist);
        if (task != nullptr && st.current_turn != 0) task->counter += 1;
        check_task(st, p, TaskType::Pacifist);
        check_task(st, p, TaskType::Explorer);
        check_task(st, p, TaskType::Wealth);
        tribe_connection(st, *p);
        check_diplomacy(st, *p);
        reveal_known_capitals(st, *p);
    }
}

static void end_player_turn(GameState& st) {
    int n = static_cast<int>(st.players.size());
    int i = st.current_player_index;
    for (int k = 0; k < n; ++k) {
        ++i;
        if (i >= n) {
            i = 0;
            st.current_turn += 1;
        }
        if (R::is_alive(st, st.players[i])) break;
    }
    st.current_player_index = i;
}

static void exec_end_turn(GameState& st, const Action& act) {
    Player* ending = st.player(act.pid);
    if (st.current_player().id == act.pid) end_player_turn(st);
    int w;
    if (R::try_get_winner(st, &w)) push(st, game_over(act.pid, w));
    push(st, make(AK::StartTurn, st.current_player().id));
    for (auto& t : st.tiles)
        if (t.owner == act.pid && t.has_imp) t.imp.remove_effect(ImprovementEffect::robbed);
    for (auto& r : ending->relations)
        if (r.state == DiplomacyRelationState::CoolDown) r.state = DiplomacyRelationState::Neutral;
}

static void exec_wipe_player(GameState& st, const Action& act) {
    Player* killer = st.player(act.pid);
    Player* v = st.player(act.i0);
    if (killer != nullptr) killer->wipe_outs += 1;
    v->killed_turn = st.current_turn;
    v->killer_id = act.pid;
    v->wiped_at_command_index = st.command_count - 1;
    int vid = v->id;
    for (auto& t : st.tiles)
        if (t.unit >= 0 && st.units[t.unit].owner == vid) push(st, disband(vid, t.xy(), true));
    for (const auto& o : st.players) {
        if (o.id != vid) {
            push(st, destroy_embassy(vid, o.id));
            push(st, destroy_embassy(o.id, vid));
        }
    }
}

// =================================================================================================
// Special-tribe mechanics (spec 02 §3, spec 03 §6, spec 04 §4, spec 11 §12)
// =================================================================================================
static void exec_freeze_tile(GameState& st, const Action& act) {
    Tile& t = st.at(act.a);
    Player* p = st.player(act.pid);
    if (!R::is_freezable(st, t, *p)) return;
    if (t.is_water()) t.terrain = Terrain::Ice;
    if (t.has_effect(TileEffect::Flooded)) t.remove_effect(TileEffect::Swamped);
    t.climate = p->climate;
    t.skin = p->skin;
    check_ice_bank_levels(st, act.pid);
}

static void exec_freeze_unit(GameState& st, const Action& act) {
    Tile& tt = st.at(act.b);
    if (tt.unit < 0) return;
    Player* p = st.player(act.pid);
    modify_relations_from_attack(st, *p, st.units[tt.unit].owner);
    if (!act.a.null()) perform_attack(st, act.pid, act.a, act.b, act.i0);
    if (tt.unit >= 0) {
        Unit& u = st.units[tt.unit];
        if (u.health > 0) {
            u.make_exhausted();
            u.add_effect(UnitEffect::Frozen);
            reset_pacifist(st, p);
            if (u.has(UnitAbility::Tentacles)) update_tentacles(st);
        }
    }
}

// the reference engine's polaris.rs freeze_area: connections and routes first, then from the far end of the sorted area,
// FreezeTile where freezable and FreezeUnit on any unit there, seen or not, that is not the actor's, not at peace or
// in cool-down with it, and not frozen yet.
static void exec_freeze_area(GameState& st, const Action& act) {
    Player* p = st.player(act.pid);
    const auto area = st.area_sorted(act.a, act.i0, true, true);
    if (p == nullptr || area.empty()) return;
    push(st, update_city_connections(act.pid, {act.pid}));
    push(st, make(AK::UpdateRoutes, act.pid));
    for (auto it = area.rbegin(); it != area.rend(); ++it) {
        const Tile& t = st.tiles[*it];
        if (R::is_freezable(st, t, *p, act.f1)) push(st, at(AK::FreezeTile, act.pid, t.xy()));
        if (act.f0 && t.unit >= 0) {
            const Unit& u = st.units[t.unit];
            if (!R::has_active_peace_treaty(st, u, p) && !u.has_effect(UnitEffect::Frozen))
                push(st, freeze_unit(act.pid, NULL_XY, t.xy(), 0));
        }
    }
}

// the reference engine's polaris.rs break_ice: an Invisible unit there of a player not at peace is revealed instead; ice
// still breakable becomes Ocean, or Water beside Field, Mountain or Forest, with the default skin; the ice banks are
// levelled again.
static void exec_break_ice(GameState& st, const Action& act) {
    Tile& t = st.at(act.a);
    if (t.unit >= 0) {
        const Unit& u = st.units[t.unit];
        if (u.has_effect(UnitEffect::Invisible) && u.owner != act.pid && !R::has_peace_with(st.player(act.pid), u.owner)) {
            push(st, at(AK::Reveal, act.pid, act.a));
            return;
        }
    }
    if (R::has_breakable_ice(st, t, act.pid)) {
        t.terrain = Terrain::Ocean;
        const int orth[4][2] = {{-1, 0}, {0, -1}, {0, 1}, {1, 0}};
        for (const auto& d : orth) {
            const Tile* n = st.tile(t.x + d[0], t.y + d[1]);
            if (n != nullptr &&
                (n->terrain == Terrain::Field || n->terrain == Terrain::Mountain || n->terrain == Terrain::Forest)) {
                t.terrain = Terrain::Water;
                break;
            }
        }
        t.skin = 0;
        t.update_altitude();
    }
    check_ice_bank_levels(st, act.pid);
}

static void exec_explode(GameState& st, const Action& act) {
    Tile& tile = st.at(act.a);
    if (tile.unit < 0) return;
    int ui = tile.unit;
    Unit& u = st.units[ui];
    Player* p = st.player(act.pid);
    if (u.follower) {
        Unit* f = st.find_unit(u.follower);
        if (f != nullptr) push(st, at(AK::ExplodeUnit, act.pid, f->coordinates));
    }
    if (u.leader) {
        Unit* lead = st.find_unit(u.leader);
        if (lead != nullptr) lead->follower = 0;
        u.leader = 0;
    }
    spawn_spore_resource(st, act.pid, tile);
    for (int ti : st.area_sorted(act.a, 1, true, true)) {
        const Tile& t = st.tiles[ti];
        if (t.unit < 0 || t.unit == ui) continue;
        const Unit& d = st.units[t.unit];
        if (R::has_active_peace_treaty(st, d, p)) continue;
        R::BattleResults r = R::battle_results(st, u, d, true, false, false);
        int dmg = r.floored_half_attack_damage();
        if (dmg < d.health) push(st, poison_unit(act.pid, act.a, t.xy()));
        push(st, attack(act.pid, act.a, t.xy(), dmg));
        if (r.reset_pacifist) {
            modify_relations_from_attack(st, *p, d.owner);
            reset_pacifist(st, p);
        }
    }
    if (u.owner == act.pid) add_score(st, u.owner, -R::unit_score(st, u));
    tile.unit = -1;
}

static Unit profile_unit(int pid, int utype, XY coords, XY home, int direction);

// the reference engine's linked.rs eat: a Segment is trained behind the eater, on the first free tile a Segment led by it
// could stand on, fanning out from the opposite of its facing (0, -1, +1, -2, +2, ...); it is linked to the eater,
// made like any new unit (a home only on a city tile), explores, re-levels the area around it, and scores.
static void exec_eat(GameState& st, const Action& act) {
    const int tail_i = st.find_unit_index(act.i0);
    if (tail_i < 0) return;
    const int d = st.units[tail_i].direction;
    const int opposite = d < 4 ? d + 4 : d - 4;
    Unit profile = profile_unit(act.pid, UnitType::Segment, XY(0, 0), XY(0, 0), GridDirection::SW);
    profile.leader = st.units[tail_i].id;
    profile.created_turn = st.current_turn;
    const R::PathSettings settings = R::settings_for_unit(st, profile);
    Tile* target = nullptr;
    for (int i = 1; i <= 8; ++i) {
        const int offset = ((i - 1) % 2 == 0) ? i / 2 : -(i >> 1);
        const int dir = (offset + opposite + 8) % 8;
        const XY tc = st.units[tail_i].coordinates;
        Tile* t = st.tile(tc.x + DIR_DX[dir], tc.y + DIR_DY[dir]);
        if (t != nullptr && t->unit < 0 && R::is_tile_accessible(st, *t, t, settings)) {
            target = t;
            break;
        }
    }
    if (target == nullptr || st.player(act.pid) == nullptr) return;
    const bool independent = DATA.units[UnitType::Segment].has(UnitAbility::Independent);
    const XY home = target->is_city() && !independent ? target->xy() : NULL_XY;
    const int si = new_unit(st, act.pid, UnitType::Segment, target->xy(), home);
    st.units[si].leader = st.units[tail_i].id;
    st.units[tail_i].follower = st.units[si].id;
    target->unit = si;
    explore_from_tile(st, act.pid, *target, st.units[si].data().sight_range(), true);
    check_surrounding_area(st, act.pid, *target);
    push(st, increase_score(act.pid, R::unit_score(st, st.units[si])));
}

// =================================================================================================
// Infiltration (the reference engine's infiltrate.rs)
// =================================================================================================
// infiltrate.rs profile_unit: a unit that is not on the board (id 0), fresh and at full health.
static Unit profile_unit(int pid, int utype, XY coords, XY home, int direction) {
    Unit u;
    u.id = 0;
    u.owner = pid;
    u.type = utype;
    u.coordinates = coords;
    u.home = home;
    u.health = DATA.units[utype].health;
    u.moved = false;
    u.attacked = false;
    u.direction = static_cast<int8_t>(direction);
    u.previous_turn_end_coordinates = XY(0, 0);
    return u;
}

// infiltrate.rs rebellion_weight, in float32: a seeded jitter in [0, 0.1), +2 for a city, -0.1 on water, +0.5 for a
// resource the player sees, +1 where its first technology listing the terrain gives a defence bonus, -0.5 on a poison
// improvement unless its tribe resists poison.
static float rebellion_weight(GameState& st, int pid, XY c) {
    const uint32_t h = st.random_hash.hash({c.x, c.y, st.current_turn});
    float w = st.random_hash.range_float(0.0f, static_cast<float>(0.1), {static_cast<int32_t>(h)});
    const Tile& tile = st.at(c);
    const Player& p = *st.player(pid);
    if (tile.is_city()) w = w + 2.0f;
    if (tile.terrain == Terrain::Water || tile.terrain == Terrain::Ocean) w = w + -0.1f;
    if (R::visible_resource(st, pid, tile) != 0) w = w + 0.5f;
    if (R::terrain_defence_bonus(p, tile.terrain) > 1) w = w + 1.0f;
    if (tile.has_imp && tile.imp.data().has(ImprovementAbility::Poison) &&
        !DATA.tribes[p.tribe].has(TribeAbility::PoisonResist))
        w = w + -0.5f;
    return w;
}

// infiltrate.rs infiltrate: the infiltrator (the unit on the origin, a Cloak if none) is killed at once and the city's
// rebellion reward queued.
static void exec_infiltrate(GameState& st, const Action& act) {
    const Tile* o = st.tile(act.a);
    const int kind = (o != nullptr && o->unit >= 0) ? st.units[o->unit].type : static_cast<int>(UnitType::Cloak);
    exec_kill_unit(st, at(AK::KillUnit, act.pid, act.a));   // attack.rs kill, at once
    push(st, at_i0(AK::InfiltrationReward, act.pid, act.b, kind));
}

// infiltrate.rs reward, the rebellion: the city's raw production is robbed and the city marked robbed; a full-health
// profile of the infiltrator strikes the city's defender (after the daggers are queued, so its fall comes first).
// Daggers of the actor's tribe are trained, facing the city, on the free tiles the city rules that a dagger (or, with
// Water movement, a Pirate) may stand on, in the order x then y, then on the city itself if its defender falls or it
// has none; the best min(level, 5) by rebellion weight, .NET-sorted. A dagger on water a dagger cannot stand on embarks
// into a Pirate.
static void exec_infiltration_reward(GameState& st, const Action& act) {
    const int pid = act.pid;
    const XY city = act.a;
    Tile* cp = st.tile(city);
    Player* p = st.player(pid);
    if (cp == nullptr || !cp->has_imp || p == nullptr) return;
    Tile& C = *cp;
    const Unit temporary = profile_unit(pid, act.i0, city, XY(0, 0), GridDirection::S);
    push(st, increase_currency(pid, R::raw_production(st, C)));
    C.imp.add_effect(ImprovementEffect::robbed);
    const int di = C.unit;
    int dealt = 0;
    if (di >= 0) dealt = R::battle_results(st, temporary, st.units[di], true, false).attack_damage;
    const bool survives = di >= 0 && dealt < st.units[di].health;
    const int kind = DATA.unit_override(UnitType::Dagger, p->tribe);
    const bool water = R::movement_unlocked(*p, Terrain::Water);
    const Unit land = profile_unit(pid, kind, city, city, GridDirection::SW);
    const Unit sea = profile_unit(pid, UnitType::Pirate, city, city, GridDirection::SW);
    auto placeable = [&](const Unit& u, const Tile& t) {
        return R::is_tile_accessible(st, t, &t, R::settings_for_unit(st, u));
    };
    const int r = C.imp.border_size;
    std::vector<XY> cands;
    for (int xx = city.x - r; xx <= city.x + r; ++xx) {
        for (int yy = city.y - r; yy <= city.y + r; ++yy) {
            const XY c(xx, yy);
            const Tile* t = st.tile(c);
            if (c == city || t == nullptr || t->ruling_city != city || t->unit >= 0) continue;
            if (placeable(land, *t) || (water && placeable(sea, *t))) cands.push_back(c);
        }
    }
    if (!survives) cands.push_back(city);
    if (cands.size() > 1) {
        std::vector<float> keys;
        std::vector<int> order;
        for (size_t k = 0; k < cands.size(); ++k) {
            keys.push_back(-rebellion_weight(st, pid, cands[k]));
            order.push_back(static_cast<int>(k));
        }
        introsort_kv(keys, order, [](float x, float y) { return x < y ? -1 : (x > y ? 1 : 0); });
        std::vector<XY> sorted;
        for (int k : order) sorted.push_back(cands[k]);
        cands.swap(sorted);
    }
    const int n = std::min(std::min(C.imp.level, 5), static_cast<int>(cands.size()));
    for (int k = n - 1; k >= 0; --k) {
        const Tile& t = st.at(cands[k]);
        if (water && (t.terrain == Terrain::Water || t.terrain == Terrain::Ocean) && !placeable(land, t))
            push(st, at(AK::Embark, pid, cands[k]));
        push(st, train_facing(pid, kind, cands[k], 0, city));
    }
    if (di >= 0) perform_attack(st, pid, NULL_XY, city, dealt);
}

// =================================================================================================
// Dispatch
// =================================================================================================
static bool is_valid(GameState& st, const Action& a) {
    switch (a.kind) {
        case AK::GameOver: return st.state != GameStateState::FinalTurn && st.state != GameStateState::Ended;
        case AK::Explore: {
            const Tile* t = st.tile(a.a);
            return t != nullptr && !t->get_explored(a.pid);
        }
        case AK::Meet: {
            const Player* p = st.player(a.pid);
            return p != nullptr && !p->knows(a.i0) && a.i0 != 0 && a.i0 != a.pid;
        }
        case AK::ImprovementLevelUp: {
            const Tile* t = st.tile(a.a);
            return t != nullptr && t->has_imp && t->imp.level < R::calculate_improvement_level(st, *t);
        }
        case AK::ImprovementLevelDown: {
            const Tile* t = st.tile(a.a);
            return t != nullptr && t->has_imp && t->imp.level > R::calculate_improvement_level(st, *t);
        }
        case AK::ConnectCity: {
            const Tile* t = st.tile(a.a);
            return t != nullptr && t->is_city() && t->imp.connected_to_capital_of != a.pid;
        }
        case AK::ChangeCityConnection: {
            const Tile* t = st.tile(a.a);
            return t != nullptr && t->is_city() && t->imp.connected_to_capital_of != 0 &&
                   t->imp.connected_to_capital_of != a.pid;
        }
        case AK::DisconnectCity: {
            const Tile* t = st.tile(a.a);
            return t != nullptr && t->is_city() && t->imp.connected_to_capital_of != 0;
        }
        case AK::RunDeferred: return st.flag_update_routes;
        case AK::DestroyEmbassy: {
            const Player* host = st.player(a.i0);
            return host != nullptr && R::embassy_level(*host, a.pid) > 0;
        }
        case AK::WipePlayer: {
            const Player* v = st.player(a.i0);
            return v != nullptr && v->killed_turn == 0 && !R::is_alive(st, *v);
        }
        default: return true;
    }
}

static void execute(GameState& st, Action& a) {
    int pid = a.pid;
    switch (a.kind) {
        case AK::IncreaseCurrency: {   // the reference engine's step.rs: never below 0; Wealth checked on every gain
            Player* p = st.player(pid);
            if (p != nullptr) {
                p->currency = std::max(0, p->currency + a.i0);
                check_task(st, p, TaskType::Wealth);
            }
            break;
        }
        case AK::IncreaseScore: add_score(st, pid, a.i0); break;
        case AK::DecreaseScore: {
            Player* p = st.player(pid);
            if (p != nullptr) p->score = std::max(0, p->score - a.i0);
            break;
        }
        case AK::GameOver:
            st.state = GameStateState::FinalTurn;
            st.winner_id = a.i0;
            st.has_winner = true;
            break;
        case AK::Explore: explore_tile(st, pid, st.at(a.a), true); break;
        case AK::Meet: {
            Player* p = st.player(pid);
            Player* o = st.player(a.i0);
            if (o == nullptr) break;
            p->known_players[p->n_known++] = static_cast<uint8_t>(a.i0);
            p->relation(a.i0).first_meet = st.current_turn;
            int stars = 2 * static_cast<int>(std::min<int64_t>(5, -floordiv(-int64_t(o->score), 1000))) +
                        ((st.version >= 123 && st.player_count() == 2 && o->id == 1) ? 3 : 1);
            p->currency += stars;
            if (R::has_player_ability(*p, PlayerAbility::CapitalVision)) {
                const Tile* cap = st.tile(o->start_tile);
                if (cap != nullptr && !cap->get_explored(p->id)) push(st, at(AK::Explore, p->id, cap->xy()));
            }
            break;
        }
        case AK::IncreasePopulation: {
            Tile* city = st.tile(a.b);
            if (city == nullptr || !city->is_city()) break;
            int before = R::improvement_score(st, *city);
            city->imp.add_population(1);
            push(st, increase_score(pid, R::improvement_score(st, *city) - before));
            if (city->owner == st.current_player().id && city->imp.should_level_up())
                push(st, at(AK::CityLevelUp, pid, a.b));
            break;
        }
        case AK::DecreasePopulation: {
            Tile* city = st.tile(a.b);
            if (city == nullptr || !city->is_city()) break;
            int before = R::improvement_score(st, *city);
            city->imp.add_population(-1);
            add_score(st, city->owner, R::improvement_score(st, *city) - before);
            break;
        }
        case AK::CityLevelUp: {
            Tile* city = st.tile(a.a);
            if (city == nullptr || !city->is_city() || !city->imp.should_level_up()) break;
            level_up_city(st, pid, *city);
            check_task(st, st.player(city->owner), TaskType::Metropolis);
            break;
        }
        case AK::ModifyProduction: st.at(a.a).imp.production += a.i0; break;
        case AK::CityRewardA: {
            Tile& city = st.at(a.a);
            Improvement& imp = city.imp;
            int r = a.i0;
            imp.add_reward(r);
            if (r == CityReward::Workshop || r == CityReward::Park) push(st, at_i0(AK::ModifyProduction, pid, a.a, 1));
            if (r == CityReward::Park) {
                imp.base_score += 250;
                push(st, increase_score(pid, 250));
            } else if (r == CityReward::BorderGrowth) {
                imp.border_size += 1;
                push(st, update_city_connections(pid, all_player_ids(st)));
                push(st, make(AK::UpdateRoutes, pid));
                push(st, at(AK::RuleArea, pid, a.a));
                if (st.player(pid)->tribe == TribeType::Polaris)
                    push(st, freeze_area(pid, a.a, imp.border_size, false, true));
            } else if (r == CityReward::SuperUnit) {
                train_on_occupied_space(st, pid, a.a, DATA.unit_override(UnitType::Giant, st.player(pid)->tribe));
            } else if (r == CityReward::Resources) {
                for (int k = 0; k < 5; ++k) push(st, increase_currency(pid, 1));
            } else if (r == CityReward::PopulationGrowth) {
                for (int k = 0; k < 3; ++k) push(st, increase_population(pid, a.a, a.a));
            } else if (r == CityReward::Explorer) {
                int uid = st.next_unit_id();
                uint32_t seed = st.random_hash.hash({city.x, city.y});
                push(st, scout_move(pid, uid, 12, seed, a.a, {}));
            }
            break;
        }
        case AK::ImprovementLevelUp: {
            Tile& t = st.at(a.a);
            t.imp.level += 1;
            for (const auto& g : t.imp.data().growth_rewards) {
                if (!t.ruling_city.null())
                    for (int k = 0; k < g.population; ++k) push(st, increase_population(pid, a.a, t.ruling_city));
                if (g.score > 0) push(st, increase_score(pid, g.score));
            }
            check_surrounding_area(st, pid, t);
            break;
        }
        case AK::ImprovementLevelDown: {
            Tile& t = st.at(a.a);
            if (t.imp.level == 0) break;
            t.imp.level -= a.i0;
            for (const auto& g : t.imp.data().growth_rewards) {
                if (!t.ruling_city.null())
                    for (int k = 0; k < g.population; ++k) push(st, decrease_population(pid, t.ruling_city));
            }
            check_surrounding_area(st, pid, t);
            break;
        }
        case AK::RuleArea: rule_area(st, pid, st.at(a.a), true); break;
        case AK::CaptureCity: exec_capture_city(st, a); break;
        case AK::UpdateCityConnections: exec_update_city_connections(st, a); break;
        case AK::ConnectCity: {
            Player* p = st.player(pid);
            enable_task(st, p, TaskType::Network);
            push(st, increase_population(pid, a.a, p->start_tile));
            push(st, increase_population(pid, a.a, a.a));
            st.at(a.a).imp.connected_to_capital_of = pid;
            check_task(st, p, TaskType::Network);
            break;
        }
        case AK::ChangeCityConnection: {
            Tile& t = st.at(a.a);
            Player* prev = st.player(t.imp.connected_to_capital_of);
            Player* p = st.player(pid);
            push(st, increase_population(pid, a.a, p->start_tile));
            if (prev != nullptr) push(st, decrease_population(pid, prev->start_tile));
            t.imp.connected_to_capital_of = pid;
            check_task(st, p, TaskType::Network);
            break;
        }
        case AK::DisconnectCity: {
            Tile& t = st.at(a.a);
            Player* rec = st.player(t.imp.connected_to_capital_of);
            if (rec != nullptr) push(st, decrease_population(pid, rec->start_tile));
            push(st, decrease_population(pid, a.a));
            t.imp.connected_to_capital_of = 0;
            break;
        }
        case AK::UpdateRoutes: exec_update_routes(st); break;
        case AK::RunDeferred:
            push(st, update_city_connections(pid, {pid}));
            push(st, make(AK::UpdateRoutes, pid));
            st.flag_update_routes = false;
            break;
        case AK::DestroyEmbassy: st.player(a.i0)->relation(pid).embassy_level = 0; break;
        case AK::EstablishEmbassy: {   // the reference engine's step.rs EstablishEmbassy
            Player* p = st.player(pid);
            Player* o = st.player(a.i0);
            p->currency = std::max(0, p->currency - R::embassy_cost(st, *p));
            DiplomacyRelation& r = o->relation(p->id);
            r.embassy_level = 1;
            r.embassy_build_turn = st.current_turn;
            const XY c0 = o->start_tile;   // the eight tiles around the host's original capital, x outer, y inner
            for (int x = c0.x - 1; x <= c0.x + 1; ++x) {
                for (int y = c0.y - 1; y <= c0.y + 1; ++y) {
                    const Tile* t = st.tile(x, y);
                    if (!(x == c0.x && y == c0.y) && t != nullptr && !t->get_explored(p->id))
                        push(st, at(AK::Explore, p->id, XY(x, y)));
                }
            }
            break;
        }
        case AK::PeaceTreaty: {
            Player* o = st.player(a.i0);
            o->messages[o->n_messages++] = DiplomacyMessage{DiplomacyMessageType::PeaceRequest, pid};
            break;
        }
        case AK::PeaceRequestResponse: {
            Player* p = st.player(pid);
            int k = 0;
            for (int i = 0; i < p->n_messages; ++i) {
                const DiplomacyMessage& m = p->messages[i];
                if (!(m.type == DiplomacyMessageType::PeaceRequest && m.sender == a.i0)) p->messages[k++] = m;
            }
            p->n_messages = k;
            if (a.f0) {
                Player* o = st.player(a.i0);
                p->relation(o->id).state = DiplomacyRelationState::Peace;
                o->relation(p->id).state = DiplomacyRelationState::Peace;
            }
            break;
        }
        case AK::BreakPeace: {
            Player* p = st.player(pid);
            Player* o = st.player(a.i0);
            DiplomacyRelation& r1 = p->relation(o->id);
            r1.state = DiplomacyRelationState::CoolDown;
            r1.last_peace_broken_turn = st.current_turn;
            DiplomacyRelation& r2 = o->relation(p->id);
            r2.state = DiplomacyRelationState::CoolDown;
            r2.last_peace_broken_turn = st.current_turn;
            for (auto& t : st.tiles) {
                if (t.unit < 0) continue;
                Unit& u = st.units[t.unit];
                if (u.owner == p->id) {
                    if (t.owner == o->id)
                        push(st, disband(p->id, t.xy(), false));
                    else
                        u.make_exhausted();
                }
            }
            break;
        }
        case AK::ReceiveDiplomacyMessage: {
            CommandTrigger tr;
            tr.player_id = pid;
            tr.type = CommandTriggerType::PeaceRequest;
            tr.coordinates = NULL_XY;
            tr.opponent_id = a.i0;
            st.pending_triggers.push_back(tr);
            break;
        }
        case AK::Train: exec_train(st, a); break;
        case AK::Move: exec_move(st, a); break;
        case AK::Embark: exec_embark(st, a); break;
        case AK::Disembark: exec_disembark(st, a); break;
        case AK::Attack: perform_attack(st, pid, a.a, a.b, a.i0); break;
        case AK::KillUnit: exec_kill_unit(st, a); break;
        case AK::Heal: exec_heal(st, a); break;
        case AK::HealOthers:   // the reference engine's step.rs MoveEffect::HealOthers: a Heal of fixed 40 on each option
            for (int ti : R::heal_options(st, st.at(a.a), pid, false)) push(st, heal(pid, st.tiles[ti].xy(), 40));
            break;
        case AK::Promote: {
            Tile& t = st.at(a.a);
            if (t.unit < 0) break;
            Unit& u = st.units[t.unit];
            Unit& target = u.passenger >= 0 ? st.units[u.passenger] : u;
            target.promotion_level += 1;
            u.health = R::max_health(st, u);
            break;
        }
        case AK::Upgrade: exec_upgrade(st, a); break;
        case AK::Convert: exec_convert(st, a); break;
        case AK::DisbandUnit: exec_disband(st, a); break;
        case AK::Reveal: {
            Tile& t = st.at(a.a);
            if (t.unit >= 0) st.units[t.unit].remove_effect(UnitEffect::Invisible);
            break;
        }
        case AK::Hide: {
            Tile& t = st.at(a.a);
            if (t.unit >= 0) {
                st.units[t.unit].attacked = true;
                st.units[t.unit].add_effect(UnitEffect::Invisible);
            }
            break;
        }
        case AK::Build: exec_build(st, a); break;
        case AK::BuildRoad: st.at(a.a).has_road = true; break;
        case AK::DestroyResource: {   // the adjacency improvements around are re-levelled before it goes
            Tile& t = st.at(a.a);
            if (t.resource == 0) break;
            check_surrounding_area(st, pid, t);
            t.resource = 0;
            break;
        }
        case AK::CreateResource: {
            Tile& t = st.at(a.a);
            t.resource = a.i0;
            check_surrounding_area(st, pid, t);
            break;
        }
        case AK::DestroyImprovement: exec_destroy_improvement(st, a); break;
        case AK::Research: learn_tech(st, *st.player(pid), a.i0, a.i1, true); break;
        case AK::ExamineRuins: exec_examine_ruins(st, a); break;
        case AK::ScoutMove: exec_scout_move(st, a); break;
        case AK::StartTurn: exec_start_turn(st, a); break;
        case AK::EndTurn: exec_end_turn(st, a); break;
        case AK::WipePlayer: exec_wipe_player(st, a); break;
        case AK::PoisonUnit: {
            Tile& t = st.at(a.b);
            if (t.unit >= 0) {
                Unit& u = st.units[t.unit];
                u.add_effect(UnitEffect::Poisoned);
                if (u.passenger >= 0) st.units[u.passenger].add_effect(UnitEffect::Poisoned);
            }
            break;
        }
        case AK::FloodTile: {
            Tile& t = st.at(a.a);
            if (!R::is_floodable(t)) break;
            t.flood();
            push(st, update_city_connections(pid, {pid}));
            push(st, make(AK::UpdateRoutes, pid));
            if (t.unit >= 0) check_bubble_step(st, st.units[t.unit], t);
            break;
        }
        case AK::FreezeTile: exec_freeze_tile(st, a); break;
        case AK::FreezeUnit: exec_freeze_unit(st, a); break;
        case AK::FreezeArea: exec_freeze_area(st, a); break;
        case AK::BreakIce: exec_break_ice(st, a); break;
        case AK::BreakIceArea: {   // the reference engine's polaris.rs break_ice_area: the centre included, from the far end
            const auto area = st.area_sorted(a.a, a.i0, true, true);
            if (area.empty()) break;
            push(st, update_city_connections(pid, {pid}));
            push(st, make(AK::UpdateRoutes, pid));
            for (auto it = area.rbegin(); it != area.rend(); ++it)
                if (R::has_breakable_ice(st, st.tiles[*it], pid)) push(st, at(AK::BreakIce, pid, st.tiles[*it].xy()));
            break;
        }
        case AK::ExplodeUnit: exec_explode(st, a); break;
        case AK::Boost: {
            Tile& t = st.at(a.a);
            if (t.unit >= 0) st.units[t.unit].add_effect(UnitEffect::Swift);
            break;
        }
        case AK::BoostOthers:
            for (int ti : R::boost_options(st, st.at(a.a), pid)) push(st, at(AK::Boost, pid, st.tiles[ti].xy()));
            break;
        case AK::Decompose: {
            Tile& t = st.at(a.a);
            if (t.has_imp && !t.imp.has_effect(ImprovementEffect::decomposing))
                t.imp.add_effect(ImprovementEffect::decomposing);
            break;
        }
        case AK::ClearTileEffect: {   // the reference engine's aquarion.rs clear_tile_effect
            Tile& t = st.at(a.a);
            t.remove_effect(a.i0);
            if (a.i0 == TileEffect::Algae) t.remove_effect(TileEffect::Foam);
            push(st, update_city_connections(pid, {pid}));
            push(st, make(AK::UpdateRoutes, pid));
            if (t.unit >= 0) make_exhausted(st, st.units[t.unit]);
            break;
        }
        case AK::Eat: exec_eat(st, a); break;
        case AK::Infiltrate: exec_infiltrate(st, a); break;
        case AK::InfiltrationReward: exec_infiltration_reward(st, a); break;
        case AK::ChangeClimate: {   // the reference engine's polaris.rs change_climate
            Player* p = st.player(pid);
            if (p == nullptr) break;
            Tile& t = st.at(a.a);
            t.climate = a.i0;
            t.skin = p->skin;
            if (t.has_effect(TileEffect::Flooded) && p->skin == 17 && !t.has_effect(TileEffect::Swamped))
                t.add_effect(TileEffect::Swamped);
            break;
        }
    }
}

// The player to move has a pending choice (a city reward or a peace reply).
bool choice_pending(const GameState& st) {
    const int pid = const_cast<GameState&>(st).current_player().id;
    for (const auto& t : st.pending_triggers)
        if (t.player_id == pid) return true;
    return false;
}

// As the reference engine's step.rs submit, the stack stops while the player to move has a pending choice; what is left runs
// after the answer, whose own actions go on top and run first.
#ifdef PG_PROFILE   // development builds: time each action kind
static int action_prof_id(AK k) {
    static const char* const names[] = {"AK IncreaseCurrency", "AK IncreaseScore", "AK DecreaseScore", "AK GameOver", "AK Explore", "AK Meet", "AK IncreasePopulation", "AK DecreasePopulation", "AK CityLevelUp", "AK ModifyProduction", "AK CityRewardA", "AK ImprovementLevelUp", "AK ImprovementLevelDown", "AK RuleArea", "AK CaptureCity", "AK UpdateCityConnections", "AK ConnectCity", "AK ChangeCityConnection", "AK DisconnectCity", "AK UpdateRoutes", "AK RunDeferred", "AK DestroyEmbassy", "AK EstablishEmbassy", "AK PeaceTreaty", "AK PeaceRequestResponse", "AK BreakPeace", "AK ReceiveDiplomacyMessage", "AK Train", "AK Move", "AK Embark", "AK Disembark", "AK Attack", "AK KillUnit", "AK Heal", "AK HealOthers", "AK Promote", "AK Upgrade", "AK Convert", "AK DisbandUnit", "AK Reveal", "AK Hide", "AK Build", "AK BuildRoad", "AK DestroyResource", "AK CreateResource", "AK DestroyImprovement", "AK Research", "AK ExamineRuins", "AK ScoutMove", "AK StartTurn", "AK EndTurn", "AK WipePlayer", "AK PoisonUnit", "AK FloodTile", "AK FreezeTile", "AK FreezeUnit", "AK FreezeArea", "AK BreakIce", "AK BreakIceArea", "AK ExplodeUnit", "AK Boost", "AK BoostOthers", "AK Decompose", "AK ClearTileEffect", "AK Eat", "AK ChangeClimate", "AK Infiltrate", "AK InfiltrationReward"};
    static const std::vector<int> ids = [] {
        std::vector<int> v;
        for (const char* n : names) v.push_back(prof_register(n));
        return v;
    }();
    return ids[static_cast<int>(k)];
}
#endif

void drain(GameState& st) {
    PG_PROF("A::drain");
    int n = 0;
    while (!st.action_stack.empty() && !choice_pending(st)) {
        Action a = std::move(st.action_stack.back());
        st.action_stack.pop_back();
        if (is_valid(st, a)) {
#ifdef PG_PROFILE
            ScopedTimer timer(action_prof_id(a.kind));
#endif
            execute(st, a);
        }
        ++n;
        if (n > MAX_ACTIONS_PER_DRAIN) throw std::runtime_error("action stack did not settle");
    }
}

}  // namespace A
}  // namespace pg
