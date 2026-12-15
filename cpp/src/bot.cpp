// The built-in CPU opponent: AI and OpinionManager (port of polygym/engine/bot.py, spec 08).
//
// Faithfulness notes (as in the Python port):
// - Order matters and follows the binary: map-index scans, the bot's unit order (PlayerMapData, map order),
//   candidate list order, and .NET's unstable List.Sort (dotnet_sort.hpp) for every sort.
// - Noise is StupidFactor from GameState.RandomHash and CurrentCommand (zero for Hard/Crazy).
// - Python floats are doubles here; every f32() of the Python is F() (round to float32, widen back). Operand
//   order is kept, and calls with side effects (opinion updates) are sequenced as Python evaluates them.
// - The OpinionManager persists on the player (Player::opinion); the AIState of one GetMove call is a local.
#include "bot.hpp"
#include "profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

#include "actions.hpp"
#include "dotnet_sort.hpp"
#include "legal.hpp"
#include "primitives.hpp"
#include "rules.hpp"

namespace pg {
namespace B {
namespace {

constexpr double LOVE_LIMIT = 2.0;
constexpr int LONGSIGHT = 4;
constexpr double BREAK_PEACE_LIMIT = 0.0;

// Opinion kinds: OpinionState::reasons index (0..5 POSITIVE, 6..11 NEGATIVE, 12 Dislike).
enum Kind : int {
    kBrave = 0, kLike, kEmbassy, kPeaceful, kCommonRelation, kPowerful,
    kThreatening, kAggression, kDifferentRelation, kWeak, kWinning, kIntrusive,
    kDislike,
};
constexpr int POSITIVE[6] = {kBrave, kLike, kEmbassy, kPeaceful, kCommonRelation, kPowerful};
constexpr int NEGATIVE[6] = {kThreatening, kAggression, kDifferentRelation, kWeak, kWinning, kIntrusive};

inline double F(double x) { return double(f32(x)); }                 // bot.py f32
inline double pymax(double a, double b) { return b > a ? b : a; }     // Python max(a, b)
inline double pymin(double a, double b) { return b < a ? b : a; }     // Python min(a, b)

// C# float division (no exception on zero).
inline double fdiv(double a, double b) {
    if (b == 0.0) {
        if (a == 0.0 || a != a) return std::numeric_limits<double>::quiet_NaN();
        return std::copysign(std::numeric_limits<double>::infinity(), a) * std::copysign(1.0, b);
    }
    return a / b;
}

template <class T>
bool contains(const std::vector<T>& v, const T& x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

inline int tile_index_of(const GameState& st, const Tile& t) { return static_cast<int>(&t - st.tiles.data()); }

// =================================================================================================
// Military stats (MilitaryStats)
// =================================================================================================
struct MilitaryStats {
    double defense = 0.0, attack = 0.0, movement = 0.0, range = 0.0;
    bool has_normalized = false;
    double n_defense = 0.0, n_attack = 0.0, n_movement = 0.0, n_range = 0.0;

    // MilitaryStats.UpdateNormal: clamp at 0 and divide by the largest of the four (if > 0).
    void update_normal() {
        double d = pymax(defense, 0.0), a = pymax(attack, 0.0), mv = pymax(movement, 0.0), r = pymax(range, 0.0);
        double m = pymax(pymax(pymax(a, d), mv), r);   // max(n.attack, n.defense, n.movement, n.range)
        if (m > 0.0) {
            double nm = mv / m, nr = r / m, nd = d / m, na = a / m;
            mv = nm;
            r = nr;
            d = nd;
            a = na;
        }
        n_defense = d;
        n_attack = a;
        n_movement = mv;
        n_range = r;
        has_normalized = true;
    }
};

// Dict[int, MilitaryStats] in insertion order.
struct MilitaryTable {
    std::vector<std::pair<int, MilitaryStats>> items;

    MilitaryStats& setdefault(int owner) {
        for (auto& kv : items)
            if (kv.first == owner) return kv.second;
        items.emplace_back(owner, MilitaryStats());
        return items.back().second;
    }
    const MilitaryStats* find(int owner) const {
        for (const auto& kv : items)
            if (kv.first == owner) return &kv.second;
        return nullptr;
    }
};

// AI.CollectMilitaryStatsFromTile 0x027460e0.
void collect_military_stats(GameState& st, MilitaryTable& stats, const Tile& tile) {
    if (tile.unit < 0) return;
    const Unit& u = st.units[tile.unit];
    MilitaryStats& s = stats.setdefault(u.owner);
    s.defense = F(s.defense + R::get_defence(st, u) * 0.01);
    s.attack = F(s.attack + R::get_attack(st, u) * 0.01);
    int m = R::get_movement(st, u) - 1;
    s.movement = F(s.movement + m + m);
    int r = u.data().range - 1;
    s.range = F(s.range + r + r);
}

// =================================================================================================
// Opinions (OpinionManager, spec 08 §7)
// =================================================================================================
// OpinionManager.GetWinHateForPlayer.
double win_hate(const GameState& st, const Player& opp, const Player& winner, double ranked_count) {
    int mode = st.settings.game_mode;
    const GameRules& rules = st.settings.rules;
    if (mode == GameMode::Might) return double(R::count_capitals(st, opp)) / ranked_count;
    if (mode == GameMode::Perfection)
        return rules.turn_limit ? double(st.current_turn) / double(rules.turn_limit) : 0.0;
    if (mode == GameMode::Domination) return double(R::count_capitals(st, winner)) / double(st.player_count());
    if (mode == GameMode::Glory)
        return rules.score_limit ? double(floordiv(opp.score, rules.score_limit)) : 0.0;
    return 0.0;
}

// OpinionManager.GetJudgementForOpponent.
double judgement(GameState& st, Player& player, Player& opp) {
    double j = 0.0;
    for (const Player& k : st.players) {
        if (k.id == player.id || k.id == opp.id) continue;
        if (R::has_war_with(st, &player, &k)) {
            if (R::has_war_with(st, &opp, &k)) j += 2.0;
            if (R::has_peace_with(&opp, k.id)) j -= 1.0;
        } else if (R::has_peace_with(&player, k.id)) {
            if (R::has_war_with(st, &opp, &k)) j -= 2.0;
            if (R::has_peace_with(&opp, k.id)) j += 1.0;
        }
    }
    DiplomacyRelation& rel = player.relation(opp.id);
    if (rel.last_peace_broken_turn > 0)
        j -= LONGSIGHT / (double(st.current_turn - rel.last_peace_broken_turn) + 1.0);
    return pymin(j, 2.0);
}

// OpinionManager.GetMilitaryAdvantage.
double military_advantage(const MilitaryTable& stats, int pid, int oid) {
    auto w = [](const MilitaryStats& s) {
        return F(s.defense * 9.0 + s.attack * 10.0 + s.movement * 7.0 + s.range * 7.0);
    };
    const MilitaryStats* a = stats.find(pid);
    const MilitaryStats* b = stats.find(oid);
    double me = a ? w(*a) : 0.0;
    double them = b ? w(*b) : 0.0;
    if (them == 0.0 && me == 0.0) return 1.0;
    return pymin(2.0, me / pymax(1.0, them));
}

// OpinionManager.UpdateOpinion.
void update_opinion(GameState& st, OpinionCache& mgr, const std::vector<int>& ranked, const std::vector<int>& tiles,
                    const MilitaryTable& military, Player& player, Player& opp) {
    if (player.id == opp.id || player.id == NATURE_PLAYER_ID || opp.id == NATURE_PLAYER_ID || !R::is_alive(st, opp))
        return;
    if (player.relation(opp.id).first_meet < 0 && opp.relation(player.id).last_attack_turn < 0) return;
    OpinionState tmp;
    // `ranked = R.players_sorted_by_rank(state)` is recomputed here in Python; nothing that ranks players has
    // changed since update_opinions computed it, so the manager's list is the same list.
    const Player& winner = st.players[ranked[0]];
    double w = win_hate(st, opp, winner, double(ranked.size()));
    if (winner.id != opp.id && winner.id != player.id && R::has_war_with(st, &opp, &winner)) tmp.add(w * w, kBrave);
    int idx = -1;
    for (size_t k = 0; k < ranked.size(); ++k) {
        if (st.players[ranked[k]].id == opp.id) {
            idx = static_cast<int>(k);
            break;
        }
    }
    if (idx >= 0) tmp.add((w * w * 4.0) / (double(idx + 1) * double(idx + 1)), kWinning);
    double j = judgement(st, player, opp);
    if (j > 0.0) tmp.add(j, kCommonRelation);
    if (j < 0.0) tmp.add(-j, kDifferentRelation);
    int last = opp.relation(player.id).last_attack_turn;
    int fm = player.relation(opp.id).first_meet;
    if (last < fm) last = fm - LONGSIGHT;
    double t = double(int((st.current_turn - last) - LONGSIGHT)) / LONGSIGHT;
    if (t <= 0.0)
        tmp.add(t * -2.0, kAggression);
    else
        tmp.add(pymin(t, 2.0) * 0.5, kPeaceful);
    if (R::embassy_level(opp, player.id) > 0) tmp.add(1.0, kEmbassy);
    if (R::embassy_level(player, opp.id) > 0) tmp.add(1.0, kEmbassy);
    for (int ti : tiles) {
        const Tile& tile = st.tiles[ti];
        Unit* u = R::visible_unit(st, tile, player.id);
        if (u != nullptr && u->owner == opp.id) {
            bool peace = R::has_peace_with(&player, u->owner);
            if (tile.owner == player.id) {
                tmp.add(peace ? 0.2 : 1.0, kThreatening);
                if (tile.is_city()) tmp.add(2.0, kThreatening);
            } else if (!peace) {
                tmp.add(0.5, kThreatening);
            }
        }
        if (tile.owner == opp.id) tmp.add(0.1, kIntrusive);
    }
    if (!opp.auto_play && 2 - player.handicap > 0) {
        double v = double(2 - player.handicap);
        tmp.add(v + v, kLike);
    }
    double adv = military_advantage(military, player.id, opp.id);
    if (adv < 1.0)
        tmp.add(-(adv - 1.0), kPowerful);
    else if (adv > 1.0)
        tmp.add(adv - 1.0, kWeak);
    const Tile* stt = st.tile(player.start_tile);
    if (stt != nullptr && stt->owner == opp.id) tmp.add(2.0, kIntrusive);
    OpinionState fin;
    for (int k : POSITIVE) fin.add(tmp.get(k), k);
    for (int k : NEGATIVE) fin.add(-tmp.get(k), k);
    int s = player_slot(opp.id);
    if (!mgr.present[s]) {
        mgr.present[s] = true;
        mgr.order[mgr.n++] = static_cast<uint8_t>(s);
    }
    mgr.op[s] = fin;   // reassigning an existing key keeps its position
}

// OpinionManager.UpdateOpinions 0x02751034.
OpinionCache& update_opinions(GameState& st, Player& player) {
    PG_PROF("B::update_opinions");
    OpinionCache& mgr = player.opinion;
    mgr.exists = true;
    if (mgr.has_clean_at && mgr.clean_at_command == st.current_command && mgr.clean_at_stack == st.command_count)
        return mgr;
    mgr.has_clean_at = true;
    mgr.clean_at_command = st.current_command;
    mgr.clean_at_stack = st.command_count;
    std::vector<int> ranked = R::players_sorted_by_rank(st);
    std::vector<int> tiles;
    std::vector<char> seen(st.tiles.size(), 0);
    MilitaryTable military;
    std::vector<int> area1, area2;
    for (size_t i = 0; i < st.tiles.size(); ++i) {
        const Tile& tile = st.tiles[i];
        collect_military_stats(st, military, tile);
        if (tile.get_explored(player.id) && tile.is_city() && tile.owner == player.id) {
            area1.clear();
            st.area(tile.xy(), tile.imp.border_size, true, true, area1);
            for (int t : area1) {
                if (st.tiles[t].owner == player.id) {
                    area2.clear();
                    st.area(st.tiles[t].xy(), 1, true, true, area2);
                    for (int t2 : area2) {
                        if (!seen[t2]) {
                            seen[t2] = 1;
                            tiles.push_back(t2);
                        }
                    }
                }
            }
        }
    }
    double alive = 0.0, peace = 0.0;
    for (Player& p : st.players) {
        if (R::is_alive(st, p) && p.id != player.id) {
            update_opinion(st, mgr, ranked, tiles, military, player, p);
            alive += 1.0;
            if (R::has_peace_with(&player, p.id)) peace += 1.0;
        }
    }
    double denom = pymax(1.0, alive);
    int lowest = -1;
    for (int k = 0; k < mgr.n; ++k) {
        int s = mgr.order[k];
        OpinionState& op = mgr.op[s];
        if (!R::has_peace_with(&player, slot_player(s))) op.add(-peace / denom, kDislike);
        if (lowest < 0 || op.total < mgr.op[lowest].total) lowest = s;
    }
    if (lowest >= 0) mgr.op[lowest].add(-0.5, kDislike);
    return mgr;
}

}  // namespace

double get_opinion(GameState& st, Player& player, int opp_id) {
    OpinionCache& mgr = update_opinions(st, player);
    int s = player_slot(opp_id);
    if (s < 0 || !mgr.present[s]) return 0.0;
    return mgr.op[s].total;
}

// PlayerExtensions.GetAggression 0x027e785c (v >= 60): (int)(opinion * -1000), truncated.
int get_aggression(GameState& st, Player& player, int other_id) {
    double v = F(get_opinion(st, player, other_id) * -1000.0);
    if (v != v) return 0;
    if (v == std::numeric_limits<double>::infinity()) return INT_MIN32;
    return fcvtzs32(v);
}

namespace {

// =================================================================================================
// AI state (one GetMove call)
// =================================================================================================
struct Mission {
    int type = 0;        // 0 None, 1 Capture
    int tile = -1;       // tile index
    double score = 0.0;
};

struct UnitTarget {
    int unit = -1;       // pool index
    double score = 0.0;
};

struct ScoredCommand {
    Command command;
    double score = 0.0;
};

struct AIState {
    std::vector<Mission> missions;
    std::vector<UnitTarget> hit_list;
    std::vector<XY> upgradeable_cities;
    std::vector<double> blocked_val;    // blocked_tiles: Dict[coords, float], by tile index
    std::vector<char> blocked_has;
    MilitaryTable player_military_stats;
    MilitaryStats military_needs;
    int enemy_cities = 0;
    int enemy_population = 0;
    double rough_terrain = 0.0;
    double explored_tiles = 0.0;
    int frozen_tile_count = 0;
    double unit_need = 0.0;
    std::vector<int> units;             // pool indices
    std::vector<int> empire_tiles;      // tile indices
    std::vector<int> city_tiles;        // tile indices

    // AIState.Clear (units, empire and city tiles are kept by analyze_situation).
    void clear(size_t ntiles) {
        missions.clear();
        hit_list.clear();
        upgradeable_cities.clear();
        blocked_val.assign(ntiles, 0.0);
        blocked_has.assign(ntiles, 0);
        player_military_stats.items.clear();
        military_needs = MilitaryStats();
        enemy_cities = 0;
        enemy_population = 0;
        rough_terrain = 0.0;
        explored_tiles = 0.0;
        frozen_tile_count = 0;
        unit_need = 0.0;
    }
    double blocked_get(int ti) const {
        return (ti >= 0 && ti < static_cast<int>(blocked_has.size()) && blocked_has[ti]) ? blocked_val[ti] : 0.0;
    }
};

// PlayerState.GetStupidity 0x027b8518.
int stupidity(const Player& player) { return player.auto_play ? std::max(0, 2 - player.handicap) : 0; }

// AI.StupidFactor 0x02748360.
double stupid_factor(GameState& st, const Player& player, int c1, int c2) {
    int s = stupidity(player);
    if (s == 0) return 0.0;
    double v = double(st.random_hash.value({i32(int64_t(st.current_command) * 1000), c1, c2}));
    return F(F(v - 0.5) * s * 50.0);
}

// AI.getPriceFactor 0x0274eb04.
double price_factor(int price, const Player& player) {
    double cur = pymax(double(player.currency), 1.0);
    double a = F(double(f32(double(price))) / cur);
    double b = F(a * 0.1 * price);
    return F(1.0 / pymax(b, 1.0));
}

// AI.PlayerMapData: own units, empire tiles and city tiles in map order.
void load_map_data(GameState& st, const Player& player, AIState& ai) {
    ai.units.clear();
    ai.empire_tiles.clear();
    ai.city_tiles.clear();
    for (size_t i = 0; i < st.tiles.size(); ++i) {
        const Tile& t = st.tiles[i];
        if (t.unit >= 0 && st.units[t.unit].owner == player.id) ai.units.push_back(t.unit);
    }
    for (size_t i = 0; i < st.tiles.size(); ++i)
        if (st.tiles[i].owner == player.id) ai.empire_tiles.push_back(static_cast<int>(i));
    for (size_t i = 0; i < st.tiles.size(); ++i)
        if (st.tiles[i].owner == player.id && st.tiles[i].is_city()) ai.city_tiles.push_back(static_cast<int>(i));
}

// =================================================================================================
// Ratings (spec 08 §4)
// =================================================================================================
// AI.RateBattle 0x027483f4.
double rate_battle(GameState& st, const Unit& attacker, const Tile& defending_tile) {
    if (attacker.has(UnitAbility::Infiltrate) && defending_tile.is_city() && defending_tile.owner != 0 &&
        defending_tile.owner != attacker.owner)
        return 1000.0;
    if (defending_tile.unit < 0) return 0.0;
    const Unit& d = st.units[defending_tile.unit];
    R::BattleResults r = R::battle_results(st, attacker, d, true, false, false);
    int atk = r.attack_damage, ret = r.retaliation_damage;
    double score = double(int64_t(R::full_cost(st, d)) * atk);
    if (ret > 0) score -= double(int64_t(R::full_cost(st, attacker)) * ret);
    score = F(score * 0.05);
    const UnitData& ad = attacker.data();
    if (atk < d.health) {
        if (d.data().has(UnitAbility::Poison) && !attacker.has_effect(UnitEffect::Poisoned)) score -= 5.0;
        if (attacker.has(UnitAbility::Convert)) return F(double(d.data().cost) * 50.0);
    } else {
        score += 10.0 + (ad.has(UnitAbility::Eat) ? 5.0 : 0.0);
        if (ad.has(UnitAbility::Poison) && !d.has_effect(UnitEffect::Poisoned)) score -= 5.0;
        if (ad.has(UnitAbility::Persist)) score += 10.0;
    }
    if (ad.health <= ret) score -= 2.0;
    const Tile* atile = st.tile(attacker.coordinates);
    if (atk < d.health && atile != nullptr && atile->is_city()) score -= 2.0;
    if (!attacker.has(UnitAbility::Convert) && d.has_follower()) score -= 20.0;
    if (ad.has(UnitAbility::Poison) && !d.has_effect(UnitEffect::Poisoned)) score += double(R::get_defence(st, d));
    const Player* owner = st.player(attacker.owner);
    if (d.has_effect(UnitEffect::Poisoned) && owner != nullptr &&
        R::is_resource_visible(st, *owner, ResourceType::Spores)) {
        score += 2.0;
        if (d.health <= atk && atile != nullptr && (atile->owner == attacker.owner || atile->is_water())) score += 5.0;
    }
    if (attacker.has(UnitAbility::Poison)) return F(score);
    if (!attacker.has(UnitAbility::Freeze) && atk < 1) return F(score - 10.0);
    return F(score);
}

// AI.GetBestAttackForPosition 0x0274fef8.
double best_attack_for_position(GameState& st, Player& player, const Tile& tile, const Unit& unit) {
    double best = 0.0;
    for (XY c : R::attack_options_at(st, player.id, tile.xy(), unit.data().range, false, nullptr, false)) {
        const Tile& t = st.at(c);
        double v;
        if (t.unit < 0) {
            v = 0.0;
        } else {
            double rb = rate_battle(st, unit, t);
            double ag = double(get_aggression(st, player, tile.owner));
            v = rb * ag * 0.001;
        }
        if (v > best) best = v;
    }
    return best;
}

// AI.GetCityThreatLevel 0x0274e440.
double city_threat_level(GameState& st, const Tile& tile) {
    if (!tile.is_city()) return 0.0;
    int owner = tile.owner;
    double threat = 0.0;
    for (int ti : st.area(tile.xy(), 3, true, false)) {
        const Tile& t = st.tiles[ti];
        if (t.get_explored(owner) && t.unit >= 0 && st.units[t.unit].owner != owner) {
            const Unit& u = st.units[t.unit];
            if (chebyshev(tile.xy(), t.xy()) <= R::get_movement(st, u) + (u.has(UnitAbility::Dash) ? 1 : 0))
                threat = F(threat + (double(u.health) / double(R::max_health(st, u))) * R::get_attack(st, u) * 0.01);
        }
    }
    return threat;
}

int threatened_unguarded_city_count(GameState& st, const std::vector<int>& city_tiles) {
    int n = 0;
    for (int ti : city_tiles) {
        const Tile& t = st.tiles[ti];
        if (t.unit < 0 && city_threat_level(st, t) > 0.0) ++n;
    }
    return n;
}

bool can_ally_capture(GameState& st, const Player& player, const Tile& tile, const AIState& ai) {
    (void)player;
    for (int ui : ai.units) {
        const Unit& u = st.units[ui];
        if (chebyshev(u.coordinates, tile.xy()) <= 1 && u.can_move() && R::can_capture(st, u, tile, true, false))
            return true;
    }
    return false;
}

// AI.GetPositionScoreForMissions.
double position_score_for_missions(GameState& st, const Player& player, const Tile& tile, const Unit& unit,
                                   const AIState& ai) {
    (void)player;
    int ti = tile_index_of(st, tile);
    double s = 0.0;
    for (const Mission& m : ai.missions) {
        const Tile& mt = st.tiles[m.tile];
        if (m.type == 1 && !R::can_capture(st, unit, mt, true, false)) continue;
        int d = std::max(1, std::abs(tile.x - mt.x) + std::abs(tile.y - mt.y));
        s = s + (m.tile == ti ? m.score : 0.0) + m.score / d;
    }
    return s;
}

// AI.GetPositionScoreForImprovement 0x02750378.
double position_score_for_improvement(GameState& st, Player& player, const Tile& tile, const Unit& unit, int hate,
                                      AIState& ai) {
    double s = 0.0;
    if (tile.is_city()) {
        if (tile.owner == player.id) {
            double threat = city_threat_level(st, tile);
            s = -10.0;
            if (threat > 0.0) {
                int guard = threatened_unguarded_city_count(st, ai.city_tiles) * 2 + 2;
                bool urgent = (!R::can_city_support_unit(st, tile.xy())) || player.currency <= guard;
                int mh = R::max_health(st, unit);
                int64_t hp_part = mh ? floordiv(unit.health, mh) : 0;
                int bonus = R::get_defence_bonus(st, unit);
                int64_t def_part = bonus ? floordiv(R::get_defence(st, unit), bonus) : 0;
                if (urgent)
                    s = 300.0;
                else
                    s = fdiv(double(ai.units.size()), double(ai.city_tiles.size())) +
                        double(floordiv(player.currency, guard)) * -10.0;
                s = (double(hp_part) - 5.0 + double(def_part - 20)) * 0.2 + 0.0 + s;
            }
        } else {
            if (!R::can_capture(st, unit, tile, true, false) && can_ally_capture(st, player, tile, ai))
                s = -50.0;
            else
                s = double(hate) * 0.1 + 0.0;
        }
    }
    if (tile.has_imp && tile.imp.data().has(ImprovementAbility::Poison) &&
        !DATA.tribes[player.tribe].has(TribeAbility::PoisonResist)) {
        s -= 20.0;
        if (!unit.has_effect(UnitEffect::Poisoned)) s -= 50.0;
        if (unit.health <= 20) s -= 100.0;
    }
    return s;
}

bool is_detecting_hidden(GameState& st, const Unit& unit) {
    for (int ti : st.neighbors(unit.coordinates)) {
        const Tile& t = st.tiles[ti];
        if (t.unit >= 0 && R::is_invisible(st, st.units[t.unit], unit.owner)) return true;
    }
    return false;
}

// AI.RatePosition 0x02747838.
double rate_position(GameState& st, Player& player, const Unit& unit, const Tile& tile, bool can_attack, AIState& ai) {
    PG_PROF("B::rate_position");
    if (tile.owner != 0 && R::has_peace_with(&player, tile.owner) && get_opinion(st, player, tile.owner) < 0.0)
        return -1000.0;
    double score = 0.0;
    if (can_attack) score = best_attack_for_position(st, player, tile, unit) + 0.0;
    bool freezer = unit.has(UnitAbility::AutoFreeze) || unit.has(UnitAbility::FreezeArea);
    double k = 1.0;
    if (can_attack) k = unit.has(UnitAbility::Escape) ? 0.099999964 : 0.7;
    double danger = 0.0;
    int enemies = 0;
    for (int ni : st.area(tile.xy(), 1, true, false)) {
        const Tile& n = st.tiles[ni];
        if (!n.get_explored(player.id)) {
            score += 2.0;
            continue;
        }
        Unit* nu = R::visible_unit(st, n, player.id);
        if (nu == nullptr) continue;
        if (nu->owner == player.id || R::has_peace_with(&player, nu->owner)) {
            if (is_detecting_hidden(st, *nu)) score += 20.0;
        } else {
            enemies += 1;
            danger -= k * rate_battle(st, *nu, tile);
            if (nu->has(UnitAbility::FreezeArea) && !unit.has(UnitAbility::Dash) &&
                !unit.has_effect(UnitEffect::Invisible))
                score -= 30.0;
            if (freezer && R::is_freezable(st, n, player, false)) score += 5.0;
            if (nu->has(UnitAbility::Convert)) score += can_attack ? (-20.0 + 10.0) : -20.0;
        }
    }
    if (unit.has_effect(UnitEffect::Invisible))
        score -= double(enemies * 3);
    else if (enemies > 0)
        score += danger / enemies;
    double missions = position_score_for_missions(st, player, tile, unit, ai);
    int hate = 0;
    if (tile.owner != 0 && tile.owner != player.id && !R::has_peace_with(&player, tile.owner))
        hate = get_aggression(st, player, tile.owner);
    score += missions;
    if (tile.has_imp) score += position_score_for_improvement(st, player, tile, unit, hate, ai);
    if (tile.has_effect(TileEffect::Tentacle)) {
        int tt = A::tentacle_owner(st, tile, player);
        if (tt >= 0) {
            R::BattleResults r = R::battle_results(st, st.units[st.tiles[tt].unit], unit, true, false, false);
            score -= double(r.attack_damage << 1);
            if (r.attack_damage > unit.health) score -= 100.0;
        }
    }
    if (unit.has(UnitAbility::Skate) && tile.terrain != Terrain::Ice) score -= 20.0;
    if (unit.has(UnitAbility::Amphibious) && tile.is_land() && !tile.has_effect(TileEffect::Flooded)) score -= 10.0;
    if (hate < 0) score += score * double(-floordiv(-int64_t(hate), 1000));
    return F(score + stupid_factor(st, player, tile.x, tile.y));
}

// =================================================================================================
// Situation analysis (spec 08 §3)
// =================================================================================================
// AI.MakeMissionsForCity 0x027471b0.
void make_missions_for_city(GameState& st, int ti, Player& player, AIState& ai) {
    const Tile& tile = st.tiles[ti];
    int owner = tile.owner;
    if (owner == 0) {
        if (tile.unit < 0) ai.missions.push_back({1, ti, 50.0});
        return;
    }
    if (owner != player.id) {
        if (R::has_peace_with(&player, owner)) return;
        if (get_opinion(st, player, owner) < 0.0) {
            ai.enemy_cities += 1;
            ai.enemy_population += std::min(tile.imp.population, 5);
        }
        double factor = (tile.unit < 0 || st.units[tile.unit].owner == player.id) ? 0.06 : 0.005;
        double agg = double(get_aggression(st, player, owner));
        ai.missions.push_back({1, ti, F(agg * factor)});
        return;
    }
    if (tile.unit < 0 || st.units[tile.unit].owner == owner) return;
    ai.missions.push_back({0, ti, 200.0});
}

// AI.UpdateHitlistForUnit 0x027474d4.
void update_hitlist_for_unit(GameState& st, int ti, Player& player, AIState& ai) {
    const Tile& tile = st.tiles[ti];
    const Unit& e = st.units[tile.unit];
    double score;
    if (tile.is_city())
        score = tile.owner == player.id ? 100.0 : (tile.owner != 0 ? 15.0 : 20.0);
    else
        score = tile.has_improvement(ImprovementType::Ruin) ? 20.0 : 0.0;
    int reach = e.data().range + (e.has(UnitAbility::Dash) ? R::get_movement(st, e) : 0);
    double best = 0.0;
    for (XY c : R::attack_options(st, e, false, reach)) {
        const Tile& t = st.at(c);
        if (t.unit >= 0 && st.units[t.unit].owner == player.id) {
            double v = rate_battle(st, e, t);
            if (best < v) best = v;
        }
    }
    std::vector<XY> moves = R::move_options(st, e);
    score += best / 5.0;
    for (XY c : moves) {
        const Tile& t = st.at(c);
        if (t.is_city()) {
            if (t.owner == player.id)
                score += 30.0;
            else if (t.owner == 0)
                score += 10.0;
        }
    }
    if (score > 0.0) ai.hit_list.push_back({tile.unit, F(score)});
}

// ActionUtils.GetPopulationAt 0x0274f8f0.
int population_at(GameState& st, const Tile& tile, const ImprovementData& data) {
    int pop = data.population_reward;
    return pop + data.growth_population * R::adjacency_bonus(st, tile, data);
}

// TileData.CanCityBeUpgraded 0x027a7728, including its per-turn cache (keyed on CurrentTurn plus the
// action-stack size, so it goes stale within a turn exactly as in the game).
bool can_city_be_upgraded(GameState& st, Tile& city) {
    PG_PROF("B::can_city_be_upgraded");
    if (!city.has_imp || city.imp.type != ImprovementType::City) return false;
    int key = static_cast<int>(st.action_stack.size()) + st.current_turn;
    if (city.last_population_check <= key) {
        city.available_population = 0;
        Player* owner = st.player(city.owner);
        std::vector<int> limited_order;                     // Dict[int, int] insertion order
        int limited[ImprovementType::kCount] = {0};
        bool limited_has[ImprovementType::kCount] = {false};
        if (owner != nullptr) {
            std::vector<int> unlocked = R::unlocked_improvements(*owner);
            for (int ti : st.area(city.xy(), city.imp.border_size, true, false)) {
                const Tile& t = st.tiles[ti];
                if (t.has_imp || t.ruling_city != city.xy()) continue;
                for (int i : unlocked) {
                    const ImprovementData& d = DATA.improvements[i];
                    if (R::can_build(st, t, *owner, d)) {
                        int pop = population_at(st, t, d);
                        if (d.has(ImprovementAbility::Limited)) {
                            int cur = limited_has[i] ? limited[i] : 0;
                            if (cur < pop) {
                                if (!limited_has[i]) {
                                    limited_has[i] = true;
                                    limited_order.push_back(i);
                                }
                                limited[i] = pop;
                            }
                        } else {
                            city.available_population += pop;
                        }
                    }
                }
            }
        }
        for (int i : limited_order) city.available_population += limited[i];
        city.last_population_check = key + 1;
    }
    return city.population_needed_to_upgrade() <= city.available_population;
}

// GameLogicData.GetImprovementForResource 0x0280972c: all improvements requiring the resource (dict order).
const std::vector<int>& manual_improvements_for_resource(int resource) {
    struct Table {
        std::vector<int> v[ResourceType::kCount];
        Table() {
            for (int r = 0; r < ResourceType::kCount; ++r) {
                for (int i : DATA.improvement_order) {
                    const ImprovementData& d = DATA.improvements[i];
                    for (const Requirement& req : d.terrain_requirements) {
                        if (req.resource == r) {
                            v[r].push_back(i);
                            break;
                        }
                    }
                }
            }
        }
    };
    static const Table table;
    static const std::vector<int> empty;
    if (resource < 0 || resource >= ResourceType::kCount) return empty;
    return table.v[resource];
}

// AI.AdjustMilitaryNeeds 0x02747ec0.
void adjust_military_needs(GameState& st, Player& player, AIState& ai) {
    MilitaryStats& needs = ai.military_needs;
    MilitaryStats mine;
    for (const auto& kv : ai.player_military_stats.items) {
        int oid = kv.first;
        const MilitaryStats& s = kv.second;
        if (oid == player.id) {
            mine = s;
            continue;
        }
        const Player* o = st.player(oid);
        double w = R::has_peace_with(&player, oid) ? 0.0 : 1.0;
        if (R::has_war_with(st, &player, o)) w = 2.0;
        needs.movement = F(needs.movement + w * pymax(0.0, s.range));
        needs.range = F(needs.range + w * pymax(0.0, s.defense) * 0.5);
        needs.attack = F(needs.attack + w * pymax(0.0, s.defense));
        needs.defense = F(needs.defense + w * pymax(0.0, s.movement));
        needs.defense = F(needs.defense + w * pymax(0.0, s.attack) * 0.25);
    }
    needs.movement -= mine.movement;
    needs.range -= mine.range;
    needs.defense -= mine.defense;
    needs.attack -= mine.attack;
    needs.update_normal();
}

// AI.AnalyzeSituation 0x027462c0 (run on every GetMove).
void analyze_situation(GameState& st, Player& player, AIState& ai) {
    PG_PROF("B::analyze_situation");
    ai.clear(st.tiles.size());
    if (player.id == NATURE_PLAYER_ID) return;
    std::vector<Mission> frontier;
    int rough = 0, explored = 0;
    std::vector<int> unlocked;   // DATA.unlocked_improvements(player): the same on every tile of this call
    bool unlocked_ready = false;
    for (size_t i = 0; i < st.tiles.size(); ++i) {
        const int ti = static_cast<int>(i);
        Tile& tile = st.tiles[i];
        if (!tile.get_explored(player.id)) continue;
        ai.explored_tiles += 1.0;
        if (tile.terrain == Terrain::Mountain || tile.terrain == Terrain::Forest) rough += 1;
        if (R::can_be_accessed_by_player(st, tile, player)) {
            int r = tile.terrain == Terrain::Mountain ? 2 : 1;
            int n = 0;
            for (int t : st.area(tile.xy(), r, true, false))
                if (!st.tiles[t].get_explored(player.id)) ++n;
            if (n > 1) frontier.push_back({0, ti, double(n * 5)});
        }
        if (tile.has_improvement(ImprovementType::Ruin) && tile.unit < 0) ai.missions.push_back({0, ti, 30.0});
        if (tile.is_city()) {
            make_missions_for_city(st, ti, player, ai);
            if (can_city_be_upgraded(st, tile)) ai.upgradeable_cities.push_back(tile.xy());
        }
        if (tile.resource != 0 && R::is_resource_visible(st, player, tile.resource)) {
            if (!unlocked_ready) {
                unlocked = R::unlocked_improvements(player);
                unlocked_ready = true;
            }
            for (int d : manual_improvements_for_resource(tile.resource)) {
                const ImprovementData& dd = DATA.improvements[d];
                if (dd.has(ImprovementAbility::Manual) && contains(unlocked, dd.type))
                    ai.missions.push_back({0, ti, 30.0});
            }
        }
        explored += 1;
        if (tile.unit >= 0) {
            collect_military_stats(st, ai.player_military_stats, tile);
            if (st.units[tile.unit].owner == player.id) {
                const Unit& own = st.units[tile.unit];
                for (int n : st.neighbors(tile.xy())) {
                    double v = rate_position(st, player, own, st.tiles[n], false, ai);
                    double prev = ai.blocked_get(n);
                    ai.blocked_val[n] = F(prev + v + v);
                    ai.blocked_has[n] = 1;
                }
            } else {
                update_hitlist_for_unit(st, ti, player, ai);
            }
        }
    }
    sort_list_desc_by(frontier, [](const Mission& m) { return m.score; });
    size_t keep = std::max<size_t>(1, ai.city_tiles.size() * 3);
    for (size_t i = 0; i < frontier.size() && i < keep; ++i) ai.missions.push_back(frontier[i]);
    ai.rough_terrain = fdiv(double(rough), double(explored));
    adjust_military_needs(st, player, ai);
    for (size_t i = 0; i < ai.missions.size(); ++i)
        ai.missions[i].score = F(ai.missions[i].score + stupid_factor(st, player, 501 + static_cast<int>(i), 0));
    int base = 501 + static_cast<int>(ai.missions.size());
    for (size_t j = 0; j < ai.hit_list.size(); ++j)
        ai.hit_list[j].score = F(ai.hit_list[j].score + stupid_factor(st, player, base + static_cast<int>(j), 0));
    sort_list_desc_by(ai.missions, [](const Mission& m) { return m.score; });
    sort_list_desc_by(ai.hit_list, [](const UnitTarget& h) { return h.score; });
}

// =================================================================================================
// Empire decisions (spec 08 §5) -- the parts unit decisions also use
// =================================================================================================
struct UnitStats {
    double defence = 0.0, attack = 0.0, movement = 0.0, range = 0.0;
    std::vector<std::pair<int, double>> abilities;   // Dict[int, float] in insertion order

    void set(int a, double v) {
        for (auto& p : abilities) {
            if (p.first == a) {
                p.second = v;
                return;
            }
        }
        abilities.emplace_back(a, v);
    }
};

// TribeDataExtensions.HasUnitAbility 0x027eee1c (precomputed per tribe).
bool tribe_has_unit_ability(int tribe, int ability) {
    struct Table {
        bool v[TribeType::kCount][64];
        Table() {
            for (auto& row : v)
                for (auto& x : row) x = false;
            for (int t = 0; t < TribeType::kCount; ++t) {
                for (int tech : DATA.all_tech_for_tribe(t)) {
                    for (int u : DATA.techs[tech].unit_unlocks) {
                        const UnitData& ud = DATA.units[DATA.unit_override(u, t)];
                        for (int a : ud.abilities)
                            if (a >= 0 && a < 64) v[t][a] = true;
                    }
                }
            }
        }
    };
    static const Table table;
    if (tribe < 0 || tribe >= TribeType::kCount || ability < 0 || ability >= 64) return false;
    return table.v[tribe][ability];
}

// AI.GetDesiredUnitStats 0x0274dd70.
UnitStats desired_unit_stats(GameState& st, Player& player, const Tile* tile, AIState& ai) {
    UnitStats us;
    if (tile != nullptr && tribe_has_unit_ability(player.tribe, UnitAbility::Freeze)) {
        int fa = 0;
        int ice = 0;
        for (int ti : st.area(tile->xy(), 3, true, true)) {
            const Tile& t = st.tiles[ti];
            if (!t.get_explored(player.id)) continue;
            if ((t.climate != player.climate && t.owner == 0) || t.is_water()) fa += 2;
            if (t.unit >= 0 && st.units[t.unit].owner == player.id && st.units[t.unit].has(UnitAbility::FreezeArea))
                fa -= 80;
            if (t.terrain == Terrain::Ice) ice += 1;
        }
        us.set(UnitAbility::FreezeArea, double(fa));
        us.set(UnitAbility::Skate, double(ice * 5));
    }
    MilitaryStats& needs = ai.military_needs;
    if (!needs.has_normalized) needs.update_normal();
    double dA = needs.n_attack * 20.0, dD = needs.n_defense * 20.0, dM = needs.n_movement * 20.0,
           dR = needs.n_range * 20.0;
    us.attack = dA;
    us.defence = dD;
    us.movement = dM;
    us.range = dR;
    const std::pair<int, double> table[] = {
        {UnitAbility::Dash, 0.5 * dA},  {UnitAbility::Fortify, 0.5 * dD}, {UnitAbility::Escape, 0.5 * dM},
        {UnitAbility::Tentacles, dD},   {UnitAbility::Creep, dM},         {UnitAbility::Swarm, 2.0 * dM},
        {UnitAbility::Poison, dA},      {UnitAbility::Stomp, dA},         {UnitAbility::DoubleAttack, dA},
        {UnitAbility::Splash, dR},
    };
    for (const auto& p : table) us.set(p.first, F(p.second));
    int infiltrators = 0;
    for (int ui : ai.units)
        if (st.units[ui].has(UnitAbility::Infiltrate)) ++infiltrators;
    us.set(UnitAbility::Infiltrate, F((ai.enemy_population * 0.2) / (infiltrators + 1.0)));
    return us;
}

// AI.GetBuildUnitScore 0x0274e6bc.
double build_unit_score(GameState& st, Player& player, const UnitData& unit_data, const UnitStats& desired,
                        const Tile* tile, AIState& ai) {
    double s = (desired.attack * unit_data.attack * 0.1 + desired.defence * unit_data.defence * 0.1 +
                desired.movement * unit_data.movement + desired.range * unit_data.range);
    for (const auto& p : desired.abilities)
        if (unit_data.has(p.first)) s += p.second;
    if (tile != nullptr) {
        Unit hypo;   // a hypothetical unit: never in the pool
        hypo.id = 0;
        hypo.owner = player.id;
        hypo.type = unit_data.type;
        hypo.coordinates = tile->xy();
        hypo.home = unit_data.has(UnitAbility::Independent) ? NULL_XY : tile->xy();
        hypo.health = unit_data.health;
        hypo.created_turn = st.current_turn;
        hypo.moved = false;
        hypo.attacked = false;
        s += rate_position(st, player, hypo, *tile, false, ai) * 0.5;
    }
    return F(s + ai.unit_need * 20.0);
}

// AI.GetConnectionScore 0x0274f6ac.
double connection_score(GameState& st, const Player& player, XY coords, int rng) {
    double total = 0.0;
    bool any_connected = false;
    for (int ti : st.area(coords, rng, true, false)) {
        const Tile& t = st.tiles[ti];
        if (t.is_city() && t.owner == player.id) {
            bool connected = R::is_connected(t) || t.xy() == player.start_tile;
            any_connected = any_connected || connected;
            total += 1.0 + ((!R::is_connected(t) && t.xy() != player.start_tile) ? 0.5 : 0.0);
        }
    }
    return (any_connected ? 1.0 : 0.1) * 5.0 * total * total;
}

// AI.GetImprovementAbilityScore 0x0274f280.
double improvement_ability_score(GameState& st, Player& player, const ImprovementData& data, const Tile& tile,
                                 AIState& ai) {
    double s = 0.0;
    bool algae = false;
    for (const Creates& c : data.creates) {
        if (c.resource) s += 20.0;
        algae = algae || c.effect == TileEffect::Algae;
    }
    if (data.has(ImprovementAbility::Embark) || data.has(ImprovementAbility::Bridge) || algae) {
        int ti = tile_index_of(st, tile);
        if (ti >= 0 && ti < static_cast<int>(ai.blocked_has.size()) && ai.blocked_has[ti]) s += ai.blocked_val[ti];
    }
    if (data.has(ImprovementAbility::Network)) s += connection_score(st, player, tile.xy(), data.range);
    return s;
}

// AI.GetImprovementScore 0x0274ad60.
double improvement_score(GameState& st, const ImprovementData& data, const Tile& tile, Player& player, AIState& ai) {
    PG_PROF("B::improvement_score");
    if (!R::can_build(st, tile, player, data)) return 0.0;
    int pop = data.population_reward;
    if (data.has(ImprovementAbility::Patina)) pop += R::max_level(st, data, &player) * data.growth_population;
    double s = double(pop * 25) + double(data.currency_reward << 1) + double(data.work * 20);
    int unit = 0;
    for (const Creates& c : data.creates) {
        if (c.unit) {
            unit = c.unit;
            break;
        }
    }
    if (unit) {
        UnitStats desired = desired_unit_stats(st, player, &tile, ai);
        s += build_unit_score(st, player, DATA.units[unit], desired, &tile, ai);
    }
    if (!data.adjacency_improvements.empty()) {
        int adj = R::adjacency_bonus(st, tile, data);
        bool polaris = false;
        for (const Requirement& r : data.adjacency_improvements) {
            if (r.improvement == ImprovementType::PolarisClimate) {
                polaris = true;
                break;
            }
        }
        if (polaris) adj += static_cast<int>(floordiv(ai.frozen_tile_count, 20));
        int growth = data.growth_population;
        s += double(adj * 20 * growth) + double(adj * 20 * data.work);
    }
    if (!tile.ruling_city.null()) {
        const Tile& city = st.at(tile.ruling_city);
        const Improvement* imp = city.improvement();
        if (imp != nullptr && imp->type == ImprovementType::City && imp->level < pop + imp->xp)
            s += double(floordiv(200, std::max(data.cost, 1)));
        if (data.is_route_opener()) {
            bool blocked = false;
            for (int ni : st.area(city.xy(), 1, true, false)) {
                const Tile& n = st.tiles[ni];
                if (n.has_imp && n.imp.data().is_route_opener()) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                if (!R::is_connected(city)) s += 30.0;
                if (city.xy() == player.start_tile && player.cities > 1) s += 80.0;
            }
        }
    }
    if (st.settings.game_mode == GameMode::Perfection) s += data.score_reward / 10.0;
    s += improvement_ability_score(st, player, data, tile, ai);
    if (data.type != ImprovementType::Road) {
        int res = R::get_resource(st, tile, player.id);
        if (res != 0) {
            bool any = false;
            for (const Requirement& r : data.terrain_requirements) {
                if (r.resource == res) {
                    any = true;
                    break;
                }
            }
            if (!any) s *= 0.5;
        }
    }
    return F(s);
}

// =================================================================================================
// Unit decisions (spec 08 §4)
// =================================================================================================
// UnitDataExtensions.CanPerformAnyAbility 0x027efec4.
bool can_perform_any_ability(GameState& st, const Unit& u) {
    if (R::can_recover(st, u)) return true;
    const Tile* tile = st.tile(u.coordinates);
    if (R::can_heal_others(st, u) && !R::heal_options(st, *tile, u.owner).empty()) return true;
    if (R::can_be_promoted(st, u) || R::can_freeze_area(st, u, 1) || R::can_break_ice(st, u) || R::can_explode(st, u))
        return true;
    const Player* p = st.player(u.owner);
    if (p != nullptr && R::has_player_ability(*p, PlayerAbility::Disband) && !u.moved && !u.attacked) return true;
    if (u.has(UnitAbility::Grow) || p == nullptr) return false;
    for (int x : R::unlocked_upgrades_for_unit(st, *p, u.type))
        if (p->currency >= DATA.units[x].cost) return true;
    return false;
}

// UnitDataExtensions.CanPerformAnyAction 0x027e719c.
bool can_perform_any_action(GameState& st, const Unit& u) {
    PG_PROF("B::can_perform_any_action");
    if (can_perform_any_ability(st, u)) return true;
    bool dash;
    if (u.attacked)
        dash = false;
    else if (u.moved)
        dash = u.has(UnitAbility::Dash);
    else
        return true;
    if (u.moved && !dash && !R::can_be_promoted(st, u)) return false;
    if (u.moved) return !R::attack_options(st, u).empty();
    return true;
}

// AI.AddAttackOptions 0x027487d0.
void add_attack_options(GameState& st, Player& player, const Unit& unit, double current,
                        std::vector<ScoredCommand>& cmds, AIState& ai) {
    for (XY c : R::attack_options(st, unit)) {
        const Tile& t = st.at(c);
        double score = rate_battle(st, unit, t);
        int d = t.unit;
        for (const UnitTarget& h : ai.hit_list)
            if (h.unit == d) score += h.score;
        if (d >= 0) {
            R::BattleResults r = R::battle_results(st, unit, st.units[d], true, false);
            if (r.move_to_defeated_tile) score += (rate_position(st, player, unit, t, false, ai) - current) * 0.3;
        }
        if (score > 0.0) {
            bool has_agg = false;
            int agg = 0;
            if (d >= 0) {
                agg = get_aggression(st, player, st.units[d].owner);
                has_agg = true;
            } else if (unit.has(UnitAbility::Infiltrate) && t.is_city() && t.owner != 0 && t.owner != player.id) {
                agg = get_aggression(st, player, t.owner);
                has_agg = true;
            }
            if (has_agg) score = score + score * double(agg) * 0.001;
        }
        if (score > 0.0) cmds.push_back({Command::attack(player.id, unit.id, unit.coordinates, c), F(score)});
    }
}

// AI.AddUnitMoveOptions 0x02748c34.
void add_unit_move_options(GameState& st, Player& player, const Unit& unit, const Tile& tile, double current,
                           std::vector<ScoredCommand>& cmds, AIState& ai) {
    cmds.push_back({Command::at(CommandType::Stay, player.id, unit.coordinates), F(current * 0.8)});
    bool can_attack = unit.can_attack();
    for (XY c : R::move_options(st, unit, R::get_movement(st, unit))) {
        const Tile& dest = st.at(c);
        double score = rate_position(st, player, unit, dest, can_attack, ai);
        if (unit.data().has(UnitAbility::Carry) && tile.is_water() && !dest.is_water())
            score += double(unit.data().cost) * -10.0;
        cmds.push_back({Command::move(player.id, unit.id, unit.coordinates, c), F(score + 5.0)});
    }
}

// AI.AddUnitActionOptions 0x02749030.
void add_unit_action_options(GameState& st, Player& player, const Unit& unit, const Tile& tile, double current,
                             std::vector<ScoredCommand>& cmds, AIState& ai) {
    std::vector<Command> actions;
    L::unit_actions(st, player, tile, actions, false);
    for (const Command& cmd : actions) {
        int t = cmd.type;
        if (t == CommandType::Capture) {
            int agg = get_aggression(st, player, tile.owner);
            cmds.push_back({cmd, double(static_cast<int>(double(agg) / 2.0) + 400)});
        } else if (t == CommandType::ExamineRuins) {
            cmds.push_back({cmd, 500.0});
        } else if (t == CommandType::Recover) {
            int amount = R::unit_heal_amount(st, unit, tile);
            cmds.push_back({cmd, F(amount * 0.1 + current)});
        } else if (t == CommandType::HealOthers) {
            double s = 0.0;
            for (int hi : R::heal_options(st, tile, unit.owner, false)) {
                const Tile& h = st.tiles[hi];
                s += R::unit_heal_amount(st, st.units[h.unit], h) * 0.1;
            }
            if (s > 0.0) cmds.push_back({cmd, F(s * 50.0)});
        } else if (t == CommandType::Promote) {
            cmds.push_back({cmd, 5000.0});
        } else if (t == CommandType::FreezeArea) {
            int n = 0;
            for (int x : st.area(unit.coordinates, 1, true, true))
                if (R::is_freezable(st, st.tiles[x], player, false)) ++n;
            cmds.push_back({cmd, double(n * 50)});
        } else if (t == CommandType::BreakIce) {
            if (player.tribe != TribeType::Polaris) {
                int n = 0;
                for (int x : st.area(unit.coordinates, 1, true, false))
                    if (R::has_breakable_ice(st, st.tiles[x], player.id)) ++n;
                cmds.push_back({cmd, double(n * 50)});
            }
        } else if (t == CommandType::Explode) {
            double s = tile.is_water() ? ai.blocked_get(tile_index_of(st, tile)) + 0.0 : 0.0;
            if (unit.has_leader()) s -= 1.0;
            if (unit.has_follower()) s -= 2.0;
            if (tile.resource != ResourceType::Spores) s += 2.0;
            for (int x : st.area(unit.coordinates, 1, true, false)) {
                Unit* d = R::visible_unit(st, st.tiles[x], player.id);
                if (d != nullptr && d->owner != unit.owner) {
                    R::BattleResults r = R::battle_results(st, unit, *d, true, false, false);
                    s += (double(r.attack_damage) / double(R::max_health(st, *d))) * double(d->data().cost);
                }
            }
            if (s > 0.0) {
                s -= (double(unit.health) / double(R::max_health(st, unit))) * double(unit.data().cost);
                if (s > 0.0) cmds.push_back({cmd, F(s * 100.0)});
            }
        } else if (t == CommandType::Boost || t == CommandType::Swarm) {
            int n = static_cast<int>(R::boost_options(st, tile, player.id).size());
            if (n > 0) cmds.push_back({cmd, double(n * 50)});
        } else if (t == CommandType::Build) {
            double s = improvement_score(st, DATA.improvements[cmd.arg], tile, player, ai);
            if (s > 0.0) cmds.push_back({cmd, F(s * 10.0)});
        }
    }
}

// AI.PickBestPossibleCommand 0x0274a524: add noise, unstable sort descending, return the top command if it is
// valid, else nothing (star saving).
bool pick_best_possible_command(GameState& st, std::vector<ScoredCommand>& cmds, Player& player, Command* out) {
    if (cmds.empty()) return false;
    for (size_t i = 0; i < cmds.size(); ++i)
        cmds[i].score = F(cmds[i].score + stupid_factor(st, player, 101 + static_cast<int>(i), 0));
    sort_list_desc_by(cmds, [](const ScoredCommand& sc) { return sc.score; });
    const Command& best = cmds[0].command;
    if (C::is_valid(st, best)) {
        *out = best;
        return true;
    }
    return false;
}

// AI.GetBestUnitMove 0x02745928.
bool best_unit_move(GameState& st, int unit_index, Player& player, AIState& ai, Command* out) {
    PG_PROF("B::best_unit_move");
    const Unit& unit = st.units[unit_index];
    const Tile& tile = *st.tile(unit.coordinates);
    double current = rate_position(st, player, unit, tile, false, ai);
    std::vector<ScoredCommand> cmds;
    if (unit.can_attack()) add_attack_options(st, player, unit, current, cmds, ai);
    if (unit.can_move()) add_unit_move_options(st, player, unit, tile, current, cmds, ai);
    add_unit_action_options(st, player, unit, tile, current, cmds, ai);
    return pick_best_possible_command(st, cmds, player, out);
}

// =================================================================================================
// Empire decisions (spec 08 §5)
// =================================================================================================
int tech_that_unlocks_terrain(int terrain) {
    for (int t : DATA.tech_order) {
        for (const auto& mu : DATA.techs[t].movement_unlocks)
            if (mu.first == terrain) return DATA.techs[t].type;
    }
    return -1;
}

int tech_that_unlocks_improvement(int imp, int tribe) {
    int original = imp;
    for (const auto& ab : DATA.tribes[tribe].improvement_overrides)
        if (ab.second == imp) original = ab.first;
    for (int t : DATA.tech_order) {
        if (contains(DATA.techs[t].improvement_unlocks, original)) return DATA.techs[t].type;
    }
    return -1;
}

struct Needed {
    int v[TechType::kCount];
    bool has[TechType::kCount];
    void add(int t, int amount) {
        v[t] = (has[t] ? v[t] : 0) + amount;
        has[t] = true;
    }
};

// AI.CheckForTechNeeds 0x0274b4c0.
Needed check_for_tech_needs(GameState& st, Player& player) {
    PG_PROF("B::check_for_tech_needs");
    Needed needed{};
    int unconnected = 0, field_forest = 0;
    std::vector<int> unlocked = R::unlocked_improvements(player);
    for (const Tile& tile : st.tiles) {
        if (!tile.get_explored(player.id)) continue;
        if (tile.owner == player.id) {
            if (tile.is_city() && !R::is_connected(tile)) unconnected += 1;
            if (tile.terrain == Terrain::Forest || tile.terrain == Terrain::Field) field_forest += 1;
        }
        if (!R::can_be_accessed_by_player(st, tile, player)) {
            int t = tech_that_unlocks_terrain(tile.terrain);
            if (t >= 0) needed.add(t, 1);
        }
        if (tile.resource != 0 && R::is_resource_visible(st, player, tile.resource)) {
            for (int d : manual_improvements_for_resource(tile.resource)) {
                const ImprovementData& dd = DATA.improvements[d];
                if (dd.has(ImprovementAbility::Freelance) && !contains(unlocked, dd.type)) {
                    int t = tech_that_unlocks_improvement(dd.type, player.tribe);
                    if (t >= 0) needed.add(t, 5);
                }
            }
        }
    }
    if (field_forest >= 1) {
        needed.v[TechType::Roads] = field_forest + field_forest * unconnected;
        needed.has[TechType::Roads] = true;
    }
    return needed;
}

// TileData.upgrade_tech of one call: tile index -> ordered (tech, value).
using UpgradeTech = std::vector<std::vector<std::pair<int, double>>>;

// TileData.CanTechUpgradeCity 0x027a7650.
bool can_tech_upgrade_city(const Tile& city, const std::vector<std::pair<int, double>>& upgrade_tech, int tech) {
    for (const auto& p : upgrade_tech)
        if (p.first == tech) return double(city.population_needed_to_upgrade()) < p.second;
    return false;
}

// AI.AddPossibleResearchCommands 0x0274b7f4.
void add_possible_research_commands(GameState& st, Player& player, const Needed& needed,
                                    std::vector<ScoredCommand>& cmds, AIState& ai) {
    PG_PROF("B::add_research");
    UpgradeTech upgrade_tech(st.tiles.size());   // every empire tile starts empty (t.upgrade_tech = {})
    UnitStats desired = desired_unit_stats(st, player, nullptr, ai);
    for (int tech : R::unlockable_tech(player)) {
        const TechData& td = DATA.techs[tech];
        double score = needed.has[tech] ? double(needed.v[tech] * 3) : 0.0;
        double units = 0.0;
        for (int u : td.unit_unlocks)
            units += build_unit_score(st, player, DATA.units[u], desired, nullptr, ai) * double(player.cities);
        score += units;
        for (int i : td.improvement_unlocks) {
            const ImprovementData& data = DATA.improvements[i];
            double total = 0.0;
            if (!data.hidden) {
                for (int ti : ai.empire_tiles) {
                    const Tile& t = st.tiles[ti];
                    double v = improvement_score(st, data, t, player, ai);
                    if (v != 0.0) {
                        total += v;
                        int pop = population_at(st, t, data);
                        if (!t.ruling_city.null() && fdiv(double(data.cost), double(pop)) < 5.0) {
                            auto& lst = upgrade_tech[st.tile_index(t.ruling_city)];
                            bool found = false;
                            for (auto& p : lst) {
                                if (p.first == tech) {
                                    p.second = F(p.second + double(pop));
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) lst.emplace_back(tech, F(0.0 + double(pop)));
                        }
                    }
                }
            }
            if (data.has(ImprovementAbility::Limited)) total *= double(ai.city_tiles.size());
            score += total / 5.0;
        }
        score += double(static_cast<int>(td.ability_unlocks.size()) * 5);
        for (int ci : ai.city_tiles)
            if (can_tech_upgrade_city(st.tiles[ci], upgrade_tech[ci], tech)) score += 20.0;
        score = F(score * price_factor(R::tech_price(tech, player), player));
        cmds.push_back({Command::research(player.id, tech), score});
    }
}

// AI.AddPossibleTrainUnitCommands 0x0274c118.
void add_possible_train_unit_commands(GameState& st, Player& player, std::vector<ScoredCommand>& cmds, AIState& ai) {
    PG_PROF("B::add_train");
    std::vector<Command> trains, actions;
    for (size_t i = 0; i < st.tiles.size(); ++i) {
        const Tile& tile = st.tiles[i];
        if (!tile.get_explored(player.id)) continue;
        trains.clear();
        L::trainable_units(st, player, tile, trains, false);
        bool own_unit = tile.unit >= 0 && st.units[tile.unit].owner == player.id;
        // desired_unit_stats is a pure function of the state here (military needs are already normalized by
        // AnalyzeSituation and the research pass), so it is only computed where Python reads it.
        if (trains.empty() && !own_unit) continue;
        UnitStats desired = desired_unit_stats(st, player, &tile, ai);
        if (!trains.empty()) {
            double threat = city_threat_level(st, tile);
            double bonus = 0.0;
            if (tile.owner == player.id && threat > 0.0) {
                bonus = 100.0;
                desired.defence = desired.defence + threat * 20.0;
            }
            for (const Command& cmd : trains) {
                const UnitData& ud = DATA.units[cmd.arg];
                double s = build_unit_score(st, player, ud, desired, &tile, ai);
                double b = C::is_valid(st, cmd) ? bonus : 0.0;
                double v = F((s + b) * price_factor(ud.cost, player));
                if (v > 0.0) cmds.push_back({cmd, v});
            }
        }
        if (own_unit) {
            int base = st.units[tile.unit].type;
            actions.clear();
            L::unit_actions(st, player, tile, actions, false);
            for (const Command& cmd : actions) {
                if (cmd.type != CommandType::Upgrade) continue;
                for (int up : R::unlocked_upgrades_for_unit(st, player, base)) {
                    const UnitData& ud = DATA.units[up];
                    double bs = build_unit_score(st, player, ud, desired, &tile, ai);
                    double v = F(bs * price_factor(ud.cost, player));
                    cmds.push_back({cmd, v});
                }
            }
        }
    }
}

// AI.AddPossibleImprovementCommands 0x0274cb90.
void add_possible_improvement_commands(GameState& st, Player& player, std::vector<ScoredCommand>& cmds, AIState& ai) {
    PG_PROF("B::add_improvement");
    std::vector<Command> builds;
    for (int ti : ai.empire_tiles) {
        const Tile& tile = st.tiles[ti];
        if (tile.has_imp) continue;
        builds.clear();
        L::buildable_improvements(st, player, tile, builds, true);
        for (const Command& cmd : builds) {
            const ImprovementData& data = DATA.improvements[cmd.arg];
            double s = improvement_score(st, data, tile, player, ai);
            int growth = data.growth_population;
            if ((s > 0.0 && data.population_reward >= 1) || growth > 0) {
                if (!tile.ruling_city.null()) {
                    const Tile& city = st.at(tile.ruling_city);
                    if (contains(ai.upgradeable_cities, city.xy()) && city.is_city()) {
                        int need = city.population_needed_to_upgrade();
                        if (need > 0)
                            s += fdiv(double(growth + data.population_reward), double(data.cost)) *
                                 double(floordiv(140, need));
                    }
                }
            }
            s = F(s * price_factor(data.cost, player));
            if (s > 1.0) cmds.push_back({cmd, s});
        }
    }
}

// AI.GetEmbassyScore 0x0274edd4.
double embassy_score(GameState& st, Player& player, int opp_id) {
    int income = DATA.embassy_income;
    double pf = price_factor(R::embassy_cost(st, player), player);
    int agg = get_aggression(st, player, opp_id);
    double base = R::has_peace_with(&player, opp_id) ? double(income * 5) : 0.0;
    if (agg < 5001 && !R::has_war_with(st, &player, st.player(opp_id)))
        return F(base + pf * double(income) + double(agg) * -0.001);
    return 0.0;
}

// AI.AddPossibleDiplomacyCommands 0x0274d188.
void add_possible_diplomacy_commands(GameState& st, Player& player, std::vector<ScoredCommand>& cmds) {
    std::vector<Command> found;
    for (int k = 0; k < player.n_known; ++k) L::diplomacy_commands(st, player, player.known_players[k], found, false);
    for (const Command& cmd : found) {
        int t = cmd.type;
        if (t == CommandType::EstablishEmbassy) {
            double s = embassy_score(st, player, cmd.arg);
            if (s > 0.0) cmds.push_back({cmd, s});
        } else if (t == CommandType::PeaceTreaty) {
            int x = cmd.a.null() ? 0 : cmd.a.x;
            int y = cmd.a.null() ? 0 : cmd.a.y;
            double r = double(st.random_hash.range_float(0.0f, 1.0f, {x, y, st.current_command}));
            if (r * get_opinion(st, player, cmd.arg) > LOVE_LIMIT) cmds.push_back({cmd, 1000.0});
        } else if (t == CommandType::BreakPeace) {
            double op = get_opinion(st, player, cmd.arg);
            if (op < BREAK_PEACE_LIMIT) {
                int inside = 0;
                for (const Tile& tl : st.tiles)
                    if (tl.owner == cmd.arg && tl.unit >= 0 && st.units[tl.unit].owner == player.id) ++inside;
                double s = op * -500.0 - double(inside * 200);
                if (s > 0.0) cmds.push_back({cmd, F(s)});
            }
        }
    }
}

// MapDataExtensions.GetCityPotential 0x027c3cec.
int city_potential(GameState& st, const Tile& city, const Player& player) {
    if (!city.has_imp || city.imp.type != ImprovementType::City) return 0;
    int v = city.imp.level * 10;
    for (int ti : st.area(city.xy(), city.imp.border_size, true, true)) {
        const Tile& t = st.tiles[ti];
        if (R::get_resource(st, t, player.id) != 0 && !t.has_imp) v += 10;
    }
    return v;
}

// AI.AddPossibleRoadBuildingCommands 0x0274d864.
void add_possible_road_building_commands(GameState& st, Player& player, std::vector<ScoredCommand>& cmds,
                                         AIState& ai) {
    const Tile* start = st.tile(player.start_tile);
    if (start == nullptr) return;
    bool road_unlocked = contains(R::unlocked_improvements(player), int(ImprovementType::Road));
    for (int ci : ai.city_tiles) {
        const Tile& city = st.tiles[ci];
        if (R::is_connected(city)) continue;
        R::PathSettings s;
        s.unit = nullptr;
        s.player = &player;
        s.allowed_terrain = {Terrain::Forest, Terrain::Field};
        s.port_required_for_water = true;
        s.allow_occupied = true;
        s.allow_enemy_tiles = false;
        s.allow_allies_tiles = false;
        s.follow_transport_paths = true;
        s.allow_old_routes = false;
        std::vector<XY> route;
        if (!R::get_path(st, start->xy(), city.xy(), 1000, s, &route) || route.empty()) continue;
        std::vector<XY> todo;
        for (XY c : route)
            if (!st.at(c).road_present()) todo.push_back(c);
        int pot = city_potential(st, city, player);
        if (!todo.empty() && road_unlocked) {
            double score = F(double(pot) / double(todo.size()));
            for (XY c : todo)
                cmds.push_back({Command::with_arg(CommandType::Build, player.id, ImprovementType::Road, c), score});
        }
    }
}

// AI.GetTileCommands 0x02745c28.
bool get_tile_commands(GameState& st, Player& player, int specific, AIState& ai, Command* out) {
    PG_PROF("B::get_tile_commands");
    std::vector<ScoredCommand> cmds;
    Needed needed = check_for_tech_needs(st, player);
    add_possible_research_commands(st, player, needed, cmds, ai);
    double explore_need = pymax(0.0, (double(player.cities * 20 + 25) - ai.explored_tiles) / 10.0);
    double need = (explore_need + double(ai.hit_list.size()) + double(ai.missions.size()) - double(ai.units.size())) /
                      3.0 +
                  1.0;
    ai.unit_need = F(need < 0.0 ? need + need : need);
    int frozen = 0;
    for (const Tile& t : st.tiles)
        if (t.owner == player.id && t.terrain == Terrain::Ice) ++frozen;
    ai.frozen_tile_count = frozen;
    add_possible_train_unit_commands(st, player, cmds, ai);
    add_possible_improvement_commands(st, player, cmds, ai);
    add_possible_diplomacy_commands(st, player, cmds);
    add_possible_road_building_commands(st, player, cmds, ai);
    if (specific >= 0) {
        std::vector<ScoredCommand> kept;
        for (const ScoredCommand& c : cmds)
            if (c.command.type == specific) kept.push_back(c);
        cmds.swap(kept);
    }
    return pick_best_possible_command(st, cmds, player, out);
}

// =================================================================================================
// Triggers
// =================================================================================================
// AI.EndCommand: EndMatch in the final turn, else EndTurn (EndMatchCommand is not modelled; the env stops at
// FinalTurn).
Command end_command(const GameState& st, const Player& player) {
    (void)st;
    return Command::end_turn(player.id);
}

// AI.ChooseCityReward 0x0274fa60.
int choose_city_reward(GameState& st, const Tile& tile, const int rewards[2]) {
    uint32_t h = st.random_hash.hash({tile.x, tile.y, st.current_command});
    if (rewards[0] == CityReward::BorderGrowth || rewards[1] == CityReward::BorderGrowth) return CityReward::BorderGrowth;
    if (rewards[0] == CityReward::SuperUnit || rewards[1] == CityReward::SuperUnit) return CityReward::SuperUnit;
    return rewards[h >> 31];
}

// AI.ShouldAcceptPeace 0x0274fe38.
bool should_accept_peace(GameState& st, Player& player, int opp_id) {
    return get_opinion(st, player, opp_id) > LOVE_LIMIT;
}

// CommandTriggerUtils.TryGetTriggerCommand 0x027bbeac.
bool trigger_command(GameState& st, Player& player, Command* out) {
    const CommandTrigger* trig_ptr = C::pending_trigger(st, player.id);
    if (trig_ptr == nullptr) return false;
    const CommandTrigger trig = *trig_ptr;
    if (trig.type == CommandTriggerType::CityLevelUp) {
        const Tile& tile = st.at(trig.coordinates);
        std::pair<int, int> rp = R::city_rewards_for_level(tile.imp.level - 1);
        const int rewards[2] = {rp.first, rp.second};
        Command cmd = Command::with_arg(CommandType::CityReward, player.id, choose_city_reward(st, tile, rewards),
                                        trig.coordinates);
        if (C::is_valid(st, cmd)) {
            *out = cmd;
            return true;
        }
        return false;
    }
    if (trig.type == CommandTriggerType::PeaceRequest) {
        *out = Command::peace_response(player.id, trig.opponent_id, should_accept_peace(st, player, trig.opponent_id));
        return true;
    }
    return false;
}

}  // namespace

// =================================================================================================
// Entry points
// =================================================================================================
// AI.GetMove 0x02745098.
Command get_move(GameState& st, Player& player, int specific) {
    PG_PROF("B::get_move");
    if (st.state == GameStateState::FinalTurn || player.handicap == -1) return end_command(st, player);
    AIState ai;
    load_map_data(st, player, ai);
    analyze_situation(st, player, ai);
    const std::vector<int> units = ai.units;   // list(ai.units)
    Command cmd;
    for (int ui : units) {
        const Unit& u = st.units[ui];
        if ((u.data().range > 1 || u.has(UnitAbility::Surprise)) && can_perform_any_action(st, u)) {
            if (best_unit_move(st, ui, player, ai, &cmd)) return cmd;
        }
    }
    for (int ui : units) {
        const Unit& u = st.units[ui];
        if (can_perform_any_action(st, u)) {
            if (best_unit_move(st, ui, player, ai, &cmd)) return cmd;
        }
    }
    if (get_tile_commands(st, player, specific, ai, &cmd)) return cmd;
    return end_command(st, player);
}

// What the game's bot plays next for `player`: pending triggers first, then AI.GetMove.
Command bot_command(GameState& st, Player& player) {
    Command cmd;
    if (trigger_command(st, player, &cmd)) return cmd;
    return get_move(st, player);
}

}  // namespace B
}  // namespace pg
