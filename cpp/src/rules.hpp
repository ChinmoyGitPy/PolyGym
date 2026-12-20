// Read-only game rules (port of polygym/engine/rules.py plus the player-dependent queries of gamedata.py).
// Function names follow the Python port; each Python docstring names the binary method it ports.
// Nothing here changes game state except Player::relation() lookups that the Python port also performs.
#pragma once

#include <utility>
#include <vector>

#include "state.hpp"

namespace pg {
namespace R {

// ScoreSheet..cctor (spec 07 §1)
constexpr int TILE_VALUE = 20;
constexpr int CITY_LEVEL_SCORE = 50;
constexpr int CITY_STARVATION_PENALTY = 100;
constexpr int CITY_XP_SCORE = 5;
constexpr int EXPLORE_VALUE = 5;
constexpr int COST_BLOCK = 1000;

// ---- player-dependent GameLogicData queries (gamedata.py) ------------------------------------------------
// unlocked_tech(player) is player.available_tech in order (every entry has TechData).
const TechCache& tech_cache(const Player& p);                      // derived tech data, cached on the player
const std::vector<int>& unlocked_movements(const Player& p);         // duplicates kept; Water added after Ocean
bool movement_unlocked(const Player& p, int terrain);                // terrain in unlocked_movements(p)
bool has_player_ability(const Player& p, int ability);
int terrain_defence_bonus(const Player& p, int terrain);
std::vector<int> unlocked_units(GameState& st, const Player& p, bool include_hidden = false);
const std::vector<int>& unlocked_improvements(const Player& p);    // duplicates dropped, order kept
bool improvement_unlocked(const Player& p, int imp);
const std::vector<int>& unlockable_tech(const Player& p);
std::vector<int> unlocked_upgrades_for_unit(GameState& st, const Player& p, int base);
int tech_price(int tech, const Player& p);

// ---- diplomacy ------------------------------------------------------------------------------------------
bool has_peace_with(const Player* p, int other_id);
bool in_cooldown_with(const Player* p, int other_id);
bool has_made_current_turn(const GameState& st, const Player& p);
bool attacked_within_turn(const GameState& st, const Player& a, int b_id);
bool has_war_with(const GameState& st, const Player* p, const Player* o);
bool has_active_peace_treaty(const GameState& st, const Unit& unit, const Player* player);
int embassy_level(const Player& host, int visitor_id);
bool has_active_embassy_with(const GameState& st, const Player& visitor, const Player& host);
int embassy_cost(const GameState& st, const Player& p);
int income_from_embassy(const GameState& st, const Player* host, const Player* visitor);
bool is_alive(const GameState& st, const Player& p);
int count_units(const GameState& st, int pid);
bool owns_their_capital(const GameState& st, const Player& p);
XY current_capital(const GameState& st, const Player& p);

// ---- visibility -----------------------------------------------------------------------------------------
bool is_invisible(const GameState& st, const Unit& unit, int viewer_id);
// TileData.GetUnit(state, playerId, includeHidden): nullptr on unexplored tiles or invisible enemies.
Unit* visible_unit(GameState& st, const Tile& tile, int viewer_id, bool include_hidden = false);

// ---- unit stats -----------------------------------------------------------------------------------------
int get_attack(const GameState& st, const Unit& unit);
int get_defence_bonus(const GameState& st, const Unit& unit);
int get_defence(const GameState& st, const Unit& unit);
int max_health(const GameState& st, const Unit& unit);
int get_movement(const GameState& st, const Unit& unit);
int full_cost(const GameState& st, const Unit& unit);
int unit_score(const GameState& st, const Unit& unit);
int unit_age(const GameState& st, const Unit& unit);
std::vector<int> allowed_terrain(const GameState& st, const Unit& unit);
int promotion_limit(const GameState& st, const Player* player);

// ---- combat ---------------------------------------------------------------------------------------------
struct BattleResults {
    int attack_damage = 0;
    int retaliation_damage = -1;
    bool move_to_defeated_tile = false;
    bool reset_pacifist = false;
    int floored_half_attack_damage() const { return (attack_damage / 20) * 10; }
};
bool can_defender_retaliate(GameState& st, const Unit& attacker, const Unit& defender, int attack_damage);
BattleResults battle_results(GameState& st, const Unit& attacker, const Unit& defender, bool account_for_peace = true,
                             bool simple_data = false, bool need_move = true);
bool is_resource_visible(const GameState& st, const Player& player, int resource);
// the reference engine's infiltrate.rs visible_resource: the resource player `pid` sees on the tile; 0 on a tile it has not
// explored, with an improvement, without a resource, or of a kind its technology does not reveal.
int visible_resource(const GameState& st, int pid, const Tile& tile);
int get_resource(const GameState& st, const Tile& tile, int pid);   // 0 = None
bool is_connected(const Tile& tile);
bool can_be_accessed_by_player(const GameState& st, const Tile& tile, const Player& player);
bool is_being_captured(const GameState& st, const Tile& tile);
bool is_floodable(const Tile& tile);
std::vector<XY> attack_options_at(GameState& st, int player_id, XY pos, int rng, bool include_hidden_tiles = false,
                                  const Unit* unit = nullptr, bool ignore_diplomacy = false);
// rng < 0: the unit's own range.
std::vector<XY> attack_options(GameState& st, const Unit& unit, bool ignore_diplomacy = false, int rng = -1);

// ---- movement & pathfinding -----------------------------------------------------------------------------
struct PathSettings {
    const Unit* unit = nullptr;
    const Player* player = nullptr;
    std::vector<int> allowed_terrain;
    bool port_required_for_water = true;
    bool allow_occupied = false;
    bool allow_enemy_tiles = true;
    bool allow_allies_tiles = false;
    bool follow_transport_paths = false;
    bool allow_old_routes = false;
};
PathSettings settings_for_unit(const GameState& st, const Unit& unit);
PathSettings settings_for_router(const GameState& st, const Player* player, const std::vector<int>& allowed);
bool can_player_embark(const Player& player);
bool has_embark_improvement(const Tile& tile);
int will_unit_embark(const GameState& st, const Unit& unit, const Tile& target);   // 1 embark, 2 disembark, 0
bool has_road_to(const GameState& st, const Tile& to_tile, const Tile& from_tile, int owner_id);
int movement_cost(GameState& st, const Tile& to_tile, const Tile& from_tile, const PathSettings& s);
bool is_tile_accessible(GameState& st, const Tile& tile, const Tile* origin, const PathSettings& s);
bool is_allowed_to_finish(GameState& st, const Tile& tile, const PathSettings& s);
// max_cost < 0: GetMovement(unit).
// `pops_out`, when given, receives how many tiles the search dequeued (the legal-move generator uses it).
std::vector<XY> move_options(GameState& st, const Unit& unit, int max_cost = -1, int* pops_out = nullptr);
// PathFinder.GetPath: true and the path (start included) in *out, or false (None).
bool get_path(GameState& st, XY start, XY dest, int max_moves, const PathSettings& s, std::vector<XY>* out);
bool get_path(GameState& st, XY start, XY dest, int max_moves, const Unit& unit, std::vector<XY>* out);

// ---- economy --------------------------------------------------------------------------------------------
int improvement_score(const GameState& st, const Tile& tile);
int level_up_score(const Improvement& imp);
int population_at_level(const ImprovementData& data, int level);
int max_level(const GameState& st, const ImprovementData& data, const Player* player);
int adjacency_bonus(const GameState& st, const Tile& tile, const ImprovementData& data);
int count_ice_tiles(const GameState& st);
int calculate_improvement_level(const GameState& st, const Tile& tile);
bool is_improvement_doubled(const GameState& st, const Tile& tile, const ImprovementData& data);
int calculate_work(const GameState& st, const Tile& tile, int level);
int calculate_work_foreign(const GameState& st, const Tile& tile, const Player& player);
int raw_production(const GameState& st, const Tile& tile);
int income_for(const GameState& st, const Player& player);
std::pair<int, int> city_rewards_for_level(int level);
int city_unit_count(const GameState& st, XY city);
bool can_city_support_unit(const GameState& st, XY coords);
bool has_unit_terrain(const GameState& st, XY coords, const UnitData& unit_data);

// ---- building -------------------------------------------------------------------------------------------
bool has_improvement_within_city_borders(const GameState& st, XY city, int imp_type);
int possible_bridge_direction(const GameState& st, const Tile& tile, const Player* player);
bool meets_requirement(const GameState& st, const Tile& tile, const ImprovementData& data, const Player& player);
bool meets_adjacency_requirement(const GameState& st, const Tile& tile, const std::vector<Requirement>& reqs);
bool can_build(GameState& st, const Tile& tile, const Player& player, const ImprovementData& data);
bool can_destroy(GameState& st, const Tile& tile, const Player& player);

// ---- unit capability predicates -------------------------------------------------------------------------
bool can_capture(const GameState& st, const Unit& unit, const Tile& tile, bool include_next_turn = false,
                 bool only_on_tile = true);
bool can_examine_ruins(const GameState& st, const Unit& unit, const Tile& tile);
bool can_recover(const GameState& st, const Unit& unit);
std::vector<int> heal_options(const GameState& st, const Tile& tile, int owner_id, bool include_center = false);
bool can_heal_others(const GameState& st, const Unit& unit);
bool can_be_promoted(const GameState& st, const Unit& unit);
bool can_disband(const GameState& st, const Unit& unit, const Player& player);
bool can_unit_build(const Unit& unit);
bool can_disembark(const GameState& st, const Unit& unit);
bool is_freezable_unit(const GameState& st, const Unit& unit, const Player& player);
bool is_freezable(GameState& st, const Tile& tile, const Player& player, bool only_owned = false);
bool can_freeze_area(GameState& st, const Unit& unit, int size = 1);
bool has_breakable_ice(const GameState& st, const Tile& tile, int pid);
bool can_break_ice(const GameState& st, const Unit& unit);
bool can_explode(const GameState& st, const Unit& unit);
std::vector<int> boost_options(const GameState& st, const Tile& tile, int pid);   // tile indices
int unit_heal_amount(const GameState& st, const Unit& unit, const Tile& tile);

// ---- score & victory ------------------------------------------------------------------------------------
double difficulty_bonus_multiplier(const GameState& st);
int end_score(const GameState& st, const Player& p);
int count_capitals(const GameState& st, const Player& p);
std::vector<int> players_sorted_by_rank(const GameState& st);   // indices into st.players
int count_real_alive_players(const GameState& st);
int count_alive_players(const GameState& st);
bool try_get_winner(const GameState& st, int* winner);           // GameState.TryGetWinnerDefault

}  // namespace R
}  // namespace pg
