// GameLogicData v28: static balance tables (generated from the Python engine's own tables) and the
// tribe-override / tech-tree queries of polygym/engine/gamedata.py that do not depend on a player.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "generated/enums.hpp"

namespace pg {

struct Requirement {
    int terrain = 0, resource = 0, improvement = 0;
};
struct Rewards {
    int population = 0, currency = 0, score = 0;
};
struct Creates {
    int terrain = 0, resource = 0, unit = 0, effect = 0;
};

struct TechData {
    bool valid = false;
    int type = 0;
    int cost = 0;   // tier
    std::vector<int> tech_unlocks, unit_unlocks, improvement_unlocks;
    std::vector<std::pair<int, int>> movement_unlocks, defence_bonus_unlocks;   // ordered (terrain, value)
    std::vector<int> ability_unlocks, task_unlocks;
    uint32_t ability_mask = 0;   // PlayerAbility bits
};

struct UnitData {
    bool valid = false;
    int type = 0;
    bool hidden = false;
    int cost = 0, health = 0, defence = 0, movement = 0, range = 0, attack = 0, promotion_limit = 0;
    std::vector<int> abilities;
    std::vector<int> movement_terrain;
    int upgrades_from = -1, promotes_to = -1;   // -1 = None
    int growth_rate = 0;
    uint64_t ability_mask = 0;

    bool has(int ability) const { return (ability_mask >> ability) & 1u; }
    bool is_vehicle() const { return has(UnitAbility::Carry); }
    bool is_aquatic() const { return has(UnitAbility::Swim); }
    bool is_land_bound() const { return !has(UnitAbility::Swim); }
    // a swimmer that carries or has its own movementTerrain list: a flooded tile ends its move
    // (the reference engine's movement.rs `water_bound`)
    bool is_water_bound() const {
        return has(UnitAbility::Swim) && (has(UnitAbility::Carry) || !movement_terrain.empty());
    }
    int sight_range() const { return has(UnitAbility::Scout) ? 2 : 1; }
};

struct ImprovementData {
    bool valid = false;
    int type = 0;
    bool hidden = false;
    int cost = 0, work = 0, border_size = 0, max_level = 0, range = 0, growth_rate = 0;
    std::vector<int> abilities;
    std::vector<Requirement> terrain_requirements, adjacency_requirements, adjacency_improvements;
    std::vector<Rewards> rewards, growth_rewards;
    std::vector<int> routes;
    std::vector<Creates> creates;
    uint32_t ability_mask = 0;
    // derived
    int score_reward = 0;          // sum max(0, score)
    int population_reward = 0;
    int currency_reward = 0;
    int growth_population = 0;     // sum of growth_rewards population
    int growth_score_sum = 0;      // sum of growth_rewards score

    bool has(int ability) const { return (ability_mask >> ability) & 1u; }
    bool is_route_opener() const { return !routes.empty(); }
};

struct TribeData {
    bool valid = false;
    int type = 0, climate = 0, bonus = 0, starting_unit = 0, starting_stars = 5, category = 0;
    std::vector<int> starting_tech, starting_resource, abilities;
    std::vector<std::pair<int, int>> unit_overrides, tech_overrides, improvement_overrides;   // ordered
    std::vector<std::pair<int, double>> terrain_modifier, resource_modifier;                 // map generator
    std::string key;
    uint32_t ability_mask = 0;

    bool has(int ability) const { return (ability_mask >> ability) & 1u; }
};

struct GameLogicData {
    TechData techs[TechType::kCount];
    UnitData units[UnitType::kCount];
    ImprovementData improvements[ImprovementType::kCount];
    TribeData tribes[TribeType::kCount];
    std::vector<int> tech_order, unit_order, improvement_order;          // dict (JSON) order
    std::vector<std::pair<int, std::vector<int>>> resource_order;          // resource -> terrains, JSON order
    std::vector<int> task_improvements[TaskType::kCount];
    std::vector<int> resource_terrain[ResourceType::kCount];
    int embassy_income = 0;

    // per tribe: override lookups (identity when absent) and GetAllTechForTribe
    int unit_override_tbl[TribeType::kCount][UnitType::kCount];
    int tech_override_tbl[TribeType::kCount][TechType::kCount];
    int improvement_override_tbl[TribeType::kCount][ImprovementType::kCount];
    std::vector<int> all_tech[TribeType::kCount];

    GameLogicData();

    int tech_override(int tech, int tribe) const { return tech_override_tbl[tribe][tech]; }
    int unit_override(int unit, int tribe) const { return unit_override_tbl[tribe][unit]; }
    int improvement_override(int imp, int tribe) const { return improvement_override_tbl[tribe][imp]; }
    const std::vector<int>& all_tech_for_tribe(int tribe) const { return all_tech[tribe]; }

private:
    void load();
};

extern const GameLogicData& DATA;

}  // namespace pg
