// Port of polygym/engine/rules.py and the player-dependent queries of polygym/engine/gamedata.py.
#include "rules.hpp"
#include "profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <queue>

#include "dotnet_sort.hpp"

namespace pg {
namespace R {

namespace {
inline bool contains(const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }
inline bool contains_xy(const std::vector<XY>& v, XY x) { return std::find(v.begin(), v.end(), x) != v.end(); }
}  // namespace

// =================================================================================================
// GameLogicData queries that take a player
// =================================================================================================
// The derived tech data is recomputed only when the player's techs or completed tasks change (both only grow).
static uint32_t tech_key(const Player& p) {
    uint32_t m = 0;
    for (int i = 0; i < p.n_tasks; ++i)
        if (p.tasks[i].completed) m |= 1u << p.tasks[i].type;
    return (uint32_t(p.n_tech) << 16) | m;
}

static void refresh_tech_cache(const Player& p, uint32_t key) {
    TechCache& c = p.tc;
    c.valid = true;
    c.key = key;
    // GetUnlockedMovements 0x02806ebc
    c.movements.clear();
    for (int i = 0; i < p.n_tech; ++i) {
        const TechData& td = DATA.techs[p.available_tech[i]];
        if (!td.valid) continue;
        for (const auto& m : td.movement_unlocks) c.movements.push_back(m.first);
    }
    if (contains(c.movements, Terrain::Ocean) && !contains(c.movements, Terrain::Water))
        c.movements.push_back(Terrain::Water);
    c.movement_set = 0;
    for (int t : c.movements) c.movement_set |= 1u << t;
    // PlayerExtensions.HasAbility / GetDefenceBonus
    c.ability_mask = 0;
    for (int i = 0; i < p.n_tech; ++i) {
        const TechData& td = DATA.techs[p.available_tech[i]];
        if (td.valid) c.ability_mask |= td.ability_mask;
    }
    for (int terrain = 0; terrain < Terrain::kCount; ++terrain) {
        int v = 1;
        bool found = false;
        for (int i = 0; i < p.n_tech && !found; ++i) {
            const TechData& td = DATA.techs[p.available_tech[i]];
            if (!td.valid) continue;
            for (const auto& d : td.defence_bonus_unlocks) {
                if (d.first == terrain) {
                    v = d.second;
                    found = true;
                    break;
                }
            }
        }
        c.defence_bonus[terrain] = static_cast<int8_t>(v);
    }
    // GetUnlockedImprovements 0x02806764 (tech improvements, then completed tasks' improvements)
    c.improvements.clear();
    for (int i = 0; i < p.n_tech; ++i) {
        const TechData& td = DATA.techs[p.available_tech[i]];
        if (!td.valid) continue;
        for (int i0 : td.improvement_unlocks) {
            int imp = DATA.improvement_override(i0, p.tribe);
            if (!DATA.improvements[imp].hidden && !contains(c.improvements, imp)) c.improvements.push_back(imp);
        }
    }
    for (int k = 0; k < p.n_tasks; ++k) {
        const Task& task = p.tasks[k];
        if (!task.completed) continue;
        for (int imp : DATA.task_improvements[task.type])
            if (!contains(c.improvements, imp)) c.improvements.push_back(imp);
    }
    c.improvement_set = 0;
    for (int imp : c.improvements) c.improvement_set |= uint64_t(1) << imp;
    // GetUnlockableTech (v >= 114)
    c.unlockable.clear();
    int tribe = p.tribe;
    for (int t : DATA.all_tech_for_tribe(tribe)) {
        const TechData& data = DATA.techs[t];
        if (p.has_tech(t)) {
            for (int c0 : data.tech_unlocks) {
                int x = DATA.tech_override(c0, tribe);
                if (!p.has_tech(x) && !contains(c.unlockable, x)) c.unlockable.push_back(x);
            }
        } else {
            for (int c0 : data.tech_unlocks) {
                int x = DATA.tech_override(c0, tribe);
                if (p.has_tech(x) && !contains(c.unlockable, t)) {
                    c.unlockable.push_back(t);
                    break;
                }
            }
        }
    }
    // IsResourceVisibleToPlayer 0x028066f4, for every resource
    auto requires = [](const ImprovementData& d, int resource) {
        for (const auto& r : d.terrain_requirements)
            if (r.resource == resource) return true;
        return false;
    };
    c.resource_visible = 0;
    for (int resource = 1; resource < ResourceType::kCount; ++resource) {
        bool vis = false;
        for (int i : c.improvements)
            if (requires(DATA.improvements[i], resource)) {
                vis = true;
                break;
            }
        for (size_t k = 0; k < c.unlockable.size() && !vis; ++k) {
            for (int i0 : DATA.techs[c.unlockable[k]].improvement_unlocks) {
                int i = DATA.improvement_override(i0, p.tribe);
                if (!DATA.improvements[i].hidden && requires(DATA.improvements[i], resource)) {
                    vis = true;
                    break;
                }
            }
        }
        if (vis) c.resource_visible |= 1u << resource;
    }
    // ActionUtils.CanPlayerEmbark
    c.can_embark = false;
    for (int i : c.improvements)
        if (DATA.improvements[i].has(ImprovementAbility::Embark)) c.can_embark = true;
}

const TechCache& tech_cache(const Player& p) {
    uint32_t key = tech_key(p);
    if (!p.tc.valid || p.tc.key != key) refresh_tech_cache(p, key);
    return p.tc;
}

const std::vector<int>& unlocked_movements(const Player& p) { return tech_cache(p).movements; }

bool movement_unlocked(const Player& p, int terrain) {
    return terrain >= 0 && terrain < 32 && ((tech_cache(p).movement_set >> terrain) & 1u);
}

bool has_player_ability(const Player& p, int ability) { return (tech_cache(p).ability_mask >> ability) & 1u; }

int terrain_defence_bonus(const Player& p, int terrain) {
    if (terrain < 0 || terrain >= Terrain::kCount) return 1;
    return tech_cache(p).defence_bonus[terrain];
}

std::vector<int> unlocked_units(GameState& st, const Player& p, bool include_hidden) {
    PG_PROF("R::unlocked_units");
    std::vector<int> out;
    for (int i = 0; i < p.n_tech; ++i) {
        const TechData& td = DATA.techs[p.available_tech[i]];
        if (!td.valid) continue;
        for (int u0 : td.unit_unlocks) {
            int u = DATA.unit_override(u0, p.tribe);
            const UnitData& ud = DATA.units[u];
            if (!include_hidden && ud.hidden) continue;
            if (ud.has(UnitAbility::Unique)) {
                bool have = false;
                for (const auto& t : st.tiles) {
                    if (t.unit >= 0) {
                        const Unit& x = st.units[t.unit];
                        if (x.owner == p.id && x.type == u) {
                            have = true;
                            break;
                        }
                    }
                }
                if (have) continue;
            }
            out.push_back(u);
        }
    }
    return out;
}

const std::vector<int>& unlocked_improvements(const Player& p) { return tech_cache(p).improvements; }

bool improvement_unlocked(const Player& p, int imp) { return (tech_cache(p).improvement_set >> imp) & 1u; }

const std::vector<int>& unlockable_tech(const Player& p) { return tech_cache(p).unlockable; }

std::vector<int> unlocked_upgrades_for_unit(GameState& st, const Player& p, int base) {
    std::vector<int> out;
    // most unit types have no upgrade at all: answer those without listing the unlocked units
    static const std::vector<uint8_t> upgradable = [] {
        std::vector<uint8_t> v(UnitType::kCount, 0);
        for (int u = 0; u < UnitType::kCount; ++u)
            if (DATA.units[u].valid && DATA.units[u].upgrades_from >= 0 && DATA.units[u].upgrades_from < UnitType::kCount)
                v[DATA.units[u].upgrades_from] = 1;
        return v;
    }();
    if (base < 0 || base >= UnitType::kCount || !upgradable[base]) return out;
    for (int u : unlocked_units(st, p, true))
        if (DATA.units[u].upgrades_from == base) out.push_back(u);
    return out;
}

int tech_price(int tech, const Player& p) {
    int tier = DATA.techs[tech].cost;
    if (tier == 0) return 0;
    return tech_price_formula(tier, p.cities, has_player_ability(p, PlayerAbility::Literacy));
}

// =================================================================================================
// Diplomacy (spec 06 §1)
// =================================================================================================
static inline int rel_state(const Player& p, int other_id) { return p.rel(other_id).state; }

bool has_peace_with(const Player* p, int other_id) {
    return p != nullptr && other_id != 0 && rel_state(*p, other_id) == DiplomacyRelationState::Peace;
}

bool in_cooldown_with(const Player* p, int other_id) {
    return p != nullptr && other_id != 0 && rel_state(*p, other_id) == DiplomacyRelationState::CoolDown;
}

bool has_made_current_turn(const GameState& st, const Player& p) {
    return st.index_of_player(p.id) < st.current_player_index;
}

bool attacked_within_turn(const GameState& st, const Player& a, int b_id) {
    int last = a.rel(b_id).last_attack_turn;
    int d = st.current_turn - last;
    if (d < 1) return true;
    if (d == 1) return !has_made_current_turn(st, a);
    return false;
}

bool has_war_with(const GameState& st, const Player* p, const Player* o) {
    if (p == nullptr || o == nullptr) return false;
    return !has_peace_with(p, o->id) && (attacked_within_turn(st, *p, o->id) || attacked_within_turn(st, *o, p->id));
}

bool has_active_peace_treaty(const GameState&, const Unit& unit, const Player* player) {
    if (player == nullptr) return false;
    if (unit.owner == player->id || has_peace_with(player, unit.owner)) return true;
    return unit.owner != 0 && in_cooldown_with(player, unit.owner);
}

int embassy_level(const Player& host, int visitor_id) { return host.rel(visitor_id).embassy_level; }

bool has_active_embassy_with(const GameState& st, const Player& visitor, const Player& host) {
    return embassy_level(host, visitor.id) >= 1 && !has_war_with(st, &visitor, &host);
}

// 4 + 2 for each player in whose capital `p` already has an embassy (the reference engine's step.rs embassy_cost).
int embassy_cost(const GameState& st, const Player& p) {
    int n = 0;
    for (const auto& host : st.players)
        if (embassy_level(host, p.id) > 0) ++n;
    return 4 + 2 * n;
}

int income_from_embassy(const GameState& st, const Player* host, const Player* visitor) {
    if (host == nullptr || visitor == nullptr || host->id == visitor->id) return 0;
    if (!has_active_embassy_with(st, *visitor, *host)) return 0;
    int inc = DATA.embassy_income * embassy_level(*host, visitor->id);
    return inc << (has_peace_with(host, visitor->id) ? 1 : 0);
}

bool is_alive(const GameState& st, const Player& p) {
    if (p.id == NATURE_PLAYER_ID) return true;
    if (st.settings.rules.death_condition == DeathCondition::Units) return p.cities > 0 && count_units(st, p.id) > 0;
    return p.cities > 0;
}

int count_units(const GameState& st, int pid) {
    int n = 0;
    for (const auto& t : st.tiles)
        if (t.unit >= 0 && st.units[t.unit].owner == pid) ++n;
    return n;
}

bool owns_their_capital(const GameState& st, const Player& p) {
    const Tile* t = st.tile(p.start_tile);
    return t != nullptr && t->owner == p.id && t->is_city();
}

XY current_capital(const GameState& st, const Player& p) {
    if (owns_their_capital(st, p)) return p.start_tile;
    for (const auto& t : st.tiles)
        if (t.owner == p.id && t.is_city()) return t.xy();
    return NULL_XY;
}

// =================================================================================================
// Visibility (spec 03 §6, spec 04 §5)
// =================================================================================================
bool is_invisible(const GameState& st, const Unit& unit, int viewer_id) {
    if (!unit.has_effect(UnitEffect::Invisible) || unit.owner == viewer_id) return false;
    const Player* viewer = st.player(viewer_id);
    return !has_peace_with(viewer, unit.owner);
}

Unit* visible_unit(GameState& st, const Tile& tile, int viewer_id, bool include_hidden) {
    if (tile.unit < 0) return nullptr;
    Unit* u = &st.units[tile.unit];
    if (include_hidden) return u;
    if (!tile.get_explored(viewer_id)) return nullptr;
    if (is_invisible(st, *u, viewer_id)) return nullptr;
    return u;
}

// =================================================================================================
// Unit stats (spec 03 §1, spec 04 §1-§2)
// =================================================================================================
int get_attack(const GameState&, const Unit& unit) {
    int a = unit.data().attack * 10;
    return unit.has_effect(UnitEffect::Boosted) ? a + 50 : a;
}

int get_defence_bonus(const GameState& st, const Unit& unit) {
    const Tile* tile = st.tile(unit.coordinates);
    int bonus = 10;
    if (tile != nullptr) {
        if (unit.owner != 0) {
            const Player* p = st.player(unit.owner);
            if (p != nullptr && terrain_defence_bonus(*p, tile->terrain) > 1) bonus = 15;
        }
        if (tile->is_city() && tile->owner == unit.owner && unit.has(UnitAbility::Fortify))
            bonus = tile->imp.has_reward(CityReward::CityWall) ? 40 : 15;
    }
    if (st.version >= 115 && unit.has_effect(UnitEffect::Poisoned)) bonus >>= 1;
    return bonus;
}

int get_defence(const GameState& st, const Unit& unit) { return unit.data().defence * get_defence_bonus(st, unit); }

int max_health(const GameState& st, const Unit& unit) {
    const Unit* u = &unit;
    if (unit.passenger >= 0 && !unit.has(UnitAbility::Protect)) u = &st.units[unit.passenger];
    return u->data().health + u->promotion_level * 50;
}

int get_movement(const GameState& st, const Unit& unit) {
    int m = unit.data().movement;
    if (unit.has_effect(UnitEffect::Boosted)) m += 1;
    if (unit.has_effect(UnitEffect::Swift) || unit.has_effect(UnitEffect::Bubble)) m += 1;
    if (st.version >= 115 && unit.has_effect(UnitEffect::Poisoned) && m > 0) m = std::max(1, m - 1);
    return m;
}

int full_cost(const GameState& st, const Unit& unit) {
    int c = unit.data().cost;
    if (unit.passenger >= 0) c += st.units[unit.passenger].data().cost;
    return c;
}

int unit_score(const GameState& st, const Unit& unit) { return full_cost(st, unit) * 5; }

int unit_age(const GameState& st, const Unit& unit) { return st.current_turn - unit.created_turn; }

std::vector<int> allowed_terrain(const GameState& st, const Unit& unit) {
    std::vector<int> out;
    if (unit.has(UnitAbility::Fly)) {
        for (int t = 1; t < 9; ++t) out.push_back(t);
        return out;
    }
    // the reference engine's movement.rs profile_with: the owner's unlocked movements when the unit's data names no
    // movementTerrain (boats and amphibious units included), its own list with Navigate, or its own list limited
    // to the unlocked ones; a swimmer adds Water.
    const Player* p = st.player(unit.owner);
    const auto& own = unit.data().movement_terrain;
    if (own.empty()) {
        if (p != nullptr)
            for (int t : tech_cache(*p).movements)
                if (!contains(out, t)) out.push_back(t);
    } else {
        bool navigate = unit.has(UnitAbility::Navigate);
        for (int t : own)
            if (navigate || (p != nullptr && movement_unlocked(*p, t))) out.push_back(t);
    }
    if (unit.has(UnitAbility::Swim) && !contains(out, Terrain::Water)) out.push_back(Terrain::Water);
    return out;
}

int promotion_limit(const GameState&, const Player* player) {
    return (player != nullptr && has_player_ability(*player, PlayerAbility::Discipline)) ? 2 : 3;
}

// =================================================================================================
// Combat (spec 03 §2)
// =================================================================================================
bool can_defender_retaliate(GameState& st, const Unit& attacker, const Unit& defender, int attack_damage) {
    if (attack_damage >= defender.health) return false;
    if (defender.has(UnitAbility::Stiff)) return false;
    if (attacker.has(UnitAbility::Convert) || attacker.has(UnitAbility::Surprise)) return false;
    if (defender.has_effect(UnitEffect::Frozen)) return false;
    if (attacker.has(UnitAbility::Freeze)) return false;
    std::vector<XY> opts =
        attack_options_at(st, defender.owner, defender.coordinates, defender.data().range, false, &defender, true);
    return contains_xy(opts, attacker.coordinates);
}

BattleResults battle_results(GameState& st, const Unit& attacker, const Unit& defender, bool account_for_peace,
                             bool /*simple_data*/, bool need_move) {
    BattleResults res;
    if (account_for_peace && has_active_peace_treaty(st, defender, st.player(attacker.owner))) return res;
    int64_t atk = get_attack(st, attacker);
    if (attacker.has(UnitAbility::Tentacles)) atk = int64_t(attacker.data().defence) * 10;
    int64_t atk_max = max_health(st, attacker), def_max = max_health(st, defender);
    int64_t deff = get_defence(st, defender);
    int64_t def_bonus = get_defence_bonus(st, defender);
    if (atk_max <= 0 || def_max <= 0) return res;
    int64_t attack_force = cdiv(atk * attacker.health * 100, atk_max);
    int64_t defense_force = cdiv(deff * defender.health * 100, def_max);
    int64_t total = attack_force + defense_force;
    if (total <= 0) return res;
    res.attack_damage = static_cast<int>(battle_round(cdiv(atk * attack_force * 450, total * 1000)));
    bool killed = res.attack_damage >= defender.health;
    if (killed) {
        res.retaliation_damage = 0;
        if (attacker.data().range == 1 && need_move) {
            PathSettings s = settings_for_unit(st, attacker);
            s.allow_occupied = true;
            if (get_path(st, attacker.coordinates, defender.coordinates, get_movement(st, attacker), s, nullptr))
                res.move_to_defeated_tile = true;
        }
    } else if (can_defender_retaliate(st, attacker, defender, res.attack_damage) && def_bonus > 0) {
        res.retaliation_damage =
            static_cast<int>(battle_round(cdiv(defense_force * deff * 4500, total * 1000 * def_bonus)));
    } else {
        res.retaliation_damage = -1;
    }
    res.reset_pacifist = res.attack_damage >= 1 && !defender.has_effect(UnitEffect::Invisible);
    return res;
}

int visible_resource(const GameState& st, int pid, const Tile& tile) {
    if ((pid != NATURE_PLAYER_ID && !tile.get_explored(pid)) || tile.has_imp) return 0;
    const int r = tile.resource;
    const Player* p = st.player(pid);
    if (r == 0 || p == nullptr || !is_resource_visible(st, *p, r)) return 0;
    return r;
}

bool is_resource_visible(const GameState&, const Player& player, int resource) {
    if (resource <= 0 || resource >= 32) return false;
    return (tech_cache(player).resource_visible >> resource) & 1u;
}

int get_resource(const GameState& st, const Tile& tile, int pid) {
    if (!tile.get_explored(pid) || tile.resource == 0 || tile.has_imp) return 0;
    const Player* p = st.player(pid);
    if (p == nullptr || !is_resource_visible(st, *p, tile.resource)) return 0;
    return tile.resource;
}

bool is_connected(const Tile& tile) {
    if (!tile.has_imp || tile.imp.type != ImprovementType::City) return false;
    return tile.owner != 0 && (tile.imp.connected_to_capital_of == tile.owner || tile.capital_of == tile.owner);
}

bool can_be_accessed_by_player(const GameState&, const Tile& tile, const Player& player) {
    if (movement_unlocked(player, tile.terrain)) return true;
    return tile.has_imp && tile.imp.data().has(ImprovementAbility::Bridge);
}

bool is_being_captured(const GameState& st, const Tile& tile) {
    return tile.is_city() && tile.unit >= 0 && st.units[tile.unit].owner != tile.owner && tile.owner != 0;
}

bool is_floodable(const Tile& tile) {
    return (tile.terrain == Terrain::Field || tile.terrain == Terrain::Forest) && !tile.has_effect(TileEffect::Flooded);
}

std::vector<XY> attack_options_at(GameState& st, int player_id, XY pos, int rng, bool include_hidden_tiles,
                                  const Unit* unit, bool ignore_diplomacy) {
    std::vector<XY> out;
    const Player* player = st.player(player_id);
    bool infiltrate = unit != nullptr && unit->has(UnitAbility::Infiltrate);
    bool drench = unit != nullptr && unit->has(UnitAbility::Drench);
    TileList area = st.area(pos, rng, true, false);
    for (int ti : area) {
        const Tile& t = st.tiles[ti];
        if (!t.get_explored(player_id) && !include_hidden_tiles) continue;
        // the reference engine's attack.rs options_at: an infiltrator targets other players' cities, not at peace, not
        // captured or robbed, and not in cool-down unless diplomacy is ignored
        if (infiltrate) {
            if (t.is_city() && t.owner != player_id && t.owner != 0 && !has_peace_with(player, t.owner) &&
                !is_being_captured(st, t) && !t.imp.has_effect(ImprovementEffect::robbed) &&
                (ignore_diplomacy || !in_cooldown_with(player, t.owner)))
                out.push_back(t.xy());
            continue;
        }
        // Drench adds a floodable tile; any other tile still offers its enemy unit
        if (drench && is_floodable(t)) {
            out.push_back(t.xy());
            continue;
        }
        Unit* target = visible_unit(st, t, player_id);
        if (target == nullptr || target->owner == player_id) continue;
        if (!ignore_diplomacy && has_active_peace_treaty(st, *target, player)) continue;
        out.push_back(t.xy());
    }
    return out;
}

std::vector<XY> attack_options(GameState& st, const Unit& unit, bool ignore_diplomacy, int rng) {
    if (unit.has_leader()) return {};
    if (unit.data().attack * 10 == 0 && !unit.has(UnitAbility::Convert) && !unit.has(UnitAbility::Infiltrate)) return {};
    return attack_options_at(st, unit.owner, unit.coordinates, rng < 0 ? unit.data().range : rng, false, &unit,
                             ignore_diplomacy);
}

// =================================================================================================
// Movement & pathfinding (spec 04 §3, spec 10 §4)
// =================================================================================================
PathSettings settings_for_unit(const GameState& st, const Unit& unit) {
    PathSettings s;
    s.unit = &unit;
    s.player = st.player(unit.owner);
    s.allowed_terrain = allowed_terrain(st, unit);
    s.port_required_for_water = !unit.has(UnitAbility::Swim) && !unit.has(UnitAbility::Fly);
    return s;
}

PathSettings settings_for_router(const GameState&, const Player* player, const std::vector<int>& allowed) {
    PathSettings s;
    s.unit = nullptr;
    s.player = player;
    s.allowed_terrain = allowed;
    s.port_required_for_water = true;
    s.allow_occupied = true;
    s.allow_enemy_tiles = false;
    s.allow_allies_tiles = true;
    s.follow_transport_paths = true;
    s.allow_old_routes = true;
    return s;
}

bool can_player_embark(const Player& player) { return tech_cache(player).can_embark; }

bool has_embark_improvement(const Tile& tile) {
    return tile.has_imp && tile.imp.data().has(ImprovementAbility::Embark);
}

int will_unit_embark(const GameState& st, const Unit& unit, const Tile& target) {
    const Player* player = st.player(unit.owner);
    const UnitData& d = unit.data();
    if (!d.is_aquatic() && !unit.has(UnitAbility::Fly) && !unit.has_follower() && !unit.has_leader()) {
        // the reference engine's step.rs move_action: a land unit embarks on a wet or water tile with an embark improvement on
        // its own or a peaceful player's tile; a carrier lands on a city or dry land (Field, Mountain, Forest, Ice)
        if ((target.is_water() || target.is_wet()) && has_embark_improvement(target) && player != nullptr &&
            can_player_embark(*player) &&
            (target.owner == unit.owner || (target.owner != 0 && has_peace_with(player, target.owner))))
            return 1;
    }
    if (d.is_vehicle() && (target.is_city() || (target.is_dry_land_terrain() && !target.is_wet()))) return 2;
    return 0;
}

static inline bool road_connectable(const Tile& t) {
    return t.has_road || t.is_city() || t.has_improvement(ImprovementType::Bridge);
}

bool has_road_to(const GameState& st, const Tile& to_tile, const Tile& from_tile, int owner_id) {
    if (!(road_connectable(to_tile) && road_connectable(from_tile))) return false;
    const Player* p = st.player(owner_id);
    for (const Tile* t : {&to_tile, &from_tile}) {
        if (t->owner != 0 && t->owner != owner_id && !has_peace_with(p, t->owner)) return false;
    }
    return true;
}

int movement_cost(GameState& st, const Tile& to_tile, const Tile& from_tile, const PathSettings& s) {
    const Unit* u = s.unit;
    if (u != nullptr && will_unit_embark(st, *u, to_tile) != 0) return COST_BLOCK;
    if (u == nullptr) {
        if (s.follow_transport_paths && (to_tile.has_road || to_tile.has_improvement(ImprovementType::Bridge) ||
                                         to_tile.is_city() || to_tile.has_route))
            return 5;
        return 10;
    }
    if (!s.allow_occupied && !u->has(UnitAbility::Sneak) && !u->has(UnitAbility::Hide) &&
        !u->has_effect(UnitEffect::Invisible)) {
        const Player* mover = st.player(u->owner);
        int cx = to_tile.x, cy = to_tile.y;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx == 0 && dy == 0) continue;
                const Tile* n = st.tile(cx + dx, cy + dy);
                if (n == nullptr || n->unit < 0) continue;
                const Unit& e = st.units[n->unit];
                if (e.owner != u->owner && !has_peace_with(mover, e.owner) && !e.has_effect(UnitEffect::Invisible) &&
                    !e.has_leader())
                    return COST_BLOCK;
            }
        }
    }
    if (u->has(UnitAbility::Fly)) return 10;
    if (u->has(UnitAbility::Skate)) return to_tile.terrain == Terrain::Ice ? 10 : COST_BLOCK;
    if (to_tile.terrain == Terrain::Ice && s.player != nullptr && has_player_ability(*s.player, PlayerAbility::Glide))
        return 9;
    if (to_tile.terrain != Terrain::Water && to_tile.terrain != Terrain::Ocean &&
        !to_tile.has_effect(TileEffect::Flooded) && u->has(UnitAbility::Swim))
        return COST_BLOCK;
    if (to_tile.terrain != Terrain::Mountain && u->has(UnitAbility::Creep)) return 10;
    if (!(u->has(UnitAbility::Skate) || u->has(UnitAbility::Creep) || u->has(UnitAbility::Swim)) &&
        to_tile.terrain != Terrain::Ice && has_road_to(st, to_tile, from_tile, u->owner))
        return 5;
    if (to_tile.has_imp && to_tile.imp.data().has(ImprovementAbility::Slow)) return COST_BLOCK;
    if (to_tile.terrain == Terrain::Mountain || to_tile.terrain == Terrain::Forest) return COST_BLOCK;
    if ((to_tile.has_effect(TileEffect::Flooded) && u->data().is_water_bound()) ||
        (to_tile.has_effect(TileEffect::Algae) && u->data().is_land_bound()))
        return COST_BLOCK;
    return 10;
}

bool is_tile_accessible(GameState& st, const Tile& tile, const Tile* origin, const PathSettings& s) {
    int me = s.player != nullptr ? s.player->id : 0;
    if (!((s.allow_allies_tiles && has_peace_with(s.player, tile.owner)) || s.allow_enemy_tiles)) {
        if (tile.owner != 0 && tile.owner != me) return false;
    }
    if (!tile.get_explored(me)) return false;
    Unit* vu = visible_unit(st, tile, me);
    if (vu != nullptr && !s.allow_occupied) {
        if (vu->owner != me && !has_peace_with(s.player, vu->owner)) {
            if (s.unit == nullptr || !s.unit->has(UnitAbility::Hide)) return false;
        }
    }
    if (s.unit != nullptr && s.unit->has(UnitAbility::Fly)) return true;
    if (tile.has_imp && tile.imp.data().has(ImprovementAbility::Bridge)) {
        if (tile.imp.type != ImprovementType::Bridge || contains(s.allowed_terrain, int(tile.terrain)) ||
            origin == nullptr)
            return true;
        // the reference engine's movement.rs / routes.rs accessible: the bridge's axes come from its anchors (the neighbours
        // that are not Water or Ocean) when it is crossed; land north and south refuses a step from the west or
        // east, else land west and east refuses one from the north or south. Diagonal steps pass.
        auto anchor = [&](int dx, int dy) {
            const Tile* n = st.tile(tile.x + dx, tile.y + dy);
            return n != nullptr && n->terrain != Terrain::Water && n->terrain != Terrain::Ocean;
        };
        bool north_south = anchor(0, -1) && anchor(0, 1);
        bool west_east = !north_south && anchor(-1, 0) && anchor(1, 0);
        int dx = origin->x - tile.x, dy = origin->y - tile.y;
        return !((north_south && dy == 0 && dx != 0) || (west_east && dx == 0 && dy != 0));
    }
    // the reference engine's movement.rs accessible: a wet tile (Flooded or Algae, forest included) takes a Wetland mover
    const bool wet = contains(s.allowed_terrain, Terrain::Wetland) && tile.is_wet();
    if (!tile.is_water()) return tile.is_city() || contains(s.allowed_terrain, tile.terrain) || wet;
    if (wet) return true;
    if (s.port_required_for_water) {
        // the reference engine: a unit needs a port for every step onto water (movement.rs accessible), the router only for
        // a step from dry land (routes.rs accessible); the port's tile is the mover's or a peaceful player's
        bool needs_port;
        if (s.unit != nullptr) {
            needs_port = true;
        } else {
            needs_port = origin == nullptr ||
                         ((origin->terrain == Terrain::Field || origin->terrain == Terrain::Mountain ||
                           origin->terrain == Terrain::Forest || origin->terrain == Terrain::Ice) &&
                          !origin->is_wet());
        }
        if (needs_port) {
            const Unit* u = s.unit;
            if (!has_embark_improvement(tile)) return false;
            if (tile.owner != me && !has_peace_with(s.player, tile.owner)) return false;
            if (s.player == nullptr || !can_player_embark(*s.player)) return false;
            if (u != nullptr && (u->has_follower() || u->has_leader())) return false;
        }
    }
    return tile.is_city() || contains(s.allowed_terrain, tile.terrain) || wet;
}

bool is_allowed_to_finish(GameState& st, const Tile& tile, const PathSettings& s) {
    int me = s.player != nullptr ? s.player->id : 0;
    if (!s.allow_occupied && visible_unit(st, tile, me) != nullptr) return false;
    if (tile.is_city() && tile.owner != 0 && tile.owner != me) {
        if (s.unit != nullptr && s.unit->has(UnitAbility::Infiltrate)) return false;
        if (has_peace_with(s.player, tile.owner) || in_cooldown_with(s.player, tile.owner)) return false;
    }
    return true;
}

// Reused per-thread buffers for the searches below: `cost` entries are valid only where stamp == gen, which
// reads as Python's dict.get(key, 0) without clearing the arrays on every call.
namespace {
struct SearchScratch {
    std::vector<int> cost, came;
    std::vector<uint32_t> stamp;
    std::vector<uint8_t> seen;
    std::vector<int> queue;
    uint32_t gen = 0;
    void begin(size_t n) {
        if (cost.size() < n) {
            cost.assign(n, 0);
            came.assign(n, -1);
            stamp.assign(n, 0);
            seen.assign(n, 0);
        }
        if (++gen == 0) {
            std::fill(stamp.begin(), stamp.end(), 0u);
            gen = 1;
        }
    }
    int get(int i) const { return stamp[i] == gen ? cost[i] : 0; }
    void set(int i, int c) {
        stamp[i] = gen;
        cost[i] = c;
    }
    bool is_seen(int i) const { return stamp[i] == gen && seen[i]; }
};
thread_local SearchScratch g_scratch;
}  // namespace

std::vector<XY> move_options(GameState& st, const Unit& unit, int max_cost, int* pops_out) {
    PG_PROF("R::move_options");
    std::vector<XY> out;
    if (unit.has_leader()) return out;
    if (max_cost < 0) max_cost = get_movement(st, unit);
    if (unit.has_follower()) {
        const Unit* f = st.find_unit(unit.follower);
        if (f != nullptr) max_cost = std::min(max_cost, get_movement(st, *f));
    }
    PathSettings s = settings_for_unit(st, unit);
    int start = st.tile_index(unit.coordinates);
    SearchScratch& S = g_scratch;
    S.begin(st.tiles.size());
    // cost and seen share the stamp: a tile is "seen" only once it has been stamped in this call
    S.set(start, 0);
    S.seen[start] = 1;
    std::vector<int>& queue = S.queue;
    queue.clear();
    queue.push_back(start);
    size_t head = 0;
    int pops = 0;
    int limit = max_cost * 10;
    while (head < queue.size() && pops < 1000) {
        int frm = queue[head++];
        ++pops;
        const Tile& ft = st.tiles[frm];
        int fx = ft.x, fy = ft.y;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx == 0 && dy == 0) continue;
                int x = fx + dx, y = fy + dy;
                if (x < 0 || x >= st.width || y < 0 || y >= st.height) continue;
                int ni = y * st.width + x;
                const Tile& n = st.tiles[ni];
                if (!is_tile_accessible(st, n, &ft, s)) continue;
                int c = S.get(frm) + movement_cost(st, n, ft, s);
                int old = S.get(ni);
                if (old < 1 || c < old) {
                    bool was_seen = S.is_seen(ni);
                    S.set(ni, c);
                    if (!was_seen) {
                        S.seen[ni] = 1;
                        if (is_allowed_to_finish(st, n, s)) out.push_back(n.xy());
                    }
                    if (c < limit) queue.push_back(ni);
                }
            }
        }
    }
    if (pops_out != nullptr) *pops_out = pops;
    return out;
}

namespace {
struct HeapEntry {
    double priority;
    int64_t counter;
    int tile;
};
struct HeapCmp {
    bool operator()(const HeapEntry& a, const HeapEntry& b) const {
        if (a.priority != b.priority) return a.priority > b.priority;
        return a.counter > b.counter;
    }
};
}  // namespace

bool get_path(GameState& st, XY start, XY dest, int max_moves, const PathSettings& s, std::vector<XY>* out) {
    PG_PROF("R::get_path");
    if (start == dest) {
        if (out) *out = {start};
        return true;
    }
    const Tile* dt = st.tile(dest);
    if (dt == nullptr) return false;
    if (!is_allowed_to_finish(st, *dt, s)) return false;
    int limit = max_moves * 10;
    SearchScratch& S = g_scratch;
    S.begin(st.tiles.size());
    int64_t counter = 0;
    thread_local std::vector<HeapEntry> heap;   // binary heap ordered like heapq on (priority, counter)
    heap.clear();
    HeapCmp cmp;
    int start_i = st.tile_index(start);
    int dest_i = st.tile_index(dest);
    heap.push_back({double(std::abs(start.x - dest.x) + std::abs(start.y - dest.y)), counter, start_i});
    int pops = 0;
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), cmp);
        int cur = heap.back().tile;
        heap.pop_back();
        if (cur == dest_i) {
            if (out) {
                std::vector<int> rev{dest_i};
                while (rev.back() != start_i) rev.push_back(S.came[rev.back()]);
                out->clear();
                for (auto it = rev.rbegin(); it != rev.rend(); ++it) out->push_back(st.tiles[*it].xy());
            }
            return true;
        }
        ++pops;
        if (pops >= 1000) return false;
        int cur_cost = S.get(cur);
        if (cur_cost >= limit) continue;
        const Tile& ct = st.tiles[cur];
        int cx = ct.x, cy = ct.y;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx == 0 && dy == 0) continue;
                int x = cx + dx, y = cy + dy;
                if (x < 0 || x >= st.width || y < 0 || y >= st.height) continue;
                int ni = y * st.width + x;
                const Tile& n = st.tiles[ni];
                if (!is_tile_accessible(st, n, &ct, s)) continue;
                int c = cur_cost + movement_cost(st, n, ct, s);
                int old = S.get(ni);
                if (old < 1 || c < old) {
                    S.set(ni, c);
                    S.came[ni] = cur;
                    ++counter;
                    double ddx = double(n.x - dest.x), ddy = double(n.y - dest.y);
                    double d = std::sqrt(ddx * ddx + ddy * ddy);
                    heap.push_back({d + double(c), counter, ni});
                    std::push_heap(heap.begin(), heap.end(), cmp);
                }
            }
        }
    }
    return false;
}

bool get_path(GameState& st, XY start, XY dest, int max_moves, const Unit& unit, std::vector<XY>* out) {
    PathSettings s = settings_for_unit(st, unit);
    return get_path(st, start, dest, max_moves, s, out);
}

// =================================================================================================
// Economy: work, improvement levels, scores (spec 05 §3, §6)
// =================================================================================================
// 0 on a tile no player owns; a starving city's score is clamped at 0 (the reference engine's economy.rs improvement_score).
int improvement_score(const GameState& st, const Tile& tile) {
    if (!tile.has_imp || tile.owner == 0 || tile.owner == NATURE_PLAYER_ID) return 0;
    const Improvement& imp = tile.imp;
    const ImprovementData& data = imp.data();
    int s;
    if (imp.type == ImprovementType::City) {
        s = CITY_LEVEL_SCORE * imp.level + CITY_LEVEL_SCORE + imp.xp * CITY_XP_SCORE + imp.base_score;
        if (st.version >= 115 && imp.xp < 0) s = std::max(0, s + imp.xp * CITY_STARVATION_PENALTY);
    } else {
        s = imp.base_score;
    }
    if (data.has(ImprovementAbility::Patina)) s += std::max(0, imp.level) * data.growth_score_sum;
    return s;
}

int level_up_score(const Improvement& imp) { return CITY_LEVEL_SCORE - imp.level * CITY_XP_SCORE; }

int population_at_level(const ImprovementData& data, int level) {
    int p = data.population_reward;
    if (data.max_level >= 1) p += level * data.growth_population;
    return p;
}

int max_level(const GameState&, const ImprovementData& data, const Player* player) {
    int m = data.max_level;
    if (data.type == ImprovementType::Fungi && player != nullptr && has_player_ability(*player, PlayerAbility::Microbes))
        m += 1;
    return m;
}

int adjacency_bonus(const GameState& st, const Tile& tile, const ImprovementData& data) {
    int total = 0;
    std::vector<std::pair<int, int>> seen;   // (kind, value): kind 0 = improvement, 1 = resource
    bool picky = data.has(ImprovementAbility::Picky);
    bool simple = data.has(ImprovementAbility::Simple);
    int cx = tile.x, cy = tile.y;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const Tile* n = st.tile(cx + dx, cy + dy);
            if (n == nullptr || n->owner != tile.owner) continue;
            for (const auto& req : data.adjacency_improvements) {
                int kind = -1, value = 0, weight = 0;
                if (req.improvement && n->has_imp && n->imp.type == req.improvement) {
                    kind = 0;
                    value = req.improvement;
                    weight = std::max(1, n->imp.level);
                } else if (req.resource && !n->has_imp && n->resource == req.resource) {
                    kind = 1;
                    value = req.resource;
                    weight = 1;
                }
                if (kind < 0) continue;
                if (picky) {
                    std::pair<int, int> key{kind, value};
                    if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
                        seen.push_back(key);
                        total += 1;
                    }
                } else if (simple) {
                    total += 1;
                } else {
                    total += weight;
                }
            }
        }
    }
    return total;
}

// the reference engine's polaris.rs ice_bank_level: the tiles that are ice, or land (not water) of the Polaris climate.
int count_ice_tiles(const GameState& st) {
    int n = 0;
    for (const auto& t : st.tiles)
        if (t.terrain == Terrain::Ice ||
            (t.terrain != Terrain::Water && t.terrain != Terrain::Ocean && t.climate == TribeType::Polaris))
            ++n;
    return n;
}

// As the reference engine's economy.rs level_for: a Lighthouse's level is its explorers + 1, a patina improvement's its
// age / growth rate, an adjacency improvement's its adjacency bonus; then capped by maxLevel (+1 for a Fungi whose
// owner has Microbes) when maxLevel > 0.
int calculate_improvement_level(const GameState& st, const Tile& tile) {
    const Improvement& imp = tile.imp;
    const ImprovementData& data = imp.data();
    if (imp.type == ImprovementType::IceBank) return std::min(count_ice_tiles(st) / 20, data.max_level);
    int64_t level = imp.type == ImprovementType::LightHouse ? tile.explorer_count() + 1 : imp.level;
    if (data.has(ImprovementAbility::Patina)) {
        level = data.growth_rate > 0 ? floordiv(st.current_turn - imp.founded, data.growth_rate) : 0;
    } else if (!data.adjacency_improvements.empty()) {
        level = adjacency_bonus(st, tile, data);
    }
    if (data.max_level > 0) level = std::min<int64_t>(level, max_level(st, data, st.player(tile.owner)));
    return static_cast<int>(level);
}

bool is_improvement_doubled(const GameState& st, const Tile& tile, const ImprovementData& data) {
    if (!data.has(ImprovementAbility::Doubled)) return false;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const Tile* n = st.tile(tile.x + dx, tile.y + dy);
            if (n != nullptr && n->has_improvement(ImprovementType::Port) && n->owner == tile.owner) return true;
        }
    }
    return false;
}

int calculate_work(const GameState& st, const Tile& tile, int level) {
    if (!tile.has_imp) return 0;
    const Improvement& imp = tile.imp;
    if (imp.type == ImprovementType::City) {
        if (tile.owner != 0 && tile.unit >= 0 && st.units[tile.unit].owner != tile.owner) return 0;
        if (imp.has_effect(ImprovementEffect::robbed)) return 0;
        int work = level + imp.production - 1;
        const Player* owner = st.player(tile.owner);
        if (owner != nullptr && tile.xy() == owner->start_tile) {
            work += owner->handicap;
            for (const auto& p : st.players) work += income_from_embassy(st, owner, &p);
        }
        work += std::min(0, imp.xp);
        return std::max(0, work);
    }
    const ImprovementData& data = imp.data();
    if (data.work < 1) return 0;
    int val = std::max(0, data.work * level);
    if (is_improvement_doubled(st, tile, data)) val *= 2;
    return val;
}

int calculate_work_foreign(const GameState& st, const Tile& tile, const Player& player) {
    if (tile.owner == player.id) return calculate_work(st, tile, tile.has_imp ? tile.imp.level : 0);
    // the reference engine's turns.rs player_work: any unit there of someone but the capital's owner (Nature aside) stops it
    if (tile.owner != 0 && tile.capital_of == tile.owner &&
        !(tile.unit >= 0 && st.units[tile.unit].owner != NATURE_PLAYER_ID && st.units[tile.unit].owner != tile.owner))
        return income_from_embassy(st, st.player(tile.owner), &player);
    return 0;
}

// TileDataExtensions.CalculateRawProduction as the reference engine's infiltrate.rs raw_production has it: a city's level
// plus production, less 1 unless it is its owner's capital (start tile); an improvement with work and adjacency
// improvements yields work x level.
int raw_production(const GameState& st, const Tile& tile) {
    if (!tile.has_imp) return 0;
    int result = 0;
    if (tile.is_city() && tile.owner != 0) {
        const Player* p = st.player(tile.owner);
        if (p == nullptr) return 0;
        result = tile.imp.level + tile.imp.production - (p->start_tile != tile.xy() ? 1 : 0);
    }
    const ImprovementData& d = tile.imp.data();
    if (d.work > 0 && !d.adjacency_improvements.empty()) result = std::max(0, d.work * tile.imp.level);
    return result;
}

int income_for(const GameState& st, const Player& player) {
    int total = 0;
    for (const auto& t : st.tiles) {
        if (!t.has_imp) continue;
        if (t.owner == player.id)
            total += calculate_work(st, t, calculate_improvement_level(st, t));
        else
            total += calculate_work_foreign(st, t, player);
    }
    return total;
}

std::pair<int, int> city_rewards_for_level(int level) {
    static const int table[8] = {CityReward::Workshop, CityReward::Explorer, CityReward::CityWall,
                                 CityReward::Resources, CityReward::PopulationGrowth, CityReward::BorderGrowth,
                                 CityReward::Park, CityReward::SuperUnit};
    int k = std::min(std::max(level - 1, 0), 3);
    return {table[2 * k], table[2 * k + 1]};
}

int city_unit_count(const GameState& st, XY city) {
    if (city.null()) return 0;
    int n = 0;
    for (const auto& t : st.tiles)
        if (t.unit >= 0 && st.units[t.unit].home == city) ++n;
    return n;
}

bool can_city_support_unit(const GameState& st, XY coords) {
    const Tile* tile = st.tile(coords);
    const Tile* city = tile->ruling_city.null() ? nullptr : st.tile(tile->ruling_city);
    if (city == nullptr || !city->is_city()) return false;
    return city_unit_count(st, city->xy()) <= city->imp.level;
}

bool has_unit_terrain(const GameState& st, XY coords, const UnitData& unit_data) {
    if (unit_data.movement_terrain.empty()) return true;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const Tile* n = st.tile(coords.x + dx, coords.y + dy);
            if (n != nullptr && n->matches_terrain(unit_data.movement_terrain)) return true;
        }
    }
    return false;
}

// =================================================================================================
// Building (spec 05 §2.1)
// =================================================================================================
bool has_improvement_within_city_borders(const GameState& st, XY city, int imp_type) {
    if (city.null()) return false;
    // Tiles are only ever ruled by a city within its border radius (RuleArea / CaptureCity claim the area of
    // borderSize, which never shrinks), so scanning that area finds the same tiles as the Python full-map scan.
    const Tile* c = st.tile(city);
    if (c != nullptr && c->is_city()) {
        int r = c->imp.border_size;
        for (int dx = -r; dx <= r; ++dx) {
            for (int dy = -r; dy <= r; ++dy) {
                const Tile* t = st.tile(city.x + dx, city.y + dy);
                if (t != nullptr && t->ruling_city == city && t->has_improvement(imp_type)) return true;
            }
        }
        return false;
    }
    for (const auto& t : st.tiles)
        if (t.ruling_city == city && t.has_improvement(imp_type)) return true;
    return false;
}

int possible_bridge_direction(const GameState& st, const Tile& tile, const Player*) {
    if (tile.terrain != Terrain::Water) return GridDirection::NONE;
    auto land = [&](int x, int y) {
        const Tile* t = st.tile(x, y);
        return t != nullptr && t->is_land();
    };
    if (land(tile.x - 1, tile.y) && land(tile.x + 1, tile.y)) return GridDirection::E;
    if (land(tile.x, tile.y - 1) && land(tile.x, tile.y + 1)) return GridDirection::N;
    return GridDirection::NONE;
}

bool meets_requirement(const GameState&, const Tile& tile, const ImprovementData& data, const Player& player) {
    bool any_terrain = false, ok = false;
    for (const auto& r : data.terrain_requirements) {
        if (r.terrain == 0) continue;
        any_terrain = true;
        if (r.terrain == tile.terrain) {
            ok = true;
        } else if (r.terrain == Terrain::Wetland && tile.is_wetland()) {
            ok = true;
        } else if (r.terrain == Terrain::Mangrove && tile.has_effect(TileEffect::Flooded) &&
                   tile.terrain == Terrain::Forest) {
            ok = true;
        } else if (r.terrain == Terrain::Field && !tile.is_land() &&
                   has_player_ability(player, PlayerAbility::Pontoon) && data.type != ImprovementType::Road &&
                   data.type != ImprovementType::GrowForest && data.type != ImprovementType::Temple &&
                   data.type != ImprovementType::Canal) {
            ok = true;
        } else if (r.terrain == Terrain::Field && tile.terrain == Terrain::Forest &&
                   has_player_ability(player, PlayerAbility::Treehouse)) {
            ok = true;
        }
        if (ok) break;
    }
    if (any_terrain && !ok) return false;
    bool any_res = false, res_ok = false;
    for (const auto& r : data.terrain_requirements) {
        if (r.resource == 0) continue;
        any_res = true;
        if (tile.resource == r.resource) res_ok = true;
    }
    if (any_res && !res_ok) return false;
    return true;
}

// GameLogicData.MeetsAdjacencyRequirement as the reference engine's menu.rs adjacency has it: some neighbour (x outer,
// y inner) of the tile's own owner matches any requirement.
bool meets_adjacency_requirement(const GameState& st, const Tile& tile, const std::vector<Requirement>& reqs) {
    if (reqs.empty()) return true;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const Tile* n = st.tile(tile.x + dx, tile.y + dy);
            if (n == nullptr || n->owner != tile.owner) continue;
            for (const auto& r : reqs) {
                if (r.improvement && n->has_imp && n->imp.type == r.improvement) return true;
                if (r.terrain && n->terrain == r.terrain) return true;
                if (r.resource && n->resource == r.resource) return true;
            }
        }
    }
    return false;
}

bool can_build(GameState& st, const Tile& tile, const Player& player, const ImprovementData& data) {
    PG_PROF("R::can_build");
    if (data.hidden) return false;
    // every test below is independent and free of effects, so their order does not change the answer; the terrain
    // and resource requirement rules out most improvements on a tile at once
    if (!meets_requirement(st, tile, data, player)) return false;
    if (data.type == ImprovementType::Road) {
        if (tile.road_present() || (tile.owner != 0 && tile.owner != player.id)) return false;
    } else if (tile.owner != player.id) {
        if (!data.has(ImprovementAbility::Freelance)) return false;
        if (tile.owner != 0 && !data.has(ImprovementAbility::Manual)) return false;
    }
    if (data.type != ImprovementType::Road && tile.has_imp && !data.has(ImprovementAbility::Discrete)) return false;
    if (data.type == ImprovementType::Bridge) {
        if (possible_bridge_direction(st, tile, &player) == GridDirection::NONE || tile.has_effect(TileEffect::Flooded))
            return false;
    }
    Unit* unit = visible_unit(st, tile, player.id);
    if (unit == nullptr) {
        if (data.has(ImprovementAbility::Manual)) return false;
    } else if (unit->owner != player.id && !has_peace_with(&player, unit->owner)) {
        return false;
    }
    if (data.has(ImprovementAbility::Limited) && has_improvement_within_city_borders(st, tile.ruling_city, data.type))
        return false;
    if (data.has(ImprovementAbility::Unique) && ((player.built_unique >> data.type) & 1u)) return false;
    for (const auto& c : data.creates) {
        if (c.resource && tile.resource == c.resource) return false;
        if (c.effect && tile.has_effect(c.effect)) return false;
        if (c.terrain && c.terrain == tile.terrain && !c.resource) return false;
    }
    if (data.has(ImprovementAbility::Flood) && tile.has_effect(TileEffect::Flooded)) return false;
    if (data.has(ImprovementAbility::Fill)) {
        if (!(tile.has_effect(TileEffect::Flooded) || tile.has_effect(TileEffect::Algae))) return false;
        if (unit != nullptr && ((unit->has(UnitAbility::Water) && tile.has_effect(TileEffect::Flooded)) ||
                                (unit->has(UnitAbility::Land) && tile.has_effect(TileEffect::Algae))))
            return false;
    }
    return meets_adjacency_requirement(st, tile, data.adjacency_requirements);
}

bool can_destroy(GameState& st, const Tile& tile, const Player& player) {
    if (!tile.has_imp) return false;
    int t = tile.imp.type;
    if (t == ImprovementType::City || t == ImprovementType::Ruin || t == ImprovementType::LightHouse) return false;
    if (tile.owner != NATURE_PLAYER_ID && tile.owner != player.id) return false;
    if (tile.imp.data().has(ImprovementAbility::Bridge) && tile.unit >= 0) return false;
    Unit* u = visible_unit(st, tile, player.id);
    if (u != nullptr && u->owner != player.id && !has_peace_with(&player, u->owner)) return false;
    return true;
}

// =================================================================================================
// Unit capability predicates (spec 02 §3, spec 10 §1.1, §3)
// =================================================================================================
bool can_capture(const GameState& st, const Unit& unit, const Tile& tile, bool include_next_turn, bool only_on_tile) {
    if (unit.owner == NATURE_PLAYER_ID) return false;
    if (!include_next_turn && !(unit.can_move() && unit.can_attack())) return false;
    if (only_on_tile && tile.xy() != unit.coordinates) return false;
    if (unit.has_leader()) return false;
    const Player* p = st.player(unit.owner);
    if (tile.owner != 0 && (has_peace_with(p, tile.owner) || in_cooldown_with(p, tile.owner))) return false;
    return tile.has_imp && tile.owner != unit.owner && tile.is_city();
}

bool can_examine_ruins(const GameState& st, const Unit& unit, const Tile& tile) {
    bool on_tile = tile.unit >= 0 && &st.units[tile.unit] == &unit;
    return unit.can_move() && unit.can_attack() && on_tile && !unit.has_leader() && unit.owner != NATURE_PLAYER_ID &&
           tile.has_improvement(ImprovementType::Ruin);
}

bool can_recover(const GameState& st, const Unit& unit) {
    return !unit.has_leader() &&
           (unit.health < max_health(st, unit) || unit.has_effect(UnitEffect::Poisoned)) && unit.can_move() &&
           unit.can_attack();
}

std::vector<int> heal_options(const GameState& st, const Tile& tile, int owner_id, bool include_center) {
    std::vector<int> out;
    TileList area = st.area(tile.xy(), 1, true, include_center);
    for (int ti : area) {
        const Tile& t = st.tiles[ti];
        if (t.unit < 0) continue;
        const Unit& u = st.units[t.unit];
        if (u.owner == owner_id && (u.health < max_health(st, u) || u.has_effect(UnitEffect::Poisoned))) out.push_back(ti);
    }
    return out;
}

bool can_heal_others(const GameState& st, const Unit& unit) {
    return unit.has(UnitAbility::Heal) && unit.can_move() && unit.can_attack() &&
           !heal_options(st, *st.tile(unit.coordinates), unit.owner).empty();
}

bool can_be_promoted(const GameState& st, const Unit& unit) {
    const Unit& u = unit.passenger >= 0 ? st.units[unit.passenger] : unit;
    if (u.has(UnitAbility::Static) || u.data().hidden) return false;
    const Player* p = st.player(unit.owner);
    int limit = promotion_limit(st, p);
    return limit >= 1 && u.xp >= limit && u.promotion_level == 0;
}

bool can_disband(const GameState&, const Unit& unit, const Player& player) {
    return !unit.attacked && !unit.moved && has_player_ability(player, PlayerAbility::Disband) && !unit.has_leader();
}

bool can_unit_build(const Unit& unit) {
    return unit.can_attack() && !unit.moved && !unit.has_effect(UnitEffect::Frozen);
}

bool can_disembark(const GameState& st, const Unit& unit) {
    if (unit.passenger < 0) return false;
    const Tile* tile = st.tile(unit.coordinates);
    if (tile->is_wet()) return true;   // the reference engine's menu.rs: aquarion.rs wetland
    return tile->has_imp && tile->imp.data().has(ImprovementAbility::Bridge);
}

// the reference engine's polaris.rs freezable: not the player's, not at peace or in cool-down with it, not frozen.
bool is_freezable_unit(const GameState& st, const Unit& unit, const Player& player) {
    return !has_active_peace_treaty(st, unit, &player) && !unit.has_effect(UnitEffect::Frozen);
}

bool is_freezable(GameState& st, const Tile& tile, const Player& player, bool only_owned) {
    if (only_owned && tile.owner != player.id) return false;
    if (!tile.get_explored(player.id)) return false;
    if (tile.is_water() || tile.has_effect(TileEffect::Flooded)) return true;
    if (tile.climate != player.climate || tile.skin != player.skin) return true;
    Unit* u = visible_unit(st, tile, player.id);
    return u != nullptr && is_freezable_unit(st, *u, player);
}

bool can_freeze_area(GameState& st, const Unit& unit, int size) {
    if (unit.moved || unit.attacked || !unit.has(UnitAbility::FreezeArea)) return false;
    const Player* p = st.player(unit.owner);
    if (p == nullptr) return false;
    TileList area = st.area(unit.coordinates, size, true, false);
    for (int ti : area)
        if (is_freezable(st, st.tiles[ti], *p)) return true;
    return false;
}

bool has_breakable_ice(const GameState& st, const Tile& tile, int pid) {
    if (tile.terrain != Terrain::Ice) return false;
    if (tile.has_effect(TileEffect::Algae) || tile.has_improvement(ImprovementType::Bridge)) return true;
    if (tile.unit < 0) return true;
    const Unit& u = st.units[tile.unit];
    return u.has(UnitAbility::Swim) || u.has(UnitAbility::Fly) || is_invisible(st, u, pid);
}

bool can_break_ice(const GameState& st, const Unit& unit) {
    if (unit.has_leader() || (unit.moved && !unit.has(UnitAbility::Dash)) || unit.attacked ||
        unit.has(UnitAbility::AutoFreeze))
        return false;
    TileList area = st.area(unit.coordinates, 1, true, false);
    for (int ti : area)
        if (has_breakable_ice(st, st.tiles[ti], unit.owner)) return true;
    return false;
}

bool can_explode(const GameState& st, const Unit& unit) {
    if (!unit.has(UnitAbility::Explode)) return false;
    bool old_enough = unit_age(st, unit) != 0 || unit.leader != 0;
    return old_enough && !unit.has_effect(UnitEffect::Frozen);
}

std::vector<int> boost_options(const GameState& st, const Tile& tile, int pid) {
    std::vector<int> out;
    TileList area = st.area(tile.xy(), 1, true, false);
    for (int ti : area) {
        const Tile& t = st.tiles[ti];
        if (t.unit < 0) continue;
        const Unit& u = st.units[t.unit];
        if (u.owner == pid && !u.has_effect(UnitEffect::Boosted) && !u.has_effect(UnitEffect::Swift) &&
            !u.has_leader())
            out.push_back(ti);
    }
    return out;
}

int unit_heal_amount(const GameState& st, const Unit& unit, const Tile& tile) {
    const Player* p = st.player(unit.owner);
    int amount = (tile.owner == unit.owner || (p != nullptr && has_peace_with(p, tile.owner))) ? 40 : 20;
    return std::max(0, std::min(amount, max_health(st, unit) - unit.health));
}

// =================================================================================================
// Score & victory (spec 07)
// =================================================================================================
double difficulty_bonus_multiplier(const GameState& st) {
    static const float table[5] = {0.0f, 1.0f, 2.0f, 4.0f, -1.0f};
    if (st.settings.game_type == GameType::WeeklyChallenge) return 0.0;
    int opp = st.player_count() - 1;
    float m = table[st.settings.difficulty] / 5.0f;
    if (opp >= 2) {
        double s = 0.0;
        for (int k = 1; k < opp; ++k) s += double(0.2f / float(k));
        m = m + float(s);
    }
    return double(m);
}

int end_score(const GameState& st, const Player& p) {
    float m = float(difficulty_bonus_multiplier(st));
    float v = m * float(p.score);
    return p.score + static_cast<int>(round_half_even(double(v)));
}

int count_capitals(const GameState& st, const Player& p) {
    int n = 0;
    for (const auto& q : st.players) {
        if (q.id == NATURE_PLAYER_ID) continue;
        const Tile* t = st.tile(q.start_tile);
        if (t != nullptr && t->owner == p.id) ++n;
    }
    return n;
}

static inline int cmp_desc(int a, int b) { return a > b ? -1 : (a < b ? 1 : 0); }

std::vector<int> players_sorted_by_rank(const GameState& st) {
    PG_PROF("R::players_sorted_by_rank");
    int n = static_cast<int>(st.players.size());
    std::vector<int> players(n);
    for (int i = 0; i < n; ++i) players[i] = i;
    int mode = st.settings.game_mode;
    std::vector<int> caps(n);
    for (int i = 0; i < n; ++i) caps[i] = count_capitals(st, st.players[i]);
    if (mode == GameMode::Domination) {
        introsort(players, [&](int a, int b) {
            int c = cmp_desc(st.players[a].cities, st.players[b].cities);
            return c != 0 ? c : cmp_desc(st.players[a].score, st.players[b].score);
        }, n);
    } else if (mode == GameMode::Might) {
        introsort(players, [&](int a, int b) {
            int c = cmp_desc(caps[a], caps[b]);
            return c != 0 ? c : cmp_desc(st.players[a].score, st.players[b].score);
        }, n);
    } else {
        introsort(players, [&](int a, int b) { return cmp_desc(st.players[a].score, st.players[b].score); }, n);
    }
    int nature = -1;
    std::vector<int> alive, gone;
    for (int i : players) {
        const Player& p = st.players[i];
        if (p.id == NATURE_PLAYER_ID)
            nature = i;
        else if (p.wiped_at_command_index == -1)
            alive.push_back(i);
        else
            gone.push_back(i);
    }
    auto elim_index = [&](int i) {
        const Player& p = st.players[i];
        return p.resigned_at_command_index > -1 ? p.resigned_at_command_index : p.wiped_at_command_index;
    };
    introsort(gone, [&](int a, int b) { return (elim_index(b) > elim_index(a)) - (elim_index(b) < elim_index(a)); },
              static_cast<int>(gone.size()));
    std::vector<int> out = alive;
    out.insert(out.end(), gone.begin(), gone.end());
    if (nature >= 0) out.push_back(nature);
    return out;
}

int count_real_alive_players(const GameState& st) {
    int n = 0;
    for (const auto& p : st.players)
        if (p.id != NATURE_PLAYER_ID && !p.auto_play && is_alive(st, p)) ++n;
    return n;
}

int count_alive_players(const GameState& st) {
    int n = 0;
    for (const auto& p : st.players)
        if (p.id != NATURE_PLAYER_ID && is_alive(st, p)) ++n;
    return n;
}

bool try_get_winner(const GameState& st, int* winner_out) {
    std::vector<int> ranked = players_sorted_by_rank(st);
    if (ranked.empty()) return false;
    const Player& winner = st.players[ranked[0]];
    const GameRules& rules = st.settings.rules;
    int real = count_real_alive_players(st);
    auto win = [&]() {
        *winner_out = winner.id;
        return true;
    };
    if (real <= 1) {
        if (real == 0 || st.settings.game_type == GameType::Multiplayer ||
            st.settings.game_type == GameType::Competitive)
            return win();
    }
    if (rules.win_by_extermination && count_alive_players(st) == 1) return win();
    if (rules.turn_limit >= 1) {
        if (st.current_turn >= rules.turn_limit) return win();
        return false;
    }
    if (rules.win_by_capital && count_capitals(st, winner) == st.player_count()) return win();
    if (rules.score_limit >= 1 && winner.score >= rules.score_limit) return win();
    return false;
}

}  // namespace R
}  // namespace pg
