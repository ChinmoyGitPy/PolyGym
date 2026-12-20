// Game state (port of polygym/engine/state.py): GameState, PlayerState, TileData, UnitState, ImprovementState.
//
// Representation choices (all invisible to the rules):
// - Coordinates are XY{x, y}; XY{-1, -1} stands for None (WorldCoordinates.NULL).
// - Units live in GameState::units (a pool that only grows); a tile or a carrier refers to a unit by its pool
//   index. A unit's identity (Python `is`) is its pool index. Rules functions take `Unit&`, and a hypothetical
//   unit that is not in the pool (the bot's GetBuildUnitScore) works with them too.
// - Small Python lists whose order never matters are bitmasks (tile/unit/improvement effects, explorers);
//   lists whose order matters keep it in fixed arrays (available tech, tasks, known players, messages).
// - Every field is plain data, so copying a GameState is a deep copy.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gamedata.hpp"
#include "primitives.hpp"

namespace pg {

struct XY {
    int16_t x = -1, y = -1;
    XY() = default;
    XY(int x_, int y_) : x(static_cast<int16_t>(x_)), y(static_cast<int16_t>(y_)) {}
    bool null() const { return x == -1 && y == -1; }
    bool operator==(const XY& o) const { return x == o.x && y == o.y; }
    bool operator!=(const XY& o) const { return !(*this == o); }
};
inline const XY NULL_XY{};

constexpr int MAX_PLAYERS = 16;        // real players; ids 1..16
constexpr int PLAYER_SLOTS = 18;       // slot by player id: 0..16 real, 17 = Nature (255)

inline int player_slot(int pid) { return pid == NATURE_PLAYER_ID ? 17 : (pid >= 0 && pid <= 16 ? pid : -1); }
inline int slot_player(int slot) { return slot == 17 ? NATURE_PLAYER_ID : slot; }

// GridDirection offsets (dx, dy) for SW, W, NW, N, NE, E, SE, S (y grows "north").
constexpr int DIR_DX[8] = {-1, -1, -1, 0, 1, 1, 1, 0};
constexpr int DIR_DY[8] = {-1, 0, 1, 1, 1, 0, -1, -1};

inline int chebyshev(XY a, XY b) {
    int dx = a.x - b.x, dy = a.y - b.y;
    if (dx < 0) dx = -dx;
    if (dy < 0) dy = -dy;
    return dx > dy ? dx : dy;
}

// The direction (of the eight, in GridDirection order) with the best dot product with (dx, dy), straight ones weighted
// 1393 and diagonal ones 985; the first best wins, and SW when none scores above 0.
inline int weighted_facing(int dx, int dy) {
    int best = 0, score = 0;
    for (int d = 0; d < 8; ++d) {
        const int x = DIR_DX[d], y = DIR_DY[d];
        const int candidate = (x * dx + y * dy) * (x * x + y * y == 1 ? 1393 : 985);
        if (score < candidate) {
            best = d;
            score = candidate;
        }
    }
    return best;
}

// the reference engine's step.rs facing_direction: from a toward b, the exact vector when adjacent (NONE on the same tile),
// else the weighted best of the eight directions.
inline int facing_direction(XY a, XY b) {
    const int dx = b.x - a.x, dy = b.y - a.y;
    const int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
    if ((adx > ady ? adx : ady) <= 1) {
        for (int d = 0; d < 8; ++d)
            if (DIR_DX[d] == dx && DIR_DY[d] == dy) return d;
        return GridDirection::NONE;
    }
    return weighted_facing(dx, dy);
}

// the reference engine's units.rs facing: a new unit faces the map's centre (width / 2, height / 2).
inline int facing_centre(int width, int height, XY c) { return weighted_facing(width / 2 - c.x, height / 2 - c.y); }

// A list of tile indices with inline storage (area scans of radius <= 8 never allocate).
struct TileList {
    static constexpr int CAP = 289;   // (2 * 8 + 1)^2
    int n = 0;
    int v[CAP];
    std::vector<int> overflow;        // used only past CAP
    bool big = false;
    void push_back(int x) {
        if (!big && n < CAP) {
            v[n++] = x;
            return;
        }
        if (!big) {
            overflow.assign(v, v + n);
            big = true;
        }
        overflow.push_back(x);
        ++n;
    }
    const int* begin() const { return big ? overflow.data() : v; }
    const int* end() const { return begin() + n; }
    int* begin() { return big ? overflow.data() : v; }
    int* end() { return begin() + n; }
    size_t size() const { return static_cast<size_t>(n); }
    bool empty() const { return n == 0; }
    int operator[](size_t i) const { return begin()[i]; }
    operator std::vector<int>() const { return std::vector<int>(begin(), end()); }
};

// ------------------------------------------------------------------------------------------------
struct GameRules {
    int turn_limit = 0;
    int score_limit = 0;
    bool win_by_capital = false;
    bool win_by_extermination = false;
    bool allow_mirror_pick = false;
    bool allow_special_tribes = true;
    bool allow_tech_sharing = true;
    int death_condition = DeathCondition::Cities;

    static GameRules preset(int mode);   // GameRules.LoadPreset
};

struct GameSettings {
    int game_mode = GameMode::Domination;
    int game_type = GameType::SinglePlayer;
    int map_preset = MapPreset::Lakes;
    int map_width = 11;
    int difficulty = BotDifficulty::Easy;   // the game's default; Nature plays with its handicap (0)
    GameRules rules;

    int handicap() const;   // GameSettings.HandicapFromDifficulty
};

struct DiplomacyRelation {
    int state = DiplomacyRelationState::Neutral;
    int last_attack_turn = -100;
    int embassy_level = 0;
    int last_peace_broken_turn = -100;
    int first_meet = -100;
    int embassy_build_turn = -100;
    int previous_attack_turn = -100;
    bool present = false;    // the Python dict has an entry (only for state dumps; defaults read the same)
};

struct DiplomacyMessage {
    int type = 0;
    int sender = 0;
};

struct Task {
    int type = 0;
    bool started = false;
    bool completed = false;
    int counter = 0;
};

struct CommandTrigger {
    int player_id = 0;
    int type = 0;
    XY coordinates;
    int opponent_id = 0;
};

struct Improvement {
    int type = 0;
    int owner = 0;
    int founder = 0;
    int level = 0;
    int founded = 0;
    int xp = 0;
    int population = 0;
    int production = 1;
    int base_score = 0;
    int border_size = 1;
    int upgrade = 0;
    int connected_to_capital_of = 0;
    uint8_t reward_counts[CityReward::kCount] = {0};   // multiset of `rewards`
    uint8_t effects = 0;                               // ImprovementEffect bits

    const ImprovementData& data() const { return DATA.improvements[type]; }
    bool should_level_up() const { return xp > level; }
    void level_up() {
        level += 1;
        xp -= level;
        upgrade -= 1;
    }
    void add_population(int n) {
        population += n;
        xp += n;
    }
    bool has_reward(int r) const { return r >= 0 && r < CityReward::kCount && reward_counts[r] > 0; }
    void add_reward(int r) {
        if (reward_counts[r] < 255) reward_counts[r]++;
    }
    bool has_effect(int e) const { return (effects >> e) & 1u; }
    void add_effect(int e) { effects |= uint8_t(1u << e); }
    void remove_effect(int e) { effects &= uint8_t(~(1u << e)); }
};

struct Unit {
    int32_t id = 0;
    int32_t owner = 0;
    int32_t type = 0;
    XY coordinates;
    XY home;
    int32_t health = 0;
    int32_t promotion_level = 0;
    int32_t xp = 0;
    bool moved = true;
    bool attacked = true;
    bool is_temporary_explorer = false;
    int8_t direction = GridDirection::NONE;
    int32_t created_turn = 0;
    uint32_t effects = 0;        // UnitEffect bits
    int32_t leader = 0;
    int32_t follower = 0;
    int32_t passenger = -1;      // pool index, -1 = None
    XY previous_turn_end_coordinates;

    const UnitData& data() const { return DATA.units[type]; }
    bool has(int ability) const { return DATA.units[type].has(ability); }
    bool has_effect(int e) const { return (effects >> e) & 1u; }
    void add_effect(int e) { effects |= 1u << e; }
    void remove_effect(int e) { effects &= ~(1u << e); }
    bool has_leader() const { return leader != 0; }
    bool has_follower() const { return follower != 0; }
    bool can_move() const { return !moved && !has_effect(UnitEffect::Frozen); }
    bool can_attack() const {
        if (attacked || has_effect(UnitEffect::Frozen)) return false;
        if (moved) return has(UnitAbility::Dash);
        return true;
    }
    void make_exhausted() {
        moved = true;
        attacked = true;
    }
};

struct Tile {
    int16_t x = 0, y = 0;
    int32_t terrain = Terrain::Water;
    int32_t climate = 0;
    int32_t skin = 0;
    uint8_t effects = 0;         // TileEffect bits
    int8_t altitude = -1;
    int32_t owner = 0;
    int32_t capital_of = 0;
    uint32_t explorers = 0;      // bit p for player id p (1..16)
    XY ruling_city;
    bool has_imp = false;
    Improvement imp;
    int32_t resource = 0;        // 0 = None
    int32_t unit = -1;           // pool index, -1 = None
    bool has_road = false;
    bool has_route = false;
    bool had_route = false;
    int32_t continent = 0;
    bool bridge_horizontal = false;
    // Non-serialized caches the game keeps on TileData (read by the bot).
    int32_t last_population_check = 0;
    int32_t available_population = 0;

    XY xy() const { return XY(x, y); }
    Improvement* improvement() { return has_imp ? &imp : nullptr; }
    const Improvement* improvement() const { return has_imp ? &imp : nullptr; }
    void set_improvement(const Improvement& i) {
        imp = i;
        has_imp = true;
    }
    void clear_improvement() {
        has_imp = false;
        imp = Improvement();
    }
    bool road_present() const {
        return has_road || (has_imp && (imp.type == ImprovementType::City || imp.type == ImprovementType::Bridge));
    }
    int population_needed_to_upgrade() const { return imp.level - imp.xp + 1; }
    bool is_water() const { return terrain == Terrain::Water || terrain == Terrain::Ocean; }
    bool is_land() const { return !is_water(); }
    bool has_effect(int e) const { return (effects >> e) & 1u; }
    void add_effect(int e) { effects |= uint8_t(1u << e); }
    void remove_effect(int e) { effects &= uint8_t(~(1u << e)); }
    bool is_wetland() const {
        return (has_effect(TileEffect::Flooded) || has_effect(TileEffect::Algae)) && terrain != Terrain::Forest;
    }
    // the reference engine's aquarion.rs wetland, what movement, embarking and the menus use: Flooded or Algae, a forest
    // included (only a build's wetland requirement leaves forests out: is_wetland).
    bool is_wet() const { return has_effect(TileEffect::Flooded) || has_effect(TileEffect::Algae); }
    bool is_dry_land_terrain() const {
        return terrain == Terrain::Field || terrain == Terrain::Mountain || terrain == Terrain::Forest ||
               terrain == Terrain::Ice;
    }
    bool has_improvement(int t) const { return has_imp && imp.type == t; }
    bool is_city() const { return has_imp && imp.type == ImprovementType::City; }
    bool get_explored(int pid) const {
        return pid == NATURE_PLAYER_ID || (pid >= 0 && pid < 32 && ((explorers >> pid) & 1u));
    }
    void set_explored(int pid) {
        if (pid >= 0 && pid < 32) explorers |= 1u << pid;
    }
    int explorer_count() const;
    bool matches_terrain(const std::vector<int>& terrains) const {
        for (int t : terrains) {
            if (t == terrain) return true;
            if (t == Terrain::Wetland && is_wetland()) return true;
            if (t == Terrain::Mangrove && has_effect(TileEffect::Flooded) && terrain == Terrain::Forest) return true;
        }
        return false;
    }
    void flood() { add_effect(TileEffect::Flooded); }
    void drain() {
        remove_effect(TileEffect::Flooded);
        remove_effect(TileEffect::Swamped);
    }
    void update_altitude() {
        switch (terrain) {
            case Terrain::Water: altitude = -1; break;
            case Terrain::Ocean: altitude = -2; break;
            case Terrain::Field: altitude = 1; break;
            case Terrain::Mountain: altitude = 2; break;
            case Terrain::Forest: altitude = 1; break;
            default: break;
        }
    }
};

// ---- bot opinion cache, stored on the player like the Python port's `player.opinion_manager` ----------------
constexpr int OPINION_KINDS = 13;   // Brave Like Embassy Peaceful CommonRelation Powerful | Threatening Aggression
                                    // DifferentRelation Weak Winning Intrusive | Dislike
struct OpinionState {
    double total = 0.0;
    double reasons[OPINION_KINDS] = {0};
    bool has_reason[OPINION_KINDS] = {false};
    void add(double amount, int kind) {
        reasons[kind] = double(f32(reasons[kind] + amount));
        has_reason[kind] = true;
        total = double(f32(total + amount));
    }
    double get(int kind) const { return reasons[kind]; }
};

struct OpinionCache {
    bool exists = false;            // the Python manager was created
    bool has_clean_at = false;
    int clean_at_command = 0, clean_at_stack = 0;
    int n = 0;                      // opinions dict, in insertion order
    uint8_t order[PLAYER_SLOTS] = {0};       // slot of the k-th entry
    OpinionState op[PLAYER_SLOTS];           // by slot
    bool present[PLAYER_SLOTS] = {false};
};

// Values derived from a player's techs and completed tasks (GameLogicData queries), recomputed only when those
// change. Not part of the game state: snapshots drop it and it is rebuilt on first use.
struct TechCache {
    bool valid = false;
    uint32_t key = 0;
    std::vector<int> movements;          // GetUnlockedMovements (duplicates kept)
    uint32_t movement_set = 0;           // terrains in `movements`
    uint32_t ability_mask = 0;           // PlayerAbility bits
    int8_t defence_bonus[Terrain::kCount] = {0};
    std::vector<int> improvements;       // GetUnlockedImprovements (duplicates dropped)
    uint64_t improvement_set = 0;
    std::vector<int> unlockable;         // GetUnlockableTech
    uint32_t resource_visible = 0;       // IsResourceVisibleToPlayer, by resource
    bool can_embark = false;             // ActionUtils.CanPlayerEmbark
};

struct Player {
    int id = 0;
    int tribe = 0;
    bool auto_play = false;
    XY start_tile;
    int climate = 0;
    int skin = 0;
    int handicap = 0;
    int resigned_turn = -1;
    int n_tech = 0;
    uint8_t available_tech[TechType::kCount] = {0};
    uint64_t tech_bits = 0;
    int n_tasks = 0;
    Task tasks[TaskType::kCount];
    int n_known = 0;
    uint8_t known_players[PLAYER_SLOTS] = {0};
    uint64_t built_unique = 0;      // ImprovementType bits
    DiplomacyRelation relations[PLAYER_SLOTS];
    int n_messages = 0;
    DiplomacyMessage messages[PLAYER_SLOTS * 2];
    int currency = 0;
    int score = 0;
    int end_score = 0;
    int cities = 0;
    int kills = 0;
    int casualties = 0;
    int wipe_outs = 0;
    int killer_id = 0;
    int killed_turn = 0;
    int resigned_at_command_index = -1;
    int wiped_at_command_index = -1;
    OpinionCache opinion;
    mutable TechCache tc;

    // GetRelation: creates the default entry on first read.
    DiplomacyRelation& relation(int other_id) {
        DiplomacyRelation& r = relations[player_slot(other_id)];
        r.present = true;
        return r;
    }
    // relations.get(other_id) without creating it (absent entries read as defaults).
    const DiplomacyRelation& rel(int other_id) const {
        static const DiplomacyRelation def{};
        int s = player_slot(other_id);
        return s < 0 ? def : relations[s];
    }
    bool has_tech(int t) const { return (tech_bits >> t) & 1u; }
    void add_tech(int t) {
        available_tech[n_tech++] = static_cast<uint8_t>(t);
        tech_bits |= uint64_t(1) << t;
    }
    Task* get_task(int t) {
        for (int i = 0; i < n_tasks; ++i)
            if (tasks[i].type == t) return &tasks[i];
        return nullptr;
    }
    bool knows(int pid) const {
        for (int i = 0; i < n_known; ++i)
            if (known_players[i] == pid) return true;
        return false;
    }
    bool has_message(int type, int sender) const {
        for (int i = 0; i < n_messages; ++i)
            if (messages[i].type == type && messages[i].sender == sender) return true;
        return false;
    }
};

// ------------------------------------------------------------------------------------------------
// Actions on GameState.ActionStack (actions.hpp executes them). One tagged struct for every action class of
// polygym/engine/actions.py; the field each kind uses is noted in actions.hpp.
enum class AK : uint8_t {
    IncreaseCurrency, IncreaseScore, DecreaseScore, GameOver, Explore, Meet, IncreasePopulation,
    DecreasePopulation, CityLevelUp, ModifyProduction, CityRewardA, ImprovementLevelUp, ImprovementLevelDown,
    RuleArea, CaptureCity, UpdateCityConnections, ConnectCity, ChangeCityConnection, DisconnectCity, UpdateRoutes,
    RunDeferred, DestroyEmbassy, EstablishEmbassy, PeaceTreaty, PeaceRequestResponse, BreakPeace,
    ReceiveDiplomacyMessage, Train, Move, Embark, Disembark, Attack, KillUnit, Heal, HealOthers, Promote, Upgrade,
    Convert, DisbandUnit, Reveal, Hide, Build, BuildRoad, DestroyResource, CreateResource, DestroyImprovement,
    Research, ExamineRuins, ScoutMove, StartTurn, EndTurn, WipePlayer, PoisonUnit, FloodTile, FreezeTile,
    FreezeUnit, FreezeArea, BreakIce, BreakIceArea, ExplodeUnit, Boost, BoostOthers, Decompose, ClearTileEffect,
    Eat, ChangeClimate, Infiltrate, InfiltrationReward,
};

struct Action {
    AK kind = AK::IncreaseCurrency;
    int32_t pid = 0;      // player_id
    XY a, b;              // coords / origin / source / frm ; target
    int32_t i0 = 0, i1 = 0, i2 = 0;
    bool f0 = false, f1 = false;
    std::vector<XY> path;                  // Move / ScoutMove
    std::vector<int32_t> ids;              // UpdateCityConnections player ids
};

struct GameState {
    int version = GAME_VERSION;
    uint32_t seed = 0;
    XXHash random_hash;
    int current_turn = 0;
    int current_player_index = 0;
    int current_unit_id = 0;
    int state = GameStateState::Lobby;
    GameSettings settings;
    int width = 0, height = 0;
    std::vector<Tile> tiles;
    std::vector<Player> players;
    std::vector<Unit> units;              // pool
    int current_command = 0;
    int command_count = 0;                // len(command_stack)
    std::vector<Action> action_stack;
    std::vector<CommandTrigger> pending_triggers;
    bool flag_update_routes = false;
    int winner_id = 0;
    bool has_winner = false;
    int8_t player_index[PLAYER_SLOTS];    // slot -> index in `players`, -1 if absent

    GameState() {
        for (auto& v : player_index) v = -1;
    }

    // ---- players ----
    int player_count() const { return static_cast<int>(players.size()) - 1; }   // Nature excluded
    Player& current_player() { return players[current_player_index]; }
    const Player& current_player() const { return players[current_player_index]; }
    Player* player(int pid) {
        int s = player_slot(pid);
        if (s < 0) return nullptr;
        int i = player_index[s];
        return i < 0 ? nullptr : &players[i];
    }
    const Player* player(int pid) const { return const_cast<GameState*>(this)->player(pid); }
    int index_of_player(int pid) const {
        int s = player_slot(pid);
        return s < 0 ? -1 : player_index[s];
    }
    void reindex_players();
    int next_unit_id() { return ++current_unit_id; }

    // ---- map ----
    Tile* tile(int x, int y) {
        if (x >= 0 && x < width && y >= 0 && y < height) return &tiles[y * width + x];
        return nullptr;
    }
    Tile* tile(XY c) { return c.null() ? nullptr : tile(c.x, c.y); }
    const Tile* tile(XY c) const { return const_cast<GameState*>(this)->tile(c); }
    const Tile* tile(int x, int y) const { return const_cast<GameState*>(this)->tile(x, y); }
    Tile& at(XY c) { return tiles[c.y * width + c.x]; }
    int tile_index(XY c) const { return c.y * width + c.x; }

    // MapDataExtensions.GetAreaPreallocated: x outer, y inner, in bounds only. Appends tile indices.
    void area(XY center, int radius, bool allow_diagonal, bool include_center, std::vector<int>& out) const;
    TileList area(XY center, int radius, bool allow_diagonal = true, bool include_center = false) const {
        TileList out;
        int cx = center.x, cy = center.y;
        for (int dx = -radius; dx <= radius; ++dx) {
            int x = cx + dx;
            for (int dy = -radius; dy <= radius; ++dy) {
                if (dx == 0 && dy == 0 && !include_center) continue;
                if (!allow_diagonal && (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy) > radius) continue;
                int y = cy + dy;
                if (x >= 0 && x < width && y >= 0 && y < height) out.push_back(y * width + x);
            }
        }
        return out;
    }
    // GetAreaSorted: the area scan sorted by Manhattan distance with .NET's unstable Array.Sort(float[], items).
    std::vector<int> area_sorted(XY center, int radius, bool allow_diagonal = true, bool include_center = false) const;
    // GetTileNeighbors: area(c, 1, true, false).
    TileList neighbors(XY c) const { return area(c, 1, true, false); }

    // ---- units ----
    Unit* unit_at(const Tile& t) { return t.unit < 0 ? nullptr : &units[t.unit]; }
    const Unit* unit_at(const Tile& t) const { return t.unit < 0 ? nullptr : &units[t.unit]; }
    Unit* passenger_of(const Unit& u) { return u.passenger < 0 ? nullptr : &units[u.passenger]; }
    const Unit* passenger_of(const Unit& u) const { return u.passenger < 0 ? nullptr : &units[u.passenger]; }
    int add_unit(const Unit& u) {
        units.push_back(u);
        return static_cast<int>(units.size()) - 1;
    }
    // FindUnit: units standing on tiles (passengers are not found), in map order.
    Unit* find_unit(int unit_id);
    int find_unit_index(int unit_id) const;
    bool is_pool_unit(const Unit& u) const {
        return !units.empty() && &u >= units.data() && &u < units.data() + units.size();
    }
    int pool_index(const Unit& u) const { return is_pool_unit(u) ? static_cast<int>(&u - units.data()) : -2; }
};

}  // namespace pg
