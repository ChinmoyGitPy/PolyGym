// Port of polygym/engine/legal.py.
#include "legal.hpp"
#include "profile.hpp"

#include "rules.hpp"

#include <stdexcept>
#include <string>

namespace pg {
namespace L {

namespace {
inline void add(std::vector<Command>& out, GameState& st, const Command& cmd, bool include_unavailable = false) {
    if (include_unavailable || C::is_valid(st, cmd)) out.push_back(cmd);
}
}  // namespace

void unit_actions(GameState& st, const Player& player, const Tile& tile, std::vector<Command>& out,
                  bool include_unavailable) {
    if (tile.unit < 0) return;
    const Unit& u = st.units[tile.unit];
    if (u.owner != player.id) return;
    int pid = player.id;
    XY xy = tile.xy();
    if (R::can_capture(st, u, tile)) add(out, st, Command::capture(pid, u.id, xy), include_unavailable);
    if (R::can_examine_ruins(st, u, tile))
        add(out, st, Command::at(CommandType::ExamineRuins, pid, xy), include_unavailable);
    if (R::can_recover(st, u)) add(out, st, Command::at(CommandType::Recover, pid, xy), include_unavailable);
    if (R::can_heal_others(st, u)) add(out, st, Command::at(CommandType::HealOthers, pid, xy), include_unavailable);
    if (R::can_disembark(st, u)) add(out, st, Command::at(CommandType::Disembark, pid, xy), include_unavailable);
    if (R::can_be_promoted(st, u)) add(out, st, Command::at(CommandType::Promote, pid, xy), include_unavailable);
    if (R::can_freeze_area(st, u)) add(out, st, Command::at(CommandType::FreezeArea, pid, xy), include_unavailable);
    if (R::can_break_ice(st, u)) {
        bool any = false;
        for (int ti : st.area(xy, 1, true, false))
            if (R::has_breakable_ice(st, st.tiles[ti], pid)) {
                any = true;
                break;
            }
        if (any) add(out, st, Command::at(CommandType::BreakIce, pid, xy), include_unavailable);
    }
    if (!u.has(UnitAbility::Grow)) {
        for (int t : R::unlocked_upgrades_for_unit(st, player, u.type))
            add(out, st, Command::with_arg(CommandType::Upgrade, pid, t, xy), include_unavailable);
    }
    if (u.can_attack() && pid == st.current_player().id) {
        if (R::can_disband(st, u, player)) add(out, st, Command::at(CommandType::Disband, pid, xy), include_unavailable);
        if (u.has(UnitAbility::Boost)) add(out, st, Command::at(CommandType::Boost, pid, xy), include_unavailable);
        if (u.has(UnitAbility::Swarm)) add(out, st, Command::at(CommandType::Swarm, pid, xy), include_unavailable);
    }
    if (R::can_explode(st, u)) add(out, st, Command::at(CommandType::Explode, pid, xy), include_unavailable);
    if (R::can_unit_build(u)) {
        for (int i : R::unlocked_improvements(player)) {
            const ImprovementData& d = DATA.improvements[i];
            if (d.has(ImprovementAbility::Manual) && R::can_build(st, tile, player, d))
                add(out, st, Command::with_arg(CommandType::Build, pid, i, xy), include_unavailable);
        }
    }
    if ((u.can_attack() || u.can_move()) && tile.has_effect(TileEffect::Algae) &&
        (u.has(UnitAbility::Amphibious) || u.has(UnitAbility::Swim) || u.has(UnitAbility::Fly)))
        add(out, st, Command::clear_effect(pid, xy, TileEffect::Algae), include_unavailable);
    if (u.can_attack() && u.can_move() && tile.has_effect(TileEffect::Flooded) &&
        !DATA.tribes[player.tribe].has(TribeAbility::Flooded) &&
        !(u.has(UnitAbility::Swim) && !u.has(UnitAbility::Amphibious)))
        add(out, st, Command::clear_effect(pid, xy, TileEffect::Flooded), include_unavailable);
}

void trainable_units(GameState& st, const Player& player, const Tile& tile, std::vector<Command>& out,
                     bool include_unavailable) {
    if (player.id != st.current_player().id || tile.owner != player.id || tile.unit >= 0 || !tile.is_city()) return;
    for (int ut : R::unlocked_units(st, player)) {
        if (R::has_unit_terrain(st, tile.xy(), DATA.units[ut]))
            add(out, st, Command::with_arg(CommandType::Train, player.id, ut, tile.xy()), include_unavailable);
    }
}

void buildable_improvements(GameState& st, const Player& player, const Tile& tile, std::vector<Command>& out,
                            bool include_unavailable) {
    if (player.id != st.current_player().id) return;
    for (int i : R::unlocked_improvements(player)) {
        const ImprovementData& d = DATA.improvements[i];
        if (!d.has(ImprovementAbility::Manual) && R::can_build(st, tile, player, d))
            add(out, st, Command::with_arg(CommandType::Build, player.id, i, tile.xy()), include_unavailable);
    }
}

void improvement_abilities(GameState& st, const Player& player, const Tile& tile, std::vector<Command>& out,
                           bool include_unavailable) {
    if (player.id != st.current_player().id || !R::can_destroy(st, tile, player)) return;
    if (R::has_player_ability(player, PlayerAbility::Destroy))
        add(out, st, Command::at(CommandType::Destroy, player.id, tile.xy()), include_unavailable);
    if (R::has_player_ability(player, PlayerAbility::Decompose) && !tile.imp.has_effect(ImprovementEffect::decomposing))
        add(out, st, Command::at(CommandType::Decompose, player.id, tile.xy()), include_unavailable);
}

void diplomacy_commands(GameState& st, const Player& player, int opponent_id, std::vector<Command>& out,
                        bool include_unavailable) {
    const Player* o = st.player(opponent_id);
    if (o == nullptr || opponent_id == NATURE_PLAYER_ID || !player.knows(opponent_id) || !R::is_alive(st, *o)) return;
    XY cap = R::current_capital(st, *o);
    if (R::has_peace_with(&player, opponent_id))
        add(out, st, Command::diplomacy(CommandType::BreakPeace, player.id, opponent_id, cap), include_unavailable);
    else if (R::has_player_ability(player, PlayerAbility::PeaceTreaty))
        add(out, st, Command::diplomacy(CommandType::PeaceTreaty, player.id, opponent_id, cap), include_unavailable);
    if (R::owns_their_capital(st, *o) && R::has_player_ability(player, PlayerAbility::Embassy)) {
        add(out, st, Command::diplomacy(CommandType::EstablishEmbassy, player.id, opponent_id, cap),
            include_unavailable);
        // no Destroy Embassy command: embassies fall to attacks (the reference engine offers none)
    }
}

void trigger_commands(GameState& st, const Player& player, std::vector<Command>& out) {
    const CommandTrigger* trig = C::pending_trigger(st, player.id);
    if (trig == nullptr) return;
    if (trig->type == CommandTriggerType::CityLevelUp) {
        XY c = trig->coordinates;
        const Tile& city = st.at(c);
        auto rw = R::city_rewards_for_level(city.imp.level - 1);
        add(out, st, Command::with_arg(CommandType::CityReward, player.id, rw.first, c));
        add(out, st, Command::with_arg(CommandType::CityReward, player.id, rw.second, c));
    } else if (trig->type == CommandTriggerType::PeaceRequest) {
        int opp = trig->opponent_id;
        add(out, st, Command::peace_response(player.id, opp, true));
        add(out, st, Command::peace_response(player.id, opp, false));
    }
}

std::vector<Command> legal_commands_reference(GameState& st) {
    PG_PROF("legal_commands_reference");
    std::vector<Command> out;
    Player& p = st.current_player();
    int pid = p.id;
    if (C::pending_trigger(st, pid) != nullptr) {
        trigger_commands(st, p, out);
        return out;
    }
    for (size_t i = 0; i < st.tiles.size(); ++i) {
        const Tile& tile = st.tiles[i];
        if (tile.unit >= 0) {
            const Unit& u = st.units[tile.unit];
            if (u.owner == pid) {
                unit_actions(st, p, tile, out);   // no Hide command: a Cloak hides as it moves
                if (u.can_move()) {
                    for (XY dest : R::move_options(st, u)) add(out, st, Command::move(pid, u.id, tile.xy(), dest));
                }
                if (u.can_attack()) {
                    for (XY tgt : R::attack_options(st, u)) add(out, st, Command::attack(pid, u.id, tile.xy(), tgt));
                }
            }
        }
        if (tile.owner == pid && tile.is_city() && tile.unit < 0) trainable_units(st, p, tile, out);
        if (tile.owner == pid || (tile.owner == 0 && tile.get_explored(pid))) buildable_improvements(st, p, tile, out);
        if (tile.owner == pid) improvement_abilities(st, p, tile, out);
    }
    for (int t : R::unlockable_tech(p)) add(out, st, Command::research(pid, t));
    for (int k = 0; k < p.n_known; ++k) diplomacy_commands(st, p, p.known_players[k], out);
    add(out, st, Command::end_turn(pid));
    return out;
}

namespace {
bool g_reference_check = false;
// A move whose reachability search dequeued fewer tiles than this is legal without its own path search, for a unit
// with movement: the search and GetPath share the accessibility, costs, limit and finish rules, and so small a search
// cannot reach GetPath's 1,000-step cap. Larger searches, and units without movement, keep the full check.
constexpr int FAST_MOVE_POPS = 200;

// Per improvement type, the tiles on which its requirement (R::meets_requirement) can hold for some player and tile
// effects. Terrains: each required terrain, and for the special cases a superset (Wetland: any flooded or algae
// tile but a forest, so every terrain; Mangrove: a flooded forest; Field: also water and ocean with Pontoon and
// forest with Treehouse). Resources: the required ones (a tile must hold one of them). On any other tile
// can_build is false, so the call is skipped.
struct BuildFilter {
    uint16_t terrains = 0xFFFF;
    uint32_t resources = 0xFFFFFFFFu;
};

const BuildFilter& build_filter(int k) {
    static const std::vector<BuildFilter> table = [] {
        std::vector<BuildFilter> t(ImprovementType::kCount);
        for (int i = 0; i < ImprovementType::kCount; ++i) {
            uint16_t m = 0;
            uint32_t rm = 0;
            bool any = false, any_res = false;
            for (const auto& r : DATA.improvements[i].terrain_requirements) {
                if (r.resource != 0) {
                    any_res = true;
                    rm |= (r.resource > 0 && r.resource < 32) ? (1u << r.resource) : 0xFFFFFFFFu;
                }
                if (r.terrain == 0) continue;
                any = true;
                m |= uint16_t(1u << r.terrain);
                if (r.terrain == Terrain::Wetland) m = 0xFFFF;
                if (r.terrain == Terrain::Mangrove) m |= uint16_t(1u << Terrain::Forest);
                if (r.terrain == Terrain::Field)
                    m |= uint16_t((1u << Terrain::Water) | (1u << Terrain::Ocean) | (1u << Terrain::Forest));
            }
            t[i].terrains = any ? m : 0xFFFF;
            t[i].resources = any_res ? rm : 0xFFFFFFFFu;
        }
        return t;
    }();
    static const BuildFilter none{};
    return k >= 0 && k < ImprovementType::kCount ? table[k] : none;
}

bool same_command(const Command& x, const Command& y) {
    return x.type == y.type && x.pid == y.pid && x.unit_id == y.unit_id && x.a == y.a && x.b == y.b && x.arg == y.arg &&
           x.accepted == y.accepted;
}

std::vector<Command> legal_commands_fast(GameState& st) {
    std::vector<Command> out;
    Player& p = st.current_player();
    const int pid = p.id;
    if (C::pending_trigger(st, pid) != nullptr) {
        trigger_commands(st, p, out);
        return out;
    }
    if (!C::passes_basic_validation(st, pid, nullptr)) return legal_commands_reference(st);
    out.reserve(64);
    const int currency = p.currency;
    // BuildCommand's tile-independent tests, once: unlocked, not Manual, affordable, not hidden (can_build's first
    // test); the order and any repeats of the unlocked list are kept
    std::vector<int> buildable;
    for (int k : R::unlocked_improvements(p)) {
        const ImprovementData& d = DATA.improvements[k];
        if (!d.has(ImprovementAbility::Manual) && currency >= d.cost && !d.hidden) buildable.push_back(k);
    }
    std::vector<int> units;
    bool units_ready = false;
    for (size_t i = 0; i < st.tiles.size(); ++i) {
        const Tile& tile = st.tiles[i];
        const XY xy = tile.xy();
        if (tile.unit >= 0) {
            const Unit& u = st.units[tile.unit];
            if (u.owner == pid) {
                {
                    PG_PROF("legal: unit_actions");
                    unit_actions(st, p, tile, out);   // no Hide command: a Cloak hides as it moves
                }
                if (u.can_move()) {
                    PG_PROF("legal: moves");
                    int pops = 0;
                    const std::vector<XY> dests = R::move_options(st, u, -1, &pops);
                    // GetPath expands its start only with a budget above 0: a unit without movement (a Bug Egg)
                    // has neighbours listed by the search but no path to them, so it keeps the full check
                    if (pops < FAST_MOVE_POPS && R::get_movement(st, u) > 0) {
                        for (XY dest : dests) out.push_back(Command::move(pid, u.id, xy, dest));
                    } else {
                        for (XY dest : dests) add(out, st, Command::move(pid, u.id, xy, dest));
                    }
                }
                if (u.can_attack()) {   // the target list is the attack's own validation
                    PG_PROF("legal: attacks");
                    for (XY tgt : R::attack_options(st, u)) out.push_back(Command::attack(pid, u.id, xy, tgt));
                }
            }
        }
        if (tile.owner == pid && tile.is_city() && tile.unit < 0) {
            PG_PROF("legal: trains");
            // TrainCommand: affordable, unlocked, an own free city with terrain for the unit, room in the city
            if (!units_ready) {
                units = R::unlocked_units(st, p);
                units_ready = true;
            }
            if (R::can_city_support_unit(st, xy)) {
                for (int ut : units) {
                    const UnitData& d = DATA.units[ut];
                    if (currency >= d.cost && R::has_unit_terrain(st, xy, d))
                        out.push_back(Command::with_arg(CommandType::Train, pid, ut, xy));
                }
            }
        }
        if (tile.owner == pid || (tile.owner == 0 && tile.get_explored(pid))) {
            PG_PROF("legal: builds");
            // BuildCommand: buildable here (a tile the requirement cannot hold on is skipped without the call)
            const uint16_t terrain_bit = uint16_t(1u << tile.terrain);
            const uint32_t resource_bit =
                (tile.resource >= 0 && tile.resource < 32) ? (1u << tile.resource) : 0xFFFFFFFFu;
            for (int k : buildable) {
                const BuildFilter& f = build_filter(k);
                if (!(f.terrains & terrain_bit) || !(f.resources & resource_bit)) continue;
                if (R::can_build(st, tile, p, DATA.improvements[k]))
                    out.push_back(Command::with_arg(CommandType::Build, pid, k, xy));
            }
        }
        if (tile.owner == pid) {
            PG_PROF("legal: destroy");
            improvement_abilities(st, p, tile, out);
        }
    }
    PG_PROF("legal: tail");
    for (int t : R::unlockable_tech(p))   // ResearchCommand: unlockable (so not known yet), affordable
        if (currency >= R::tech_price(t, p)) out.push_back(Command::research(pid, t));
    for (int k = 0; k < p.n_known; ++k) diplomacy_commands(st, p, p.known_players[k], out);
    add(out, st, Command::end_turn(pid));
    return out;
}
}  // namespace

void set_reference_check(bool on) { g_reference_check = on; }
bool reference_check() { return g_reference_check; }

std::vector<Command> legal_commands(GameState& st) {
    PG_PROF("legal_commands");
    std::vector<Command> out = legal_commands_fast(st);
    if (g_reference_check) {
        const std::vector<Command> ref = legal_commands_reference(st);
        bool same = ref.size() == out.size();
        for (size_t i = 0; same && i < out.size(); ++i) same = same_command(out[i], ref[i]);
        if (!same) {
            auto describe = [](const Command& c) {
                return "(type " + std::to_string(c.type) + " unit " + std::to_string(c.unit_id) + " a " +
                       std::to_string(c.a.x) + "," + std::to_string(c.a.y) + " b " + std::to_string(c.b.x) + "," +
                       std::to_string(c.b.y) + " arg " + std::to_string(c.arg) + ")";
            };
            std::string extra, missing;
            for (const auto& c : out) {
                bool found = false;
                for (const auto& r : ref) found = found || same_command(c, r);
                if (!found && extra.size() < 600) extra += describe(c);
            }
            for (const auto& r : ref) {
                bool found = false;
                for (const auto& c : out) found = found || same_command(c, r);
                if (!found && missing.size() < 600) missing += describe(r);
            }
            throw std::logic_error("legal_commands: the fast enumeration (" + std::to_string(out.size()) +
                                   " commands) differs from the reference (" + std::to_string(ref.size()) +
                                   "); only fast: " + extra + "; only reference: " + missing);
        }
    }
    return out;
}

}  // namespace L
}  // namespace pg
