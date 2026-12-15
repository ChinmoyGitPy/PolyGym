// Port of polygym/engine/legal.py.
#include "legal.hpp"
#include "profile.hpp"

#include "rules.hpp"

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
        add(out, st, Command::diplomacy(CommandType::DestroyEmbassy, player.id, opponent_id, cap),
            include_unavailable);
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

std::vector<Command> legal_commands(GameState& st) {
    PG_PROF("legal_commands");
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
                unit_actions(st, p, tile, out);
                if (u.has(UnitAbility::Hide)) add(out, st, Command::at(CommandType::Hide, pid, tile.xy()));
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

}  // namespace L
}  // namespace pg
