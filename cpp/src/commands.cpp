// Port of polygym/engine/commands.py.
#include "commands.hpp"
#include "profile.hpp"

#include <algorithm>

#include "actions.hpp"
#include "rules.hpp"

namespace pg {
namespace C {

static const char* ERR_PLAYER_MISMATCH = "VALIDATION_ERROR_PLAYER_MISMATCH";
static const char* ERR_TRIGGER_EXISTS = "VALIDATION_ERROR_COMMAND_TRIGGER_EXISTS";
static const char* ERR_MISSING_TRIGGER = "VALIDATION_ERROR_MISSING_COMMAND_TRIGGER";

int pending_trigger_index(const GameState& st, int pid) {
    for (int i = static_cast<int>(st.pending_triggers.size()) - 1; i >= 0; --i)
        if (st.pending_triggers[i].player_id == pid) return i;
    return -1;
}

const CommandTrigger* pending_trigger(const GameState& st, int pid) {
    int i = pending_trigger_index(st, pid);
    return i < 0 ? nullptr : &st.pending_triggers[i];
}

namespace {

bool fail(std::string* err, const char* msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

bool passes_basic_validation(const GameState& st, int pid, std::string* err) {
    if (st.state != GameStateState::Started) return fail(err, "game not running");
    if (pid != st.current_player().id) return fail(err, ERR_PLAYER_MISMATCH);
    if (pending_trigger(st, pid) != nullptr) return fail(err, ERR_TRIGGER_EXISTS);
    return true;
}

namespace {

Unit* own_unit_at(GameState& st, int pid, XY coords) {
    Tile* t = st.tile(coords);
    if (t == nullptr || t->unit < 0 || st.units[t->unit].owner != pid) return nullptr;
    return &st.units[t->unit];
}

// _UnitAbilityCommand._unit
Unit* ability_unit(GameState& st, const Command& c, std::string* err) {
    if (!passes_basic_validation(st, c.pid, err)) return nullptr;
    Unit* u = own_unit_at(st, c.pid, c.a);
    if (u == nullptr) fail(err, "no own unit");
    return u;
}

bool contains_xy(const std::vector<XY>& v, XY x) { return std::find(v.begin(), v.end(), x) != v.end(); }
bool contains(const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

// `state.pending_triggers.remove(pending_trigger(state, pid))`: list.remove drops the FIRST trigger equal to the
// player's last one.
void remove_pending_trigger(GameState& st, int pid) {
    int ti = pending_trigger_index(st, pid);
    if (ti < 0) return;
    CommandTrigger t = st.pending_triggers[ti];
    for (size_t j = 0; j < st.pending_triggers.size(); ++j) {
        const CommandTrigger& x = st.pending_triggers[j];
        if (x.player_id == t.player_id && x.type == t.type && x.coordinates == t.coordinates &&
            x.opponent_id == t.opponent_id) {
            st.pending_triggers.erase(st.pending_triggers.begin() + j);
            return;
        }
    }
}

}  // namespace

bool valid_lost_city_location(const GameState& st, const Tile& tile) {
    int Wd = st.width, H = st.height;
    int m = std::min(std::min(int(tile.x), Wd - 1 - tile.x), std::min(int(tile.y), H - 1 - tile.y));
    if (m < 1 || tile.owner != 0 || tile.terrain != Terrain::Ocean) return false;
    for (int ti : st.area(tile.xy(), 2, true, false)) {
        const Tile& t = st.tiles[ti];
        if (t.has_imp && (t.imp.type == ImprovementType::City || t.imp.type == ImprovementType::Ruin)) return false;
    }
    return true;
}

int ruins_reward(GameState& st, int pid, const Tile& tile) {
    Player& player = *st.player(pid);
    if (tile.is_water() && DATA.tribes[player.tribe].has(TribeAbility::Flooded) && valid_lost_city_location(st, tile))
        return RuinsReward::City;
    int rewards[6] = {RuinsReward::Resources, RuinsReward::PopulationGrowth, RuinsReward::Swordsman,
                      RuinsReward::Battleship, RuinsReward::Explorer, RuinsReward::FreeTech};
    int n = 6;
    for (int i = 0; i < n - 1; ++i) {
        int j = st.random_hash.range_int(i, n, {tile.x, tile.y, i});
        std::swap(rewards[i], rewards[j]);
    }
    for (int r : rewards)
        if (ruins_reward_valid(st, player, tile, r)) return r;
    return RuinsReward::Resources;
}

// the reference engine's ruins.rs select_reward: the Swordsman on land while any other player, Nature included, lives; the
// Battleship on water to a player who moves on Ocean; the Explorer with a neighbour the player can move on (or a
// bridge) and an unexplored tile within two; a free tech while one is left to learn.
bool ruins_reward_valid(GameState& st, const Player& player, const Tile& tile, int r) {
    const int pid = player.id;
    if (r == RuinsReward::Swordsman) {
        if (tile.is_water()) return false;
        for (const auto& o : st.players)
            if (o.id != pid && R::is_alive(st, o)) return true;
        return false;
    }
    if (r == RuinsReward::Battleship) return tile.is_water() && R::movement_unlocked(player, Terrain::Ocean);
    if (r == RuinsReward::Explorer) {
        bool passable = false;
        for (int ti : st.area(tile.xy(), 1, true, false)) {
            const Tile& n = st.tiles[ti];
            if (R::movement_unlocked(player, n.terrain) || (n.has_imp && n.imp.data().has(ImprovementAbility::Bridge))) {
                passable = true;
                break;
            }
        }
        if (!passable) return false;
        for (int ti : st.area(tile.xy(), 2, true, false))
            if (!st.tiles[ti].get_explored(pid)) return true;
        return false;
    }
    if (r == RuinsReward::FreeTech) return !R::unlockable_tech(player).empty();
    return true;
}

bool is_valid(GameState& st, const Command& c, std::string* err, std::vector<XY>* move_path) {
    PG_PROF("C::is_valid");
    int pid = c.pid;
    switch (c.type) {
        case CommandType::Move: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Unit* u = own_unit_at(st, pid, c.a);
            if (u == nullptr || u->id != c.unit_id || st.tile(c.b) == nullptr) return fail(err, "no such unit");
            if (!u->can_move()) return fail(err, "unit cannot move");
            std::vector<XY> path;
            if (!R::get_path(st, c.a, c.b, R::get_movement(st, *u), *u, &path) || path.size() <= 1)
                return fail(err, "no path");
            if (move_path != nullptr) move_path->swap(path);
            return true;
        }
        case CommandType::Attack: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Unit* u = own_unit_at(st, pid, c.a);
            if (u == nullptr || u->id != c.unit_id) return fail(err, "no such unit");
            if (!u->can_attack()) return fail(err, "unit cannot attack");
            if (!contains_xy(R::attack_options(st, *u), c.b)) return fail(err, "invalid target");
            return true;
        }
        case CommandType::Train: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Player* p = st.player(pid);
            Tile* tile = st.tile(c.a);
            if (tile == nullptr || c.arg < 0 || c.arg >= UnitType::kCount || !DATA.units[c.arg].valid)
                return fail(err, "bad arguments");
            const UnitData& data = DATA.units[c.arg];
            if (p->currency < data.cost) return fail(err, "cannot afford");
            if (!contains(R::unlocked_units(st, *p), c.arg)) return fail(err, "unit not unlocked");
            if (!tile->is_city() || tile->owner != p->id) return fail(err, "not an own city");
            if (!R::has_unit_terrain(st, c.a, data)) return fail(err, "no terrain for unit");
            if (tile->unit >= 0) return fail(err, "VALIDATION_ERROR_TILE_OCCUPIED");
            if (!R::can_city_support_unit(st, c.a)) return fail(err, "city cannot support more units");
            return true;
        }
        case CommandType::Build: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Player* p = st.player(pid);
            Tile* tile = st.tile(c.a);
            if (tile == nullptr || c.arg < 0 || c.arg >= ImprovementType::kCount || !DATA.improvements[c.arg].valid)
                return fail(err, "bad arguments");
            const ImprovementData& data = DATA.improvements[c.arg];
            if (!R::improvement_unlocked(*p, c.arg)) return fail(err, "improvement not unlocked");
            if (p->currency < data.cost) return fail(err, "cannot afford");
            if (!R::can_build(st, *tile, *p, data)) return fail(err, "cannot build here");
            return true;
        }
        case CommandType::Research: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Player* p = st.player(pid);
            if (c.arg < 0 || c.arg >= TechType::kCount || !DATA.techs[c.arg].valid || p->has_tech(c.arg))
                return fail(err, "tech unavailable");
            if (!contains(R::unlockable_tech(*p), c.arg)) return fail(err, "tech not unlockable");
            if (p->currency < R::tech_price(c.arg, *p)) return fail(err, "cannot afford");
            return true;
        }
        case CommandType::Capture: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Unit* u = own_unit_at(st, pid, c.a);
            if (u == nullptr || u->id != c.unit_id) return fail(err, "no such unit");
            if (!R::can_capture(st, *u, *st.tile(c.a), false, true)) return fail(err, "cannot capture");
            return true;
        }
        case CommandType::CityReward: {
            if (pid != st.current_player().id || st.state != GameStateState::Started)
                return fail(err, ERR_PLAYER_MISMATCH);
            const CommandTrigger* t = pending_trigger(st, pid);
            if (t == nullptr || t->type != CommandTriggerType::CityLevelUp || t->coordinates != c.a)
                return fail(err, ERR_MISSING_TRIGGER);
            Tile* tile = st.tile(c.a);
            if (!tile->is_city() || tile->owner != pid) return fail(err, "not an own city");
            auto rw = R::city_rewards_for_level(tile->imp.level - 1);
            if (c.arg != rw.first && c.arg != rw.second) return fail(err, "reward not offered at this level");
            return true;
        }
        case CommandType::Recover: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Unit* u = own_unit_at(st, pid, c.a);
            if (u == nullptr || !R::can_recover(st, *u)) return fail(err, "cannot recover");
            return true;
        }
        case CommandType::HealOthers: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Unit* u = own_unit_at(st, pid, c.a);
            if (u == nullptr || !R::can_heal_others(st, *u)) return fail(err, "cannot heal others");
            return true;
        }
        case CommandType::Promote: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Unit* u = own_unit_at(st, pid, c.a);
            if (u == nullptr || !R::can_be_promoted(st, *u)) return fail(err, "cannot be promoted");
            return true;
        }
        case CommandType::ExamineRuins: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Unit* u = own_unit_at(st, pid, c.a);
            if (u == nullptr || !R::can_examine_ruins(st, *u, *st.tile(c.a))) return fail(err, "cannot examine ruins");
            return true;
        }
        case CommandType::Upgrade: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Unit* u = own_unit_at(st, pid, c.a);
            Player* p = st.player(pid);
            if (u == nullptr || c.arg < 0 || c.arg >= UnitType::kCount || !DATA.units[c.arg].valid)
                return fail(err, "no such unit");
            const UnitData& target = DATA.units[c.arg];
            if (p->currency < target.cost) return fail(err, "cannot afford");
            if (u->has(UnitAbility::Grow)) return fail(err, "a growing unit");   // it grows by itself
            {   // own or a peaceful player's territory (the reference engine's menu.rs)
                const int owner = st.at(c.a).owner;
                if (owner != pid && !R::has_peace_with(p, owner)) return fail(err, "not in own or peaceful territory");
            }
            if (target.upgrades_from != u->type) return fail(err, "not an upgrade of this unit");
            if (!contains(R::unlocked_upgrades_for_unit(st, *p, u->type), c.arg)) return fail(err, "upgrade not unlocked");
            return true;
        }
        case CommandType::Disband: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Unit* u = own_unit_at(st, pid, c.a);
            if (u == nullptr || !R::can_disband(st, *u, *st.player(pid))) return fail(err, "cannot disband");
            return true;
        }
        case CommandType::Destroy: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Player* p = st.player(pid);
            Tile* tile = st.tile(c.a);
            if (tile == nullptr || !R::has_player_ability(*p, PlayerAbility::Destroy) || tile->owner != p->id)
                return fail(err, "cannot destroy");
            if (!R::can_destroy(st, *tile, *p)) return fail(err, "cannot destroy");
            return true;
        }
        case CommandType::EndTurn: return passes_basic_validation(st, pid, err);
        case CommandType::PeaceTreaty: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Player* p = st.player(pid);
            Player* o = st.player(c.arg);
            if (o == nullptr || o->id == NATURE_PLAYER_ID || !R::has_player_ability(*p, PlayerAbility::PeaceTreaty))
                return fail(err, "peace treaty unavailable");
            if (R::has_peace_with(p, o->id) || o->has_message(DiplomacyMessageType::PeaceRequest, p->id))
                return fail(err, "already at peace or requested");
            if (!p->knows(o->id) || !R::is_alive(st, *o)) return fail(err, "unknown or dead opponent");
            return true;
        }
        case CommandType::PeaceRequestResponse: {
            if (pid != st.current_player().id) return fail(err, ERR_PLAYER_MISMATCH);
            const CommandTrigger* t = pending_trigger(st, pid);
            if (t == nullptr || t->type != CommandTriggerType::PeaceRequest || t->opponent_id != c.arg)
                return fail(err, ERR_MISSING_TRIGGER);
            return true;
        }
        case CommandType::BreakPeace: {
            if (!passes_basic_validation(st, pid, err)) return false;
            if (!R::has_peace_with(st.player(pid), c.arg)) return fail(err, "not at peace");
            return true;
        }
        case CommandType::EstablishEmbassy: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Player* p = st.player(pid);
            Player* o = st.player(c.arg);
            if (o == nullptr || o->id == NATURE_PLAYER_ID || !p->knows(o->id)) return fail(err, "unknown opponent");
            if (!R::has_player_ability(*p, PlayerAbility::Embassy)) return fail(err, "embassy not unlocked");
            if (p->currency < R::embassy_cost(st, *p)) return fail(err, "cannot afford");
            if (R::embassy_level(*o, p->id) > 0) return fail(err, "embassy exists");
            if (!R::owns_their_capital(st, *o)) return fail(err, "opponent lost their capital");
            return true;
        }
        case CommandType::Hide: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Unit* u = own_unit_at(st, pid, c.a);
            if (u == nullptr || !u->has(UnitAbility::Hide) || u->has_effect(UnitEffect::Invisible) || u->attacked)
                return fail(err, "cannot hide");
            return true;
        }
        case CommandType::DestroyEmbassy: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Player* p = st.player(pid);
            Player* o = st.player(c.arg);
            if (o == nullptr || !R::has_active_embassy_with(st, *p, *o)) return fail(err, "no active embassy");
            return true;
        }
        case CommandType::Stay: {
            if (pid != st.current_player().id) return fail(err, ERR_PLAYER_MISMATCH);
            if (pending_trigger(st, pid) != nullptr) return fail(err, ERR_TRIGGER_EXISTS);
            return true;
        }
        case CommandType::Disembark: {
            std::string e;
            Unit* u = ability_unit(st, c, &e);
            if (u == nullptr || !R::can_disembark(st, *u)) return fail(err, e.empty() ? "cannot disembark" : e.c_str());
            return true;
        }
        case CommandType::FreezeArea: {
            std::string e;
            Unit* u = ability_unit(st, c, &e);
            if (u == nullptr || !R::can_freeze_area(st, *u, 1)) return fail(err, e.empty() ? "cannot freeze" : e.c_str());
            return true;
        }
        case CommandType::BreakIce: {
            std::string e;
            Unit* u = ability_unit(st, c, &e);
            if (u == nullptr || !R::can_break_ice(st, *u)) return fail(err, e.empty() ? "cannot break ice" : e.c_str());
            return true;
        }
        case CommandType::Explode: {
            std::string e;
            Unit* u = ability_unit(st, c, &e);
            if (u == nullptr || !R::can_explode(st, *u)) return fail(err, e.empty() ? "cannot explode" : e.c_str());
            return true;
        }
        case CommandType::Boost:
        case CommandType::Swarm: {
            std::string e;
            Unit* u = ability_unit(st, c, &e);
            int ability = c.type == CommandType::Boost ? UnitAbility::Boost : UnitAbility::Swarm;
            if (u == nullptr || !u->has(ability) || !u->can_attack() ||
                R::boost_options(st, *st.tile(c.a), pid).empty())
                return fail(err, e.empty() ? "cannot boost" : e.c_str());
            return true;
        }
        case CommandType::Decompose: {
            if (!passes_basic_validation(st, pid, err)) return false;
            Tile* t = st.tile(c.a);
            Player* p = st.player(pid);
            if (t == nullptr || !t->has_imp || !R::has_player_ability(*p, PlayerAbility::Decompose) ||
                !R::can_destroy(st, *t, *p) || t->imp.has_effect(ImprovementEffect::decomposing))
                return fail(err, "cannot decompose");
            return true;
        }
        case CommandType::ClearTileEffect: {
            std::string e;
            Unit* u = ability_unit(st, c, &e);
            if (u == nullptr || !st.tile(c.a)->has_effect(c.arg)) return fail(err, e.empty() ? "no such effect" : e.c_str());
            return true;
        }
        default: return fail(err, "unknown command");
    }
}

void execute(GameState& st, const Command& c, const std::vector<XY>* move_path) {
    int pid = c.pid;
    switch (c.type) {
        case CommandType::Move: {
            // MoveCommand.Execute 0x0279b014
            int ui = st.at(c.a).unit;
            Unit& u = st.units[ui];
            Tile& dst = st.at(c.b);
            u.moved = true;
            if (dst.unit >= 0) {   // blocked by an invisible unit: bump-reveal
                u.moved = false;
                A::push(st, A::at(AK::Reveal, pid, c.b));
                return;
            }
            std::vector<XY> path;
            if (move_path != nullptr)
                path = *move_path;   // the validation's search, on this same state
            else
                R::get_path(st, c.a, c.b, R::get_movement(st, u), u, &path);
            A::push(st, A::move(pid, u.id, path, MoveReason::Command));
            if (u.has(UnitAbility::Hide) && !u.has_effect(UnitEffect::Invisible)) A::push(st, A::at(AK::Hide, pid, c.a));
            return;
        }
        case CommandType::Attack: {
            // AttackCommand.ExecuteDefault 0x02792000 (spec 03 §3)
            Player* player = st.player(pid);
            int ai = st.at(c.a).unit;
            Unit& atk = st.units[ai];
            Tile& ttile = st.at(c.b);
            int di = ttile.unit;
            if (atk.has(UnitAbility::Consumed)) A::push(st, A::at(AK::KillUnit, pid, c.a));
            if (atk.has(UnitAbility::Infiltrate) ||
                (atk.passenger >= 0 && st.units[atk.passenger].has(UnitAbility::Infiltrate))) {
                // the reference engine's attack.rs attack_command: the Infiltrate action, then the attack's diplomacy on top
                A::push(st, A::infiltrate(pid, c.a, c.b));
                atk.attacked = true;
                atk.moved = true;
                A::modify_relations_from_attack(st, *player, ttile.owner);
                return;
            }
            // the reference engine's attack.rs attack_command: only a defender not at peace (nor the attacker's own) is fought,
            // with the attack's diplomacy; otherwise (an empty or peaceful drenched tile) the attack still runs with no
            // damage, so a Drench still floods the tile, and the kill flag stays set as the engine leaves it
            int dealt = 0, back = 0;
            bool advance = false, reset = false, kill = true;
            const bool fought = di >= 0 && !R::has_active_peace_treaty(st, st.units[di], player);
            int dfd_owner = di >= 0 ? st.units[di].owner : 0;
            if (fought) {
                Unit& dfd = st.units[di];
                A::modify_relations_from_attack(st, *player, dfd.owner);
                R::BattleResults res = R::battle_results(st, atk, dfd, true, false);
                dealt = res.attack_damage;
                back = res.retaliation_damage;
                advance = res.move_to_defeated_tile;
                reset = res.reset_pacifist;
                kill = dealt >= dfd.health;
                if (atk.has(UnitAbility::Convert) && !kill && dfd.owner != NATURE_PLAYER_ID) {
                    // the Convert goes first, then the rest of the attack (the hit runs first)
                    Action cv = A::make(AK::Convert, pid);
                    cv.a = c.a;
                    cv.b = c.b;
                    A::push(st, std::move(cv));
                }
            }
            atk.moved = !atk.has(UnitAbility::Escape);
            if (atk.has(UnitAbility::Skate) && atk.has(UnitAbility::Escape)) {
                const Tile& t = advance ? ttile : st.at(c.a);
                atk.moved = t.terrain != Terrain::Ice;
            }
            if (atk.has_effect(UnitEffect::DoubleReady)) {
                atk.remove_effect(UnitEffect::DoubleReady);
                atk.attacked = false;
            } else {
                atk.attacked = true;
            }
            if (kill && atk.has(UnitAbility::Persist)) {
                // Persist: another target in range from where the unit ends up keeps it able to attack (hidden tiles
                // count when its range is within its sight)
                std::vector<XY> others = R::attack_options_at(st, pid, advance ? c.b : c.a, atk.data().range,
                                                              atk.data().range <= atk.data().sight_range(), &atk);
                for (XY o : others) {
                    if (o != c.b) {
                        atk.attacked = false;
                        break;
                    }
                }
            }
            if (fought && kill && atk.has(UnitAbility::Eat) && dfd_owner != NATURE_PLAYER_ID) {
                const Unit* tail = &atk;
                while (tail->has_follower() && st.find_unit(tail->follower) != nullptr) tail = st.find_unit(tail->follower);
                A::push(st, A::with_i0(AK::Eat, pid, tail->id));
            }
            if (atk.has(UnitAbility::Freeze)) {
                Action fu = A::make(AK::FreezeUnit, pid);
                fu.a = c.a;
                fu.b = c.b;
                fu.i0 = dealt;
                A::push(st, std::move(fu));
                if (atk.has_effect(UnitEffect::Invisible)) A::push(st, A::at(AK::Reveal, pid, c.a));
                if (reset) A::reset_pacifist(st, player);
                return;
            }
            if (advance)
                A::push(st, A::move(pid, atk.id, {c.a, c.b}, MoveReason::Attack));
            else if (back >= 1)
                A::push(st, A::attack(dfd_owner, c.b, c.a, back));
            if (atk.has(UnitAbility::Splash) && atk.data().range > 1) {
                for (int ti : st.area(c.b, 1, true, false)) {
                    const Tile& t = st.tiles[ti];
                    if (t.unit < 0 || R::has_active_peace_treaty(st, st.units[t.unit], player)) continue;
                    if (atk.has(UnitAbility::Poison)) {
                        Action pu = A::make(AK::PoisonUnit, pid);
                        pu.a = c.a;
                        pu.b = t.xy();
                        A::push(st, std::move(pu));
                        continue;
                    }
                    R::BattleResults sr = R::battle_results(st, atk, st.units[t.unit], true, true, false);
                    A::push(st, A::attack(pid, c.a, t.xy(), sr.floored_half_attack_damage()));
                }
            }
            A::push(st, A::attack(pid, c.a, c.b, dealt, advance));
            if (atk.has_effect(UnitEffect::Invisible)) A::push(st, A::at(AK::Reveal, pid, c.a));
            if (reset) A::reset_pacifist(st, player);
            return;
        }
        case CommandType::Train: A::push(st, A::train(pid, c.arg, c.a, DATA.units[c.arg].cost)); return;
        case CommandType::Build: A::push(st, A::build(pid, c.arg, c.a, true)); return;
        case CommandType::Research: {
            Player* p = st.player(pid);
            Action a = A::make(AK::Research, pid);
            a.i0 = c.arg;
            a.i1 = R::tech_price(c.arg, *p);
            A::push(st, std::move(a));
            return;
        }
        case CommandType::Capture: {
            // CaptureCommand.ExecuteDefault 0x02795830
            Tile& tile = st.at(c.a);
            Unit& u = st.units[tile.unit];
            A::make_exhausted(st, u);
            A::push(st, A::update_city_connections(pid, {pid, tile.owner}));
            A::push(st, A::make(AK::UpdateRoutes, pid));
            A::push(st, A::at(AK::CaptureCity, pid, c.a));
            if (u.has_effect(UnitEffect::Invisible)) A::push(st, A::at(AK::Reveal, pid, c.a));
            return;
        }
        case CommandType::CityReward: {
            remove_pending_trigger(st, pid);
            Action a = A::at(AK::CityRewardA, pid, c.a);
            a.i0 = c.arg;
            A::push(st, std::move(a));
            return;
        }
        case CommandType::Recover:
            st.units[st.at(c.a).unit].make_exhausted();
            A::push(st, A::at_i0(AK::Heal, pid, c.a, 0));
            return;
        case CommandType::HealOthers:
            st.units[st.at(c.a).unit].make_exhausted();
            A::push(st, A::at(AK::HealOthers, pid, c.a));
            return;
        case CommandType::Promote: {
            const Unit& u = st.units[st.at(c.a).unit];
            const Unit& target = u.passenger >= 0 ? st.units[u.passenger] : u;
            if (target.data().promotes_to >= 0) {
                Action a = A::at(AK::Upgrade, pid, c.a);
                a.i0 = target.data().promotes_to;
                a.i1 = 0;
                A::push(st, std::move(a));
            } else {
                A::push(st, A::at(AK::Promote, pid, c.a));
            }
            return;
        }
        case CommandType::ExamineRuins: {
            int reward = ruins_reward(st, pid, st.at(c.a));
            A::push(st, A::at_i0(AK::ExamineRuins, pid, c.a, reward));
            const Tile& rt = st.at(c.a);   // the reference engine's ruins.rs: an invisible examiner is revealed first
            if (rt.unit >= 0 && st.units[rt.unit].has_effect(UnitEffect::Invisible))
                A::push(st, A::at(AK::Reveal, pid, c.a));
            return;
        }
        case CommandType::Upgrade: {
            Action a = A::at(AK::Upgrade, pid, c.a);
            a.i0 = c.arg;
            a.i1 = DATA.units[c.arg].cost;
            A::push(st, std::move(a));
            return;
        }
        case CommandType::Disband: {
            Action a = A::at(AK::DisbandUnit, pid, c.a);
            a.f0 = true;
            A::push(st, std::move(a));
            return;
        }
        case CommandType::Destroy: A::push(st, A::at(AK::DestroyImprovement, pid, c.a)); return;
        case CommandType::EndTurn: {
            // EndTurnCommand.ExecuteDefault 0x02797894 (spec 06 §4)
            A::push(st, A::make(AK::EndTurn, pid));
            for (auto& t : st.tiles) {
                if (t.unit >= 0) {
                    Unit& u = st.units[t.unit];
                    if (u.owner == pid) {
                        if (R::can_recover(st, u)) A::push(st, A::at_i0(AK::Heal, pid, t.xy(), 0));
                        if (u.has(UnitAbility::Grow) && u.data().growth_rate &&
                            R::unit_age(st, u) >= u.data().growth_rate) {
                            int nxt = -1;
                            for (int x : DATA.unit_order) {
                                if (DATA.units[x].upgrades_from == u.type) {
                                    nxt = x;
                                    break;
                                }
                            }
                            if (nxt >= 0) {
                                Action a = A::at(AK::Upgrade, pid, t.xy());
                                a.i0 = nxt;
                                a.i1 = 0;
                                A::push(st, std::move(a));
                            }
                        }
                        u.moved = false;
                        u.attacked = false;
                        u.remove_effect(UnitEffect::Frozen);
                        u.remove_effect(UnitEffect::Petrified);
                        u.previous_turn_end_coordinates = u.coordinates;
                        if (u.has(UnitAbility::DoubleAttack)) u.add_effect(UnitEffect::DoubleReady);
                    }
                }
                if (t.owner == pid && t.has_imp) {
                    const ImprovementData& data = t.imp.data();
                    if (data.has(ImprovementAbility::Heal)) {
                        std::vector<int> opts = R::heal_options(st, t, pid, true);
                        int self_i = st.tile_index(t.xy());
                        if (std::find(opts.begin(), opts.end(), self_i) != opts.end())
                            A::push(st, A::at_i0(AK::Heal, pid, t.xy(), 40));
                        if (!opts.empty()) A::push(st, A::at(AK::HealOthers, pid, t.xy()));
                    }
                    if (t.imp.has_effect(ImprovementEffect::decomposing) &&
                        (t.unit < 0 || !data.has(ImprovementAbility::Bridge))) {
                        for (int k = 0; k < data.cost; ++k) A::push(st, A::increase_currency(pid, 1));
                        A::push(st, A::at(AK::DestroyImprovement, pid, t.xy()));
                    }
                }
            }
            return;
        }
        case CommandType::PeaceTreaty: A::push(st, A::with_i0(AK::PeaceTreaty, pid, c.arg)); return;
        case CommandType::PeaceRequestResponse: {
            remove_pending_trigger(st, pid);
            if (c.accepted) {
                A::push(st, A::update_city_connections(pid, {pid, c.arg}));
                A::push(st, A::make(AK::UpdateRoutes, pid));
            }
            Action a = A::with_i0(AK::PeaceRequestResponse, pid, c.arg);
            a.f0 = c.accepted;
            A::push(st, std::move(a));
            return;
        }
        case CommandType::BreakPeace:
            A::push(st, A::update_city_connections(pid, {pid, c.arg}));
            A::push(st, A::make(AK::UpdateRoutes, pid));
            A::push(st, A::make(AK::UpdateRoutes, c.arg));
            A::push(st, A::with_i0(AK::BreakPeace, pid, c.arg));
            return;
        case CommandType::EstablishEmbassy: {
            // the reference engine's step.rs: the embassy, then the host's Meet with the builder on top (it runs first)
            A::push(st, A::with_i0(AK::EstablishEmbassy, pid, c.arg));
            const Player* o = st.player(c.arg);
            if (o != nullptr) A::push(st, A::at_i0(AK::Meet, c.arg, o->start_tile, pid));
            return;
        }
        case CommandType::Hide: A::push(st, A::at(AK::Hide, pid, c.a)); return;
        case CommandType::DestroyEmbassy: A::push(st, A::with_i0(AK::DestroyEmbassy, pid, c.arg)); return;
        case CommandType::Stay: {
            Tile& t = st.at(c.a);
            if (t.unit >= 0) st.units[t.unit].make_exhausted();
            return;
        }
        case CommandType::Disembark: A::push(st, A::at(AK::Disembark, pid, c.a)); return;
        case CommandType::FreezeArea: {
            st.units[st.at(c.a).unit].make_exhausted();
            Action a = A::at(AK::FreezeArea, pid, c.a);
            a.i0 = 1;
            a.f0 = true;
            a.f1 = false;
            A::push(st, std::move(a));
            return;
        }
        case CommandType::BreakIce: {
            Unit& u = st.units[st.at(c.a).unit];
            u.make_exhausted();
            if (u.has_effect(UnitEffect::Invisible)) A::push(st, A::at(AK::Reveal, pid, c.a));
            A::push(st, A::at_i0(AK::BreakIceArea, pid, c.a, 1));
            return;
        }
        case CommandType::Explode: A::push(st, A::at(AK::ExplodeUnit, pid, c.a)); return;
        case CommandType::Boost:
        case CommandType::Swarm:
            st.units[st.at(c.a).unit].make_exhausted();
            A::push(st, A::at(AK::BoostOthers, pid, c.a));
            return;
        case CommandType::Decompose:
            if (st.at(c.a).owner == pid) A::push(st, A::at(AK::Decompose, pid, c.a));
            return;
        case CommandType::ClearTileEffect: A::push(st, A::at_i0(AK::ClearTileEffect, pid, c.a, c.arg)); return;
        default: return;
    }
}

}  // namespace C
}  // namespace pg
