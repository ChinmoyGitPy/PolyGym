// Port of polygym/engine/codec.py.
#include "codec.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "legal.hpp"
#include "rules.hpp"

namespace pg {

namespace {
// UNIT_ACTIONS order; the last two slots are clear_algae / clear_flood.
constexpr int UNIT_ACTION_TYPES[N_UNIT_ACTIONS - 2] = {
    CommandType::Capture, CommandType::ExamineRuins, CommandType::Recover, CommandType::HealOthers,
    CommandType::Promote, CommandType::Disband, CommandType::Hide, CommandType::Disembark,
    CommandType::FreezeArea, CommandType::BreakIce, CommandType::Explode, CommandType::Boost,
    CommandType::Swarm, CommandType::Decompose};
constexpr int SLOT_CLEAR_ALGAE = 14, SLOT_CLEAR_FLOOD = 15;
constexpr int DIPLOMACY_TYPES[N_DIPLOMACY] = {CommandType::PeaceTreaty, CommandType::BreakPeace,
                                              CommandType::EstablishEmbassy, CommandType::DestroyEmbassy};
constexpr int CITY_REWARDS[N_CITY_REWARDS] = {CityReward::Workshop, CityReward::Explorer, CityReward::CityWall,
                                              CityReward::Resources, CityReward::PopulationGrowth,
                                              CityReward::BorderGrowth, CityReward::Park, CityReward::SuperUnit};

int unit_action_slot(int type) {
    for (int i = 0; i < N_UNIT_ACTIONS - 2; ++i)
        if (UNIT_ACTION_TYPES[i] == type) return i;
    return -1;
}
int diplomacy_slot(int type) {
    for (int i = 0; i < N_DIPLOMACY; ++i)
        if (DIPLOMACY_TYPES[i] == type) return i;
    return -1;
}
int list_index(const int* list, int n, int v) {
    for (int i = 0; i < n; ++i)
        if (list[i] == v) return i;
    return -1;
}
}  // namespace

int tech_list_index(int tech) { return list_index(TechType::kList, TechType::kMembers, tech); }

ActionCodec::ActionCodec(int width, int reach) : width_(width), reach_(reach) {
    n_tiles_ = width * width;
    span_ = 2 * reach + 1;
    n_offsets_ = span_ * span_;
    std::vector<std::pair<const char*, int>> sizes = {
        {"move", n_tiles_ * n_offsets_},
        {"attack", n_tiles_ * n_offsets_},
        {"unit_action", n_tiles_ * N_UNIT_ACTIONS},
        {"upgrade", n_tiles_ * UnitType::kMembers},
        {"train", n_tiles_ * UnitType::kMembers},
        {"build", n_tiles_ * ImprovementType::kMembers},
        {"destroy", n_tiles_},
        {"research", TechType::kMembers},
        {"diplomacy", MAX_PLAYER_ID * N_DIPLOMACY},
        {"city_reward", N_CITY_REWARDS},
        {"peace_response", 2},
        {"end_turn", 1},
    };
    int start = 0;
    for (auto& s : sizes) {
        blocks_.push_back({s.first, start, s.second});
        start += s.second;
    }
    n_ = start;
    b_move_ = blocks_[0].start;
    b_attack_ = blocks_[1].start;
    b_unit_action_ = blocks_[2].start;
    b_upgrade_ = blocks_[3].start;
    b_train_ = blocks_[4].start;
    b_build_ = blocks_[5].start;
    b_destroy_ = blocks_[6].start;
    b_research_ = blocks_[7].start;
    b_diplomacy_ = blocks_[8].start;
    b_city_reward_ = blocks_[9].start;
    b_peace_response_ = blocks_[10].start;
    b_end_turn_ = blocks_[11].start;
}

int ActionCodec::block_start(const char* name) const {
    for (const auto& b : blocks_)
        if (b.name == name) return b.start;
    throw std::invalid_argument("no such block");
}

int ActionCodec::offset(XY frm, XY to) const {
    int dx = to.x - frm.x, dy = to.y - frm.y;
    if (std::abs(dx) > reach_ || std::abs(dy) > reach_) throw std::invalid_argument("target beyond reach");
    return (dy + reach_) * span_ + (dx + reach_);
}

XY ActionCodec::target(XY frm, int off) const {
    int dx = off % span_ - reach_, dy = off / span_ - reach_;
    return XY(frm.x + dx, frm.y + dy);
}

int ActionCodec::at(int block_start, int block_size, int index) const {
    if (index < 0 || index >= block_size) throw std::invalid_argument("index out of range for block");
    return block_start + index;
}

int ActionCodec::encode(const Command& c) const {
    switch (c.type) {
        case CommandType::Move: return at(b_move_, n_tiles_ * n_offsets_, tile_index(c.a) * n_offsets_ + offset(c.a, c.b));
        case CommandType::Attack:
            return at(b_attack_, n_tiles_ * n_offsets_, tile_index(c.a) * n_offsets_ + offset(c.a, c.b));
        case CommandType::ClearTileEffect: {
            int slot = c.arg == TileEffect::Algae ? SLOT_CLEAR_ALGAE : SLOT_CLEAR_FLOOD;
            return at(b_unit_action_, n_tiles_ * N_UNIT_ACTIONS, tile_index(c.a) * N_UNIT_ACTIONS + slot);
        }
        case CommandType::Upgrade:
            return at(b_upgrade_, n_tiles_ * UnitType::kMembers,
                      tile_index(c.a) * UnitType::kMembers + list_index(UnitType::kList, UnitType::kMembers, c.arg));
        case CommandType::Train:
            return at(b_train_, n_tiles_ * UnitType::kMembers,
                      tile_index(c.a) * UnitType::kMembers + list_index(UnitType::kList, UnitType::kMembers, c.arg));
        case CommandType::Build:
            return at(b_build_, n_tiles_ * ImprovementType::kMembers,
                      tile_index(c.a) * ImprovementType::kMembers +
                          list_index(ImprovementType::kList, ImprovementType::kMembers, c.arg));
        case CommandType::Destroy: return at(b_destroy_, n_tiles_, tile_index(c.a));
        case CommandType::Research: return at(b_research_, TechType::kMembers, tech_list_index(c.arg));
        case CommandType::CityReward:
            return at(b_city_reward_, N_CITY_REWARDS, list_index(CITY_REWARDS, N_CITY_REWARDS, c.arg));
        case CommandType::PeaceRequestResponse: return at(b_peace_response_, 2, c.accepted ? 0 : 1);
        case CommandType::EndTurn: return at(b_end_turn_, 1, 0);
        default: break;
    }
    int ds = diplomacy_slot(c.type);
    if (ds >= 0) return at(b_diplomacy_, MAX_PLAYER_ID * N_DIPLOMACY, (c.arg - 1) * N_DIPLOMACY + ds);
    int us = unit_action_slot(c.type);
    if (us >= 0) return at(b_unit_action_, n_tiles_ * N_UNIT_ACTIONS, tile_index(c.a) * N_UNIT_ACTIONS + us);
    throw std::invalid_argument("no encoding for command");
}

Command ActionCodec::decode(int action, const GameState& st) const {
    int pid = st.current_player().id;
    if (action < 0 || action >= n_) throw std::invalid_argument("action out of range");
    int bi = 0;
    while (bi + 1 < static_cast<int>(blocks_.size()) && action >= blocks_[bi + 1].start) ++bi;
    int i = action - blocks_[bi].start;
    const std::string& block = blocks_[bi].name;
    if (block == "move" || block == "attack") {
        XY frm = xy_of(i / n_offsets_);
        XY to = target(frm, i % n_offsets_);
        const Tile* t = st.tile(frm);
        int uid = (t != nullptr && t->unit >= 0) ? st.units[t->unit].id : -1;
        return block == "move" ? Command::move(pid, uid, frm, to) : Command::attack(pid, uid, frm, to);
    }
    if (block == "unit_action") {
        XY xy = xy_of(i / N_UNIT_ACTIONS);
        int slot = i % N_UNIT_ACTIONS;
        if (slot == SLOT_CLEAR_ALGAE) return Command::clear_effect(pid, xy, TileEffect::Algae);
        if (slot == SLOT_CLEAR_FLOOD) return Command::clear_effect(pid, xy, TileEffect::Flooded);
        int type = UNIT_ACTION_TYPES[slot];
        if (type == CommandType::Capture) {
            const Tile* t = st.tile(xy);
            return Command::capture(pid, (t != nullptr && t->unit >= 0) ? st.units[t->unit].id : -1, xy);
        }
        return Command::at(type, pid, xy);
    }
    if (block == "upgrade")
        return Command::with_arg(CommandType::Upgrade, pid, UnitType::kList[i % UnitType::kMembers],
                                 xy_of(i / UnitType::kMembers));
    if (block == "train")
        return Command::with_arg(CommandType::Train, pid, UnitType::kList[i % UnitType::kMembers],
                                 xy_of(i / UnitType::kMembers));
    if (block == "build")
        return Command::with_arg(CommandType::Build, pid, ImprovementType::kList[i % ImprovementType::kMembers],
                                 xy_of(i / ImprovementType::kMembers));
    if (block == "destroy") return Command::at(CommandType::Destroy, pid, xy_of(i));
    if (block == "research") return Command::research(pid, TechType::kList[i]);
    if (block == "diplomacy") {
        int opp = i / N_DIPLOMACY + 1;
        const Player* o = st.player(opp);
        XY cap = o != nullptr ? R::current_capital(st, *o) : NULL_XY;
        return Command::diplomacy(DIPLOMACY_TYPES[i % N_DIPLOMACY], pid, opp, cap);
    }
    if (block == "city_reward") {
        const CommandTrigger* trig = C::pending_trigger(st, pid);
        return Command::with_arg(CommandType::CityReward, pid, CITY_REWARDS[i],
                                 trig != nullptr ? trig->coordinates : NULL_XY);
    }
    if (block == "peace_response") {
        const CommandTrigger* trig = C::pending_trigger(st, pid);
        return Command::peace_response(pid, trig != nullptr ? trig->opponent_id : 0, i == 0);
    }
    return Command::end_turn(pid);
}

std::vector<std::pair<int, Command>> ActionCodec::legal(GameState& st) const {
    std::vector<std::pair<int, Command>> out;
    for (const Command& c : L::legal_commands(st)) out.push_back({encode(c), c});
    return out;
}

}  // namespace pg
