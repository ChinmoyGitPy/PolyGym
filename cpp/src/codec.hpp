// Fixed-size discrete action space for a W x W map (port of polygym/engine/codec.py). See that file for the layout.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "commands.hpp"

namespace pg {

constexpr int MAX_REACH = 8;
constexpr int MAX_PLAYER_ID = 16;
constexpr int N_UNIT_ACTIONS = 16;
constexpr int N_DIPLOMACY = 4;
constexpr int N_CITY_REWARDS = 8;

struct Block {
    std::string name;
    int start;
    int size;
};

class ActionCodec {
public:
    explicit ActionCodec(int width, int reach = MAX_REACH);

    int n() const { return n_; }
    const std::vector<Block>& blocks() const { return blocks_; }
    int block_start(const char* name) const;

    int encode(const Command& cmd) const;                 // throws std::invalid_argument
    Command decode(int action, const GameState& st) const;
    // (action, command) for every legal command, in legal_commands order.
    std::vector<std::pair<int, Command>> legal(GameState& st) const;

private:
    int width_, reach_, n_tiles_, span_, n_offsets_, n_;
    std::vector<Block> blocks_;
    int b_move_, b_attack_, b_unit_action_, b_upgrade_, b_train_, b_build_, b_destroy_, b_research_, b_diplomacy_,
        b_city_reward_, b_peace_response_, b_end_turn_;

    int tile_index(XY xy) const { return xy.y * width_ + xy.x; }
    XY xy_of(int i) const { return XY(i % width_, i / width_); }
    int offset(XY frm, XY to) const;
    XY target(XY frm, int off) const;
    int at(int block_start, int block_size, int index) const;
};

int tech_list_index(int tech);   // TECHS.index(tech), -1 if absent

}  // namespace pg
