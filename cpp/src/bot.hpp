// The built-in CPU opponent (port of polygym/engine/bot.py): AI and OpinionManager.
#pragma once

#include "commands.hpp"

namespace pg {
namespace B {

// What the game's bot plays next for `player`: pending triggers first, then AI.GetMove.
Command bot_command(GameState& st, Player& player);
Command get_move(GameState& st, Player& player, int specific = -1);
double get_opinion(GameState& st, Player& player, int opp_id);
int get_aggression(GameState& st, Player& player, int other_id);

}  // namespace B
}  // namespace pg
