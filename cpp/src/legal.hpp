// Legal-command enumeration (port of polygym/engine/legal.py), in the game's order. Each enumerator appends to
// `out`, filtering through the command's own is_valid unless include_unavailable.
#pragma once

#include <vector>

#include "commands.hpp"

namespace pg {
namespace L {

void unit_actions(GameState& st, const Player& player, const Tile& tile, std::vector<Command>& out,
                  bool include_unavailable = false);
void trainable_units(GameState& st, const Player& player, const Tile& tile, std::vector<Command>& out,
                     bool include_unavailable = false);
void buildable_improvements(GameState& st, const Player& player, const Tile& tile, std::vector<Command>& out,
                            bool include_unavailable = false);
void improvement_abilities(GameState& st, const Player& player, const Tile& tile, std::vector<Command>& out,
                           bool include_unavailable = false);
void diplomacy_commands(GameState& st, const Player& player, int opponent_id, std::vector<Command>& out,
                        bool include_unavailable = false);
void trigger_commands(GameState& st, const Player& player, std::vector<Command>& out);
std::vector<Command> legal_commands(GameState& st);

}  // namespace L
}  // namespace pg
