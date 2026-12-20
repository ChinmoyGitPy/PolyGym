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

// The legal commands in the game's order. It builds them directly where a command's validation only repeats what the
// enumeration already established (moves from a small reachability search, attacks, trains, builds, research) and
// validates the rest; `legal_commands_reference` filters every candidate through is_valid, as legal.py does. With
// the reference check on, every call computes both and throws std::logic_error if they differ.
std::vector<Command> legal_commands(GameState& st);
std::vector<Command> legal_commands_reference(GameState& st);
void set_reference_check(bool on);
bool reference_check();

}  // namespace L
}  // namespace pg
