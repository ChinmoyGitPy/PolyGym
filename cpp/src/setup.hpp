// Match setup (port of polygym/engine/setup.py): GameStateUtils.CreateLocalGame + StartMatchCommand.
#pragma once

#include <vector>

#include "state.hpp"

namespace pg {

// MapDataExtensions.GetMinimumMapSize: clamp(ceil(sqrt(p)) * 3 + 2, 11, 30).
int minimum_map_size(int player_count);

// Build a started game. Every seat is agent-controlled (AutoPlay = false) with handicap 0.
GameState create_game(const std::vector<int>& tribes, int32_t map_seed, uint32_t seed, const GameSettings& settings);

}  // namespace pg
