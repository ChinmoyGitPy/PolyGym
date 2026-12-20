// Match setup (port of polygym/engine/setup.py): GameStateUtils.CreateLocalGame + StartMatchCommand.
#pragma once

#include <vector>

#include "state.hpp"

namespace pg {

// MapDataExtensions.GetMinimumMapSize: clamp(ceil(sqrt(p)) * 3 + 2, 11, 30).
int minimum_map_size(int player_count);

// PlayerState's default handicap: a seat's capital earns one extra star.
constexpr int PLAYER_DEFAULT_HANDICAP = 1;

// Build a started game. Every seat is agent-controlled (AutoPlay = false) with the player default handicap.
// With `candidates`, the map comes from the fairness loop drawing candidate seeds from it (map_seed is unused).
GameState create_game(const std::vector<int>& tribes, int32_t map_seed, uint32_t seed, const GameSettings& settings,
                      DotNetRandom* candidates = nullptr);

// The game the reference engine's reset.rs builds from `seed`: System.Random(seed) gives the gameplay seed, the village-name
// seed, then the fairness loop's candidate map seeds (mapgen/select.rs).
GameState create_game_from_seed(const std::vector<int>& tribes, int32_t seed, const GameSettings& settings);

}  // namespace pg
