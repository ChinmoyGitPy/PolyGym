// Observations from one player's point of view (port of polygym/engine/observation.py).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "state.hpp"

namespace pg {

int onehot_map_channels(int n_players);      // C of the (H, W, C) map
int onehot_global_size(int n_players);       // G
constexpr int COMPACT_PLANES = 18;
constexpr int COMPACT_SELF = 10;
constexpr int COMPACT_OPPONENT_FEATURES = 8;

// Fill zeroed buffers. `map` has H*W*C floats, `global` G floats.
void encode_onehot(GameState& st, int observer_id, int n_players, float* map, float* global);
// `tiles` (18, H, W) int16, `self` 10 int32, `techs` 50 int8, `opponents` (max(1, n-1), 8) int32.
void encode_compact(GameState& st, int observer_id, int n_players, int16_t* tiles, int32_t* self, int8_t* techs,
                    int32_t* opponents);

std::string render_ascii(GameState& st, int observer_id);

}  // namespace pg
