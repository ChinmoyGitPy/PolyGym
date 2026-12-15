// Explorer scout target selection (port of polygym/engine/scout.py): ScoutMoveAction.GetNextTargetDefault.
#pragma once

#include <vector>

#include "state.hpp"

namespace pg {

// FastPath.GetScoreFromSurroundingFogTiles.
int scout_fog_score(const int* look, int n, int index, int r, int width = 11);

// The next tile index of the virtual scout, or -1.
int scout_next_target(GameState& st, const Player& player, XY frm, const std::vector<XY>& path, uint32_t seed);

}  // namespace pg
