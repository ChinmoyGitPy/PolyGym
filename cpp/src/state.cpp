#include "state.hpp"

#include <cstdlib>

#include "dotnet_sort.hpp"

namespace pg {

GameRules GameRules::preset(int mode) {
    GameRules r;
    if (mode == GameMode::Perfection || mode == GameMode::Tutorial) {
        r.turn_limit = 30;
    } else if (mode == GameMode::Domination) {
        r.win_by_extermination = true;
    } else if (mode == GameMode::Glory) {
        r.score_limit = 10000;
    } else if (mode == GameMode::Might) {
        r.win_by_capital = true;
        r.win_by_extermination = true;
    }
    return r;
}

int GameSettings::handicap() const {
    switch (difficulty) {
        case BotDifficulty::Easy: return 0;
        case BotDifficulty::Normal: return 1;
        case BotDifficulty::Hard: return 2;
        case BotDifficulty::Crazy: return 4;
        case BotDifficulty::Frozen: return -1;
        default: return 1;
    }
}

int Tile::explorer_count() const {
    uint32_t v = explorers;
    int n = 0;
    while (v) {
        v &= v - 1;
        ++n;
    }
    return n;
}

void GameState::reindex_players() {
    for (auto& v : player_index) v = -1;
    for (size_t i = 0; i < players.size(); ++i) {
        int s = player_slot(players[i].id);
        if (s >= 0) player_index[s] = static_cast<int8_t>(i);
    }
}

void GameState::area(XY center, int radius, bool allow_diagonal, bool include_center, std::vector<int>& out) const {
    int cx = center.x, cy = center.y;
    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            if (dx == 0 && dy == 0 && !include_center) continue;
            if (!allow_diagonal && std::abs(dx) + std::abs(dy) > radius) continue;
            int x = cx + dx, y = cy + dy;
            if (x >= 0 && x < width && y >= 0 && y < height) out.push_back(y * width + x);
        }
    }
}

std::vector<int> GameState::area_sorted(XY center, int radius, bool allow_diagonal, bool include_center) const {
    std::vector<int> items;
    area(center, radius, allow_diagonal, include_center, items);
    std::vector<float> keys;
    keys.reserve(items.size());
    for (int i : items) {
        const Tile& t = tiles[i];
        keys.push_back(float(std::abs(t.x - center.x) + std::abs(t.y - center.y)));
    }
    int cap = static_cast<int>(keys.size());
    introsort_kv(keys, items, [](float a, float b) { return float_compare(a, b); }, cap);
    return items;
}

Unit* GameState::find_unit(int unit_id) {
    for (auto& t : tiles)
        if (t.unit >= 0 && units[t.unit].id == unit_id) return &units[t.unit];
    return nullptr;
}

int GameState::find_unit_index(int unit_id) const {
    for (const auto& t : tiles)
        if (t.unit >= 0 && units[t.unit].id == unit_id) return t.unit;
    return -1;
}

}  // namespace pg
