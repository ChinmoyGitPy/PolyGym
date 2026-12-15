#include "gamedata.hpp"

#include <algorithm>
#include <deque>

#include "primitives.hpp"

namespace pg {

GameLogicData::GameLogicData() {
    load();
    for (auto& d : techs) {
        for (int a : d.ability_unlocks) d.ability_mask |= 1u << a;
    }
    for (auto& d : units) {
        for (int a : d.abilities) d.ability_mask |= uint64_t(1) << a;
    }
    for (auto& d : improvements) {
        for (int a : d.abilities) d.ability_mask |= 1u << a;
        d.score_reward = d.population_reward = d.currency_reward = 0;
        for (const auto& r : d.rewards) {
            d.score_reward += std::max(0, r.score);
            d.population_reward += r.population;
            d.currency_reward += r.currency;
        }
        d.growth_population = d.growth_score_sum = 0;
        for (const auto& g : d.growth_rewards) {
            d.growth_population += g.population;
            d.growth_score_sum += g.score;
        }
    }
    for (auto& d : tribes) {
        for (int a : d.abilities) d.ability_mask |= 1u << a;
    }
    for (const auto& rt : resource_order) resource_terrain[rt.first] = rt.second;
    for (int t = 0; t < TribeType::kCount; ++t) {
        for (int u = 0; u < UnitType::kCount; ++u) unit_override_tbl[t][u] = u;
        for (int x = 0; x < TechType::kCount; ++x) tech_override_tbl[t][x] = x;
        for (int i = 0; i < ImprovementType::kCount; ++i) improvement_override_tbl[t][i] = i;
        if (!tribes[t].valid) continue;
        for (auto& p : tribes[t].unit_overrides) unit_override_tbl[t][p.first] = p.second;
        for (auto& p : tribes[t].tech_overrides) tech_override_tbl[t][p.first] = p.second;
        for (auto& p : tribes[t].improvement_overrides) improvement_override_tbl[t][p.first] = p.second;
    }
    // GetAllTechForTribe 0x02804a10: BFS from Basic over the raw techUnlocks, overriding when dequeued; first
    // occurrence wins; at most 200 dequeues.
    for (int t = 0; t < TribeType::kCount; ++t) {
        if (!tribes[t].valid) continue;
        std::deque<int> queue{TechType::Basic};
        std::vector<int>& out = all_tech[t];
        int n = 0;
        while (!queue.empty() && n < 200) {
            ++n;
            int x = tech_override(queue.front(), t);
            queue.pop_front();
            if (std::find(out.begin(), out.end(), x) == out.end()) {
                out.push_back(x);
                for (int c : techs[x].tech_unlocks) queue.push_back(c);
            }
        }
    }
}

void GameLogicData::load() {
#include "generated/gamedata_tables.inc"
}

static const GameLogicData g_data;
const GameLogicData& DATA = g_data;

uint32_t xxhash32_bytes(const uint8_t* data, size_t n, uint32_t seed) {
    using namespace xxh;
    size_t i = 0;
    uint32_t h;
    auto rd = [&](size_t k) {
        return uint32_t(data[k]) | (uint32_t(data[k + 1]) << 8) | (uint32_t(data[k + 2]) << 16) |
               (uint32_t(data[k + 3]) << 24);
    };
    if (n >= 16) {
        uint32_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        while (i + 16 <= n) {
            v1 = rotl(v1 + rd(i) * P2, 13) * P1;
            v2 = rotl(v2 + rd(i + 4) * P2, 13) * P1;
            v3 = rotl(v3 + rd(i + 8) * P2, 13) * P1;
            v4 = rotl(v4 + rd(i + 12) * P2, 13) * P1;
            i += 16;
        }
        h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
    } else {
        h = seed + P5;
    }
    h += static_cast<uint32_t>(n);
    while (i + 4 <= n) {
        h = rotl(h + rd(i) * P3, 17) * P4;
        i += 4;
    }
    while (i < n) {
        h = rotl(h + data[i] * P5, 11) * P1;
        ++i;
    }
    h ^= h >> 15;
    h *= P2;
    h ^= h >> 13;
    h *= P3;
    h ^= h >> 16;
    return h;
}

}  // namespace pg
