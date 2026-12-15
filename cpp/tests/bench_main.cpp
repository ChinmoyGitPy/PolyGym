// Profiling driver: bot-vs-bot games and random play on the C++ engine (build with -DPG_PROFILE for a breakdown).
#include <chrono>
#include <cstdio>
#include <random>

#include "engine.hpp"
#include "profile.hpp"

using namespace pg;

int main(int argc, char** argv) {
    int games = argc > 1 ? std::atoi(argv[1]) : 6;
    int players = argc > 2 ? std::atoi(argv[2]) : 2;
    EngineSpec spec;
    spec.random_pool = 2;
    spec.n_players = players;
    spec.map_width = 14;
    spec.map_preset = MapPreset::Lakes;
    spec.game_mode = GameMode::Domination;
    spec.max_turns = 30;
    for (int i = 0; i < players; ++i) {
        spec.is_agent.push_back(i == 0 ? 1 : 0);
        spec.handicaps.push_back(1);
    }
    Engine e(spec);
    auto t0 = std::chrono::steady_clock::now();
    long long commands = 0;
    int turns = 0;
    for (int g = 0; g < games; ++g) {
        e.reset(g);
        while (!e.is_terminal() && !e.is_truncated()) {
            e.step_bot();
            ++commands;
        }
        turns += e.turn();
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("bot games: %d games, %d turns, %.3f s, %.1f turns/s\n", games, turns, dt, turns / dt);
    // random agent play
    EngineSpec rs = spec;
    rs.random_pool = 0;
    rs.tribes = {TribeType::Imperius, TribeType::Bardur};
    rs.n_players = 2;
    rs.map_width = 11;
    rs.is_agent = {1, 1};
    rs.handicaps = {0, 0};
    Engine r(rs);
    std::mt19937 rng(1);
    t0 = std::chrono::steady_clock::now();
    long long steps = 0;
    int ng = 0;
    r.reset(0);
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 3.0) {
        if (r.is_terminal() || r.is_truncated()) r.reset(++ng);
        std::vector<int64_t> legal = r.legal_actions();
        r.step(static_cast<int>(legal[rng() % legal.size()]));
        ++steps;
    }
    dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("random play: %lld steps, %.1f steps/s\n", steps, steps / dt);
#ifdef PG_PROFILE
    prof_report();
#endif
    return 0;
}
