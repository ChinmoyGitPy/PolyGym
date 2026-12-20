// Many games of one configuration stepped together on several threads: the batched counterpart of Engine. Games are
// independent (each has its own GameState), so a step runs them in parallel; each game's next legal actions are
// worked out in the same parallel pass.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "engine.hpp"

namespace pg {

// A fixed pool of threads; run(n, job) calls job(i) for every i in [0, n), handing indices out one at a time so that
// slow games do not hold up a thread's whole share. The calling thread works too. A job must not throw.
class ThreadPool {
public:
    explicit ThreadPool(int threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    void run(int n, const std::function<void(int)>& job);
    int size() const { return n_threads_; }

private:
    void worker();
    void drain();
    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable start_cv_, done_cv_;
    const std::function<void(int)>* job_ = nullptr;
    int n_ = 0;
    std::atomic<int> next_{0};
    uint64_t generation_ = 0;
    int busy_ = 0;
    bool stop_ = false;
};

class VecEngine {
public:
    VecEngine(const EngineSpec& spec, int n_games, int threads);

    int n() const { return static_cast<int>(games_.size()); }
    int threads() const { return pool_.size(); }
    const EngineSpec& spec() const { return spec_; }
    // the games' map width (and height): the spec's, raised to the smallest map for the player count
    int map_width() const { return width_; }
    Engine& game(int g) { return *games_[g]; }

    // Start new games: games[k] with seeds[k] (every game, in order, when `games` is empty).
    void reset(const std::vector<uint32_t>& seeds, const std::vector<int>& games);
    // One action per game (-1 leaves the game as it is); a finished game must be reset before it moves again.
    void step(const int64_t* actions);
    const std::vector<int64_t>& legal(int g) const { return legal_[g]; }
    // 0 playing, 1 over (FinalTurn or Ended), 2 cut off at max_turns
    int status(int g);
    // Restore game g from Engine::save's bytes (its legal actions are worked out again).
    void load(int g, const std::string& blob);
    // The compact observation of every game's player to move, into [n, ...] buffers.
    void observe(int16_t* tiles, int32_t* self, int8_t* techs, int32_t* opponents);

private:
    void refresh_legal(int g);
    // run job(i) for i in [0, k) on the pool, catching what a game throws; then rethrow the first failure (by job
    // index) as its own type, its message prefixed with the game
    void run_games(int k, const std::function<int(int)>& game_of, const std::function<void(int)>& job);
    EngineSpec spec_;
    int width_ = 0;
    std::vector<std::unique_ptr<Engine>> games_;
    std::vector<std::vector<int64_t>> legal_;
    std::vector<std::exception_ptr> errors_;
    ThreadPool pool_;
};

}  // namespace pg
