#include "vec.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "observation.hpp"
#include "setup.hpp"

namespace pg {

// ---- ThreadPool ------------------------------------------------------------------------------------------------------
ThreadPool::ThreadPool(int threads) : n_threads_(std::max(1, threads)) {
    for (int i = 1; i < n_threads_; ++i) workers_.emplace_back([this] { worker(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
        ++generation_;
    }
    start_cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::drain() {
    const std::function<void(int)>& job = *job_;
    for (int i = next_.fetch_add(1); i < n_; i = next_.fetch_add(1)) job(i);
}

void ThreadPool::run(int n, const std::function<void(int)>& job) {
    if (n <= 0) return;
    if (n_threads_ == 1 || n == 1) {
        for (int i = 0; i < n; ++i) job(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        job_ = &job;
        n_ = n;
        next_.store(0);
        busy_ = static_cast<int>(workers_.size());
        ++generation_;
    }
    start_cv_.notify_all();
    drain();
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return busy_ == 0; });
    job_ = nullptr;
}

void ThreadPool::worker() {
    uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mu_);
            start_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
        }
        drain();
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (--busy_ == 0) done_cv_.notify_one();
        }
    }
}

// ---- VecEngine -------------------------------------------------------------------------------------------------------
VecEngine::VecEngine(const EngineSpec& spec, int n_games, int threads)
    : spec_(spec), width_(std::max(spec.map_width, minimum_map_size(spec.n_players))),
      legal_(std::max(0, n_games)), errors_(std::max(0, n_games)),
      pool_(std::max(1, std::min(threads, std::max(1, n_games)))) {
    if (n_games < 1) throw std::invalid_argument("VecEngine needs at least one game");
    games_.reserve(n_games);
    for (int g = 0; g < n_games; ++g) games_.push_back(std::make_unique<Engine>(spec));
}

void VecEngine::refresh_legal(int g) {
    Engine& e = *games_[g];
    if (e.is_terminal() || e.is_truncated())
        legal_[g].clear();
    else
        legal_[g] = e.legal_actions_ref();
}

void VecEngine::run_games(int k, const std::function<int(int)>& game_of, const std::function<void(int)>& job) {
    pool_.run(k, [&](int i) {
        try {
            job(i);
        } catch (...) {
            errors_[i] = std::current_exception();
        }
    });
    for (int i = 0; i < k; ++i) {
        if (!errors_[i]) continue;
        std::exception_ptr err = errors_[i];
        for (auto& e : errors_) e = nullptr;
        const std::string where = "game " + std::to_string(game_of(i)) + ": ";
        try {
            std::rethrow_exception(err);
        } catch (const IllegalActionError& ex) {
            throw IllegalActionError(where + ex.what());
        } catch (const InvalidCommandError& ex) {
            throw InvalidCommandError(where + ex.what());
        } catch (const std::invalid_argument& ex) {
            throw std::invalid_argument(where + ex.what());
        } catch (const std::exception& ex) {
            throw std::runtime_error(where + ex.what());
        } catch (...) {
            throw std::runtime_error(where + "unknown error");
        }
    }
}

void VecEngine::reset(const std::vector<uint32_t>& seeds, const std::vector<int>& games) {
    const bool all = games.empty();
    const int k = all ? n() : static_cast<int>(games.size());
    if (static_cast<int>(seeds.size()) != k) throw std::invalid_argument("one seed per game to reset");
    std::vector<uint8_t> named(n(), 0);
    for (int i = 0; i < k; ++i) {
        const int g = all ? i : games[i];
        if (g < 0 || g >= n()) throw std::invalid_argument("no game " + std::to_string(g));
        if (named[g]) throw std::invalid_argument("game " + std::to_string(g) + " is named twice");
        named[g] = 1;
    }
    auto game_of = [&](int i) { return all ? i : games[i]; };
    run_games(k, game_of, [&](int i) {
        const int g = game_of(i);
        games_[g]->reset(seeds[i]);
        refresh_legal(g);
    });
}

void VecEngine::step(const int64_t* actions) {
    run_games(n(), [](int g) { return g; }, [&](int g) {
        const int64_t a = actions[g];
        if (a < 0) return;
        if (a > INT32_MAX) throw IllegalActionError("action " + std::to_string(a) + " is not legal now");
        games_[g]->step(static_cast<int>(a));
        refresh_legal(g);
    });
}

void VecEngine::load(int g, const std::string& blob) {
    if (g < 0 || g >= n()) throw std::invalid_argument("no game " + std::to_string(g));
    games_[g]->load(blob);
    refresh_legal(g);
}

int VecEngine::status(int g) {
    Engine& e = *games_[g];
    if (!e.started()) return 1;
    if (e.is_terminal()) return 1;
    if (e.is_truncated()) return 2;
    return 0;
}

void VecEngine::observe(int16_t* tiles, int32_t* self, int8_t* techs, int32_t* opponents) {
    const int np = spec_.n_players;
    const int W = width_, H = width_;
    const size_t tiles_n = size_t(COMPACT_PLANES) * H * W, opp_n = size_t(std::max(1, np - 1)) * COMPACT_OPPONENT_FEATURES;
    run_games(n(), [](int g) { return g; }, [&](int g) {
        Engine& e = *games_[g];
        int16_t* t = tiles + tiles_n * g;
        int32_t* s = self + size_t(COMPACT_SELF) * g;
        int8_t* k = techs + size_t(TechType::kMembers) * g;
        int32_t* o = opponents + opp_n * g;
        std::memset(t, 0, tiles_n * sizeof(int16_t));
        std::memset(s, 0, size_t(COMPACT_SELF) * sizeof(int32_t));
        std::memset(k, 0, size_t(TechType::kMembers));
        std::memset(o, 0, opp_n * sizeof(int32_t));
        if (!e.started()) return;
        GameState& st = e.state();
        if (st.width != W || st.height != H) throw std::logic_error("a game's map is not the batch's size");
        encode_compact(st, st.current_player().id, np, t, s, k, o);
    });
}

}  // namespace pg
