// The engine boundary (port of polygym/engine/api.py PyEngine and polygym/engine/game.py Game).
#pragma once

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "codec.hpp"
#include "commands.hpp"
#include "state.hpp"

namespace pg {

struct InvalidCommandError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct IllegalActionError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// STREAM_MAP and STREAM_GAME are no longer drawn (System.Random(seed) gives both, as the reference engine draws them) but
// stay reserved so the other streams keep their numbers.
constexpr int STREAM_MAP = 1, STREAM_GAME = 2, STREAM_TRIBES = 3, STREAM_POLICY = 100;
constexpr int MAX_BOT_COMMANDS_PER_ADVANCE = 50000;

uint32_t derive_seed(uint32_t seed_low32, int stream);

struct EngineSpec {
    std::vector<int> tribes;     // explicit tribes, one per seat (empty with a random pool)
    int random_pool = 0;         // 0 explicit, 1 "random" (all playable), 2 "random_regular"
    int n_players = 2;
    int map_width = 11;          // resolved (already max(width, minimum_map_size))
    int map_preset = MapPreset::Lakes;
    int game_mode = GameMode::Domination;
    std::vector<int> is_agent;   // per seat
    std::vector<int> handicaps;  // per seat (bots: from the difficulty; agents: 0)
    int max_turns = 0;
    int obs_format = 0;          // 0 onehot, 1 compact
};

class Engine {
public:
    explicit Engine(const EngineSpec& spec);

    const EngineSpec& spec() const { return spec_; }
    const ActionCodec& codec() const { return codec_; }
    bool started() const { return started_; }
    GameState& state();
    const std::vector<int>& tribes() const { return tribes_; }

    void reset(uint32_t seed_low32);

    int current_player();
    int turn();
    bool is_terminal();
    bool is_truncated();
    int winner();
    bool is_alive(int pid);
    int score(int pid);
    int stars(int pid);
    void set_handicap(int pid, int handicap);

    const std::vector<uint8_t>& action_mask();
    std::vector<int64_t> legal_actions();
    const std::vector<int64_t>& legal_actions_ref();   // the same, without a copy (valid until the next change)
    Command decode(int action);

    void step(int action);
    void step_bot();
    Command bot_command(int pid);           // pid <= 0: the current player

    // Game.step: validate, record, execute, drain, notify, then Nature's automatic end of turn.
    void step_command(const Command& cmd);

    // Called after every executed command (bots and Nature included), like PyEngine's listeners.
    std::function<void(const Command&)> listener;

    std::string save() const;               // opaque snapshot of the game (and tribes)
    void load(const std::string& blob);

private:
    EngineSpec spec_;
    ActionCodec codec_;
    GameState st_;
    bool started_ = false;
    std::vector<int> tribes_;
    bool mask_valid_ = false;
    std::vector<uint8_t> mask_;
    std::vector<std::pair<int, Command>> legal_;
    std::vector<int64_t> legal_ids_;   // legal_'s action ids, sorted and unique (set with mask_)

    void notify(const Command& cmd);
    void run_nature();
    void advance_bots();
    void invalidate() { mask_valid_ = false; }
};

}  // namespace pg
