// Port of polygym/engine/api.py (PyEngine) and polygym/engine/game.py (Game).
#include "engine.hpp"
#include "profile.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <type_traits>

#include "actions.hpp"
#include "bot.hpp"
#include "rules.hpp"
#include "setup.hpp"

namespace pg {

uint32_t derive_seed(uint32_t seed_low32, int stream) {
    return XXHash(seed_low32).hash({stream}) & 0x7FFFFFFFu;
}

Engine::Engine(const EngineSpec& spec) : spec_(spec), codec_(spec.map_width) {}

GameState& Engine::state() {
    if (!started_) throw std::runtime_error("call reset(seed) first");
    return st_;
}

void Engine::reset(uint32_t seed_low32) {
    std::vector<int> tribes;
    if (spec_.random_pool != 0) {
        std::vector<int> pool;
        for (int t = 2; t < TribeType::kCount; ++t) {
            if (spec_.random_pool == 2 && (t == TribeType::Aquarion || t == TribeType::Elyrion ||
                                           t == TribeType::Polaris || t == TribeType::Cymanti))
                continue;
            pool.push_back(t);
        }
        XXHash h(derive_seed(seed_low32, STREAM_TRIBES));
        int n = static_cast<int>(pool.size());
        for (int i = 0; i < n - 1; ++i) {
            int j = h.range_int(i, n, {i});
            std::swap(pool[i], pool[j]);
        }
        tribes.assign(pool.begin(), pool.begin() + spec_.n_players);
    } else {
        tribes = spec_.tribes;
    }
    GameSettings settings;
    settings.game_mode = spec_.game_mode;
    settings.map_preset = spec_.map_preset;
    settings.map_width = spec_.map_width;
    settings.rules = GameRules::preset(spec_.game_mode);
    // the reference engine's seeding (reset.rs): the same seed and tribes give its game
    st_ = create_game_from_seed(tribes, static_cast<int32_t>(seed_low32), settings);
    st_.units.reserve(1024);
    started_ = true;
    for (int pid = 1; pid <= spec_.n_players; ++pid) {
        Player* p = st_.player(pid);
        p->handicap = spec_.handicaps[pid - 1];
        p->auto_play = !spec_.is_agent[pid - 1];
    }
    tribes_ = tribes;
    invalidate();
    advance_bots();
}

int Engine::current_player() { return state().current_player().id; }
int Engine::turn() { return state().current_turn; }
bool Engine::is_terminal() {
    int s = state().state;
    return s == GameStateState::FinalTurn || s == GameStateState::Ended;
}
bool Engine::is_truncated() { return !is_terminal() && spec_.max_turns > 0 && turn() >= spec_.max_turns; }
int Engine::winner() { return state().has_winner ? st_.winner_id : 0; }
bool Engine::is_alive(int pid) { return R::is_alive(state(), *st_.player(pid)); }
int Engine::score(int pid) { return state().player(pid)->score; }
int Engine::stars(int pid) { return state().player(pid)->currency; }
void Engine::set_handicap(int pid, int handicap) {
    state().player(pid)->handicap = handicap;
    invalidate();
}

const std::vector<uint8_t>& Engine::action_mask() {
    PG_PROF("Engine::action_mask");
    GameState& st = state();
    if (!mask_valid_) {
        if (mask_.size() != static_cast<size_t>(codec_.n())) mask_.assign(codec_.n(), 0);
        for (const auto& lc : legal_) mask_[lc.first] = 0;   // clear only what the previous mask set
        legal_.clear();
        legal_ids_.clear();
        if (!is_terminal()) {
            legal_ = codec_.legal(st);
            legal_ids_.reserve(legal_.size());
            for (const auto& lc : legal_) {
                mask_[lc.first] = 1;
                legal_ids_.push_back(lc.first);
            }
            std::sort(legal_ids_.begin(), legal_ids_.end());
            legal_ids_.erase(std::unique(legal_ids_.begin(), legal_ids_.end()), legal_ids_.end());
        }
        mask_valid_ = true;
    }
    return mask_;
}

std::vector<int64_t> Engine::legal_actions() {
    PG_PROF("Engine::legal_actions");
    action_mask();
    return legal_ids_;
}

const std::vector<int64_t>& Engine::legal_actions_ref() {
    action_mask();
    return legal_ids_;
}

Command Engine::decode(int action) { return codec_.decode(action, state()); }

void Engine::notify(const Command& cmd) {
    if (listener) listener(cmd);
}

void Engine::run_nature() {
    while (!is_terminal() && st_.current_player().id == NATURE_PLAYER_ID) {
        Command cmd = Command::end_turn(NATURE_PLAYER_ID);
        st_.command_count += 1;
        st_.current_command += 1;
        C::execute(st_, cmd);
        A::drain(st_);
        notify(cmd);
    }
}

void Engine::step_command(const Command& cmd) {
    PG_PROF("Engine::step_command");
    std::string err;
    std::vector<XY> move_path;
    if (!C::is_valid(st_, cmd, &err, &move_path)) throw InvalidCommandError(err);
    st_.command_count += 1;
    st_.current_command += 1;
    A::push(st_, A::run_deferred(cmd.pid));   // only queued: the state the path was found on is unchanged
    C::execute(st_, cmd, cmd.type == CommandType::Move ? &move_path : nullptr);
    A::drain(st_);
    notify(cmd);
    run_nature();
}

void Engine::advance_bots() {
    int n = 0;
    while (!is_terminal() && !is_truncated()) {
        int pid = st_.current_player().id;
        if (pid == NATURE_PLAYER_ID || spec_.is_agent[pid - 1]) break;
        step_command(B::bot_command(st_, st_.current_player()));
        ++n;
        if (n > MAX_BOT_COMMANDS_PER_ADVANCE) throw std::runtime_error("bots did not end their turns");
    }
    invalidate();
}

void Engine::step(int action) {
    if (is_terminal()) throw IllegalActionError("the game is over");
    const std::vector<uint8_t>& m = action_mask();
    if (!(action >= 0 && action < codec_.n() && m[action]))
        throw IllegalActionError("action " + std::to_string(action) + " is not legal now");
    // dict(legal): the last command with this action id wins
    const Command* cmd = nullptr;
    for (const auto& lc : legal_)
        if (lc.first == action) cmd = &lc.second;
    Command c = *cmd;
    step_command(c);
    invalidate();
    advance_bots();
}

void Engine::step_bot() {
    if (is_terminal()) throw IllegalActionError("the game is over");
    step_command(B::bot_command(st_, st_.current_player()));
    invalidate();
    advance_bots();
}

Command Engine::bot_command(int pid) {
    GameState& st = state();
    Player& p = pid > 0 ? *st.player(pid) : st.current_player();
    Command c = B::bot_command(st, p);
    return c;
}

// =================================================================================================
// Snapshots: a field-by-field binary encoding (deterministic: no struct padding is written).
// =================================================================================================
namespace {
struct Writer {
    std::string out;
    template <class T>
    typename std::enable_if<std::is_arithmetic<T>::value>::type operator()(const T& v) {
        out.append(reinterpret_cast<const char*>(&v), sizeof(T));
    }
};
struct Reader {
    const std::string& in;
    size_t pos = 0;
    template <class T>
    typename std::enable_if<std::is_arithmetic<T>::value>::type operator()(T& v) {
        if (pos + sizeof(T) > in.size()) throw std::runtime_error("truncated snapshot");
        std::memcpy(&v, in.data() + pos, sizeof(T));
        pos += sizeof(T);
    }
};

template <class V, class S> void visit_xy(V& v, S& x) { v(x.x); v(x.y); }

template <class V, class I> void visit_improvement(V& v, I& i) {
    v(i.type); v(i.owner); v(i.founder); v(i.level); v(i.founded); v(i.xp); v(i.population); v(i.production);
    v(i.base_score); v(i.border_size); v(i.upgrade); v(i.connected_to_capital_of);
    for (auto& c : i.reward_counts) v(c);
    v(i.effects);
}

template <class V, class T> void visit_tile(V& v, T& t) {
    v(t.x); v(t.y); v(t.terrain); v(t.climate); v(t.skin); v(t.effects); v(t.altitude); v(t.owner); v(t.capital_of);
    v(t.explorers); visit_xy(v, t.ruling_city); v(t.has_imp); visit_improvement(v, t.imp); v(t.resource); v(t.unit);
    v(t.has_road); v(t.has_route); v(t.had_route); v(t.continent); v(t.bridge_horizontal);
    v(t.last_population_check); v(t.available_population);
}

template <class V, class U> void visit_unit(V& v, U& u) {
    v(u.id); v(u.owner); v(u.type); visit_xy(v, u.coordinates); visit_xy(v, u.home); v(u.health);
    v(u.promotion_level); v(u.xp); v(u.moved); v(u.attacked); v(u.is_temporary_explorer); v(u.direction);
    v(u.created_turn); v(u.effects); v(u.leader); v(u.follower); v(u.passenger);
    visit_xy(v, u.previous_turn_end_coordinates);
}

template <class V, class P> void visit_player(V& v, P& p) {
    v(p.id); v(p.tribe); v(p.auto_play); visit_xy(v, p.start_tile); v(p.climate); v(p.skin); v(p.handicap);
    v(p.resigned_turn); v(p.n_tech);
    for (auto& t : p.available_tech) v(t);
    v(p.tech_bits); v(p.n_tasks);
    for (auto& t : p.tasks) { v(t.type); v(t.started); v(t.completed); v(t.counter); }
    v(p.n_known);
    for (auto& k : p.known_players) v(k);
    v(p.built_unique);
    for (auto& r : p.relations) {
        v(r.state); v(r.last_attack_turn); v(r.embassy_level); v(r.last_peace_broken_turn); v(r.first_meet);
        v(r.embassy_build_turn); v(r.previous_attack_turn); v(r.present);
    }
    v(p.n_messages);
    for (auto& m : p.messages) { v(m.type); v(m.sender); }
    v(p.currency); v(p.score); v(p.end_score); v(p.cities); v(p.kills); v(p.casualties); v(p.wipe_outs);
    v(p.killer_id); v(p.killed_turn); v(p.resigned_at_command_index); v(p.wiped_at_command_index);
    auto& o = p.opinion;
    v(o.exists); v(o.has_clean_at); v(o.clean_at_command); v(o.clean_at_stack); v(o.n);
    for (auto& x : o.order) v(x);
    for (auto& s : o.op) {
        v(s.total);
        for (auto& r : s.reasons) v(r);
        for (auto& h : s.has_reason) v(h);
    }
    for (auto& x : o.present) v(x);
}

template <class V, class S> void visit_settings(V& v, S& s) {
    v(s.game_mode); v(s.game_type); v(s.map_preset); v(s.map_width); v(s.difficulty);
    v(s.rules.turn_limit); v(s.rules.score_limit); v(s.rules.win_by_capital); v(s.rules.win_by_extermination);
    v(s.rules.allow_mirror_pick); v(s.rules.allow_special_tribes); v(s.rules.allow_tech_sharing);
    v(s.rules.death_condition);
}

template <class V, class Vec, class F> void visit_vec(V& v, Vec& vec, F f, bool reading) {
    uint32_t n = static_cast<uint32_t>(vec.size());
    v(n);
    if (reading) vec.resize(n);
    for (auto& x : vec) f(x);
}

// An action left on the stack by a pending choice (it runs after the answer).
template <class V> void visit_action(V& v, Action& a, bool reading) {
    uint8_t kind = static_cast<uint8_t>(a.kind);
    v(kind);
    if (reading) a.kind = static_cast<AK>(kind);
    v(a.pid); visit_xy(v, a.a); visit_xy(v, a.b); v(a.i0); v(a.i1); v(a.i2); v(a.f0); v(a.f1);
    visit_vec(v, a.path, [&](XY& p) { visit_xy(v, p); }, reading);
    visit_vec(v, a.ids, [&](int32_t& x) { v(x); }, reading);
}

constexpr uint32_t SNAPSHOT_MAGIC = 0x50474332;   // "PGC2": with the paused action stack
}  // namespace

std::string Engine::save() const {
    if (!started_) throw std::runtime_error("call reset(seed) first");
    Writer w;
    GameState& st = const_cast<GameState&>(st_);
    uint32_t magic = SNAPSHOT_MAGIC;
    w(magic);
    w(st.version); w(st.seed); w(st.random_hash.seed); w(st.current_turn); w(st.current_player_index);
    w(st.current_unit_id); w(st.state);
    visit_settings(w, st.settings);
    w(st.width); w(st.height);
    visit_vec(w, st.tiles, [&](Tile& t) { visit_tile(w, t); }, false);
    visit_vec(w, st.players, [&](Player& p) { visit_player(w, p); }, false);
    visit_vec(w, st.units, [&](Unit& u) { visit_unit(w, u); }, false);
    w(st.current_command); w(st.command_count);
    visit_vec(w, st.pending_triggers, [&](CommandTrigger& t) {
        w(t.player_id); w(t.type); visit_xy(w, t.coordinates); w(t.opponent_id);
    }, false);
    w(st.flag_update_routes); w(st.winner_id); w(st.has_winner);
    visit_vec(w, st.action_stack, [&](Action& a) { visit_action(w, a, false); }, false);
    std::vector<int> tribes = tribes_;
    visit_vec(w, tribes, [&](int& t) { w(t); }, false);
    return w.out;
}

void Engine::load(const std::string& blob) {
    Reader r{blob};
    GameState st;
    uint32_t magic = 0;
    r(magic);
    if (magic != SNAPSHOT_MAGIC) throw std::runtime_error("not a C++ engine snapshot of this version");
    r(st.version); r(st.seed); r(st.random_hash.seed); r(st.current_turn); r(st.current_player_index);
    r(st.current_unit_id); r(st.state);
    visit_settings(r, st.settings);
    r(st.width); r(st.height);
    visit_vec(r, st.tiles, [&](Tile& t) { visit_tile(r, t); }, true);
    visit_vec(r, st.players, [&](Player& p) { visit_player(r, p); }, true);
    visit_vec(r, st.units, [&](Unit& u) { visit_unit(r, u); }, true);
    r(st.current_command); r(st.command_count);
    visit_vec(r, st.pending_triggers, [&](CommandTrigger& t) {
        r(t.player_id); r(t.type); visit_xy(r, t.coordinates); r(t.opponent_id);
    }, true);
    r(st.flag_update_routes); r(st.winner_id); r(st.has_winner);
    visit_vec(r, st.action_stack, [&](Action& a) { visit_action(r, a, true); }, true);
    std::vector<int> tribes;
    visit_vec(r, tribes, [&](int& t) { r(t); }, true);
    st.reindex_players();
    st.units.reserve(std::max<size_t>(1024, st.units.size() * 2));
    st_ = std::move(st);
    tribes_ = tribes;
    started_ = true;
    invalidate();
}

}  // namespace pg
