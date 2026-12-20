// pybind11 module `polygym._core`: the C++ engine behind polygym.engine.cpp_backend.CppEngine.
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>

#include "engine.hpp"
#include "legal.hpp"
#include "vec.hpp"
#include "gamedata.hpp"
#include "observation.hpp"
#include "rules.hpp"

namespace py = pybind11;
using namespace pg;

namespace {

// A new C-contiguous NumPy array straight from NumPy's C API (pybind11's array_t constructor builds shape and stride
// vectors on every call, which was most of the cost of a small observation). Zero-filled when `zero`.
template <class T>
py::array new_array(int nd, const Py_intptr_t* dims, bool zero) {
    auto& api = py::detail::npy_api::get();
    PyObject* descr = api.PyArray_DescrFromType_(py::detail::npy_format_descriptor<T>::value);   // a new reference
    if (descr == nullptr) throw py::error_already_set();
    // PyArray_NewFromDescr takes the descriptor's reference, also when it fails
    PyObject* a = api.PyArray_NewFromDescr_(api.PyArray_Type_, descr, nd, dims, nullptr, nullptr, 0, nullptr);
    if (a == nullptr) throw py::error_already_set();
    py::array arr = py::reinterpret_steal<py::array>(a);
    if (zero) {
        size_t bytes = sizeof(T);
        for (int i = 0; i < nd; ++i) bytes *= static_cast<size_t>(dims[i]);
        std::memset(arr.mutable_data(), 0, bytes);
    }
    return arr;
}

// Store value under an interned key made once (never freed: it must outlive the interpreter's own teardown).
void set_item(py::dict& d, const char* name, PyObject*& cache, const py::handle& value) {
    if (cache == nullptr) {
        cache = PyUnicode_InternFromString(name);
        if (cache == nullptr) throw py::error_already_set();
    }
    if (PyDict_SetItem(d.ptr(), cache, value.ptr()) != 0) throw py::error_already_set();
}
#define PG_SET_ITEM(d, name, value)                  \
    do {                                             \
        static PyObject* pg_key_cache = nullptr;     \
        static const char* const pg_key = name;      \
        set_item(d, pg_key, pg_key_cache, value);    \
    } while (0)

py::tuple command_tuple(const Command& c) {
    return py::make_tuple(c.type, c.pid, c.unit_id, int(c.a.x), int(c.a.y), int(c.b.x), int(c.b.y), c.arg, c.accepted);
}

py::object xy_obj(XY c) {
    if (c.null()) return py::none();
    return py::make_tuple(int(c.x), int(c.y));
}

py::list bits_list(uint32_t mask, int count) {
    py::list out;
    for (int i = 0; i < count; ++i)
        if ((mask >> i) & 1u) out.append(i);
    return out;
}

py::dict unit_dict(const GameState& st, const Unit& u) {
    py::dict d;
    d["id"] = u.id;
    d["owner"] = u.owner;
    d["type"] = u.type;
    d["coordinates"] = xy_obj(u.coordinates);
    d["home"] = xy_obj(u.home);
    d["health"] = u.health;
    d["promotion_level"] = u.promotion_level;
    d["xp"] = u.xp;
    d["moved"] = u.moved;
    d["attacked"] = u.attacked;
    d["direction"] = int(u.direction);
    d["created_turn"] = u.created_turn;
    d["effects"] = bits_list(u.effects, UnitEffect::kCount);
    d["leader"] = u.leader;
    d["follower"] = u.follower;
    d["passenger"] = u.passenger >= 0 ? py::object(unit_dict(st, st.units[u.passenger])) : py::object(py::none());
    d["previous_turn_end_coordinates"] = xy_obj(u.previous_turn_end_coordinates);
    d["is_temporary_explorer"] = u.is_temporary_explorer;
    return d;
}

py::dict dump_state(const GameState& st) {
    py::dict d;
    d["version"] = st.version;
    d["seed"] = st.seed;
    d["current_turn"] = st.current_turn;
    d["current_player_index"] = st.current_player_index;
    d["current_unit_id"] = st.current_unit_id;
    d["state"] = st.state;
    py::dict s;
    s["game_mode"] = st.settings.game_mode;
    s["game_type"] = st.settings.game_type;
    s["map_preset"] = st.settings.map_preset;
    s["map_width"] = st.settings.map_width;
    s["difficulty"] = st.settings.difficulty;
    const GameRules& r = st.settings.rules;
    py::dict rules;
    rules["turn_limit"] = r.turn_limit;
    rules["score_limit"] = r.score_limit;
    rules["win_by_capital"] = r.win_by_capital;
    rules["win_by_extermination"] = r.win_by_extermination;
    rules["allow_mirror_pick"] = r.allow_mirror_pick;
    rules["allow_special_tribes"] = r.allow_special_tribes;
    rules["allow_tech_sharing"] = r.allow_tech_sharing;
    rules["death_condition"] = r.death_condition;
    s["rules"] = rules;
    d["settings"] = s;
    d["width"] = st.width;
    d["height"] = st.height;
    py::list tiles;
    for (const auto& t : st.tiles) {
        py::dict td;
        td["x"] = int(t.x);
        td["y"] = int(t.y);
        td["terrain"] = t.terrain;
        td["climate"] = t.climate;
        td["skin"] = t.skin;
        td["effects"] = bits_list(t.effects, TileEffect::kCount);
        td["altitude"] = int(t.altitude);
        td["owner"] = t.owner;
        td["capital_of"] = t.capital_of;
        td["explorers"] = bits_list(t.explorers, 32);
        td["ruling_city"] = xy_obj(t.ruling_city);
        if (t.has_imp) {
            const Improvement& i = t.imp;
            py::dict id;
            id["type"] = i.type;
            id["owner"] = i.owner;
            id["founder"] = i.founder;
            id["level"] = i.level;
            id["founded"] = i.founded;
            id["xp"] = i.xp;
            id["population"] = i.population;
            id["production"] = i.production;
            id["base_score"] = i.base_score;
            id["border_size"] = i.border_size;
            id["upgrade"] = i.upgrade;
            id["connected_to_capital_of"] = i.connected_to_capital_of;
            py::list rewards;
            for (int k = 0; k < CityReward::kCount; ++k)
                for (int n = 0; n < i.reward_counts[k]; ++n) rewards.append(k);
            id["rewards"] = rewards;
            id["effects"] = bits_list(i.effects, ImprovementEffect::kCount);
            td["improvement"] = id;
        } else {
            td["improvement"] = py::none();
        }
        td["resource"] = t.resource ? py::object(py::int_(t.resource)) : py::object(py::none());
        td["unit"] = t.unit >= 0 ? py::object(unit_dict(st, st.units[t.unit])) : py::object(py::none());
        td["has_road"] = t.has_road;
        td["has_route"] = t.has_route;
        td["had_route"] = t.had_route;
        td["continent"] = t.continent;
        td["bridge_horizontal"] = t.bridge_horizontal;
        td["last_population_check"] = t.last_population_check;
        td["available_population"] = t.available_population;
        tiles.append(td);
    }
    d["tiles"] = tiles;
    py::list players;
    for (const auto& p : st.players) {
        py::dict pd;
        pd["id"] = p.id;
        pd["tribe"] = p.tribe;
        pd["auto_play"] = p.auto_play;
        pd["start_tile"] = xy_obj(p.start_tile);
        pd["climate"] = p.climate;
        pd["skin"] = p.skin;
        pd["handicap"] = p.handicap;
        pd["resigned_turn"] = p.resigned_turn;
        py::list techs;
        for (int k = 0; k < p.n_tech; ++k) techs.append(int(p.available_tech[k]));
        pd["available_tech"] = techs;
        py::list tasks;
        for (int k = 0; k < p.n_tasks; ++k)
            tasks.append(py::make_tuple(p.tasks[k].type, p.tasks[k].started, p.tasks[k].completed, p.tasks[k].counter));
        pd["tasks"] = tasks;
        py::list known;
        for (int k = 0; k < p.n_known; ++k) known.append(int(p.known_players[k]));
        pd["known_players"] = known;
        py::list uniq;
        for (int k = 0; k < 64; ++k)
            if ((p.built_unique >> k) & 1u) uniq.append(k);
        pd["built_unique_improvements"] = uniq;
        py::dict rels;
        for (int sl = 0; sl < PLAYER_SLOTS; ++sl) {
            const DiplomacyRelation& rr = p.relations[sl];
            if (!rr.present) continue;
            rels[py::int_(slot_player(sl))] = py::make_tuple(rr.state, rr.last_attack_turn, rr.embassy_level,
                                                             rr.last_peace_broken_turn, rr.first_meet,
                                                             rr.embassy_build_turn, rr.previous_attack_turn);
        }
        pd["relations"] = rels;
        py::list msgs;
        for (int k = 0; k < p.n_messages; ++k) msgs.append(py::make_tuple(p.messages[k].type, p.messages[k].sender));
        pd["messages"] = msgs;
        pd["currency"] = p.currency;
        pd["score"] = p.score;
        pd["end_score"] = p.end_score;
        pd["cities"] = p.cities;
        pd["kills"] = p.kills;
        pd["casualties"] = p.casualties;
        pd["wipe_outs"] = p.wipe_outs;
        pd["killer_id"] = p.killer_id;
        pd["killed_turn"] = p.killed_turn;
        pd["resigned_at_command_index"] = p.resigned_at_command_index;
        pd["wiped_at_command_index"] = p.wiped_at_command_index;
        if (p.opinion.exists) {
            py::dict od;
            od["clean_at"] = p.opinion.has_clean_at
                                 ? py::object(py::make_tuple(p.opinion.clean_at_command, p.opinion.clean_at_stack))
                                 : py::object(py::none());
            py::list ops;
            for (int k = 0; k < p.opinion.n; ++k) {
                int sl = p.opinion.order[k];
                const OpinionState& os = p.opinion.op[sl];
                py::list reasons;
                for (int q = 0; q < OPINION_KINDS; ++q)
                    reasons.append(os.has_reason[q] ? py::object(py::float_(os.reasons[q])) : py::object(py::none()));
                ops.append(py::make_tuple(slot_player(sl), os.total, reasons));
            }
            od["opinions"] = ops;
            pd["opinion_manager"] = od;
        } else {
            pd["opinion_manager"] = py::none();
        }
        players.append(pd);
    }
    d["players"] = players;
    d["current_command"] = st.current_command;
    d["command_count"] = st.command_count;
    py::list trig;
    for (const auto& t : st.pending_triggers)
        trig.append(py::make_tuple(t.player_id, t.type, xy_obj(t.coordinates), t.opponent_id));
    d["pending_triggers"] = trig;
    d["flag_update_routes"] = st.flag_update_routes;
    d["winner_id"] = st.has_winner ? py::object(py::int_(st.winner_id)) : py::object(py::none());
    return d;
}

EngineSpec make_spec(py::dict cfg) {
    EngineSpec s;
    s.tribes = cfg["tribes"].cast<std::vector<int>>();
    s.random_pool = cfg["random_pool"].cast<int>();
    s.n_players = cfg["n_players"].cast<int>();
    s.map_width = cfg["map_width"].cast<int>();
    s.map_preset = cfg["map_preset"].cast<int>();
    s.game_mode = cfg["game_mode"].cast<int>();
    s.is_agent = cfg["is_agent"].cast<std::vector<int>>();
    s.handicaps = cfg["handicaps"].cast<std::vector<int>>();
    s.max_turns = cfg["max_turns"].cast<int>();
    s.obs_format = cfg["obs_format"].cast<int>();
    return s;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ engine for PolyGym (see polygym/engine/cpp_backend.py)";
    py::register_exception<IllegalActionError>(m, "IllegalActionError", PyExc_ValueError);
    py::register_exception<InvalidCommandError>(m, "InvalidCommandError", PyExc_Exception);

    m.def("derive_seed", [](uint32_t seed_low32, int stream) { return derive_seed(seed_low32, stream); });
    // Testing aid: check every fast legal-command enumeration against the validate-everything reference.
    m.def("set_legal_check", [](bool on) { pg::L::set_reference_check(on); });
    m.def("onehot_map_channels", &onehot_map_channels);
    m.def("onehot_global_size", &onehot_global_size);

    // Many games of one configuration stepped together on several threads (see vec.hpp).
    py::class_<VecEngine>(m, "VecEngine")
        .def(py::init([](py::dict cfg, int n_games, int threads) { return new VecEngine(make_spec(cfg), n_games, threads); }),
             py::arg("config"), py::arg("n_games"), py::arg("threads") = 1)
        .def_property_readonly("n", &VecEngine::n)
        .def_property_readonly("threads", &VecEngine::threads)
        .def_property_readonly("num_actions", [](VecEngine& v) { return v.game(0).codec().n(); })
        .def("reset", [](VecEngine& v, std::vector<uint32_t> seeds, std::vector<int> games) {
                 py::gil_scoped_release release;
                 v.reset(seeds, games);
             },
             py::arg("seeds"), py::arg("games") = std::vector<int>())
        .def("step", [](VecEngine& v, py::array_t<int64_t, py::array::c_style | py::array::forcecast> actions) {
            if (actions.ndim() != 1 || actions.shape(0) != v.n())
                throw std::invalid_argument("step needs one action per game");
            const int64_t* a = actions.data();
            py::gil_scoped_release release;
            v.step(a);
        })
        .def("legal_actions", [](VecEngine& v) {
            const int n = v.n();
            py::array_t<int64_t> offsets(n + 1);
            int64_t* off = offsets.mutable_data();
            off[0] = 0;
            for (int g = 0; g < n; ++g) off[g + 1] = off[g] + static_cast<int64_t>(v.legal(g).size());
            py::array_t<int64_t> flat(static_cast<py::ssize_t>(off[n]));
            int64_t* f = flat.mutable_data();
            for (int g = 0; g < n; ++g) {
                const auto& l = v.legal(g);
                if (!l.empty()) std::memcpy(f + off[g], l.data(), l.size() * sizeof(int64_t));
            }
            return py::make_tuple(offsets, flat);
        })
        .def("status", [](VecEngine& v) {
            py::array_t<int8_t> out(v.n());
            int8_t* o = out.mutable_data();
            for (int g = 0; g < v.n(); ++g) o[g] = static_cast<int8_t>(v.status(g));
            return out;
        })
        .def("current_players", [](VecEngine& v) {
            py::array_t<int32_t> out(v.n());
            int32_t* o = out.mutable_data();
            for (int g = 0; g < v.n(); ++g) o[g] = v.game(g).started() ? v.game(g).current_player() : 0;
            return out;
        })
        .def("turns", [](VecEngine& v) {
            py::array_t<int32_t> out(v.n());
            int32_t* o = out.mutable_data();
            for (int g = 0; g < v.n(); ++g) o[g] = v.game(g).started() ? v.game(g).turn() : 0;
            return out;
        })
        .def("winners", [](VecEngine& v) {
            py::array_t<int32_t> out(v.n());
            int32_t* o = out.mutable_data();
            for (int g = 0; g < v.n(); ++g) o[g] = v.game(g).started() ? v.game(g).winner() : 0;
            return out;
        })
        .def("scores", [](VecEngine& v) {
            const int np = v.spec().n_players;
            py::array_t<int32_t> out({v.n(), np});
            int32_t* o = out.mutable_data();
            for (int g = 0; g < v.n(); ++g)
                for (int k = 0; k < np; ++k) o[g * np + k] = v.game(g).started() ? v.game(g).score(k + 1) : 0;
            return out;
        })
        .def("observe", [](VecEngine& v) {
            const int n = v.n(), np = v.spec().n_players, W = v.map_width();
            const int opp_rows = std::max(1, np - 1);
            py::array_t<int16_t> tiles({n, COMPACT_PLANES, W, W});
            py::array_t<int32_t> self({n, COMPACT_SELF});
            py::array_t<int8_t> techs({n, static_cast<int>(TechType::kMembers)});
            py::array_t<int32_t> opps({n, opp_rows, COMPACT_OPPONENT_FEATURES});
            int16_t* t = tiles.mutable_data();
            int32_t* s = self.mutable_data();
            int8_t* k = techs.mutable_data();
            int32_t* o = opps.mutable_data();
            {
                py::gil_scoped_release release;
                v.observe(t, s, k, o);
            }
            py::dict out;
            out["tiles"] = tiles;
            out["self"] = self;
            out["techs"] = techs;
            out["opponents"] = opps;
            return out;
        })
        .def("save", [](VecEngine& v, int g) { return py::bytes(v.game(g).save()); })
        .def("load", [](VecEngine& v, int g, py::bytes blob) { v.load(g, std::string(blob)); });

    py::class_<Engine>(m, "Engine")
        .def(py::init([](py::dict cfg) { return new Engine(make_spec(cfg)); }))
        .def_property_readonly("num_actions", [](Engine& e) { return e.codec().n(); })
        .def("action_blocks", [](Engine& e) {
            py::list out;
            for (const auto& b : e.codec().blocks()) out.append(py::make_tuple(b.name, b.start, b.size));
            return out;
        })
        .def("reset", [](Engine& e, uint32_t seed) { e.reset(seed); })
        .def("tribes", [](Engine& e) { return e.tribes(); })
        .def("current_player", &Engine::current_player)
        .def("turn", &Engine::turn)
        .def("is_terminal", &Engine::is_terminal)
        .def("is_truncated", &Engine::is_truncated)
        .def("winner", &Engine::winner)
        .def("is_alive", &Engine::is_alive)
        .def("score", &Engine::score)
        .def("stars", &Engine::stars)
        .def("set_handicap", &Engine::set_handicap)
        .def("action_mask", [](Engine& e) {
            const std::vector<uint8_t>& m = e.action_mask();
            const Py_intptr_t dims[1] = {static_cast<Py_intptr_t>(m.size())};
            py::array out = new_array<bool>(1, dims, false);
            std::memcpy(out.mutable_data(), m.data(), m.size());
            return out;
        })
        .def("legal_actions", [](Engine& e) {
            const std::vector<int64_t>& v = e.legal_actions_ref();
            const Py_intptr_t dims[1] = {static_cast<Py_intptr_t>(v.size())};
            py::array out = new_array<int64_t>(1, dims, false);
            if (!v.empty()) std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(int64_t));
            return out;
        })
        .def("legal_commands", [](Engine& e) {
            e.action_mask();
            py::list out;
            for (const auto& c : pg::L::legal_commands(e.state())) out.append(command_tuple(c));
            return out;
        })
        .def("decode", [](Engine& e, int a) { return command_tuple(e.decode(a)); })
        .def("step", [](Engine& e, int a) { e.step(a); })
        .def("step_bot", &Engine::step_bot)
        .def("bot_command", [](Engine& e, int pid) { return command_tuple(e.bot_command(pid)); })
        .def("set_listener", [](Engine& e, py::object fn) {
            if (fn.is_none()) {
                e.listener = nullptr;
            } else {
                e.listener = [fn](const Command& c) {
                    py::gil_scoped_acquire g;
                    fn(command_tuple(c));
                };
            }
        })
        .def("observe", [](Engine& e, int pid) {
            GameState& st = e.state();
            int n = e.spec().n_players;
            int W = st.width, H = st.height;
            py::dict out;
            if (e.spec().obs_format == 0) {
                int Cn = onehot_map_channels(n);
                const Py_intptr_t map_dims[3] = {H, W, Cn};
                const Py_intptr_t glob_dims[1] = {onehot_global_size(n)};
                py::array map = new_array<float>(3, map_dims, true);
                py::array glob = new_array<float>(1, glob_dims, true);
                encode_onehot(st, pid, n, static_cast<float*>(map.mutable_data()), static_cast<float*>(glob.mutable_data()));
                PG_SET_ITEM(out, "map", map);
                PG_SET_ITEM(out, "global", glob);
            } else {
                int opp_rows = std::max(1, n - 1);
                const Py_intptr_t tiles_dims[3] = {COMPACT_PLANES, H, W};
                const Py_intptr_t self_dims[1] = {COMPACT_SELF};
                const Py_intptr_t techs_dims[1] = {TechType::kMembers};
                const Py_intptr_t opps_dims[2] = {opp_rows, COMPACT_OPPONENT_FEATURES};
                py::array tiles = new_array<int16_t>(3, tiles_dims, true);
                py::array self = new_array<int32_t>(1, self_dims, true);
                py::array techs = new_array<int8_t>(1, techs_dims, true);
                py::array opps = new_array<int32_t>(2, opps_dims, true);
                encode_compact(st, pid, n, static_cast<int16_t*>(tiles.mutable_data()),
                               static_cast<int32_t*>(self.mutable_data()), static_cast<int8_t*>(techs.mutable_data()),
                               static_cast<int32_t*>(opps.mutable_data()));
                PG_SET_ITEM(out, "tiles", tiles);
                PG_SET_ITEM(out, "self", self);
                PG_SET_ITEM(out, "techs", techs);
                PG_SET_ITEM(out, "opponents", opps);
            }
            return out;
        })
        .def("render", [](Engine& e, int pid) { return render_ascii(e.state(), pid); })
        .def("income", [](Engine& e, int pid) { return R::income_for(e.state(), *e.state().player(pid)); })
        .def("save", [](Engine& e) { return py::bytes(e.save()); })
        .def("load", [](Engine& e, py::bytes b) { e.load(std::string(b)); })
        .def("clone", [](Engine& e) {
            Engine* c = new Engine(e.spec());
            c->load(e.save());
            return c;
        })
        .def("dump_state", [](Engine& e) { return dump_state(e.state()); });
}
