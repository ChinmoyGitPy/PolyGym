// pybind11 module `polygym._core`: the C++ engine behind polygym.engine.cpp_backend.CppEngine.
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>

#include "engine.hpp"
#include "legal.hpp"
#include "gamedata.hpp"
#include "observation.hpp"
#include "rules.hpp"

namespace py = pybind11;
using namespace pg;

namespace {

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
    m.def("onehot_map_channels", &onehot_map_channels);
    m.def("onehot_global_size", &onehot_global_size);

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
            py::array_t<bool> out(static_cast<py::ssize_t>(m.size()));
            std::memcpy(out.mutable_data(), m.data(), m.size());
            return out;
        })
        .def("legal_actions", [](Engine& e) {
            std::vector<int64_t> v = e.legal_actions();
            py::array_t<int64_t> out(static_cast<py::ssize_t>(v.size()));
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
                py::array_t<float> map({H, W, Cn});
                py::array_t<float> glob(onehot_global_size(n));
                std::memset(map.mutable_data(), 0, sizeof(float) * size_t(H) * W * Cn);
                std::memset(glob.mutable_data(), 0, sizeof(float) * size_t(onehot_global_size(n)));
                encode_onehot(st, pid, n, map.mutable_data(), glob.mutable_data());
                out["map"] = map;
                out["global"] = glob;
            } else {
                int opp_rows = std::max(1, n - 1);
                py::array_t<int16_t> tiles({COMPACT_PLANES, H, W});
                py::array_t<int32_t> self(COMPACT_SELF);
                py::array_t<int8_t> techs(TechType::kMembers);
                py::array_t<int32_t> opps({opp_rows, COMPACT_OPPONENT_FEATURES});
                std::memset(tiles.mutable_data(), 0, sizeof(int16_t) * size_t(COMPACT_PLANES) * H * W);
                std::memset(self.mutable_data(), 0, sizeof(int32_t) * COMPACT_SELF);
                std::memset(techs.mutable_data(), 0, TechType::kMembers);
                std::memset(opps.mutable_data(), 0, sizeof(int32_t) * size_t(opp_rows) * COMPACT_OPPONENT_FEATURES);
                encode_compact(st, pid, n, tiles.mutable_data(), self.mutable_data(), techs.mutable_data(),
                               opps.mutable_data());
                out["tiles"] = tiles;
                out["self"] = self;
                out["techs"] = techs;
                out["opponents"] = opps;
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
