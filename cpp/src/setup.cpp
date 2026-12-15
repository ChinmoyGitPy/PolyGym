// Port of polygym/engine/setup.py.
#include "setup.hpp"

#include <algorithm>
#include <cmath>

#include "actions.hpp"
#include "mapgen.hpp"

namespace pg {

int minimum_map_size(int player_count) {
    int v = static_cast<int>(std::ceil(std::sqrt(double(player_count)))) * 3 + 2;
    return std::min(30, std::max(11, v));
}

GameState create_game(const std::vector<int>& tribes, int32_t map_seed, uint32_t seed, const GameSettings& settings) {
    GameState st;
    st.settings = settings;
    st.seed = seed;
    st.random_hash = XXHash(seed);
    st.version = GAME_VERSION;
    st.state = GameStateState::Lobby;
    for (size_t i = 0; i < tribes.size(); ++i) {
        Player p;
        p.id = static_cast<int>(i) + 1;
        p.tribe = tribes[i];
        p.auto_play = false;
        p.climate = DATA.tribes[tribes[i]].climate;
        p.handicap = 0;
        st.players.push_back(p);
    }
    {
        Player n;
        n.id = NATURE_PLAYER_ID;
        n.tribe = TribeType::Nature;
        n.auto_play = true;
        n.climate = TribeType::Nature;
        n.handicap = settings.handicap();
        st.players.push_back(n);
    }
    st.reindex_players();
    int width = std::max(settings.map_width, minimum_map_size(st.player_count()));

    std::vector<MapGenPlayer> gen_players;
    for (const auto& p : st.players) {
        if (p.id == NATURE_PLAYER_ID) continue;
        MapGenPlayer g;
        g.tribe = p.tribe;
        g.climate = p.climate;
        g.skin = 0;
        gen_players.push_back(g);
    }
    MapGenResult gen = generate_map(map_seed, width, gen_players, settings.map_preset);

    st.width = width;
    st.height = width;
    st.tiles.resize(gen.tiles.size());
    for (size_t i = 0; i < gen.tiles.size(); ++i) {
        const GenTile& gt = gen.tiles[i];
        Tile& t = st.tiles[i];
        t.x = static_cast<int16_t>(gt.x);
        t.y = static_cast<int16_t>(gt.y);
        t.terrain = gt.terrain;
        t.climate = gt.climate;
        t.skin = gt.skin;
        t.effects = gt.effects;
        t.altitude = static_cast<int8_t>(gt.altitude);
        t.owner = 0;
        t.capital_of = gt.capital_of;
        t.resource = gt.resource;
        if (gt.has_imp) {
            Improvement imp;
            imp.type = gt.imp.type;
            imp.owner = 0;
            imp.founder = 0;
            imp.level = gt.imp.level;
            imp.founded = gt.imp.founded;
            imp.border_size = gt.imp.border_size;
            imp.production = gt.imp.production;
            imp.base_score = gt.imp.type != ImprovementType::City ? DATA.improvements[gt.imp.type].score_reward : 0;
            t.set_improvement(imp);
        }
    }

    // SetTileAsCapital (spec 01 §8.2): ownership, RuleArea(shouldUseActions=false) and a radius-2 reveal.
    size_t k = 0;
    for (auto& p : st.players) {
        if (p.id == NATURE_PLAYER_ID) continue;
        if (k >= gen.start_tiles.size()) break;
        p.start_tile = gen.start_tiles[k++];
        Tile& cap = st.at(p.start_tile);
        cap.capital_of = p.id;
        cap.imp.owner = p.id;
        cap.imp.founder = p.id;
        p.cities = 0;
        A::rule_area(st, p.id, cap, false);
        A::explore_from_tile(st, p.id, cap, 2, false);
    }

    // CreateLocalGame step 6: starting stars and the starting unit (can act on turn 0).
    for (auto& p : st.players) {
        if (p.id == NATURE_PLAYER_ID) continue;
        const TribeData& td = DATA.tribes[p.tribe];
        p.currency = td.starting_stars;
        Tile& cap = st.at(p.start_tile);
        int ui = A::train_unit(st, p.id, td.starting_unit, cap, p.start_tile);
        st.units[ui].moved = false;
        st.units[ui].attacked = false;
        A::add_score(st, p.id, R::unit_score(st, st.units[ui]));
    }

    // StartMatchAction.ExecuteDefault (v > 99): starting techs at cost 0, then State = Started.
    for (auto& p : st.players) {
        if (p.id == NATURE_PLAYER_ID) continue;
        for (int tech : DATA.tribes[p.tribe].starting_tech) A::learn_tech(st, p, tech, 0, false);
    }
    st.action_stack.clear();
    st.flag_update_routes = false;
    st.state = GameStateState::Started;
    st.current_turn = 0;
    st.current_player_index = 0;
    return st;
}

}  // namespace pg
