// Port of polygym/engine/observation.py.
#include "observation.hpp"

#include "codec.hpp"
#include "commands.hpp"
#include "rules.hpp"

namespace pg {

namespace {
// Map channel layout (map_channel_names): counts of each one-hot family.
constexpr int N_TERRAINS = Terrain::kMembers - 1;                 // None excluded
constexpr int N_RESOURCES = ResourceType::kMembers - 1;
constexpr int N_IMPROVEMENTS = ImprovementType::kMembers - 1;
constexpr int N_UNITS = UnitType::kMembers - 1;
constexpr int N_TILE_EFFECTS = TileEffect::kMembers - 1;
constexpr int N_UNIT_EFFECTS = UnitEffect::kMembers;
constexpr int N_RELATIONS = DiplomacyRelationState::kMembers;
constexpr int N_TRIGGERS = CommandTriggerType::kMembers;
constexpr int N_TECHS = TechType::kMembers;
constexpr int OPPONENT_ROW = 5 + N_RELATIONS + 2;

struct Layout {
    int explored, terrain, resource, improvement, improvement_level, city, capital, city_xp, city_production,
        city_connected, owner, road, route, effect, unit, unit_owner, unit_owner_nature, unit_hp_ratio, unit_hp,
        unit_moved, unit_attacked, unit_veteran, unit_passenger, unit_effect, channels;
};

Layout layout(int n_players) {
    Layout L{};
    int k = 0;
    L.explored = k++;
    L.terrain = k;
    k += N_TERRAINS;
    L.resource = k;
    k += N_RESOURCES;
    L.improvement = k;
    k += N_IMPROVEMENTS;
    L.improvement_level = k++;
    L.city = k++;
    L.capital = k++;
    L.city_xp = k++;
    L.city_production = k++;
    L.city_connected = k++;
    L.owner = k;
    k += n_players;
    L.road = k++;
    L.route = k++;
    L.effect = k;
    k += N_TILE_EFFECTS;
    L.unit = k;
    k += N_UNITS;
    L.unit_owner = k;
    k += n_players;
    L.unit_owner_nature = k++;
    L.unit_hp_ratio = k++;
    L.unit_hp = k++;
    L.unit_moved = k++;
    L.unit_attacked = k++;
    L.unit_veteran = k++;
    L.unit_passenger = k++;
    L.unit_effect = k;
    k += N_UNIT_EFFECTS;
    L.channels = k;
    return L;
}

int list_index(const int* list, int n, int v) {
    for (int i = 0; i < n; ++i)
        if (list[i] == v) return i;
    return -1;
}

// Real players in turn order starting with the observer.
std::vector<int> seat_order(const GameState& st, int observer_id) {
    std::vector<int> real;
    for (const auto& p : st.players)
        if (p.id != NATURE_PLAYER_ID) real.push_back(p.id);
    size_t i = 0;
    while (i < real.size() && real[i] != observer_id) ++i;
    std::vector<int> out;
    for (size_t k = 0; k < real.size(); ++k) out.push_back(real[(i + k) % real.size()]);
    return out;
}

// relative_ids: observer -> 1, next seats 2.., Nature -> n + 1, 0 -> 0; others absent (-1).
struct RelIds {
    int by_slot[PLAYER_SLOTS];
    int get(int pid, int dflt) const {
        int s = player_slot(pid);
        if (s < 0) return dflt;
        return by_slot[s] < 0 ? dflt : by_slot[s];
    }
};

RelIds relative_ids(const GameState& st, int observer_id) {
    RelIds r;
    for (auto& v : r.by_slot) v = -1;
    std::vector<int> order = seat_order(st, observer_id);
    for (size_t k = 0; k < order.size(); ++k) r.by_slot[player_slot(order[k])] = static_cast<int>(k) + 1;
    r.by_slot[player_slot(NATURE_PLAYER_ID)] = static_cast<int>(order.size()) + 1;
    r.by_slot[0] = 0;
    return r;
}

int bits8(uint32_t mask) { return static_cast<int>(mask); }
}  // namespace

int onehot_map_channels(int n_players) { return layout(n_players).channels; }

int onehot_global_size(int n_players) { return 8 + N_TRIGGERS + 2 + N_TECHS + (n_players - 1) * OPPONENT_ROW; }

void encode_onehot(GameState& st, int observer_id, int n_players, float* map, float* g) {
    Layout L = layout(n_players);
    int C = L.channels;
    RelIds rel = relative_ids(st, observer_id);
    for (const auto& t : st.tiles) {
        if (!t.get_explored(observer_id)) continue;
        float* cell = map + (size_t(t.y) * st.width + t.x) * C;
        cell[L.explored] = 1.0f;
        cell[L.terrain + t.terrain - 1] = 1.0f;
        // TileData.GetResource: none under an improvement, and only kinds the observer's techs reveal
        int res = R::get_resource(st, t, observer_id);
        if (res) cell[L.resource + res - 1] = 1.0f;
        if (t.has_imp) {
            const Improvement& imp = t.imp;
            cell[L.improvement + list_index(ImprovementType::kList + 1, N_IMPROVEMENTS, imp.type)] = 1.0f;
            cell[L.improvement_level] = float(imp.level);
            if (t.is_city()) {
                cell[L.city] = 1.0f;
                cell[L.capital] = t.capital_of != 0 ? 1.0f : 0.0f;
                cell[L.city_xp] = float(imp.xp);
                cell[L.city_production] = float(imp.production);
                if (t.owner == observer_id)   // shown to the city's owner only
                    cell[L.city_connected] = R::is_connected(t) ? 1.0f : 0.0f;
            }
        }
        if (t.owner && t.owner != NATURE_PLAYER_ID) cell[L.owner + rel.get(t.owner, 0) - 1] = 1.0f;
        cell[L.road] = t.has_road ? 1.0f : 0.0f;
        cell[L.route] = t.has_route ? 1.0f : 0.0f;
        for (int e = 1; e < TileEffect::kCount; ++e)
            if (t.has_effect(e)) cell[L.effect + e - 1] = 1.0f;
        Unit* u = R::visible_unit(st, t, observer_id);
        if (u != nullptr) {
            cell[L.unit + list_index(UnitType::kList + 1, N_UNITS, u->type)] = 1.0f;
            cell[L.unit_owner + rel.get(u->owner, n_players + 1) - 1] = 1.0f;
            int mh = R::max_health(st, *u);
            cell[L.unit_hp_ratio] = mh ? float(double(u->health) / double(mh)) : 0.0f;
            cell[L.unit_hp] = float(double(u->health) / 10.0);
            bool own = u->owner == observer_id;
            if (own) {   // another player's unit does not show these
                cell[L.unit_moved] = u->moved ? 1.0f : 0.0f;
                cell[L.unit_attacked] = u->attacked ? 1.0f : 0.0f;
            }
            cell[L.unit_veteran] = u->promotion_level > 0 ? 1.0f : 0.0f;
            cell[L.unit_passenger] = u->passenger >= 0 ? 1.0f : 0.0f;
            for (int e = 0; e < UnitEffect::kCount; ++e)
                if (u->has_effect(e) && (own || e != UnitEffect::DoubleReady)) cell[L.unit_effect + e] = 1.0f;
        }
    }
    const Player& p = *st.player(observer_id);
    const CommandTrigger* trig = C::pending_trigger(st, observer_id);
    float vals[8] = {float(p.currency), float(R::income_for(st, p)), float(st.current_turn), float(p.score),
                     float(p.cities), float(p.kills), float(p.casualties), float(R::count_units(st, observer_id))};
    for (int i = 0; i < 8; ++i) g[i] = vals[i];
    int k = 8;
    g[k + list_index(CommandTriggerType::kList, N_TRIGGERS, trig != nullptr ? trig->type : 0)] = 1.0f;
    k += N_TRIGGERS;
    XY txy = (trig != nullptr && !trig->coordinates.null()) ? trig->coordinates : XY(-1, -1);
    g[k] = float(txy.x);
    g[k + 1] = float(txy.y);
    k += 2;
    for (int i = 0; i < N_TECHS; ++i) g[k + i] = p.has_tech(TechType::kList[i]) ? 1.0f : 0.0f;
    k += N_TECHS;
    std::vector<int> order = seat_order(st, observer_id);
    for (size_t s = 1; s < order.size(); ++s) {
        int pid = order[s];
        const Player& o = *st.player(pid);
        bool known = p.knows(pid);
        int rstate = p.rel(pid).state;
        float* row = g + k;
        row[0] = 1.0f;
        row[1] = R::is_alive(st, o) ? 1.0f : 0.0f;
        row[2] = known ? 1.0f : 0.0f;
        row[3] = known ? float(o.score) : 0.0f;
        row[4] = known ? float(o.cities) : 0.0f;
        for (int r = 0; r < N_RELATIONS; ++r) row[5 + r] = rstate == DiplomacyRelationState::kList[r] ? 1.0f : 0.0f;
        row[5 + N_RELATIONS] = float(R::embassy_level(o, p.id));
        row[6 + N_RELATIONS] = float(R::embassy_level(p, pid));
        k += OPPONENT_ROW;
    }
}

void encode_compact(GameState& st, int observer_id, int n_players, int16_t* tiles, int32_t* self, int8_t* techs,
                    int32_t* opponents) {
    int W = st.width, H = st.height;
    size_t plane = size_t(W) * H;
    RelIds rel = relative_ids(st, observer_id);
    enum {
        P_EXPLORED, P_TERRAIN, P_RESOURCE, P_IMPROVEMENT, P_IMPROVEMENT_LEVEL, P_OWNER, P_CAPITAL, P_CITY_XP,
        P_CITY_PRODUCTION, P_ROAD, P_ROUTE, P_TILE_EFFECTS, P_UNIT_TYPE, P_UNIT_OWNER, P_UNIT_HEALTH, P_UNIT_FLAGS,
        P_UNIT_EFFECTS, P_UNIT_PASSENGER
    };
    for (const auto& t : st.tiles) {
        if (!t.get_explored(observer_id)) continue;
        size_t c = size_t(t.y) * W + t.x;
        auto set = [&](int pl, int v) { tiles[pl * plane + c] = static_cast<int16_t>(v); };
        set(P_EXPLORED, 1);
        set(P_TERRAIN, t.terrain);
        set(P_RESOURCE, R::get_resource(st, t, observer_id));
        set(P_OWNER, rel.get(t.owner, 0));
        set(P_ROAD, t.has_road ? 1 : 0);
        set(P_ROUTE, t.has_route ? 1 : 0);
        set(P_TILE_EFFECTS, bits8(t.effects));
        if (t.has_imp) {
            set(P_IMPROVEMENT, t.imp.type);
            set(P_IMPROVEMENT_LEVEL, t.imp.level);
            if (t.is_city()) {
                set(P_CAPITAL, t.capital_of != 0 ? 1 : 0);
                set(P_CITY_XP, t.imp.xp);
                set(P_CITY_PRODUCTION, t.imp.production);
            }
        }
        Unit* u = R::visible_unit(st, t, observer_id);
        if (u != nullptr) {
            set(P_UNIT_TYPE, u->type);
            set(P_UNIT_OWNER, rel.get(u->owner, 0));
            set(P_UNIT_HEALTH, u->health);
            // moved / attacked (bits 0-1), DoubleReady and the carried unit's type show to the owner only
            bool own = u->owner == observer_id;
            int flags = u->promotion_level > 0 ? 4 : 0;
            if (own) flags |= (u->moved ? 1 : 0) | (u->attacked ? 2 : 0);
            set(P_UNIT_FLAGS, flags);
            int fx = static_cast<int>(u->effects);
            if (!own) fx &= ~(1 << UnitEffect::DoubleReady);
            set(P_UNIT_EFFECTS, fx);
            set(P_UNIT_PASSENGER, (own && u->passenger >= 0) ? st.units[u->passenger].type : 0);
        }
    }
    const Player& p = *st.player(observer_id);
    const CommandTrigger* trig = C::pending_trigger(st, observer_id);
    XY txy = (trig != nullptr && !trig->coordinates.null()) ? trig->coordinates : XY(-1, -1);
    int32_t me[COMPACT_SELF] = {p.currency, p.score, p.cities, p.kills, p.casualties, st.current_turn,
                                R::income_for(st, p), trig != nullptr ? trig->type : 0, txy.x, txy.y};
    for (int i = 0; i < COMPACT_SELF; ++i) self[i] = me[i];
    for (int i = 0; i < N_TECHS; ++i) techs[i] = p.has_tech(TechType::kList[i]) ? 1 : 0;
    std::vector<int> order = seat_order(st, observer_id);
    for (size_t s = 1; s < order.size(); ++s) {
        int pid = order[s];
        const Player& o = *st.player(pid);
        bool known = p.knows(pid);
        int32_t* row = opponents + (s - 1) * COMPACT_OPPONENT_FEATURES;
        row[0] = 1;
        row[1] = R::is_alive(st, o) ? 1 : 0;
        row[2] = known ? 1 : 0;
        row[3] = known ? o.score : 0;
        row[4] = known ? o.cities : 0;
        row[5] = p.rel(pid).state;
        row[6] = R::embassy_level(o, observer_id);
        row[7] = R::embassy_level(p, pid);
    }
    (void)n_players;
}

std::string render_ascii(GameState& st, int observer_id) {
    static const char glyph[9] = {'?', '~', '=', '.', '^', 'f', '#', '?', '?'};
    std::string out;
    for (int y = st.height - 1; y >= 0; --y) {
        for (int x = 0; x < st.width; ++x) {
            const Tile& t = *st.tile(x, y);
            if (!t.get_explored(observer_id)) {
                out += '?';
                continue;
            }
            Unit* u = R::visible_unit(st, t, observer_id);
            if (u != nullptr)
                out += u->owner == observer_id ? 'U' : 'E';
            else if (t.is_city())
                out += t.owner == observer_id ? 'C' : (t.owner == 0 ? 'v' : 'c');
            else if (t.has_imp)
                out += t.imp.type == 2 ? 'R' : 'i';
            else
                out += (t.terrain >= 0 && t.terrain < 9) ? glyph[t.terrain] : '?';
        }
        if (y > 0) out += '\n';
    }
    return out;
}

}  // namespace pg
