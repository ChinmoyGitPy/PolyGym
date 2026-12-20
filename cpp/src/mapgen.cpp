// Port of polygym/engine/mapgen.py (MapGenerator.GenerateInternal 0x027c7ea8, game version >= 115).
//
// Transcribed line by line: every RNG call happens in the same order, every value the Python code wraps in F32
// is a float computed one operation at a time, and every Python float is a double. Tiles are referred to by
// their index (Python object identity), continents by their index in a pool that only grows (a tile keeps
// pointing at an island continent after AddClimates replaces the continent list, exactly as in Python).
#include "mapgen.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

#include "primitives.hpp"
#include "profile.hpp"

namespace pg {
namespace {

constexpr int WATER = Terrain::Water, OCEAN = Terrain::Ocean, FIELD = Terrain::Field, MOUNTAIN = Terrain::Mountain,
              FOREST = Terrain::Forest, ICE = Terrain::Ice;
constexpr int CITY = ImprovementType::City, RUIN = ImprovementType::Ruin, LIGHTHOUSE = ImprovementType::LightHouse;
constexpr int POLARIS = TribeType::Polaris;
constexpr int RES_WHALE = ResourceType::Whale, RES_STARFISH = ResourceType::Starfish;

// F32(python float): round a double to float32.
inline float F(double x) { return static_cast<float>(x); }

inline int pymod(int a, int b) {
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}
inline int pydiv(int a, int b) { return (a - pymod(a, b)) / b; }
inline int cdiv_i(int a, int b) { return a / b; }   // C# division, truncates toward zero

enum class MapType { Dryland, Lakes, Continents, Archipelago, WaterWorld, Pangea };

struct Settings {   // MapGeneratorSettings.CreateFromPreset 0x027d72cc: defaults then overrides
    double wetness = 0.45;
    double richness = 1.0;
    int smoothIterations = 2;
    double preTerrainCityDensity = 0.3;
    double postTerrainCityDensity = 1.0;
    int minSuburbCount = 1;
    int maxSuburbCount = 2;
    double surroundingSpaceValue = 0.5;
    double shallowPercentOfWater = 0.0;

    static Settings preset(MapType t) {
        Settings s;
        switch (t) {
            case MapType::Dryland:
                s.wetness = 0.0;
                s.smoothIterations = 0;
                s.preTerrainCityDensity = 0.0;
                s.minSuburbCount = 0;
                s.maxSuburbCount = 0;
                break;
            case MapType::Lakes:
                s.wetness = 0.3;
                s.smoothIterations = 2;
                s.surroundingSpaceValue = 1.0;
                break;
            case MapType::Continents:
                s.wetness = 0.5;
                s.smoothIterations = 1;
                s.surroundingSpaceValue = 1.0;
                break;
            case MapType::Archipelago:
                s.wetness = 0.65;
                s.smoothIterations = 0;
                break;
            case MapType::WaterWorld:
                s.wetness = 0.85;
                s.smoothIterations = 2;
                s.preTerrainCityDensity = 0.1;
                s.minSuburbCount = 0;
                s.maxSuburbCount = 0;
                break;
            case MapType::Pangea:
                s.wetness = 0.5;
                s.smoothIterations = 1;
                s.surroundingSpaceValue = 0.0;
                break;
        }
        return s;
    }
};

// WorldContinent (ctor 0x027f16b8, SetPlayer 0x027f16e0)
struct Continent {
    float metal = F(0.8), forest = F(0.4), ice = F(0.5), field = F(0.5), mountain = F(0.15);
    float fruit = F(0.5), game = F(0.5), crop = F(0.5), fish = F(0.5);
    float water = F(0.0), ocean = F(0.0), whale = F(0.0), spores = F(0.0), aquacrop = F(0.0);
    std::vector<XY> tiles;   // List<WorldCoordinates>
    int land_tile_count = 0;
    int climate = 0;
    int skin = 0;
    bool has_alien_climate = false;
    int number_of_capitals = 0;

    float* resource_ptr(int r) {
        switch (r) {
            case 1: return &game;
            case 2: return &crop;
            case 3: return &fish;
            case 4: return &whale;
            case 5: return &metal;
            case 6: return &fruit;
            case 7: return &spores;
            case 9: return &aquacrop;
            default: return nullptr;
        }
    }

    void set_player(const TribeData& tribe, int climate_, int skin_, XY start, bool requires_fallback) {
        has_alien_climate = tribe.has(TribeAbility::AlienClimate);
        bool alien_fallback = has_alien_climate && requires_fallback;
        climate = alien_fallback ? 7 : climate_;   // Imperius
        skin = alien_fallback ? 0 : skin_;
        // the reference engine's candidate.rs apply_tribe: Aquacrop's base chance of 0.3 for every tribe, then each
        // modifier multiplies a non-zero default or replaces a zero one.
        aquacrop = F(0.3);
        auto modify = [](float cur, float v) { return cur > 0.0f ? cur * v : v; };
        for (const auto& kv : tribe.terrain_modifier) {   // SetTerrainModifiers 0x027f18b0
            int t = kv.first;
            float* p = t == WATER ? &water : t == OCEAN ? &ocean : t == FIELD ? &field : t == MOUNTAIN ? &mountain
                     : t == FOREST ? &forest : t == ICE ? &ice : nullptr;
            if (p) *p = modify(*p, F(kv.second));
        }
        for (const auto& kv : tribe.resource_modifier) {   // SetResourceModifiers 0x027f1ac8
            float* p = resource_ptr(kv.first);
            if (p) *p = modify(*p, F(kv.second));
        }
        tiles.push_back(start);
    }

    float terrain_mod(int t) const {
        switch (t) {
            case WATER: return water;
            case OCEAN: return ocean;
            case FIELD: return field;
            case MOUNTAIN: return mountain;
            case FOREST: return forest;
            case ICE: return ice;
            default: return F(0.0);
        }
    }
    float resource_mod(int r) const { return const_cast<Continent*>(this)->resource_mod_ptr(r); }

private:
    float resource_mod_ptr(int r) {
        float* p = resource_ptr(r);
        return p ? *p : F(0.0);
    }
};

// ---- pure helpers (also checked against the binary) ---------------------------------------------
int domain_size(int width, int players) {   // MapGenerator.DomainSize 0x027d47a8
    int g = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(players))));
    return g ? cdiv_i(width, g) : 0;
}

void add_distance_to_probability_table(std::vector<int64_t>& prob, int width, int cx, int cy, int domain) {
    int half = cdiv_i(domain, 2);
    for (int i = 0; i < static_cast<int>(prob.size()); ++i) {
        int d = std::max(1, half - std::max(std::abs(pymod(i, width) - cx), std::abs(pydiv(i, width) - cy)));
        int64_t v = int64_t(d) * d * d;
        prob[i] = prob[i] != 0 ? std::max(prob[i], v) : v;
    }
}

int64_t probability_in_range(const std::vector<int64_t>& prob, int width, int sx, int ex, int sy, int ey) {
    int64_t total = 0;
    for (int y = sy; y < ey; ++y)
        for (int x = sx; x < ex; ++x) total += std::max<int64_t>(1, prob[y * width + x]);
    return total;
}

int index_for_probability_value(const std::vector<int64_t>& prob, int width, int64_t value, int sx, int ex, int sy,
                                int ey) {
    int64_t acc = 0;
    for (int y = sy; y < ey; ++y) {
        for (int x = sx; x < ex; ++x) {
            acc += std::max<int64_t>(1, prob[y * width + x]);
            if (value < acc) return y * width + x;
        }
    }
    throw std::runtime_error("Could not find index for value");
}

struct GPlayer {
    int id = 0;
    int tribe = 0;
    int climate = 0;
    int skin = 0;
    XY start_tile;   // NULL_XY = None
    int cities = 0;
};

template <class T>
void erase_first(std::vector<T>& v, const T& value) {
    auto it = std::find(v.begin(), v.end(), value);
    if (it != v.end()) v.erase(it);
}

template <class T>
bool contains(const std::vector<T>& v, const T& value) {
    return std::find(v.begin(), v.end(), value) != v.end();
}

class MapGen {
public:
    MapGen(int32_t seed, int width, const std::vector<MapGenPlayer>& players, MapType map_type)
        : rng_(seed), W(width), H(width), map_type_(map_type), s(Settings::preset(map_type)) {
        for (size_t i = 0; i < players.size(); ++i) {
            GPlayer p;
            p.id = static_cast<int>(i) + 1;
            p.tribe = players[i].tribe;
            p.climate = players[i].climate;
            p.skin = players[i].skin;
            players_.push_back(p);
        }
        clear_map();
    }

    MapGenResult generate() {
        if (map_type_ == MapType::Continents || map_type_ == MapType::Pangea) {
            if (try_islands()) return finish();
            // "Can't fit players": landIndices.Clear(), ClearMapData, then the noise generator
            for (auto& p : players_) {
                p.start_tile = NULL_XY;
                p.cities = 0;
            }
            clear_map();
        }
        return generate_noise();
    }

private:
    DotNetRandom rng_;
    int W, H;
    MapType map_type_;
    Settings s;
    std::vector<GPlayer> players_;
    std::vector<GenTile> tiles;
    std::vector<Continent> pool_;     // every Continent object ever created
    std::vector<int> continents_;     // self.continents (indices into pool_)

    // ---- coordinates -----------------------------------------------------------------------------
    void clear_map() {   // ClearMapData
        PG_PROF("mapgen: clear_map");
        tiles.assign(static_cast<size_t>(W) * H, GenTile());
        for (int i = 0; i < W * H; ++i) {
            tiles[i].x = pymod(i, W);
            tiles[i].y = pydiv(i, W);
        }
    }
    int tile_index(int x, int y) const { return (0 <= x && x < W && 0 <= y && y < H) ? y * W + x : -1; }
    GenTile& at(XY c) { return tiles[c.y * W + c.x]; }

    // Tile indices kept inline (a radius-3 square at most): the generator asks for thousands of small areas per map,
    // and a vector for each was most of its time.
    struct Area {
        int idx[49];
        int n = 0;
        const int* begin() const { return idx; }
        const int* end() const { return idx + n; }
        int* begin() { return idx; }
        int* end() { return idx + n; }
        int size() const { return n; }
        bool empty() const { return n == 0; }
        int operator[](int i) const { return idx[i]; }
        void push_back(int v) { idx[n++] = v; }
    };

    // MapDataExtensions.GetAreaPreallocated (0x027c2930): x outer, y inner, in-bounds only.
    Area area(int cx, int cy, int r, bool include_center) const {
        if (r > 3) throw std::logic_error("area radius above 3");
        Area out;
        for (int dx = -r; dx <= r; ++dx) {
            for (int dy = -r; dy <= r; ++dy) {
                if (dx == 0 && dy == 0 && !include_center) continue;
                int i = tile_index(cx + dx, cy + dy);
                if (i >= 0) out.idx[out.n++] = i;
            }
        }
        return out;
    }
    int dist_to_edge(const GenTile& t) const { return std::min(std::min(t.x, W - 1 - t.x), std::min(t.y, H - 1 - t.y)); }
    static int cheb(int ax, int ay, int bx, int by) { return std::max(std::abs(ax - bx), std::abs(ay - by)); }
    static bool is_water(const GenTile& t) { return t.terrain == WATER || t.terrain == OCEAN; }
    static bool is_city(const GenTile& t) { return t.has_imp && t.imp.type == CITY; }

    template <class T>
    void shuffle(T* lst, int n) {   // MapGenerator.Shuffle 0x027cdd14
        for (int i = 0; i < n - 1; ++i) {
            int j = rgu_range_int(rng_, i, n);
            std::swap(lst[i], lst[j]);
        }
    }
    template <class T>
    void shuffle(std::vector<T>& lst) { shuffle(lst.data(), static_cast<int>(lst.size())); }
    void shuffle(Area& a) { shuffle(a.idx, a.n); }

    template <class Pred>
    bool near(const GenTile& t, int r, bool center, Pred pred) const {
        for (int a : area(t.x, t.y, r, center))
            if (pred(tiles[a])) return true;
        return false;
    }

    static GenImprovement improvement(int type, int level = 1, int founded = 0, int border = 1, int production = 1) {
        GenImprovement imp;
        imp.type = type;
        imp.level = level;
        imp.founded = founded;
        imp.border_size = border;
        imp.production = production;
        return imp;
    }

    // ---- capitals ----------------------------------------------------------------------------------
    std::vector<int> capital_positions(int P) {   // GeneratePlayerCapitalPositions 0x027ce300
        PG_PROF("mapgen: capital_positions");
        int g = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(P))));   // FCVTPS: ceil
        int D = domain_size(W, P);
        if (D < 3) throw std::runtime_error("domain size too small");
        std::vector<int> cells(static_cast<size_t>(g) * g);
        std::iota(cells.begin(), cells.end(), 0);
        int rem = W - D * g;
        std::vector<int64_t> prob(static_cast<size_t>(W) * W, 0);
        for (int row = 0; row < g; ++row) {
            for (int col = 0; col < g; ++col) {
                int ox = std::min(rem, std::max(1, std::min(rem, col) - 1));
                int oy = std::min(rem, std::max(1, std::min(rem, row) - 1));
                int cx = ox + (D >> 1) + D * col, cy = D * row + oy + (D >> 1);
                add_distance_to_probability_table(prob, W, cx, cy, D);
            }
        }
        int lo_off = D > 4 ? 2 : 1;
        int hi_off = D >= 5 ? -2 : -1;
        std::vector<int> caps;
        for (int k = 0; k < P; ++k) {
            int j = rgu_range_int(rng_, 0, static_cast<int>(cells.size()));
            int c = cells[j];
            cells.erase(cells.begin() + j);
            int gx = pymod(c, g), gy = pydiv(c, g);
            int ox = std::min(rem, std::max(1, std::min(rem, gx) - 1)) + D * gx;
            int oy = std::min(rem, std::max(1, std::min(rem, gy) - 1)) + D * gy;
            int sx = std::max(2, lo_off + ox), ex = std::min(W - 2, hi_off + ox + D);
            int sy = std::max(2, lo_off + oy), ey = std::min(W - 2, hi_off + oy + D);
            int64_t total = probability_in_range(prob, W, sx, ex, sy, ey);
            if (total > INT_MAX32) throw std::runtime_error("probability total out of range");
            int v = rgu_range_int(rng_, 0, static_cast<int32_t>(total));
            caps.push_back(index_for_probability_value(prob, W, v, sx, ex, sy, ey));
        }
        return caps;
    }

    // ---- suburbs, cities, land bridges ---------------------------------------------------------------
    bool within_range(int x, int y, const std::vector<int>& indices, int r) const {   // IsWithinRangeOfIndices
        for (int i : indices)
            if (std::abs(x - pymod(i, W)) <= r && std::abs(y - pydiv(i, W)) <= r) return true;
        return false;
    }

    void remove_near(std::vector<int>& indices, int index, int r) const {   // RemoveIndicesNearIndex 0x027d520c
        int cx = pymod(index, W), cy = pydiv(index, W);
        for (int y = cy - r; y <= cy + r; ++y) {
            for (int x = cx - r; x <= cx + r; ++x) {
                int v = x + W * y;   // unchecked: x may wrap into a neighbouring row
                erase_first(indices, v);
            }
        }
    }

    void land_between(int fx, int fy, int to_index, std::vector<int>& land) {   // AddLandIndicesBetweenTiles
        int bx = pymod(to_index, W), by = pydiv(to_index, W);
        int cx = fx, cy = fy;
        for (int it = 0; it < 1000; ++it) {
            if (cx == bx && cy == by) return;
            int i = cx + cy * W;
            if (!contains(land, i)) land.push_back(i);
            int dx = bx - cx, dy = by - cy;
            if (std::abs(dx) + std::abs(dy) == 1) return;
            int sx = (dx > 0) - (dx < 0);
            int sy = (dy > 0) - (dy < 0);
            int m = rgu_range_int(rng_, 1, 4);
            if (m & 1) {
                if (sx == 0) sx = rgu_value(rng_) <= 0.5 ? -1 : 1;
                cx = std::min(W - 1, std::max(0, cx + sx));
            }
            if (m & 2) {
                if (sy == 0) sy = rgu_value(rng_) <= 0.5 ? -1 : 1;
                cy = std::min(W - 1, std::max(0, cy + sy));
            }
        }
    }

    std::vector<int> suburbs(const std::vector<int>& caps, int count, std::vector<int>& land) {   // 0x027d27c4
        PG_PROF("mapgen: suburbs");
        int P = static_cast<int>(players_.size());
        std::vector<int> allsub;
        std::vector<std::vector<int>> per(P);
        for (int c = 0; c < count; ++c) {
            for (int p = 0; p < P; ++p) {
                std::vector<int>& sub = per[p];
                int cx = pymod(caps[p], W), cy = pydiv(caps[p], W);
                int r = 3;
                if (!(F(W) * F(0.6) > 3.0)) continue;
                while (true) {
                    std::vector<int> cand;
                    int y0 = cy - r, y1 = cy + r;
                    for (int y = y0; y <= y1; ++y) {
                        if (y >= H - 1) break;
                        if (y > 0) {
                            for (int k = 0; k < 2 * r + 1; ++k) {
                                int x = cx - r + k;
                                if (x >= W - 1) break;
                                if (x > 0 && (k == 0 || k == 2 * r || y == y0 || y == y1)) {
                                    if (!(within_range(x, y, caps, 2) || within_range(x, y, allsub, 2) ||
                                          within_range(x, y, sub, 2)))
                                        cand.push_back(x + y * W);
                                }
                            }
                        }
                    }
                    if (!cand.empty()) {
                        int pick = cand[rgu_range_int(rng_, 0, static_cast<int>(cand.size()))];
                        sub.push_back(pick);
                        allsub.push_back(pick);
                        remove_near(cand, pick, 2);
                        break;
                    }
                    r += 1;
                    if (!(F(r) < F(W) * F(0.6))) break;
                }
            }
        }
        for (int p = 0; p < P; ++p) {
            std::vector<int>& sub = per[p];
            int cap = caps[p];
            int cx = pymod(cap, W), cy = pydiv(cap, W);
            if (static_cast<int>(sub.size()) != count) {
                for (int c = 0; c < count; ++c) {   // connect to the nearest foreign suburbs / capitals
                    int best = -1, bestd = W;
                    const std::vector<int>* lists[2] = {&allsub, &caps};
                    for (const std::vector<int>* lst : lists) {
                        for (int i : *lst) {
                            if (i != cap && !contains(sub, i)) {
                                int d = cheb(cx, cy, pymod(i, W), pydiv(i, W));
                                if (d < bestd) {
                                    best = i;
                                    bestd = d;
                                }
                            }
                        }
                    }
                    if (best < 0) break;
                    sub.push_back(best);
                }
            }
            int sx = cx, sy = cy;
            for (int i : sub) {
                sx += pymod(i, W);
                sy += pydiv(i, W);
            }
            int n = static_cast<int>(sub.size()) + 1;
            int mx = cdiv_i(sx, n), my = cdiv_i(sy, n);
            land_between(mx, my, cap, land);
            for (int i : sub) land_between(mx, my, i, land);
        }
        return allsub;
    }

    void pre_terrain_cities(std::vector<int>& cities, int count) {   // GeneratePreTerrainCities 0x027d3928
        PG_PROF("mapgen: pre_terrain_cities");
        std::vector<int> idx;
        for (int y = 1; y < H - 1; ++y)
            for (int x = 1; x < W - 1; ++x) idx.push_back(x + W * y);
        std::vector<int> snapshot = cities;
        for (int c : snapshot) remove_near(idx, c, 2);
        for (int k = 0; k < count; ++k) {
            if (idx.empty()) return;
            int c = idx[rgu_range_int(rng_, 0, static_cast<int>(idx.size()))];
            cities.push_back(c);
            remove_near(idx, c, 2);
        }
    }

    // ---- noise -------------------------------------------------------------------------------------
    std::vector<float> make_noise(const std::vector<int>& land, double wetness) {   // GenerateNoise 0x027cde18
        PG_PROF("mapgen: make_noise");
        float wet = F(wetness);
        // membership only: flags per tile (an index off the map, from a capital's neighbour list, matches nothing)
        std::vector<uint8_t> landset(static_cast<size_t>(W) * H, 0);
        for (int v : land)
            if (v >= 0 && v < W * H) landset[v] = 1;
        std::vector<float> out;
        out.reserve(static_cast<size_t>(W) * H);
        for (int i = 0; i < W * H; ++i) {
            float v = rgu_value(rng_);
            if (landset[i]) {
                float a = F(1.0) - wet;
                float b = a * v;
                float c = b + wet;
                out.push_back(c);
            } else {
                out.push_back(v);
            }
        }
        return out;
    }

    void smooth(std::vector<float>& noise, const std::vector<int>& land, int iters, double ssv_d) {   // 0x027cdf24
        PG_PROF("mapgen: smooth");
        float ssv = F(ssv_d);
        int n = static_cast<int>(noise.size());
        for (int it = 0; it < iters; ++it) {
            std::vector<float> tmp(n, F(0.0));
            for (int i = 0; i < n; ++i) {
                int cx = pymod(i, W), cy = pydiv(i, W);
                float sum = F(0.0);
                for (int y = cy - 1; y <= cy + 1; ++y) {   // WorldCoordinates.GetAreaPreallocated: y outer
                    for (int x = cx - 1; x <= cx + 1; ++x) {
                        float v = (0 <= x && x < W && 0 <= y && y < H) ? noise[x + y * W] : ssv;
                        sum = sum + v;
                    }
                }
                tmp[i] = sum / F(9.0);
            }
            for (int li : land) tmp[li] = noise[li];
            noise = tmp;
        }
    }

    // ---- tiles -------------------------------------------------------------------------------------
    void set_city(GenTile& t) {   // SetTileAsCity 0x027cfb78
        t.owner = 0;
        t.terrain = FIELD;
        t.resource = 0;
        t.has_imp = true;
        t.imp = improvement(CITY);
    }

    void set_capital(GPlayer& p, GenTile& t) {   // SetTileAsCapital 0x027d0bb0 (name/explore actions omitted)
        const TribeData& tribe = DATA.tribes[p.tribe];
        p.cities = 0;
        p.start_tile = XY(t.x, t.y);
        t.terrain = FIELD;
        t.climate = p.climate;
        t.altitude = 1;
        t.skin = p.skin;
        t.resource = 0;
        t.has_imp = true;
        t.imp = improvement(CITY);
        t.capital_of = p.id;
        if (tribe.bonus == 1) t.imp.level = 3;   // CityLevel3 (Luxidoor): level 3 for v > 113
        // ActionUtils.RuleArea(state, player, tile, shouldUseActions=false): claim the 3x3
        XY here(t.x, t.y);
        for (int ai : area(t.x, t.y, 1, true)) {
            GenTile& a = tiles[ai];
            if (a.ruling_city.null() || a.ruling_city == here) {
                a.owner = p.id;
                a.ruling_city = here;
                if (is_city(a)) p.cities += 1;
            }
        }
        for (int ai : area(t.x, t.y, 2, true)) {   // ExploreFromTile(..., 2, false)
            if (p.id >= 0 && p.id < 32) tiles[ai].explored_by |= 1u << p.id;
        }
    }

    void terrain_from_noise(const std::vector<float>& noise, const std::vector<int>& cities,
                            const std::vector<int>& caps, const std::vector<int>& land, double wetness,
                            double shallows) {   // 0x027d410c
        PG_PROF("mapgen: terrain_from_noise");
        std::vector<float> srt = noise;
        std::sort(srt.begin(), srt.end());
        int n = static_cast<int>(noise.size());
        float wf = F(n - 1) * F(wetness);
        int wi = mathf_round_to_int(wf);   // (Length - 1) * wetness, 0x027d4248
        float water_thr = srt.at(wi);
        float sa = F(1.0) - F(shallows);
        float sb = sa * F(wi);
        int si = mathf_round_to_int(sb);
        float shallow_thr = srt.at(si);
        std::vector<uint8_t> cityset(tiles.size(), 0);   // membership only
        for (int c : cities)
            if (c >= 0 && c < static_cast<int>(tiles.size())) cityset[c] = 1;
        for (int i = 0; i < static_cast<int>(tiles.size()); ++i) {
            GenTile& t = tiles[i];
            if (!cityset[i]) {
                float v = noise[i];
                if (v >= shallow_thr) {
                    if (v >= water_thr) {
                        t.terrain = FIELD;
                        t.altitude = 1;
                    } else {
                        t.terrain = WATER;
                        t.altitude = -1;
                    }
                } else {
                    t.terrain = OCEAN;
                    t.altitude = -2;
                }
            } else {
                auto it = std::find(caps.begin(), caps.end(), i);
                if (it == caps.end())
                    set_city(t);
                else
                    set_capital(players_[it - caps.begin()], t);
            }
        }
        for (int li : land) {
            tiles[li].altitude = 1;
            tiles[li].terrain = FIELD;
        }
    }

    bool valid_city_location(const GenTile& t) const {   // IsValidCityLocation 0x027d54a8
        if (is_water(t) || dist_to_edge(t) < 1) return false;
        for (int a : area(t.x, t.y, 2, true))
            if (tiles[a].has_imp) return false;
        return true;
    }

    void post_terrain_cities(int count) {   // AddPostTerrainCities 0x027d45d4
        PG_PROF("mapgen: post_terrain_cities");
        std::vector<int> spots;
        for (int i = 0; i < static_cast<int>(tiles.size()); ++i)
            if (valid_city_location(tiles[i])) spots.push_back(i);
        for (int k = 0; k < count; ++k) {
            if (spots.empty()) return;
            GenTile& t = tiles[spots[rgu_range_int(rng_, 0, static_cast<int>(spots.size()))]];
            set_city(t);
            for (int y = t.y - 2; y < t.y + 3; ++y) {
                for (int x = t.x - 2; x < t.x + 3; ++x) {
                    int v = x + y * W;   // GetIndexUnsafe: unchecked
                    erase_first(spots, v);
                }
            }
        }
    }

    // ---- climates / terrain --------------------------------------------------------------------------
    void add_climates() {   // AddClimates 0x027cfc00
        PG_PROF("mapgen: add_climates");
        bool normal_exists = false;
        for (const auto& p : players_)
            if (!DATA.tribes[p.tribe].has(TribeAbility::AlienClimate)) normal_exists = true;
        bool requires_fallback = !normal_exists;
        int n = static_cast<int>(players_.size());
        continents_.clear();
        for (const auto& p : players_) {
            Continent c;
            c.set_player(DATA.tribes[p.tribe], p.climate, p.skin, p.start_tile, requires_fallback);
            if (s.wetness == 0.0) {
                c.water = c.ocean = c.fish = c.whale = F(0.0);
            }
            pool_.push_back(c);
            continents_.push_back(static_cast<int>(pool_.size()) - 1);
        }
        int total = static_cast<int>(tiles.size());
        if (!(n < total)) return;
        int budget = total * 10, assigned = n;
        if (budget < 1) return;
        while (true) {
            int j = 0;
            while (j < n && assigned < total && budget > 0) {
                int ci = continents_[j];
                Continent& c = pool_[ci];
                if (c.tiles.empty() || (!requires_fallback && c.has_alien_climate)) {
                    budget -= 1;
                    j += 1;
                    continue;
                }
                int k = rgu_range_int(rng_, 0, static_cast<int>(c.tiles.size()));
                XY ck = c.tiles[k];
                const GenTile& t = at(ck);
                int tx = t.x, ty = t.y;
                const Area nb = area(tx, ty, 1, false);
                Area cand;
                for (int a : nb)
                    if (tiles[a].climate == 0 && tiles[a].altitude >= 0) cand.push_back(a);
                if (cand.empty()) {
                    for (int a : nb)
                        if (tiles[a].climate == 0) cand.push_back(a);
                    if (cand.empty()) {
                        // c.tiles[k] is (tx, ty) and a tile is listed once (it joins a list only while its climate
                        // is unset, and joining sets it), so this is the erase_first of the original by index
                        c.tiles.erase(c.tiles.begin() + k);
                        budget -= 1;
                        continue;   // same continent again (j unchanged)
                    }
                }
                GenTile& pk = tiles[cand[rgu_range_int(rng_, 0, static_cast<int>(cand.size()))]];
                pk.continent = ci;
                pk.climate = c.climate;
                pk.skin = c.skin;
                if (pk.altitude >= 0) {
                    pk.resource = 0;
                    pk.altitude = 1;
                    pk.terrain = FIELD;
                }
                c.tiles.push_back(XY(pk.x, pk.y));
                assigned += 1;
                j += 1;
            }
            if (!(assigned < total && budget >= 1)) break;
        }
    }

    static void update_altitude(GenTile& t) {   // TileData.updateAltitude table 0xf82e5c
        switch (t.terrain) {
            case WATER: t.altitude = -1; break;
            case OCEAN: t.altitude = -2; break;
            case FIELD: t.altitude = 1; break;
            case MOUNTAIN: t.altitude = 2; break;
            case FOREST: t.altitude = 1; break;
            default: break;
        }
    }

    void add_terrain() {   // AddTerrain 0x027ca724 (+ patchContinents 0x027d6de0)
        PG_PROF("mapgen: add_terrain");
        for (int ci : continents_) {
            pool_[ci].land_tile_count = 0;
            pool_[ci].tiles.clear();
        }
        for (const GenTile& t : tiles) {
            if (t.continent >= 0) {
                Continent& c = pool_[t.continent];
                c.tiles.push_back(XY(t.x, t.y));
                if (!is_water(t) && !t.has_imp) c.land_tile_count += 1;
            }
        }
        for (int ci : continents_) {
            Continent& c = pool_[ci];
            float f = c.terrain_mod(FIELD), fo = c.terrain_mod(FOREST), m = c.terrain_mod(MOUNTAIN);
            float s1 = f + fo;
            float sum = s1 + m;
            std::vector<int> bag;
            const int kinds[3] = {FIELD, MOUNTAIN, FOREST};
            const float mods[3] = {f, m, fo};
            for (int q = 0; q < 3; ++q) {
                float ratio = mods[q] / sum;
                float cnt = ratio * F(c.land_tile_count);
                if (cnt > 0.0) {
                    int k = 1;
                    while (true) {
                        bag.push_back(kinds[q]);
                        if (!(F(k) < cnt)) break;
                        k += 1;
                    }
                }
            }
            for (XY xy : c.tiles) {
                GenTile& t = at(xy);
                if (!is_water(t) && !t.has_imp) {
                    t.resource = 0;
                    if (bag.empty()) break;
                    int i = rgu_range_int(rng_, 0, static_cast<int>(bag.size()));
                    t.terrain = bag[i];
                    bag.erase(bag.begin() + i);
                    update_altitude(t);
                }
            }
        }
    }

    void make_ocean(bool convert_shallows) {   // MakeOcean 0x027cadc0
        PG_PROF("mapgen: make_ocean");
        int n = static_cast<int>(tiles.size());
        for (int i = 0; i < n; ++i) {
            GenTile& t = tiles[i];
            if (!is_water(t)) continue;
            bool below = i < (H - 1) * W && !is_water(tiles[i + W]);
            bool above = i > W && !is_water(tiles[i - W]);   // note: i == W is not tested
            bool left = pymod(i, W) != 0 && !is_water(tiles[i - 1]);
            bool right = pymod(i, W) < W - 1 && !is_water(tiles[i + 1]);
            bool land = below || above || left || right;
            if (land || convert_shallows) {
                if (land) {
                    t.terrain = WATER;
                    t.altitude = -1;
                } else {
                    t.terrain = OCEAN;
                    t.altitude = -2;
                }
            }
            if (t.resource != 0) {
                const std::vector<int>& req = DATA.resource_terrain[t.resource];
                if (!req.empty() && !contains(req, static_cast<int>(t.terrain))) t.resource = 0;
            }
        }
    }

    // ---- resources ---------------------------------------------------------------------------------
    void add_resource(int ti) {   // AddResource 0x027d5874
        float rv = rgu_value(rng_);
        float scaled = rv * F(1000.0);
        XXHash h(static_cast<uint32_t>(fcvtzs32(scaled)));
        GenTile& t = tiles[ti];
        if (t.has_imp) return;
        if (t.continent < 0) {
            t.terrain = ICE;   // error marker in the original code
            return;
        }
        const Continent& c = pool_[t.continent];
        int cands[32];
        int n_cands = 0;
        int i = 0;
        for (const auto& rr : DATA.resource_order) {
            int r = rr.first;
            const std::vector<int>& req = rr.second;
            float m = c.resource_mod(r);
            if (m == 0.0) {   // the hash value would only be compared with m: skip computing it
                i += 1;
                continue;
            }
            float hv = h.value({t.x, t.y, i});
            i += 1;
            if (hv > m) continue;
            if (r == RES_WHALE) {
                bool blocked = false;
                for (int a : area(t.x, t.y, 1, false)) {
                    const GenTile& at_ = tiles[a];
                    if (at_.resource == RES_WHALE || is_city(at_)) {
                        blocked = true;
                        break;
                    }
                }
                if (blocked) continue;
            }
            if (req.empty() || contains(req, static_cast<int>(t.terrain))) {
                if (n_cands == 32) throw std::logic_error("more than 32 resource candidates");
                cands[n_cands++] = r;
            }
        }
        if (n_cands == 0) return;
        int k = h.range_int(0, n_cands, {t.x, t.y, i});
        if (k < 0 || k >= n_cands) throw std::out_of_range("resource candidate index");
        t.has_imp = false;
        t.resource = cands[k];
    }

    void add_resources() {   // AddResources 0x027cb130
        PG_PROF("mapgen: add_resources");
        float rich = F(s.richness);
        std::vector<char> visited(tiles.size(), 0);
        std::vector<int> cities;
        for (int ti = 0; ti < static_cast<int>(tiles.size()); ++ti) {
            if (is_city(tiles[ti])) {
                const Area ar = area(tiles[ti].x, tiles[ti].y, 1, false);
                for (int a : ar) {
                    float v = rgu_value(rng_);
                    if (v < rich && !visited[a] && tiles[a].resource == 0 && !tiles[a].has_imp) add_resource(a);
                    visited[a] = 1;
                }
                cities.push_back(ti);
            }
        }
        float third = rich / F(3.0);
        for (int ci : cities) {
            const Area ar = area(tiles[ci].x, tiles[ci].y, 2, false);
            for (int a : ar) {
                if (!tiles[a].has_imp) {
                    float v = rgu_value(rng_);
                    if (v < third && !visited[a] && tiles[a].resource == 0) add_resource(a);
                }
                visited[a] = 1;
            }
        }
    }

    std::vector<int> starting_resources(const GPlayer& p) const {   // getStartingResourcesForPlayer 0x027cb708
        const std::vector<int>& res = DATA.tribes[p.tribe].starting_resource;
        if (!res.empty()) return res;
        throw std::runtime_error("tribe without startingResource: port GetResourceForTech (spec 12 §2.9)");
    }

    void add_starting_resources(const GPlayer& p, std::vector<int> res) {   // addStartingResourcesToCapital
        PG_PROF("mapgen: add_starting_resources");
        XY st = p.start_tile;
        if (st.null()) throw std::runtime_error("player without a start tile");
        const Area around = area(st.x, st.y, 1, false);
        std::vector<int> ar(around.begin(), around.end());
        shuffle(ar);
        int i = 0;
        while (i < static_cast<int>(ar.size())) {   // 1) an existing matching resource satisfies a requirement
            const GenTile& t = tiles[ar[i]];
            if (t.resource != 0 && !res.empty()) {
                for (int k = 0; k < static_cast<int>(res.size()); ++k) {
                    if (res[k] == t.resource) {
                        res.erase(res.begin() + k);
                        ar.erase(ar.begin() + i);
                        i -= 1;
                        break;
                    }
                }
            }
            i += 1;
        }
        for (int mode = 0; mode < 3; ++mode) {   // match, convert, force
            if (res.empty()) return;
            i = 0;
            while (i < static_cast<int>(res.size())) {
                const std::vector<int>& req = DATA.resource_terrain[res[i]];
                int pick = rgu_range_max(rng_, static_cast<int>(req.size()));
                if (pick < 0 || pick >= static_cast<int>(req.size())) throw std::runtime_error("list index out of range");
                int terr = req[pick];
                if (mode == 2) {
                    if (!ar.empty()) {
                        GenTile& t0 = tiles[ar[0]];
                        t0.terrain = terr;
                        t0.resource = res[i];
                        res.erase(res.begin() + i);
                        ar.erase(ar.begin());
                        i -= 1;
                    }
                    i += 1;
                    continue;
                }
                for (int k = 0; k < static_cast<int>(ar.size()); ++k) {
                    GenTile& t = tiles[ar[k]];
                    if ((mode == 0 && t.terrain == terr) || (mode == 1 && !is_water(t))) {
                        if (mode == 1) t.terrain = terr;
                        t.resource = res[i];
                        res.erase(res.begin() + i);
                        ar.erase(ar.begin() + k);
                        i -= 1;
                        break;
                    }
                }
                i += 1;
            }
        }
    }

    // ---- ruins / starfish / misc ---------------------------------------------------------------------
    std::vector<XY> corners() const {   // ExploreLightHouseTask.GetCorners 0x027ba310
        return {XY(W - 1, H - 1), XY(0, 0), XY(0, H - 1), XY(W - 1, 0)};
    }

    bool valid_lost_city(const GenTile& t) const {   // ExamineRuinsCommand.ValidLostCityLocation 0x02798968
        if (dist_to_edge(t) < 1 || t.owner != 0 || t.terrain != OCEAN) return false;
        return !near(t, 2, false, [](const GenTile& a) { return a.has_imp && (a.imp.type == CITY || a.imp.type == RUIN); });
    }

    void add_ruins(int amount) {   // AddRuins 0x027cd3d8
        PG_PROF("mapgen: add_ruins");
        std::vector<int> lst(tiles.size());
        std::iota(lst.begin(), lst.end(), 0);
        std::vector<XY> cs = corners();
        shuffle(lst);
        int water = 0, placed = 0;
        for (int ti : lst) {
            GenTile& t = tiles[ti];
            if (contains(cs, XY(t.x, t.y))) continue;
            if (is_water(t) && amount < water) continue;
            if (near(t, 1, true, [](const GenTile& a) { return a.has_imp && a.imp.type == CITY; })) continue;
            if (near(t, 2, true, [](const GenTile& a) { return a.has_imp && a.imp.type == RUIN; })) continue;
            if (near(t, 2, true, [](const GenTile& a) { return a.has_imp && a.owner != 0 && a.imp.type == CITY; }))
                continue;
            if (is_water(t) && !valid_lost_city(t)) continue;
            t.has_imp = true;
            t.imp = improvement(RUIN, 1, 0, 0, 1);
            placed += 1;
            water += is_water(t) ? 1 : 0;
            if (!(placed <= amount)) return;
        }
    }

    void add_starfish(float amount) {   // AddStarfish 0x027cd7bc
        PG_PROF("mapgen: add_starfish");
        if (amount <= 0.0) return;
        int n = static_cast<int>(tiles.size()), placed = 0;
        for (int it = 0; it < n; ++it) {
            GenTile& t = tiles[rgu_range_max(rng_, n)];
            if (is_water(t) && !t.has_imp) {
                bool blocked = near(t, 1, false, [](const GenTile& a) {
                    return (a.has_imp && a.imp.type == CITY) || a.resource == RES_STARFISH;
                });
                if (!blocked) {
                    t.resource = RES_STARFISH;
                    placed += 1;
                    if (amount <= F(placed)) return;
                }
            }
        }
    }

    // ---- island generator (Continents / Pangea) ------------------------------------------------------
    Area area_orth(int cx, int cy) const {   // GetArea(map, c, 1, allowDiagonal=false): x outer
        Area out;
        const int dx[4] = {-1, 0, 0, 1};
        const int dy[4] = {0, -1, 1, 0};
        for (int k = 0; k < 4; ++k) {
            int i = tile_index(cx + dx[k], cy + dy[k]);
            if (i >= 0) out.push_back(i);
        }
        return out;
    }

    struct IslandCtx {
        const std::vector<float>* noise = nullptr;
        std::vector<uint8_t> broken;   // per tile index: a set (only membership is asked)
        int panic = 1000;
        int completed = 0;
    };
    std::vector<XY> expand_list_, city_list_;   // reused shuffled copies of a continent's tiles

    void expand_continent(int ci, IslandCtx& ctx) {   // <AddContinents>g__expandContinent 0x027d1e38
        PG_PROF("mapgen: expand_continent");
        std::vector<XY>& lst = expand_list_;
        lst.assign(pool_[ci].tiles.begin(), pool_[ci].tiles.end());
        shuffle(lst);
        for (XY xy : lst) {
            if (ctx.broken[xy.x + xy.y * W]) continue;
            Area nb = area_orth(xy.x, xy.y);
            shuffle(nb);
            int best = -1;
            float bs = F(0.0);
            for (int ti : nb) {
                const GenTile& t = tiles[ti];
                if (t.continent >= 0) continue;
                float sc = (*ctx.noise)[t.x + t.y * W] + F(1.0);
                int d = dist_to_edge(t);
                if (map_type_ == MapType::Continents) {
                    float q = F(d) / F(-5.0);
                    sc = sc + q;
                } else if (map_type_ == MapType::Pangea) {
                    float q = d != 0 ? F(-1.0) / F(d) : -std::numeric_limits<float>::infinity();
                    sc = sc + q;
                }
                for (int ai : area(t.x, t.y, 1, false)) {
                    const GenTile& a = tiles[ai];
                    if (a.continent < 0 || a.continent == ci) continue;
                    if (a.altitude >= 0) {
                        sc = sc - rgu_range_float(rng_, F(0.5), F(3.0));
                        if (a.x == t.x || a.y == t.y) sc = sc + F(-10.0);
                    } else {
                        sc = sc - rgu_range_float(rng_, F(0.0), F(0.5));
                    }
                }
                if (sc > bs) {
                    bs = sc;
                    best = ti;
                }
            }
            if (best >= 0) {
                GenTile& b = tiles[best];
                b.continent = ci;
                b.altitude = 1;
                b.terrain = FIELD;
                b.resource = 0;
                ctx.completed += 1;
                pool_[ci].tiles.push_back(XY(b.x, b.y));
                return;
            }
            ctx.broken[xy.x + xy.y * W] = 1;
        }
        ctx.panic -= 1;
    }

    void add_continents(const std::vector<int>& seeds, const std::vector<float>& noise, int populated) {   // 0x027ceb58
        PG_PROF("mapgen: add_continents");
        int n = static_cast<int>(seeds.size()), P = static_cast<int>(players_.size());
        int N = static_cast<int>(tiles.size());
        continents_.clear();
        for (int i : seeds) {
            GenTile& t = tiles.at(i);
            pool_.push_back(Continent());
            int ci = static_cast<int>(pool_.size()) - 1;
            pool_[ci].number_of_capitals = 0;
            t.continent = ci;
            t.altitude = 1;
            t.terrain = FIELD;
            pool_[ci].tiles.push_back(XY(t.x, t.y));
            continents_.push_back(ci);
        }
        float a = F(1.0) - F(s.wetness);
        float T = a * F(N);
        if (n >= 2) {
            float b = F(0.5) / F(n);
            float c = b + F(1.0);
            T = c * T;
        }
        int j = 0;
        for (size_t k = 0; k < players_.size(); ++k) {
            pool_[continents_.at(j)].number_of_capitals += 1;
            j = j + 1 < populated ? j + 1 : 0;
        }
        float half = T * F(0.5);
        float per_cap = half / F(P);
        float half2 = T * F(0.5);
        float rest = T - half2;
        float base = rest / F(n);
        IslandCtx ctx;
        ctx.noise = &noise;
        ctx.broken.assign(tiles.size(), 0);
        ctx.completed = n;
        for (size_t q = 0; q < continents_.size(); ++q) {
            int ci = continents_[q];
            int it = 0;
            while (true) {
                float lhs = F(static_cast<double>(pool_[ci].tiles.size()));
                float pc = per_cap * F(pool_[ci].number_of_capitals);
                float rhs = base + pc;
                if (!(lhs < rhs && it < 1000)) break;
                it += 1;
                expand_continent(ci, ctx);
            }
        }
    }

    bool is_good_city_location(const GenTile& t) const {   // IsGoodCityLocation 0x027d078c
        return valid_city_location(t) && dist_to_edge(t) > 1 && std::min(t.x, W - 1 - t.x) != 3 &&
               std::min(t.y, H - 1 - t.y) != 3;
    }

    bool forced_city_location(const GenTile& t) const {   // IsValidForcedCityLocationOnSameContinent 0x027d1c58
        if (dist_to_edge(t) <= 0) return false;
        bool found = false;
        for (int ai : area(t.x, t.y, 1, false)) {
            const GenTile& a = tiles[ai];
            if (a.altitude >= 0) {
                if (a.continent == t.continent)
                    found = true;
                else
                    return false;
            }
        }
        if (!found) return false;
        for (int ai : area(t.x, t.y, 2, true))
            if (tiles[ai].has_imp) return false;
        return true;
    }

    bool add_city_to_continent(int ci) {   // AddCityToContinent 0x027d03e4
        if (pool_[ci].tiles.size() < 2) return false;
        std::vector<XY>& lst = city_list_;
        lst.assign(pool_[ci].tiles.begin(), pool_[ci].tiles.end());
        shuffle(lst);
        for (XY xy : lst) {
            GenTile& t = at(xy);
            if (is_good_city_location(t)) {
                set_city(t);
                return true;
            }
        }
        for (XY xy : lst) {
            GenTile& t = at(xy);
            if (forced_city_location(t)) {
                set_city(t);
                return false;
            }
        }
        return false;
    }

    void add_cities_to_continents() {   // AddCitiesToContintents 0x027cf15c
        PG_PROF("mapgen: add_cities_to_continents");
        int n = static_cast<int>(continents_.size());
        int fails = 0, i = 0;
        while (fails < n) {
            bool ok = add_city_to_continent(continents_[i]);
            fails = ok ? 0 : fails + 1;
            i = i + 1 >= n ? 0 : i + 1;
        }
    }

    bool is_near_capital(const GenTile& t, int r) const {   // IsNearCapital(map, t, r, includeCenter=true)
        return near(t, r, true, [](const GenTile& a) { return a.has_imp && a.owner != 0 && a.imp.type == CITY; });
    }

    int capital_radius() const { return domain_size(W - 1, static_cast<int>(players_.size())) > 4 ? 3 : 2; }

    bool valid_capital_location(const GenTile& t) const {   // IsValidCapitalLocation 0x027d06d8
        return is_good_city_location(t) && !is_near_capital(t, capital_radius());
    }

    std::optional<XY> best_city_coordinates(const std::vector<XY>& coords, const std::vector<int>& capitals) const {
        int min_d = domain_size(W - 1, static_cast<int>(players_.size())) > 4 ? 4 : 3;   // MinCapitalDistance
        std::optional<XY> best;
        float bs = F(0.0);
        for (XY xy : coords) {
            const GenTile& t = tiles[xy.y * W + xy.x];
            if (!(t.has_imp && t.imp.type == CITY && t.owner == 0)) continue;
            float d = F(20.0);
            for (int ci : capitals) {
                float cd = F(cheb(t.x, t.y, tiles[ci].x, tiles[ci].y));
                if (cd < d) d = cd;
            }
            if (F(min_d) <= d) {
                int water = 0;
                for (int ai : area(t.x, t.y, 1, false))
                    if (is_water(tiles[ai])) water += 1;
                float sc = d;
                if (water > 1) {
                    sc = d + F(1.0);
                    if (water > 6) sc = sc + F(-1.0);
                }
                if (dist_to_edge(t) > 1 && bs < sc) {
                    bs = sc;
                    best = XY(t.x, t.y);
                }
            }
        }
        return best;
    }

    bool capital_position_possible(const GenTile& t) const {   // IsCapitalPositionPossible 0x027d19e8
        if (dist_to_edge(t) < 2) return false;
        for (int ai : area(t.x, t.y, 2, true))
            if (tiles[ai].has_imp) return false;
        return !is_near_capital(t, capital_radius());
    }

    std::optional<XY> emergency_city_position() {   // GetEmergencyCityPosition 0x027d1738
        std::vector<int> spots;
        for (int i = 0; i < static_cast<int>(tiles.size()); ++i)
            if (valid_capital_location(tiles[i])) spots.push_back(i);
        if (!spots.empty()) {
            const GenTile& t = tiles[spots[rgu_range_int(rng_, 0, static_cast<int>(spots.size()))]];
            return XY(t.x, t.y);
        }
        for (const GenTile& t : tiles)
            if (capital_position_possible(t)) return XY(t.x, t.y);
        return std::nullopt;
    }

    bool try_add_capital_to_continent(GPlayer& p, int ci, std::vector<int>& capitals) {   // 0x027d1004
        std::optional<XY> a;
        if (ci >= 0) a = best_city_coordinates(pool_[ci].tiles, capitals);
        if (!a) {
            a = emergency_city_position();
            if (!a) return false;
        }
        int ti = a->y * W + a->x;
        GenTile& t = tiles[ti];
        set_city(t);
        t.owner = p.id;   // temporary marker read back by the caller
        capitals.push_back(ti);
        return true;
    }

    GPlayer& player_by_id(int pid) {
        for (auto& p : players_)
            if (p.id == pid) return p;
        throw std::runtime_error("StopIteration: no player with that id");
    }

    bool try_add_capitals_to_continents(int populated) {   // TryAddCapitalsToContintents 0x027cf1e8
        PG_PROF("mapgen: try_add_capitals_to_continents");
        std::vector<int> capitals;
        int j = 0;
        for (auto& p : players_) {
            if (!try_add_capital_to_continent(p, continents_.at(j), capitals)) return false;
            j = j + 1 < populated ? j + 1 : 0;
        }
        std::vector<int> snapshot = capitals;   // re-place every capital once, now that all exist
        for (int ti : snapshot) {
            if (tiles[ti].continent >= 0) {
                GPlayer& p = player_by_id(tiles[ti].owner);
                tiles[ti].owner = 0;
                erase_first(capitals, ti);
                if (!try_add_capital_to_continent(p, tiles[ti].continent, capitals)) return false;
            }
        }
        for (int ti : capitals) {
            GPlayer& p = player_by_id(tiles[ti].owner);
            tiles[ti].owner = 0;
            set_capital(p, tiles[ti]);
        }
        return true;
    }

    bool try_add_capitals_tight() {   // TryAddCapitalsToContentsTight 0x027cf77c
        PG_PROF("mapgen: try_add_capitals_tight");
        std::vector<int> capitals;
        int k = 0;
        for (auto& p : players_) {
            while (true) {
                if (k >= static_cast<int>(tiles.size())) return false;
                if (valid_capital_location(tiles[k])) break;
                k += 1;
            }
            GenTile& t = tiles[k];
            set_city(t);
            t.owner = p.id;
            capitals.push_back(k);
        }
        for (int ti : capitals) {
            GPlayer& p = player_by_id(tiles[ti].owner);
            tiles[ti].owner = 0;
            set_capital(p, tiles[ti]);
        }
        return true;
    }

    bool try_islands() {   // TryGenerateMapFromIslands 0x027c9d3c
        PG_PROF("mapgen: try_islands");
        int N = static_cast<int>(tiles.size()), P = static_cast<int>(players_.size());
        std::vector<float> noise = make_noise({}, s.wetness);
        smooth(noise, {}, s.smoothIterations, s.surroundingSpaceValue);
        std::vector<int> seeds;
        if (map_type_ == MapType::Continents) {
            std::vector<int> cand;
            for (int k = 2; k < 8; ++k) {
                float a = F(1.0) - F(s.wetness);
                float f = a * F(cdiv_i(N, k));
                if (!(f > 200.0 || f < 30.0)) cand.push_back(k);
            }
            int pick = rgu_range_int(rng_, 0, static_cast<int>(cand.size()));
            if (pick < 0 || pick >= static_cast<int>(cand.size())) throw std::runtime_error("list index out of range");
            seeds = capital_positions(cand[pick]);
        }
        if (map_type_ == MapType::Pangea) seeds.push_back((W >> 1) + (H >> 1) * W);
        int c = static_cast<int>(seeds.size());
        if (c >= 2) {
            while (true) {
                float f = F(P) / F(c);
                if (f < 1.0) f = F(1.0);
                if (f >= 2.0 || f == 1.0) break;
                if (c <= 2) {
                    c = 1;
                    break;
                }
                c -= 1;
            }
        }
        int populated = c;
        add_continents(seeds, noise, populated);
        add_cities_to_continents();
        if (!try_add_capitals_to_continents(populated)) {
            for (GenTile& t : tiles) {   // ClearCitiesFromMap
                t.has_imp = false;
                t.imp = GenImprovement();
                t.owner = 0;
            }
            if (!try_add_capitals_tight()) return false;
            add_cities_to_continents();
        }
        std::vector<int> lst(tiles.size());   // extra one-tile villages in open water
        std::iota(lst.begin(), lst.end(), 0);
        shuffle(lst);
        float wn = F(s.wetness) * F(N);
        float wq = wn / F(50.0);
        int n = fcvtzs32(wq);
        for (int ti : lst) {
            GenTile& t = tiles[ti];
            if (!is_water(t) || t.has_imp || dist_to_edge(t) < 1) continue;
            bool land_near = false;
            for (int ai : area(t.x, t.y, 1, false))
                if (!is_water(tiles[ai])) {
                    land_near = true;
                    break;
                }
            if (land_near) continue;
            if (near(t, 2, true, [](const GenTile& a) { return a.has_imp && a.imp.type == CITY; })) continue;
            set_city(t);
            n -= 1;
            if (!(n > 0)) break;
        }
        add_climates();
        return true;
    }

    // ---- pipeline ----------------------------------------------------------------------------------
    MapGenResult generate_noise() {
        PG_PROF("mapgen: generate_noise");
        int P = static_cast<int>(players_.size());
        std::vector<int> land;
        std::vector<int> caps = capital_positions(P);
        int k = fcvtzs32(F(W) * F(0.33));
        int domain = k * k - static_cast<int>(caps.size());
        int total_cities = fcvtzs32(F(s.postTerrainCityDensity) * F(domain));
        int sub_count = std::max(s.minSuburbCount, std::min(s.maxSuburbCount, cdiv_i(total_cities, P)));
        std::vector<int> subs = suburbs(caps, sub_count, land);
        std::vector<int> cities = caps;
        cities.insert(cities.end(), subs.begin(), subs.end());
        int city_count = fcvtzs32(F(s.preTerrainCityDensity) * F(domain - static_cast<int>(subs.size())));
        pre_terrain_cities(cities, city_count);
        land.insert(land.end(), cities.begin(), cities.end());
        std::vector<int> noise_land = land;
        for (int c : caps)
            for (int d : {1, -1, W, -W}) noise_land.push_back(c + d);
        std::vector<float> noise = make_noise(noise_land, s.wetness);
        smooth(noise, land, s.smoothIterations, s.surroundingSpaceValue);
        terrain_from_noise(noise, cities, caps, land, s.wetness, s.shallowPercentOfWater);
        post_terrain_cities(total_cities - city_count);
        add_climates();
        return finish();
    }

    MapGenResult finish() {   // GenerateInternal after the generator branch (spec 12 §2 steps 3-13)
        PG_PROF("mapgen: finish");
        add_terrain();
        make_ocean(s.shallowPercentOfWater == 0.0);
        for (XY c : corners()) {   // AddLightHouseImprovements (ShouldUseLighthouseTasks == true)
            GenTile& t = at(c);
            t.has_imp = true;
            t.imp = improvement(LIGHTHOUSE, 1, 0, 0, 0);
            if (!is_water(t)) t.terrain = FIELD;
        }
        add_resources();
        for (const GPlayer& p : players_) {
            add_starting_resources(p, starting_resources(p));
            XY st = p.start_tile;
            for (int ai : area(st.x, st.y, 1, false)) {
                tiles[ai].climate = p.climate;
                tiles[ai].skin = p.skin;
            }
        }
        make_ocean(s.shallowPercentOfWater == 0.0);
        for (const GPlayer& p : players_) {   // Flooded tribes (Aquarion)
            if (DATA.tribes[p.tribe].has(TribeAbility::Flooded)) {
                const GenTile& cap = at(p.start_tile);
                int cc = cap.climate, cs = cap.skin;
                for (GenTile& t : tiles) {
                    if (t.climate == cc && t.skin == cs && (t.terrain == FOREST || t.terrain == FIELD))
                        t.effects |= uint8_t(1u << TileEffect::Flooded);   // TileData.Flood
                }
            }
        }
        add_ruins(cdiv_i(static_cast<int>(tiles.size()), 40));
        float sf = F(static_cast<double>(tiles.size())) * F(s.wetness);   // tiles * wetness / 25
        add_starfish(sf / F(25.0));
        for (const GPlayer& p : players_) {   // PrepareAlienClimates
            const TribeData& tr = DATA.tribes[p.tribe];
            if (tr.has(TribeAbility::AlienClimate) && tr.type == POLARIS) {
                for (int ai : area(p.start_tile.x, p.start_tile.y, 1, true))
                    if (is_water(tiles[ai])) tiles[ai].terrain = ICE;
            }
        }
        MapGenResult r;
        r.width = W;
        r.height = H;
        for (const GPlayer& p : players_) r.start_tiles.push_back(p.start_tile);
        r.tiles = std::move(tiles);   // the generator is done with them
        return r;
    }
};

MapType map_type_for_preset(int preset) {   // setup.py: MapPreset(x).name, None -> "Continents"
    switch (preset) {
        case MapPreset::Dryland: return MapType::Dryland;
        case MapPreset::Lakes: return MapType::Lakes;
        case MapPreset::Continents: return MapType::Continents;
        case MapPreset::Archipelago: return MapType::Archipelago;
        case MapPreset::WaterWorld: return MapType::WaterWorld;
        case MapPreset::Pangea: return MapType::Pangea;
        case MapPreset::None: return MapType::Continents;
        default: throw std::invalid_argument("unknown map preset " + std::to_string(preset));
    }
}

}  // namespace

MapGenResult generate_map(int seed, int width, const std::vector<MapGenPlayer>& players, int preset) {
    PG_PROF("mapgen: generate_map");
    MapGen gen(static_cast<int32_t>(seed), width, players, map_type_for_preset(preset));
    return gen.generate();
}

}  // namespace pg
