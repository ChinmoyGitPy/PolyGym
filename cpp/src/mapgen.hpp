// Map generator (port of polygym/engine/mapgen.py): MapGenerator.GenerateInternal for game version >= 115,
// the noise generator and the island generator (Continents / Pangea, with the noise fallback).
#pragma once

#include <cstdint>
#include <vector>

#include "state.hpp"

namespace pg {

struct MapGenPlayer {
    int tribe = 0;     // TribeType
    int climate = 0;   // the climate TribeType (normally the tribe's own)
    int skin = 0;      // SkinType
};

struct GenImprovement {
    int type = 0;
    int level = 1;
    int founded = 0;
    int border_size = 1;
    int production = 1;
};

struct GenTile {
    int x = 0, y = 0;
    int terrain = Terrain::Water;
    int altitude = -1;
    int climate = 0;
    int skin = 0;
    int owner = 0;
    bool has_imp = false;
    GenImprovement imp;
    int resource = 0;          // 0 = None
    int continent = -1;        // index into the generator's continents, -1 = None
    int capital_of = 0;
    XY ruling_city;
    uint8_t effects = 0;       // TileEffect bits (the generator only adds Flooded)
    uint32_t explored_by = 0;  // bit p for player id p
};

struct MapGenResult {
    int width = 0, height = 0;
    std::vector<GenTile> tiles;     // y * width + x
    std::vector<XY> start_tiles;    // per generator player, in order
};

// `preset` is a MapPreset value; MapPreset::None generates Continents (setup.py does the same mapping).
MapGenResult generate_map(int seed, int width, const std::vector<MapGenPlayer>& players, int preset);

}  // namespace pg
