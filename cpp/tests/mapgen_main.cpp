// Standalone harness for the C++ map generator (cpp/src/mapgen.cpp), used by cpp/tests/compare_mapgen.py.
//
//   mapgen_main <seed> <width> <preset_int> <tribe1> [<tribe2> ...]
//   mapgen_main --batch      (one "seed width preset t1 t2 ..." job per stdin line; each output ends with END)
//
// Players are set up as setup.py's create_game passes them: (tribe, DATA.tribes[t].climate, skin 0).
// Output: one line per tile, "T x y terrain altitude climate skin owner imp resource continent capital_of ruling
// effects explored", where imp is "-" or "type,level,founded,border,production" and ruling is "-" or "x,y";
// then one "S x y" line per player start tile. A generator failure prints "ERROR <message>".
#include <cstdio>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "mapgen.hpp"

using namespace pg;

static void run(long long seed, int width, int preset, const std::vector<int>& tribes, std::string& out) {
    std::vector<MapGenPlayer> players;
    for (int t : tribes) {
        MapGenPlayer p;
        p.tribe = t;
        p.climate = DATA.tribes[t].climate;
        p.skin = 0;
        players.push_back(p);
    }
    char buf[256];
    try {
        MapGenResult r = generate_map(i32(seed), width, players, preset);
        for (const GenTile& t : r.tiles) {
            std::string imp = "-";
            if (t.has_imp) {
                std::snprintf(buf, sizeof buf, "%d,%d,%d,%d,%d", t.imp.type, t.imp.level, t.imp.founded,
                              t.imp.border_size, t.imp.production);
                imp = buf;
            }
            std::string ruling = "-";
            if (!t.ruling_city.null()) {
                std::snprintf(buf, sizeof buf, "%d,%d", t.ruling_city.x, t.ruling_city.y);
                ruling = buf;
            }
            std::snprintf(buf, sizeof buf, "T %d %d %d %d %d %d %d %s %d %d %d %s %u %u\n", t.x, t.y, t.terrain,
                          t.altitude, t.climate, t.skin, t.owner, imp.c_str(), t.resource, t.continent, t.capital_of,
                          ruling.c_str(), unsigned(t.effects), unsigned(t.explored_by));
            out += buf;
        }
        for (XY s : r.start_tiles) {
            std::snprintf(buf, sizeof buf, "S %d %d\n", s.x, s.y);
            out += buf;
        }
    } catch (const std::exception& e) {
        out += "ERROR ";
        out += e.what();
        out += "\n";
    }
}

static bool parse_job(const std::string& line, long long& seed, int& width, int& preset, std::vector<int>& tribes) {
    std::istringstream is(line);
    if (!(is >> seed >> width >> preset)) return false;
    tribes.clear();
    int t;
    while (is >> t) tribes.push_back(t);
    return !tribes.empty();
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--batch") {
        std::ios::sync_with_stdio(false);
        std::string line;
        while (std::getline(std::cin, line)) {
            long long seed;
            int width, preset;
            std::vector<int> tribes;
            std::string out;
            if (!parse_job(line, seed, width, preset, tribes)) {
                if (line.find_first_not_of(" \r\n\t") == std::string::npos) continue;
                out = "ERROR bad job line\n";
            } else {
                run(seed, width, preset, tribes, out);
            }
            out += "END\n";
            std::fwrite(out.data(), 1, out.size(), stdout);
        }
        std::fflush(stdout);
        return 0;
    }
    if (argc < 5) {
        std::fprintf(stderr, "usage: mapgen_main <seed> <width> <preset_int> <tribe1> [<tribe2> ...] | --batch\n");
        return 2;
    }
    std::string job;
    for (int i = 1; i < argc; ++i) {
        job += argv[i];
        job += ' ';
    }
    long long seed;
    int width, preset;
    std::vector<int> tribes;
    if (!parse_job(job, seed, width, preset, tribes)) {
        std::fprintf(stderr, "bad arguments\n");
        return 2;
    }
    std::string out;
    run(seed, width, preset, tribes, out);
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}
