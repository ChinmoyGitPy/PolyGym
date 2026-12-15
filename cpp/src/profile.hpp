// Optional inclusive-time profiler for development builds (compile with -DPG_PROFILE). No cost otherwise.
#pragma once

#ifdef PG_PROFILE
#include <chrono>
#include <cstdio>
#include <vector>

namespace pg {
struct ProfEntry {
    const char* name;
    double seconds;
    long long calls;
};
inline std::vector<ProfEntry>& prof_table() {
    static std::vector<ProfEntry> t;
    return t;
}
inline int prof_register(const char* name) {
    prof_table().push_back({name, 0.0, 0});
    return static_cast<int>(prof_table().size()) - 1;
}
struct ScopedTimer {
    int id;
    std::chrono::steady_clock::time_point t0;
    explicit ScopedTimer(int i) : id(i), t0(std::chrono::steady_clock::now()) {}
    ~ScopedTimer() {
        auto& e = prof_table()[id];
        e.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        e.calls += 1;
    }
};
inline void prof_report() {
    for (const auto& e : prof_table())
        std::printf("%-40s %10.3f s %12lld calls %10.2f us/call\n", e.name, e.seconds, e.calls,
                    e.calls ? e.seconds * 1e6 / double(e.calls) : 0.0);
}
}  // namespace pg
#define PG_PROF_CAT2(a, b) a##b
#define PG_PROF_CAT(a, b) PG_PROF_CAT2(a, b)
#define PG_PROF(name)                                         \
    static const int PG_PROF_CAT(pg_prof_id_, __LINE__) = ::pg::prof_register(name); \
    ::pg::ScopedTimer PG_PROF_CAT(pg_prof_t_, __LINE__)(PG_PROF_CAT(pg_prof_id_, __LINE__))
#else
#define PG_PROF(name) ((void)0)
#endif
