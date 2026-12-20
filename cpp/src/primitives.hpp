// Bit-exact primitives (port of polygym/engine/primitives.py): legacy .NET System.Random, xxHash32 and the
// HashFunction API behind GameState.RandomHash, the game's rounding helpers, combat integer maths, tech prices.
//
// Float semantics: every value the Python code wraps in F32 is a C++ float here, every Python float is a
// double, and the build disables floating-point contraction (no FMA), so results match numpy bit for bit.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace pg {

constexpr int32_t INT_MAX32 = 2147483647;
constexpr int32_t INT_MIN32 = -2147483647 - 1;

inline int32_t i32(int64_t x) { return static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(x))); }

// C# (int)float/double cast on ARM64 (FCVTZS): truncate toward zero, saturate, NaN -> 0.
inline int32_t fcvtzs32(double f) {
    if (f != f) return 0;
    if (f >= 2147483647.0) return INT_MAX32;
    if (f <= -2147483648.0) return INT_MIN32;
    return static_cast<int32_t>(f);
}

inline float f32(double x) { return static_cast<float>(x); }

// ---------------------------------------------------------------------------------------------
// System.Random (legacy .NET Framework algorithm)
// ---------------------------------------------------------------------------------------------
class DotNetRandom {
public:
    explicit DotNetRandom(int32_t seed) {
        int32_t subtraction = seed == INT_MIN32 ? INT_MAX32 : (seed < 0 ? -seed : seed);
        int32_t mj = i32(int64_t(MSEED) - subtraction);
        sa_[55] = mj;
        int32_t mk = 1;
        for (int i = 1; i < 55; ++i) {
            int ii = (21 * i) % 55;
            sa_[ii] = mk;
            mk = i32(int64_t(mj) - mk);
            if (mk < 0) mk = i32(int64_t(mk) + MBIG);
            mj = sa_[ii];
        }
        for (int k = 1; k < 5; ++k) {
            for (int i = 1; i < 56; ++i) {
                sa_[i] = i32(int64_t(sa_[i]) - sa_[1 + (i + 30) % 55]);
                if (sa_[i] < 0) sa_[i] = i32(int64_t(sa_[i]) + MBIG);
            }
        }
        inext_ = 0;
        inextp_ = 21;
    }

    int32_t next() { return internal_sample(); }

    int32_t next(int32_t max_value) {          // Next(maxValue)
        if (max_value < 0) throw std::invalid_argument("maxValue < 0");
        return static_cast<int32_t>(sample() * max_value);
    }

    int32_t next(int32_t lo, int32_t hi) {     // Next(minValue, maxValue)
        if (lo > hi) throw std::invalid_argument("minValue > maxValue");
        int64_t rng = int64_t(hi) - lo;
        if (rng <= INT_MAX32) return static_cast<int32_t>(static_cast<int64_t>(sample() * double(rng)) + lo);
        return static_cast<int32_t>(static_cast<int64_t>(sample_large() * double(rng)) + lo);
    }

    double next_double() { return sample(); }

private:
    static constexpr int32_t MBIG = INT_MAX32;
    static constexpr int32_t MSEED = 161803398;
    int32_t sa_[56] = {0};
    int inext_ = 0, inextp_ = 21;

    int32_t internal_sample() {
        int loc_inext = inext_ + 1;
        if (loc_inext >= 56) loc_inext = 1;
        int loc_inextp = inextp_ + 1;
        if (loc_inextp >= 56) loc_inextp = 1;
        int32_t ret = i32(int64_t(sa_[loc_inext]) - sa_[loc_inextp]);
        if (ret == MBIG) ret -= 1;
        if (ret < 0) ret = i32(int64_t(ret) + MBIG);
        sa_[loc_inext] = ret;
        inext_ = loc_inext;
        inextp_ = loc_inextp;
        return ret;
    }
    double sample() { return internal_sample() * (1.0 / MBIG); }
    double sample_large() {
        int32_t result = internal_sample();
        if (internal_sample() % 2 == 0) result = -result;
        double d = double(result) + (INT_MAX32 - 1);
        return d / (2.0 * INT_MAX32 - 1);
    }
};

// RandomGeneratorUtils wrappers
inline float rgu_value(DotNetRandom& r) { return static_cast<float>(r.next_double()); }
inline int32_t rgu_range_int(DotNetRandom& r, int32_t lo, int32_t hi) { return r.next(lo, hi); }
inline int32_t rgu_range_max(DotNetRandom& r, int32_t hi) { return r.next(hi); }
inline float rgu_range_float(DotNetRandom& r, float lo, float hi) {
    double d = double(float(hi - lo));
    return static_cast<float>(r.next_double() * d + double(lo));
}

// ---------------------------------------------------------------------------------------------
// xxHash32 over little-endian 32-bit words
// ---------------------------------------------------------------------------------------------
namespace xxh {
constexpr uint32_t P1 = 2654435761u, P2 = 2246822519u, P3 = 3266489917u, P4 = 668265263u, P5 = 374761393u;
inline uint32_t rotl(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }
}  // namespace xxh

// xxHash32 of `n` 32-bit words (BitConverter.GetBytes of each int, concatenated).
inline uint32_t xxhash32_words(const uint32_t* w, size_t n, uint32_t seed) {
    using namespace xxh;
    size_t len = n * 4;
    size_t i = 0;
    uint32_t h;
    if (len >= 16) {
        uint32_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        while (i + 4 <= n) {
            v1 = rotl(v1 + w[i] * P2, 13) * P1;
            v2 = rotl(v2 + w[i + 1] * P2, 13) * P1;
            v3 = rotl(v3 + w[i + 2] * P2, 13) * P1;
            v4 = rotl(v4 + w[i + 3] * P2, 13) * P1;
            i += 4;
        }
        h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
    } else {
        h = seed + P5;
    }
    h += static_cast<uint32_t>(len);
    for (; i < n; ++i) h = rotl(h + w[i] * P3, 17) * P4;
    h ^= h >> 15;
    h *= P2;
    h ^= h >> 13;
    h *= P3;
    h ^= h >> 16;
    return h;
}

// xxHash32 over arbitrary bytes (only used by the self-test).
uint32_t xxhash32_bytes(const uint8_t* data, size_t n, uint32_t seed);

struct XXHash {
    uint32_t seed = 0;
    XXHash() = default;
    explicit XXHash(uint32_t s) : seed(s) {}

    uint32_t hash(std::initializer_list<int32_t> ints) const {
        uint32_t w[8];
        size_t n = 0;
        for (int32_t v : ints) w[n++] = static_cast<uint32_t>(v);
        return xxhash32_words(w, n, seed);
    }
    uint32_t hash_u(std::initializer_list<uint32_t> ints) const {
        uint32_t w[8];
        size_t n = 0;
        for (uint32_t v : ints) w[n++] = v;
        return xxhash32_words(w, n, seed);
    }
    // HashFunction.Value: float32(hash) * 2^-32, in [0, 1].
    float value(std::initializer_list<int32_t> ints) const {
        return static_cast<float>(hash(ints)) * 0x1p-32f;
    }
    // HashFunction.Range(int min, int max, ...): min + hash % (max - min), 64-bit maths on the zero-extended hash.
    int32_t range_int(int32_t lo, int32_t hi, std::initializer_list<int32_t> ints) const {
        int64_t h = hash(ints);
        int32_t span = i32(int64_t(hi) - lo);
        int32_t q = span == 0 ? 0 : i32(h / span);
        return i32(h - int64_t(q) * span + lo);
    }
    // HashFunction.Range(float min, float max, ...): (max - min) * (float)hash * 2^-32 + min, in float32.
    float range_float(float lo, float hi, std::initializer_list<int32_t> ints) const {
        float h = static_cast<float>(hash(ints));
        float d = hi - lo;
        float a = d * h;
        float b = a * 0x1p-32f;
        return b + lo;
    }
};

// ---------------------------------------------------------------------------------------------
// Rounding and combat maths
// ---------------------------------------------------------------------------------------------
// UnityEngine.Mathf.RoundToInt(float): widened to double, Math.Round (half to even).
inline int32_t mathf_round_to_int(float f) { return fcvtzs32(std::nearbyint(double(f))); }

// System.Math.Round(double), half to even (the default rounding mode).
inline double round_half_even(double x) { return std::nearbyint(x); }

// BattleHelpers.Round(int): nearest multiple of 10, halves rounded up (C# remainder keeps the dividend's sign).
inline int64_t battle_round(int64_t x) {
    int64_t rem = x % 10;
    if (rem >= 5) return x + (10 - rem);
    return x - rem;
}

// C# integer division (truncates toward zero) -- the same as C++ on int64.
inline int64_t cdiv(int64_t a, int64_t b) { return a / b; }

// Python floor division (only for operands where it differs from truncation).
inline int64_t floordiv(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

// GameLogicData.GetTechPrice: float (tier+4) + (cities-1)*tier, x0.66666f (bits 0x3f2aaa3b, the reference engine
// menu.rs) with Literacy, CeilToInt.
inline int tech_price_formula(int tier, int cities, bool literacy) {
    float p = float(tier + 4) + float((cities - 1) * tier);
    if (literacy) p = p * static_cast<float>(0.66666);
    return static_cast<int>(std::ceil(double(p)));
}

}  // namespace pg
