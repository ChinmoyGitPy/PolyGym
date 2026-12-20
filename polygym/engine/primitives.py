"""
Bit-exact reference implementations of the low-level primitives used by The Battle of
Polytopia game logic (game version 124, GameLogicData v28), as verified in libil2cpp.so.

Run `python primitives.py` to execute the self-tests (known public test vectors plus
cross-checks between equivalent formulations).

Contents
  DotNetRandom          legacy .NET Framework System.Random (Knuth subtractive, MSEED 161803398);
                        used by MapGenerator (`new System.Random(seed)`) and RandomGeneratorUtils
  rgu_*                 RandomGeneratorUtils wrappers (Value, Range(int,int), Range(int), Range(float,float))
  xxhash32 / XXHash     xxHash32 over little-endian int/uint arrays (XXHash.GetHash(int[]/uint[]))
  HashFunction methods  Value / Range(int) / Range(float) on top of XXHash (GameState.RandomHash)
  mathf_round_to_int    UnityEngine.Mathf.RoundToInt == (int)Math.Round(double) (half to even)
  battle_round, battle_damage   BattleHelpers.Round and the GetBattleResults integer formula
  tech_price            GameLogicData.GetTechPrice

All float results are returned as numpy.float32 where the game computes in float32.
Addresses refer to libil2cpp.so (image base 0).
"""
import struct
import numpy as np

F32 = np.float32
INT_MAX = 2147483647
INT_MIN = -2147483648


def i32(x):
    """Wrap a Python int to a signed 32-bit value (C# unchecked int arithmetic)."""
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def u32(x):
    return x & 0xFFFFFFFF


def fcvtzs32(f):
    """C# (int)float/double cast on ARM64 (FCVTZS): truncate toward zero, saturate, NaN -> 0."""
    f = float(f)
    if f != f:
        return 0
    if f >= 2147483647.0:
        return INT_MAX
    if f <= -2147483648.0:
        return INT_MIN
    return int(f)  # Python int() truncates toward zero


# ---------------------------------------------------------------------------------------------
# System.Random (legacy .NET Framework algorithm; constructor at 0x043e1ab4)
# ---------------------------------------------------------------------------------------------
class DotNetRandom:
    MBIG = INT_MAX
    MSEED = 161803398

    def __init__(self, seed):
        seed = i32(seed)
        sa = [0] * 56
        subtraction = INT_MAX if seed == INT_MIN else abs(seed)
        mj = i32(self.MSEED - subtraction)
        sa[55] = mj
        mk = 1
        for i in range(1, 55):
            ii = (21 * i) % 55
            sa[ii] = mk
            mk = i32(mj - mk)
            if mk < 0:
                mk = i32(mk + self.MBIG)
            mj = sa[ii]
        for _k in range(1, 5):
            for i in range(1, 56):
                sa[i] = i32(sa[i] - sa[1 + (i + 30) % 55])
                if sa[i] < 0:
                    sa[i] = i32(sa[i] + self.MBIG)
        self._sa = sa
        self._inext = 0
        self._inextp = 21

    def _internal_sample(self):
        loc_inext = self._inext + 1
        if loc_inext >= 56:
            loc_inext = 1
        loc_inextp = self._inextp + 1
        if loc_inextp >= 56:
            loc_inextp = 1
        ret = i32(self._sa[loc_inext] - self._sa[loc_inextp])
        if ret == self.MBIG:
            ret -= 1
        if ret < 0:
            ret = i32(ret + self.MBIG)
        self._sa[loc_inext] = ret
        self._inext = loc_inext
        self._inextp = loc_inextp
        return ret

    def sample(self):
        return self._internal_sample() * (1.0 / self.MBIG)

    def _sample_large(self):
        result = self._internal_sample()
        if self._internal_sample() % 2 == 0:
            result = -result
        d = float(result) + (INT_MAX - 1)
        return d / (2 * INT_MAX - 1)

    # virtual slots: Next() 0x188, Next(min,max) 0x198, Next(max) 0x1a8, NextDouble() 0x1b8
    def next(self, a=None, b=None):
        if a is None:
            return self._internal_sample()
        if b is None:  # Next(maxValue)
            if a < 0:
                raise ValueError("maxValue < 0")
            return int(self.sample() * a)
        lo, hi = a, b  # Next(minValue, maxValue)
        if lo > hi:
            raise ValueError("minValue > maxValue")
        rng = hi - lo
        if rng <= INT_MAX:
            return int(self.sample() * rng) + lo
        return int(self._sample_large() * rng) + lo

    def next_double(self):
        return self.sample()


def rgu_value(rng):
    """RandomGeneratorUtils.Value (0x027e9318): (float)rng.NextDouble()."""
    return F32(rng.next_double())


def rgu_range_int(rng, lo, hi):
    """RandomGeneratorUtils.Range(rng, int min, int max) (0x027e933c) = rng.Next(min, max)."""
    return rng.next(lo, hi)


def rgu_range_max(rng, hi):
    """RandomGeneratorUtils.Range(rng, int max) (0x027ed67c) = rng.Next(max)."""
    return rng.next(hi)


def rgu_range_float(rng, lo, hi):
    """RandomGeneratorUtils.Range(rng, float min, float max) (0x027ed634):
    (float)(NextDouble() * (double)(max - min) + (double)min); the difference is a float32."""
    d = float(F32(F32(hi) - F32(lo)))
    return F32(rng.next_double() * d + float(F32(lo)))


# ---------------------------------------------------------------------------------------------
# xxHash32 (XXHash.GetHash(byte[]) 0x027ed2a8, GetHash(int[]) 0x027ed458)
# ---------------------------------------------------------------------------------------------
P1, P2, P3, P4, P5 = 2654435761, 2246822519, 3266489917, 668265263, 374761393


def _rotl(x, r):
    x &= 0xFFFFFFFF
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def xxhash32(data: bytes, seed: int) -> int:
    seed = u32(seed)
    n = len(data)
    i = 0
    if n >= 16:
        v1 = u32(seed + P1 + P2)
        v2 = u32(seed + P2)
        v3 = seed
        v4 = u32(seed - P1)
        while i <= n - 16:
            a, b, c, d = struct.unpack_from("<4I", data, i)
            v1 = u32(_rotl(u32(v1 + a * P2), 13) * P1)
            v2 = u32(_rotl(u32(v2 + b * P2), 13) * P1)
            v3 = u32(_rotl(u32(v3 + c * P2), 13) * P1)
            v4 = u32(_rotl(u32(v4 + d * P2), 13) * P1)
            i += 16
        h = u32(_rotl(v1, 1) + _rotl(v2, 7) + _rotl(v3, 12) + _rotl(v4, 18))
    else:
        h = u32(seed + P5)
    h = u32(h + n)
    while i <= n - 4:
        (k,) = struct.unpack_from("<I", data, i)
        h = u32(_rotl(u32(h + k * P3), 17) * P4)
        i += 4
    while i < n:
        h = u32(_rotl(u32(h + data[i] * P5), 11) * P1)
        i += 1
    h ^= h >> 15
    h = u32(h * P2)
    h ^= h >> 13
    h = u32(h * P3)
    h ^= h >> 16
    return h


class XXHash:
    """XXHash(int seed) with the HashFunction API used by GameState.RandomHash."""

    def __init__(self, seed: int):
        self.seed = u32(seed)

    # HashFunction.GetHash(int[]) / (int) / (int x, int y) / (int x, int y, int z)
    def get_hash(self, *ints) -> int:
        return xxhash32(struct.pack("<%di" % len(ints), *[i32(v) for v in ints]), self.seed)

    def get_hash_uints(self, *uints) -> int:
        """XXHash.GetHash(uint[]) (used by ScoutMoveAction to chain seeds)."""
        return xxhash32(struct.pack("<%dI" % len(uints), *[u32(v) for v in uints]), self.seed)

    def value(self, *ints):
        """HashFunction.Value(...) (0x027ecdb4): float32(hash) * 2^-32, in [0, 1] (1.0 is reachable)."""
        return F32(F32(self.get_hash(*ints)) * F32(2.0 ** -32))

    def range_int(self, lo, hi, *ints) -> int:
        """HashFunction.Range(int min, int max, ...) (0x027ece24..): min + hash % (max - min),
        64-bit signed division of the zero-extended hash (returns min when max == min)."""
        h = self.get_hash(*ints)            # 0 .. 2^32-1
        span = i32(hi - lo)
        q = 0 if span == 0 else i32(_cdiv(h, span))
        return i32(h - q * span + lo)

    def range_float(self, lo, hi, *ints):
        """HashFunction.Range(float min, float max, ...) (0x027ecf8c):
        (max - min) * (float)hash * 2^-32 + min, evaluated in float32."""
        h = F32(self.get_hash(*ints))
        return F32(F32(F32(F32(hi) - F32(lo)) * h) * F32(2.0 ** -32) + F32(lo))


# ---------------------------------------------------------------------------------------------
# Rounding helpers
# ---------------------------------------------------------------------------------------------
def math_round_half_even(x: float) -> float:
    """System.Math.Round(double) (MidpointRounding.ToEven)."""
    return float(np.round(np.float64(x)))  # numpy rounds half to even


def mathf_round_to_int(f) -> int:
    """UnityEngine.Mathf.RoundToInt(float): the float is widened to double, then Math.Round."""
    return fcvtzs32(math_round_half_even(float(F32(f))))


def battle_round(x: int) -> int:
    """BattleHelpers.Round(int): nearest multiple of 10, halves (rem >= 5) rounded up."""
    rem = x % 10 if x >= 0 else -((-x) % 10)  # C# remainder keeps the dividend's sign
    if rem >= 5:
        return x + (10 - rem)
    return x - rem


def _cdiv(a: int, b: int) -> int:
    """C# integer division (truncates toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def battle_damage(atk, atk_hp, atk_max_hp, defence, def_hp, def_max_hp, def_bonus):
    """Core integer maths of BattleHelpers.GetBattleResults (0x0279f1cc).

    atk = GetAttack(attacker), defence = GetDefence(defender) (= unitData.defence * defBonus),
    def_bonus = GetDefenceBonus(defender). Returns (attackDamage, retaliationIfAllowed).
    The caller applies the retaliation rules of spec 03 §2.3 (kill -> 0, cannot retaliate -> -1).
    """
    attack_force = _cdiv(atk * atk_hp * 100, atk_max_hp)
    defense_force = _cdiv(defence * def_hp * 100, def_max_hp)
    total = attack_force + defense_force
    attack_damage = battle_round(_cdiv(atk * attack_force * 450, total * 1000))
    retaliation = battle_round(_cdiv(defense_force * defence * 4500, total * 1000 * def_bonus))
    return attack_damage, retaliation


def tech_price(tier: int, cities: int, literacy: bool) -> int:
    """GameLogicData.GetTechPrice (0x0280a094): float (tier+4) + (cities-1)*tier,
    times 0.66666f (bits 0x3f2aaa3b, the reference engine's menu.rs) with Literacy, then CeilToInt."""
    p = F32(F32(tier + 4) + F32((cities - 1) * tier))
    if literacy:
        p = F32(p * F32(0.66666))
    return int(np.ceil(np.float64(p)))


# ---------------------------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------------------------
def _self_test():
    # Public xxHash32 vectors (bytes API)
    assert xxhash32(b"", 0) == 0x02CC5D05
    assert xxhash32(b"abc", 0) == 0x32D153FF
    # int[] API == hashing BitConverter.GetBytes of each int
    h = XXHash(12345)
    assert h.get_hash(3, 4, 5) == xxhash32(struct.pack("<3i", 3, 4, 5), 12345)
    assert h.get_hash(-1) == h.get_hash_uints(0xFFFFFFFF)
    # Value in [0, 1]; Range(int) is a plain modulo
    v = h.value(7, 9)
    assert 0.0 <= float(v) <= 1.0
    hv = h.get_hash(7, 9)
    assert h.range_int(0, 6, 7, 9) == hv % 6
    assert h.range_int(3, 9, 7, 9) == 3 + hv % 6
    # Legacy .NET System.Random vectors (well-known .NET Framework outputs)
    assert DotNetRandom(0).next() == 1559595546
    assert DotNetRandom(1).next() == 534011718
    r = DotNetRandom(0)
    assert abs(r.next_double() - 1559595546 / INT_MAX) < 1e-15
    r1, r2 = DotNetRandom(2024), DotNetRandom(2024)
    for _ in range(50):
        assert r1.next(3, 17) == int(r2.sample() * 14) + 3
    # Rounding
    assert mathf_round_to_int(2.5) == 2 and mathf_round_to_int(3.5) == 4 and mathf_round_to_int(-2.5) == -2
    assert battle_round(44) == 40 and battle_round(45) == 50 and battle_round(0) == 0
    # Combat example (x100 scale): Warrior attack 2.0 -> GetAttack 200; Warrior on Field defence
    # 2.0 (stored 20) * defBonus 10 -> 200. Full health 100/100 (10 HP). Classic 4.5 -> 5 HP each.
    ad, rd = battle_damage(200, 100, 100, 200, 100, 100, 10)
    assert (ad, rd) == (50, 50), (ad, rd)
    # Tech prices: tier 1 with 1 city = 5; tier 2 with 3 cities = 10; Literacy rounds up
    assert tech_price(1, 1, False) == 5 and tech_price(2, 3, False) == 10
    assert tech_price(1, 1, True) == 4
    print("primitives: all self-tests passed")


if __name__ == "__main__":
    _self_test()
