// The .NET Framework 4.x introspective sort (Mono class library / IL2CPP builds), ported line by line from
// polygym/engine/dotnet_sort.py. It is unstable: with equal keys the result depends on this exact algorithm,
// and the bot relies on it for tie-breaks.
//
// `cmp(a, b)` returns < 0, 0 or > 0 like Comparison<T>. `capacity` is the length of the backing array, which
// sets the depth limit (2 * FloorLog2(capacity)); for a List<T> that is its capacity, not its count.
#pragma once

#include <utility>
#include <vector>

namespace pg {

inline int dotnet_floor_log2(int n) {
    int r = 0;
    while (n >= 1) {
        ++r;
        n /= 2;
    }
    return r;
}

// Capacity of a List<T> filled by Add from empty: 0, 4, 8, 16, ...
inline int list_capacity(int count) {
    if (count == 0) return 0;
    int cap = 4;
    while (cap < count) cap *= 2;
    return cap;
}

namespace detail {
struct NoValues {};

template <class K, class V, class Cmp>
struct IntroSorter {
    std::vector<K>& keys;
    V* values;          // nullptr or a parallel array
    Cmp& cmp;

    void swap(int i, int j) {
        if (i != j) {
            std::swap(keys[i], keys[j]);
            if (values) std::swap((*values)[i], (*values)[j]);
        }
    }
    void swap_if_greater(int a, int b) {
        if (a != b && cmp(keys[a], keys[b]) > 0) swap(a, b);
    }
    void insertion_sort(int lo, int hi) {
        for (int i = lo; i < hi; ++i) {
            int j = i;
            K t = keys[i + 1];
            typename V::value_type tv{};
            if (values) tv = (*values)[i + 1];
            while (j >= lo && cmp(t, keys[j]) < 0) {
                keys[j + 1] = keys[j];
                if (values) (*values)[j + 1] = (*values)[j];
                --j;
            }
            keys[j + 1] = t;
            if (values) (*values)[j + 1] = tv;
        }
    }
    void down_heap(int i, int m, int lo) {
        K d = keys[lo + i - 1];
        typename V::value_type dv{};
        if (values) dv = (*values)[lo + i - 1];
        while (i <= m / 2) {
            int child = 2 * i;
            if (child < m && cmp(keys[lo + child - 1], keys[lo + child]) < 0) ++child;
            if (!(cmp(d, keys[lo + child - 1]) < 0)) break;
            keys[lo + i - 1] = keys[lo + child - 1];
            if (values) (*values)[lo + i - 1] = (*values)[lo + child - 1];
            i = child;
        }
        keys[lo + i - 1] = d;
        if (values) (*values)[lo + i - 1] = dv;
    }
    void heapsort(int lo, int hi) {
        int m = hi - lo + 1;
        for (int i = m / 2; i > 0; --i) down_heap(i, m, lo);
        for (int i = m; i > 1; --i) {
            swap(lo, lo + i - 1);
            down_heap(1, i - 1, lo);
        }
    }
    int pick_pivot_and_partition(int lo, int hi) {
        int mid = lo + ((hi - lo) >> 1);
        swap_if_greater(lo, mid);
        swap_if_greater(lo, hi);
        swap_if_greater(mid, hi);
        K pivot = keys[mid];
        swap(mid, hi - 1);
        int left = lo, right = hi - 1;
        while (left < right) {
            ++left;
            while (cmp(keys[left], pivot) < 0) ++left;
            --right;
            while (cmp(pivot, keys[right]) < 0) --right;
            if (left >= right) break;
            swap(left, right);
        }
        swap(left, hi - 1);
        return left;
    }
    void intro(int lo, int hi, int depth) {
        while (hi > lo) {
            int size = hi - lo + 1;
            if (size <= 16) {
                if (size == 1) return;
                if (size == 2) {
                    swap_if_greater(lo, hi);
                    return;
                }
                if (size == 3) {
                    swap_if_greater(lo, hi - 1);
                    swap_if_greater(lo, hi);
                    swap_if_greater(hi - 1, hi);
                    return;
                }
                insertion_sort(lo, hi);
                return;
            }
            if (depth == 0) {
                heapsort(lo, hi);
                return;
            }
            --depth;
            int p = pick_pivot_and_partition(lo, hi);
            intro(p + 1, hi, depth);
            hi = p - 1;
        }
    }
};
}  // namespace detail

// Sort `keys` in place (and `values` alongside when given, like Array.Sort(keys, items)).
template <class K, class Cmp>
void introsort(std::vector<K>& keys, Cmp cmp, int capacity = -1) {
    int n = static_cast<int>(keys.size());
    if (n < 2) return;
    int cap = capacity >= 0 ? capacity : n;
    std::vector<int>* none = nullptr;
    detail::IntroSorter<K, std::vector<int>, Cmp> s{keys, none, cmp};
    s.intro(0, n - 1, 2 * dotnet_floor_log2(cap));
}

template <class K, class V, class Cmp>
void introsort_kv(std::vector<K>& keys, std::vector<V>& values, Cmp cmp, int capacity = -1) {
    int n = static_cast<int>(keys.size());
    if (n < 2) return;
    int cap = capacity >= 0 ? capacity : n;
    detail::IntroSorter<K, std::vector<V>, Cmp> s{keys, &values, cmp};
    s.intro(0, n - 1, 2 * dotnet_floor_log2(cap));
}

// System.Single.CompareTo (NaN sorts first); used on doubles exactly as the Python port does.
inline int float_compare(double a, double b) {
    if (a < b) return -1;
    if (a > b) return 1;
    if (a == b) return 0;
    bool an = a != a, bn = b != b;
    if (an && bn) return 0;
    return an ? -1 : 1;
}

// list.Sort((a, b) => key(b).CompareTo(key(a))): unstable, descending, in place.
template <class T, class KeyFn>
void sort_list_desc_by(std::vector<T>& items, KeyFn key, int capacity = -1) {
    int cap = capacity >= 0 ? capacity : list_capacity(static_cast<int>(items.size()));
    introsort(items, [&](const T& a, const T& b) { return float_compare(key(b), key(a)); }, cap);
}

}  // namespace pg
