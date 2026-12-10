"""The .NET Framework 4.x introspective sort used by Mono's class library (and therefore by IL2CPP builds).

`List<T>.Sort(Comparison<T>)` and `Array.Sort(keys, items)` are *unstable*: with equal keys the result depends
on this exact algorithm (insertion sort for partitions of <= 16 elements, median-of-three quicksort above,
heapsort past the depth limit). The bot relies on it for tie-breaks, and on Hard/Crazy (no noise) ties are
common, so it is ported line by line from referencesource `ArraySortHelper<T>`.

`cmp(a, b)` returns < 0, 0 or > 0 like `Comparison<T>`. `capacity` is the length of the backing array, which
sets the depth limit (`2 * FloorLog2(keys.Length)`); for a `List<T>` that is its capacity, not its count.
"""


def _floor_log2(n):
    r = 0
    while n >= 1:
        r += 1
        n //= 2
    return r


def list_capacity(count):
    """Capacity of a List<T> filled by Add from empty: 0, 4, 8, 16, ..."""
    if count == 0:
        return 0
    cap = 4
    while cap < count:
        cap *= 2
    return cap


def introsort(keys, cmp, values=None, capacity=None):
    """Sort `keys` in place (and `values` alongside, like Array.Sort(keys, items))."""
    n = len(keys)
    if n < 2:
        return keys
    cap = capacity if capacity is not None else n

    def swap(i, j):
        if i != j:
            keys[i], keys[j] = keys[j], keys[i]
            if values is not None:
                values[i], values[j] = values[j], values[i]

    def swap_if_greater(a, b):
        if a != b and cmp(keys[a], keys[b]) > 0:
            swap(a, b)

    def insertion_sort(lo, hi):
        for i in range(lo, hi):
            j = i
            t = keys[i + 1]
            tv = values[i + 1] if values is not None else None
            while j >= lo and cmp(t, keys[j]) < 0:
                keys[j + 1] = keys[j]
                if values is not None:
                    values[j + 1] = values[j]
                j -= 1
            keys[j + 1] = t
            if values is not None:
                values[j + 1] = tv

    def down_heap(i, m, lo):
        d = keys[lo + i - 1]
        dv = values[lo + i - 1] if values is not None else None
        while i <= m // 2:
            child = 2 * i
            if child < m and cmp(keys[lo + child - 1], keys[lo + child]) < 0:
                child += 1
            if not cmp(d, keys[lo + child - 1]) < 0:
                break
            keys[lo + i - 1] = keys[lo + child - 1]
            if values is not None:
                values[lo + i - 1] = values[lo + child - 1]
            i = child
        keys[lo + i - 1] = d
        if values is not None:
            values[lo + i - 1] = dv

    def heapsort(lo, hi):
        m = hi - lo + 1
        for i in range(m // 2, 0, -1):
            down_heap(i, m, lo)
        for i in range(m, 1, -1):
            swap(lo, lo + i - 1)
            down_heap(1, i - 1, lo)

    def pick_pivot_and_partition(lo, hi):
        mid = lo + ((hi - lo) >> 1)
        swap_if_greater(lo, mid)
        swap_if_greater(lo, hi)
        swap_if_greater(mid, hi)
        pivot = keys[mid]
        swap(mid, hi - 1)
        left, right = lo, hi - 1
        while left < right:
            left += 1
            while cmp(keys[left], pivot) < 0:
                left += 1
            right -= 1
            while cmp(pivot, keys[right]) < 0:
                right -= 1
            if left >= right:
                break
            swap(left, right)
        swap(left, hi - 1)
        return left

    def intro(lo, hi, depth):
        while hi > lo:
            size = hi - lo + 1
            if size <= 16:
                if size == 1:
                    return
                if size == 2:
                    swap_if_greater(lo, hi)
                    return
                if size == 3:
                    swap_if_greater(lo, hi - 1)
                    swap_if_greater(lo, hi)
                    swap_if_greater(hi - 1, hi)
                    return
                insertion_sort(lo, hi)
                return
            if depth == 0:
                heapsort(lo, hi)
                return
            depth -= 1
            p = pick_pivot_and_partition(lo, hi)
            intro(p + 1, hi, depth)
            hi = p - 1

    intro(0, n - 1, 2 * _floor_log2(cap))
    return keys


def float_compare(a, b):
    """System.Single.CompareTo (NaN sorts first)."""
    if a < b:
        return -1
    if a > b:
        return 1
    if a == b:
        return 0
    an, bn = a != a, b != b
    if an and bn:
        return 0
    return -1 if an else 1


def sort_list_desc_by(items, key, capacity=None):
    """`list.Sort((a, b) => key(b).CompareTo(key(a)))`, unstable, in place."""
    introsort(items, lambda a, b: float_compare(key(b), key(a)),
              capacity=capacity if capacity is not None else list_capacity(len(items)))
    return items
