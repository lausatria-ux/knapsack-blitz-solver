from os import listdir
from bisect import bisect_right


def solve_case(items, W):
    # items: list of (weight, value), already usable (weight <= W, value > 0)
    n = len(items)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v

    # Estimated work for each exact method that could apply.
    # The rules guarantee at least one bound holds, so at least one
    # of these estimates is small; picking the smallest is safe.
    INF = 1 << 62
    cost_cap = n * W if W <= 2000000 else INF
    cost_val = n * total_v + total_v if total_v <= 2000000 else INF
    cost_mitm = (1 << ((n + 1) // 2)) * 4 if n <= 30 else INF

    if cost_cap < INF and cost_cap <= cost_val and cost_cap <= cost_mitm:
        # DP over capacities. When many items share a weight, only the
        # floor(W / weight) most valuable of them can ever be taken.
        if n > 64:
            items.sort(key=lambda x: (x[0], -x[1]))
            kept = []
            run_w = -1
            run_k = 0
            run_cap = 0
            for w, v in items:
                if w != run_w:
                    run_w = w
                    run_k = 0
                    run_cap = W // w
                if run_k < run_cap:
                    kept.append((w, v))
                    run_k += 1
            items = kept
        dp = [0] * (W + 1)
        for w, v in items:
            # dp[c] = max(dp[c], dp[c - w] + v) for c >= w. A list
            # comprehension over slices beats map/max/add here and
            # beats an explicit Python loop by a wide margin.
            dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
        return dp[W]

    if cost_val < INF and cost_val <= cost_mitm:
        # DP over values: dp[x] = least weight achieving value x.
        if n > 64:
            items.sort(key=lambda x: (x[1], x[0]))
            kept = []
            run_v = -1
            run_k = 0
            run_cap = 0
            for w, v in items:
                if v != run_v:
                    run_v = v
                    run_k = 0
                    run_cap = total_v // v
                if run_k < run_cap:
                    kept.append((w, v))
                    run_k += 1
            items = kept
        big = total_w + 1
        dp = [big] * (total_v + 1)
        dp[0] = 0
        groups = None
        if n >= 200:
            groups = {}
            for w, v in items:
                if v in groups:
                    groups[v].append(w)
                else:
                    groups[v] = [w]
            if len(groups) * 20 > n:
                groups = None
        if groups is not None:
            # Few distinct values, many items: per value group, taking
            # t items costs the t smallest weights (a convex prefix
            # sum), so each residue class is a min-plus convolution
            # with a convex sequence and divide-and-conquer applies.
            for v, ws in groups.items():
                ws.sort()
                k = len(ws)
                pref = [0] * (k + 1)
                for i, w in enumerate(ws, 1):
                    pref[i] = pref[i - 1] + w
                ndp = [big] * (total_v + 1)
                for r in range(v):
                    top = (total_v - r) // v
                    if top < 0:
                        continue
                    col = [dp[r + j * v] for j in range(top + 1)]
                    res = [big] * (top + 1)
                    stack = [(0, top, 0, top)]
                    while stack:
                        jl, jr, sl, sr = stack.pop()
                        if jl > jr:
                            continue
                        jm = (jl + jr) // 2
                        lo = sl if sl > jm - k else jm - k
                        hi = sr if sr < jm else jm
                        best = big
                        bs = lo
                        for s in range(lo, hi + 1):
                            val = col[s] + pref[jm - s]
                            if val < best:
                                best = val
                                bs = s
                        res[jm] = best
                        stack.append((jl, jm - 1, sl, bs))
                        stack.append((jm + 1, jr, bs, sr))
                    for j in range(top + 1):
                        ndp[r + j * v] = res[j]
                dp = ndp
        else:
            for w, v in items:
                dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
        for x in range(total_v, -1, -1):
            if dp[x] <= W:
                return x
        return 0

    if cost_mitm >= INF:
        # Outside the four guaranteed bounds (should not happen):
        # exact sparse Pareto frontier, memory bounded by the
        # frontier size rather than by W or total value.
        fw = [0]
        fv = [0]
        for w, v in items:
            sw = [x + w for x in fw]
            sv = [y + v for y in fv]
            nw = []
            nv = []
            best = -1
            a = b = 0
            la, lb = len(fw), len(sw)
            while a < la or b < lb:
                if b >= lb or (a < la and fw[a] < sw[b]):
                    cw, cv = fw[a], fv[a]
                    a += 1
                elif a >= la or sw[b] < fw[a]:
                    cw, cv = sw[b], sv[b]
                    b += 1
                else:
                    cw = fw[a]
                    cv = fv[a] if fv[a] >= sv[b] else sv[b]
                    a += 1
                    b += 1
                if cw > W:
                    break
                if cv > best:
                    nw.append(cw)
                    nv.append(cv)
                    best = cv
            fw, fv = nw, nv
        return fv[-1]

    # Meet in the middle (n <= 30): enumerate both halves, prune the
    # second to its Pareto frontier, then binary-search complements.
    # Heaviest first prunes over-capacity subsets earlier.
    items.sort(reverse=True)
    mid = n // 2
    left = [(0, 0)]
    for w, v in items[:mid]:
        left += [(a + w, b + v) for a, b in left if a + w <= W]
    right = [(0, 0)]
    for w, v in items[mid:]:
        right += [(a + w, b + v) for a, b in right if a + w <= W]
    right.sort()
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            rw.append(w)
            rv.append(v)
            best = v
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            s = v + rv[i]
            if s > ans:
                ans = s
    return ans


def main():
    name = listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        nums = iter(map(int, f.read().split()))
    t = next(nums, 0)
    out = []
    for _ in range(t):
        n = next(nums)
        W = next(nums)
        items = []
        append = items.append
        for _ in range(n):
            w = next(nums)
            v = next(nums)
            if w <= W and v:
                append((w, v))
        out.append(str(solve_case(items, W)))
    stem = name[:-3] if name.endswith(".in") else name
    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(out))
        if out:
            f.write("\n")


main()
