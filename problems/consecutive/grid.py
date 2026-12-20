# Triangles of sides 1..n on the unit triangular grid in a triangle of side N, by CP-SAT. corners=1: n, n-1, n-2 in the corners.
#   uv run -q --with ortools python3 problems/consecutive/grid.py CORNERS SECONDS WORKERS data/consecutive OUTDIR N...
# Lowers the side by 1 from the stored record until it is infeasible or out of time; writes OUTDIR/grid-c<corners>-<n>.json
# for solve.py --grid. INFEASIBLE is only about lattice packings.
import sys, json, math, time
from ortools.sat.python import cp_model

def places(s, N, upright_only=False):
    """(up, a, b): up = {x >= a, y >= b, x + y <= a + b + s}; down = {x <= a, y <= b, x + y >= a + b - s}."""
    out = [(1, a, b) for a in range(N - s + 1) for b in range(N - s - a + 1)]
    if not upright_only: out += [(0, a, b) for a in range(s, N + 1) for b in range(s, N - a + 1)]
    return out

def cells(s, up, a, b):
    """Unit cells (x, y, 0 up / 1 down) covered."""
    if up: return [(x, y, d) for x in range(a, a + s) for y in range(b, a + b + s - x) for d in (0, 1) if x + y + d <= a + b + s - 1]
    return [(x, y, d) for x in range(a - s, a) for y in range(b - s, b) for d in (0, 1) if x + y + d >= a + b - s]

def solve(n, N, corners, secs, workers, seed):
    m, cover, pv = cp_model.CpModel(), {}, {}
    for s in range(1, n + 1):
        P = places(s, N)
        if corners and s > n - 3: P = {n: [(1, 0, 0)], n - 1: [(1, N - s, 0)], n - 2: [(1, 0, N - s)]}[s]
        elif not corners and s == n: P = [p for p in P if p[0] == 0 or (p[1] >= p[2] >= N - s - p[1] - p[2])]  # up to symmetry
        if not P: return "INFEASIBLE", None
        vs = []
        for p in P:
            v = m.NewBoolVar(""); pv[s, p] = v; vs.append(v); c = cells(s, *p); assert len(c) == s * s
            for q in c: cover.setdefault(q, []).append(v)
        m.AddExactlyOne(vs)
    for vs in cover.values(): m.AddAtMostOne(vs)
    sv = cp_model.CpSolver(); sv.parameters.max_time_in_seconds = secs; sv.parameters.num_workers = workers; sv.parameters.random_seed = seed
    r = sv.Solve(m); name = sv.StatusName(r)
    return name, [(s, *p) for (s, p), v in pv.items() if sv.Value(v)] if name in ("OPTIMAL", "FEASIBLE") else None

if __name__ == "__main__":
    corners, secs, workers, data, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    for n in map(int, sys.argv[6:]):
        best = json.load(open(f"{data}/tri-{n}.json"))["score"]; N = math.ceil(best - 1e-6) - 1; res = None
        while N * N >= sum(i * i for i in range(1, n + 1)) and N >= 2 * n - 1:
            t = time.time(); st, P = solve(n, N, corners, secs, workers, 1)
            print(f"corners={corners} n={n} best {best:.4f} N={N} {st} {time.time() - t:.0f}s", flush=True)
            if P is None: break
            json.dump(dict(n=n, N=N, pieces=P), open(f"{out}/grid-c{corners}-{n}.json", "w")); N -= 1
