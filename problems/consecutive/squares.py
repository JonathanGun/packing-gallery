# Squares of sides 2..n in an N x N square on the integer lattice by CP-SAT (the 1-square always fits: N^2 > sum i^2 leaves
# a free cell). model no2d: NoOverlap2D + cumulative on both axes; cells: one bool a placement, cover cells once.
# The biggest square has x <= y <= (N - n) / 2 (symmetry); BMIN..BMAX cut that y range to split the search.
#   uv run -q --with ortools python3 problems/consecutive/squares.py 20 54 no2d 1 600 0 99  (n=19 side 50 and n=20 side 54 in 0 s;
#   the cells model, like grid.py, gave UNKNOWN after 1200 s). Feed its pieces to solve.py --grid.
#   python3 sq.py n N model seed secs bmin bmax [workers]  -> one JSON line {n, N, status, pieces?}
import sys, json, time
from ortools.sat.python import cp_model

def solve(n, N, model, seed, secs, bmin, bmax, workers=1):
    m = cp_model.CpModel(); S = range(2, n + 1); X, Y, cover, pv = {}, {}, {}, {}
    hb = min(bmax, (N - n) // 2)
    if model == "no2d":
        xi, yi = [], []
        for s in S:
            X[s] = m.NewIntVar(0, N - s, ""); Y[s] = m.NewIntVar(0, N - s, "")
            xi.append(m.NewFixedSizeIntervalVar(X[s], s, "")); yi.append(m.NewFixedSizeIntervalVar(Y[s], s, ""))
        m.Add(Y[n] >= bmin); m.Add(Y[n] <= hb); m.Add(X[n] <= Y[n])
        m.AddNoOverlap2D(xi, yi); m.AddCumulative(xi, list(S), N); m.AddCumulative(yi, list(S), N)
    else:
        for s in S:
            P = [(a, b) for a in range(N - s + 1) for b in range(N - s + 1)]
            if s == n: P = [(a, b) for a, b in P if a <= b and bmin <= b <= hb]
            vs = []
            for p in P:
                v = m.NewBoolVar(""); pv[s, p] = v; vs.append(v)
                for x in range(p[0], p[0] + s):
                    for y in range(p[1], p[1] + s): cover.setdefault((x, y), []).append(v)
            m.AddExactlyOne(vs)
        for vs in cover.values(): m.AddAtMostOne(vs)
    sv = cp_model.CpSolver(); sv.parameters.max_time_in_seconds = secs; sv.parameters.num_workers = workers; sv.parameters.random_seed = seed
    st = sv.StatusName(sv.Solve(m)); out = dict(n=n, N=N, model=model, seed=seed, bmin=bmin, bmax=bmax, status=st, secs=round(sv.WallTime()))
    if st in ("OPTIMAL", "FEASIBLE"):
        P = [(s, sv.Value(X[s]), sv.Value(Y[s])) for s in S] if model == "no2d" else [(s, *p) for (s, p), v in pv.items() if sv.Value(v)]
        used = {(x, y) for s, a, b in P for x in range(a, a + s) for y in range(b, b + s)}
        free = next((x, y) for x in range(N) for y in range(N) if (x, y) not in used)
        out["pieces"] = [[1, 1, *free]] + [[s, 1, a, b] for s, a, b in P]  # grid.py format (s, up, a, b)
    return out

if __name__ == "__main__":
    a = sys.argv[1:]
    print(json.dumps(solve(int(a[0]), int(a[1]), a[2], int(a[3]), float(a[4]), int(a[5]), int(a[6]), int(a[7]) if len(a) > 7 else 1)), flush=True)
