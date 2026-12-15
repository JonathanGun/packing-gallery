# Gravity piles: n regular k-gons of side 1 in an open box of width 4 (floor y = 0, walls x = 0 and x = 4), every piece in
# frictionless static equilibrium. Minimize the height of the pile.
#   uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 4 8 --minutes 2
#   uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py --selftest
# Each try: pack with a lid that comes down (problems/mixed/solve.py, box container), then settle: take the lid off, set the
# hinge margin to 0 and minimize the pile's potential energy (sum of centroid heights) plus the stiff hinge penalty. A local
# minimum of that is a frictionless equilibrium, its contact forces the hinge gradients. The settled pile keeps only if
# problems/gravity/verify.py finds balancing contact forces for it. Basin hopping moves one piece to the top and drops again.
# Writes data/gravity/<k>-<n>.json only when it beats what is there; verify.py proves and finalizes it.
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve()
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
mixed = _load("mixed_solve", HERE.parents[1] / "mixed" / "solve.py")
V = _load("gravity_verify", HERE.parent / "verify.py")
OUT = HERE.parents[2] / "data" / "gravity"
OPEN = 1e6  # lid height while settling: no lid
WEIGHT = 0.1  # per piece while settling; light against the 1e10 hinges, so a contact sinks < 1e-10


class Pile(mixed.Prob):
    def __init__(self, k, n):
        super().__init__([k] * n, "box")
        self.k, self.W = k, float(V.W)

    def random(self, rng):
        m, r = self.m, self.rho[0]
        top = r + 1.5 * self.m * mixed.area(self.k) / self.W + 1
        z = np.zeros(3 * m + 2 * self.q)
        z[:m] = rng.uniform(r, self.W - r, m)
        z[m:2 * m] = rng.uniform(r, top, m)
        flat = (0 if self.k % 2 else math.pi / self.k) + 2 * math.pi / self.k * rng.integers(self.k, size=m)  # an edge at the bottom
        z[2 * m:3 * m] = flat if rng.random() < 0.5 else rng.uniform(0, 2 * math.pi, m)
        if rng.random() < 0.35:  # rows: flat pieces side by side, row on row, a little jitter
            t0 = 0 if self.k % 2 else math.pi / self.k
            vx, vy = zip(*V.verts(self.k, 0, 0, t0))
            w, h = max(vx) - min(vx), max(vy) - min(vy)
            per = max(1, int(self.W / (w + 1e-3)))
            for i in range(m):
                row, col = divmod(i, per)
                z[i] = (col + 0.5) * self.W / per + rng.normal(0, 0.02)
                z[m + i] = -min(vy) + row * h * 1.02
                z[2 * m + i] = t0 + rng.normal(0, 0.02)
            top = (m // per + 1) * h * 1.02
        return self.lines(z), top + 2 * r

    def settle(self, z):
        """Minimize weight * (sum of centroid heights) + hinges, margin 0. The weight starts heavy (pieces sink into each other
        and slide freely) and drops tenfold per stage to WEIGHT, so each stage only moves as far as L-BFGS-B's line search reaches."""
        m = self.m
        def F(z, w):
            f, g = self.fg(z, OPEN)
            g = g.copy(); g[m:2 * m] += w
            return f + w * z[m:2 * m].sum(), g
        self.delta = 0.0
        try:
            for w in np.geomspace(1e8, WEIGHT, 10):
                z = minimize(F, z, args=(w,), jac=True, method="L-BFGS-B", options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-16, "gtol": 1e-13}).x
            return z, self.viol(z, OPEN) <= V.TOL / 4
        finally:
            self.delta = mixed.DELTA

    def record(self, z):
        m = self.m
        return {"problem": f"{m} regular {self.k}-gons of side 1 piled in an open box of width {V.W}, frictionless", "k": self.k, "n": m,
                "pieces": [[self.k, z[i], z[m + i], z[2 * m + i] % (2 * math.pi)] for i in range(m)],
                "lines": [[i, j, z[3 * m + p], z[3 * m + self.q + p]] for p, (i, j) in enumerate(self.pairs)],
                "score": self.size(z), "verified": False}

    def balanced(self, d):
        return V.solve_forces(d["pieces"], V.contacts(d["pieces"])) is not None


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (FileNotFoundError, KeyError, ValueError): return math.inf


def run(k, n, minutes, rngseed=None, path=None, quiet=False):
    rng = np.random.default_rng(rngseed)
    prob, path = Pile(k, n), path or OUT / f"{k}-{n}.json"
    t0, best, bz, tries, ok = time.time(), math.inf, None, 0, 0
    end = t0 + minutes * 60
    while time.time() < end:
        tries += 1
        if bz is None or rng.random() < 0.3: z, S = prob.random(rng)
        else:  # basin hop: lift one piece above the pile at a random spot and drop it again
            z, m, r = bz.copy(), prob.m, prob.rho[0]
            i = int(rng.integers(m))
            z[i], z[m + i], z[2 * m + i] = rng.uniform(r, prob.W - r), best + r + 0.1, rng.uniform(0, 2 * math.pi)
            z, S = prob.lines(z, {i}), best + 2.5 * r
        z, fit = prob.repair(z, S)
        for _ in range(30):  # a start that will not fit even under a high lid is dropped (mixed descend would grow it forever)
            if fit: break
            S *= 1.1; z, fit = prob.repair(z, S)
        if not fit: continue
        z, _ = prob.descend(z, S, minstep=1e-4, deadline=end)  # coarse: settle does the fine work
        z, clean = prob.settle(z)
        if not clean: continue
        d = prob.record(z)
        if d["score"] >= best - 1e-10 or not prob.balanced(d): continue
        ok += 1
        best, bz = d["score"], z
        if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: k={k} n={n} {best:.9f}", flush=True)
        if best < existing(path) - 1e-10: path.write_text(json.dumps(d, indent=1))
    if not quiet: print(f"done k={k} n={n} best {best:.9f} tries {tries} in {time.time() - t0:.0f}s", flush=True)
    return best


def trim(k, out=None):
    """Monotonicity fix: where n + 1 piles lower than n, try the n + 1 pile with each piece taken out in turn; keep the lowest
    rest that still balances (taking a piece away can unbalance the others, so each is checked). Runs from the top n down."""
    out = out or OUT
    for n in range(max(int(f.stem.split("-")[1]) for f in out.glob(f"{k}-*.json")) - 1, 0, -1):
        big, small = out / f"{k}-{n + 1}.json", out / f"{k}-{n}.json"
        if not big.exists() or existing(big) >= existing(small): continue
        d, prob, best = json.loads(big.read_text()), Pile(k, n), None
        for o in range(n + 1):
            pieces = [p for i, p in enumerate(d["pieces"]) if i != o]
            lines = [[i - (i > o), j - (j > o), a, c] for i, j, a, c in d["lines"] if o not in (i, j)]
            score = max(y for p in pieces for _, y in V.verts(*p))
            e = dict(d, n=n, pieces=pieces, lines=lines, score=score, verified=False, problem=d["problem"].replace(f"{n + 1} regular", f"{n} regular"),
                     trimmed=f"from n = {n + 1}")
            for key in ("contacts", "forces", "height"): e.pop(key, None)
            if score < existing(small) - 1e-10 and (best is None or score < best["score"]) and prob.balanced(e): best = e
        if best:
            print(f"{k}-{n}: {existing(small):.6f} -> {best['score']:.6f} from n = {n + 1}")
            small.write_text(json.dumps(best, indent=1))


def square_rows(n, out=None):
    """Squares only: rows of four, side by side from the left, row on row (height ceil(n / 4)). Written if it beats the file."""
    out, W = out or OUT, int(V.W)
    pieces = [[4, i % W + 0.5, i // W + 0.5, math.pi / 4] for i in range(n)]
    lines = [[i, j, 0.0, float(i % W + 1)] if i // W == j // W else [i, j, math.pi / 2, float(i // W + 1)]
             for i in range(n) for j in range(i + 1, n)]  # same row: the shared side; else the top of i's row
    d = {"problem": f"{n} regular 4-gons of side 1 piled in an open box of width {V.W}, frictionless", "k": 4, "n": n,
         "pieces": pieces, "lines": lines, "score": float(-(-n // W)), "verified": False, "built": "rows of four"}
    path = out / f"4-{n}.json"
    if d["score"] < existing(path) - 1e-10:
        path.write_text(json.dumps(d, indent=1)); print(f"4-{n}: rows of four, {d['score']:.0f}")


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    b = run(4, 1, 0.1, rngseed=0, path=tmp / "4-1.json", quiet=True)
    assert abs(b - 1) < 1e-6, b  # a square lies flat
    b = run(3, 1, 0.1, rngseed=0, path=tmp / "3-1.json", quiet=True)
    assert abs(b - math.sqrt(3) / 2) < 1e-6, b
    b = run(4, 3, 0.5, rngseed=0, path=tmp / "4-3.json", quiet=True)
    assert abs(b - 1) < 1e-6, b  # three squares side by side on the floor
    assert abs(V.finalize(tmp / "4-3.json") - 1) < 1e-8
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("k", nargs="?", type=int)
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=2)
    ap.add_argument("--rng", type=int)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rows", action="store_true", help="squares in rows of four, for n = 1..12")
    ap.add_argument("--trim", action="store_true", help="derive n from n + 1 where that piles lower")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    if a.rows:
        for n in range(1, 13): square_rows(n)
        sys.exit()
    if a.trim: trim(a.k); sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    run(a.k, a.n, a.minutes, a.rng)
