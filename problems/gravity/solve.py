# Gravity piles: n regular k-gons of inradius 0.5 in an open box of width 2.5 (floor y = 0, walls x = 0 and x = 2.5), every piece in
# frictionless static equilibrium. Minimize the height of the pile. With --cup: the same pieces in an open square cup whose
# width equals its rim height s, every piece at or below the rim; minimize s (data/gravity-cup/).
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
CUP = HERE.parents[2] / "data" / "gravity-cup"
OPEN = 1e6  # lid height while settling: no lid
WEIGHT = 0.1  # per piece while settling; light against the 1e10 hinges, so a contact sinks < 1e-10


class Pile(mixed.Prob):
    def __init__(self, k, n):
        super().__init__([k] * n, "box", unit="d1")
        self.k, self.W = k, float(V.W)

    def random(self, rng):
        m, r = self.m, self.rho[0]
        top = r + 1.5 * self.m * mixed.area(self.k, "d1") / self.W + 0.5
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
                z[i] = (col + 0.5) * self.W / per + rng.normal(0, 0.01)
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
        return {"problem": f"{m} regular {self.k}-gons of inradius 0.5 piled in an open box of width {V.W}, frictionless", "k": self.k, "n": m,
                "pieces": [[self.k, z[i], z[m + i], z[2 * m + i] % (2 * math.pi)] for i in range(m)],
                "lines": [[i, j, z[3 * m + p], z[3 * m + self.q + p]] for p, (i, j) in enumerate(self.pairs)],
                "score": self.size(z), "verified": False}

    def balanced(self, d):
        return V.solve_forces(d["pieces"], V.contacts(d["pieces"], V.width(d))) is not None


class Cup(Pile):
    """Open square cup: walls at x = 0 and x = W, rim at y = W. Packing squeezes the pieces into the square of side S (walls
    follow the lid); settling then takes the lid off with the walls fixed. The cup is the smallest W that still holds the pile:
    max(right edge, top) once the pile is pushed against the left wall."""
    open = False

    def __init__(self, k, n):
        super().__init__(k, n)
        self.W0 = 1.2 * math.sqrt(n * mixed.area(k, "d1")) + 2 * self.rho[0]

    def random(self, rng):
        self.W = self.W0
        return super().random(rng)

    def fg(self, z, S):
        if not self.open: self.W = S
        return super().fg(z, S)

    def viol(self, z, S):
        if not self.open: self.W = S
        return super().viol(z, S)

    def settle(self, z):
        wx, wy, _, _ = self.verts(z)
        z = z.copy(); z[:self.m] -= wx.min(); z[3 * self.m + self.q:] -= np.cos(z[3 * self.m:3 * self.m + self.q]) * wx.min()
        self.W, self.open = float(max(wx.max() - wx.min(), wy.max())), True
        try:
            for _ in range(6):  # a pile that settles above the rim gets a wider cup and settles again
                z, ok = super().settle(z)
                top = float(self.verts(z)[1].max())
                if not ok or top <= self.W + 1e-10: return z, ok
                self.W = top
            return z, False
        finally: self.open = False

    def size(self, z):
        wx, wy, _, _ = self.verts(z)
        return float(max(wx.max(), wy.max()))

    def record(self, z):
        d = super().record(z)
        wx, wy, _, _ = self.verts(z)
        W = float(max(wx.max(), wy.max()))
        if wy.max() > self.W + 1e-10: W = math.inf  # it settled above the rim: no cup
        d.update(problem=f"{self.m} regular {self.k}-gons of inradius 0.5 in an open square cup, width = rim height, frictionless",
                 width=W, score=W, cup=True)
        return d


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (FileNotFoundError, KeyError, ValueError): return math.inf


def run(k, n, minutes, rngseed=None, path=None, quiet=False, cup=False):
    rng = np.random.default_rng(rngseed)
    prob, path = (Cup if cup else Pile)(k, n), path or (CUP if cup else OUT) / f"{k}-{n}.json"
    t0, best, bz, tries, ok = time.time(), math.inf, None, 0, 0
    end = t0 + minutes * 60
    while time.time() < end:
        tries += 1
        if bz is None or rng.random() < 0.3: z, S = prob.random(rng)
        else:  # basin hop: lift one piece above the pile at a random spot and drop it again
            z, m, r = bz.copy(), prob.m, prob.rho[0]
            i = int(rng.integers(m))
            z[i], z[m + i], z[2 * m + i] = rng.uniform(r, max(r, prob.W - r)), best + r + 0.05, rng.uniform(0, 2 * math.pi)
            z, S = prob.lines(z, {i}), (best if cup else best + 2.5 * r)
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


def trim(k, cup=False):
    """Monotonicity fix: where n + 1 scores lower than n, try the n + 1 pile with each piece taken out in turn; keep the lowest
    rest that still balances (taking a piece away can unbalance the others, so each is checked). Runs from the top n down.
    A trimmed cup keeps its width (a wall may still hold a piece up), so it only helps where n + 1 is smaller outright."""
    out = CUP if cup else OUT
    for n in range(max(int(f.stem.split("-")[1]) for f in out.glob(f"{k}-*.json")) - 1, 0, -1):
        big, small = out / f"{k}-{n + 1}.json", out / f"{k}-{n}.json"
        if not big.exists() or existing(big) >= existing(small): continue
        d, prob, best = json.loads(big.read_text()), Pile(k, n), None
        for o in range(n + 1):
            pieces = [p for i, p in enumerate(d["pieces"]) if i != o]
            lines = [[i - (i > o), j - (j > o), a, c] for i, j, a, c in d["lines"] if o not in (i, j)]
            score = d["width"] if cup else max(y for p in pieces for _, y in V.verts(*p))
            e = dict(d, n=n, pieces=pieces, lines=lines, score=score, verified=False, problem=d["problem"].replace(f"{n + 1} regular", f"{n} regular"),
                     trimmed=f"from n = {n + 1}")
            for key in ("contacts", "forces", "height"): e.pop(key, None)
            if score < existing(small) - 1e-10 and (best is None or score < best["score"]) and prob.balanced(e): best = e
        if best:
            print(f"{k}-{n}: {existing(small):.6f} -> {best['score']:.6f} from n = {n + 1}")
            small.write_text(json.dumps(best, indent=1))


def columns(k, n, cup=False):
    """Even k only: pieces flat side down in columns, each on the one below, rows filled from the left. The box takes as many
    per row as fit in its width; the cup tries every row length and keeps the smallest square. Written if it beats the file."""
    t = math.pi / k
    vx, vy = zip(*V.verts(k, 0, 0, t))
    w, h = max(vx) - min(vx), max(vy) - min(vy)
    if cup: per = min(range(1, n + 1), key=lambda p: max(p * w, -(-n // p) * h))
    else: per = int(V.W / w + 1e-12)
    pieces = [[k, (i % per + 0.5) * w, (i // per + 0.5) * h, t] for i in range(n)]
    lines = [[i, j, 0.0, (i % per + 1) * w] if i // per == j // per else [i, j, math.pi / 2, (i // per + 1) * h]
             for i in range(n) for j in range(i + 1, n)]  # same row: the vertical between; else the top of i's row
    top = -(-n // per) * h
    d = {"problem": f"{n} regular {k}-gons of inradius 0.5 piled in an open box of width {V.W}, frictionless", "k": k, "n": n,
         "pieces": pieces, "lines": lines, "score": top, "verified": False, "built": "columns"}
    if cup:
        W = max(min(n, per) * w, top)
        d.update(problem=f"{n} regular {k}-gons of inradius 0.5 in an open square cup, width = rim height, frictionless", width=W, score=W, cup=True)
    path = (CUP if cup else OUT) / f"{k}-{n}.json"
    if d["score"] < existing(path) - 1e-10:
        path.write_text(json.dumps(d, indent=1)); print(f"{'cup ' if cup else ''}{k}-{n}: columns, {d['score']:.6f}")


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    b = run(4, 1, 0.1, rngseed=0, path=tmp / "4-1.json", quiet=True)
    assert abs(b - 1) < 1e-6, b  # a square lies flat
    b = run(3, 1, 0.1, rngseed=0, path=tmp / "3-1.json", quiet=True)
    assert abs(b - 1.5) < 1e-6, b  # a triangle on an edge: inradius + circumradius
    b = run(4, 2, 0.5, rngseed=0, path=tmp / "4-2.json", quiet=True)
    assert abs(b - 1) < 1e-6, b  # two squares side by side on the floor
    assert abs(V.finalize(tmp / "4-2.json") - 1) < 1e-8
    b = run(4, 1, 0.1, rngseed=0, path=tmp / "c4-1.json", quiet=True, cup=True)
    assert abs(b - 1) < 1e-6, b  # one square fills a cup of side 1
    assert abs(V.finalize(tmp / "c4-1.json") - 1) < 1e-8
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("k", nargs="?", type=int)
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=2)
    ap.add_argument("--rng", type=int)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cup", action="store_true", help="open square cup, width = rim height")
    ap.add_argument("--columns", action="store_true", help="even k: flat pieces in columns, for n = 1..12")
    ap.add_argument("--trim", action="store_true", help="derive n from n + 1 where that scores lower")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    (CUP if a.cup else OUT).mkdir(parents=True, exist_ok=True)
    if a.columns:
        for n in range(1, 13): columns(a.k, n, a.cup)
        sys.exit()
    if a.trim: trim(a.k, a.cup); sys.exit()
    run(a.k, a.n, a.minutes, a.rng, cup=a.cup)
