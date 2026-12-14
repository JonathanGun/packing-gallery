# Pack one regular polygon of each side count 3..k+2 into the smallest circle or square; every piece has side 1, or
# with --unit r1 circumradius 1.
#   uv run -q --with numpy --with scipy python3 problems/mixed/solve.py circle 5 --minutes 6 [--seed data/mixed/x.json] [--unit r1]
#   uv run -q --with numpy --with scipy python3 problems/mixed/solve.py --selftest
# Variables: per piece (x, y, theta); per pair a separating line (phi, c): vertices of i have u.w <= c, of j u.w >= c.
# Penalty = squared hinges with margin DELTA; L-BFGS-B repairs at fixed size, then shrink-and-repair plus basin hopping.
# Writes data/mixed/one-each-<shape>-<k>.json (one-each-r1-<shape>-<k>.json for r1) only when it beats what is there. problems/mixed/verify.py proves and finalizes it.
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

DELTA = 1e-7
OUT = Path(__file__).resolve().parents[2] / "data" / "mixed"


def circumradius(n, unit="side"): return 1.0 if unit == "r1" else 1 / (2 * math.sin(math.pi / n))


def area(n, unit="side"): return n * circumradius(n, unit) ** 2 * math.sin(2 * math.pi / n) / 2


class Prob:
    def __init__(self, ns, shape, unit="side"):
        self.ns, self.shape, self.m, self.unit = list(ns), shape, len(ns), unit
        own, off = [], []
        for i, n in enumerate(ns):
            rho = circumradius(n, unit)
            for k in range(n):  # same convention as build.py piece(): angle theta + pi/2 + 2 pi k / n
                a = math.pi / 2 + 2 * math.pi * k / n
                own.append(i); off.append((rho * math.cos(a), rho * math.sin(a)))
        self.own, self.off, self.nv = np.array(own), np.array(off), len(own)
        self.rho = np.array([circumradius(n, unit) for n in ns])
        self.pairs = [(i, j) for i in range(self.m) for j in range(i + 1, self.m)]
        self.q = len(self.pairs)
        P, V, S = [], [], []
        for p, (i, j) in enumerate(self.pairs):
            for v in np.where(self.own == i)[0]: P.append(p); V.append(v); S.append(1.0)
            for v in np.where(self.own == j)[0]: P.append(p); V.append(v); S.append(-1.0)
        self.P, self.V, self.S = np.array(P, int), np.array(V, int), np.array(S)

    def verts(self, z):
        m = self.m
        t = z[2 * m:3 * m][self.own]
        c, s = np.cos(t), np.sin(t)
        dx = c * self.off[:, 0] - s * self.off[:, 1]
        dy = s * self.off[:, 0] + c * self.off[:, 1]
        return z[:m][self.own] + dx, z[m:2 * m][self.own] + dy, dx, dy

    def fg(self, z, S):
        m, q = self.m, self.q
        wx, wy, dx, dy = self.verts(z)
        phi, cc = z[3 * m:3 * m + q], z[3 * m + q:]
        ux, uy = np.cos(phi), np.sin(phi)
        P, V = self.P, self.V
        g = np.maximum(self.S * (ux[P] * wx[V] + uy[P] * wy[V] - cc[P]) + DELTA, 0)
        f = g @ g
        coef = 2 * g * self.S
        gwx = np.bincount(V, coef * ux[P], self.nv).astype(float)
        gwy = np.bincount(V, coef * uy[P], self.nv).astype(float)
        gphi = np.bincount(P, coef * (-uy[P] * wx[V] + ux[P] * wy[V]), q)
        gc = -np.bincount(P, coef, q)
        if self.shape == "circle":
            r = np.sqrt(wx * wx + wy * wy) + 1e-300
            h = np.maximum(r - S + DELTA, 0); f += h @ h
            gwx += 2 * h * wx / r; gwy += 2 * h * wy / r
        else:
            hx = np.maximum(np.abs(wx) - S / 2 + DELTA, 0); hy = np.maximum(np.abs(wy) - S / 2 + DELTA, 0)
            f += hx @ hx + hy @ hy
            gwx += 2 * hx * np.sign(wx); gwy += 2 * hy * np.sign(wy)
        own = self.own
        grad = np.concatenate([np.bincount(own, gwx, m), np.bincount(own, gwy, m),
                               np.bincount(own, -gwx * dy + gwy * dx, m), gphi, gc])
        return f * 1e10, grad * 1e10  # scaled so L-BFGS-B's relative tests see O(1) numbers near the margin

    def viol(self, z, S):
        """Largest hinge argument; <= DELTA/2 means every constraint holds with clearance >= DELTA/2."""
        m, q = self.m, self.q
        wx, wy, _, _ = self.verts(z)
        phi, cc = z[3 * m:3 * m + q], z[3 * m + q:]
        g = self.S * (np.cos(phi)[self.P] * wx[self.V] + np.sin(phi)[self.P] * wy[self.V] - cc[self.P]) + DELTA
        cont = (np.sqrt(wx * wx + wy * wy) - S if self.shape == "circle" else np.maximum(np.abs(wx), np.abs(wy)) - S / 2) + DELTA
        return max(g.max(initial=-1), cont.max())

    def size(self, z):
        wx, wy, _, _ = self.verts(z)
        return float(np.sqrt(wx * wx + wy * wy).max()) if self.shape == "circle" else float(2 * np.maximum(np.abs(wx), np.abs(wy)).max())

    def lines(self, z, only=None):
        """Reset separating lines to centre bisectors (for all pairs, or pairs touching pieces in `only`)."""
        m = self.m
        z = z.copy()
        for p, (i, j) in enumerate(self.pairs):
            if only is not None and i not in only and j not in only: continue
            ax, ay, bx, by = z[i], z[m + i], z[j], z[m + j]
            phi = math.atan2(by - ay, bx - ax)
            z[3 * m + p] = phi
            z[3 * m + self.q + p] = math.cos(phi) * (ax + bx) / 2 + math.sin(phi) * (ay + by) / 2
        return z

    def repair(self, z, S, iters=3000):
        r = minimize(self.fg, z, args=(S,), jac=True, method="L-BFGS-B",
                     options={"maxiter": iters, "maxfun": 2 * iters, "ftol": 1e-15, "gtol": 1e-12})
        return r.x, self.viol(r.x, S) <= DELTA / 2

    def descend(self, z, S, step=0.03, minstep=2e-8, deadline=math.inf):
        z, ok = self.repair(z, S)
        while not ok:
            S *= 1.05; z, ok = self.repair(z, S)
        while step > minstep and time.time() < deadline:
            z2, ok = self.repair(z, S * (1 - step))
            if ok: z, S, step = z2, S * (1 - step), min(step * 1.5, 0.05)
            else: step /= 2
        return z, self.size(z)

    def random(self, rng):
        m = self.m
        L = 1.4 * math.sqrt(sum(area(n, self.unit) for n in self.ns)) + 2 * self.rho.max()
        z = np.zeros(3 * m + 2 * self.q)
        z[:2 * m] = rng.uniform(-L / 2, L / 2, 2 * m)
        z[2 * m:3 * m] = rng.uniform(0, 2 * math.pi, m)
        z = self.lines(z)
        return z, (L * 0.75 if self.shape == "circle" else L * 1.05) + 2 * self.rho.max()


class Pruned(Prob):
    """Pieces whose centres are farther apart than their two circumradii cannot overlap, so only near pairs get hinges.
    Each repair picks the near pairs from its start; viol then also asks every far pair to stay far.
    Subclasses whose z does not start with the centres call activate and far_ok themselves."""
    REACH = 0.6  # slack over the two circumradii for picking near pairs

    def __init__(self, ns, shape, unit="side"):
        super().__init__(ns, shape, unit)
        self.P0, self.V0, self.S0 = self.P, self.V, self.S
        self.pi, self.pj = np.array([p[0] for p in self.pairs], int), np.array([p[1] for p in self.pairs], int)
        self.far = np.zeros(0, int)

    def gaps(self, cx, cy): return np.hypot(cx[self.pi] - cx[self.pj], cy[self.pi] - cy[self.pj]) - self.rho[self.pi] - self.rho[self.pj]

    def activate(self, cx, cy):
        near = self.gaps(cx, cy) < self.REACH
        rows = near[self.P0]
        self.P, self.V, self.S = self.P0[rows], self.V0[rows], self.S0[rows]
        self.far = np.where(~near)[0]

    def far_ok(self, cx, cy): return bool((self.gaps(cx, cy)[self.far] > DELTA).all())

    def repair(self, z, S, iters=3000):
        self.activate(z[:self.m], z[self.m:2 * self.m])
        return super().repair(z, S, iters)

    def viol(self, z, S):
        return super().viol(z, S) if self.far_ok(z[:self.m], z[self.m:2 * self.m]) else 1.0

    def far_lines(self, z):
        """Centre bisectors for pairs whose circumcircles are apart (they separate); the solver's lines for the rest."""
        m, q = self.m, self.q
        z = z.copy()
        for p in np.where(self.gaps(z[:m], z[m:2 * m]) > 1e-6)[0]:
            i, j = self.pairs[p]
            phi = math.atan2(z[m + j] - z[m + i], z[j] - z[i])
            z[3 * m + p] = phi
            z[3 * m + q + p] = math.cos(phi) * (z[i] + z[j]) / 2 + math.sin(phi) * (z[m + i] + z[m + j]) / 2
        return z


def ns_for(k): return list(range(3, k + 3))


def load(path, prob, rng):
    """Start from a stored packing: matching side counts keep their pose, new pieces go to random spots."""
    d = json.loads(Path(path).read_text())
    m = prob.m
    z, Sz = prob.random(rng)
    have = {p[0]: p[1:] for p in d["pieces"]}
    for i, n in enumerate(prob.ns):
        if n in have: z[i], z[m + i], z[2 * m + i] = have[n]
    return prob.lines(z), max(d["container"]["size"] * 1.15, prob.size(prob.lines(z)) * 0.5)


def save(prob, z, path):
    m = prob.m
    out = {"problem": f"one of each, n = 3..{prob.ns[-1]}", "pieces": [[n, z[i], z[m + i], z[2 * m + i] % (2 * math.pi)] for i, n in enumerate(prob.ns)],
           "container": {"shape": prob.shape, "size": prob.size(z)},
           "lines": [[i, j, z[3 * m + p], z[3 * m + prob.q + p]] for p, (i, j) in enumerate(prob.pairs)],
           "score": prob.size(z), "verified": False}
    if prob.unit == "r1": out = dict(out, problem=out["problem"] + ", circumradius 1", unit="r1")
    path.write_text(json.dumps(out, indent=1))


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (OSError, ValueError, KeyError): return math.inf


def run(shape, k, minutes, seeds=(), rngseed=None, path=None, quiet=False, unit="side"):
    rng = np.random.default_rng(rngseed)
    prob = Prob(ns_for(k), shape, unit)
    path = path or OUT / f"one-each-{'r1-' if unit == 'r1' else ''}{shape}-{k}.json"
    t0, best, bz, tries = time.time(), math.inf, None, 0
    starts = [load(s, prob, rng) for s in seeds]
    while time.time() - t0 < minutes * 60:
        tries += 1
        if starts: z, S = starts.pop(0)
        elif bz is None or rng.random() < 0.3: z, S = prob.random(rng)
        else:  # basin hop from the best: move one piece somewhere random, or swap two
            z, m = bz.copy(), prob.m
            if m > 1 and rng.random() < 0.5:
                i, j = rng.choice(m, 2, replace=False)
                for o in (0, m): z[o + i], z[o + j] = z[o + j], z[o + i]
                moved = {i, j}
            else:
                i = int(rng.integers(m)); a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0, best / 2)
                z[i], z[m + i], z[2 * m + i] = r * math.cos(a), r * math.sin(a), rng.uniform(0, 2 * math.pi)
                moved = {i}
            z = prob.lines(z, moved); S = best * 1.03
        z, s = prob.descend(z, S, deadline=t0 + minutes * 60)
        if s < best - 1e-10:
            best, bz = s, z
            if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: {shape} k={k} {s:.9f}", flush=True)
            if s < existing(path) - 1e-10: save(prob, z, path)
    if not quiet: print(f"done {shape} k={k} best {best:.9f} tries {tries} in {time.time() - t0:.0f}s", flush=True)
    return best, bz, prob


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    # gradient check on a random k=3 square instance
    prob = Prob(ns_for(3), "square"); rng = np.random.default_rng(1)
    z, S = prob.random(rng); S *= 0.4
    f, g = prob.fg(z, S); e = 1e-6
    num = np.array([(prob.fg(z + e * np.eye(len(z))[i], S)[0] - prob.fg(z - e * np.eye(len(z))[i], S)[0]) / (2 * e) for i in range(len(z))])
    assert np.allclose(num, g, rtol=1e-4, atol=1e-6 * max(1, abs(g).max())), abs(num - g).max()
    b, _, _ = run("circle", 1, 0.15, rngseed=0, path=tmp / "c.json", quiet=True)
    assert abs(b - 1 / math.sqrt(3)) < 1e-6, b
    b, _, _ = run("square", 1, 0.25, rngseed=0, path=tmp / "s.json", quiet=True)
    assert abs(b - math.cos(math.pi / 12)) < 1e-6, b
    b, _, _ = run("circle", 1, 0.15, rngseed=0, path=tmp / "c1.json", quiet=True, unit="r1")  # a triangle of circumradius 1
    assert abs(b - 1) < 1e-6, b
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shape", nargs="?", choices=["circle", "square"])
    ap.add_argument("k", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--seed", action="append", default=[])
    ap.add_argument("--rng", type=int)
    ap.add_argument("--unit", choices=["side", "r1"], default="side")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    run(a.shape, a.k, a.minutes, a.seed, a.rng, unit=a.unit)
