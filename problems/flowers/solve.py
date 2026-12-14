# Flowers: n regular k-gons of side 1 around a central circle, each touching it from outside, none overlapping. Minimize the radius r.
#   uv run -q --with numpy --with scipy python3 problems/flowers/solve.py 4 9 --seconds 60
#   uv run -q --with numpy --with scipy python3 problems/flowers/solve.py --selftest
# Each piece is (alpha, tau): alpha is the direction of its contact point r u(alpha); tau walks round the polygon's boundary,
# alternating a vertex phase (the vertex sits at the contact point, the polygon turns through its exterior angle) and an edge
# phase (the edge lies on the tangent line and slides along it). Every tau gives a pose that touches the circle exactly and
# stays outside it, so only the pairs need penalties: the separating lines and hinges of problems/mixed/solve.py.
# n copies that fit round one point (n times the interior angle <= 2 pi) are trivial: r = 0, built directly.
# Writes data/flowers/flower-<k>-<n>.json only when it beats what is there. problems/flowers/verify.py proves and finalizes it.
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("mixed_solve", HERE.parents[1] / "mixed" / "solve.py")
mixed = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mixed)
OUT = HERE.parents[2] / "data" / "flowers"
DELTA = mixed.DELTA
EPS = 1e-11  # trivial cases: each shared vertex sits this far out from the centre, so neighbours are strictly apart


def trivial(k, n): return n * (k - 2) <= 2 * k  # n interior angles pi (k - 2) / k fit in 2 pi


class Pruned(mixed.Prob):
    """Equal pieces: a pair whose centres are more than two circumradii apart cannot overlap, so only near pairs get hinges.
    Each repair picks the near pairs from its start; viol then also asks every far pair to stay far."""
    REACH = 0.6  # slack over two circumradii for picking near pairs

    def setup(self):
        self.P0, self.V0, self.S0 = self.P, self.V, self.S
        self.pi, self.pj = np.array([p[0] for p in self.pairs], int), np.array([p[1] for p in self.pairs], int)
        self.far = np.zeros(0, int)

    def gaps(self, cx, cy): return np.hypot(cx[self.pi] - cx[self.pj], cy[self.pi] - cy[self.pj]) - 2 * self.rho[0]

    def activate(self, cx, cy):
        near = self.gaps(cx, cy) < self.REACH
        rows = near[self.P0]
        self.P, self.V, self.S = self.P0[rows], self.V0[rows], self.S0[rows]
        self.far = np.where(~near)[0]

    def far_ok(self, cx, cy): return bool((self.gaps(cx, cy)[self.far] > DELTA).all())

    def far_lines(self, zm):
        """Centre bisectors for pairs whose circumcircles are apart (they separate); the solver's lines for the rest."""
        m, q = self.m, self.q
        zm = zm.copy()
        for p in np.where(self.gaps(zm[:m], zm[m:2 * m]) > 1e-6)[0]:
            i, j = self.pairs[p]
            phi = math.atan2(zm[m + j] - zm[m + i], zm[j] - zm[i])
            zm[3 * m + p] = phi
            zm[3 * m + q + p] = math.cos(phi) * (zm[i] + zm[j]) / 2 + math.sin(phi) * (zm[m + i] + zm[m + j]) / 2
        return zm


class Flower(Pruned):
    def __init__(self, k, n):
        super().__init__([k] * n, "square")  # the container check is switched off by passing size = inf
        self.k = k
        self.setup()
        rho = 1 / (2 * math.sin(math.pi / k))
        a = math.pi / 2 + 2 * math.pi * np.arange(k + 1) / k
        self.LV = np.stack([rho * np.cos(a), rho * np.sin(a)], 1)  # LV[k] = LV[0]
        self.a = a

    def pose(self, z, r):
        """(x, y, theta) of every piece, and the derivatives of each with respect to alpha and tau."""
        m, k = self.m, self.k
        al, tau = z[:m], z[m:2 * m]
        T = np.mod(tau, 2 * k); j = np.minimum(np.floor(T / 2).astype(int), k - 1); f2 = T - 2 * j
        vert = f2 < 1
        f = np.where(vert, f2, f2 - 1)
        gam = np.where(vert, self.a[j] - math.pi / k + f * 2 * math.pi / k, self.a[j] + math.pi / k)
        dgam = np.where(vert, 2 * math.pi / k, 0.0)
        e = self.LV[j + 1] - self.LV[j]
        b = self.LV[j] + np.where(vert, 0.0, f)[:, None] * e
        db = np.where(vert[:, None], 0.0, e)
        th = al + math.pi - gam
        c, s = np.cos(th), np.sin(th)
        Bx, By = c * b[:, 0] - s * b[:, 1], s * b[:, 0] + c * b[:, 1]
        dBx, dBy = c * db[:, 0] - s * db[:, 1], s * db[:, 0] + c * db[:, 1]
        ux, uy = np.cos(al), np.sin(al)
        x, y = r * ux - Bx, r * uy - By
        # d/dalpha: theta moves with alpha; d/dtau: theta moves by -dgam, b by db
        dxa, dya = -r * uy + By, r * ux - Bx
        dxt, dyt = -By * dgam - dBx, Bx * dgam - dBy
        return x, y, th, (dxa, dya, dxt, dyt, dgam)

    def full(self, z, r):
        m = self.m
        x, y, th, J = self.pose(z, r)
        return np.concatenate([x, y, th, z[2 * m:]]), J

    def fg(self, z, r):
        m = self.m
        zm, (dxa, dya, dxt, dyt, dgam) = self.full(z, r)
        f, g = super().fg(zm, math.inf)
        gx, gy, gt = g[:m], g[m:2 * m], g[2 * m:3 * m]
        return f, np.concatenate([gx * dxa + gy * dya + gt, gx * dxt + gy * dyt - gt * dgam, g[3 * m:]])

    def viol(self, z, r):
        zm = self.full(z, r)[0]
        return super().viol(zm, math.inf) if self.far_ok(zm[:self.m], zm[self.m:2 * self.m]) else 1.0

    def repair(self, z, r, iters=1500):
        x, y, _, _ = self.pose(z, r)
        self.activate(x, y)
        return super().repair(z, r, iters)

    def lines(self, z, r, only=None):
        m = self.m
        zm = super().lines(self.full(z, r)[0], only)
        z = z.copy(); z[2 * m:] = zm[3 * m:]
        return z

    def descend(self, z, r, step=0.03, minstep=2e-8, deadline=math.inf):
        """Shrink and repair until the step is spent or the deadline passes (near a jam the packing creeps for thousands
        of repairs, so the deadline is what usually ends it)."""
        z, ok = self.repair(z, r)
        while not ok:
            r *= 1.05; z = self.lines(z, r); z, ok = self.repair(z, r)
        while step > minstep and time.time() < deadline:
            z2, ok = self.repair(z, r * (1 - step))
            if ok: z, r, step = z2, r * (1 - step), min(step * 1.5, 0.05)
            else: step /= 2
        return z, r

    def random(self, rng):
        m, k = self.m, self.k
        z = np.zeros(2 * m + 2 * self.q)
        z[:m] = 2 * math.pi * np.arange(m) / m + rng.normal(0, 0.3 / m, m) + rng.uniform(0, 2 * math.pi)
        z[m:2 * m] = rng.uniform(0, 2 * k, m)
        r = 1.3 * m * self.rho[0] / math.pi + self.rho[0]
        return self.lines(z, r), r


def trivial_packing(k, n):
    """Each piece has a vertex just off the centre, the pieces spaced evenly round it; lines through the centre between them."""
    rho = 1 / (2 * math.sin(math.pi / k))
    beta = [2 * math.pi * i / n for i in range(n)]
    pieces = [[k, (EPS + rho) * math.cos(b), (EPS + rho) * math.sin(b), (b + math.pi / 2) % (2 * math.pi)] for b in beta]
    lines = []
    for i in range(n):
        for j in range(i + 1, n):
            d = math.remainder(beta[j] - beta[i], 2 * math.pi)
            mu = beta[i] + d / 2
            lines.append([i, j, mu + math.copysign(math.pi / 2, d), 0.0])
    return {"problem": f"flower, {n} regular {k}-gons", "k": k, "n": n, "pieces": pieces, "lines": lines,
            "r": 0.0, "score": 0.0, "trivial": True, "verified": False}


def save(prob, z, r, path):
    m = prob.m
    zm = prob.far_lines(prob.full(z, r)[0])
    x, y, th = zm[:m], zm[m:2 * m], zm[2 * m:3 * m]
    z = np.concatenate([z[:2 * m], zm[3 * m:]])
    out = {"problem": f"flower, {m} regular {prob.k}-gons", "k": prob.k, "n": m,
           "pieces": [[prob.k, x[i], y[i], th[i] % (2 * math.pi)] for i in range(m)],
           "lines": [[i, j, z[2 * m + p], z[2 * m + prob.q + p]] for p, (i, j) in enumerate(prob.pairs)],
           "r": r, "score": r, "trivial": False, "verified": False}
    path.write_text(json.dumps(out, indent=1))


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (OSError, ValueError, KeyError): return math.inf


def run(k, n, seconds, rngseed=None, path=None, quiet=False):
    path = path or OUT / f"flower-{k}-{n}.json"
    if trivial(k, n):
        if existing(path) > 0: path.write_text(json.dumps(trivial_packing(k, n), indent=1))
        return 0.0, None, None
    rng = np.random.default_rng(rngseed)
    prob = Flower(k, n)
    t0, best, bz, tries = time.time(), math.inf, None, 0
    while time.time() - t0 < seconds:
        tries += 1
        if bz is None or rng.random() < 0.3: z, r = prob.random(rng)
        else:  # basin hop from the best: re-place one piece, or swap two pieces' contact directions
            z, m = bz.copy(), prob.m
            if rng.random() < 0.5:
                i, j = rng.choice(m, 2, replace=False); z[i], z[j] = z[j], z[i]; moved = {i, j}
            else:
                i = int(rng.integers(m)); z[i] += rng.normal(0, 0.5); z[m + i] = rng.uniform(0, 2 * prob.k); moved = {i}
            r = best * 1.03; z = prob.lines(z, r, moved)
        z, r = prob.descend(z, r, deadline=t0 + seconds)
        if r < best - 1e-10:
            best, bz = r, z
            if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: k={k} n={n} {r:.9f}", flush=True)
            if r < existing(path) - 1e-10: save(prob, z, r, path)
    if not quiet: print(f"done k={k} n={n} best {best:.9f} tries {tries} in {time.time() - t0:.0f}s", flush=True)
    return best, bz, prob


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    prob = Flower(5, 4); rng = np.random.default_rng(1)
    z, r = prob.random(rng); r *= 0.3
    z[prob.m:2 * prob.m] = rng.uniform(0, 10, prob.m)  # both phases, away from the kinks
    f, g = prob.fg(z, r); e = 1e-7
    num = np.array([(prob.fg(z + e * np.eye(len(z))[i], r)[0] - prob.fg(z - e * np.eye(len(z))[i], r)[0]) / (2 * e) for i in range(len(z))])
    assert np.allclose(num, g, rtol=1e-4, atol=1e-5 * max(1, abs(g).max())), abs(num - g).max()
    # every pose touches the circle and stays outside it
    x, y, th, _ = prob.pose(z, 1.7)
    for i in range(prob.m):
        P = np.array(mixed_piece(prob.k, x[i], y[i], th[i]))
        u = np.array([math.cos(z[i]), math.sin(z[i])])
        assert abs((P @ u).min() - 1.7) < 1e-12, (P @ u).min()
    # 4 squares fit round a point, 5 do not; 3 pentagons do, 3 heptagons do not
    assert trivial(4, 4) and not trivial(4, 5) and trivial(3, 6) and not trivial(3, 7) and trivial(5, 3) and not trivial(7, 3)
    b, _, _ = run(4, 5, 20, rngseed=0, path=tmp / "f.json", quiet=True)
    assert 0 < b < 1, b
    print("selftest ok", b)


def mixed_piece(N, x, y, t):
    R = 1 / (2 * math.sin(math.pi / N))
    return [(x + R * math.cos(t + math.pi / 2 + 2 * math.pi * k / N), y + R * math.sin(t + math.pi / 2 + 2 * math.pi * k / N)) for k in range(N)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("k", nargs="?", type=int)
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rng", type=int)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    run(a.k, a.n, a.seconds, a.rng)
