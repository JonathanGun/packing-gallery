# Klein bottle and Moebius strip: n regular N-gons of side 1 on the cell [0, L)^2 with flipped gluing; minimize L.
#   uv run -q --with numpy --with scipy python3 problems/surfaces/solve.py klein 4 9 --seconds 60
#   uv run -q --with numpy --with scipy --with mpmath python3 problems/surfaces/solve.py --selftest
# z holds the n poses and the separating lines; full(z, L) adds the copies of every piece in the cells around the cell
# (geometry.image), and the hinges of problems/mixed/solve.py keep each piece apart from every copy near it. A copy's
# pose is +-x + const, +-y + const, +-theta + const, so the gradient comes back with those signs. Moebius walls: every
# vertex of a piece keeps 0 <= y <= L with the hinge margin. Writes data/<surface>/<N>-<n>.json when it beats the file.
import argparse, importlib.util, json, math, sys, time
from datetime import date
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from geometry import image, offsets, SURFACES, WALLED
_spec = importlib.util.spec_from_file_location("mixed_solve", HERE.parents[1] / "mixed" / "solve.py")
mixed = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mixed)
DATA = HERE.parents[2] / "data"
DELTA = mixed.DELTA
REACH = 0.6  # slack over two circumradii for the near pairs, as mixed.Pruned


class Surface(mixed.Prob):
    def __init__(self, surface, N, n, Lmin):
        """Lmin: the smallest L the run can reach (it fixes how many cells of copies are needed)."""
        self.surface, self.N, self.n = surface, N, n
        self.cells = [(0, 0)] + [c for c in offsets(surface, 2 * mixed.circumradius(N) + REACH, Lmin) if c != (0, 0)]
        C = len(self.cells)
        sx = np.array([[-1.0 if surface == "klein" and b % 2 else 1.0] * n for a, b in self.cells]).ravel()
        sy = np.array([[-1.0 if surface == "mobius" and a % 2 else 1.0] * n for a, b in self.cells]).ravel()
        self.sx, self.sy, self.st = sx, sy, sx * sy  # x -> -x and y -> -y both turn theta to -theta (+ const)
        self.ns, self.shape, self.m, self.unit, self.delta = [N] * (n * C), "square", n * C, "side", DELTA
        rho = mixed.circumradius(N)
        a = math.pi / 2 + 2 * math.pi * np.arange(N) / N
        self.off = np.tile(np.stack([rho * np.cos(a), rho * np.sin(a)], 1), (self.m, 1))
        self.own, self.nv = np.repeat(np.arange(self.m), N), self.m * N
        self.rho = np.full(self.m, rho)
        # pairs: original i with every copy of j > i, and with the copies of itself outside the cell
        self.pairs = [(i, c * n + j) for i in range(n) for c in range(C) for j in range(n) if j > i or (j == i and c > 0)]
        self.q = len(self.pairs)
        pi_, pj_ = np.array([p[0] for p in self.pairs]), np.array([p[1] for p in self.pairs])
        k = np.arange(N)
        self.P0 = np.repeat(np.arange(self.q), 2 * N)
        self.V0 = np.stack([pi_[:, None] * N + k, pj_[:, None] * N + k], 1).reshape(self.q, 2 * N).ravel()
        self.S0 = np.tile(np.r_[np.ones(N), -np.ones(N)], self.q)
        self.pi, self.pj = pi_, pj_
        self.P, self.V, self.S, self.far = self.P0, self.V0, self.S0, np.zeros(0, int)

    def full(self, z, L):
        """Poses of every copy (cell-major), then the lines."""
        n = self.n
        x, y, t = z[:n], z[n:2 * n], z[2 * n:3 * n]
        X, Y, T = [], [], []
        for a, b in self.cells:
            cx, cy, ct = image(self.surface, L, x, y, t, a, b)
            X.append(cx); Y.append(cy); T.append(ct)
        return np.concatenate([np.concatenate(X), np.concatenate(Y), np.concatenate(T), z[3 * n:]])

    def gaps(self, zm):
        m = self.m
        return np.hypot(zm[self.pi] - zm[self.pj], zm[m + self.pi] - zm[m + self.pj]) - 2 * self.rho[0]

    def activate(self, z, L):
        near = self.gaps(self.full(z, L)) < REACH
        rows = near[self.P0]
        self.P, self.V, self.S = self.P0[rows], self.V0[rows], self.S0[rows]
        self.far = np.where(~near)[0]

    def walls(self, z, L):
        """Moebius wall hinges on the vertices of the originals: value and gradient in (x, y, theta) of the n pieces."""
        n, N = self.n, self.N
        if self.surface not in WALLED: return 0.0, np.zeros(3 * n)
        t = z[2 * n:3 * n][:, None] + math.pi / 2 + 2 * math.pi * np.arange(N) / N
        R = self.rho[0]
        wy = z[n:2 * n][:, None] + R * np.sin(t)
        lo, hi = np.maximum(-wy + DELTA, 0), np.maximum(wy - L + DELTA, 0)
        f = (lo * lo).sum() + (hi * hi).sum()
        dwy = -2 * lo + 2 * hi
        g = np.concatenate([np.zeros(n), dwy.sum(1), (dwy * R * np.cos(t)).sum(1)])
        return f, g

    def fg(self, z, L):
        n, m = self.n, self.m
        f, g = mixed.Prob.fg(self, self.full(z, L), math.inf)
        C = len(self.cells)
        gx, gy, gt = (g[k * m:(k + 1) * m] for k in range(3))
        red = lambda h, s: (h * s).reshape(C, n).sum(0)
        fw, gw = self.walls(z, L)
        return f + fw * 1e10, np.concatenate([red(gx, self.sx) + gw[:n] * 1e10, red(gy, self.sy) + gw[n:2 * n] * 1e10,
                                              red(gt, self.st) + gw[2 * n:] * 1e10, g[3 * m:]])

    def viol(self, z, L):
        n = self.n
        if (np.abs(z[:n] - L / 2) > L).any() or (np.abs(z[n:2 * n] - L / 2) > L).any(): return 1.0  # drifted past the copies
        zm = self.full(z, L)
        if (self.gaps(zm)[self.far] <= DELTA).any(): return 1.0
        m, q = self.m, self.q
        wx, wy, _, _ = self.verts(zm)
        phi, cc = zm[3 * m:3 * m + q], zm[3 * m + q:]
        h = self.S * (np.cos(phi)[self.P] * wx[self.V] + np.sin(phi)[self.P] * wy[self.V] - cc[self.P]) + DELTA
        v = h.max(initial=-1)
        if self.surface in WALLED:
            ow = wy[:self.n * self.N]
            v = max(v, (np.maximum(-ow, ow - L) + DELTA).max())
        return v

    def rewrap(self, z, L):
        """Each piece as its copy with the centre in the cell (the copies only cover pieces near the cell); lines reset
        when any piece moved, since its pairs now meet other copies."""
        n = self.n
        P = [wrap(self.surface, L, z[i], z[n + i], z[2 * n + i]) for i in range(n)]
        if all(abs(P[i][0] - z[i]) < 1e-15 and abs(P[i][1] - z[n + i]) < 1e-15 for i in range(n)): return z
        z = z.copy()
        for i, (x, y, t) in enumerate(P): z[i], z[n + i], z[2 * n + i] = x, y, t
        return self.lines(z, L)

    def repair(self, z, L, iters=3000):
        z = self.rewrap(z, L)
        self.activate(z, L)
        return mixed.Prob.repair(self, z, L, iters)

    def lines(self, z, L, only=None):
        zm = mixed.Prob.lines(self, self.full(z, L), only)
        z = z.copy(); z[3 * self.n:] = zm[3 * self.m:]
        return z

    def descend(self, z, L, step=0.03, minstep=2e-8, deadline=math.inf):
        z, ok = self.repair(z, L)
        while not ok:
            L *= 1.05; z = self.lines(z, L); z, ok = self.repair(z, L)
        while step > minstep and time.time() < deadline:
            z2, ok = self.repair(z, L * (1 - step))
            if ok: z, L, step = z2, L * (1 - step), min(step * 1.5, 0.05)
            else: step /= 2
        return z, L

    def random(self, rng):
        n = self.n
        L = math.sqrt(n * mixed.area(self.N) / 0.45) + 0.5
        z = np.zeros(3 * n + 2 * self.q)
        z[:2 * n] = rng.uniform(0, L, 2 * n)
        z[2 * n:3 * n] = rng.uniform(0, 2 * math.pi, n)
        return self.lines(z, L), L


def wrap(surface, L, x, y, t):
    """The same piece, as the copy whose centre is in the cell."""
    if surface == "klein":
        b = -math.floor(y / L); x, y, t = image(surface, L, x, y, t, 0, b)
        a = -math.floor(x / L); x, y, t = image(surface, L, x, y, t, a, 0)
    else:
        a = -math.floor(x / L); x, y, t = image(surface, L, x, y, t, a, 0)
    return [min(max(x, 0.0), L), min(max(y, 0.0), L), t % (2 * math.pi)]


def save(prob, z, L, path):
    n = prob.n
    poses = [wrap(prob.surface, L, z[i], z[n + i], z[2 * n + i]) for i in range(n)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": f"{prob.surface}/{prob.N}/{n}", "surface": prob.surface, "N": prob.N, "n": n, "score": L,
                                "holder": "Jonathan Gunawan", "date": date.today().isoformat(), "config": {"poses": poses}}))


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (OSError, ValueError, KeyError): return math.inf


def grid(surface, k, path):
    """k x k axis-aligned unit squares on the k x k cell: both gluings map the grid onto itself."""
    poses = [[i + 0.5, j + 0.5, math.pi / 4] for i in range(k) for j in range(k)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": f"{surface}/4/{k * k}", "surface": surface, "N": 4, "n": k * k, "score": float(k),
                                "holder": "Jonathan Gunawan", "date": date.today().isoformat(), "trivial": True, "config": {"poses": poses}}))
    return float(k)


class Disks:
    """n disks of diameter 1 (N = 0): a penalty on every centre pair closer than 1 (copies included) and on centres
    closer than 1/2 to a wall, minimised by L-BFGS; L shrinks while the penalty can be driven to zero."""
    def __init__(self, surface, n):
        self.surface, self.n = surface, n

    def setup(self, L):
        n, surf = self.n, self.surface
        cells = offsets(surf, 1.0, L)
        # copy of j in cell (a, b): (sx x + ax L, sy y + by L)
        C = [(-1.0 if surf == "klein" and b % 2 else 1.0, -1.0 if surf == "mobius" and a % 2 else 1.0,
              a, b if surf == "klein" else (1 if surf == "mobius" and a % 2 else 0)) for a, b in cells]
        I, J, K = zip(*[(i, j, k) for k, (a, b) in enumerate(cells) for i in range(n) for j in range(i, n) if j > i or (a, b) != (0, 0)])
        self.I, self.J = np.array(I), np.array(J)
        c = np.array([C[k] for k in K]); self.sx, self.sy, self.ox, self.oy = c[:, 0], c[:, 1], c[:, 2] * L, c[:, 3] * L

    def fg(self, z, L):
        n = self.n; x, y = z[:n], z[n:]
        dx = self.sx * x[self.J] + self.ox - x[self.I]; dy = self.sy * y[self.J] + self.oy - y[self.I]
        d = np.maximum(np.hypot(dx, dy), 1e-12); h = np.maximum(1 - d, 0)
        gd = -2 * h / d
        gx, gy = np.zeros(n), np.zeros(n)
        np.add.at(gx, self.I, -gd * dx); np.add.at(gx, self.J, gd * dx * self.sx)
        np.add.at(gy, self.I, -gd * dy); np.add.at(gy, self.J, gd * dy * self.sy)
        f = (h * h).sum()
        if self.surface in WALLED:
            lo, hi = np.maximum(0.5 - y, 0), np.maximum(y - L + 0.5, 0)
            f += (lo * lo).sum() + (hi * hi).sum(); gy += -2 * lo + 2 * hi
        return f, np.concatenate([gx, gy])

    def slack(self, z, L):
        """The worst violation: 1 - (closest pair) or 1/2 - (closest wall distance)."""
        n = self.n; x, y = z[:n], z[n:]
        d = np.hypot(self.sx * x[self.J] + self.ox - x[self.I], self.sy * y[self.J] + self.oy - y[self.I])
        v = 1 - d.min(initial=9)
        return max(v, 0.5 - y.min(), y.max() - L + 0.5) if self.surface in WALLED else v

    def wrap(self, z, L):
        n = self.n
        P = [wrap(self.surface, L, z[i], z[n + i], 0.0) for i in range(n)]
        return np.array([p[0] for p in P] + [p[1] for p in P])

    def repair(self, z, L):
        from scipy.optimize import minimize
        z = self.wrap(z, L); self.setup(L)
        z = minimize(self.fg, z, args=(L,), jac=True, method="L-BFGS-B", options={"maxiter": 3000, "ftol": 1e-30, "gtol": 1e-14}).x
        z = self.wrap(z, L); self.setup(L)
        return z, self.slack(z, L) < 1e-10

    def descend(self, z, L, deadline=math.inf, step=0.03, minstep=2e-8):
        z, ok = self.repair(z, L)
        while not ok: L *= 1.05; z, ok = self.repair(z, L)
        while step > minstep and time.time() < deadline:
            z2, ok = self.repair(z, L * (1 - step))
            if ok: z, L, step = z2, L * (1 - step), min(step * 1.5, 0.05)
            else: step /= 2
        return z, L

    def exact(self, z, L):
        """Stretch the packing until every gap is >= 0: all distances scale with the cell."""
        self.setup(L); n = self.n
        x, y = z[:n], z[n:]
        d = np.hypot(self.sx * x[self.J] + self.ox - x[self.I], self.sy * y[self.J] + self.oy - y[self.I]).min(initial=9)
        f = 1 / min(d, 1.0)
        if self.surface in WALLED: f = max(f, 0.5 / y.min(), 0.5 / (L - y.max()))
        return z * f * (1 + 1e-12), L * f * (1 + 1e-12)


def run_disks(surface, n, seconds, rngseed, path, quiet, warm):
    rng, prob = np.random.default_rng(rngseed), Disks(surface, n)
    t0, best, bz, tries = time.time(), math.inf, None, 0
    L0 = math.sqrt(n * math.pi / 4 / 0.5) + 0.5
    if warm and path.exists():
        P = np.array(json.loads(path.read_text())["config"]["poses"], float); best = existing(path)
        bz, best = prob.descend(np.concatenate([P[:, 0], P[:, 1]]), best * (1 + 1e-6), deadline=t0 + seconds)
    while time.time() - t0 < seconds:
        tries += 1
        if bz is None or rng.random() < 0.3: z, L = rng.uniform(0, L0, 2 * n), L0
        else:
            z = bz.copy(); i = int(rng.integers(n)); z[i], z[n + i] = rng.uniform(0, best, 2); L = best * 1.03
        z, L = prob.descend(z, L, deadline=t0 + seconds)
        z, L = prob.exact(z, L)
        if L < best - 1e-10:
            best, bz = L, z
            if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: {surface} disks n={n} {L:.9f}", flush=True)
            if L < existing(path) - 1e-10:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"id": f"{surface}/0/{n}", "surface": surface, "N": 0, "n": n, "score": L, "holder": "Jonathan Gunawan",
                                            "date": date.today().isoformat(), "config": {"poses": [[float(z[i]), float(z[n + i]), 0.0] for i in range(n)]}}))
    if not quiet: print(f"done {surface} disks n={n} best {best:.9f} tries {tries} in {time.time() - t0:.0f}s", flush=True)
    return best


def run(surface, N, n, seconds, rngseed=None, path=None, quiet=False, warm=False):
    path = path or DATA / surface / f"{N}-{n}.json"
    if N == 0: return run_disks(surface, n, seconds, rngseed, path, quiet, warm)
    if N == 4 and math.isqrt(n) ** 2 == n: return grid(surface, math.isqrt(n), path)
    rng = np.random.default_rng(rngseed)
    prob = Surface(surface, N, n, math.sqrt(n * mixed.area(N)))
    t0, best, bz, tries = time.time(), math.inf, None, 0
    if warm and path.exists():  # start the hops from the record (re-relaxed, so its own L is the bar)
        P = np.array(json.loads(path.read_text())["config"]["poses"], float); best = existing(path)
        z, L = prob.random(rng); z[:3 * n] = np.concatenate([P[:, 0], P[:, 1], P[:, 2]]); L = best * (1 + 1e-6)
        bz = prob.descend(prob.lines(z, L), L, deadline=t0 + seconds)[0]
    while time.time() - t0 < seconds:
        tries += 1
        if bz is None or rng.random() < 0.3: z, L = prob.random(rng)
        else:  # basin hop: re-place one piece
            z = bz.copy(); i = int(rng.integers(n))
            z[i], z[n + i], z[2 * n + i] = rng.uniform(0, best), rng.uniform(0, best), rng.uniform(0, 2 * math.pi)
            L = best * 1.03; z = prob.lines(z, L, {i})
        z, L = prob.descend(z, L, deadline=t0 + seconds)
        if L < best - 1e-10:
            best, bz = L, z
            if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: {surface} N={N} n={n} {L:.9f}", flush=True)
            if L < existing(path) - 1e-10: save(prob, z, L, path)
    if not quiet: print(f"done {surface} N={N} n={n} best {best:.9f} tries {tries} in {time.time() - t0:.0f}s", flush=True)
    return best


def selftest():
    import tempfile
    from verify import check
    tmp = Path(tempfile.mkdtemp())
    prob = Surface("klein", 5, 3, 3.0); rng = np.random.default_rng(1)
    z, L = prob.random(rng); L *= 0.6
    prob.activate(z, L)
    f, g = prob.fg(z, L); e = 1e-7
    num = np.array([(prob.fg(z + e * np.eye(len(z))[i], L)[0] - prob.fg(z - e * np.eye(len(z))[i], L)[0]) / (2 * e) for i in range(len(z))])
    assert np.allclose(num, g, rtol=1e-4, atol=1e-5 * max(1, abs(g).max())), abs(num - g).max()
    for surf in SURFACES:  # n = k^2 squares are the k x k grid, built directly (density 1, so optimal)
        assert run(surf, 4, 9, 1, path=tmp / f"g{surf}.json", quiet=True) == 3.0
        assert check(json.loads((tmp / f"g{surf}.json").read_text())) >= 3.0
    run("mobius", 4, 2, 20, rngseed=2, path=tmp / "d.json", quiet=True)  # pieces drifted cells away from their copies (12-16)
    check(json.loads((tmp / "d.json").read_text()))
    b = run("klein", 3, 2, 20, rngseed=0, path=tmp / "k.json", quiet=True)
    check(json.loads((tmp / "k.json").read_text()))
    w = tmp / "w.json"; w.write_text((DATA / "klein" / "7-9.json").read_text())  # a warm run starts from the record: never worse
    assert run("klein", 7, 9, 0.5, rngseed=0, path=w, quiet=True, warm=True) <= existing(DATA / "klein" / "7-9.json") + 1e-9
    b2 = run("mobius", 3, 2, 20, rngseed=0, path=tmp / "m.json", quiet=True)
    check(json.loads((tmp / "m.json").read_text()))
    for surf in SURFACES:  # one disk: L = 1 everywhere; two on the Klein bottle / torus-like: sqrt 2 at worst
        assert abs(run(surf, 0, 1, 2, rngseed=0, path=tmp / f"d1{surf}.json", quiet=True) - 1) < 1e-6, surf
        run(surf, 0, 5, 10, rngseed=0, path=tmp / f"d5{surf}.json", quiet=True)
        check(json.loads((tmp / f"d5{surf}.json").read_text())); check(json.loads((tmp / f"d1{surf}.json").read_text()))
    print("selftest ok", b, b2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("surface", nargs="?", choices=SURFACES)
    ap.add_argument("N", nargs="?", type=int)
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rng", type=int)
    ap.add_argument("--warm", action="store_true", help="hop from the record instead of starting cold")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    run(a.surface, a.N, a.n, a.seconds, a.rng, warm=a.warm)
