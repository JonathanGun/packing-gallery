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
# --bowl: the same pieces in the lower half disk x^2 + y^2 <= R^2, y <= 0, no lid; minimize R (data/gravity-bowl/). Packing
# shrinks the half disk; settling keeps R and drops the rim, and a pile that ends above the rim gets a bigger bowl.
# --tilt: box piles scored by the tilt LP of verify.py (the largest angle gravity can turn either way with the pile held
# fixed); maximize it (data/gravity-tilt/). Starts: the data/gravity pile, random, wall-to-wall rows; moves: basin hops and
# jitters of every position and angle, each settled again, some with gravity turned while settling.
#   uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 5 6 --minutes 2 --bowl
#   uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 5 6 --minutes 2 --tilt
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
BOWL = HERE.parents[2] / "data" / "gravity-bowl"
TILT = HERE.parents[2] / "data" / "gravity-tilt"
DEBUG = False
BIG = 1e9  # side of mixed's square container: no constraint (the bowl adds its own)
OPEN = 1e6  # lid height while settling: no lid
WEIGHT = 0.1  # per piece while settling; light against the 1e10 hinges, so a contact sinks < 1e-10


class Pile(mixed.Prob):
    phi = 0.0  # gravity turned by phi (radians, > 0 to the left) while settling
    minstep = 1e-4  # packing descent stops here: coarse, the settle does the fine work
    polished = False  # a settled pile that fails the balance LP gets a Newton polish (see polish)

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
        sx, cy = math.sin(self.phi), math.cos(self.phi)
        def F(z, w):
            f, g = self.fg(z, OPEN)
            g = g.copy()
            if not self.phi:
                g[m:2 * m] += w
                return f + w * z[m:2 * m].sum(), g
            g[:m] += w * sx; g[m:2 * m] += w * cy  # potential of gravity (-sin phi, -cos phi)
            return f + w * (sx * z[:m].sum() + cy * z[m:2 * m].sum()), g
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
        return V.solve_forces(d["pieces"], V.contacts(d["pieces"], V.width(d), V.bowl(d))) is not None

    def hop(self, z, i, best, rng):
        """Basin hop: lift piece i above the pile at a random spot. Returns the start and the lid to pack it under."""
        z, m, r = z.copy(), self.m, self.rho[0]
        z[i], z[m + i], z[2 * m + i] = rng.uniform(r, max(r, self.W - r)), best + r + 0.05, rng.uniform(0, 2 * math.pi)
        return self.lines(z, {i}), best + 2.5 * r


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

    def hop(self, z, i, best, rng):
        return super().hop(z, i, best, rng)[0], best

    def record(self, z):
        d = super().record(z)
        wx, wy, _, _ = self.verts(z)
        W = float(max(wx.max(), wy.max()))
        if wy.max() > self.W + 1e-10: W = math.inf  # it settled above the rim: no cup
        d.update(problem=f"{self.m} regular {self.k}-gons of inradius 0.5 in an open square cup, width = rim height, frictionless",
                 width=W, score=W, cup=True)
        return d


class Bowl(Pile):
    """Lower half disk x^2 + y^2 <= R^2, y <= 0. Packing: the half disk of radius S (rim at y = 0). Settling: R fixed, no rim.
    mixed's pair hinges come from its square container at side BIG (inactive); the arc and the rim are added here."""
    open = False
    minstep = 1e-7  # the settle keeps R, so R is only as tight as the packing
    polished = True

    def __init__(self, k, n):
        super().__init__(k, n)
        self.shape, self.R = "free", None

    def fg(self, z, S):
        f, g = mixed.Prob.fg(self, z, BIG)
        m, R = self.m, (self.R if self.open else S)
        wx, wy, dx, dy = self.verts(z)
        r = np.sqrt(wx * wx + wy * wy) + 1e-300
        h = np.maximum(r - R + self.delta, 0)
        fb, gwx, gwy = h @ h, 2 * h * wx / r, 2 * h * wy / r
        if not self.open:
            hr = np.maximum(wy + self.delta, 0); fb += hr @ hr; gwy = gwy + 2 * hr
        own = self.own
        gb = np.concatenate([np.bincount(own, gwx, m), np.bincount(own, gwy, m), np.bincount(own, -gwx * dy + gwy * dx, m), np.zeros(2 * self.q)])
        return f + fb * 1e10, g + gb * 1e10

    def viol(self, z, S):
        v = mixed.Prob.viol(self, z, BIG)
        wx, wy, _, _ = self.verts(z)
        c = np.sqrt(wx * wx + wy * wy) - (self.R if self.open else S)
        if not self.open: c = np.maximum(c, wy)
        return max(v, float((c + self.delta).max()))

    def size(self, z):
        wx, wy, _, _ = self.verts(z)
        return float(np.sqrt(wx * wx + wy * wy).max())

    def random(self, rng):
        m, r = self.m, self.rho[0]
        R = math.sqrt(2.6 * m * mixed.area(self.k, "d1") / math.pi) + 2 * r
        z = np.zeros(3 * m + 2 * self.q)
        rad, ang = (R - r) * np.sqrt(rng.uniform(0, 1, m)), rng.uniform(math.pi, 2 * math.pi, m)
        z[:m], z[m:2 * m] = rad * np.cos(ang), np.minimum(rad * np.sin(ang), -r)
        flat = (0 if self.k % 2 else math.pi / self.k) + 2 * math.pi / self.k * rng.integers(self.k, size=m)
        z[2 * m:3 * m] = flat if rng.random() < 0.5 else rng.uniform(0, 2 * math.pi, m)
        return self.lines(z), R

    def hop(self, z, i, best, rng):
        z, m, r = z.copy(), self.m, self.rho[0]
        z[i], z[m + i], z[2 * m + i] = rng.uniform(-0.6, 0.6) * max(best - r, 0), -r - 0.01, rng.uniform(0, 2 * math.pi)
        return self.lines(z, {i}), best

    def settle(self, z):
        self.R, self.open = self.size(z), True
        try:
            for _ in range(6):  # a pile that settles above the rim gets a bigger bowl and settles again
                z, ok = super().settle(z)
                top = float(self.verts(z)[1].max())
                if not ok or top <= 1e-10: return z, ok
                self.R += top + 1e-3
            return z, False
        finally: self.open = False

    def record(self, z):
        d = super().record(z)
        R = self.size(z)
        if self.verts(z)[1].max() > 1e-10: R = math.inf  # above the rim: no bowl
        d.update(problem=f"{self.m} regular {self.k}-gons of inradius 0.5 in the lower half of a disk of radius R, frictionless",
                 container={"shape": "bowl", "R": R}, score=R)
        return d


def _edges(k, x, y, t):
    """Vertices and outward unit edge normals (edge e from vertex e to e + 1) of a CCW piece."""
    P = V.verts(k, x, y, t)
    N = []
    for e in range(k):
        (x0, y0), (x1, y1) = P[e], P[(e + 1) % k]
        L = math.hypot(x1 - x0, y1 - y0); N.append(((y1 - y0) / L, (x0 - x1) / L))
    return P, N


def separating_lines(pieces):
    """[i, j, phi, c] per pair: the edge normal of largest gap, the line in the middle of the gap (i on the low side)."""
    out = []
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            best = None
            for a, b, sg in ((i, j, 1), (j, i, -1)):
                Pa, Na = _edges(*pieces[a]); Pb = V.verts(*pieces[b])
                for (nx, ny) in Na:
                    lo, hi = max(nx * x + ny * y for x, y in Pa), min(nx * x + ny * y for x, y in Pb)
                    if best is None or hi - lo > best[0]: best = (hi - lo, sg * nx, sg * ny, sg * (lo + hi) / 2)
            _, ux, uy, c = best
            out.append([i, j, math.atan2(uy, ux), c])
    return out


def polish(d, tol=1e-6, iters=30):
    """Newton on the near-contacts of a settled pile: the settle (L-BFGS-B on stiff hinges) stalls with forces ~1% off.
    Contacts within tol become equations (a vertex on the floor, a wall, the arc or another piece's edge: gap = 0), with
    their forces as unknowns and the balance of every piece; Gauss-Newton (least squares, finite differences) on poses and
    forces together. Returns the pile with polished pieces and fresh separating lines, or None if it does not converge."""
    import numpy as np
    n, Wd, R = d["n"], V.width(d), V.bowl(d)
    pcs = [list(p) for p in d["pieces"]]
    old, V.TOL = V.TOL, tol
    try: cs = V.contacts(pcs, Wd, R)
    finally: V.TOL = old
    if not cs: return None
    cons = []  # (a, b, j, owner of the vertex, edge body, edge index)
    for a, b, px, py, nx, ny in cs:
        if a < 0:
            P = V.verts(*pcs[b]); j = min(range(len(P)), key=lambda q: math.hypot(P[q][0] - px, P[q][1] - py))
            cons.append((a, b, j, b, None, None)); continue
        Pb, Pa = V.verts(*pcs[b]), V.verts(*pcs[a])
        jb = min(range(len(Pb)), key=lambda q: math.hypot(Pb[q][0] - px, Pb[q][1] - py))
        ja = min(range(len(Pa)), key=lambda q: math.hypot(Pa[q][0] - px, Pa[q][1] - py))
        if math.hypot(Pb[jb][0] - px, Pb[jb][1] - py) <= 1e-5:  # a vertex of b on an edge of a (normal = a's outward normal)
            e = max(range(len(Pa)), key=lambda q: _edges(*pcs[a])[1][q][0] * nx + _edges(*pcs[a])[1][q][1] * ny)
            cons.append((a, b, jb, b, a, e))
        elif math.hypot(Pa[ja][0] - px, Pa[ja][1] - py) <= 1e-5:  # a vertex of a on an edge of b (normal = -b's outward normal)
            e = max(range(len(Pb)), key=lambda q: -(_edges(*pcs[b])[1][q][0] * nx + _edges(*pcs[b])[1][q][1] * ny))
            cons.append((a, b, ja, a, b, e))
        else:
            if DEBUG: print("polish: contact point is no vertex", a, b, px, py)
            return None
    c = len(cons)
    def rows(z):
        P = [(d["k"], z[3 * i], z[3 * i + 1], z[3 * i + 2]) for i in range(n)]
        E = [_edges(*p) for p in P]
        gap, ct = [], []
        for a, b, j, ow, eb, e in cons:
            vx, vy = E[ow][0][j]
            if a == -1: g, nrm = vy, (0.0, 1.0)
            elif a == -2: g, nrm = vx, (1.0, 0.0)
            elif a == -3: g, nrm = Wd - vx, (-1.0, 0.0)
            elif a == V.ARC: r = math.hypot(vx, vy); g, nrm = R - r, (-vx / r, -vy / r)
            else:
                (sx, sy), (mx, my) = E[eb][0][e], E[eb][1][e]
                g = mx * (vx - sx) + my * (vy - sy)
                nrm = (mx, my) if eb == a else (-mx, -my)
            gap.append(g); ct.append([a, b, vx, vy, *nrm])
        return P, gap, ct
    def F(x):
        P, gap, ct = rows(x[:3 * n])
        A, rhs = V.matrix(P, ct)
        return np.r_[gap, np.array(A) @ x[3 * n:] - rhs]
    f0 = V.solve_forces(pcs, cs)
    if f0 is None:  # least L1 residual forces as the start
        from scipy.optimize import linprog
        A, rhs = V.matrix(pcs, cs); A = np.array(A); q = len(rhs)
        res = linprog(np.r_[np.zeros(c), np.ones(2 * q)], A_eq=np.hstack([A, np.eye(q), -np.eye(q)]), b_eq=rhs, bounds=(0, None), method="highs")
        if res.status != 0: return None
        f0 = list(res.x[:c])
    x = np.r_[np.array([v for p in pcs for v in p[1:]]), f0]
    for _ in range(iters):
        r = F(x)
        if np.abs(r).max() < 1e-13: break
        J = np.empty((len(r), len(x)))
        for q in range(len(x)):
            h = 1e-7 * max(1.0, abs(x[q])); xq = x.copy(); xq[q] += h; J[:, q] = (F(xq) - r) / h
        x = x - np.linalg.lstsq(J, r, rcond=None)[0]
    if DEBUG: print("polish:", len(cons), "contacts, residual", np.abs(F(x)).max(), "min force", x[3 * n:].min(), "moved", np.abs(x[:3 * n] - [v for p in pcs for v in p[1:]]).max())
    if np.abs(F(x)).max() > 1e-11 or np.abs(x[:3 * n] - [v for p in pcs for v in p[1:]]).max() > 1e-3: return None
    e = dict(d, pieces=[[d["k"], *x[3 * i:3 * i + 3]] for i in range(n)])
    e["lines"] = separating_lines(e["pieces"])
    try: V.check_geometry(e, contain=False)
    except AssertionError as err:
        if DEBUG: print("polish: geometry", err)
        return None
    return e


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (FileNotFoundError, KeyError, ValueError): return math.inf


KINDS = {"box": (Pile, OUT), "cup": (Cup, CUP), "bowl": (Bowl, BOWL)}


def run(k, n, minutes, rngseed=None, path=None, quiet=False, cup=False, kind=None):
    rng = np.random.default_rng(rngseed)
    cls, out = KINDS[kind or ("cup" if cup else "box")]
    prob, path = cls(k, n), path or out / f"{k}-{n}.json"
    t0, best, bz, tries, ok = time.time(), math.inf, None, 0, 0
    end = t0 + minutes * 60
    while time.time() < end:
        tries += 1
        if bz is None or rng.random() < 0.3: z, S = prob.random(rng)
        else: z, S = prob.hop(bz, int(rng.integers(prob.m)), best, rng)  # basin hop: lift one piece and drop it again
        z, fit = prob.repair(z, S)
        for _ in range(30):  # a start that will not fit even under a high lid is dropped (mixed descend would grow it forever)
            if fit: break
            S *= 1.1; z, fit = prob.repair(z, S)
        if not fit: continue
        z, _ = prob.descend(z, S, minstep=prob.minstep, deadline=end)
        z, clean = prob.settle(z)
        if not clean: continue
        d = prob.record(z)
        if d["score"] >= best - 1e-10: continue
        if not prob.balanced(d):
            d = polish(d) if prob.polished else None
            if d is None or not prob.balanced(d): continue
        ok += 1
        best, bz = d["score"], z
        if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: k={k} n={n} {best:.9f}", flush=True)
        if best < existing(path) - 1e-10: path.write_text(json.dumps(d, indent=1))
    if not quiet: print(f"done k={k} n={n} best {best:.9f} tries {tries} in {time.time() - t0:.0f}s", flush=True)
    return best


def tilt_of(d):
    """(tilt in degrees, height) of a pile, or None if it does not balance upright."""
    ts = V.tilt_score(d["pieces"], V.contacts(d["pieces"]))
    return None if ts is None else (math.floor(min(ts[0], 90.0) * 1e6) / 1e6, max(y for p in d["pieces"] for _, y in V.verts(*p)))


def better(a, b):
    """Tilt a beats tilt b: a larger angle, or the same angle (to 1e-6 degrees) and a lower pile."""
    return b is None or a[0] > b[0] + 1e-6 or (a[0] > b[0] - 1e-6 and a[1] < b[1] - 1e-9)


def run_tilt(k, n, minutes, rngseed=None, path=None, quiet=False):
    """Maximize the tilt score of a box pile. Every candidate is a settled pile (a valid contact network); the tilt LP is
    the objective. Starts: the data/gravity record, random, wall-to-wall rows; moves from the best: a basin hop, or a
    jitter of every position (sigma 0.03) and angle (sigma 0.05) packed under a lid just above the pile. A third of the
    settles turn gravity by up to 35 degrees either way, which drops pieces into notches that hold under a tilt."""
    rng = np.random.default_rng(rngseed)
    prob, path = Pile(k, n), path or TILT / f"{k}-{n}.json"
    m, r = prob.m, prob.rho[0]
    t0, best, bz, tries = time.time(), None, None, 0
    end = t0 + minutes * 60
    try: have = json.loads(path.read_text())["tilt_deg"]
    except (FileNotFoundError, KeyError, ValueError): have = -1.0
    seed = OUT / f"{k}-{n}.json"
    if seed.exists():
        p = json.loads(seed.read_text())["pieces"]
        z = np.zeros(3 * m + 2 * prob.q); z[:m], z[m:2 * m], z[2 * m:3 * m] = zip(*[q[1:] for q in p])
        bz = prob.lines(z)
    def keep(z, d):
        nonlocal best, bz, have
        sc = tilt_of(d)
        if sc is None or not better(sc, best): return
        best, bz = sc, z
        if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: k={k} n={n} tilt {sc[0]:.6f} height {sc[1]:.6f}", flush=True)
        if sc[0] > have + 1e-6 or not path.exists():
            d.update(problem=f"{m} regular {k}-gons of inradius 0.5 piled in an open box of width {V.W}, frictionless, tilt-proof",
                     tilt=True, score=sc[0], tilt_deg=sc[0], lines=separating_lines(d["pieces"]))
            path.write_text(json.dumps(d, indent=1)); have = sc[0]
    if bz is not None:
        d = prob.record(bz); d["seeded"] = "data/gravity"; keep(bz, d)
    while time.time() < end:
        tries += 1
        u, jitter = rng.random(), False
        if bz is None or u < 0.25: z, S = prob.random(rng)
        elif u < 0.4:  # wall-to-wall rows: c pieces per row spread over the full width, random turns
            c = int(rng.integers(2, 5))
            z = np.zeros(3 * m + 2 * prob.q)
            for i in range(m):
                row, col = divmod(i, c)
                z[i], z[m + i], z[2 * m + i] = (col + 0.5) * prob.W / c, r + row * 2 * r, rng.uniform(0, 2 * math.pi)
            z, S = prob.lines(z), (m // c + 1) * 2 * r + 2 * r
        elif u < 0.7: z, S = prob.hop(bz, int(rng.integers(m)), best[1], rng)
        else:
            z, jitter = bz.copy(), True
            z[:2 * m] += rng.normal(0, 0.03, 2 * m); z[2 * m:3 * m] += rng.normal(0, 0.05, m)
            z, S = prob.lines(z), best[1] + 0.5 * r
        z, fit = prob.repair(z, S)
        for _ in range(30):
            if fit: break
            S *= 1.1; z, fit = prob.repair(z, S)
        if not fit: continue
        if not jitter: z, _ = prob.descend(z, S, minstep=1e-4, deadline=end)
        prob.phi = rng.uniform(-0.6, 0.6) if rng.random() < 1 / 3 else 0.0
        z, clean = prob.settle(z)
        prob.phi = 0.0
        if not clean: continue
        d = prob.record(z)
        e = polish(d)
        keep(z, e if e is not None and tilt_of(e) is not None else d)
    if not quiet: print(f"done k={k} n={n} tilt {best and best[0]} tries {tries} in {time.time() - t0:.0f}s", flush=True)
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
    b = run(4, 1, 0.1, rngseed=0, path=tmp / "b4-1.json", quiet=True, kind="bowl")
    assert abs(b - math.sqrt(1.25)) < 1e-6, b  # one square flat, its top edge on the rim
    assert abs(V.finalize(tmp / "b4-1.json") - math.sqrt(1.25)) < 1e-6
    # polish: two squares side by side in a bowl, lower corners on the arc, nudged off by 1e-7: unbalanced, then balanced again
    sq, Rp = (lambda x, y: [4, x, y, math.pi / 4]), math.hypot(1, 1.01)
    d = {"k": 4, "n": 2, "pieces": [sq(-0.5 - 1e-7, -0.51), sq(0.5, -0.51 + 1e-7)], "lines": [[0, 1, 0.0, 0.0]], "score": Rp,
         "container": {"shape": "bowl", "R": Rp}}
    assert not Pile(4, 2).balanced(d) and Pile(4, 2).balanced(polish(d))
    b = run_tilt(4, 1, 0.1, rngseed=0, path=tmp / "t4-1.json", quiet=True)
    assert b[0] == 0, b  # a lone square slides at any tilt
    assert V.finalize(tmp / "t4-1.json") == 0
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
    ap.add_argument("--bowl", action="store_true", help="lower half disk of radius R, minimize R")
    ap.add_argument("--tilt", action="store_true", help="box piles, maximize the tilt either way")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    if a.bowl or a.tilt:
        (BOWL if a.bowl else TILT).mkdir(parents=True, exist_ok=True)
        if a.bowl: run(a.k, a.n, a.minutes, a.rng, kind="bowl")
        else: run_tilt(a.k, a.n, a.minutes, a.rng)
        sys.exit()
    (CUP if a.cup else OUT).mkdir(parents=True, exist_ok=True)
    if a.columns:
        for n in range(1, 13): columns(a.k, n, a.cup)
        sys.exit()
    if a.trim: trim(a.k, a.cup); sys.exit()
    run(a.k, a.n, a.minutes, a.rng, cup=a.cup)
