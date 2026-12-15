# P equal pieces (unit-side triangles, squares, pentagons, or disks of diameter 1) in the smallest regular star {n/2}.
# The star has 2n corners: tips at radius R and inner corners at radius r, alternating every pi/n, a tip straight up.
#   fixed: r/R = cos(2 pi/n)/cos(pi/n) (the regular star polygon); score R.
#   free:  0 < r <= R cos(pi/n) (the top end is the plain n-gon); score the area n R r sin(pi/n).
#   uv run -q --with numpy --with scipy python3 problems/star/solve.py square 5 1 20 --minutes 0.3 [--free]
#   uv run -q --with numpy --with scipy python3 problems/star/solve.py --selftest
# Variables: per piece (x, y, theta); per pair a separating line (phi, c); per piece and notch an angle phi of a line
# through the notch's inner corner v that keeps the piece on one side and the notch on the other. The notch is the convex
# cone at v through the two tips beside it; the line holds it off when u.(T - v) >= 0 for both tips T. With every piece
# also inside the tip circle that is exactly containment in the star. Free stars add kappa = r/R as a bounded variable.
# Penalty = squared hinges with margin DELTA; L-BFGS-B repairs at a fixed size, then shrink-and-repair plus basin hopping;
# tries shrink coarsely and only the best is polished.
# A disk is one point padded by 0.5. Each count P starts once from the best P - 1 packing plus a random piece;
# --from-fixed starts each free count once more from the fixed-shape packing, a free one at r/R = cos(2 pi/n)/cos(pi/n).
# Writes data/star[-free]/<piece>-<n>-<P>.json only when it beats what is there. problems/star/verify.py proves it.
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

DELTA = 1e-7
ROOT = Path(__file__).resolve().parents[2]
SIDES = {"triangle": 3, "square": 4, "pentagon": 5, "disk": 0}


def piece_shape(piece):
    """Vertex offsets at theta = 0, padding, circumradius. Same convention as build.py: angle theta + pi/2 + 2 pi k/n."""
    n = SIDES[piece]
    if n == 0: return np.zeros((1, 2)), 0.5, 0.5
    rho = 1 / (2 * math.sin(math.pi / n))
    a = math.pi / 2 + 2 * math.pi * np.arange(n) / n
    return np.c_[rho * np.cos(a), rho * np.sin(a)], 0.0, rho


def piece_area(piece):
    n = SIDES[piece]
    return math.pi / 4 if n == 0 else n / (4 * math.tan(math.pi / n))


class Pack:
    """z = [x, y, theta (m each), pair lines phi, c (q each), container variables (box.nvar)]."""

    def __init__(self, piece, m, box):
        self.piece, self.m, self.box = piece, m, box
        off, self.pad, self.rho = piece_shape(piece)
        self.k = len(off)
        self.own, self.off, self.nv = np.repeat(np.arange(m), self.k), np.tile(off, (m, 1)), m * self.k
        self.pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
        self.q = len(self.pairs)
        P, V, S = [], [], []
        for p, (i, j) in enumerate(self.pairs):
            for v in range(i * self.k, (i + 1) * self.k): P.append(p); V.append(v); S.append(1.0)
            for v in range(j * self.k, (j + 1) * self.k): P.append(p); V.append(v); S.append(-1.0)
        self.P, self.V, self.S = np.array(P, int), np.array(V, int), np.array(S)
        self.base = 3 * m + 2 * self.q
        self.nz = self.base + box.nvar(self)

    def verts(self, z):
        m = self.m
        t = z[2 * m:3 * m][self.own]
        c, s = np.cos(t), np.sin(t)
        dx = c * self.off[:, 0] - s * self.off[:, 1]
        dy = s * self.off[:, 0] + c * self.off[:, 1]
        return z[:m][self.own] + dx, z[m:2 * m][self.own] + dy, dx, dy

    def pair_args(self, z, wx, wy):
        m, q = self.m, self.q
        phi, cc = z[3 * m:3 * m + q], z[3 * m + q:self.base]
        ux, uy = np.cos(phi), np.sin(phi)
        return self.S * (ux[self.P] * wx[self.V] + uy[self.P] * wy[self.V] - cc[self.P]) + self.pad + DELTA, ux, uy

    def fg(self, z, S):
        m, q, P, V = self.m, self.q, self.P, self.V
        wx, wy, dx, dy = self.verts(z)
        g, ux, uy = self.pair_args(z, wx, wy)
        g = np.maximum(g, 0)
        f = g @ g
        coef = 2 * g * self.S
        gwx = np.bincount(V, coef * ux[P], self.nv).astype(float)
        gwy = np.bincount(V, coef * uy[P], self.nv).astype(float)
        gphi = np.bincount(P, coef * (-uy[P] * wx[V] + ux[P] * wy[V]), q)
        gc = -np.bincount(P, coef, q)
        fb, bx, by, ge = self.box.penalty(self, z, wx, wy, S)
        gwx, gwy = gwx + bx, gwy + by
        own = self.own
        grad = np.concatenate([np.bincount(own, gwx, m), np.bincount(own, gwy, m),
                               np.bincount(own, -gwx * dy + gwy * dx, m), gphi, gc, ge])
        return (f + fb) * 1e10, grad * 1e10  # scaled so L-BFGS-B's relative tests see O(1) numbers near the margin

    def viol(self, z, S):
        """Largest hinge argument; <= DELTA/2 means every constraint holds with clearance >= DELTA/2."""
        wx, wy, _, _ = self.verts(z)
        return max(self.pair_args(z, wx, wy)[0].max(initial=-1), self.box.viol(self, z, wx, wy, S))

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
        r = minimize(self.fg, z, args=(S,), jac=True, method="L-BFGS-B", bounds=[(None, None)] * self.base + self.box.bounds(self),
                     options={"maxiter": iters, "maxfun": 2 * iters, "ftol": 1e-15, "gtol": 1e-12})
        return r.x, self.viol(r.x, S) <= DELTA / 2

    def descend(self, z, S, step=0.03, minstep=2e-8, deadline=math.inf):
        z, ok = self.repair(z, S)
        while not ok:
            S *= 1.05; z = self.box.reset(self, z, S); z, ok = self.repair(z, S)
        while step > minstep and time.time() < deadline:
            z2, ok = self.repair(z, S * (1 - step))
            if ok: z, S, step = z2, S * (1 - step), min(step * 1.5, 0.05)
            else: step /= 2
        return z, S

    def random(self, rng, z=None, keep=0):
        """Random start; with z, pieces below `keep` stay where z has them."""
        m = self.m
        L = math.sqrt(1.6 * m * piece_area(self.piece) / math.pi)
        out = np.zeros(self.nz)
        a, r = rng.uniform(0, 2 * math.pi, m), L * np.sqrt(rng.uniform(0, 1, m))
        out[:m], out[m:2 * m], out[2 * m:3 * m] = r * np.cos(a), r * np.sin(a), rng.uniform(0, 2 * math.pi, m)
        if z is not None:
            for o in range(3): out[o * m:o * m + keep] = z[o * keep:(o + 1) * keep]
        S = self.box.start_size(self, L + self.rho, rng)
        if z is not None and self.box.free: self.box._kap = z[-1]  # a seed keeps its shape
        return self.box.reset(self, self.lines(out), S), S


def kappa_bounds(n): return 0.2, math.cos(math.pi / n) * (1 - 1e-6)


class Star:
    def __init__(self, n, free=False):
        self.n, self.free = n, free
        self.k0 = math.cos(2 * math.pi / n) / math.cos(math.pi / n)
        a = math.pi / 2 + 2 * math.pi * np.arange(n) / n
        self.t = np.c_[np.cos(a), np.sin(a)]                            # unit tips
        self.s = np.c_[np.cos(a + math.pi / n), np.sin(a + math.pi / n)]  # unit inner corners; notch j sits between tips j, j + 1

    def nvar(self, pk): return pk.m * self.n + (1 if self.free else 0)

    def bounds(self, pk): return [(None, None)] * (pk.m * self.n) + ([kappa_bounds(self.n)] if self.free else [])

    def kappa(self, pk, z): return z[-1] if self.free else self.k0

    def Rr(self, S, kappa):
        R = math.sqrt(S / (self.n * kappa * math.sin(math.pi / self.n))) if self.free else S
        return R, kappa * R

    def size(self, R, r): return self.n * R * r * math.sin(math.pi / self.n) if self.free else R

    def start_size(self, pk, L, rng):
        kap = rng.uniform(max(self.k0, 0.3), kappa_bounds(self.n)[1]) if self.free else self.k0
        self._kap = kap
        R = L / kap + pk.rho
        return self.size(R, kap * R)

    def reach(self, pk, z, S): return self.Rr(S, self.kappa(pk, z))[0] * 0.8  # radius for basin-hop moves

    def geometry(self, R, r):
        T, Vc = R * self.t, r * self.s
        return Vc, T - Vc, np.roll(T, -1, axis=0) - Vc  # apex, ray to tip j, ray to tip j + 1

    def terms(self, pk, wx, wy, phi, R, r, grad=True):
        """Hinge arguments (circle, notch-vertex, rays) and, with grad, f and its gradient in w and phi."""
        Vc, D1, D2 = self.geometry(R, r)
        m, k, n = pk.m, pk.k, self.n
        rr = np.sqrt(wx * wx + wy * wy) + 1e-300
        hc = rr + pk.pad - R + DELTA
        ux, uy = np.cos(phi), np.sin(phi)  # (m, n)
        Ux, Uy = np.repeat(ux, k, axis=0), np.repeat(uy, k, axis=0)  # (nv, n)
        ex, ey = wx[:, None] - Vc[:, 0], wy[:, None] - Vc[:, 1]
        hv = Ux * ex + Uy * ey + pk.pad + DELTA
        hr = [-(ux * D[:, 0] + uy * D[:, 1]) + DELTA for D in (D1, D2)]
        if not grad: return hc, hv, hr
        hc, hv = np.maximum(hc, 0), np.maximum(hv, 0)
        f = hc @ hc + (hv * hv).sum()
        gwx = 2 * hc * wx / rr + 2 * (hv * Ux).sum(1)
        gwy = 2 * hc * wy / rr + 2 * (hv * Uy).sum(1)
        gphi = (2 * hv * (-Uy * ex + Ux * ey)).reshape(m, k, n).sum(1)
        for h, D in zip(hr, (D1, D2)):
            h = np.maximum(h, 0); f += (h * h).sum()
            gphi += 2 * h * -(-uy * D[:, 0] + ux * D[:, 1])
        return f, gwx, gwy, gphi

    def penalty(self, pk, z, wx, wy, S):
        phi = z[pk.base:pk.base + pk.m * self.n].reshape(pk.m, self.n)
        kap = self.kappa(pk, z)
        f, gwx, gwy, gphi = self.terms(pk, wx, wy, phi, *self.Rr(S, kap))
        ge = [gphi.ravel()]
        if self.free:
            e = 1e-7
            ge.append([(self.terms(pk, wx, wy, phi, *self.Rr(S, kap + e))[0] - self.terms(pk, wx, wy, phi, *self.Rr(S, kap - e))[0]) / (2 * e)])
        return f, gwx, gwy, np.concatenate(ge)

    def viol(self, pk, z, wx, wy, S):
        phi = z[pk.base:pk.base + pk.m * self.n].reshape(pk.m, self.n)
        hc, hv, hr = self.terms(pk, wx, wy, phi, *self.Rr(S, self.kappa(pk, z)), grad=False)
        return max(hc.max(), hv.max(), hr[0].max(), hr[1].max())

    def reset(self, pk, z, S):
        """Notch lines: for each piece and notch the best of 9 angles across the cone's dual (all keep the rays)."""
        z = z.copy()
        if self.free and getattr(self, "_kap", None) is not None: z[-1], self._kap = self._kap, None
        R, r = self.Rr(S, self.kappa(pk, z))
        Vc, D1, D2 = self.geometry(R, r)
        axis = np.arctan2(self.s[:, 1], self.s[:, 0])
        half = math.pi / 2 - np.arctan2(np.abs(D1[:, 0] * self.s[:, 1] - D1[:, 1] * self.s[:, 0]), (D1 * self.s).sum(1))  # dual cone half-width
        cand = axis[None, :] + np.linspace(-1, 1, 9)[:, None] * half[None, :] * (1 - 1e-3)  # (9, n)
        wx, wy, _, _ = pk.verts(z)
        ex, ey = wx[:, None, None] - Vc[None, None, :, 0], wy[:, None, None] - Vc[None, None, :, 1]  # (nv, 1, n)
        g = np.cos(cand)[None] * ex + np.sin(cand)[None] * ey  # (nv, 9, n)
        g = g.reshape(pk.m, pk.k, 9, self.n).max(1)  # (m, 9, n)
        best = np.take_along_axis(np.broadcast_to(cand, (pk.m, 9, self.n)), g.argmin(1)[:, None, :], 1)[:, 0, :]
        z[pk.base:pk.base + pk.m * self.n] = best.ravel()
        return z

    def record(self, pk, z, S):
        R, r = self.Rr(S, self.kappa(pk, z))
        return {"shape": "star", "n": self.n, "free": self.free, "R": R, "r": r, "size": self.size(R, r)}, \
            [[i, j, float(z[pk.base + i * self.n + j])] for i in range(pk.m) for j in range(self.n)]


def save(pk, z, S, path, problem):
    m = pk.m
    box, notch = pk.box.record(pk, z, S)
    out = {"problem": problem, "piece": pk.piece, "count": m,
           "pieces": [[float(z[i]), float(z[m + i]), float(z[2 * m + i] % (2 * math.pi)) if pk.k > 1 else 0.0] for i in range(m)],
           "container": box, "lines": [[i, j, float(z[3 * m + p]), float(z[3 * m + pk.q + p])] for p, (i, j) in enumerate(pk.pairs)],
           "score": box["size"], "verified": False}
    if notch: out["notches"] = notch
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (OSError, ValueError, KeyError): return math.inf


def run(pk, minutes, path, problem, rng, start=None, quiet=False):
    """Random starts and basin hops for `minutes`; `start` = (z, keep) seeds the first try. Returns best (S, z)."""
    t0, best, bz, tries = time.time(), math.inf, None, 0
    m, deadline = pk.m, time.time() + minutes * 60
    while time.time() < deadline:
        tries += 1
        if tries == 1 and start is not None: z, S = pk.random(rng, *start)
        elif bz is None or rng.random() < 0.3: z, S = pk.random(rng)
        else:  # basin hop from the best: move one piece somewhere random
            z = bz.copy()
            i = int(rng.integers(m)); a, r = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(0, 1)) * pk.box.reach(pk, bz, best)
            z[i], z[m + i], z[2 * m + i] = r * math.cos(a), r * math.sin(a), rng.uniform(0, 2 * math.pi)
            S = best * 1.03
            z = pk.box.reset(pk, pk.lines(z, {i}), S)
        z, s = pk.descend(z, S, minstep=1e-4, deadline=deadline)  # coarse: tries are cheap, only the best gets polished
        if s < best - 1e-10: best, bz = s, z
    bz, best = pk.descend(bz, best)
    if best < existing(path) - 1e-10: save(pk, bz, best, path, problem)
    if not quiet: print(f"{path.stem}: {best:.9f} tries {tries} in {time.time() - t0:.0f}s", flush=True)
    return best, bz


def series(box, piece, lo, hi, minutes, out, problem, rngseed=None):
    """Counts lo..hi in turn; each starts once from the best packing one count lower."""
    rng = np.random.default_rng(rngseed)
    prev = None
    for P in range(lo, hi + 1):
        pk = Pack(piece, P, box)
        start = (prev, P - 1) if prev is not None else None
        _, prev = run(pk, minutes(P), out(P), problem(P), rng, start)


def from_fixed(box, piece, lo, hi, fixed, out, problem, shape):
    """Free shapes: a fixed-shape packing is a free one at `shape` (kappa or tau). Copy it over where it scores lower, then
    start each count once from it."""
    rng = np.random.default_rng(0)
    for P in range(lo, hi + 1):
        d = json.loads(fixed(P).read_text())
        C = dict(d["container"], free=True)
        C["size"] = box.size(C["R"], C["R"] * shape) if C["shape"] == "star" else box.size(C["s"], shape)
        if C["size"] < existing(out(P)) - 1e-10:
            if C["shape"] == "star": C["r"] = C["R"] * shape
            out(P).write_text(json.dumps(dict(d, container=C, score=C["size"], verified=False, problem=problem(P), copied="fixed shape"), indent=1))
        x, y, t = zip(*d["pieces"])
        run(Pack(piece, P, box), 0.01, out(P), problem(P), rng, (np.array(x + y + t + (shape,)), P), quiet=True)


def trim(folder):
    """Monotonicity: where P + 1 scores below P, drop the P + 1 packing's last piece; the container stays."""
    files = {}
    for f in folder.glob("*.json"):
        stem, P = f.stem.rsplit("-", 1); files.setdefault(stem, {})[int(P)] = f
    for stem, fs in files.items():
        for P in sorted(fs, reverse=True):
            if P + 1 not in fs: continue
            big, small = json.loads(fs[P + 1].read_text()), json.loads(fs[P].read_text())
            if big["score"] >= small["score"]: continue
            d = dict(big, count=P, pieces=big["pieces"][:P], lines=[l for l in big["lines"] if l[1] < P], verified=False,
                     problem=small["problem"], trimmed=f"from {P + 1}")
            if "notches" in d: d["notches"] = [l for l in big["notches"] if l[0] < P]
            fs[P].write_text(json.dumps(d, indent=1))
            print(f"{stem}-{P}: {small['score']:.6f} -> {big['score']:.6f} from {P + 1}")


def star_problem(piece, n, free):
    return lambda P: f"{P} unit {piece}{'s' if P > 1 else ''} in the {'least-area star with ' + str(n) + ' points' if free else 'smallest regular star {' + str(n) + '/2}'}"


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(1)
    for piece, free in (("square", False), ("disk", True), ("pentagon", True)):
        box = Star(6, free); pk = Pack(piece, 3, box)
        z, S = pk.random(rng); S *= 0.5
        f, g = pk.fg(z, S); e = 1e-6
        num = np.array([(pk.fg(z + e * np.eye(len(z))[i], S)[0] - pk.fg(z - e * np.eye(len(z))[i], S)[0]) / (2 * e) for i in range(len(z))])
        assert np.allclose(num, g, rtol=1e-3, atol=1e-5 * max(1, abs(g).max())), (piece, abs(num - g).max())
    # one disk in a hexagram: its widest disk sits in the centre and touches the six inner corners, so r = 0.5
    n = 6; want = 0.5 / Star(n).k0
    b, _ = run(Pack("disk", 1, Star(n)), 0.05, tmp / "d.json", "1 disk", rng, quiet=True)
    assert abs(b - want) < 1e-5, (b, want)
    b, _ = run(Pack("square", 2, Star(5)), 0.1, tmp / "s.json", "2 squares", rng, quiet=True)
    d = json.loads((tmp / "s.json").read_text())
    assert d["count"] == 2 and len(d["notches"]) == 10 and abs(d["score"] - b) < 1e-12
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("piece", nargs="?", choices=list(SIDES))
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("lo", nargs="?", type=int)
    ap.add_argument("hi", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=0.3, help="per count, plus 0.03 per piece")
    ap.add_argument("--free", action="store_true")
    ap.add_argument("--rng", type=int)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trim", action="store_true")
    ap.add_argument("--from-fixed", action="store_true", help="with --free: start each count once from data/star")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    folder = ROOT / "data" / ("star-free" if a.free else "star")
    if a.trim: trim(folder); sys.exit()
    if a.from_fixed:
        from_fixed(Star(a.n, True), a.piece, a.lo, a.hi, lambda P: ROOT / "data" / "star" / f"{a.piece}-{a.n}-{P}.json",
                   lambda P: folder / f"{a.piece}-{a.n}-{P}.json", star_problem(a.piece, a.n, True), Star(a.n).k0); sys.exit()
    series(Star(a.n, a.free), a.piece, a.lo, a.hi, lambda P: a.minutes + 0.03 * P, lambda P: folder / f"{a.piece}-{a.n}-{P}.json",
           star_problem(a.piece, a.n, a.free), a.rng)
