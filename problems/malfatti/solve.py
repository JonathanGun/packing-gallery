# Malfatti stars: m pieces of one shape (triangles, squares, pentagons or disks), each of any size, in the regular star
# {n/2} with tip radius 1, n = 5..8. Score = covered fraction, total piece area / star area; higher is better.
#   uv run -q --with numpy --with scipy python3 problems/malfatti/solve.py disk 5 1 20 --minutes 0.3
#   uv run -q --with numpy --with scipy python3 problems/malfatti/solve.py --selftest
# Star outline, notch lines and piece conventions are problems/star's: a piece is [x, y, theta, s], a regular polygon of
# side s or a disk of diameter s. Variables: per piece (x, y, theta, s); per pair a separating line (phi, c); per piece
# and notch a line through the notch's inner corner. Squared hinges with margin DELTA over lam, minus the covered area, minimised
# with L-BFGS-B while lam falls from 1e-3 to 1e-9; then the sizes are frozen and shrunk until every hinge holds.
# Counts run 1..hi in turn. Each count m first takes the greedy step (the largest piece that fits beside the greedy m - 1
# packing, the rest frozen; data/malfatti/greedy/), then optimises from the greedy packing, from the best m - 1 packing
# plus a greedy piece, from random starts and from basin hops. The best is kept in data/malfatti/<piece>-<n>-<m>.json.
# problems/malfatti/verify.py proves both and stores the fraction rounded down at 1e-9.
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("star_solve", HERE.parents[1] / "star" / "solve.py")
star = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(star)
DELTA, SIDES = star.DELTA, star.SIDES
OUT = HERE.parents[2] / "data" / "malfatti"
LAMS = [10.0 ** -e for e in range(3, 10)]


def star_area(n): return n * math.cos(2 * math.pi / n) / math.cos(math.pi / n) * math.sin(math.pi / n)  # R = 1


class Cover:
    """z = [x, y, theta, s (m each), pair lines phi, c (q each), notch angles (m n)]."""

    def __init__(self, piece, m, n):
        self.piece, self.m, self.box = piece, m, star.Star(n)
        self.n, self.R = n, 1.0
        self.r = self.R * self.box.k0
        off, pad, self.rho = star.piece_shape(piece)
        self.padu, self.a = pad, star.piece_area(piece)  # pad per unit size; area per unit size squared
        self.k = len(off)
        self.own, self.off, self.nv = np.repeat(np.arange(m), self.k), np.tile(off, (m, 1)), m * self.k
        self.pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
        self.q = len(self.pairs)
        P, V, S = [], [], []
        for p, (i, j) in enumerate(self.pairs):
            for v in range(i * self.k, (i + 1) * self.k): P.append(p); V.append(v); S.append(1.0)
            for v in range(j * self.k, (j + 1) * self.k): P.append(p); V.append(v); S.append(-1.0)
        self.P, self.V, self.S = np.array(P, int), np.array(V, int), np.array(S)
        self.base = 4 * m + 2 * self.q
        self.nz = self.base + m * n
        self.Vc, self.D1, self.D2 = self.box.geometry(self.R, self.r)

    def verts(self, z):
        m = self.m
        t, s = z[2 * m:3 * m][self.own], z[3 * m:4 * m][self.own]
        c, sn = np.cos(t), np.sin(t)
        ex = c * self.off[:, 0] - sn * self.off[:, 1]  # rotated unit offsets
        ey = sn * self.off[:, 0] + c * self.off[:, 1]
        return z[:m][self.own] + s * ex, z[m:2 * m][self.own] + s * ey, ex, ey, s

    def hinges(self, z):
        """Hinge arguments: pairs, tip circle, notch vertices, notch rays."""
        m, q, n = self.m, self.q, self.n
        wx, wy, ex, ey, s = self.verts(z)
        pad = self.padu * s
        phi, cc = z[4 * m:4 * m + q], z[4 * m + q:self.base]
        ux, uy = np.cos(phi), np.sin(phi)
        hp = self.S * (ux[self.P] * wx[self.V] + uy[self.P] * wy[self.V] - cc[self.P]) + pad[self.V] + DELTA
        rr = np.sqrt(wx * wx + wy * wy) + 1e-300
        hc = rr + pad - self.R + DELTA
        th = z[self.base:].reshape(m, n)
        Ux, Uy = np.repeat(np.cos(th), self.k, axis=0), np.repeat(np.sin(th), self.k, axis=0)
        dx, dy = wx[:, None] - self.Vc[:, 0], wy[:, None] - self.Vc[:, 1]
        hv = Ux * dx + Uy * dy + pad[:, None] + DELTA
        hr = [-(np.cos(th) * D[:, 0] + np.sin(th) * D[:, 1]) + DELTA for D in (self.D1, self.D2)]
        return (wx, wy, ex, ey, s, ux, uy, rr, th, Ux, Uy, dx, dy), hp, hc, hv, hr

    def viol(self, z):
        _, hp, hc, hv, hr = self.hinges(z)
        return max(hp.max(initial=-1), hc.max(), hv.max(), hr[0].max(), hr[1].max())

    def fg(self, z, lam):
        m, q, n, P, V = self.m, self.q, self.n, self.P, self.V
        (wx, wy, ex, ey, s, ux, uy, rr, th, Ux, Uy, dx, dy), hp, hc, hv, hr = self.hinges(z)
        hp, hc, hv = np.maximum(hp, 0), np.maximum(hc, 0), np.maximum(hv, 0)
        f = hp @ hp + hc @ hc + (hv * hv).sum()
        coef = 2 * hp * self.S
        gwx = np.bincount(V, coef * ux[P], self.nv) + 2 * hc * wx / rr + 2 * (hv * Ux).sum(1)
        gwy = np.bincount(V, coef * uy[P], self.nv) + 2 * hc * wy / rr + 2 * (hv * Uy).sum(1)
        gpad = np.bincount(V, 2 * hp, self.nv) + 2 * hc + 2 * hv.sum(1)  # d f / d pad, per vertex
        gphi = np.bincount(P, coef * (-uy[P] * wx[V] + ux[P] * wy[V]), q)
        gc = -np.bincount(P, coef, q)
        gth = (2 * hv * (-Uy * dx + Ux * dy)).reshape(m, self.k, n).sum(1)
        for h, D in zip(hr, (self.D1, self.D2)):
            h = np.maximum(h, 0); f += (h * h).sum()
            gth += 2 * h * -(-np.sin(th) * D[:, 0] + np.cos(th) * D[:, 1])
        own = self.own
        grad = np.concatenate([np.bincount(own, gwx, m), np.bincount(own, gwy, m), np.bincount(own, (-gwx * ey + gwy * ex) * s, m),
                               np.bincount(own, gwx * ex + gwy * ey + self.padu * gpad, m), gphi, gc, gth.ravel()])
        if lam == 0: return f * 1e10, grad * 1e10  # repair only: scaled so L-BFGS-B's relative tests see O(1) numbers near the margin
        sz = z[3 * m:4 * m]  # penalty weight 1 / lam against the covered area: the objective stays O(1)
        grad /= lam; grad[3 * m:4 * m] -= 2 * self.a * sz
        return f / lam - self.a * (sz @ sz), grad

    def bounds(self, z, fixed=0, sizes=False):
        """Pieces below `fixed` stay put; with sizes, every size stays."""
        m = self.m
        b = [(None, None)] * (3 * m) + [(1e-4, 2.0)] * m + [(None, None)] * (self.nz - 4 * m)
        for i in range(m):
            for o in (0, m, 2 * m, 3 * m):
                if i < fixed or (sizes and o == 3 * m): b[o + i] = (z[o + i], z[o + i])
        return b

    def run_lams(self, z, lams=LAMS, fixed=0):
        for lam in lams:
            z = minimize(self.fg, z, args=(lam,), jac=True, method="L-BFGS-B", bounds=self.bounds(z, fixed),
                         options={"maxiter": 3000, "maxfun": 6000, "ftol": 1e-15, "gtol": 1e-12}).x
        return self.polish(z, fixed)

    def polish(self, z, fixed=0):
        """Freeze the sizes, repair, and shrink the free ones until every hinge holds with DELTA / 2 to spare."""
        m, eps = self.m, 1e-9
        for _ in range(40):
            z = minimize(self.fg, z, args=(0.0,), jac=True, method="L-BFGS-B", bounds=self.bounds(z, fixed, True),
                         options={"maxiter": 3000, "maxfun": 6000, "ftol": 1e-15, "gtol": 1e-12}).x
            if self.viol(z) <= DELTA / 2: return z
            z = z.copy(); z[3 * m + fixed:4 * m] *= 1 - eps; eps *= 3
            if eps >= 1: return None  # shrunk to nothing: no packing from this start
        return None

    def frac(self, z): return self.a * float(z[3 * self.m:4 * self.m] @ z[3 * self.m:4 * self.m]) / star_area(self.n)

    def lines(self, z):
        m = self.m
        for p, (i, j) in enumerate(self.pairs):
            phi = math.atan2(z[m + j] - z[m + i], z[j] - z[i])
            z[4 * m + p] = phi
            z[4 * m + self.q + p] = math.cos(phi) * (z[i] + z[j]) / 2 + math.sin(phi) * (z[m + i] + z[m + j]) / 2
        return z

    def notches(self, z):
        """star.Star.reset's notch lines for the current poses (it reads pk.verts, pk.m, pk.k, pk.base)."""
        sh = type("P", (), {})()
        sh.m, sh.k, sh.base = self.m, self.k, 0
        wx, wy, _, _, _ = self.verts(z)
        sh.verts = lambda _z: (wx, wy, None, None)
        z = z.copy(); z[self.base:] = self.box.reset(sh, np.zeros(self.m * self.n), self.R)
        return z

    def point(self, rng):
        """A uniform point of the star: of its tip disk, outside every notch cone."""
        cr = lambda u, w: u[0] * w[1] - u[1] * w[0]
        while True:
            r, a = math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
            p = np.array([r * math.cos(a), r * math.sin(a)])
            if all(not (cr(d1, p - v) * cr(d1, d2) > 0 and cr(d2, p - v) * cr(d2, d1) > 0) for v, d1, d2 in zip(self.Vc, self.D1, self.D2)):
                return p

    def start(self, rng, prev=None, s0=0.02):
        """prev: [x, y, theta, s] of the first pieces (4 keep numbers, as in z); the others at random points, size s0."""
        m, keep = self.m, 0 if prev is None else len(prev) // 4
        z = np.zeros(self.nz)
        for i in range(m):
            if i < keep: z[i], z[m + i], z[2 * m + i], z[3 * m + i] = prev[i::keep][:4]
            else: (z[i], z[m + i]), z[2 * m + i], z[3 * m + i] = self.point(rng), rng.uniform(0, 2 * math.pi), s0
        return self.notches(self.lines(z))


def save(cov, z, path, method):
    m = cov.m
    out = {"problem": f"{m} {cov.piece}{'s' if m > 1 else ''} of any sizes covering the most of the regular star {{{cov.n}/2}}",
           "piece": cov.piece, "count": m, "method": method,
           "pieces": [[float(z[i]), float(z[m + i]), float(z[2 * m + i] % (2 * math.pi)) if cov.k > 1 else 0.0, float(z[3 * m + i])] for i in range(m)],
           "container": {"shape": "star", "n": cov.n, "R": 1.0, "r": cov.r},
           "lines": [[i, j, float(z[4 * m + p]), float(z[4 * m + cov.q + p])] for p, (i, j) in enumerate(cov.pairs)],
           "notches": [[i, j, float(z[cov.base + i * cov.n + j])] for i in range(m) for j in range(cov.n)],
           "score": cov.frac(z), "verified": False}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


def extend(cov, rng, prev, tries):
    """prev (z of m - 1 pieces, or None) plus the largest new piece that fits, prev frozen: the best of `tries` spots."""
    best, bz = -1, None
    for _ in range(tries):
        z = cov.start(rng, None if prev is None else prev[:4 * (cov.m - 1)], s0=1e-3)
        z = cov.run_lams(z, fixed=cov.m - 1)
        if z is not None and cov.frac(z) > best: best, bz = cov.frac(z), z
    return bz


def chain(piece, n, lo, hi, minutes, out, rngseed=None, gtries=12, quiet=False):
    rng = np.random.default_rng(rngseed)
    g = b = None; stuck = False  # stuck: nothing fits beside the greedy packing (it fills the star), so greedy ends
    for m in range(lo, hi + 1):
        t0 = time.time(); cov = Cover(piece, m, n)
        if m > 1 and b is None:  # resuming: start from the stored m - 1 packings
            gp = out / "greedy" / f"{piece}-{n}-{m - 1}.json"
            g, b = load(cov, gp) if gp.exists() else None, load(cov, out / f"{piece}-{n}-{m - 1}.json")
            stuck = g is None
        cands = []
        if not stuck:
            g = extend(cov, rng, g, gtries)
            if g is None: stuck = True
            else: save(cov, g, out / "greedy" / f"{piece}-{n}-{m}.json", "greedy"); cands.append((cov.frac(g), g, "greedy"))
        gf = f"{cands[0][0]:.6f}" if cands else "none"
        bb = extend(cov, rng, b, gtries) if m > 1 else None
        if bb is not None: cands.append((cov.frac(bb), bb, "m - 1 plus a piece"))
        prev = out / f"{piece}-{n}-{m}.json"
        if prev.exists():  # the stored record competes too (and seeds the hops), so a rerun never makes it worse
            z0 = np.zeros(cov.nz); z0[:4 * m] = load(cov, prev)
            cands.append((cov.frac(z0), cov.notches(cov.lines(z0)), "previous"))
        deadline = time.time() + minutes * 60
        starts = [z for _, z, _ in cands]
        while time.time() < deadline or starts or not cands:
            if starts: z = cov.run_lams(starts.pop(), LAMS[1:])
            elif not cands or rng.random() < 0.4: z = cov.run_lams(cov.start(rng))
            else:  # hop: a random piece, biased to the small ones, moved and made tiny
                z = max(cands, key=lambda c: c[0])[1].copy()
                i = int(rng.choice(m, p=(w := 1 / (z[3 * m:4 * m] + 1e-3)) / w.sum()))
                (z[i], z[m + i]), z[3 * m + i] = cov.point(rng), 1e-3
                z = cov.run_lams(cov.notches(cov.lines(z)), LAMS[1:])
            if z is not None: cands.append((cov.frac(z), z, "optimiser"))
        f, b, how = max(cands, key=lambda c: c[0])
        if how == "previous": b = load(cov, prev)  # nothing better: the file stays as it is (its lines are the proven ones)
        else: save(cov, b, out / f"{piece}-{n}-{m}.json", how)
        if not quiet: print(f"{piece}-{n}-{m}: best {f:.6f} ({how}) greedy {gf} tries {len(cands)} in {time.time() - t0:.0f}s", flush=True)


def monotone(piece, n, out, rngseed=0, quiet=False):
    """Where best(m) < best(m - 1): best(m - 1) plus the largest piece that fits in a gap, as it stands or with every piece
    shrunk about its centre by d to open gaps, then all of it polished; kept where it beats best(m). Runs m = 2..20 in turn,
    so a replaced m carries forward."""
    rng, changed = np.random.default_rng(rngseed), []
    for m in range(2, 21):
        cov, pp, pm = Cover(piece, m, n), out / f"{piece}-{n}-{m - 1}.json", out / f"{piece}-{n}-{m}.json"
        fp, fm = json.loads(pp.read_text())["score"], json.loads(pm.read_text())["score"]
        if fm >= fp: continue
        prev, cands = load(cov, pp), []
        for d in (0, 1e-3, 1e-2):
            q = prev.copy(); q[3 * (m - 1):] *= 1 - d
            z = extend(cov, rng, q, 6)
            if z is None: continue
            cands.append(z)
            z = cov.run_lams(z.copy(), LAMS[2:])
            if z is not None: cands.append(z)
        if not cands: continue
        z = max(cands, key=cov.frac)
        if cov.frac(z) > fm:
            save(cov, z, pm, "m - 1 plus a piece"); changed.append(m)
            if not quiet: print(f"{piece}-{n}-{m}: {fm:.6f} -> {cov.frac(z):.6f} (m - 1: {fp:.6f})", flush=True)
    return changed


def hexagram(out):
    """Triangles in {6/2}: the 4 greedy tiles (data/malfatti/greedy/triangle-6-4.json) with tiles cut into k^2 triangles of
    side 1/k of theirs, every count 4 + sum(k^2 - 1) up to 20; pieces shrunk by 1e-9 about their centres, then repaired.
    Kept where it beats the stored best."""
    import itertools
    g = json.loads((out / "greedy" / "triangle-6-4.json").read_text())["pieces"]
    done = {}
    for ks in itertools.product((1, 2, 3, 4), repeat=4):
        m = sum(k * k for k in ks)
        if m > 20 or m in done: continue
        done[m] = ks
        P = []
        for (x, y, t, s), k in zip(g, ks):
            V = [np.array([x + s / math.sqrt(3) * math.cos(t + math.pi / 2 + 2 * math.pi * j / 3),
                           y + s / math.sqrt(3) * math.sin(t + math.pi / 2 + 2 * math.pi * j / 3)]) for j in range(3)]
            at = lambda i, j: V[0] + i * (V[1] - V[0]) / k + j * (V[2] - V[0]) / k
            for i in range(k):
                for j in range(k - i):
                    P.append([*(at(i, j) + at(i + 1, j) + at(i, j + 1)) / 3, t, s / k])  # upright
                    if i + j <= k - 2: P.append([*(at(i + 1, j) + at(i, j + 1) + at(i + 1, j + 1)) / 3, t + math.pi, s / k])
        cov = Cover("triangle", m, 6)
        z = np.zeros(cov.nz)
        for i, p in enumerate(P):
            for o in range(4): z[o * m + i] = p[o]
        z[3 * m:4 * m] *= 1 - 1e-9
        z = cov.polish(cov.notches(cov.lines(z)))
        path = out / f"triangle-6-{m}.json"
        if z is not None and cov.frac(z) > json.loads(path.read_text())["score"]:
            save(cov, z, path, f"greedy tiles cut into {'/'.join(str(k * k) for k in ks)}")
            print(f"triangle-6-{m}: {cov.frac(z):.9f} ({ks})", flush=True)


def load(cov, path):
    d = json.loads(path.read_text())
    return np.array([p[o] for o in range(4) for p in d["pieces"]])


def selftest():
    import tempfile
    rng = np.random.default_rng(1)
    for piece in ("square", "disk"):
        cov = Cover(piece, 3, 6)
        z = cov.start(rng, s0=0.6); z[3 * 3:4 * 3] += rng.uniform(0, 0.3, 3)
        f, g = cov.fg(z, 1e-3); e = 1e-6
        num = np.array([(cov.fg(z + e * np.eye(len(z))[i], 1e-3)[0] - cov.fg(z - e * np.eye(len(z))[i], 1e-3)[0]) / (2 * e) for i in range(len(z))])
        assert np.allclose(num, g, rtol=1e-3, atol=1e-5 * max(1, abs(g).max())), (piece, abs(num - g).max())
    # one disk in a hexagram: the widest sits in the centre and touches the six inner corners, diameter 2 r = 2 k0
    tmp = Path(tempfile.mkdtemp())
    chain("disk", 6, 1, 2, 0.05, tmp, 0, gtries=4, quiet=True)
    d = json.loads((tmp / "greedy" / "disk-6-1.json").read_text())
    assert abs(d["pieces"][0][3] - 2 * star.Star(6).k0) < 1e-5, d["pieces"][0]
    assert json.loads((tmp / "disk-6-2.json").read_text())["score"] >= json.loads((tmp / "greedy" / "disk-6-2.json").read_text())["score"]
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("piece", nargs="?", choices=list(SIDES))
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("lo", nargs="?", type=int)
    ap.add_argument("hi", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=0.3, help="per count, after the seeded starts")
    ap.add_argument("--rng", type=int)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--monotone", action="store_true", help="piece n: repair best(m) < best(m - 1) from the m - 1 packing")
    ap.add_argument("--hexagram", action="store_true", help="triangles in {6/2}: the greedy tiles cut into smaller triangles")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    if a.hexagram: hexagram(a.out); sys.exit()
    if a.monotone: monotone(a.piece, a.n, a.out); sys.exit()
    chain(a.piece, a.n, a.lo, a.hi, a.minutes, a.out, a.rng)
