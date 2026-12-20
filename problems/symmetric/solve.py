# Symmetric packings: n regular N-gons of side 1 in the smallest circle, forced to have a mirror line ("m", the y-axis),
# k-fold rotation about the centre ("c2".."c6"), or both: k-fold rotation and k mirror lines, one of them the y-axis
# (dihedral, "d2".."d6"). Score: the circle's diameter.
#   uv run -q --with numpy --with scipy python3 problems/symmetric/solve.py c3 4 9 --seconds 60
#   uv run -q --with numpy --with scipy --with mpmath python3 problems/symmetric/solve.py --selftest
# z holds one piece per orbit (and the y of each piece on the mirror line); full(z) makes every copy, so the packing is
# symmetric by construction and the hinges of problems/mixed/solve.py act on the whole packing. A copy is a linear map
# M of the free piece's centre and theta -> s theta + t, so the gradient comes back through M^T and s.
# k-fold: n = k p, or k p + 1 with a centre piece, which must be k-fold itself (k divides N). Mirror: n = 2 p + a, with
# a pieces on the line, each turned to theta = 0 or pi / N so the mirror maps it to itself. Dihedral: n = 2 k p + k a + c:
# p orbits of 2k, a orbits of k on mirror lines (a signed distance along the line at alpha, turned to alpha - pi/2 or
# that + pi/N; for even k the lines fall in two classes, alpha = pi/2 or pi/2 + pi/k), c = 1 a centre piece (k divides N).
# A piece at angle theta has a vertex at theta + pi/2 (mixed's convention), so the mirror in the line at alpha maps
# theta to 2 alpha - pi - theta.
# Writes data/symmetric/<sym>-<N>-<n>.json (expanded, mixed format) when it beats the file; verify.py proves it.
import argparse, importlib.util, json, math, sys, time
from datetime import date
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("mixed_solve", HERE.parents[1] / "mixed" / "solve.py")
mixed = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mixed)
DATA = HERE.parents[2] / "data"
OUT = DATA / "symmetric"
SYMS = ("m", "c2", "c3", "c4", "c5", "c6", "d2", "d3", "d4", "d5", "d6")


def layout(sym, N, n, axis=0):
    """(orbits, centre piece, pieces on the mirror line), or None when no packing of n has this symmetry."""
    if sym == "m":
        return None if axis > n or (n - axis) % 2 else ((n - axis) // 2, False, axis)
    k = int(sym[1:])
    if sym[0] == "d":
        c = n % k
        if c > 1 or (c and N % k) or k * axis > n - c or (n - c - k * axis) % (2 * k): return None
        return ((n - c - k * axis) // (2 * k), bool(c), axis)
    if n % k == 0: return (n // k, False, 0)
    if n % k == 1 and N % k == 0: return ((n - 1) // k, True, 0)
    return None


def maps_for(sym):
    """(M, s, t) per copy: centre -> M centre, theta -> s theta + t."""
    if sym == "m": return [(np.eye(2), 1.0, 0.0), (np.diag([-1.0, 1.0]), -1.0, 0.0)]
    k = int(sym[1:])
    maps = [(np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]), 1.0, a) for a in 2 * math.pi * np.arange(k) / k]
    if sym[0] == "d":  # the mirrors in the lines at pi/2 + pi j / k
        maps += [(np.array([[math.cos(2 * a), math.sin(2 * a)], [math.sin(2 * a), -math.cos(2 * a)]]), -1.0, 2 * a - math.pi)
                 for a in math.pi / 2 + math.pi * np.arange(k) / k]
    return maps


class Symmetric(mixed.Pruned):
    def __init__(self, sym, N, n, axis=0):
        lay = layout(sym, N, n, axis)
        assert lay, (sym, N, n, axis)
        self.sym, self.N, (self.p, self.centre, self.A) = sym, N, lay
        super().__init__([N] * n, "circle")
        self.k, self.maps, self.Na = 1 if sym == "m" else int(sym[1:]), maps_for(sym), np.full(self.A, N)
        self.axis_t = np.zeros(self.A)
        self.axis_a = np.full(self.A, math.pi / 2)  # the line each on-mirror orbit sits on (dihedral)
        self.centre_t = 0.0
        self.nf = 3 * self.p + self.A  # free pose variables

    def full(self, z):
        p, A, m = self.p, self.A, self.m
        rx, ry, rt, ay = z[:p], z[p:2 * p], z[2 * p:3 * p], z[3 * p:3 * p + A]
        X, Y, T = [], [], []
        for M, s, t in self.maps:
            X.append(M[0, 0] * rx + M[0, 1] * ry); Y.append(M[1, 0] * rx + M[1, 1] * ry); T.append(s * rt + t)
        if self.sym[0] == "d":
            for j in range(self.k):
                b = self.axis_a + 2 * math.pi * j / self.k
                X.append(ay * np.cos(b)); Y.append(ay * np.sin(b)); T.append(self.axis_t + 2 * math.pi * j / self.k)
        else: X.append(np.zeros(A)); Y.append(ay); T.append(self.axis_t)
        if self.centre: X.append([0.0]); Y.append([0.0]); T.append([self.centre_t])
        return np.concatenate([np.concatenate(X), np.concatenate(Y), np.concatenate(T), z[self.nf:]])

    def fg(self, z, S):
        p, A, m = self.p, self.A, self.m
        f, g = mixed.Prob.fg(self, self.full(z), S)
        gx, gy, gt = g[:m], g[m:2 * m], g[2 * m:3 * m]
        drx, dry, drt = np.zeros(p), np.zeros(p), np.zeros(p)
        for c, (M, s, _) in enumerate(self.maps):
            a, b, w = gx[c * p:(c + 1) * p], gy[c * p:(c + 1) * p], gt[c * p:(c + 1) * p]
            drx += M[0, 0] * a + M[1, 0] * b; dry += M[0, 1] * a + M[1, 1] * b; drt += s * w
        o = len(self.maps) * p
        if self.sym[0] == "d":
            da = np.zeros(A)
            for j in range(self.k):
                b = self.axis_a + 2 * math.pi * j / self.k
                da += gx[o + j * A:o + (j + 1) * A] * np.cos(b) + gy[o + j * A:o + (j + 1) * A] * np.sin(b)
        else: da = gy[o:o + A]
        return f, np.concatenate([drx, dry, drt, da, g[3 * m:]])

    def viol(self, z, S):
        zm = self.full(z)
        return mixed.Prob.viol(self, zm, S) if self.far_ok(zm[:self.m], zm[self.m:2 * self.m]) else 1.0

    def repair(self, z, S, iters=3000):
        zm = self.full(z)
        self.activate(zm[:self.m], zm[self.m:2 * self.m])
        return mixed.Prob.repair(self, z, S, iters)

    def lines(self, z, only=None):
        zm = mixed.Prob.lines(self, self.full(z))
        z = z.copy(); z[self.nf:] = zm[3 * self.m:]
        return z

    def descend(self, z, S, step=0.03, minstep=2e-8, deadline=math.inf):
        z, ok = self.repair(z, S)
        while not ok:
            S *= 1.05; z = self.lines(z); z, ok = self.repair(z, S)
        while step > minstep and time.time() < deadline:
            z2, ok = self.repair(z, S * (1 - step))
            if ok: z, S, step = z2, S * (1 - step), min(step * 1.5, 0.05)
            else: step /= 2
        return z, S

    def random(self, rng):
        p, A = self.p, self.A
        S = 0.75 * (1.4 * math.sqrt(sum(mixed.area(n, self.unit) for n in self.ns)) + 2 * self.rho.max()) + 2 * self.rho.max()
        z = np.zeros(self.nf + 2 * self.q)
        z[:2 * p] = rng.uniform(-S / 2, S / 2, 2 * p)
        z[2 * p:3 * p] = rng.uniform(0, 2 * math.pi, p)
        z[3 * p:3 * p + A] = rng.uniform(-S / 2, S / 2, A)
        if self.sym[0] == "d":
            self.axis_a = math.pi / 2 + rng.choice([0.0, math.pi / self.k] if self.k % 2 == 0 else [0.0], A)
            self.axis_t = self.axis_a - math.pi / 2 + rng.integers(2, size=A) * math.pi / self.Na
            if self.centre: self.centre_t = float(rng.choice([0.0, math.pi / self.N]))
        else: self.axis_t = rng.integers(2, size=A) * math.pi / self.Na
        return self.lines(z), S


KINDS = (3, 4, 5, 6)


class MixedDihedral(Symmetric):
    """c k each of triangles to hexagons, circumradius 1, with k mirror lines: per kind, 2 p + a = c (p orbits of 2k,
    a orbits of k on the mirror lines). axes = a per kind."""
    def __init__(self, k, c, axes):
        free = [N for N, a in zip(KINDS, axes) for _ in range((c - a) // 2)]
        ax = [N for N, a in zip(KINDS, axes) for _ in range(a)]
        self.sym, self.N, self.k, self.c, self.p, self.centre, self.A = f"d{k}", None, k, c, len(free), False, len(ax)
        self.maps = maps_for(self.sym)
        mixed.Pruned.__init__(self, free * 2 * k + ax * k, "circle", "r1")
        self.Na = np.array(ax, dtype=float)
        self.axis_t, self.axis_a, self.centre_t = np.zeros(self.A), np.full(self.A, math.pi / 2), 0.0
        self.nf = 3 * self.p + self.A


def mixed_axes(c):
    """Every choice of on-mirror orbits per kind: a = c mod 2, + 2, ... up to c."""
    import itertools
    return list(itertools.product(range(c % 2, c + 1, 2), repeat=len(KINDS)))


def run_mixed(k, c, seconds, rngseed=None, path=None, quiet=False):
    """Best diameter for c k of each kind with k mirrors: fresh starts draw the on-mirror split at random, hops keep it.
    Attempts stop at 0.3% steps (a coarse descent lands within ~0.3% of the fine one in a tenth of the time at n 48-120);
    the last quarter of the time polishes the best one only."""
    path = path or OUT / f"d{k}-mixed-{c}.json"
    rng, probs, best, bz, own, t0, tries = np.random.default_rng(rngseed), {}, math.inf, None, math.inf, time.time(), 0
    allax = mixed_axes(c)
    end = time.time() + seconds
    coarse_end = end - seconds / 4
    while time.time() < coarse_end or bz is None:
        tries += 1
        if bz is None or rng.random() < 0.3:
            ax = allax[int(rng.integers(len(allax)))]
            if ax not in probs: probs[ax] = MixedDihedral(k, c, ax)
            prob = probs[ax]
            z, S = prob.random(rng)
        else:
            prob = bprob
            z, (prob.axis_t, prob.axis_a) = bz.copy(), (bt[0].copy(), bt[1].copy())
            i = int(rng.integers(prob.p + prob.A))
            if i < prob.p: z[i], z[prob.p + i], z[2 * prob.p + i] = rng.normal(0, own / 2, 2).tolist() + [rng.uniform(0, 2 * math.pi)]
            else: z[3 * prob.p + i - prob.p] = rng.normal(0, own / 2)
            S = own * 1.03; z = prob.lines(z)
        z, S = prob.descend(z, S, minstep=3e-3, deadline=coarse_end)
        if S < own - 1e-10:
            own, bz, bt, bprob = S, z, (prob.axis_t.copy(), prob.axis_a.copy()), prob
            if 2 * S < existing(path) - 1e-10: save(prob, z, S, path)
            if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: d{k} mixed c={c} {2 * S:.9f}", flush=True)
    bprob.axis_t, bprob.axis_a = bt
    z, S = bprob.descend(bz, own, step=2e-3, deadline=end)
    if S < own:
        own = S
        if 2 * S < existing(path) - 1e-10: save(bprob, z, S, path)
    if not quiet: print(f"done d{k} mixed c={c} best {2 * own:.9f}", flush=True)
    return 2 * own


def free_record(N, n):
    try: return json.loads((DATA / "classic" / f"{N}-0-{n}.json").read_text())["container"]["size"]  # "score" is truncated for literature records
    except (OSError, ValueError, KeyError): return None


def save(prob, z, S, path):
    m = prob.m
    zm = prob.far_lines(prob.full(z))
    out = {"problem": f"{prob.sym} symmetric, {m} regular {prob.N}-gons in a circle", "sym": prob.sym, "N": prob.N, "n": m,
           "pieces": [[prob.ns[i], zm[i], zm[m + i], zm[2 * m + i] % (2 * math.pi)] for i in range(m)],
           "lines": [[i, j, zm[3 * m + k], zm[3 * m + prob.q + k]] for k, (i, j) in enumerate(prob.pairs)],
           "container": {"shape": "circle", "size": S}, "score": 2 * S, "free": free_record(prob.N, m),
           "holder": "Jonathan Gunawan", "date": date.today().isoformat(), "verified": False}
    if prob.N is None:  # mixed: c k of each kind, circumradius 1
        out.update(problem=f"{prob.k} mirror lines, {prob.c * prob.k} each of triangles to hexagons, circumradius 1 in a circle",
                   unit="r1", c=prob.c, free=None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (OSError, ValueError, KeyError): return math.inf


def run(sym, N, n, seconds, rngseed=None, path=None, quiet=False):
    """Best diameter found (None when n cannot have this symmetry); mirror runs split the time over 0-1 and 2-3 pieces on the line."""
    path = path or OUT / f"{sym}-{N}-{n}.json"
    if sym[0] == "d": k = int(sym[1:]); a0 = (n - n % k) // k % 2; cand = (a0, a0 + 2)
    else: cand = (n % 2, n % 2 + 2) if sym == "m" else (0,)
    axes = [a for a in cand if layout(sym, N, n, a)]
    if not axes: return None
    rng = np.random.default_rng(rngseed)
    best = math.inf
    for axis in axes:
        prob = Symmetric(sym, N, n, axis)
        t0, bz, bt, tries, end = time.time(), None, None, 0, time.time() + seconds / len(axes)
        own = math.inf
        while time.time() < end:
            tries += 1
            if bz is None or rng.random() < 0.3: z, S = prob.random(rng)
            else:  # basin hop: re-place one free piece
                z, (prob.axis_t, prob.axis_a, prob.centre_t) = bz.copy(), (bt[0].copy(), bt[1].copy(), bt[2])
                i = int(rng.integers(prob.p + prob.A))
                if i < prob.p: z[i], z[prob.p + i], z[2 * prob.p + i] = rng.normal(0, own / 2, 2).tolist() + [rng.uniform(0, 2 * math.pi)]
                else: z[3 * prob.p + i - prob.p] = rng.normal(0, own / 2)
                S = own * 1.03; z = prob.lines(z)
            if prob.nf == 0: S = prob.rho[0] + mixed.DELTA  # the centre piece alone, with the hinge margin
            else: z, S = prob.descend(z, S, deadline=end)
            if S < own - 1e-10:
                own, bz, bt = S, z, (prob.axis_t.copy(), prob.axis_a.copy(), prob.centre_t)
                if 2 * S < best - 1e-10:
                    best = 2 * S
                    if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: {sym} N={N} n={n} axis={axis} {best:.9f}", flush=True)
                    if best < existing(path) - 1e-10: save(prob, z, S, path)
            if prob.nf == 0: break
    if not quiet: print(f"done {sym} N={N} n={n} best {best:.9f}", flush=True)
    return best


def selftest():
    import tempfile
    sys.path.insert(0, str(HERE.parent))
    from verify import check
    tmp = Path(tempfile.mkdtemp())
    for sym, N, n, ax in (("m", 5, 5, 1), ("c3", 3, 7, 0)):
        prob = Symmetric(sym, N, n, ax); rng = np.random.default_rng(1)
        z, S = prob.random(rng); S *= 0.5
        prob.activate(*np.split(prob.full(z)[:2 * prob.m], 2))
        f, g = prob.fg(z, S); e = 1e-7
        num = np.array([(prob.fg(z + e * np.eye(len(z))[i], S)[0] - prob.fg(z - e * np.eye(len(z))[i], S)[0]) / (2 * e) for i in range(len(z))])
        assert np.allclose(num, g, rtol=1e-4, atol=1e-5 * max(1, abs(g).max())), (sym, abs(num - g).max())
    b = run("c4", 4, 4, 20, rngseed=0, path=tmp / "c4.json", quiet=True)
    assert b <= 2 * math.sqrt(2) + 1e-6, b
    check(json.loads((tmp / "c4.json").read_text()))
    run("c5", 5, 1, 1, path=tmp / "p.json", quiet=True)  # the centre piece alone: its circle needs the margin too (12-16)
    check(json.loads((tmp / "p.json").read_text()))
    assert run("c3", 4, 5, 1, path=tmp / "x.json", quiet=True) is None and not (tmp / "x.json").exists()
    b2 = run("m", 3, 3, 10, rngseed=0, path=tmp / "m.json", quiet=True)
    check(json.loads((tmp / "m.json").read_text()))
    print("selftest ok", b, b2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sym", nargs="?", choices=SYMS)
    ap.add_argument("N", nargs="?", type=int)
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rng", type=int)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mixed", nargs=2, type=int, metavar=("K", "C"), help="c k each of triangles to hexagons with k mirrors")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    if a.mixed: run_mixed(*a.mixed, a.seconds, a.rng); sys.exit()
    run(a.sym, a.N, a.n, a.seconds, a.rng)
