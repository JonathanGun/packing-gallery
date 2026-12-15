# Pack one regular polygon of each side count 3..k+2 into the smallest circle or square; every piece has side 1, or
# with --unit r1 circumradius 1. --set staircase packs k, k-1, ..., 1 of them, --set halving 2^(k-1), ..., 2, 1.
#   uv run -q --with numpy --with scipy python3 problems/mixed/solve.py circle 5 --minutes 6 [--seed data/mixed/x.json] [--unit r1]
#   uv run -q --with numpy --with scipy python3 problems/mixed/solve.py --selftest
# Variables: per piece (x, y, theta); per pair a separating line (phi, c): vertices of i have u.w <= c, of j u.w >= c.
# Penalty = squared hinges with margin DELTA; L-BFGS-B repairs at fixed size, then shrink-and-repair plus basin hopping.
# Writes data/mixed/one-each-<shape>-<k>.json (one-each-r1-, staircase-r1-, halving-r1-<shape>-<k>.json) only when it beats what is there. problems/mixed/verify.py proves and finalizes it.
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

DELTA = 1e-7
OUT = Path(__file__).resolve().parents[2] / "data" / "mixed"


def circumradius(n, unit="side"): return 1.0 if unit == "r1" else 0.5 / math.cos(math.pi / n) if unit == "d1" else 1 / (2 * math.sin(math.pi / n))


SQ3 = math.sqrt(3)
TRI = [(math.cos(a), math.sin(a)) for a in (-math.pi / 2, math.pi / 6, 5 * math.pi / 6)]  # outward normals of the triangle container


def tri_reach(wx, wy):
    """Side of the smallest upright equilateral triangle, centroid at the origin, holding each point."""
    return 2 * SQ3 * np.max([ux * wx + uy * wy for ux, uy in TRI], axis=0)


def area(n, unit="side"): return n * circumradius(n, unit) ** 2 * math.sin(2 * math.pi / n) / 2


class Prob:
    kind = "one"  # piece set, see ns_for
    delta = DELTA  # hinge margin: every constraint is met with this much to spare
    W = 4.0  # width of the "box" container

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
        g = np.maximum(self.S * (ux[P] * wx[V] + uy[P] * wy[V] - cc[P]) + self.delta, 0)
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
        elif self.shape == "box":  # open-topped box 0 <= x <= W, 0 <= y, with a lid at y = S
            for hv, gx, gy in ((-wx, -1, 0), (wx - self.W, 1, 0), (-wy, 0, -1), (wy - S, 0, 1)):
                h = np.maximum(hv + self.delta, 0); f += h @ h
                gwx += 2 * h * gx; gwy += 2 * h * gy
        elif self.shape == "triangle":  # upright equilateral triangle of side S, centroid at the origin: u_k.w <= S / (2 sqrt 3)
            for ux_, uy_ in TRI:
                h = np.maximum(ux_ * wx + uy_ * wy - S / (2 * SQ3) + DELTA, 0); f += h @ h
                gwx += 2 * h * ux_; gwy += 2 * h * uy_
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
        g = self.S * (np.cos(phi)[self.P] * wx[self.V] + np.sin(phi)[self.P] * wy[self.V] - cc[self.P]) + self.delta
        if self.shape == "box": return max(g.max(initial=-1), (np.maximum(np.maximum(-wx, wx - self.W), np.maximum(-wy, wy - S)) + self.delta).max())
        cont = (np.sqrt(wx * wx + wy * wy) - S if self.shape == "circle" else tri_reach(wx, wy) - S if self.shape == "triangle"
                else np.maximum(np.abs(wx), np.abs(wy)) - S / 2) + DELTA
        return max(g.max(initial=-1), cont.max())

    def size(self, z):
        wx, wy, _, _ = self.verts(z)
        if self.shape == "triangle": return float(tri_reach(wx, wy).max())
        if self.shape == "box": return float(wy.max())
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
        """For pairs whose circumcircles are apart, the line across the centres through the middle of the gap between the
        circles (it separates them, whatever the two radii); the solver's lines for the rest."""
        m, q = self.m, self.q
        z = z.copy()
        gap = self.gaps(z[:m], z[m:2 * m])
        for p in np.where(gap > 1e-6)[0]:
            i, j = self.pairs[p]
            phi = math.atan2(z[m + j] - z[m + i], z[j] - z[i])
            z[3 * m + p] = phi
            z[3 * m + q + p] = math.cos(phi) * z[i] + math.sin(phi) * z[m + i] + self.rho[i] + gap[p] / 2
        return z


SETS = {"one": "one-each", "staircase": "staircase", "halving": "halving"}


def ns_for(k, kind="one"):
    """Side counts 3..k+2: one each; staircase k, k-1, ..., 1 of them; halving 2^(k-1), ..., 2, 1."""
    count = {"one": lambda i: 1, "staircase": lambda i: k - i, "halving": lambda i: 2 ** (k - 1 - i)}[kind]
    return [n for i, n in enumerate(range(3, k + 3)) for _ in range(count(i))]


def load(path, prob, rng):
    """Start from a stored packing: matching side counts keep their pose, new pieces go to random spots."""
    d = json.loads(Path(path).read_text())
    m = prob.m
    z, Sz = prob.random(rng)
    have = {}
    for p in d["pieces"]: have.setdefault(p[0], []).append(p[1:])
    for i, n in enumerate(prob.ns):
        if have.get(n): z[i], z[m + i], z[2 * m + i] = have[n].pop(0)
    return prob.lines(z), max(d["container"]["size"] * 1.15, prob.size(prob.lines(z)) * 0.5)


def save(prob, z, path):
    m = prob.m
    if isinstance(prob, Pruned): z = prob.far_lines(z)
    out = {"problem": f"one of each, n = 3..{prob.ns[-1]}" if prob.kind == "one" else f"{prob.kind}, n = 3..{prob.ns[-1]}, counts {[prob.ns.count(n) for n in range(3, prob.ns[-1] + 1)]}", "pieces": [[n, z[i], z[m + i], z[2 * m + i] % (2 * math.pi)] for i, n in enumerate(prob.ns)],
           "container": {"shape": prob.shape, "size": prob.size(z)},
           "lines": [[i, j, z[3 * m + p], z[3 * m + prob.q + p]] for p, (i, j) in enumerate(prob.pairs)],
           "score": prob.size(z), "verified": False}
    if prob.unit == "r1": out = dict(out, problem=out["problem"] + ", circumradius 1", unit="r1")
    if prob.kind != "one": out["set"] = prob.kind
    path.write_text(json.dumps(out, indent=1))


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (OSError, ValueError, KeyError): return math.inf


def run(shape, k, minutes, seeds=(), rngseed=None, path=None, quiet=False, unit="side", kind="one"):
    rng = np.random.default_rng(rngseed)
    ns = ns_for(k, kind)
    prob = (Pruned if len(ns) > 12 else Prob)(ns, shape, unit)
    prob.kind = kind
    path = path or OUT / f"{SETS[kind]}-{'r1-' if unit == 'r1' else ''}{shape}-{k}.json"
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


def trim(shape, kind, unit="r1", out=None):
    """Monotonicity fix: where k + 1 scores below k, drop pieces from the k + 1 packing until it holds the k set (for each
    side count the outermost pieces go first) and keep its lines; the container shrinks to the pieces left. Runs from the
    top k down, so a trimmed packing can feed the next one. The checker then proves the result."""
    out = out or OUT
    stem = f"{SETS[kind]}-{'r1-' if unit == 'r1' else ''}{shape}"
    files = {int(f.stem.rsplit("-", 1)[1]): f for f in out.glob(f"{stem}-*.json")}
    for k in sorted(files, reverse=True):
        if k + 1 not in files: continue
        big, small = json.loads(files[k + 1].read_text()), json.loads(files[k].read_text())
        if big["score"] >= small["score"]: continue
        def reach(pc):
            n, x, y, t = pc
            w = [(x + circumradius(n, unit) * math.cos(t + math.pi / 2 + 2 * math.pi * j / n),
                  y + circumradius(n, unit) * math.sin(t + math.pi / 2 + 2 * math.pi * j / n)) for j in range(n)]
            return max(math.hypot(*v) if shape == "circle" else 2 * max(abs(v[0]), abs(v[1])) for v in w)
        want = ns_for(k, kind)
        keep = []
        for n in sorted(set(want)):
            idx = sorted((i for i, pc in enumerate(big["pieces"]) if pc[0] == n), key=lambda i: reach(big["pieces"][i]))
            keep += idx[:want.count(n)]
        keep.sort()
        new = {o: i for i, o in enumerate(keep)}
        pieces = [big["pieces"][o] for o in keep]
        size = max(reach(pc) for pc in pieces)
        if size >= small["score"]: continue
        d = dict(big, pieces=pieces, lines=[[new[i], new[j], phi, c] for i, j, phi, c in big["lines"] if i in new and j in new],
                 container={"shape": shape, "size": size}, score=size, verified=False, problem=small["problem"], trimmed=f"from k = {k + 1}")
        files[k].write_text(json.dumps(d, indent=1))
        print(f"{stem}-{k}: {small['score']:.6f} -> {size:.6f} from k = {k + 1}")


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
    assert ns_for(3, "staircase") == [3, 3, 3, 4, 4, 5] and ns_for(3, "halving") == [3, 3, 3, 3, 4, 4, 5]
    b, _, _ = run("circle", 2, 0.3, rngseed=0, path=tmp / "st.json", quiet=True, unit="r1", kind="staircase")  # 2 triangles + 1 square
    assert json.loads((tmp / "st.json").read_text())["set"] == "staircase" and b < 2.5, b
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shape", nargs="?", choices=["circle", "square"])
    ap.add_argument("k", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--seed", action="append", default=[])
    ap.add_argument("--rng", type=int)
    ap.add_argument("--unit", choices=["side", "r1"], default="side")
    ap.add_argument("--set", choices=list(SETS), default="one", dest="kind")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trim", action="store_true", help="derive k from k + 1 where that scores lower (needs shape and --set)")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    if a.trim: trim(a.shape, a.kind, a.unit); sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    run(a.shape, a.k, a.minutes, a.seed, a.rng, unit=a.unit, kind=a.kind)
