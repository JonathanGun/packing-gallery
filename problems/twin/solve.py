# Around two circles: n regular k-gons of side 1 outside two circles of radius r that touch at the origin (centres
# (-r, 0) and (r, 0)), each piece touching one of them, none overlapping. Minimize r.
#   uv run -q --with numpy --with scipy python3 problems/twin/solve.py 4 9 --seconds 60
#   uv run -q --with numpy --with scipy python3 problems/twin/solve.py --selftest
# The flowers solver's pose (problems/flowers/solve.py: contact direction alpha and boundary walk tau) about the piece's
# own circle, which is a discrete side s = -1 or +1; the other circle gets one separating line per piece (psi, d):
# u.w >= d at the piece's vertices, u.C + r <= d for the circle. Basin hops also flip a piece to the other circle.
# n copies that fit round one point are trivial (r = 0), as for flowers.
# Writes data/twin/twin-<k>-<n>.json only when it beats what is there. problems/twin/verify.py proves and finalizes it.
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("flowers_solve", HERE.parents[1] / "flowers" / "solve.py")
fl = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fl)
mixed = fl.mixed
OUT = HERE.parents[2] / "data" / "twin"
DELTA = mixed.DELTA


class Twin(fl.Flower):
    def __init__(self, k, n):
        super().__init__(k, n)
        self.side = np.ones(n)

    # z = [alpha (m), tau (m), pair lines (2q), psi (m), d (m)]
    def split(self, z):
        m, q = self.m, self.q
        return z[:2 * m + 2 * q], z[2 * m + 2 * q:2 * m + 2 * q + m], z[2 * m + 2 * q + m:]

    def pose(self, z, r):
        x, y, th, J = super().pose(z, r)
        return x + self.side * r, y, th, J

    def full(self, z, r):
        m = self.m
        x, y, th, J = self.pose(z, r)
        return np.concatenate([x, y, th, self.split(z)[0][2 * m:]]), J

    def circle_terms(self, zm, psi, d, r):
        """Hinges of the other-circle lines: (f, gradient on vertices x and y, on psi, on d), unscaled."""
        wx, wy, _, _ = self.verts(zm)
        o = self.own
        ux, uy = np.cos(psi), np.sin(psi)
        h = np.maximum(d[o] - (ux[o] * wx + uy[o] * wy) + DELTA, 0)
        Cx = -self.side * r  # the other circle's centre is (-s r, 0)
        h2 = np.maximum(ux * Cx + r - d + DELTA, 0)
        f = h @ h + h2 @ h2
        gwx, gwy = -2 * h * ux[o], -2 * h * uy[o]
        gpsi = np.bincount(o, -2 * h * (-uy[o] * wx + ux[o] * wy), self.m) + 2 * h2 * (-uy * Cx)
        gd = np.bincount(o, 2 * h, self.m) - 2 * h2
        return f, gwx, gwy, gpsi, gd

    def fg(self, z, r):
        m = self.m
        _, psi, d = self.split(z)
        zm, (dxa, dya, dxt, dyt, dgam) = self.full(z, r)
        f, g = mixed.Prob.fg(self, zm, math.inf)
        f2, gwx, gwy, gpsi, gd = self.circle_terms(zm, psi, d, r)
        _, _, dx, dy = self.verts(zm)
        o = self.own
        gx = g[:m] + 1e10 * np.bincount(o, gwx, m); gy = g[m:2 * m] + 1e10 * np.bincount(o, gwy, m)
        gt = g[2 * m:3 * m] + 1e10 * np.bincount(o, -gwx * dy + gwy * dx, m)
        return f + 1e10 * f2, np.concatenate([gx * dxa + gy * dya + gt, gx * dxt + gy * dyt - gt * dgam, g[3 * m:], 1e10 * gpsi, 1e10 * gd])

    def viol(self, z, r):
        _, psi, d = self.split(z)
        zm = self.full(z, r)[0]
        if not self.far_ok(zm[:self.m], zm[self.m:2 * self.m]): return 1.0
        wx, wy, _, _ = self.verts(zm)
        o = self.own
        ux, uy = np.cos(psi), np.sin(psi)
        h = (d[o] - (ux[o] * wx + uy[o] * wy) + DELTA).max()
        h2 = (ux * (-self.side * r) + r - d + DELTA).max()
        return max(mixed.Prob.viol(self, zm, math.inf), h, h2)

    def circle_lines(self, z, r, only=None):
        """Reset each other-circle line to point from that circle's centre at the piece, halfway across the gap."""
        m = self.m
        x, y, _, _ = self.pose(z, r)
        z = z.copy()
        o = 2 * m + 2 * self.q
        for i in range(m):
            if only is not None and i not in only: continue
            Cx = -self.side[i] * r
            a = math.atan2(y[i], x[i] - Cx)
            z[o + i] = a
            z[o + m + i] = math.cos(a) * Cx + (r + math.hypot(x[i] - Cx, y[i]) - self.rho[i]) / 2
        return z

    def lines(self, z, r, only=None):
        m = self.m
        zm = mixed.Prob.lines(self, self.full(z, r)[0], only)
        z = z.copy(); z[2 * m:2 * m + 2 * self.q] = zm[3 * m:]
        return self.circle_lines(z, r, only)

    def random(self, rng):
        m, k = self.m, self.k
        r = 1.3 * m * self.rho[0] / (2 * math.pi) + self.rho[0]
        self.side = np.where(rng.random(m) < 0.5, -1.0, 1.0)
        z = np.zeros(2 * m + 2 * self.q + 2 * m)
        for s in (-1, 1):  # spread each circle's pieces over the side facing away from the other circle
            idx = np.where(self.side == s)[0]
            t = (np.arange(len(idx)) + rng.uniform()) / max(len(idx), 1)
            z[idx] = (0 if s > 0 else math.pi) + (t - 0.5) * 1.6 * math.pi + rng.normal(0, 0.1, len(idx))
        z[m:2 * m] = rng.uniform(0, 2 * k, m)
        return self.lines(z, r), r


def save(prob, z, r, path):
    m = prob.m
    zm = prob.far_lines(prob.full(z, r)[0])
    x, y, th = zm[:m], zm[m:2 * m], zm[2 * m:3 * m]
    _, psi, d = prob.split(z)
    out = {"problem": f"around two circles, {m} regular {prob.k}-gons", "k": prob.k, "n": m,
           "pieces": [[prob.k, x[i], y[i], th[i] % (2 * math.pi)] for i in range(m)],
           "sides": [int(s) for s in prob.side],
           "lines": [[i, j, zm[3 * m + p], zm[3 * m + prob.q + p]] for p, (i, j) in enumerate(prob.pairs)],
           "circle_lines": [[psi[i], d[i]] for i in range(m)],
           "r": r, "score": r, "trivial": False, "verified": False}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (OSError, ValueError, KeyError): return math.inf


def run(k, n, seconds, rngseed=None, path=None, quiet=False):
    path = path or OUT / f"twin-{k}-{n}.json"
    if fl.trivial(k, n):
        if existing(path) > 0:
            d = fl.trivial_packing(k, n)
            d.update(problem=f"around two circles, {n} regular {k}-gons", sides=[1] * n, circle_lines=[[0.0, 0.0]] * n)
            path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(d, indent=1))
        return 0.0
    rng = np.random.default_rng(rngseed)
    prob = Twin(k, n)
    t0, best, bz, bs, tries = time.time(), math.inf, None, None, 0
    while time.time() - t0 < seconds:
        tries += 1
        if bz is None or rng.random() < 0.3: z, r = prob.random(rng)
        else:  # basin hop: flip a piece to the other circle, swap two contact directions, or re-place one piece
            z, m, prob.side = bz.copy(), prob.m, bs.copy()
            u = rng.random()
            if u < 0.3:
                i = int(rng.integers(m)); prob.side[i] *= -1; z[i] = math.pi - z[i]; moved = {i}
            elif u < 0.6:
                i, j = rng.choice(m, 2, replace=False); z[i], z[j] = z[j], z[i]; prob.side[[i, j]] = prob.side[[j, i]]; moved = {i, j}
            else:
                i = int(rng.integers(m)); z[i] += rng.normal(0, 0.5); z[m + i] = rng.uniform(0, 2 * prob.k); moved = {i}
            r = best * 1.03; z = prob.lines(z, r, moved)
        z, r = prob.descend(z, r, deadline=t0 + seconds)
        if r < best - 1e-10:
            best, bz, bs = r, z, prob.side.copy()
            if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: k={k} n={n} {r:.9f} sides {int((bs > 0).sum())}+{int((bs < 0).sum())}", flush=True)
            if r < existing(path) - 1e-10: save(prob, z, r, path)
    if not quiet: print(f"done k={k} n={n} best {best:.9f} tries {tries}", flush=True)
    return best


def selftest():
    import tempfile
    prob = Twin(5, 6); rng = np.random.default_rng(1)
    z, r = prob.random(rng); r *= 0.4
    z[prob.m:2 * prob.m] = rng.uniform(0, 10, prob.m)
    f, g = prob.fg(z, r); e = 1e-7
    num = np.array([(prob.fg(z + e * np.eye(len(z))[i], r)[0] - prob.fg(z - e * np.eye(len(z))[i], r)[0]) / (2 * e) for i in range(len(z))])
    assert np.allclose(num, g, rtol=1e-4, atol=1e-5 * max(1, abs(g).max())), abs(num - g).max()
    tmp = Path(tempfile.mkdtemp())
    b = run(4, 8, 20, rngseed=0, path=tmp / "t.json", quiet=True)
    flower = json.loads((HERE.parents[2] / "data" / "flowers" / "flower-4-8.json").read_text())["score"]
    assert 0 < b < flower, (b, flower)  # two circles do better than one
    sys.path.insert(0, str(HERE.parent))
    from verify import finalize
    finalize(tmp / "t.json")
    print("selftest ok", b, flower)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("k", nargs="?", type=int)
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rng", type=int)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    run(a.k, a.n, a.seconds, a.rng)
