# Rings: N regular k-gons of side 1 in the annulus r <= |w| <= R of least area pi (R^2 - r^2), both radii free.
#   uv run -q --with numpy --with scipy python3 problems/ring/solve.py 4 9 --seconds 60
#   uv run -q --with numpy --with scipy python3 problems/ring/solve.py --selftest
# Two searches share the time. Disk: r = 0, the plain circle container of problems/mixed/solve.py (a piece may cover the
# centre). Annulus: per piece a direction alpha with u(alpha).w >= r at its vertices (the piece clears the hole), r a free
# variable (r >= 0) and R = sqrt(A / pi + r^2), so each repair holds the area A fixed; then shrink A and repair again.
# Writes data/ring/ring-<k>-<N>.json only when it beats what is there. problems/ring/verify.py proves and finalizes it.
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("mixed_solve", HERE.parents[1] / "mixed" / "solve.py")
mixed = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mixed)
OUT = HERE.parents[2] / "data" / "ring"
DELTA = mixed.DELTA


class Annulus(mixed.Pruned):
    """z = [x, y, theta (m), line phi, c (q), alpha (m), r]; the size argument is the area A."""

    def __init__(self, k, N):
        super().__init__([k] * N, "circle")
        self.k, self.nb = k, 3 * self.m + 2 * self.q

    def radii(self, z, A):
        r = z[-1]; return r, math.sqrt(A / math.pi + r * r)

    def fg(self, z, A):
        m, nb = self.m, self.nb
        r, R = self.radii(z, A)
        f, gb = super().fg(z[:nb], R)
        wx, wy, dx, dy = self.verts(z[:nb])
        # the outer hinge's pull on R, carried to r through dR/dr = r / R
        h = np.maximum(np.sqrt(wx * wx + wy * wy) - R + DELTA, 0)
        gr = -2 * h.sum() * 1e10 * r / R
        al = z[nb:nb + m][self.own]
        ux, uy = np.cos(al), np.sin(al)
        hp = np.maximum(r - (ux * wx + uy * wy) + DELTA, 0)
        f += (hp @ hp) * 1e10
        gwx, gwy = -2 * hp * ux * 1e10, -2 * hp * uy * 1e10
        own = self.own
        gb[:m] += np.bincount(own, gwx, m); gb[m:2 * m] += np.bincount(own, gwy, m)
        gb[2 * m:3 * m] += np.bincount(own, -gwx * dy + gwy * dx, m)
        ga = np.bincount(own, -2 * hp * (-uy * wx + ux * wy) * 1e10, m)
        gr += 2 * hp.sum() * 1e10
        return f, np.concatenate([gb, ga, [gr]])

    def viol(self, z, A):
        m, nb = self.m, self.nb
        r, R = self.radii(z, A)
        wx, wy, _, _ = self.verts(z[:nb])
        al = z[nb:nb + m][self.own]
        return max(super().viol(z[:nb], R), (r - (np.cos(al) * wx + np.sin(al) * wy) + DELTA).max())

    def repair(self, z, A, iters=1500):
        self.activate(z[:self.m], z[self.m:2 * self.m])
        bnd = [(None, None)] * (len(z) - 1) + [(0, None)]
        res = minimize(self.fg, z, args=(A,), jac=True, method="L-BFGS-B", bounds=bnd,
                       options={"maxiter": iters, "maxfun": 2 * iters, "ftol": 1e-15, "gtol": 1e-12})
        return res.x, self.viol(res.x, A) <= DELTA / 2

    def aim(self, z, only=None):
        """Point each piece's alpha at its centre, and reset the lines (for all pieces, or those in `only`)."""
        m, nb = self.m, self.nb
        z = z.copy()
        z[:nb] = self.lines(z[:nb], only)
        for i in range(m) if only is None else only: z[nb + i] = math.atan2(z[m + i], z[i])
        return z

    def descend(self, z, A, step=0.03, minstep=2e-8, deadline=math.inf):
        z, ok = self.repair(z, A)
        while not ok:
            A *= 1.08; z, ok = self.repair(z, A)
        while step > minstep and time.time() < deadline:
            z2, ok = self.repair(z, A * (1 - step))
            if ok: z, A, step = z2, A * (1 - step), min(step * 1.5, 0.05)
            else: step /= 2
        return z, A

    def random(self, rng):
        """Half the time pieces evenly round a ring, otherwise anywhere; r starts just inside the pieces."""
        m, rho = self.m, self.rho[0]
        z = np.zeros(self.nb + m + 1)
        if rng.random() < 0.5:
            rad = 1.2 * m * rho / math.pi + rho
            a = 2 * math.pi * np.arange(m) / m + rng.uniform(0, 2 * math.pi)
            z[:m], z[m:2 * m] = rad * np.cos(a), rad * np.sin(a)
        else:
            L = 1.4 * math.sqrt(m * self.k / (4 * math.tan(math.pi / self.k))) + 2 * rho
            z[:2 * m] = rng.uniform(-L / 2, L / 2, 2 * m)
        z[2 * m:3 * m] = rng.uniform(0, 2 * math.pi, m)
        z = self.aim(z)
        d = np.hypot(z[:m], z[m:2 * m])
        z[-1] = max(0.0, d.min() - rho)
        Rr = d.max() + rho
        return z, 1.2 * math.pi * (Rr * Rr - z[-1] ** 2)


def size(prob, zb):
    wx, wy, _, _ = prob.verts(zb)
    return float(np.sqrt(wx * wx + wy * wy).max())


def save(prob, zb, r, R, alphas, path, mode):
    m = prob.m
    zb = prob.far_lines(zb)
    k = prob.ns[0]
    out = {"problem": f"ring, {m} regular {k}-gons", "k": k, "n": m, "mode": mode,
           "pieces": [[k, zb[i], zb[m + i], zb[2 * m + i] % (2 * math.pi)] for i in range(m)],
           "lines": [[i, j, zb[3 * m + p], zb[3 * m + prob.q + p]] for p, (i, j) in enumerate(prob.pairs)],
           "r": r, "R": R, "score": math.pi * (R * R - r * r), "verified": False}
    if alphas is not None: out["alphas"] = list(alphas)
    path.write_text(json.dumps(out, indent=1))


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (OSError, ValueError, KeyError): return math.inf


def hop(z, m, best_r, rng, prob):
    """Move one piece to a random spot, or swap two."""
    z = z.copy()
    if m > 1 and rng.random() < 0.5:
        i, j = rng.choice(m, 2, replace=False)
        for o in (0, m): z[o + i], z[o + j] = z[o + j], z[o + i]
        return z, {int(i), int(j)}
    i = int(rng.integers(m)); a, rr = rng.uniform(0, 2 * math.pi), rng.uniform(0, best_r)
    z[i], z[m + i], z[2 * m + i] = rr * math.cos(a), rr * math.sin(a), rng.uniform(0, 2 * math.pi)
    return z, {i}


def run(k, N, seconds, rngseed=None, path=None, quiet=False):
    rng = np.random.default_rng(rngseed)
    path = path or OUT / f"ring-{k}-{N}.json"
    disk, ann = mixed.Pruned([k] * N, "circle"), Annulus(k, N)
    m, out = N, {}
    for mode, share in (("disk", 0.4), ("annulus", 0.6)):
        t0, best, bz, tries = time.time(), math.inf, None, 0
        while time.time() - t0 < seconds * share or tries == 0:
            tries += 1
            if mode == "disk":
                if bz is None or rng.random() < 0.3: z, S = disk.random(rng)
                else:
                    z, moved = hop(bz, m, best, rng, disk); z = disk.lines(z, moved); S = best * 1.03
                z, S = disk.descend(z, S, deadline=t0 + seconds * share)
                area, r, R, zb, al = math.pi * S * S, 0.0, S, z, None
            else:
                if bz is None or rng.random() < 0.3: z, A = ann.random(rng)
                else:
                    z, moved = hop(bz, m, math.sqrt(best / math.pi), rng, ann); z = ann.aim(z, moved); A = best * 1.03
                z, A = ann.descend(z, A, deadline=t0 + seconds * share)
                zb, al = z[:ann.nb], z[ann.nb:ann.nb + m]
                R = size(ann, zb)
                wx, wy, _, _ = ann.verts(zb)
                r = max(0.0, float((np.cos(al[ann.own]) * wx + np.sin(al[ann.own]) * wy).min()))
                area = math.pi * (R * R - r * r)
            if area < best - 1e-10:
                best, bz = area, z
                out[mode] = (area, r, R)
                if not quiet: print(f"{time.time() - t0:7.1f}s {mode} try {tries}: k={k} N={N} area {area:.9f} r {r:.6f} R {R:.6f}", flush=True)
                if area < existing(path) - 1e-10: save(ann if mode == "annulus" else disk, zb, r, R, al, path, mode)
        if not quiet: print(f"done {mode} k={k} N={N} best {best:.9f} tries {tries} in {time.time() - t0:.0f}s", flush=True)
    return out


def gap(k, x, y, t):
    """Distance from the origin to a regular k-gon of side 1 (0 if it covers the origin)."""
    P = np.array(mixed_piece(k, x, y, t))
    E = np.roll(P, -1, 0) - P
    if (E[:, 0] * -P[:, 1] - E[:, 1] * -P[:, 0] >= 0).all(): return 0.0  # origin left of every edge: inside
    s = np.clip(-(P * E).sum(1) / (E * E).sum(1), 0, 1)
    return float(np.hypot(*(P + s[:, None] * E).T).min())


def mixed_piece(N, x, y, t):
    R = 1 / (2 * math.sin(math.pi / N))
    return [(x + R * math.cos(t + math.pi / 2 + 2 * math.pi * j / N), y + R * math.sin(t + math.pi / 2 + 2 * math.pi * j / N)) for j in range(N)]


def trim(k):
    """The area cannot drop when a piece is added (take it away again), so for n = 19 down to 1 try the n + 1 ring
    with each piece removed in turn, and keep it when it beats the stored n."""
    for n in range(19, 0, -1):
        src, dst = OUT / f"ring-{k}-{n + 1}.json", OUT / f"ring-{k}-{n}.json"
        d = json.loads(src.read_text())
        best = None
        for drop in range(n + 1):
            keep = [p for i, p in enumerate(d["pieces"]) if i != drop]
            R = max(math.hypot(a, b) for p in keep for a, b in mixed_piece(k, *p[1:]))
            r = min(gap(k, *p[1:]) for p in keep)
            area = math.pi * (R * R - r * r)
            if best is None or area < best[0]: best = (area, drop, keep, r, R)
        area, drop, keep, r, R = best
        if area < existing(dst) - 1e-9:
            idx = {o: i for i, o in enumerate(o for o in range(n + 1) if o != drop)}
            lines = [[idx[i], idx[j], phi, c] for i, j, phi, c in d["lines"] if drop not in (i, j)]
            dst.write_text(json.dumps({"problem": f"ring, {n} regular {k}-gons", "k": k, "n": n, "mode": f"from n = {n + 1}",
                                       "pieces": keep, "lines": lines, "r": r, "R": R, "score": area, "verified": False}, indent=1))
            print(f"k={k} n={n}: {existing(dst):.6f} from n = {n + 1} without piece {drop}")


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    prob = Annulus(4, 3); rng = np.random.default_rng(1)
    z, A = prob.random(rng); A *= 0.4; z[-1] = 0.3
    f, g = prob.fg(z, A); e = 1e-7
    num = np.array([(prob.fg(z + e * np.eye(len(z))[i], A)[0] - prob.fg(z - e * np.eye(len(z))[i], A)[0]) / (2 * e) for i in range(len(z))])
    assert np.allclose(num, g, rtol=1e-4, atol=1e-5 * max(1, abs(g).max())), abs(num - g).max()
    out = run(4, 1, 6, rngseed=0, path=tmp / "r.json", quiet=True)  # one square: the disk wins, R^2 = 1/2
    assert abs(min(v[0] for v in out.values()) - math.pi / 2) < 1e-6, out
    print("selftest ok", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("k", nargs="?", type=int)
    ap.add_argument("N", nargs="?", type=int)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rng", type=int)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trim", action="store_true", help="derive each n from n + 1 by dropping a piece, where that is better")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    if a.trim: trim(a.k); sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    run(a.k, a.N, a.seconds, a.rng)
