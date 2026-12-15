# P equal pieces (unit-side triangles, squares, pentagons, or disks of diameter 1) in a curved n-gon: the corners of a
# regular n-gon of side s, each side a circular arc through its two corners with signed curvature tau / s.
# tau > 0 bulges out, up to the circumcircle at tau = 2 sin(pi/n); tau = 0 is the flat n-gon; tau < 0 bends in, down to
# the cusp at tau = -2 cos(pi/n), where neighbouring arcs meet tangentially.
#   curved:            tau free; score the area n s^2 / (4 tan(pi/n)) + n s^2 (theta - sin theta) / (2 tau^2), theta = 2 asin(tau/2).
#   reuleaux-polygons: odd n, each arc centred on the opposite corner (tau = 2 sin(pi/(2n))); score s.
#   uv run -q --with numpy --with scipy python3 problems/curved/solve.py square 5 1 20 --minutes 0.2 [--reuleaux]
#   uv run -q --with numpy --with scipy python3 problems/curved/solve.py --selftest
# Side k has outward normal n_k at -90 + 360 k / n degrees and midpoint M = s / (2 tan(pi/n)) n_k; its circle has centre
# C = M - rho e n (rho = s / tau signed, e = sqrt(1 - tau^2/4)). For a point w, with a = n.(w - M),
#   F = (kappa (|w - M|^2 - s^2/4) + 2 e a) / (1 + |kappa (w - M) + e n|),  kappa = tau / s,
# is |w - C| - rho for tau > 0 and rho' - |w - C| (rho' = |rho|) for tau < 0: in both cases the signed distance past the
# arc, positive outside, and a at tau = 0. Outward arcs: the shape is the intersection of the discs, and F + pad <= 0 at
# every vertex (a disk: its centre, pad 0.5) is containment. Inward arcs: the shape is the n-gon minus the discs, so also
# a + pad <= 0 at every vertex, and for a polygon piece F <= 0 at the point of each edge nearest to C (the edge may dip
# into the disc between two vertices that are clear of it).
# The rest (pieces, pair lines, the count-by-count series) is problems/star/solve.py.
# Writes data/curved/<piece>-<n>-<P>.json or data/reuleaux-polygons/... only when it beats what is there.
# problems/curved/verify.py proves it.
import argparse, importlib.util, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("star_solve", HERE.parents[1] / "star" / "solve.py")
star = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(star)


def tau_range(n): return -2 * math.cos(math.pi / n), 2 * math.sin(math.pi / n)


def tau_reuleaux(n): return 2 * math.sin(math.pi / (2 * n))


def shape_area(n, tau):
    """Area at s = 1; odd in the arc part, so inward arcs subtract."""
    th = 2 * math.asin(tau / 2)
    seg = th ** 3 / 6 - th ** 5 / 120 if abs(th) < 1e-3 else th - math.sin(th)
    return n / (4 * math.tan(math.pi / n)) + (0 if tau == 0 else n * seg / (2 * tau * tau))


def inner(n, tau):
    """Radius of the largest centred disc at s = 1: the inradius less the sagitta of an inward arc."""
    r = 1 / (2 * math.tan(math.pi / n))
    return r if tau >= 0 else r - (1 - math.sqrt(1 - tau * tau / 4)) / -tau


class Curved:
    def __init__(self, n, reuleaux=False):
        self.n, self.free, self._tau = n, not reuleaux, None
        self.normals = [(math.cos(a), math.sin(a)) for a in (-math.pi / 2 + 2 * math.pi * k / n for k in range(n))]
        self.lo, self.hi = tau_range(n)
        self.t0 = tau_reuleaux(n)

    def nvar(self, pk): return 1 if self.free else 0

    def bounds(self, pk): return [(self.lo * (1 - 1e-6), self.hi)] if self.free else []

    def tau(self, pk, z): return z[-1] if self.free else self.t0

    def s_of(self, S, tau): return math.sqrt(S / shape_area(self.n, tau)) if self.free else S

    def size(self, s, tau): return s * s * shape_area(self.n, tau) if self.free else s

    def start_size(self, pk, L, rng):
        self._tau = rng.uniform(self.lo * 0.7, self.hi) if self.free else self.t0
        return self.size(L / inner(self.n, self._tau), self._tau)

    def reach(self, pk, z, S):
        tau = self.tau(pk, z); return self.s_of(S, tau) * inner(self.n, tau) * 0.9

    def terms(self, pk, wx, wy, s, tau, grad=True):
        kap, e, inr = tau / s, math.sqrt(max(1 - tau * tau / 4, 0)), s / (2 * math.tan(math.pi / self.n))
        f, gwx, gwy, hs = 0.0, np.zeros_like(wx), np.zeros_like(wy), []
        def add(h, gx, gy, at=None, wt=None):
            nonlocal f
            h = h + star.DELTA
            if not grad: hs.append(h); return
            h = np.maximum(h, 0); f += h @ h
            if at is None: gwx[:] += 2 * h * gx; gwy[:] += 2 * h * gy; return
            for idx, w in zip(at, wt): gwx[:] += np.bincount(idx, 2 * h * gx * w, len(gwx)); gwy[:] += np.bincount(idx, 2 * h * gy * w, len(gwy))
        inward = tau < 0
        if inward and pk.k > 1:  # polygon edges: vertex v to the next vertex of its piece
            nxt = pk.own * pk.k + (np.arange(pk.nv) + 1) % pk.k
        for nx, ny in self.normals:
            mx, my = wx - inr * nx, wy - inr * ny
            a = nx * mx + ny * my
            qx, qy = kap * mx + e * nx, kap * my + e * ny
            Q = np.hypot(qx, qy) + 1e-300
            add((kap * (mx * mx + my * my - s * s / 4) + 2 * e * a) / (1 + Q) + pk.pad, qx / Q, qy / Q)  # q / |q| is the gradient of F for either sign
            if not inward: continue
            add(a + pk.pad, nx, ny)
            if pk.k == 1 or kap > -1e-9: continue
            rho = -1 / kap  # > 0
            cx, cy = inr * nx + rho * e * nx, inr * ny + rho * e * ny  # centre, outside beyond the side
            ex, ey = wx[nxt] - wx, wy[nxt] - wy
            t = np.clip(((cx - wx) * ex + (cy - wy) * ey) / (ex * ex + ey * ey), 0, 1)
            px, py = wx + t * ex - inr * nx, wy + t * ey - inr * ny  # nearest point, from M
            pa = nx * px + ny * py
            qx, qy = kap * px + e * nx, kap * py + e * ny
            Q = np.hypot(qx, qy) + 1e-300
            add((kap * (px * px + py * py - s * s / 4) + 2 * e * pa) / (1 + Q), qx / Q, qy / Q,
                at=(np.arange(pk.nv), nxt), wt=(1 - t, t))
        return hs if not grad else (f, gwx, gwy)

    def penalty(self, pk, z, wx, wy, S):
        tau = self.tau(pk, z)
        f, gwx, gwy = self.terms(pk, wx, wy, self.s_of(S, tau), tau)
        ge = []
        if self.free:
            e = 1e-7
            ge = [(self.terms(pk, wx, wy, self.s_of(S, tau + e), tau + e)[0] - self.terms(pk, wx, wy, self.s_of(S, tau - e), tau - e)[0]) / (2 * e)]
        return f, gwx, gwy, np.array(ge)

    def viol(self, pk, z, wx, wy, S):
        tau = self.tau(pk, z)
        return max(h.max() for h in self.terms(pk, wx, wy, self.s_of(S, tau), tau, grad=False))

    def reset(self, pk, z, S):
        seed = self.__dict__.pop("_kap", None)  # star.Pack.random sets it from a seed packing: keep the seed's shape
        if self.free and (seed if seed is not None else self._tau) is not None:
            z = z.copy(); z[-1], self._tau = seed if seed is not None else self._tau, None
        return z

    def record(self, pk, z, S):
        tau = float(self.tau(pk, z)); s = self.s_of(S, tau)
        return {"shape": "curved", "n": self.n, "free": self.free, "s": s, "tau": tau, "size": self.size(s, tau)}, []


def problem(piece, n, reuleaux):
    box = "smallest Reuleaux polygon" if reuleaux else "least-area curved polygon"
    return lambda P: f"{P} unit {piece}{'s' if P > 1 else ''} in the {box} on {n} corners"


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(1)
    assert abs(shape_area(3, 1) - (math.pi - math.sqrt(3)) / 2) < 1e-12 and abs(shape_area(4, 2 * math.sin(math.pi / 4)) - math.pi / 2) < 1e-12
    assert abs(shape_area(3, -1e-5) - shape_area(3, 0)) < 1e-5 and abs(shape_area(3, -1) - (math.sqrt(3) / 4 - 3 * (math.pi / 3 - math.sqrt(3) / 2) / 2)) < 1e-12
    for piece, n, reu, tau in (("square", 5, True, None), ("triangle", 4, False, -0.8), ("disk", 6, False, -0.5), ("pentagon", 3, False, 0.6)):
        box = Curved(n, reu); pk = star.Pack(piece, 3, box)
        z, S = pk.random(rng); S *= 0.4
        if tau is not None: z[-1] = tau
        f, g = pk.fg(z, S); e = 1e-6
        num = np.array([(pk.fg(z + e * np.eye(len(z))[i], S)[0] - pk.fg(z - e * np.eye(len(z))[i], S)[0]) / (2 * e) for i in range(len(z))])
        assert np.allclose(num, g, rtol=1e-3, atol=1e-5 * max(1, abs(g).max())), (piece, n, abs(num - g).max())
    # one disk in a Reuleaux triangle: inradius s (1 - 1/sqrt 3), so s = 0.5 / (1 - 1/sqrt 3)
    b, _ = star.run(star.Pack("disk", 1, Curved(3, True)), 0.05, tmp / "d.json", "1 disk", rng, quiet=True)
    assert abs(b - 0.5 / (1 - 1 / math.sqrt(3))) < 1e-5, b
    # one disk, free: best in its circumcircle, area pi/4
    b, _ = star.run(star.Pack("disk", 1, Curved(5)), 0.1, tmp / "df.json", "1 disk", rng, quiet=True)
    assert abs(b - math.pi / 4) < 1e-5, b
    print("selftest ok")


def seeds(piece, n, reuleaux, folder):
    """n = 3: copy the curved-triangle (or Reuleaux-triangle) records over; same orientation, centroid at the origin."""
    src = star.ROOT / "data" / ("reuleaux" if reuleaux else "reuleaux-free")
    for f in src.glob(f"{piece}-*.json"):
        d = json.loads(f.read_text()); P = d["count"]; out = folder / f"{piece}-3-{P}.json"
        C = dict(d["container"], shape="curved", n=3, free=not reuleaux)
        if star.existing(out) <= d["score"]: continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(d, container=C, verified=False, problem=problem(piece, 3, reuleaux)(P), copied=str(f.relative_to(star.ROOT))), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("piece", nargs="?", choices=list(star.SIDES))
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("lo", nargs="?", type=int)
    ap.add_argument("hi", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=0.2, help="per count, plus 0.02 per piece")
    ap.add_argument("--reuleaux", action="store_true")
    ap.add_argument("--rng", type=int)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trim", action="store_true")
    ap.add_argument("--seeds", action="store_true", help="n = 3: copy the curved- or Reuleaux-triangle records")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    folder = star.ROOT / "data" / ("reuleaux-polygons" if a.reuleaux else "curved")
    if a.trim: star.trim(folder); sys.exit()
    if a.seeds: seeds(a.piece, 3, a.reuleaux, folder); sys.exit()
    assert not a.reuleaux or a.n % 2, "Reuleaux polygons have an odd number of corners"
    star.series(Curved(a.n, a.reuleaux), a.piece, a.lo, a.hi, lambda P: a.minutes + 0.02 * P,
                lambda P: folder / f"{a.piece}-{a.n}-{P}.json", problem(a.piece, a.n, a.reuleaux), a.rng)
