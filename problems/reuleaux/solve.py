# P equal pieces (unit-side triangles, squares, pentagons, or disks of diameter 1) in a curved triangle: three corners at
# mutual distance s, each side an arc of radius rho bulging outward with its centre on the side's perpendicular bisector.
# tau = s / rho runs from 0 (flat triangle) through 1 (Reuleaux triangle) to sqrt 3 (the circumcircle).
#   fixed: tau = 1, the Reuleaux triangle; score s.
#   free:  tau in [0, sqrt 3] free; score the area s^2 (sqrt3/4 + 3 (theta - sin theta) / (2 tau^2)), theta = 2 asin(tau/2).
#   uv run -q --with numpy --with scipy python3 problems/reuleaux/solve.py square 1 20 --minutes 0.3 [--free]
#   uv run -q --with numpy --with scipy python3 problems/reuleaux/solve.py --selftest
# The shape is the intersection of the three discs. For a point w and side k (outward normal n, midpoint M, a = n.(w - M),
# b the rest of w - M) the signed distance |w - C| - rho to that disc is
#   F = (kappa (|w - M|^2 - s^2/4) + 2 e a) / (1 + |kappa (w - M) + e n|),  kappa = tau / s, e = sqrt(1 - tau^2/4),
# finite at tau = 0, where it is the distance a past the flat side. Each vertex needs F + pad <= 0.
# The rest (pieces, pair lines, hinges, the count-by-count series) is problems/star/solve.py.
# Writes data/reuleaux[-free]/<piece>-<P>.json only when it beats what is there. problems/reuleaux/verify.py proves it.
import argparse, importlib.util, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("star_solve", HERE.parents[1] / "star" / "solve.py")
star = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(star)
SQ3 = math.sqrt(3)
NORMALS = [(math.cos(a), math.sin(a)) for a in (-math.pi / 2, math.pi / 6, 5 * math.pi / 6)]  # upright, centroid at the origin


def shape_area(tau):
    """Area at s = 1."""
    th = 2 * math.asin(tau / 2)
    seg = th ** 3 / 6 - th ** 5 / 120 if abs(th) < 1e-3 else th - math.sin(th)
    return SQ3 / 4 + (0 if tau == 0 else 3 * seg / (2 * tau * tau))


class Reuleaux:
    def __init__(self, free=False): self.free, self._tau = free, None

    def nvar(self, pk): return 1 if self.free else 0

    def bounds(self, pk): return [(0.0, SQ3)] if self.free else []

    def tau(self, pk, z): return z[-1] if self.free else 1.0

    def s_of(self, S, tau): return math.sqrt(S / shape_area(tau)) if self.free else S

    def size(self, s, tau): return s * s * shape_area(tau) if self.free else s

    def start_size(self, pk, L, rng):
        self._tau = rng.uniform(0, SQ3) if self.free else 1.0
        return self.size(2 * SQ3 * L, self._tau)  # the triangle's incircle already holds the start

    def reach(self, pk, z, S): return self.s_of(S, self.tau(pk, z)) / SQ3 * 0.8

    def terms(self, pk, wx, wy, s, tau, grad=True):
        kap, e, inr = tau / s, math.sqrt(1 - tau * tau / 4), s / (2 * SQ3)
        f, gwx, gwy, hs = 0.0, np.zeros_like(wx), np.zeros_like(wy), []
        for nx, ny in NORMALS:
            mx, my = wx - inr * nx, wy - inr * ny
            a = nx * mx + ny * my
            qx, qy = kap * mx + e * nx, kap * my + e * ny
            Q = np.hypot(qx, qy) + 1e-300
            h = (kap * (mx * mx + my * my - s * s / 4) + 2 * e * a) / (1 + Q) + pk.pad + star.DELTA
            if not grad: hs.append(h); continue
            h = np.maximum(h, 0)
            f += h @ h; gwx += 2 * h * qx / Q; gwy += 2 * h * qy / Q
        return hs if not grad else (f, gwx, gwy)

    def penalty(self, pk, z, wx, wy, S):
        tau = self.tau(pk, z)
        f, gwx, gwy = self.terms(pk, wx, wy, self.s_of(S, tau), tau)
        ge = []
        if self.free:
            e = 1e-7  # tau - e < 0 or tau + e > sqrt 3 still evaluates: the formulas run on smoothly past both ends
            ge = [(self.terms(pk, wx, wy, self.s_of(S, tau + e), tau + e)[0] - self.terms(pk, wx, wy, self.s_of(S, tau - e), tau - e)[0]) / (2 * e)]
        return f, gwx, gwy, np.array(ge)

    def viol(self, pk, z, wx, wy, S):
        tau = self.tau(pk, z)
        return max(h.max() for h in self.terms(pk, wx, wy, self.s_of(S, tau), tau, grad=False))

    def reset(self, pk, z, S):
        if self.free and self._tau is not None: z = z.copy(); z[-1], self._tau = self._tau, None
        return z

    def record(self, pk, z, S):
        tau = float(self.tau(pk, z)); s = self.s_of(S, tau)
        return {"shape": "reuleaux", "free": self.free, "s": s, "tau": tau, "size": self.size(s, tau)}, []


def problem(piece, free):
    return lambda P: f"{P} unit {piece}{'s' if P > 1 else ''} in the {'least-area curved triangle' if free else 'smallest Reuleaux triangle'}"


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(1)
    assert abs(shape_area(1) - (math.pi - SQ3) / 2) < 1e-12 and abs(shape_area(SQ3) - math.pi / 3) < 1e-12 and shape_area(0) == SQ3 / 4
    assert abs(shape_area(1e-5) - SQ3 / 4) < 1e-5
    for piece, free in (("square", False), ("disk", True), ("triangle", True)):
        box = Reuleaux(free); pk = star.Pack(piece, 3, box)
        z, S = pk.random(rng); S *= 0.5
        f, g = pk.fg(z, S); e = 1e-6
        num = np.array([(pk.fg(z + e * np.eye(len(z))[i], S)[0] - pk.fg(z - e * np.eye(len(z))[i], S)[0]) / (2 * e) for i in range(len(z))])
        assert np.allclose(num, g, rtol=1e-3, atol=1e-5 * max(1, abs(g).max())), (piece, abs(num - g).max())
    # one disk of diameter 1: the Reuleaux triangle's inradius is s (1 - 1/sqrt 3), so s = 0.5 / (1 - 1/sqrt 3)
    b, _ = star.run(star.Pack("disk", 1, Reuleaux()), 0.05, tmp / "d.json", "1 disk", rng, quiet=True)
    assert abs(b - 0.5 / (1 - 1 / SQ3)) < 1e-5, b
    # free: one disk is best in its circumcircle, area pi/4 (tau = sqrt 3)
    b, z = star.run(star.Pack("disk", 1, Reuleaux(True)), 0.1, tmp / "df.json", "1 disk", rng, quiet=True)
    assert abs(b - math.pi / 4) < 1e-5, b
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("piece", nargs="?", choices=list(star.SIDES))
    ap.add_argument("lo", nargs="?", type=int)
    ap.add_argument("hi", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=0.3, help="per count, plus 0.03 per piece")
    ap.add_argument("--free", action="store_true")
    ap.add_argument("--rng", type=int)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--trim", action="store_true")
    ap.add_argument("--from-fixed", action="store_true", help="with --free: start each count once from data/reuleaux")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    folder = star.ROOT / "data" / ("reuleaux-free" if a.free else "reuleaux")
    if a.trim: star.trim(folder); sys.exit()
    if a.from_fixed:
        star.from_fixed(Reuleaux(True), a.piece, a.lo, a.hi, lambda P: star.ROOT / "data" / "reuleaux" / f"{a.piece}-{P}.json",
                        lambda P: folder / f"{a.piece}-{P}.json", problem(a.piece, True), 1.0); sys.exit()
    star.series(Reuleaux(a.free), a.piece, a.lo, a.hi, lambda P: a.minutes + 0.03 * P, lambda P: folder / f"{a.piece}-{P}.json",
                problem(a.piece, a.free), a.rng)
