# Consecutive polygons: regular k-gons of sides 1, 2, ..., n in the smallest regular k-gon (score = its side) or circle (score =
# its radius). k = 3 to 6; files tri-<n>, sq-<n>, pent-<n>, hex-<n>.json, and <prefix>-circle-<n>.json.
#   uv run -q --with numpy --with scipy python3 problems/consecutive/solve.py 8 --minutes 3 [--k 4] [--box circle]
#   uv run -q --with numpy --with scipy python3 problems/consecutive/solve.py 12 --minutes 3 --grid grid-12.json  # start from grid.py's packing
#   uv run -q --with numpy --with scipy python3 problems/consecutive/solve.py --selftest
# The machinery of problems/mixed/solve.py: per piece (x, y, theta), per pair a separating line, squared hinges, L-BFGS-B
# repairs while the container shrinks, basin hopping between tries. The container is upright with its centroid at the
# origin; half the random starts turn every piece to a multiple of pi/k (aligned with a same-shaped container or flipped), and
# in a polygon container half of those put the biggest pieces in the corners.
# Writes the file only when it beats what is there. problems/consecutive/verify.py proves and finalizes it.
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("mixed_solve", HERE.parents[1] / "mixed" / "solve.py")
mixed = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mixed)
OUT = HERE.parents[2] / "data" / "consecutive"
SQ3 = math.sqrt(3)


PREFIX = {3: "tri", 4: "sq", 5: "pent", 6: "hex"}
BOX = {3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon"}


def path_for(k, box, n): return OUT / f"{PREFIX[k]}-{'circle-' if box == 'circle' else ''}{n}.json"


class Consec(mixed.Pruned):
    def __init__(self, n, k=3, box=None):
        box = box or BOX[k]
        self.k, self.box = k, box
        if box != "circle":  # ponytail (as in shrinking): mixed's "triangle" container reads the module globals TRI and SQ3; set to an m-gon's
            mc = {v: c for c, v in BOX.items()}[box]
            mixed.TRI = [(math.cos(-math.pi / 2 + 2 * math.pi * j / mc), math.sin(-math.pi / 2 + 2 * math.pi * j / mc)) for j in range(mc)]
            mixed.SQ3 = math.tan(math.pi / mc)
            self.mc = mc
        super().__init__([k] * n, "circle" if box == "circle" else "triangle")  # side 1 pieces, then scaled to sides 1..n
        self.sides = np.arange(1, n + 1, dtype=float)
        self.off = self.off * self.sides[self.own][:, None]
        self.rho = self.sides * mixed.circumradius(k)

    def turn(self, rng, size): return rng.integers(2 * self.k, size=size) * math.pi / self.k

    def to_size(self, h):
        """Container size whose inradius (circle: radius) is h."""
        return h if self.box == "circle" else 2 * math.tan(math.pi / self.mc) * h

    def random(self, rng):
        m = self.m
        A = mixed.area(self.k) * (self.sides ** 2).sum()
        L = 1.2 * math.sqrt(A)
        z = np.zeros(3 * m + 2 * self.q)
        z[:2 * m] = rng.uniform(-L / 2, L / 2, 2 * m)
        z[2 * m:3 * m] = self.turn(rng, m) if rng.random() < 0.5 else rng.uniform(0, 2 * math.pi, m)
        if self.box != "circle" and self.k == self.mc and rng.random() < 0.5:  # the biggest pieces in the corners, aligned
            mc, S0 = self.mc, math.sqrt(1.15 * A * 4 * math.tan(math.pi / self.mc) / self.mc)
            Rc = S0 / (2 * math.sin(math.pi / mc))
            for j, i in enumerate(range(m - 1, max(m - 1 - mc, -1), -1)):
                a = -math.pi / 2 + math.pi / mc + 2 * math.pi * j / mc
                z[i], z[m + i], z[2 * m + i] = (Rc - self.rho[i]) * math.cos(a), (Rc - self.rho[i]) * math.sin(a), a - math.pi / 2
            return self.lines(z), 1.1 * S0
        return self.lines(z), self.to_size(L / math.sqrt(2) + self.rho.max())


    def from_grid(self, g, room=1e-6):
        """grid.py's packing: corners on the lattice, container side N. Triangles: basis (1, 0), (1/2, sqrt 3 / 2); squares:
        (1, 0), (0, 1), corner (a, b) at the lower left."""
        N, m, z, k = g["N"], self.m, np.zeros(3 * self.m + 2 * self.q), self.k
        for s, up, a, b in g["pieces"]:
            i = s - 1
            if k == 4: z[i], z[m + i], z[2 * m + i] = a + s / 2 - N / 2, b + s / 2 - N / 2, math.pi / 4; continue
            d = s / 3 if up else -s / 3
            a, b = a + d, b + d
            z[i], z[m + i], z[2 * m + i] = a + b / 2 - N / 2, b * SQ3 / 2 - N * SQ3 / 6, 0 if up else math.pi
        z[:2 * m] *= 1 + room  # a hair of room between touching pieces
        ang = math.pi / 2 + z[2 * m:3 * m, None] + 2 * math.pi * np.arange(k) / k
        V = np.stack([z[:m, None] + self.rho[:, None] * np.cos(ang), z[m:2 * m, None] + self.rho[:, None] * np.sin(ang)])
        phis = (np.arange(4) * math.pi / 2 if k == 4 else  # edge normals: one of them separates any two lattice pieces
                math.pi / 6 + np.arange(6) * math.pi / 3)
        H = np.cos(phis)[:, None, None] * V[0] + np.sin(phis)[:, None, None] * V[1]
        for p, (i, j) in enumerate(self.pairs):
            lo, hi = H[:, i].max(1), H[:, j].min(1); k = int(np.argmax(hi - lo))
            assert hi[k] > lo[k], (i, j)
            z[3 * m + p], z[3 * m + self.q + p] = phis[k], (lo[k] + hi[k]) / 2
        return z, N * (1 + 2 * room)


def save(prob, z, path):
    m, z = prob.m, prob.far_lines(z)
    out = {"problem": f"regular {prob.k}-gons of sides 1..{m} in the smallest {prob.box}", "n": m, "k": prob.k,
           "pieces": [[int(s), z[i], z[m + i], z[2 * m + i] % (2 * math.pi)] for i, s in enumerate(prob.sides)],
           "container": {"shape": prob.box, "size": prob.size(z)},
           "lines": [[i, j, z[3 * m + p], z[3 * m + prob.q + p]] for p, (i, j) in enumerate(prob.pairs)],
           "score": prob.size(z), "verified": False}
    path.write_text(json.dumps(out, indent=1))


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (FileNotFoundError, KeyError, ValueError): return math.inf


def run(n, minutes, rngseed=None, path=None, quiet=False, grid=None, k=3, box=None):
    rng = np.random.default_rng(rngseed)
    prob = Consec(n, k, box); path = path or path_for(k, prob.box, n)
    t0, best, bz, tries = time.time(), math.inf, None, 0
    end = t0 + minutes * 60
    if grid:
        z, S = prob.from_grid(grid, 1e-11)  # the lattice packing itself, every piece in place, so verify_exact.py can snap it
        if S < existing(path) - 1e-10: save(prob, z, path)
        bz, best = prob.descend(*prob.from_grid(grid), step=1e-6, minstep=1e-10, deadline=end)
        if not quiet: print(f"grid start: n={n} {best:.9f}", flush=True)
        if best < existing(path) - 1e-10: save(prob, bz, path)
    while time.time() < end:
        tries += 1
        if bz is None or rng.random() < 0.3: z, S = prob.random(rng)
        else:  # basin hop: move one piece somewhere random, or swap two
            z, m = bz.copy(), prob.m
            if m > 1 and rng.random() < 0.5:
                i, j = rng.choice(m, 2, replace=False)
                for o in (0, m): z[o + i], z[o + j] = z[o + j], z[o + i]
                moved = {i, j}
            else:
                i = int(rng.integers(m)); a = rng.uniform(0, 2 * math.pi)
                r = rng.uniform(0, best if prob.box == "circle" else best / (2 * math.tan(math.pi / prob.mc)))
                z[i], z[m + i], z[2 * m + i] = r * math.cos(a), r * math.sin(a), prob.turn(rng, 1)[0]
                moved = {i}
            z, S = prob.lines(z, moved), best * 1.03
        z, s = prob.descend(z, S, deadline=end)
        if s < best - 1e-10:
            best, bz = s, z
            if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: n={n} {s:.9f}", flush=True)
            if s < existing(path) - 1e-10: save(prob, z, path)
    if not quiet: print(f"done n={n} best {best:.9f} tries {tries} in {time.time() - t0:.0f}s", flush=True)
    return best


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    prob = Consec(3); rng = np.random.default_rng(1)
    z, S = prob.random(rng); S *= 0.3
    prob.activate(z[:3], z[3:6])
    f, g = prob.fg(z, S); e = 1e-6
    num = np.array([(prob.fg(z + e * np.eye(len(z))[i], S)[0] - prob.fg(z - e * np.eye(len(z))[i], S)[0]) / (2 * e) for i in range(len(z))])
    assert np.allclose(num, g, rtol=1e-4, atol=1e-6 * max(1, abs(g).max())), abs(num - g).max()
    b = run(1, 0.1, rngseed=0, path=tmp / "1.json", quiet=True)
    assert abs(b - 1) < 1e-6, b
    b = run(2, 0.3, rngseed=0, path=tmp / "2.json", quiet=True)
    assert abs(b - 3) < 1e-6, b
    b = run(2, 0.3, rngseed=0, path=tmp / "s2.json", quiet=True, k=4)
    assert abs(b - 3) < 1e-6, b  # squares 1 and 2 side by side in a square of side 3
    b = run(1, 0.1, rngseed=0, path=tmp / "h1.json", quiet=True, k=6, box="circle")
    assert abs(b - 1) < 1e-6, b  # a hexagon of side 1 has circumradius 1
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--rng", type=int)
    ap.add_argument("--grid", help="start from this packing of grid.py")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--box", help="container: the same polygon (default) or circle")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    run(a.n, a.minutes, a.rng, grid=json.load(open(a.grid)) if a.grid else None, k=a.k, box=a.box)
