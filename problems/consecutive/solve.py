# Consecutive triangles: equilateral triangles of sides 1, 2, ..., n in the smallest equilateral triangle. Score = its side.
#   uv run -q --with numpy --with scipy python3 problems/consecutive/solve.py 8 --minutes 3
#   uv run -q --with numpy --with scipy python3 problems/consecutive/solve.py --selftest
# The machinery of problems/mixed/solve.py: per piece (x, y, theta), per pair a separating line, squared hinges, L-BFGS-B
# repairs while the container shrinks, basin hopping between tries. The container is upright with its centroid at the
# origin; half the random starts put every piece upright or inverted.
# Writes data/consecutive/tri-<n>.json only when it beats what is there. problems/consecutive/verify.py proves and finalizes it.
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("mixed_solve", HERE.parents[1] / "mixed" / "solve.py")
mixed = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mixed)
OUT = HERE.parents[2] / "data" / "consecutive"
SQ3 = math.sqrt(3)


class Consec(mixed.Pruned):
    def __init__(self, n):
        super().__init__([3] * n, "triangle")  # side 1 pieces, then scaled to sides 1..n
        self.sides = np.arange(1, n + 1, dtype=float)
        self.off = self.off * self.sides[self.own][:, None]
        self.rho = self.sides / SQ3

    def random(self, rng):
        m = self.m
        L = 1.2 * math.sqrt(SQ3 / 4 * (self.sides ** 2).sum())
        z = np.zeros(3 * m + 2 * self.q)
        z[:2 * m] = rng.uniform(-L / 2, L / 2, 2 * m)
        z[2 * m:3 * m] = rng.choice([0, math.pi], m) if rng.random() < 0.5 else rng.uniform(0, 2 * math.pi, m)
        return self.lines(z), 2 * SQ3 * (L / math.sqrt(2) + self.rho.max())


def save(prob, z, path):
    m, z = prob.m, prob.far_lines(z)
    out = {"problem": f"equilateral triangles of sides 1..{m} in an equilateral triangle", "n": m,
           "pieces": [[int(s), z[i], z[m + i], z[2 * m + i] % (2 * math.pi)] for i, s in enumerate(prob.sides)],
           "container": {"shape": "triangle", "size": prob.size(z)},
           "lines": [[i, j, z[3 * m + p], z[3 * m + prob.q + p]] for p, (i, j) in enumerate(prob.pairs)],
           "score": prob.size(z), "verified": False}
    path.write_text(json.dumps(out, indent=1))


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (FileNotFoundError, KeyError, ValueError): return math.inf


def run(n, minutes, rngseed=None, path=None, quiet=False):
    rng = np.random.default_rng(rngseed)
    prob, path = Consec(n), path or OUT / f"tri-{n}.json"
    t0, best, bz, tries = time.time(), math.inf, None, 0
    end = t0 + minutes * 60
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
                i = int(rng.integers(m)); a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0, best / (2 * SQ3))
                z[i], z[m + i], z[2 * m + i] = r * math.cos(a), r * math.sin(a), rng.choice([0, math.pi])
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
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--rng", type=int)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    run(a.n, a.minutes, a.rng)
