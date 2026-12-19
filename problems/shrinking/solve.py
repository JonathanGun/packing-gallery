# Shrinking polygons: regular k-gons of sides 1, 0.9, 0.9^2, ..., 0.9^(n-1) in the smallest regular k-gon. Score = its side.
#   uv run -q --with numpy --with scipy python3 problems/shrinking/solve.py 4 12 --minutes 1
#   uv run -q --with numpy --with scipy python3 problems/shrinking/solve.py --trim     # n = the n + 1 packing less its smallest piece
#   uv run -q --with numpy --with scipy python3 problems/shrinking/solve.py --selftest
# The machinery of problems/consecutive/solve.py (and so of problems/mixed/solve.py): per piece (x, y, theta), per pair a
# separating line, squared hinges, L-BFGS-B repairs while the container shrinks, random starts and basin hops. The
# container is a regular k-gon with a flat base, centred at the origin: mixed's triangle container with k normals.
# Writes data/shrinking/<k>-<n>.json (or --out) only when it beats what is there. problems/shrinking/verify.py proves it.
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("mixed_solve", HERE.parents[1] / "mixed" / "solve.py")
mixed = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mixed)
OUT = HERE.parents[2] / "data" / "shrinking"
RATIO = 0.9


def existing(path):
    try: return json.loads(path.read_text())["score"]
    except (FileNotFoundError, KeyError, ValueError): return math.inf


class Shrink(mixed.Pruned):
    def __init__(self, k, n):
        # ponytail: mixed's "triangle" container reads module globals TRI (outward normals) and SQ3 (side / (2 inradius));
        # setting them to the k-gon's makes it a k-gon container. One k per process at a time.
        mixed.TRI = [(math.cos(-math.pi / 2 + 2 * math.pi * j / k), math.sin(-math.pi / 2 + 2 * math.pi * j / k)) for j in range(k)]
        mixed.SQ3 = math.tan(math.pi / k)
        super().__init__([k] * n, "triangle")  # side 1 pieces, then scaled
        self.k, self.sides = k, RATIO ** np.arange(n)
        self.off = self.off * self.sides[self.own][:, None]
        self.rho = self.rho * self.sides
        self.t2 = 2 * math.tan(math.pi / k)  # container side per unit of inradius

    def turn(self, rng, m): return rng.integers(2 * self.k, size=m) * math.pi / self.k  # aligned with the container or flipped

    def random(self, rng):
        m = self.m
        L = 1.2 * math.sqrt((mixed.area(self.k) * self.sides ** 2).sum())
        z = np.zeros(3 * m + 2 * self.q)
        z[:2 * m] = rng.uniform(-L / 2, L / 2, 2 * m)
        z[2 * m:3 * m] = self.turn(rng, m) if rng.random() < 0.5 else rng.uniform(0, 2 * math.pi, m)
        return self.lines(z), self.t2 * (L / math.sqrt(2) + self.rho.max())


def save(prob, z, path):
    m, z = prob.m, prob.far_lines(z)
    out = {"problem": f"regular {prob.k}-gons of sides 0.9^i, i = 0..{m - 1}, in a regular {prob.k}-gon", "k": prob.k, "n": m, "ratio": RATIO,
           "pieces": [[prob.k, z[i], z[m + i], z[2 * m + i] % (2 * math.pi)] for i in range(m)],
           "container": {"shape": f"gon{prob.k}", "size": prob.size(z)},
           "lines": [[i, j, z[3 * m + p], z[3 * m + prob.q + p]] for p, (i, j) in enumerate(prob.pairs)],
           "score": prob.size(z), "verified": False}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


def load(prob, d):
    """The solver's z for a stored packing (poses and its separating lines)."""
    m = prob.m
    z = np.zeros(3 * m + 2 * prob.q)
    for i, (_, x, y, t) in enumerate(d["pieces"]): z[i], z[m + i], z[2 * m + i] = x, y, t
    idx = {pq: p for p, pq in enumerate(prob.pairs)}
    for i, j, phi, c in d["lines"]: z[3 * m + idx[(i, j)]], z[3 * m + prob.q + idx[(i, j)]] = phi, c
    return z


def run(k, n, minutes, rngseed=None, path=None, quiet=False, warm=False):
    rng = np.random.default_rng(rngseed)
    prob, path = Shrink(k, n), path or OUT / f"{k}-{n}.json"
    t0, best, bz, tries = time.time(), math.inf, None, 0
    if warm and path.exists():  # hop from the record: its own (re-relaxed) side is the bar
        z = load(prob, json.loads(path.read_text()))
        bz, best = prob.descend(z, existing(path) * (1 + 1e-6))
        bz, best = (bz, best) if best < existing(path) else (z, existing(path))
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
                i = int(rng.integers(m)); a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0, best / prob.t2)
                z[i], z[m + i], z[2 * m + i] = r * math.cos(a), r * math.sin(a), prob.turn(rng, 1)[0]
                moved = {i}
            z, S = prob.lines(z, moved), best * 1.03
        z, s = prob.descend(z, S, deadline=end)
        if s < best - 1e-10:
            best, bz = s, z
            if not quiet: print(f"{time.time() - t0:7.1f}s try {tries}: k={k} n={n} {s:.9f}", flush=True)
            if s < existing(path) - 1e-10: save(prob, z, path)
    if not quiet: print(f"done k={k} n={n} best {best:.9f} tries {tries} in {time.time() - t0:.0f}s", flush=True)
    return best


def insert(k, n, tries=200, rngseed=0, folder=OUT, quiet=False):
    """Monotonicity upward: the n - 1 packing plus the smallest piece dropped at random spots, then shrunk; saved when it
    beats the n record."""
    small, path = folder / f"{k}-{n - 1}.json", folder / f"{k}-{n}.json"
    if not small.exists(): return math.inf
    rng, prob = np.random.default_rng(rngseed), Shrink(k, n)
    d = json.loads(small.read_text())
    S0, m, best = d["score"], n, existing(path)
    base = load(prob, d)  # the n - 1 pieces and their lines; the new piece's slots are filled below
    for _ in range(tries):
        z = base.copy()
        a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0, S0 / prob.t2)
        z[m - 1], z[2 * m - 1], z[3 * m - 1] = r * math.cos(a), r * math.sin(a), rng.uniform(0, 2 * math.pi)
        z = prob.lines(z, {m - 1})
        z, ok = prob.repair(z, S0 * (1 + 1e-7))
        if not ok: continue
        z, s = prob.descend(z, S0 * (1 + 1e-7))
        if s < best - 1e-10:
            best = s; save(prob, z, path)
            if not quiet: print(f"{k}-{n}: {s:.9f} from {n - 1} ({S0:.9f})", flush=True)
            break
    return best


def trim(folder=OUT):
    """Monotonicity: where n + 1 scores below n, the n + 1 packing less its last (smallest) piece; the container stays."""
    for k in (3, 4, 5, 6):
        for n in range(19, 0, -1):
            big, small = folder / f"{k}-{n + 1}.json", folder / f"{k}-{n}.json"
            if not big.exists() or existing(big) >= existing(small): continue
            d = json.loads(big.read_text())
            print(f"{k}-{n}: {existing(small):.9f} -> {d['score']:.9f} from {n + 1}")
            d.update(n=n, pieces=d["pieces"][:n], lines=[l for l in d["lines"] if l[1] < n], verified=False, trimmed=f"from {n + 1}",
                     problem=f"regular {k}-gons of sides 0.9^i, i = 0..{n - 1}, in a regular {k}-gon")
            small.write_text(json.dumps(d, indent=1))


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    prob = Shrink(5, 3); rng = np.random.default_rng(1)
    z, S = prob.random(rng); S *= 0.3
    prob.activate(z[:3], z[3:6])
    f, g = prob.fg(z, S); e = 1e-6
    num = np.array([(prob.fg(z + e * np.eye(len(z))[i], S)[0] - prob.fg(z - e * np.eye(len(z))[i], S)[0]) / (2 * e) for i in range(len(z))])
    assert np.allclose(num, g, rtol=1e-4, atol=1e-6 * max(1, abs(g).max())), abs(num - g).max()
    for k in (3, 4, 5, 6):
        b = run(k, 1, 0.05, rngseed=0, path=tmp / f"{k}-1.json", quiet=True)
        assert abs(b - 1) < 1e-6, (k, b)
    b = run(4, 2, 0.2, rngseed=0, path=tmp / "4-2.json", quiet=True)
    assert abs(b - 1.9) < 1e-6, b  # unit square and 0.9 square side by side
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("k", nargs="?", type=int)
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--minutes", type=float, default=1)
    ap.add_argument("--rng", type=int)
    ap.add_argument("--out", type=Path, help="file to write instead of data/shrinking/<k>-<n>.json")
    ap.add_argument("--trim", action="store_true")
    ap.add_argument("--insert", action="store_true", help="n = the n - 1 packing plus the smallest piece, for every k and n")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest(); sys.exit()
    if a.trim: trim(); sys.exit()
    if a.insert:
        for k in (3, 4, 5, 6):
            for n in range(2, 21): insert(k, n)
        sys.exit()
    run(a.k, a.n, a.minutes, a.rng, a.out)
