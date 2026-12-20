# Prove a symmetric packing: problems/mixed/verify.py's certificate (every pair has a separating line, every vertex is
# in the circle, in mpmath intervals), for n copies of one N-gon (or c k each of triangles to hexagons of
# circumradius 1, "N": null), plus a float check that the vertex set maps onto
# itself under the stated mirror (x -> -x), rotation by 2 pi / k about the centre, or both (dihedral "dk").
#   uv run -q --with mpmath python3 problems/symmetric/verify.py [--check] data/symmetric/*.json
import importlib.util, json, math, sys
from multiprocessing import Pool
from pathlib import Path
from mpmath import iv, mpf

_spec = importlib.util.spec_from_file_location("mixed_verify", Path(__file__).parents[1] / "mixed" / "verify.py")
mv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mv)
iv.dps = 30


def symmetric(d, tol=1e-9):
    """Vertices, in floats, map onto vertices under the symmetry."""
    V = [(float(x.mid), float(y.mid)) for p in d["pieces"] for x, y in mv.vertices(*p, d.get("unit", "side"))]
    fs = []
    if d["sym"] in ("m",) or d["sym"][0] == "d": fs.append(lambda x, y: (-x, y))
    if d["sym"] != "m":
        a = 2 * math.pi / int(d["sym"][1:]); c, s = math.cos(a), math.sin(a)
        fs.append(lambda x, y: (c * x - s * y, s * x + c * y))
    return all(min(math.hypot(u - X, v - Y) for X, Y in V) < tol for f in fs for u, v in (f(x, y) for x, y in V))


def check(d):
    """Raise unless the packing is proven in its circle and symmetric; return a proven upper bound on its diameter."""
    N, n, ps = d["N"], d["n"], d["pieces"]
    assert d["sym"] in ("m", "c2", "c3", "c4", "c5", "c6", "d2", "d3", "d4", "d5", "d6") and len(ps) == n, (d["sym"], N, n)
    if N is None:  # mixed: c k each of triangles to hexagons, circumradius 1, k mirrors
        each = d["c"] * int(d["sym"][1:])
        assert d["sym"][0] == "d" and d["unit"] == "r1" and sorted(p[0] for p in ps) == sorted(list(range(3, 7)) * each), "wrong piece set"
    else: assert all(p[0] == N >= 3 for p in ps) and d.get("unit", "side") == "side", (N, n)
    assert d["container"]["shape"] == "circle" and d["score"] == 2 * d["container"]["size"]
    W = [mv.vertices(*p, d.get("unit", "side")) for p in ps]
    seen = set()
    for i, j, phi, c in d["lines"]:
        ux, uy, c = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi)), iv.mpf(c)
        for wx, wy in W[i]: assert (ux * wx + uy * wy - c).b <= 0, f"vertex of {i} past line {i}-{j}"
        for wx, wy in W[j]: assert (ux * wx + uy * wy - c).a >= 0, f"vertex of {j} past line {i}-{j}"
        seen.add((min(i, j), max(i, j)))
    assert seen == {(i, j) for i in range(n) for j in range(i + 1, n)}, "a pair has no separating line"
    S, ub = iv.mpf(d["container"]["size"]), mpf(0)
    for P in W:
        for wx, wy in P:
            r2 = wx * wx + wy * wy
            assert r2.b <= (S * S).a, "vertex outside circle"
            ub = max(ub, mpf(iv.sqrt(r2).b))
    assert symmetric(d), f"not {d['sym']} symmetric"
    return float(2 * ub)


def run(f, write=False):
    """Prove one file; with write, mark it verified (the gallery shows verified records only)."""
    try:
        d = json.loads(Path(f).read_text())
        ub = check(d)
        if write and not d.get("verified"): d["verified"] = True; Path(f).write_text(json.dumps(d))
        return True, f"ok  {Path(f).name}  {d['score']:.12f}  proven at {ub:.12f}"
    except AssertionError as e:
        return False, f"BAD {Path(f).name}: {e}"

if __name__ == "__main__":
    files = [a for a in sys.argv[1:] if a != "--check"]  # --check proves only; without it, proven files are marked verified
    with Pool() as pool:
        results = pool.starmap(run, [(f, "--check" not in sys.argv) for f in files], chunksize=4)
    for _, line in results: print(line)
    bad = sum(not ok for ok, _ in results)
    print(f"{len(files) - bad} ok, {bad} bad")
    sys.exit(1 if bad else 0)
