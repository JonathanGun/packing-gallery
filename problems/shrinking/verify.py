# Prove a stored packing of regular k-gons of sides 0.9^i (i = 0..n-1) in a regular k-gon, with interval arithmetic.
#   uv run -q --with mpmath python3 problems/shrinking/verify.py data/shrinking/*.json          # check, then set score + verified
#   uv run -q --with mpmath python3 problems/shrinking/verify.py --check data/shrinking/*.json  # check only, change nothing
#   uv run -q --with mpmath python3 problems/shrinking/verify.py --selftest <file>              # broken copies of <file> must fail
# As problems/consecutive/verify.py, for k-gons. Piece i is [k, x, y, t]: side exactly (9/10)^i, centre (x, y), vertices at
# angles t + pi/2 + 2 pi j / k, circumradius side / (2 sin(pi/k)). The container has side S, a flat base and its centre at
# the origin: outward normals u at -pi/2 + 2 pi j / k, and it holds w exactly when u.w <= S / (2 tan(pi/k)) for all k.
# Each pair's line (phi, c) must have every vertex of i at u.w <= c and of j at u.w >= c.
import copy, json, sys
from pathlib import Path
from mpmath import iv, mpf, ceil

iv.dps = 30


def vertices(k, i, x, y, t):
    rho = (iv.mpf(9) / 10) ** i / (2 * iv.sin(iv.pi / k))
    return [(iv.mpf(x) + rho * iv.cos(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * j / k),
             iv.mpf(y) + rho * iv.sin(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * j / k)) for j in range(k)]


def check(d, contain=True):
    """Raise unless the certificate holds at the stored size; return a proven upper bound on the tight side."""
    n, k = d["n"], d["k"]
    assert isinstance(n, int) and n >= 1 and k in (3, 4, 5, 6), (k, n)
    assert d["ratio"] == 0.9 and len(d["pieces"]) == n and all(p[0] == k for p in d["pieces"]), "pieces must be n k-gons, ratio 0.9"
    assert d["container"]["shape"] == f"gon{k}", d["container"]["shape"]
    W = [vertices(k, i, *p[1:]) for i, p in enumerate(d["pieces"])]
    seen = set()
    for i, j, phi, c in d["lines"]:
        ux, uy, c = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi)), iv.mpf(c)
        for (wx, wy) in W[i]: assert (ux * wx + uy * wy - c).b <= 0, f"vertex of {i} past line {i}-{j}"
        for (wx, wy) in W[j]: assert (ux * wx + uy * wy - c).a >= 0, f"vertex of {j} past line {i}-{j}"
        seen.add((min(i, j), max(i, j)))
    assert seen == {(i, j) for i in range(n) for j in range(i + 1, n)}, "a pair has no separating line"
    S, t2 = iv.mpf(d["container"]["size"]), 2 * iv.tan(iv.pi / k)
    normals = [(iv.cos(-iv.pi / 2 + 2 * iv.pi * j / k), iv.sin(-iv.pi / 2 + 2 * iv.pi * j / k)) for j in range(k)]
    ub = mpf(0)
    for P in W:
        for wx, wy in P:
            for ux, uy in normals:
                h = (ux * wx + uy * wy) * t2
                assert not contain or (h - S).b <= 0, "vertex outside the container"
                ub = max(ub, mpf(h.b))
    return ub


def finalize(path):
    """Round the tight side up at 1e-9, store it as size and score, and prove the packing at that size."""
    d = json.loads(path.read_text())
    ub = check(d, contain=False) + mpf(10) ** -12
    score = float(ceil(ub * 10 ** 9) / 10 ** 9)
    if score < ub: score = float((ceil(ub * 10 ** 9) + 1) / 10 ** 9)
    d["container"]["size"], d["score"], d["verified"] = score, score, True
    check(d)
    path.write_text(json.dumps(d, indent=1))
    return score


def selftest(path):
    d = json.loads(Path(path).read_text())
    check(d)
    bad = {}
    e = copy.deepcopy(d); e["pieces"][0][0] = d["k"] + 1; bad["wrong shape"] = e
    e = copy.deepcopy(d); e["pieces"].pop(); bad["missing piece"] = e
    e = copy.deepcopy(d); e["pieces"] = e["pieces"][::-1]; bad["sizes reversed"] = e
    e = copy.deepcopy(d); e["ratio"] = 0.8; bad["other ratio"] = e
    e = copy.deepcopy(d); e["container"]["size"] *= 0.999; bad["shrunk container"] = e
    e = copy.deepcopy(d); e["pieces"][1][1:3] = e["pieces"][2][1:3]; bad["overlap"] = e
    e = copy.deepcopy(d); e["lines"].pop(); bad["missing line"] = e
    e = copy.deepcopy(d); e["container"]["shape"] = "gon7"; bad["wrong container"] = e
    e = copy.deepcopy(d); e["pieces"][0][3] += 0.3; bad["largest turned"] = e
    for name, e in bad.items():
        try: check(e); print("ACCEPTED", name); sys.exit(1)
        except (AssertionError, IndexError) as x: print("rejected", name, "-", str(x)[:50])
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest(sys.argv[2]); sys.exit()
    only = "--check" in sys.argv
    bad = 0
    for f in [Path(a) for a in sys.argv[1:] if a != "--check"]:
        try:
            if only:
                d = json.loads(f.read_text()); check(d)
                assert d["verified"] and d["score"] == d["container"]["size"]
                print(f"ok  {f.name}  {d['score']:.9f}")
            else:
                print(f"ok  {f.name}  {finalize(f):.9f}")
        except AssertionError as e:
            bad += 1; print(f"BAD {f.name}: {e}")
    sys.exit(1 if bad else 0)
