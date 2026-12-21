# Prove a stored packing of regular k-gons of sides 1..n (k from the file, 3 if absent) in a regular polygon or a circle,
# with interval arithmetic.
#   uv run -q --with mpmath python3 problems/consecutive/verify.py data/consecutive/*.json          # check, then set score + verified
#   uv run -q --with mpmath python3 problems/consecutive/verify.py --check data/consecutive/*.json  # check only, change nothing
#   uv run -q --with mpmath python3 problems/consecutive/verify.py --selftest <file>                 # broken copies of <file> must fail
# Piece [s, x, y, t]: side s, centre (x, y), vertices at angles t + pi/2 + 2 pi j / k, circumradius s / (2 sin(pi/k)).
# A polygon container (m corners) has side S and its centre at the origin: its outward normals u point at -90 + 360 j / m
# degrees and it holds w exactly when u.w <= S / (2 tan(pi/m)) for all m. A circle container of radius S holds w when |w| <= S. Pieces are convex, so it is enough that each pair's line
# (phi, c) has every vertex of i at u.w <= c and of j at u.w >= c, and every vertex is in the container.
# All JSON numbers are binary floats, read exactly; sin, cos, sqrt and pi are enclosed by mpmath.iv at 30 digits.
import copy, json, sys
from pathlib import Path
from mpmath import iv, mpf, ceil

iv.dps = 30
CORNERS = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6}


def normals(m): return [(iv.cos(-iv.pi / 2 + 2 * iv.pi * j / m), iv.sin(-iv.pi / 2 + 2 * iv.pi * j / m)) for j in range(m)]


def vertices(s, x, y, t, k=3):
    rho = iv.mpf(s) / (2 * iv.sin(iv.pi / k))
    return [(iv.mpf(x) + rho * iv.cos(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * j / k),
             iv.mpf(y) + rho * iv.sin(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * j / k)) for j in range(k)]


def check(d, contain=True):
    """Raise unless the certificate holds at the stored size; return a proven upper bound on the tight side."""
    n = d["n"]
    assert isinstance(n, int) and n >= 1, n
    assert [p[0] for p in d["pieces"]] == list(range(1, n + 1)), f"pieces must have sides 1..{n}: {[p[0] for p in d['pieces']]}"
    shape, k = d["container"]["shape"], d.get("k", 3)
    assert shape == "circle" or shape in CORNERS, shape
    assert k in (3, 4, 5, 6), k
    W = [vertices(*p, k) for p in d["pieces"]]
    seen = set()
    for i, j, phi, c in d["lines"]:
        ux, uy, c = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi)), iv.mpf(c)
        for (wx, wy) in W[i]: assert (ux * wx + uy * wy - c).b <= 0, f"vertex of {i} past line {i}-{j}"
        for (wx, wy) in W[j]: assert (ux * wx + uy * wy - c).a >= 0, f"vertex of {j} past line {i}-{j}"
        seen.add((min(i, j), max(i, j)))
    assert seen == {(i, j) for i in range(n) for j in range(i + 1, n)}, "a pair has no separating line"
    S = iv.mpf(d["container"]["size"])
    ub = mpf(0)
    reach = (lambda wx, wy: [iv.sqrt(wx * wx + wy * wy)]) if shape == "circle" else (
        lambda wx, wy, N=normals(CORNERS[shape]), t=2 * iv.tan(iv.pi / CORNERS[shape]): [(ux * wx + uy * wy) * t for ux, uy in N])
    for P in W:
        for wx, wy in P:
            for r in reach(wx, wy):  # the container size this vertex needs
                assert not contain or (r - S).b <= 0, "vertex outside the container"
                ub = max(ub, mpf(r.b))
    return ub


def finalize(path):
    """Round the tight side up at 1e-9, store it as size and score, and prove the packing at that size."""
    d = json.loads(path.read_text())
    ub = check(d, contain=False) + mpf(10) ** -12  # slack: a vertex exactly on the container must still prove
    score = float(ceil(ub * 10 ** 9) / 10 ** 9)
    if score < ub: score = float((ceil(ub * 10 ** 9) + 1) / 10 ** 9)
    d["container"]["size"], d["score"], d["verified"] = score, score, True
    check(d)
    path.write_text(json.dumps(d, indent=1))
    return score


def selftest(path):
    d = json.loads(Path(path).read_text())
    check(d)
    n = d["n"]
    def drop(o):
        e = copy.deepcopy(d); e["pieces"].pop(o); e["n"] = n - 1
        e["lines"] = [[i - (i > o), j - (j > o), a, c] for i, j, a, c in e["lines"] if o not in (i, j)]; return e
    bad = {}
    e = copy.deepcopy(d); e["pieces"][0][0] = 2; bad["wrong side"] = e
    e = copy.deepcopy(d); e["pieces"].pop(); bad["missing piece"] = e
    bad["missing largest, n lowered"] = drop(n - 2)  # sides then skip one: 1..n-2, n
    e = copy.deepcopy(d); e["container"]["size"] *= 0.999; bad["shrunk container"] = e
    e = copy.deepcopy(d); e["pieces"][1][1:3] = e["pieces"][2][1:3]; bad["overlap"] = e
    e = copy.deepcopy(d); e["lines"].pop(); bad["missing line"] = e
    e = copy.deepcopy(d); e["container"]["shape"] = "ellipse"; bad["wrong container"] = e
    e = copy.deepcopy(d); e["k"] = d.get("k", 3) + 1; bad["wrong piece"] = e
    e = copy.deepcopy(d); e["pieces"][-1][3] += 0.3; bad["largest turned"] = e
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
