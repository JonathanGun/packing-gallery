# Prove a stored packing of equilateral triangles of sides 1..n in an equilateral triangle, with interval arithmetic.
#   uv run -q --with mpmath python3 problems/consecutive/verify.py data/consecutive/*.json          # check, then set score + verified
#   uv run -q --with mpmath python3 problems/consecutive/verify.py --check data/consecutive/*.json  # check only, change nothing
#   uv run -q --with mpmath python3 problems/consecutive/verify.py --selftest <file>                 # broken copies of <file> must fail
# Piece [s, x, y, t]: side s, centroid (x, y), vertices at angles t + pi/2 + 2 pi k / 3, circumradius s / sqrt 3.
# The container is upright with side S and centroid at the origin: its outward normals u point at -90, 30 and 150 degrees and
# it holds w exactly when u.w <= S / (2 sqrt 3) for all three. Pieces are convex, so it is enough that each pair's line
# (phi, c) has every vertex of i at u.w <= c and of j at u.w >= c, and every vertex is in the container.
# All JSON numbers are binary floats, read exactly; sin, cos, sqrt and pi are enclosed by mpmath.iv at 30 digits.
import copy, json, sys
from pathlib import Path
from mpmath import iv, mpf, ceil

iv.dps = 30
NORMALS = [(iv.cos(a), iv.sin(a)) for a in (-iv.pi / 2, iv.pi / 6, 5 * iv.pi / 6)]


def vertices(s, x, y, t):
    rho = iv.mpf(s) / iv.sqrt(3)
    return [(iv.mpf(x) + rho * iv.cos(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / 3),
             iv.mpf(y) + rho * iv.sin(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / 3)) for k in range(3)]


def check(d, contain=True):
    """Raise unless the certificate holds at the stored size; return a proven upper bound on the tight side."""
    n = d["n"]
    assert isinstance(n, int) and n >= 1, n
    assert [p[0] for p in d["pieces"]] == list(range(1, n + 1)), f"pieces must have sides 1..{n}: {[p[0] for p in d['pieces']]}"
    assert d["container"]["shape"] == "triangle", d["container"]["shape"]
    W = [vertices(*p) for p in d["pieces"]]
    seen = set()
    for i, j, phi, c in d["lines"]:
        ux, uy, c = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi)), iv.mpf(c)
        for (wx, wy) in W[i]: assert (ux * wx + uy * wy - c).b <= 0, f"vertex of {i} past line {i}-{j}"
        for (wx, wy) in W[j]: assert (ux * wx + uy * wy - c).a >= 0, f"vertex of {j} past line {i}-{j}"
        seen.add((min(i, j), max(i, j)))
    assert seen == {(i, j) for i in range(n) for j in range(i + 1, n)}, "a pair has no separating line"
    S = iv.mpf(d["container"]["size"])
    ub = mpf(0)
    for P in W:
        for wx, wy in P:
            for ux, uy in NORMALS:
                h = ux * wx + uy * wy
                assert not contain or (h * 2 * iv.sqrt(3) - S).b <= 0, "vertex outside the container"
                ub = max(ub, mpf((h * 2 * iv.sqrt(3)).b))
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
    e = copy.deepcopy(d); e["container"]["shape"] = "square"; bad["wrong container"] = e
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
