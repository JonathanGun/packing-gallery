# Prove a stored packing of equal pieces in a star {n/2}, with interval arithmetic.
#   uv run -q --with mpmath python3 problems/star/verify.py data/star/*.json data/star-free/*.json   # check, then set score + verified
#   uv run -q --with mpmath python3 problems/star/verify.py --check data/star/*.json               # check only, change nothing
#   uv run -q --with mpmath python3 problems/star/verify.py --selftest <file>                        # broken copies of <file> must fail
# Piece [x, y, t]: a unit-side triangle, square or pentagon with vertices at angles t + pi/2 + 2 pi k/n and circumradius
# 1/(2 sin(pi/n)), or a disk of diameter 1 centred at (x, y) (a point padded by 0.5).
# Star: tips R (cos a, sin a) at a = pi/2 + 2 pi j/n, inner corners r (cos b, sin b) at b = a + pi/n. In data/star, r is
# R cos(2 pi/n)/cos(pi/n), computed here; in data/star-free, r is stored and must satisfy 0 < r <= R cos(pi/n).
# The star is its tip disk minus n notches, each the convex cone at an inner corner v through the tips T, T' beside it.
# A piece is in the star when every vertex is within R - pad of the centre and, per notch, a line through v with normal
# u = (cos phi, sin phi) has u.(T - v) >= 0, u.(T' - v) >= 0 (the cone is on its far side) and u.(w - v) + pad <= 0 for
# every vertex w of the piece. Pieces are convex, so each pair's line (phi, c) with every vertex of i at u.w + pad <= c
# and of j at u.w - pad >= c keeps them apart. Score: R for data/star, the area n R r sin(pi/n) for data/star-free.
# All JSON numbers are binary floats, read exactly; sin, cos, sqrt and pi are enclosed by mpmath.iv at 30 digits.
import copy, json, math, sys
from pathlib import Path
from mpmath import iv, mpf, ceil

iv.dps = 30
SIDES = {"triangle": 3, "square": 4, "pentagon": 5, "disk": 0}


def piece_verts(piece, x, y, t):
    n = SIDES[piece]
    if n == 0: return [(iv.mpf(x), iv.mpf(y))], iv.mpf(0.5)
    rho = 1 / (2 * iv.sin(iv.pi / n))
    return [(iv.mpf(x) + rho * iv.cos(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / n),
             iv.mpf(y) + rho * iv.sin(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / n)) for k in range(n)], iv.mpf(0)


def check_pieces(d):
    """Pieces are the right kind and count and pairwise apart; returns their interval vertices and padding."""
    piece, m = d["piece"], d["count"]
    assert piece in SIDES, piece
    assert isinstance(m, int) and m >= 1 and len(d["pieces"]) == m, f"count {m} but {len(d['pieces'])} pieces"
    W = [piece_verts(piece, *p)[0] for p in d["pieces"]]
    pad = piece_verts(piece, 0, 0, 0)[1]
    seen = set()
    for i, j, phi, c in d["lines"]:
        ux, uy, c = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi)), iv.mpf(c)
        for wx, wy in W[i]: assert (ux * wx + uy * wy + pad - c).b <= 0, f"piece {i} past line {i}-{j}"
        for wx, wy in W[j]: assert (ux * wx + uy * wy - pad - c).a >= 0, f"piece {j} past line {i}-{j}"
        seen.add((min(i, j), max(i, j)))
    assert seen == {(i, j) for i in range(m) for j in range(i + 1, m)}, "a pair has no separating line"
    return W, pad


def ceil9(x):
    s = float(ceil(mpf(x) * 10 ** 9) / 10 ** 9)
    return s if s >= x else float((ceil(mpf(x) * 10 ** 9) + 1) / 10 ** 9)


def check(d, free):
    """Raise unless the certificate holds; return a proven upper bound on the score."""
    W, pad = check_pieces(d)
    C = d["container"]
    assert C["shape"] == "star" and bool(C.get("free")) == free, "wrong container"
    n = C["n"]
    assert n in (5, 6, 7, 8), n
    R = iv.mpf(C["R"])
    r = iv.mpf(C["r"]) if free else R * iv.cos(2 * iv.pi / n) / iv.cos(iv.pi / n)
    assert r.a > 0 and (r - R * iv.cos(iv.pi / n)).b <= 0, "inner radius out of range"
    tips = [(R * iv.cos(iv.pi / 2 + 2 * iv.pi * j / n), R * iv.sin(iv.pi / 2 + 2 * iv.pi * j / n)) for j in range(n)]
    inner = [(r * iv.cos(iv.pi / 2 + (2 * j + 1) * iv.pi / n), r * iv.sin(iv.pi / 2 + (2 * j + 1) * iv.pi / n)) for j in range(n)]
    for P in W:
        for wx, wy in P: assert (iv.sqrt(wx * wx + wy * wy) + pad - R).b <= 0, "vertex outside the tip circle"
    seen = set()
    for i, j, phi in d["notches"]:
        ux, uy = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi))
        (vx, vy), T1, T2 = inner[j], tips[j], tips[(j + 1) % n]
        for tx, ty in (T1, T2): assert (ux * (tx - vx) + uy * (ty - vy)).a >= 0, f"notch line {i}-{j} cuts the notch"
        for wx, wy in W[i]: assert (ux * (wx - vx) + uy * (wy - vy) + pad).b <= 0, f"piece {i} in notch {j}"
        seen.add((i, j))
    assert seen == {(i, j) for i in range(len(W)) for j in range(n)}, "a piece and notch have no line"
    return mpf((n * R * r * iv.sin(iv.pi / n)).b) if free else mpf(R.b)


def finalize(path):
    d = json.loads(path.read_text())
    free = path.parent.name == "star-free"
    score = ceil9(check(d, free))
    if not free:  # r is shown only; check recomputes it from R
        n = d["container"]["n"]; d["container"]["R"], d["container"]["r"] = score, score * math.cos(2 * math.pi / n) / math.cos(math.pi / n)
    assert check(d, free) <= score  # a larger R holds the same pieces: the star grows about its centre
    d["container"]["size"], d["score"], d["verified"] = score, score, True
    path.write_text(json.dumps(d, indent=1))
    return score


def selftest(path):
    path = Path(path)
    d, free = json.loads(path.read_text()), path.parent.name == "star-free"
    check(d, free)
    n, m = d["container"]["n"], d["count"]
    bad = {}
    e = copy.deepcopy(d); e["pieces"].pop(); bad["missing piece"] = e
    e = copy.deepcopy(d); e["piece"] = "pentagon" if d["piece"] != "pentagon" else "square"; bad["wrong piece"] = e
    e = copy.deepcopy(d); e["container"]["R"] *= 0.999; e["container"]["r"] *= 0.999; bad["shrunk star"] = e
    e = copy.deepcopy(d); e["container"]["free"] = not free; bad["wrong category"] = e
    e = copy.deepcopy(d); e["notches"].pop(); bad["missing notch line"] = e
    if m > 1:
        e = copy.deepcopy(d); e["lines"].pop(); bad["missing line"] = e
        e = copy.deepcopy(d); e["pieces"][1][:2] = e["pieces"][0][:2]; bad["overlap"] = e
    e = copy.deepcopy(d); R, r = e["container"]["R"], e["container"]["r"]  # piece 0 alone, centred on the corner of notch 0
    a = math.pi / 2 + math.pi / n; rad = r
    e.update(count=1, pieces=[[rad * math.cos(a), rad * math.sin(a), 0.0]], lines=[], notches=[l for l in e["notches"] if l[0] == 0])
    bad["piece in a notch"] = e
    if free:
        e = copy.deepcopy(d); e["container"]["r"] = e["container"]["R"] * math.cos(math.pi / n) * 1.01; bad["inner radius past the n-gon"] = e
    for name, e in bad.items():
        try: check(e, free); print("ACCEPTED", name); sys.exit(1)
        except (AssertionError, IndexError, KeyError) as x: print("rejected", name, "-", str(x)[:50])
    print("selftest ok")


def main(finalize, check, argv):
    if argv[1] == "--selftest": selftest(argv[2]); sys.exit()
    only = "--check" in argv
    bad = 0
    for f in [Path(a) for a in argv[1:] if a != "--check"]:
        try:
            if only:
                d = json.loads(f.read_text()); check(d, f.parent.name.endswith("-free"))
                assert d["verified"] and d["score"] == d["container"]["size"]
                print(f"ok  {f.parent.name}/{f.name}  {d['score']:.9f}")
            else:
                print(f"ok  {f.parent.name}/{f.name}  {finalize(f):.9f}")
        except (AssertionError, KeyError, IndexError) as e:
            bad += 1; print(f"BAD {f.parent.name}/{f.name}: {e}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__": main(finalize, check, sys.argv)
