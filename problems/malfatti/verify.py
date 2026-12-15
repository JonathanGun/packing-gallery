# Prove a stored Malfatti-star packing (pieces of any sizes in the regular star {n/2}, tip radius 1), with interval arithmetic.
#   uv run -q --with mpmath python3 problems/malfatti/verify.py data/malfatti/*.json data/malfatti/greedy/*.json  # check, then set score + verified
#   uv run -q --with mpmath python3 problems/malfatti/verify.py --check data/malfatti/*.json                    # check only, change nothing
#   uv run -q --with mpmath python3 problems/malfatti/verify.py --selftest <file>                                # broken copies of <file> must fail
# As problems/star/verify.py with sizes: piece [x, y, t, s] is a regular polygon of side s (vertices at angles
# t + pi/2 + 2 pi k/n, circumradius s/(2 sin(pi/n))) or a disk of diameter s (a point padded by s/2). The star has R = 1
# and r = cos(2 pi/n)/cos(pi/n), computed here. Score: the covered fraction, sum of piece areas over n R r sin(pi/n),
# proven from below and stored rounded down at 1e-9.
# All JSON numbers are binary floats, read exactly; sin, cos, tan, sqrt and pi are enclosed by mpmath.iv at 30 digits.
import copy, json, math, sys
from pathlib import Path
from mpmath import iv, mpf, floor

iv.dps = 30
SIDES = {"triangle": 3, "square": 4, "pentagon": 5, "disk": 0}


def piece(kind, x, y, t, s):
    """Interval vertices, padding and area of one piece."""
    n, s = SIDES[kind], iv.mpf(s)
    if n == 0: return [(iv.mpf(x), iv.mpf(y))], s / 2, iv.pi * s * s / 4
    rho = s / (2 * iv.sin(iv.pi / n))
    return [(iv.mpf(x) + rho * iv.cos(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / n),
             iv.mpf(y) + rho * iv.sin(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / n)) for k in range(n)], iv.mpf(0), n * s * s / (4 * iv.tan(iv.pi / n))


def check(d):
    """Raise unless the certificate holds; return a proven lower bound on the covered fraction."""
    kind, m, C = d["piece"], d["count"], d["container"]
    assert kind in SIDES, kind
    assert isinstance(m, int) and m >= 1 and len(d["pieces"]) == m, f"count {m} but {len(d['pieces'])} pieces"
    assert C["shape"] == "star" and C["R"] == 1 and C["n"] in (5, 6, 7, 8), "wrong container"
    assert all(p[3] > 0 for p in d["pieces"]), "a piece of size 0"
    n = C["n"]
    Ps = [piece(kind, *p) for p in d["pieces"]]
    W, pad = [p[0] for p in Ps], [p[1] for p in Ps]
    seen = set()
    for i, j, phi, c in d["lines"]:
        ux, uy, c = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi)), iv.mpf(c)
        for wx, wy in W[i]: assert (ux * wx + uy * wy + pad[i] - c).b <= 0, f"piece {i} past line {i}-{j}"
        for wx, wy in W[j]: assert (ux * wx + uy * wy - pad[j] - c).a >= 0, f"piece {j} past line {i}-{j}"
        seen.add((min(i, j), max(i, j)))
    assert seen == {(i, j) for i in range(m) for j in range(i + 1, m)}, "a pair has no separating line"
    R = iv.mpf(1)
    r = R * iv.cos(2 * iv.pi / n) / iv.cos(iv.pi / n)
    tips = [(R * iv.cos(iv.pi / 2 + 2 * iv.pi * j / n), R * iv.sin(iv.pi / 2 + 2 * iv.pi * j / n)) for j in range(n)]
    inner = [(r * iv.cos(iv.pi / 2 + (2 * j + 1) * iv.pi / n), r * iv.sin(iv.pi / 2 + (2 * j + 1) * iv.pi / n)) for j in range(n)]
    for P, p in zip(W, pad):
        for wx, wy in P: assert (iv.sqrt(wx * wx + wy * wy) + p - R).b <= 0, "vertex outside the tip circle"
    seen = set()
    for i, j, phi in d["notches"]:
        ux, uy = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi))
        (vx, vy), T1, T2 = inner[j], tips[j], tips[(j + 1) % n]
        for tx, ty in (T1, T2): assert (ux * (tx - vx) + uy * (ty - vy)).a >= 0, f"notch line {i}-{j} cuts the notch"
        for wx, wy in W[i]: assert (ux * (wx - vx) + uy * (wy - vy) + pad[i]).b <= 0, f"piece {i} in notch {j}"
        seen.add((i, j))
    assert seen == {(i, j) for i in range(m) for j in range(n)}, "a piece and notch have no line"
    return mpf((sum((p[2] for p in Ps), iv.mpf(0)) / (n * R * r * iv.sin(iv.pi / n))).a)


def floor9(x):
    s = float(floor(mpf(x) * 10 ** 9) / 10 ** 9)
    return s if s <= x else float((floor(mpf(x) * 10 ** 9) - 1) / 10 ** 9)


def finalize(path):
    d = json.loads(path.read_text())
    d["score"], d["verified"] = floor9(check(d)), True
    path.write_text(json.dumps(d, indent=1))
    return d["score"]


def selftest(path):
    d = json.loads(Path(path).read_text())
    check(d)
    n, m = d["container"]["n"], d["count"]
    bad = {}
    e = copy.deepcopy(d); e["pieces"].pop(); bad["missing piece"] = e
    e = copy.deepcopy(d); e["piece"] = "pentagon" if d["piece"] != "pentagon" else "square"; bad["wrong piece"] = e
    e = copy.deepcopy(d); e["pieces"][0][3] *= 1.01; bad["largest grown"] = e
    e = copy.deepcopy(d); e["container"]["R"] = 1.1; bad["bigger star"] = e
    e = copy.deepcopy(d); e["notches"].pop(); bad["missing notch line"] = e
    if m > 1:
        e = copy.deepcopy(d); e["lines"].pop(); bad["missing line"] = e
        e = copy.deepcopy(d); e["pieces"][1][:2] = e["pieces"][0][:2]; bad["overlap"] = e
    e = copy.deepcopy(d); a = math.pi / 2 + math.pi / n; r = math.cos(2 * math.pi / n) / math.cos(math.pi / n)
    e.update(count=1, pieces=[[r * math.cos(a), r * math.sin(a), 0.0, 0.1]], lines=[], notches=[l for l in e["notches"] if l[0] == 0])
    bad["piece on a notch corner"] = e
    for name, e in bad.items():
        try: check(e); print("ACCEPTED", name); sys.exit(1)
        except (AssertionError, IndexError, KeyError) as x: print("rejected", name, "-", str(x)[:50])
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest(sys.argv[2]); sys.exit()
    only = "--check" in sys.argv
    bad = 0
    for f in [Path(a) for a in sys.argv[1:] if a != "--check"]:
        try:
            if only:
                d = json.loads(f.read_text()); lb = check(d)
                assert d["verified"] and d["score"] <= lb, "score above the proven fraction"
                print(f"ok  {f.parent.name}/{f.name}  {d['score']:.9f}")
            else:
                print(f"ok  {f.parent.name}/{f.name}  {finalize(f):.9f}")
        except (AssertionError, KeyError, IndexError) as e:
            bad += 1; print(f"BAD {f.parent.name}/{f.name}: {e}")
    sys.exit(1 if bad else 0)
