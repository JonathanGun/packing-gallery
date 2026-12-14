# Prove a stored flower with interval arithmetic.
#   uv run -q --with mpmath python3 problems/flowers/verify.py data/flowers/*.json          # check, then set r + score + verified
#   uv run -q --with mpmath python3 problems/flowers/verify.py --check data/flowers/*.json  # check only, change nothing
#   uv run -q --with mpmath --with numpy --with scipy python3 problems/flowers/verify.py --selftest  # broken inputs must fail
# A flower holds n regular k-gons of side 1 and a circle of radius r about the origin. It is valid when:
#   - every piece is a regular k-gon of side 1 (its vertices are built here from [k, x, y, theta]);
#   - no two overlap: each pair (i, j) has a line (phi, c), u = (cos phi, sin phi), with u.w <= c on i and u.w >= c on j;
#   - every piece is outside the circle: some unit vector u has u.w >= r at all its vertices (u from its nearest point);
#   - every piece touches the circle: some point of it (on an edge, at a float parameter t in [0, 1]) is within r + TOL.
# All JSON numbers are binary floats, read exactly; sin, cos and pi are enclosed by mpmath.iv at 30 digits.
import copy, json, math, sys
from pathlib import Path
from mpmath import iv, mpf, floor

iv.dps = 30
TOL = 1e-9  # "touches" means the distance from the centre is in [r, r + TOL]


def vertices(n, x, y, t):
    rho = 1 / (2 * iv.sin(iv.pi / n))
    return [(iv.mpf(x) + rho * iv.cos(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / n),
             iv.mpf(y) + rho * iv.sin(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / n)) for k in range(n)]


def nearest(n, x, y, t):
    """Float nearest point to the origin on the piece's boundary: (edge index, t in [0, 1], its direction)."""
    R = 1 / (2 * math.sin(math.pi / n))
    P = [(x + R * math.cos(t + math.pi / 2 + 2 * math.pi * k / n), y + R * math.sin(t + math.pi / 2 + 2 * math.pi * k / n)) for k in range(n)]
    best = None
    for e in range(n):
        (ax, ay), (bx, by) = P[e], P[(e + 1) % n]
        dx, dy = bx - ax, by - ay
        s = max(0.0, min(1.0, -(ax * dx + ay * dy) / (dx * dx + dy * dy)))
        px, py = ax + s * dx, ay + s * dy
        if best is None or math.hypot(px, py) < best[0]: best = (math.hypot(px, py), e, s, math.atan2(py, px) if (px or py) else math.atan2(y, x))
    return best[1:]


def separated(d):
    W = [vertices(*p) for p in d["pieces"]]
    m, seen = len(W), set()
    for i, j, phi, c in d["lines"]:
        ux, uy, c = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi)), iv.mpf(c)
        for (wx, wy) in W[i]: assert (ux * wx + uy * wy - c).b <= 0, f"vertex of {i} past line {i}-{j}"
        for (wx, wy) in W[j]: assert (ux * wx + uy * wy - c).a >= 0, f"vertex of {j} past line {i}-{j}"
        seen.add((min(i, j), max(i, j)))
    assert seen == {(i, j) for i in range(m) for j in range(i + 1, m)}, "a pair has no separating line"
    return W


def bounds(d, W):
    """Per piece: a proven lower bound on its distance from the centre (via a supporting line) and a proven upper bound."""
    out = []
    for p, P in zip(d["pieces"], W):
        e, s, al = nearest(*p)
        ux, uy = iv.cos(iv.mpf(al)), iv.sin(iv.mpf(al))
        lo = min((ux * wx + uy * wy).a for wx, wy in P)
        (ax, ay), (bx, by) = P[e], P[(e + 1) % len(P)]
        px, py = ax + iv.mpf(s) * (bx - ax), ay + iv.mpf(s) * (by - ay)
        out.append((mpf(lo), mpf(iv.sqrt(px * px + py * py).b)))
    return out


def check(d):
    """Raise unless the stored flower is valid at its stored r; return the largest distance above r."""
    k, n = d["k"], d["n"]
    assert isinstance(k, int) and k >= 3 and len(d["pieces"]) == n, "need n pieces"
    assert all(p[0] == k for p in d["pieces"]), "every piece must be a regular k-gon"
    W = separated(d)
    r = mpf(d["r"])  # exact: a float
    assert r >= 0
    spread = mpf(0)
    for i, (lo, hi) in enumerate(bounds(d, W)):
        assert r == 0 or lo >= r, f"piece {i} reaches inside the circle"
        gap = mpf((iv.mpf(hi) - iv.mpf(r)).b)
        assert gap <= TOL, f"piece {i} does not touch the circle"
        spread = max(spread, gap)
    return spread


def finalize(path):
    """Take r as the proven smallest distance, rounded down at 1e-10, and prove the flower at that r."""
    d = json.loads(path.read_text())
    if not d.get("trivial"):
        lo = min(l for l, _ in bounds(d, separated(d)))
        r = float(floor(lo * 10 ** 10) / 10 ** 10)
        if mpf(r) > lo: r = float((floor(lo * 10 ** 10) - 1) / 10 ** 10)
        d["r"] = d["score"] = r
    spread = check(d)
    d["verified"] = True
    path.write_text(json.dumps(d, indent=1))
    return d["r"], spread


def selftest():
    """A real flower must pass, and each way of breaking it must fail."""
    good = Path(__file__).resolve().parents[2] / "data" / "flowers" / "flower-4-5.json"
    d0 = json.loads(good.read_text())
    check(d0)
    def broken(f):
        d = copy.deepcopy(d0); f(d); return d
    R = 1 / (2 * math.sin(math.pi / 4))
    cases = {
        "overlap": lambda d: d["pieces"][1].__setitem__(1, d["pieces"][0][1]) or d["pieces"][1].__setitem__(2, d["pieces"][0][2]),
        "inside": lambda d: d.__setitem__("r", d["r"] + 1e-6),
        "not touching": lambda d: d["pieces"][2].__setitem__(1, d["pieces"][2][1] * 1.01) or d["pieces"][2].__setitem__(2, d["pieces"][2][2] * 1.01),
        "wrong k": lambda d: d["pieces"][0].__setitem__(0, 5),
        "missing line": lambda d: d["lines"].pop(),
        "too few pieces": lambda d: d["pieces"].pop(),
        "line moved": lambda d: d["lines"][0].__setitem__(3, d["lines"][0][3] + 0.3),
        "trivial claim": lambda d: d.__setitem__("r", 0.0),
    }
    for name, f in cases.items():
        try: check(broken(f)); raise SystemExit(f"selftest: '{name}' passed but should fail")
        except AssertionError as e: print(f"  rejects {name}: {e}")
    import importlib.util  # the built trivial flowers prove at r = 0
    spec = importlib.util.spec_from_file_location("fs", Path(__file__).with_name("solve.py"))
    fs = importlib.util.module_from_spec(spec); spec.loader.exec_module(fs)
    for k, n in ((3, 6), (4, 4), (5, 3), (6, 3), (8, 2)): check(fs.trivial_packing(k, n))
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    only = "--check" in sys.argv
    bad = 0
    for f in [Path(a) for a in sys.argv[1:] if a != "--check"]:
        try:
            if only:
                d = json.loads(f.read_text()); s = check(d)
                assert d["verified"] and d["score"] == d["r"]
                print(f"ok  {f.name}  r = {d['r']:.10f}  touch within {float(s):.1e}")
            else:
                r, s = finalize(f); print(f"ok  {f.name}  r = {r:.10f}  touch within {float(s):.1e}")
        except AssertionError as e:
            bad += 1; print(f"BAD {f.name}: {e}")
    sys.exit(1 if bad else 0)
