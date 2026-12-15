# Prove a stored packing of equal pieces in a curved n-gon, with interval arithmetic.
#   uv run -q --with mpmath python3 problems/curved/verify.py data/curved/*.json data/reuleaux-polygons/*.json  # check, then set score + verified
#   uv run -q --with mpmath python3 problems/curved/verify.py --check data/curved/*.json                       # check only, change nothing
#   uv run -q --with mpmath python3 problems/curved/verify.py --selftest <file>                               # broken copies must fail
# Pieces and pair lines as in problems/star/verify.py. Container: the corners of a regular n-gon of side s, centred on
# the origin; side k (outward normal n at -90 + 360 k / n degrees, midpoint M = s / (2 tan(pi/n)) n) is an arc of signed
# curvature tau / s through its two corners. In data/curved -2 cos(pi/n) <= tau <= 2 sin(pi/n); in
# data/reuleaux-polygons n is odd and tau is 2 sin(pi/(2n)) (each arc centred on the opposite corner): the stored float
# is ignored and the exact value enclosed.
# For a point w, with kappa = tau / s, e = sqrt(1 - tau^2/4), a = n.(w - M),
#   F = (kappa (|w - M|^2 - s^2/4) + 2 e a) / (1 + |kappa (w - M) + e n|)
# is the signed distance past side k's arc (|w - C| - rho outward, rho - |w - C| inward, a when flat).
#   tau >= 0: the shape is the intersection of the discs; inside when F + pad <= 0 for every vertex and side.
#   tau < 0: the shape is the n-gon less the discs; inside when a + pad <= 0 and F + pad <= 0 for every vertex and side,
#     and for a polygon F <= 0 at the point of each edge nearest to C = M + (rho e) n, rho = s / |tau|: the edge
#     parameter u of that point is enclosed and clipped to [0, 1]; when it is clipped away the nearest point is a vertex,
#     already checked.
# Score: the area n s^2 / (4 tan(pi/n)) + n s^2 (theta - sin theta) / (2 tau^2), theta = 2 asin(tau/2), in data/curved;
# s in data/reuleaux-polygons. All JSON numbers are binary floats, read exactly; mpmath.iv at 30 digits.
import copy, importlib.util, json, sys
from pathlib import Path
from mpmath import iv, mp, mpf

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("star_verify", HERE.parents[1] / "star" / "verify.py")
sv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sv)


def shape_area(n, tau):
    """Area at s = 1, tau a float (a point interval)."""
    base = n / (4 * iv.tan(iv.pi / n))
    if tau == 0: return base
    x = mpf(tau) / 2
    with mp.workdps(60): t0 = mp.asin(x); lo, hi = iv.mpf(t0 - mpf(10) ** -25), iv.mpf(t0 + mpf(10) ** -25)
    assert iv.sin(lo).b <= x <= iv.sin(hi).a, "asin bracket"  # sin rises on [-pi/2, pi/2], so asin(tau/2) is in [lo, hi]
    th = 2 * iv.mpf([lo.a, hi.b])
    t = iv.mpf(tau)
    return base + n * (th - iv.sin(th)) / (2 * t * t)


def F(px, py, kap, e, nx, ny, s):
    return (kap * (px * px + py * py - s * s / 4) + 2 * e * (nx * px + ny * py)) / (1 + iv.sqrt((kap * px + e * nx) ** 2 + (kap * py + e * ny) ** 2))


def check(d, reuleaux):
    W, pad = sv.check_pieces(d)
    C = d["container"]
    assert C["shape"] == "curved" and bool(C.get("free")) == (not reuleaux), "wrong container"
    n = C["n"]
    assert isinstance(n, int) and 3 <= n <= 8 and (n % 2 or not reuleaux), f"n = {n}"
    s = iv.mpf(C["s"])
    assert s.a > 0, "side"
    if reuleaux: tau = 2 * iv.sin(iv.pi / (2 * n))
    else:
        tau = iv.mpf(C["tau"])
        assert (tau + 2 * iv.cos(iv.pi / n)).a >= 0 and (tau - 2 * iv.sin(iv.pi / n)).b <= 0, "curvature out of range"
    kap, e, inr = tau / s, iv.sqrt(1 - tau * tau / 4), s / (2 * iv.tan(iv.pi / n))
    inward = not reuleaux and C["tau"] < 0
    for k in range(n):
        a = -iv.pi / 2 + 2 * iv.pi * k / n
        nx, ny = iv.cos(a), iv.sin(a)
        for P in W:
            M = [(wx - inr * nx, wy - inr * ny) for wx, wy in P]
            for mx, my in M:
                assert (F(mx, my, kap, e, nx, ny, s) + pad).b <= 0, "vertex outside the container"
                if inward: assert (nx * mx + ny * my + pad).b <= 0, "vertex outside the n-gon"
            if not inward or len(P) == 1: continue
            cx, cy = -nx * e / kap, -ny * e / kap  # C - M: kap < 0, so (rho e) n
            for j in range(len(M)):
                (ax, ay), (bx, by) = M[j], M[(j + 1) % len(M)]
                ex, ey = bx - ax, by - ay
                u = ((cx - ax) * ex + (cy - ay) * ey) / (ex * ex + ey * ey)
                if u.b <= 0 or u.a >= 1: continue
                u = iv.mpf([max(u.a, 0), min(u.b, 1)])
                assert (F(ax + u * ex, ay + u * ey, kap, e, nx, ny, s)).b <= 0, "edge dips into an inward arc"
    return mpf(s.b) if reuleaux else mpf((s * s * shape_area(n, C["tau"])).b)


def is_reuleaux(path): return Path(path).parent.name == "reuleaux-polygons"


def finalize(path):
    d, reu = json.loads(path.read_text()), is_reuleaux(path)
    score = sv.ceil9(check(d, reu))
    if reu: d["container"]["s"] = score  # a larger s holds the same pieces: the convex shape grows about its centre
    assert check(d, reu) <= score
    d["container"]["size"], d["score"], d["verified"] = score, score, True
    path.write_text(json.dumps(d, indent=1))
    return score


def selftest(path):
    path = Path(path)
    d, reu = json.loads(path.read_text()), is_reuleaux(path)
    check(d, reu)
    m, C = d["count"], d["container"]
    bad = {}
    e = copy.deepcopy(d); e["pieces"].pop(); bad["missing piece"] = e
    e = copy.deepcopy(d); e["piece"] = "pentagon" if d["piece"] != "pentagon" else "square"; bad["wrong piece"] = e
    e = copy.deepcopy(d); e["container"]["s"] *= 0.999; bad["shrunk container"] = e
    e = copy.deepcopy(d); e["container"]["free"] = reu; bad["wrong category"] = e
    if not reu:
        e = copy.deepcopy(d); e["container"]["tau"] = 2.5; bad["curvature out of range"] = e
        e = copy.deepcopy(d); e["container"]["tau"] -= 0.05; bad["sides bent further in"] = e
    import math  # a unit square in the corners of a curved square bent in: its vertices clear, its edges cross the arcs
    bad["edge across an inward arc"] = {"piece": "square", "count": 1, "pieces": [[0.0, 0.0, math.pi / 4]], "lines": [],
                                        "container": {"shape": "curved", "n": 4, "free": True, "s": 1.001, "tau": -0.5}}
    if m > 1:
        e = copy.deepcopy(d); e["lines"].pop(); bad["missing line"] = e
        e = copy.deepcopy(d); e["pieces"][1][:2] = e["pieces"][0][:2]; bad["overlap"] = e
    for name, e in bad.items():
        try: check(e, reu and name != "edge across an inward arc"); print("ACCEPTED", name); sys.exit(1)
        except (AssertionError, IndexError, KeyError) as x: print("rejected", name, "-", str(x)[:50])
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest(sys.argv[2]); sys.exit()
    only, bad = "--check" in sys.argv, 0
    for f in [Path(a) for a in sys.argv[1:] if a != "--check"]:
        try:
            if only:
                d = json.loads(f.read_text()); check(d, is_reuleaux(f))
                assert d["verified"] and d["score"] == d["container"]["size"]
                print(f"ok  {f.parent.name}/{f.name}  {d['score']:.9f}")
            else: print(f"ok  {f.parent.name}/{f.name}  {finalize(f):.9f}")
        except (AssertionError, KeyError, IndexError) as e:
            bad += 1; print(f"BAD {f.parent.name}/{f.name}: {e}")
    sys.exit(1 if bad else 0)
