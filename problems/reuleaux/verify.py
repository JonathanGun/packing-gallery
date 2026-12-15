# Prove a stored packing of equal pieces in a curved triangle, with interval arithmetic.
#   uv run -q --with mpmath python3 problems/reuleaux/verify.py data/reuleaux/*.json data/reuleaux-free/*.json  # check, then set score + verified
#   uv run -q --with mpmath python3 problems/reuleaux/verify.py --check data/reuleaux/*.json                    # check only, change nothing
#   uv run -q --with mpmath python3 problems/reuleaux/verify.py --selftest <file>                                # broken copies must fail
# Pieces and pair lines as in problems/star/verify.py. Container: corners of an upright equilateral triangle of side s,
# centroid at the origin; side k (outward normal n at -90, 30, 150 degrees, midpoint M = s/(2 sqrt 3) n) is an arc of
# radius rho = s / tau centred at C = M - sqrt(rho^2 - s^2/4) n, so the shape is the intersection of the three discs
# (half-planes at tau = 0). In data/reuleaux tau must be 1; in data/reuleaux-free 0 <= tau <= sqrt 3.
# A vertex w with padding pad is inside when, for every side, F + pad <= 0 with
#   F = (kappa (|w - M|^2 - s^2/4) + 2 e a) / (1 + |kappa (w - M) + e n|),  kappa = tau / s, e = sqrt(1 - tau^2/4), a = n.(w - M),
# which is |w - C| - rho (multiply top and bottom of (|w - C|^2 - rho^2) / (|w - C| + rho) by kappa) and a at tau = 0.
# Score: s in data/reuleaux; the area s^2 (sqrt3/4 + 3 (theta - sin theta) / (2 tau^2)), theta = 2 asin(tau/2), in data/reuleaux-free.
# All JSON numbers are binary floats, read exactly; sin, cos, sqrt and pi are enclosed by mpmath.iv at 30 digits.
import copy, importlib.util, json, sys
from pathlib import Path
from mpmath import iv, mp, mpf

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("star_verify", HERE.parents[1] / "star" / "verify.py")
sv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sv)
NORMALS = [(iv.cos(a), iv.sin(a)) for a in (-iv.pi / 2, iv.pi / 6, 5 * iv.pi / 6)]


def shape_area(tau):
    if tau == 0: return iv.sqrt(3) / 4
    x = mpf(tau.a) / 2  # tau is a float, so a point interval
    with mp.workdps(60): t0 = mp.asin(x); lo, hi = iv.mpf(t0 - mpf(10) ** -25), iv.mpf(t0 + mpf(10) ** -25)
    assert iv.sin(lo).b <= x <= iv.sin(hi).a, "asin bracket"  # sin rises on [0, pi/3], so asin(tau/2) is in [lo, hi]
    th = 2 * iv.mpf([lo.a, hi.b])
    return iv.sqrt(3) / 4 + 3 * (th - iv.sin(th)) / (2 * tau * tau)


def check(d, free):
    W, pad = sv.check_pieces(d)
    C = d["container"]
    assert C["shape"] == "reuleaux" and bool(C.get("free")) == free, "wrong container"
    s, tau = iv.mpf(C["s"]), iv.mpf(C["tau"])
    assert s.a > 0, "side"
    assert (0 <= C["tau"] and (tau * tau - 3).b <= 0) if free else C["tau"] == 1, "curvature out of range"
    kap, e, inr = tau / s, iv.sqrt(1 - tau * tau / 4), s / (2 * iv.sqrt(3))
    for P in W:
        for wx, wy in P:
            for nx, ny in NORMALS:
                mx, my = wx - inr * nx, wy - inr * ny
                F = (kap * (mx * mx + my * my - s * s / 4) + 2 * e * (nx * mx + ny * my)) / (1 + iv.sqrt((kap * mx + e * nx) ** 2 + (kap * my + e * ny) ** 2))
                assert (F + pad).b <= 0, "vertex outside the container"
    return mpf((s * s * shape_area(tau)).b) if free else mpf(s.b)


def finalize(path):
    d = json.loads(path.read_text())
    free = path.parent.name == "reuleaux-free"
    score = sv.ceil9(check(d, free))
    if not free: d["container"]["s"] = score  # a larger s holds the same pieces: the shape grows about its centroid
    assert check(d, free) <= score
    d["container"]["size"], d["score"], d["verified"] = score, score, True
    path.write_text(json.dumps(d, indent=1))
    return score


def selftest(path):
    path = Path(path)
    d, free = json.loads(path.read_text()), path.parent.name == "reuleaux-free"
    check(d, free)
    m, s = d["count"], d["container"]["s"]
    bad = {}
    e = copy.deepcopy(d); e["pieces"].pop(); bad["missing piece"] = e
    e = copy.deepcopy(d); e["piece"] = "pentagon" if d["piece"] != "pentagon" else "square"; bad["wrong piece"] = e
    e = copy.deepcopy(d); e["container"]["s"] *= 0.999; bad["shrunk container"] = e
    e = copy.deepcopy(d); e["container"]["free"] = not free; bad["wrong category"] = e
    e = copy.deepcopy(d); e["container"]["tau"] = 1.8 if free else 0.9; bad["curvature out of range"] = e
    if d["container"]["tau"] >= 0.3: e = copy.deepcopy(d); e["container"]["tau"] -= 0.3; bad["flatter sides"] = e
    e = copy.deepcopy(d); e.update(count=1, pieces=[[0.0, s / 3 ** 0.5 * 1.01, 0.0]], lines=[]); bad["piece past the top corner"] = e
    if m > 1:
        e = copy.deepcopy(d); e["lines"].pop(); bad["missing line"] = e
        e = copy.deepcopy(d); e["pieces"][1][:2] = e["pieces"][0][:2]; bad["overlap"] = e
    for name, e in bad.items():
        try: check(e, free); print("ACCEPTED", name); sys.exit(1)
        except (AssertionError, IndexError, KeyError) as x: print("rejected", name, "-", str(x)[:50])
    print("selftest ok")


if __name__ == "__main__":
    sv.selftest = selftest
    sv.main(finalize, check, sys.argv)
