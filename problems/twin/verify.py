# Prove a stored packing around two circles with interval arithmetic.
#   uv run -q --with mpmath python3 problems/twin/verify.py data/twin/*.json          # finalize r, prove, mark verified
#   uv run -q --with mpmath python3 problems/twin/verify.py --check data/twin/*.json  # prove only, change nothing
# Two circles of radius r, centres (-r, 0) and (r, 0). Valid when:
#   - every piece is a regular k-gon of side 1 (vertices built here from [k, x, y, theta]);
#   - no two overlap: each pair has a separating line (as problems/flowers/verify.py);
#   - every piece is outside its own circle (sides[i] = s: centre (s r, 0)): a line through its nearest point, normal
#     from that centre, has every vertex at least r from the centre along the normal;
#   - every piece is outside the other circle: its circle_lines (psi, d) has u.w >= d at every vertex and u.C + r <= d;
#   - every piece touches its own circle: a point on it is within r + TOL of that centre.
# All JSON numbers are binary floats, read exactly; sin, cos and pi are enclosed by mpmath.iv at 30 digits.
import importlib.util, json, math, sys
from pathlib import Path
from mpmath import iv, mpf, floor

iv.dps = 30
TOL = 1e-9
_spec = importlib.util.spec_from_file_location("fv", Path(__file__).parents[1] / "flowers" / "verify.py")
fv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fv)


def own_bounds(d, W, r):
    """Per piece: proven lower and upper bounds on its distance from its own circle's centre."""
    out = []
    for p, P, s in zip(d["pieces"], W, d["sides"]):
        k, x, y, t = p
        cx = s * r
        e, u, al = fv.nearest(k, x - cx, y, t)  # the flowers helper measures from the origin: shift the piece
        ux, uy = iv.cos(iv.mpf(al)), iv.sin(iv.mpf(al))
        C = iv.mpf(s) * iv.mpf(r)
        lo = min((ux * (wx - C) + uy * wy).a for wx, wy in P)
        (ax, ay), (bx, by) = P[e], P[(e + 1) % len(P)]
        px, py = ax + iv.mpf(u) * (bx - ax) - C, ay + iv.mpf(u) * (by - ay)
        out.append((mpf(lo), mpf(iv.sqrt(px * px + py * py).b)))
    return out


def check(d):
    """Raise unless valid at the stored r; return the largest distance above r."""
    k, n = d["k"], d["n"]
    assert isinstance(k, int) and 3 <= k <= 8 and len(d["pieces"]) == n == len(d["sides"]), "need n pieces and sides"
    assert all(p[0] == k for p in d["pieces"]) and all(s in (-1, 1) for s in d["sides"])
    W = fv.separated(d)
    r = mpf(d["r"])
    assert r >= 0
    if d.get("trivial"):  # r = 0: both circles are the origin; every piece has a vertex within TOL of it
        assert r == 0
        for i, P in enumerate(W): assert min(iv.sqrt(wx * wx + wy * wy).b for wx, wy in P) <= TOL, f"piece {i} off the point"
        return mpf(0)
    spread = mpf(0)
    for i, (lo, hi) in enumerate(own_bounds(d, W, d["r"])):
        assert lo >= r, f"piece {i} reaches inside its circle"
        gap = mpf((iv.mpf(hi) - iv.mpf(r)).b)
        assert gap <= TOL, f"piece {i} does not touch its circle"
        spread = max(spread, gap)
    for i, (P, s, (psi, dd)) in enumerate(zip(W, d["sides"], d["circle_lines"])):
        ux, uy, c = iv.cos(iv.mpf(psi)), iv.sin(iv.mpf(psi)), iv.mpf(dd)
        for wx, wy in P: assert (ux * wx + uy * wy - c).a >= 0, f"vertex of {i} past its line to the other circle"
        assert (ux * (-s * iv.mpf(d["r"])) + iv.mpf(d["r"]) - c).b <= 0, f"other circle past the line of {i}"
    return spread


def finalize(path):
    """Round r down to 1e-10 (shrinking r pulls both circles inward, so the pieces stay outside) and prove it."""
    d = json.loads(path.read_text())
    if not d.get("trivial"):
        r = float(floor(mpf(d["r"]) * 10 ** 10) / 10 ** 10)
        d["r"] = d["score"] = r
    spread = check(d)
    d["verified"] = True
    path.write_text(json.dumps(d, indent=1))
    return spread


def selftest():
    import copy, tempfile
    files = sorted((Path(__file__).parents[2] / "data" / "twin").glob("*.json"))
    good = next(json.loads(f.read_text()) for f in files if not json.loads(f.read_text()).get("trivial"))
    check(good)
    for mut, why in ((lambda d: d.__setitem__("r", d["r"] * 1.01), "touch"), (lambda d: d.__setitem__("r", d["r"] * 0.99), "inside"),
                     (lambda d: d["sides"].__setitem__(0, -d["sides"][0]), "side"), (lambda d: d["lines"].pop(), "pair")):
        bad = copy.deepcopy(good); mut(bad)
        try: check(bad); raise SystemExit(f"selftest: broken input passed ({why})")
        except AssertionError: pass
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    files = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    bad = 0
    for f in files:
        try:
            s = check(json.loads(f.read_text())) if "--check" in sys.argv else finalize(f)
            print(f"ok  {f.name}  r = {json.loads(f.read_text())['r']:.10f}  spread {float(s):.1e}")
        except AssertionError as e:
            bad += 1; print(f"BAD {f.name}: {e}")
    print(f"{len(files) - bad} ok, {bad} bad")
    sys.exit(1 if bad else 0)
