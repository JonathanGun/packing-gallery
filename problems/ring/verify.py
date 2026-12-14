# Prove a stored ring with interval arithmetic.
#   uv run -q --with mpmath python3 problems/ring/verify.py data/ring/*.json          # check, then set r, R, score + verified
#   uv run -q --with mpmath python3 problems/ring/verify.py --check data/ring/*.json  # check only, change nothing
#   uv run -q --with mpmath python3 problems/ring/verify.py --selftest                # broken inputs must fail
# A ring holds n regular k-gons of side 1 in the annulus r <= |w| <= R about the origin. It is valid when:
#   - every piece is a regular k-gon of side 1 (its vertices are built here from [k, x, y, theta]);
#   - no two overlap: each pair (i, j) has a line (phi, c), u = (cos phi, sin phi), with u.w <= c on i and u.w >= c on j;
#   - every vertex has |w|^2 <= R^2 (the disk is convex, so the whole piece is inside);
#   - if r > 0, every piece clears the hole: some unit vector u has u.w >= r at all its vertices (u from its nearest point).
# The score is the area pi (R^2 - r^2), an upper bound rounded up at 1e-9.
# All JSON numbers are binary floats, read exactly; sin, cos and pi are enclosed by mpmath.iv at 30 digits.
import copy, importlib.util, json, math, sys
from pathlib import Path
from mpmath import iv, mpf, floor, ceil

iv.dps = 30
_spec = importlib.util.spec_from_file_location("flower_verify", Path(__file__).resolve().parents[1] / "flowers" / "verify.py")
fv = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fv)  # vertices, separated, bounds


def area(r, R): return mpf((iv.pi * (iv.mpf(R) ** 2 - iv.mpf(r) ** 2)).b)


def check(d):
    """Raise unless the stored ring is valid at its stored r and R and its score bounds the area; return the proven area."""
    k, n = d["k"], d["n"]
    assert isinstance(k, int) and k >= 3 and len(d["pieces"]) == n, "need n pieces"
    assert all(p[0] == k for p in d["pieces"]), "every piece must be a regular k-gon"
    W = fv.separated(d)
    r, R = mpf(d["r"]), mpf(d["R"])
    assert 0 <= r < R
    for i, P in enumerate(W):
        for wx, wy in P: assert (wx * wx + wy * wy).b <= (iv.mpf(R) ** 2).a, f"piece {i} pokes out of the outer circle"
    if r > 0:
        for i, (lo, _) in enumerate(fv.bounds(d, W)): assert lo >= r, f"piece {i} reaches into the hole"
    A = area(d["r"], d["R"])
    assert d["score"] >= A, "score below the area"
    return A


def finalize(path):
    """R: the farthest vertex rounded up at 1e-10; r: the nearest distance rounded down at 1e-10 (0 if a piece covers the centre)."""
    d = json.loads(path.read_text())
    W = fv.separated(d)
    far = max(mpf(iv.sqrt(wx * wx + wy * wy).b) for P in W for wx, wy in P) + mpf(10) ** -12  # slack: a vertex exactly at 1 must still prove
    R = float(ceil(far * 10 ** 10) / 10 ** 10)
    if mpf(R) < far: R = float((ceil(far * 10 ** 10) + 1) / 10 ** 10)
    near = min(lo for lo, _ in fv.bounds(d, W)) - mpf(10) ** -12
    r = 0.0
    if near > 0:
        r = float(floor(near * 10 ** 10) / 10 ** 10)
        if mpf(r) > near: r = float((floor(near * 10 ** 10) - 1) / 10 ** 10)
    A = area(r, R)
    s = float(ceil(A * 10 ** 9) / 10 ** 9)
    if mpf(s) < A: s = float((ceil(A * 10 ** 9) + 1) / 10 ** 9)
    d["r"], d["R"], d["score"] = r, R, s
    check(d)
    d["verified"] = True
    path.write_text(json.dumps(d, indent=1))
    return d


def selftest(good):
    d0 = json.loads(Path(good).read_text())
    check(d0)
    assert d0["r"] > 0, "selftest needs a ring with a hole"
    def broken(f):
        d = copy.deepcopy(d0); f(d); return d
    cases = {
        "overlap": lambda d: d["pieces"][1].__setitem__(1, d["pieces"][0][1]) or d["pieces"][1].__setitem__(2, d["pieces"][0][2]),
        "outer too small": lambda d: d.__setitem__("R", d["R"] - 1e-6),
        "hole too big": lambda d: d.__setitem__("r", d["r"] + 1e-6),
        "score too low": lambda d: d.__setitem__("score", d["score"] - 1e-6),
        "wrong k": lambda d: d["pieces"][0].__setitem__(0, d["k"] + 1),
        "missing line": lambda d: d["lines"].pop(),
        "too few pieces": lambda d: d["pieces"].pop(),
        "piece in hole": lambda d: d["pieces"][0].__setitem__(1, 0.0) or d["pieces"][0].__setitem__(2, 0.0),
    }
    for name, f in cases.items():
        try: check(broken(f)); raise SystemExit(f"selftest: '{name}' passed but should fail")
        except AssertionError as e: print(f"  rejects {name}: {e}")
    print("selftest ok")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--selftest" in args: selftest(args[args.index("--selftest") + 1]); sys.exit()
    only = "--check" in args
    bad = 0
    for f in [Path(a) for a in args if a != "--check"]:
        try:
            if only:
                d = json.loads(f.read_text()); check(d); assert d["verified"]
            else:
                d = finalize(f)
            print(f"ok  {f.name}  area {d['score']:.9f}  r {d['r']:.10f}  R {d['R']:.10f}")
        except AssertionError as e:
            bad += 1; print(f"BAD {f.name}: {e}")
    sys.exit(1 if bad else 0)
