# Prove a stored packing with interval arithmetic, using its separating lines as the certificate.
#   uv run -q --with mpmath python3 problems/mixed/verify.py data/mixed/*.json      # check, then set score + verified
#   uv run -q --with mpmath python3 problems/mixed/verify.py --check data/mixed/*.json  # check only, change nothing
# Pieces have side 1, or circumradius 1 when the file says "unit": "r1". "set" names the piece counts (default one each).
# Pieces and container are convex, so it is enough that:
#   - for each pair (i, j) with line (phi, c), u = (cos phi, sin phi): every vertex w of i has u.w <= c, every vertex of j u.w >= c;
#   - every vertex is inside the container (circle |w|^2 <= S^2 about the origin; square |x|, |y| <= S/2).
# All JSON numbers are binary floats, read exactly; sin, cos and pi are enclosed by mpmath.iv at 30 digits.
import json, sys
from pathlib import Path
from mpmath import iv, mpf, ceil

iv.dps = 30


def vertices(n, x, y, t, unit="side"):
    rho = iv.mpf(1) if unit == "r1" else 1 / (2 * iv.sin(iv.pi / n))
    return [(iv.mpf(x) + rho * iv.cos(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / n),
             iv.mpf(y) + rho * iv.sin(iv.mpf(t) + iv.pi / 2 + 2 * iv.pi * k / n)) for k in range(n)]


# how many pieces of the i-th side count (3 + i) problem k holds
COUNT = {"one": lambda k, i: 1, "staircase": lambda k, i: k - i, "halving": lambda k, i: 2 ** (k - 1 - i)}


def check(d, contain=True):
    """Raise unless the certificate holds at the stored container size; return a proven upper bound on the tight size."""
    ns = [p[0] for p in d["pieces"]]
    kind = d.get("set", "one")
    assert kind in COUNT and ns and ns[-1] >= 3, (kind, ns)
    want = [n for i, n in enumerate(range(3, ns[-1] + 1)) for _ in range(COUNT[kind](ns[-1] - 2, i))]
    assert ns == want, f"pieces must be the {kind} set {want}: {ns}"
    unit = d.get("unit", "side")
    assert unit in ("side", "r1"), unit
    W = [vertices(*p, unit=unit) for p in d["pieces"]]
    m = len(W)
    seen = set()
    for i, j, phi, c in d["lines"]:
        ux, uy, c = iv.cos(iv.mpf(phi)), iv.sin(iv.mpf(phi)), iv.mpf(c)
        for (wx, wy) in W[i]: assert (ux * wx + uy * wy - c).b <= 0, f"vertex of {i} past line {i}-{j}"
        for (wx, wy) in W[j]: assert (ux * wx + uy * wy - c).a >= 0, f"vertex of {j} past line {i}-{j}"
        seen.add((min(i, j), max(i, j)))
    assert seen == {(i, j) for i in range(m) for j in range(i + 1, m)}, "a pair has no separating line"
    shape, S = d["container"]["shape"], iv.mpf(d["container"]["size"])
    ub = mpf(0)
    for P in W:
        for wx, wy in P:
            if shape == "circle":
                r2 = wx * wx + wy * wy
                assert not contain or r2.b <= (S * S).a, "vertex outside circle"
                ub = max(ub, mpf(iv.sqrt(r2).b))
            else:
                assert not contain or (wx.a >= -S.b / 2 and wx.b <= S.a / 2 and wy.a >= -S.b / 2 and wy.b <= S.a / 2), "vertex outside square"
                ub = max(ub, 2 * max(abs(mpf(v)) for v in (wx.a, wx.b, wy.a, wy.b)))
    return ub


def finalize(path):
    """Round the tight size up at 1e-9, store it as container size and score, and prove the packing at that size."""
    d = json.loads(path.read_text())
    ub = check(d, contain=False) + mpf(10) ** -12  # slack: a vertex exactly on the container must still prove
    score = float(ceil(ub * 10 ** 9) / 10 ** 9)
    if score < ub: score = float((ceil(ub * 10 ** 9) + 1) / 10 ** 9)
    d["container"]["size"], d["score"], d["verified"] = score, score, True
    check(d)  # the rigorous check, at the published size
    path.write_text(json.dumps(d, indent=1))
    return score


if __name__ == "__main__":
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
