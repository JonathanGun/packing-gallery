# Polygons around two circles

**Problem.** For k = 3 to 8 and n = 1 to 20, place n regular k-gons of side 1 outside two circles of radius r that
touch each other, each piece touching one of the circles, with no two overlapping. When n copies fit round a single
point, r = 0 and the case is trivial (both circles shrink to the point).

**Score.** The radius r; lower is better. Putting every piece on one circle gives the
[polygons around a circle](../flowers/README.md) record, so two circles never do worse.

**Data.** [`data/twin/`](../../data/twin/): my own packings, found with `solve.py`. Each file stores which circle every
piece touches (`sides`), a separating line for every pair of pieces, and a line between every piece and the other circle.

**Solver.** `solve.py` is the flowers solver with the circle doubled: each piece has a contact direction and a position
along its own boundary about its own circle, so it touches that circle by construction; a separating line per piece keeps
it off the other circle. Basin hops also move a piece to the other circle.

    uv run -q --with numpy --with scipy python3 problems/twin/solve.py 4 9 --seconds 60
    uv run -q --with numpy --with scipy --with mpmath python3 problems/twin/solve.py --selftest

**Checker.** `verify.py` proves, in mpmath interval arithmetic, the pair lines, that every piece is outside both
circles, and that a point of every piece is within r + 1e-9 of its own circle's centre. Without `--check` it first
rounds r down to 1e-10 (smaller circles move inward, so nothing new overlaps) and marks the file verified.

    uv run -q --with mpmath python3 problems/twin/verify.py data/twin/*.json
    uv run -q --with mpmath python3 problems/twin/verify.py --selftest   # broken inputs must fail
