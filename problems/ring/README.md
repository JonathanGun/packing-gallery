# Polygons in a ring

**Problem.** For k = 3 to 8 and n = 1 to 20, pack n regular k-gons of side 1 into an annulus r ≤ |w| ≤ R about the
origin, with no two overlapping. Both radii are free, and r = 0 is allowed: then the container is a plain disk and a
piece may cover the centre. Each piece has its own position and angle. Pieces may touch.

**Score.** The area π(R² − r²); lower is better. Each file also stores r and R.

**Data.** [`data/ring/`](../../data/ring/): my own packings, found with `solve.py`. Each file stores a separating line
for every pair of pieces.

**Solver.** `solve.py` runs two searches and keeps the better. One packs the plain disk with the machinery of
[`problems/mixed/solve.py`](../mixed/solve.py). The other gives each piece a direction u with u·w ≥ r at its vertices,
so it clears the hole, makes r a variable and ties R to it at a fixed area, then shrinks the area while L-BFGS-B can
repair the packing, with basin hopping between tries. Adding a piece never makes the area smaller, so `--trim` then tries
each n + 1 ring with one piece taken out and keeps it where it beats the n ring; those files say `"mode": "from n = ..."`.

    uv run -q --with numpy --with scipy python3 problems/ring/solve.py 4 9 --seconds 60
    uv run -q --with numpy --with scipy python3 problems/ring/solve.py 4 --trim
    uv run -q --with numpy --with scipy python3 problems/ring/solve.py --selftest

**Checker.** `verify.py` proves, in mpmath interval arithmetic, that each line separates its pair, that every vertex has
|w| ≤ R, and, when r > 0, that every piece lies beyond a line tangent to the inner circle. Without `--check` it first
rounds R up and r down at 1e-10, stores the area rounded up at 1e-9 as the score, and marks the file verified.

    uv run -q --with mpmath python3 problems/ring/verify.py data/ring/ring-4-9.json      # prove and finalise
    uv run -q --with mpmath python3 problems/ring/verify.py --check data/ring/*.json    # check only
    uv run -q --with mpmath python3 problems/ring/verify.py --selftest data/ring/ring-4-9.json  # broken inputs fail
