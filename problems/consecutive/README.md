# Consecutive triangles

**Problem.** For n = 1 to 20, pack equilateral triangles of sides 1, 2, ..., n into the smallest equilateral triangle,
with no overlaps. Pieces may touch and turn freely.

**Score.** The side of the container; lower is better. n = 1 is 1; for n = 2 the solver finds 3, the two triangles side by side.

**Data.** [`data/consecutive/`](../../data/consecutive/): my own packings, found with `solve.py`: one sweep, then three
more seeds each for n = 11 and 18 to 20. Each file stores a separating line for every pair of pieces.

**Solver.** `solve.py` uses the machinery of [`problems/mixed/solve.py`](../mixed/solve.py): poses and separating lines
as variables, a squared-hinge penalty minimised with L-BFGS-B while the container shrinks, basin hopping between tries.

    uv run -q --with numpy --with scipy python3 problems/consecutive/solve.py 8 --minutes 3
    uv run -q --with numpy --with scipy python3 problems/consecutive/solve.py --selftest

**Checker.** `verify.py` proves, in mpmath interval arithmetic, that the sides are exactly 1..n, that each line separates
its pair and that every vertex lies in the container. Without `--check` it first rounds the side up at 1e-9, stores it
as the score and marks the file verified.

    uv run -q --with mpmath python3 problems/consecutive/verify.py data/consecutive/tri-8.json          # prove and finalise
    uv run -q --with mpmath python3 problems/consecutive/verify.py --check data/consecutive/*.json      # check only
    uv run -q --with mpmath python3 problems/consecutive/verify.py --selftest data/consecutive/tri-8.json  # broken copies fail

Squares are planned next. Friedman's Packing Center has no page for consecutive squares in a square;
the integer-side version (smallest integer square holding squares of sides 1 to n) is OEIS A005842.
