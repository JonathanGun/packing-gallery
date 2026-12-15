# Shrinking polygons

**Problem.** For k = 3, 4, 5, 6 and n = 1 to 20, pack regular k-gons of sides 1, 0.9, 0.9², ..., 0.9ⁿ⁻¹ into the
smallest regular k-gon, with no overlaps. Pieces may touch and turn freely. It is the setup of
[`problems/consecutive/`](../consecutive/) with a fixed ratio between neighbouring sizes. The pieces' total area stays
below 1 / (1 − 0.81) ≈ 5.3 times the largest, so the container levels off as n grows.

**Score.** The side of the container; lower is better. n = 1 is 1.

**Data.** [`data/shrinking/`](../../data/shrinking/): my own packings, from one short sweep of `solve.py`. Where n + 1
scored lower than n, n is the n + 1 packing less its smallest piece (`--trim`, marked `trimmed`), so the side never
falls as n grows. Each file stores a separating line for every pair of pieces.

**Solver.** `solve.py` is the consecutive solver with k-gon pieces and container (flat base, centre at the origin):
poses and separating lines as variables, a squared-hinge penalty minimised with L-BFGS-B while the container shrinks,
random starts and basin hops.

    uv run -q --with numpy --with scipy python3 problems/shrinking/solve.py 4 12 --minutes 2
    uv run -q --with numpy --with scipy python3 problems/shrinking/solve.py --trim
    uv run -q --with numpy --with scipy python3 problems/shrinking/solve.py --selftest

**Checker.** `verify.py` proves, in mpmath interval arithmetic, that piece i is a k-gon of side exactly (9/10)ⁱ, that
each line separates its pair and that every vertex lies in the container. Without `--check` it first rounds the side up
at 1e-9, stores it as the score and marks the file verified.

    uv run -q --with mpmath python3 problems/shrinking/verify.py data/shrinking/*.json            # prove and finalise
    uv run -q --with mpmath python3 problems/shrinking/verify.py --check data/shrinking/*.json    # check only
    uv run -q --with mpmath python3 problems/shrinking/verify.py --selftest data/shrinking/4-8.json  # broken copies fail

`draw.py` draws a packing, the pieces shaded by size.
