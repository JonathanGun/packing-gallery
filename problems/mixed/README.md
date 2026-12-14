# Consecutive polygons

**Problem.** For k = 1 to 10, pack one regular n-gon of side 1 for each n = 3, 4, ..., k + 2 into the smallest circle or
the smallest square, with no overlaps. Pieces may touch.

**Variant: circumradius 1.** The same, but every piece has circumradius 1 instead of side 1. Each piece then fits in a
unit disk, so the best packing of k unit circles in the container (Packomania) is an upper bound; the pages show it
under each picture as "circles". Files are `one-each-r1-<shape>-<k>.json` and say `"unit": "r1"`.

**Variants: decreasing and halving counts.** Circumradius 1 again, but with more of the small pieces. Decreasing counts
(`--set staircase`, k = 1 to 10): k triangles, k - 1 squares, ..., one (k + 2)-gon, k(k + 1)/2 pieces. Halving counts
(`--set halving`, k = 1 to 6): 2^(k-1) triangles, 2^(k-2) squares, ..., one (k + 2)-gon, 2^k - 1 pieces. Files are
`staircase-r1-<shape>-<k>.json` and `halving-r1-<shape>-<k>.json` and say `"set"`; the checker asks for exactly those
counts. Above 12 pieces the solver only puts hinges on pairs whose circumcircles come near.

**Score.** The radius r of the circle, or the side s of the square; lower is better.

**Data.** [`data/mixed/`](../../data/mixed/): my own packings, found with `solve.py`. Each file stores a separating line
for every pair of pieces.

**Solver.** `solve.py` treats the poses and the separating lines as variables and minimises a squared-hinge penalty with
L-BFGS-B, shrinking the container while it can repair the packing, with basin hopping between tries. It writes a file only
when it beats the one there.

    uv run -q --with numpy --with scipy python3 problems/mixed/solve.py circle 5 --minutes 6
    uv run -q --with numpy --with scipy python3 problems/mixed/solve.py circle 5 --minutes 6 --unit r1
    uv run -q --with numpy --with scipy python3 problems/mixed/solve.py square 6 --minutes 7 --unit r1 --set staircase
    uv run -q --with numpy --with scipy python3 problems/mixed/solve.py --selftest

**Checker.** `verify.py` proves, in mpmath interval arithmetic, that each line separates its pair and that every vertex
lies in the container. Without `--check` it first rounds the size up at 1e-9, stores it as the score and marks the file
verified.

    uv run -q --with mpmath python3 problems/mixed/verify.py data/mixed/one-each-circle-5.json   # prove and finalise
    uv run -q --with mpmath python3 problems/mixed/verify.py --check data/mixed/*.json         # check only
