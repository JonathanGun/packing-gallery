# Stars

**Problem.** For P = 1 to 20, pack P equal pieces into the smallest star with n = 5, 6, 7 or 8 points, with no overlaps.
Pieces are unit-side triangles, squares or pentagons, or disks of diameter 1; they may touch and turn freely.
The star has 2n corners: tips at radius R and inner corners at radius r, alternating every π/n.

- **Fixed shape** ([`data/star/`](../../data/star/)): the regular star {n/2}, r/R = cos(2π/n)/cos(π/n). Score R.
- **Free inner radius** ([`data/star-free/`](../../data/star-free/)), shown on the site as *dented polygons*: any
  0 < r ≤ R cos(π/n); the top end is the plain n-gon. Every one of these is an isotoxal 2n-gon (all sides equal, the
  inner corners pushed in). Score the area n R r sin(π/n).

Lower is better. Twelve unit triangles tile the hexagram with arm edge 1 (R = √3); the checker proves that tiling at
R = 1.732051318.

**Data.** My own packings from `solve.py`, one sweep: each count starts once from the best packing one count lower,
then random starts and basin hops. A fixed-shape packing is also a free one, so each free count also starts once
from it and takes it where it scores lower (`--free --from-fixed`). Where P + 1 scored lower than P, P is the P + 1
packing less one piece (`--trim`).
Each file stores a separating line for every pair of pieces and one for every piece and notch.

**Solver.** `solve.py`: poses and separating lines as variables, a squared-hinge penalty minimised with L-BFGS-B while the
container shrinks. The star is its tip circle minus n notches, each a convex cone at an inner corner; a line through that
corner keeps each piece out of each notch. The free star adds r/R as a bounded variable.

    uv run -q --with numpy --with scipy python3 problems/star/solve.py square 5 1 20 --minutes 0.1 [--free]
    uv run -q --with numpy --with scipy python3 problems/star/solve.py --selftest

**Checker.** `verify.py` proves in mpmath interval arithmetic that the pieces are right, that each pair's line separates
them, that every vertex lies in the tip circle and that each notch line keeps its piece and notch apart. Without
`--check` it stores the score rounded up at 1e-9 and marks the file verified.

    uv run -q --with mpmath python3 problems/star/verify.py data/star/*.json data/star-free/*.json  # prove and finalise
    uv run -q --with mpmath python3 problems/star/verify.py --check data/star/*.json               # check only
    uv run -q --with mpmath python3 problems/star/verify.py --selftest data/star/triangle-6-12.json   # broken copies fail
