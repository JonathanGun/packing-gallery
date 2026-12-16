# Packing on a Klein bottle, a Möbius strip and a cylinder

**Problem.** Place n copies of a regular N-gon of side 1 (N = 3 to 8), or n disks of diameter 1, on a flat Klein bottle,
Möbius strip or cylinder so that
no two overlap, and make it as small as possible. Each copy has its own position and angle; pieces may touch.
Each surface is the square [0, L) × [0, L] with its edges glued:

- Klein bottle: left and right edges glued straight, as on the torus; top and bottom glued with a flip, so a piece
  that leaves through the top comes back through the bottom mirrored (x → −x).
- Möbius strip: left and right edges glued with a flip (y → L − y); top and bottom are walls.
- Cylinder: left and right edges glued straight; top and bottom are walls.

**Score.** L; lower is better.

**Data.** [`data/klein/`](../../data/klein/), [`data/mobius/`](../../data/mobius/) and [`data/cylinder/`](../../data/cylinder/), one file
per N and n (N = 0 for disks).

**Checker.** `verify.py` proves each packing at L (1 + 1e-9) rounded up at 1e-9, in mpmath interval arithmetic, the
same way as [`problems/torus/verify.py`](../torus/verify.py): for every pair of pieces and every copy within reach
(mirrored copies included), their circumcircles are disjoint or one of their edge normals separates them; on the
Möbius strip and the cylinder every vertex is between the walls. Disks: every centre is 1 from every copy and 1/2 from the walls.

    uv run -q --with mpmath python3 problems/surfaces/verify.py --check data/klein/*.json data/mobius/*.json

**Solver.** `solve.py` searches with the separating-line hinges of [`problems/mixed/solve.py`](../mixed/solve.py),
applied between each piece and the copies of the others. n = k² squares are the k × k grid, built directly: it covers
the surface, so it is optimal. Disks use a penalty on close centres, minimised with L-BFGS while L shrinks.

    uv run -q --with numpy --with scipy python3 problems/surfaces/solve.py klein 3 7 --seconds 60
