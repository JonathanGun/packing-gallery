# Curved polygons and Reuleaux polygons

**Problem.** For P = 1 to 20, pack P equal pieces into the smallest curved polygon, with no overlaps. Pieces are
unit-side triangles, squares or pentagons, or disks of diameter 1; they may touch and turn freely. The container has the
n corners of a regular n-gon of side s; each side is a circular arc through its two corners, centred on the side's
perpendicular bisector, of signed curvature τ/s.

- **Curved polygons** ([`data/curved/`](../../data/curved/)), n = 3 to 8: any τ from −2 cos(π/n) (the sides bent in
  until neighbouring arcs meet in a cusp) through 0 (the flat n-gon) to 2 sin(π/n) (the circumcircle). Score the area
  n s²/(4 tan(π/n)) + n s²(θ − sin θ)/(2τ²), θ = 2 asin(τ/2), which is less than the n-gon's when τ < 0.
- **Reuleaux polygons** ([`data/reuleaux-polygons/`](../../data/reuleaux-polygons/)), n = 3, 5, 7: each arc is centred
  on the opposite corner, its radius the longest diagonal, so τ = 2 sin(π/(2n)). Score s.

Lower is better. For n = 3 these are the curved and Reuleaux triangles of [`problems/reuleaux/`](../reuleaux/README.md),
whose packings seeded the n = 3 pages.

**Data.** My own packings from `solve.py`, one sweep, as for [stars](../star/README.md).

**Solver.** `solve.py` uses the machinery of [`problems/star/solve.py`](../star/solve.py). For every vertex and side it
keeps the signed distance past the side's arc below zero, in a form that stays finite as the arc flattens. With the
sides bent in, the shape is the n-gon less n discs, which is not convex, so it also keeps every vertex inside the n-gon
and the point of every piece edge nearest to each disc's centre outside that disc. Curved polygons add τ as a bounded
variable.

    uv run -q --with numpy --with scipy python3 problems/curved/solve.py square 5 1 20 --minutes 0.2 [--reuleaux]
    uv run -q --with numpy --with scipy python3 problems/curved/solve.py square --seeds [--reuleaux]   # n = 3 from problems/reuleaux
    uv run -q --with numpy --with scipy python3 problems/curved/solve.py --selftest

**Checker.** `verify.py` proves in mpmath interval arithmetic that the pieces are right, that each pair's line separates
them and that every piece is in the container: with the sides bent out, every vertex in every disc; bent in, every
vertex in the n-gon and outside every disc, and every polygon edge clear of every disc at its nearest point. For
Reuleaux polygons it encloses the exact τ, not the stored float. Without `--check` it stores the score rounded up at
1e-9 and marks the file verified.

    uv run -q --with mpmath python3 problems/curved/verify.py data/curved/*.json data/reuleaux-polygons/*.json  # prove and finalise
    uv run -q --with mpmath python3 problems/curved/verify.py --check data/curved/*.json                       # check only
    uv run -q --with mpmath python3 problems/curved/verify.py --selftest data/curved/square-5-8.json            # broken copies fail
