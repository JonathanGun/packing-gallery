# Curved triangles

**Problem.** For P = 1 to 20, pack P equal pieces into the smallest curved triangle, with no overlaps. Pieces are
unit-side triangles, squares or pentagons, or disks of diameter 1; they may touch and turn freely. The container has
three corners at mutual distance s; each side is an arc of radius ρ bulging outward, centred on the side's perpendicular
bisector.

- **Reuleaux triangle** ([`data/reuleaux/`](../../data/reuleaux/)): ρ = s. Score s.
- **Free curvature** ([`data/reuleaux-free/`](../../data/reuleaux-free/)): any ρ from s/√3 (the circumcircle) to ∞ (the
  flat triangle). Score the area (√3/4)s² + 3ρ²(θ − sin θ)/2, θ = 2 asin(s/2ρ).

Lower is better. The files store τ = s/ρ, from 0 (flat) to √3 (circle).

**Data.** My own packings from `solve.py`, one sweep, as for [stars](../star/README.md).

**Solver.** `solve.py` uses the machinery of [`problems/star/solve.py`](../star/solve.py). The container is the
intersection of three discs; each vertex keeps its signed distance to every disc below zero, in a form that stays finite
as ρ → ∞. Free curvature adds τ as a bounded variable.

    uv run -q --with numpy --with scipy python3 problems/reuleaux/solve.py square 1 20 --minutes 0.1 [--free]
    uv run -q --with numpy --with scipy python3 problems/reuleaux/solve.py --selftest

**Checker.** `verify.py` proves in mpmath interval arithmetic that the pieces are right, that each pair's line separates
them and that every vertex lies in all three discs. Without `--check` it stores the score rounded up at 1e-9 and marks
the file verified.

    uv run -q --with mpmath python3 problems/reuleaux/verify.py data/reuleaux/*.json data/reuleaux-free/*.json  # prove and finalise
    uv run -q --with mpmath python3 problems/reuleaux/verify.py --check data/reuleaux/*.json                    # check only
    uv run -q --with mpmath python3 problems/reuleaux/verify.py --selftest data/reuleaux/square-8.json           # broken copies fail
