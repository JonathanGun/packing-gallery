# Polygons around a circle

**Problem.** For k = 3 to 8 and n = 1 to 20, place n regular k-gons of side 1 outside a circle of radius r, each touching
it, with no two overlapping. Each piece has its own position and angle. Pieces may touch each other. When n copies fit
round a single point (n times the interior angle is at most 2π), the answer is r = 0 and the case is trivial.

**Score.** The radius r; lower is better.

**Data.** [`data/flowers/`](../../data/flowers/): my own packings, found with `solve.py`. Each file stores a separating
line for every pair of pieces.

**Solver.** `solve.py` gives each piece a contact direction and a position along its own boundary, so every pose touches
the circle and stays outside it by construction. The separating lines are variables too, and L-BFGS-B minimises a
squared-hinge penalty on the pairs while the radius shrinks, with basin hopping between tries (the machinery of
[`problems/mixed/solve.py`](../mixed/solve.py)). Trivial cases are built directly, each piece with a vertex 1e-11 from
the centre.

    uv run -q --with numpy --with scipy python3 problems/flowers/solve.py 4 9 --seconds 60
    uv run -q --with numpy --with scipy python3 problems/flowers/solve.py --selftest

**Checker.** `verify.py` proves, in mpmath interval arithmetic, that each line separates its pair, that every piece lies
on the far side of a line tangent to the circle (so it is outside), and that a point of every piece is within r + 1e-9
of the centre (so it touches). Without `--check` it first sets r to the proven smallest distance, rounded down at 1e-10,
and marks the file verified.

    uv run -q --with mpmath python3 problems/flowers/verify.py data/flowers/flower-4-9.json      # prove and finalise
    uv run -q --with mpmath python3 problems/flowers/verify.py --check data/flowers/*.json      # check only
    uv run -q --with mpmath --with numpy --with scipy python3 problems/flowers/verify.py --selftest  # broken inputs fail
