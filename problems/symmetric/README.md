# Symmetric packings in a circle

**Problem.** Place n regular N-gons of side 1 (N = 3 to 6) in the smallest circle so that the packing has a given
symmetry: a mirror line through the centre, or k-fold rotation about the centre (k = 2 to 6). Each piece has its own
position and angle; pieces may touch.

- k-fold: the pieces come in groups of k, plus at most one in the centre, so n is a multiple of k or one more; the
  centre piece must itself be k-fold, so k divides N.
- Mirror: the pieces come in mirror pairs, plus pieces on the line, each turned so the mirror maps it to itself.

**Score.** The circle's diameter; lower is better. Each record is compared with the best packing without the symmetry
(`free`, from [`data/classic/`](../../data/classic/)).

**Data.** [`data/symmetric/`](../../data/symmetric/), one file per symmetry, N and n, in the format of
[`problems/mixed/`](../mixed/): every piece, a separating line for every pair, the circle.

**Checker.** `verify.py` proves in mpmath interval arithmetic that every pair is separated by its line and every
vertex is in the circle, and checks in floats that the vertex set maps onto itself under the symmetry.

    uv run -q --with mpmath python3 problems/symmetric/verify.py --check data/symmetric/*.json

**Solver.** `solve.py` moves one piece per group and makes the copies, with the hinges of
[`problems/mixed/solve.py`](../mixed/solve.py) on the whole packing.

    uv run -q --with numpy --with scipy python3 problems/symmetric/solve.py c3 4 9 --seconds 60
