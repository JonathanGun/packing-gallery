# Gravity piles

**Problem.** For k = 3 to 8 and n = 1 to 12, pile n regular k-gons of side 1 in an open box of width 4 (floor y = 0,
walls x = 0 and x = 4, no lid). Every piece must be in static equilibrium under gravity with frictionless contacts.

**Score.** The height of the pile, the highest point of any piece; lower is better.

**Balanced, not stable.** The check asks only for forces that balance every piece. A square standing on one corner
exactly over its centroid passes, though a nudge would tip it. A corner meeting a corner counts as a corner on an edge,
with that edge's normal.

**Data.** [`data/gravity/`](../../data/gravity/): my own piles, found with `solve.py`, one sweep. Each file stores the
pieces, a separating line for every pair, the contacts and a force for each. Squares n = 12 is built directly as rows of
four (`--rows`; its file says `"built"`).

**Solver.** Each try packs the pieces under a lid that comes down (the machinery of
[`problems/mixed/solve.py`](../mixed/solve.py) with a box container), then takes the lid off and settles: it minimises
the pile's potential energy plus the stiff no-overlap penalty with no margin, the weight dropping from heavy to light in
stages. A local minimum of that is a frictionless equilibrium. A settled pile counts only if the checker finds balancing
forces for it. Starts are random, flat side down, or in rows; basin hopping lifts one piece above the pile and drops it.

    uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 4 8 --minutes 2
    uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py --selftest

Where n + 1 piled lower than n, `--trim` takes each piece out of the n + 1 pile in turn and keeps the lowest rest that
still balances (squares n = 8 and 10 came from this; their files say `"trimmed"`).

    uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 4 --trim

**Checker.** `verify.py` proves in interval arithmetic that no two pieces overlap by more than 1e-9 (each pair's line,
with 1e-9 slack) and that every piece is in the box. It finds the contacts, vertices within 1e-9 of the floor or a wall
and, between pieces, a corner on an edge (one point) or an edge on an edge (the two ends of the shared segment). Each
contact pushes along its normal with a force of at least 0. Every piece weighs 1 (the pieces are all the same polygon, so
any common weight gives the same piles). Per piece the forces must balance the weight and have no torque about the
centroid, to within 1e-6. Without `--check` it finds the forces with a linear program, stores them and marks the file
verified; `--check` rechecks the stored forces without solving. `--selftest` builds piles that must fail: floating,
tipping on a corner, leaning on a slope with nothing to hold it, overlapping, wrong n, outside the box.

    uv run -q --with mpmath --with scipy python3 problems/gravity/verify.py data/gravity/4-8.json      # forces, then verified
    uv run -q --with mpmath python3 problems/gravity/verify.py --check data/gravity/*.json            # recheck stored forces
    uv run -q --with mpmath --with scipy python3 problems/gravity/verify.py --selftest

`draw.py` draws a pile, with `--forces` the contact forces as arrows onto the piece each one pushes.
