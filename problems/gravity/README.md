# Gravity piles

**Problem.** For k = 3 to 8 and n = 1 to 12, pile n regular k-gons of inradius 0.5 (inscribed circle of diameter 1) in an open box of width 2.5
(floor y = 0, walls x = 0 and x = 2.5, no lid). Every piece must be in static equilibrium under gravity with frictionless contacts.

**Score.** The height of the pile, the highest point of any piece; lower is better.

**Gravity cup.** The same pieces in an open square cup: walls x = 0 and x = s, floor y = 0, no piece above the rim y = s.
The score is s; lower is better. In a closed box any jammed packing is balanced already: by Farkas' lemma, a packing
that cannot be moved without overlap carries contact forces that hold any load, the weights included. Without the lid
nothing holds the top layer down, so the cup asks for more than a square packing does.

**Gravity bowl.** The same pieces in the lower half of a disk of radius R centred at the origin (x² + y² ≤ R², y ≤ 0,
no lid). The score is R; lower is better. A wall contact is a vertex on the arc, pushing towards the centre; a convex
piece inside a disk meets the arc only at vertices, so there are no edge contacts with the arc.

**Tilt-proof piles.** n pieces in the open box of width 2.5, any height. The score is the largest angle θ such that the
pile, held fixed, still balances with gravity turned by θ to the left and also by θ to the right; higher is better, and
90° is the cap. Per piece the load turned by θ, divided by cos θ, is (tan θ, 1), so one LP over the contact forces gives
the interval of tan θ that balances: `t_left` and `t_right` (null when unbounded, i.e. 90°). The interval is convex, so
the pile balances at every angle in between. A pile that touches only one wall, or neither, slides at any tilt and scores
0: a score above 0 needs a chain of contacts from wall to wall.

**Balanced, not stable.** The check asks only for forces that balance every piece. A square standing on one corner
exactly over its centroid passes, though a nudge would tip it. A corner meeting a corner counts as a corner on an edge,
with that edge's normal.

**Data.** [`data/gravity/`](../../data/gravity/) and [`data/gravity-cup/`](../../data/gravity-cup/): my own piles,
found with `solve.py`, one sweep each. Each file stores the pieces, a separating line for every pair, the contacts and a
force for each. Where the sweep found no balanced pile, two constructions filled the gap:
`--columns` stacks even-sided pieces in flat columns (squares in the cup for n = 2 to 12, octagons in the cup for n = 3,
4, 8 and 9), and `--trim` drops the top piece of the n + 1 pile and settles again (triangles and squares n = 11,
pentagons n = 7 and 9 in the box; triangles n = 2, hexagons n = 7 and heptagons n = 3 in the cup). Such files say so in
`built` or `trimmed`.

**Solver.** Each try packs the pieces under a lid that comes down (the machinery of
[`problems/mixed/solve.py`](../mixed/solve.py) with a box container), then takes the lid off and settles: it minimises
the pile's potential energy plus the stiff no-overlap penalty with no margin, the weight dropping from heavy to light in
stages. A local minimum of that is a frictionless equilibrium. A settled pile counts only if the checker finds balancing
forces for it. Starts are random, flat side down, or in rows; basin hopping lifts one piece above the pile and drops it.
With `--cup` the walls follow the lid while packing; the settle keeps the width, and a pile that ends above the rim is
widened and settled again.

    uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 4 8 --minutes 2
    uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 4 8 --minutes 2 --cup
    uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py --selftest

Two simple constructions to compare against: `--columns` (even k) stands the pieces flat in as few equal columns as fit,
for every n; `--trim` takes each piece out of the n + 1 pile in turn and keeps the lowest rest that still balances.

    uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 4 --columns [--cup]
    uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 4 --trim [--cup]

**Checker.** `verify.py` proves in interval arithmetic that no two pieces overlap by more than 1e-9 (each pair's line,
with 1e-9 slack) and that every piece is in the box (for the cup: below the rim at the stored width). It finds the
contacts, vertices within 1e-9 of the floor or a wall and, between pieces, a corner on an edge (one point) or an edge on
an edge (the two ends of the shared segment). Each contact pushes along its normal with a force of at least 0. Every
piece weighs 1 (the pieces are all the same polygon, so any common weight gives the same piles). Per piece the forces
must balance the weight and have no torque about the centroid, to within 1e-6. Without `--check` it finds the forces
with a linear program, stores them and marks the file verified; `--check` rechecks the stored forces without solving.
`--selftest` builds piles that must fail: floating, tipping on a corner, leaning on a slope with nothing to hold it,
overlapping, wrong n, outside the box, above the rim of a cup.

    uv run -q --with mpmath --with scipy python3 problems/gravity/verify.py data/gravity/4-8.json      # forces, then verified
    uv run -q --with mpmath python3 problems/gravity/verify.py --check data/gravity/*.json data/gravity-cup/*.json
    uv run -q --with mpmath --with scipy python3 problems/gravity/verify.py --selftest

Bowl and tilt: `data/gravity-bowl/` and `data/gravity-tilt/`, one sweep each (`--bowl`, `--tilt`, 2 minutes per
problem), draft baselines. The bowl solver packs into a shrinking half disk, then settles with R fixed and no rim (a pile
that ends above the rim gets a bigger bowl). The tilt solver starts from the `data/gravity/` pile, random piles and
wall-to-wall rows; it moves by basin hops and by jittering every position and angle, settles each candidate (a third of
them with gravity turned by up to 35°), and keeps the best tilt LP score, ties to the lower pile. L-BFGS-B stalls on the stiff hinges with forces about 1% off
balance, which the LP rejects; both searches then run `polish`: Gauss-Newton on poses and forces together, every contact
within 1e-6 closed exactly and every piece balanced, after which the pile gets fresh separating lines and the LP again. A bowl file has
`"container": {"shape": "bowl", "R": R}`; a tilt file has `"tilt": true`, `tilt_deg` (= `score`), `t_left`, `t_right`
and `height`. The checker proves a bowl's containment (every vertex within R + 1e-9 of the centre and at most 1e-9 above the rim) and stores the arc
contacts; for a tilt file it stores forces that balance the pile at `tilt_deg` − 1e-6° on each side (`forces_left`,
`forces_right`) and rechecks them with `--check`.

    uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 5 6 --minutes 2 --bowl
    uv run -q --with numpy --with scipy --with mpmath python3 problems/gravity/solve.py 5 6 --minutes 2 --tilt
    uv run -q --with mpmath --with scipy python3 problems/gravity/verify.py data/gravity-bowl/*.json data/gravity-tilt/*.json

`draw.py` draws a pile, with `--forces` the contact forces as arrows onto the piece each one pushes.
