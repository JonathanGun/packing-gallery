# Malfatti stars

**Problem.** For m = 1 to 20, place m pieces of one shape, each of any size, in the regular star {n/2} with tip radius 1,
n = 5, 6, 7 or 8, with no overlaps, covering as much of the star as possible. Pieces are regular triangles, squares or
pentagons, or disks; they may touch and turn freely. The star is problems/star's fixed shape: tips at radius 1, inner
corners at radius cos(2π/n)/cos(π/n).

**Score.** The covered fraction: total piece area over star area; higher is better.

**Greedy.** Malfatti's question (1803) was the three disks in a triangle of most area. The greedy answer (place the
largest disk that fits, then the largest beside it, and so on) beats Malfatti's own three mutually tangent disks, and
V. A. Zalgaller and G. A. Los', "The solution of Malfatti's problem", J. Math. Sci. 72 (1994) 3163-3177, proved it optimal
for three. Here greedy is the baseline: m pieces, each the largest that fits beside the ones already placed.

**Data.** [`data/malfatti/`](../../data/malfatti/): the best packing found, its `method` saying where it came from
(`greedy`, `m - 1 plus a piece`, or `optimiser`). [`data/malfatti/greedy/`](../../data/malfatti/greedy/): the greedy
packings; four triangles tile the hexagram, so nothing fits beside them and greedy stops at m = 4 there. One short
sweep with `solve.py`. Then `--monotone`: where m scored below m - 1, the m - 1 packing plus the largest piece that fits
in a gap (as it stands, or with every piece shrunk by 0.1% or 1% to open gaps), polished. For triangles in the hexagram,
`--hexagram` cuts the four greedy tiles into k² smaller triangles, which covers it at m = 7, 10, 12, 13, 15, 16, 18, 19, 20. Each file stores a separating line for every pair of pieces and one for every
piece and notch.

**Solver.** `solve.py`: per piece (x, y, θ, size), per pair a separating line, per piece and notch a line through the
notch's inner corner (problems/star's containment). The penalty is the squared hinges over λ minus the covered area,
minimised with L-BFGS-B while λ falls from 1e-3 to 1e-9; then the sizes are frozen and shrunk until every hinge holds.
A greedy step is the same with the earlier pieces frozen, from several spots for the new one. Counts run 1..20 in turn;
each count starts from its greedy packing and from the best m - 1 packing plus a greedy piece, then random starts and
basin hops.

    uv run -q --with numpy --with scipy python3 problems/malfatti/solve.py disk 5 1 20 --minutes 0.2
    uv run -q --with numpy --with scipy python3 problems/malfatti/solve.py disk 5 --monotone
    uv run -q --with numpy --with scipy python3 problems/malfatti/solve.py --hexagram
    uv run -q --with numpy --with scipy python3 problems/malfatti/solve.py --selftest

**Checker.** `verify.py` proves in mpmath interval arithmetic that the pieces are of the stated kind and count, that each
pair's line separates them, that every vertex lies in the tip circle and that each notch line keeps its piece and notch
apart; it stores the covered fraction rounded down at 1e-9.

    uv run -q --with mpmath python3 problems/malfatti/verify.py data/malfatti/*.json data/malfatti/greedy/*.json  # prove and finalise
    uv run -q --with mpmath python3 problems/malfatti/verify.py --check data/malfatti/*.json                    # check only
    uv run -q --with mpmath python3 problems/malfatti/verify.py --selftest data/malfatti/disk-5-6.json           # broken copies fail

`draw.py` draws a packing, the pieces shaded by size.
