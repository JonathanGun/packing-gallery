# Packing on a torus

**Problem.** Place n copies of one piece on a flat torus so that no two overlap, and make the torus as small as possible.
The piece is a disk of diameter 1 or a regular N-gon of side 1 (N = 3 to 8); each copy has its own position and angle.
The torus is the plane modulo a square lattice, b1 = (L, 0), b2 = (0, L), or a hexagonal one, b1 = (L, 0),
b2 = (L/2, L √3/2). Pieces may touch.

**Score.** L; lower is better.

**Data.** [`data/torus/`](../../data/torus/), copied from the torus space of [PolyPack](https://polypack.fly.dev/spaces/torus.html):
the better of its research record and the site leader for each problem, with the holder and date. The packings belong to
their holders.

**Checker.** `verify.py` proves each packing on a torus scaled by 1 + 1e-9 (lattice and centres together), rounded up at
1e-9, and prints that size. For every pair of pieces and every lattice offset within reach it proves, in mpmath interval
arithmetic, that disk centres are at least 1 apart, or that two polygons have disjoint circumcircles or a separating line
along one of their edge normals.

    uv run -q --with mpmath python3 problems/torus/verify.py --check data/torus/*.json
