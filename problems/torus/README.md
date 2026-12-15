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

**Constructor.** `construct.py` builds packings from periodic plane packings instead of searching for them. A motif is
a plane packing that repeats on a lattice: rows of triangles or squares that may slide against each other, rows of disks,
the hexagon tiling, the densest lattice and double lattice of the shape, or a small record (every torus packing repeats
on its torus). For each sublattice of n cells of the motif, the linear map that takes its basis onto the torus is
measured by how far it is from a rotation and scaling. The best fits fix a cell shape inside the torus; the pieces of one
cell are then moved and turned to need the least room in that cell, the cell is repeated n times, extra pieces are
removed, and the whole packing is scaled up until no two pieces overlap (exactly, from the separating edge normals).
On a free torus the motif's own sublattice is the torus, so the packing keeps the motif's density.

    uv run -q --with numpy python3 problems/torus/construct.py --fam sq --N 3 --P 1-50 --out fits/

## Results

Two facts that hold for every n, and one conjecture. They are why some pages show an "optimal" chip and why some
density charts say the plane density is not reachable.

Write a(N) for the area of the piece and A for the area of the torus: L² on the square torus, (√3/2) L² on the
hexagonal one. Pieces do not overlap, so n a(N) ≤ A, and a torus packing repeats over the whole plane, so its density
n a(N) / A is at most the densest packing of the plane by that piece: 1 for triangles, squares and hexagons, π/√12 for
disks (Thue; Fejes Tóth).

**Theorem 1 (exact tilings are optimal).** The torus below reaches that bound, so its L is the least possible:

| piece | torus | n | L |
|---|---|---|---|
| hexagon | hexagonal | Q = a² + ab + b² | √(3Q) |
| triangle | hexagonal | 2Q, Q = a² + ab + b² | √Q |
| disk | hexagonal | Q = a² + ab + b² | √Q |
| square | square | Q = a² + b² | √Q |

*Proof.* The hexagon tiling repeats on a hexagonal lattice whose shortest vectors have length √3. The vector
v = a e₁ + b e₂ (e₁, e₂ two shortest vectors at 60°) and v turned by 60° span a sublattice of index a² + ab + b², and
it is a hexagonal lattice of side |v| = √(3(a² + ab + b²)). The tiling modulo this sublattice is a hexagonal torus
covered by Q hexagons, density 1. The triangle tiling (2 triangles per cell, shortest vector 1), the hexagonal disk
lattice (shortest vector 1, density π/√12) and the square tiling (Gaussian integers a + bi) work the same way. ∎

**Theorem 2 (some tori never reach the plane density).** No n gives density 1 for hexagons or triangles on the square
torus, or for squares on the hexagonal torus, and no n gives density π/√12 for disks on the square torus.

*Proof.* A torus packing at the plane bound lifts to a tiling (for disks, a densest packing) of the plane that is
invariant under the torus lattice.
- Hexagons and disks: the only such arrangements are the hexagon tiling and the hexagonal disk lattice. Their
  translations form a hexagonal lattice, a copy of the Eisenstein integers Z[ω] in the complex plane. A square torus
  lattice would contain some v ≠ 0 and i v, so i = i v / v would lie in Q(ω) = Q(√−3), which it does not.
- Triangles: every tiling by equal triangles is made of parallel strips of height √3/2, each a row of alternating
  triangles with period 1 that may slide against its neighbours. Take two lattice vectors v and w = v turned by 90°.
  Both move strips onto strips, so their components across the strips are b·√3/2 and b'·√3/2 for integers b, b'. The
  lattice vector u = (b' v − b w)/g, g = gcd(b, b'), lies along the strips, so it maps each strip to itself and its
  length (b² + b'²)(√3/2)/g must be an integer, which is impossible for b, b' not both 0 since √3 is irrational.
- Squares: every tiling by equal squares is made of parallel rows with period 1 that may slide. With w = v turned by
  60°, the components of v and w across the rows are integers, which forces the components along the rows to be
  rational multiples of 1/√3; the lattice vector along the rows then has length a nonzero rational multiple of 1/√3,
  not an integer. ∎

So the pages of hexagons, triangles and disks on the square torus and of squares on the hexagonal torus have no
optimal chip at any n, and their charts label the plane density as not reachable.

**Conjecture (hexagons on the hexagonal torus).** Let Q(n) be the least number of the form a² + ab + b² with
Q(n) ≥ n (1, 3, 4, 7, 9, 12, 13, 16, 19, 21, ...). For every n ≠ 5, the smallest hexagonal torus holding n unit
regular hexagons has

    L(n) = √(3 Q(n)),

the exact tiling of Q(n) hexagons with Q(n) − n of them removed. For n = Q(n) this is Theorem 1; the conjecture is that
leaving holes in the tiling cannot be beaten. At n = 5 it is beaten: L = 4.493572 < √21 = 4.582576, a layout that is
not part of a tiling ([picture](https://jonathangun.github.io/packing-gallery/torus/hex-6.html#n5)).

Evidence:
- n = 1 to 50: every record in [`data/torus/`](../../data/torus/) equals √(3 Q(n)) except n = 5, after lattice fits,
  cold and warm search on PolyPack, basin hopping from every record and eight independent restarts per n.
- n = 51 to 500: no record on [PolyPack](https://polypack.fly.dev/spaces/torus.html) is below √(3 Q(n)).

The rule is particular to hexagons. For disks, squares and triangles, layouts that shift pieces into the holes often
beat the tiling with holes (on this site: disks at n = 5, 10, 14; squares at n = 6, 11, 12; triangles at most n that
are not twice a number a² + ab + b²).
