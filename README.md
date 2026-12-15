# Packing gallery

Pictures of the best known packings of polygons and disks, one page per shape, for problems that
[Erich Friedman's Packing Center](https://erich-friedman.github.io/packing/) does not cover. Each problem has a checker
that proves its packings with interval arithmetic.

Site: https://jonathangun.github.io/packing-gallery/

## Problems

### Packing on a torus

Code in [`problems/torus/`](problems/torus/), data in [`data/torus/`](data/torus/).

**Problem.** Place n copies of one piece on a flat torus so that no two overlap, and make the torus as small as possible.
The piece is a disk of diameter 1 or a regular N-gon of side 1, N = 3 to 8, and each copy has its own position and angle.
The torus is the plane modulo a lattice of size L:

- square: b1 = (L, 0), b2 = (0, L);
- hexagonal: b1 = (L, 0), b2 = (L/2, L √3/2).

Pieces may touch. The score is L; lower is better. The gallery has n = 1 to 50 for each shape and lattice.

**Data.** Every packing comes from the torus space of [PolyPack](https://polypack.fly.dev/spaces/torus.html): for each
problem, the better of PolyPack's research record and the site leader. Each file and each picture names its holder and
date. Thanks to PolyPack and to everyone who holds a torus record there.

**Verify.**

    uv run -q --with mpmath python3 problems/torus/verify.py --check data/torus/*.json

Records touch to within about 1e-13, so the checker proves each packing on a slightly larger torus: lattice and centres
scaled by 1 + 1e-9, rounded up at 1e-9. It prints that size, L', for each file. A file fails if any pair of pieces, at
any lattice offset, cannot be proven apart.

**Reproduce.** There is no torus solver here; the packings were found by PolyPack's users. To refresh the data from
PolyPack and rebuild:

    mkdir -p details
    for fam in sq hex; do for N in 0 3 4 5 6 7 8; do for n in $(seq 1 50); do
      curl -sf "https://polypack.fly.dev/api/spaces/torus/problems/torus/$fam/$N/$n" -o "details/$fam-$N-$n.json"; sleep 1
    done; done; done
    python3 build.py details

### Consecutive polygons

Code in [`problems/mixed/`](problems/mixed/), data in [`data/mixed/`](data/mixed/).

**Problem.** For k = 1 to 10, pack one regular n-gon of side 1 for each n = 3, 4, ..., k + 2 (a triangle, a square,
a pentagon, and so on) into the smallest circle or the smallest square, with no overlaps. The score is the radius r of the
circle or the side s of the square; lower is better.

**Data.** My own packings, found with `problems/mixed/solve.py`. Each file stores, for every pair of pieces, a line that
separates them; the checker uses these lines as the certificate.

**Verify.**

    uv run -q --with mpmath python3 problems/mixed/verify.py --check data/mixed/*.json

**Reproduce.** Search for k = 5 in a circle for 6 minutes. The solver writes `data/mixed/one-each-circle-5.json` only if it
beats the file there. Then prove the result, which rounds the size up at 1e-9 and marks it verified, and rebuild:

    uv run -q --with numpy --with scipy python3 problems/mixed/solve.py circle 5 --minutes 6
    uv run -q --with mpmath python3 problems/mixed/verify.py data/mixed/one-each-circle-5.json
    python3 build.py

`--seed data/mixed/<file>.json` starts from a stored packing, and `--selftest` checks the solver.

## Exact values

Some packings have a closed form: the hexagram of 12 triangles has R = √3, and one triangle, square and hexagon fit a
square of side 1 + √6/4. `problems/common/verify_exact.py` snaps each stored number to a simple closed form (a rational
multiple of π for angles, else a rational or a sum of square roots), then proves the snapped packing in exact arithmetic
with SymPy. Only a packing that passes gets `exact` (the score as a SymPy string), `exact_config` and `exact_floats`;
a page then shows the closed form, e.g. `R = √3 ≈ 1.732051`, and a packing that fills its container exactly gets the
"optimal" chip. Most packings have no closed form, and the snap is only a guess, so a failed snap or proof changes nothing.

    uv run -q --with sympy python3 problems/common/verify_exact.py data/star/*.json   # snap, prove, store
    uv run -q --with sympy python3 problems/common/verify_exact.py --check data/*/*.json

## Build

    python3 build.py

This writes the site to `docs/`: `index.html`, one HTML page per shape, and an SVG per packing. GitHub Pages serves
`docs/` from `main`. Only Python's standard library is needed.

## Data format

All numbers are JSON floats. A pose `[x, y, theta]` places a regular N-gon of side 1 with vertex k at
`(x, y) + R (cos a_k, sin a_k)`, where `a_k = theta + pi/2 + 2 pi k / N` and `R = 1 / (2 sin(pi / N))`.

`data/torus/<family>-<N>-<n>.json`, one per problem:

| field | meaning |
|---|---|
| `id` | PolyPack problem id, `torus/<family>/<N>/<n>` |
| `family` | `sq` or `hex` |
| `N` | side count; 0 is a disk of diameter 1 |
| `P` | number of pieces, n |
| `score` | L, the lattice size |
| `holder`, `date` | who holds the record and since when (`date` is null for PolyPack's research record) |
| `config.poses` | one pose per piece |
| `config.lattice.L` | L as PolyPack stores it; it can be up to 1e-12 below `score`. Pages and checker use `score`. |

`data/torus-thumbs.json` picks the n shown on the index card for each page.

`data/mixed/one-each-<circle|square>-<k>.json`, one per case:

| field | meaning |
|---|---|
| `pieces` | `[n, x, y, theta]` for each piece, n = 3 to k + 2 in order |
| `container` | `shape` (`circle` or `square`) and `size`: the radius of the circle, centred on the origin, or the side of the square, centred on the origin and axis-aligned |
| `lines` | `[i, j, phi, c]` for each pair i < j: with u = (cos phi, sin phi), every vertex w of piece i has u·w ≤ c and every vertex of piece j has u·w ≥ c |
| `score` | equal to `container.size` once verified |
| `verified` | set by `problems/mixed/verify.py`; the site shows only verified files |
| `holder` | optional: who found it, shown under its picture |

## Layout

    build.py                 site generator; writes docs/
    problems/<problem>/      README.md (problem, score, data source), verify.py, and a solver if there is one
    data/<problem>/*.json    the packings
    docs/                    the generated site (do not edit by hand)
    next/                    sketches for the "Coming next" cards on the index (the NEXT list in build.py)

To add a problem `<key>`: put its README and checker in `problems/<key>/` and its packings in `data/<key>/`, then write
a `<key>_category()` function in `build.py` and add it to `CATEGORIES`. Its pages get slugs `<key>/<name>`, so they land
in `docs/<key>/` with their pictures in `docs/<key>/img/`, and each page links to `problems/<key>/verify.py` and
`data/<key>/`. `torus_category` and `mixed_category` are the two examples. If the problem has a placeholder card in
`NEXT`, delete that entry and its sketch in `next/`.

## Contributing

Anyone can beat a packing here. Send the improved JSON, in the format above, as an
[issue](https://github.com/JonathanGun/packing-gallery/issues/new) or a pull request. It must pass the problem's
checker, and it will be credited by name. A better torus packing can also be posted on PolyPack, which the torus data is
copied from.

## Licence

- Code (`build.py` and everything in `problems/`): MIT, see [LICENSE](LICENSE).
- Pages, pictures and my own packings (`docs/`, `data/mixed/`): CC BY 4.0, see [LICENSE-content.md](LICENSE-content.md).
- Torus packings (`data/torus/`) belong to the PolyPack record holders named in each file.
