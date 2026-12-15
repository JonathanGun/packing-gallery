# Classic packings

**Problem.** Place n equal pieces in the smallest container. The piece is a circle, triangle, square, pentagon or hexagon,
and so is the container: 25 pairs, n = 1 to 100.

**Data.** [`data/classic/`](../../data/classic/), one file `<N>-<M>-<n>.json` per record, copied from
[PolyPack](https://polypack.fly.dev). N and M are PolyPack's shape codes: 0 circle, 3 triangle, 4 square, 5 pentagon,
6 hexagon. Each record is the packing PolyPack draws on its records page (`/api/atlas`): the site leader, or the
published coordinates where the published value is better than every site entry or the problem is closed. Where the
leader awaits review, PolyPack draws the best reviewed entry, and the record keeps the leader in `site_leader`.
`holder` is the name as PolyPack shows it: the submitter's name for a site entry, the source's name (Erich Friedman,
Packomania, David Ellsworth) for a published packing.

**The packings belong to their holders.** This gallery only displays them; follow `polypack_url` to the problem on
PolyPack, and the source links in `pairs.json` for the published ones.

Fields: `N, M, n`; `score` (PolyPack's value: the entry's score, or the published value as printed); `source` (`site` or
`literature`); `holder`; `polypack_id` (the submission, null for a published packing); `polypack_url`
(`https://polypack.fly.dev/#p=N,M,n&record`); `container_phi`; `container` `{cx, cy, size}`, the smallest container of the
arrangement as PolyPack's own `evaluate` computes it; `pieces` `[[x, y, theta]]`; `density`; `fetched_at`. A published
packing also has `literature` (value, display, status, source URL, where the coordinates came from).

`data/classic/pairs.json` has one entry per pair: the Friedman page title and URL (null if he has none), the unit ratio
to his values, the literature sources PolyPack cites, the count fetched, how many came from each source, and `gaps`.
The two gaps, squares in a hexagon n = 25 and pentagons in a hexagon n = 3, are closed problems with a proven value and
no coordinates on PolyPack.

**Geometry** (PolyPack, `packages/geometry/src/shapes.ts`).

- A polygon piece has side 1; vertex k is at angle theta + π/2 + 2πk/N from its centre (x, y), so theta = 0 puts a vertex
  straight up. A circle piece has diameter 1; its theta is ignored.
- A polygon container's score is its side length; vertex k is at angle phi − π/2 + π/M + 2πk/M, so phi = 0 gives a
  horizontal bottom edge. A circle container's score is its diameter. The centre is free: the container is the smallest
  of its shape at the orientation `container_phi` (for a circle, the smallest enclosing circle).
- Density is total piece area over container area, with the container's size from `container.size`:
  disk π/4, N-gon N / (4 tan(π/N)); circle container π s²/4, M-gon M s² / (4 tan(π/M)).
- For a published packing, `score` is the number as the source prints it (truncated, or rounded in a few hexagon in
  triangle values), and `container.size` is the size of the coordinates themselves.

**Friedman's units.** His disks have radius 1, and he gives a circle container by its radius.

- Circles in a polygon: his side s = 2 × score.
- Polygons in a circle: his radius r = score / 2.
- Circles in a circle, polygons in a polygon: the same number.

These match the per-page ratios of the fleet's `state/friedman/live.json`. His squares-in-squares page now points to David
Ellsworth's, which is the source PolyPack cites for that pair.

**Fetch.** `fetch.mts` makes two GETs a pair (`/api/records`, `/api/atlas`), one at a time, at least max(1 s, the last
response time) apart, and needs PolyPack's geometry from a checkout of the fleet repo:

    POLYPACK=../polypack node ../polypack/vendor/PolyPack/node_modules/.bin/tsx problems/classic/fetch.mts [--refresh]

It skips pairs already in `pairs.json` unless `--refresh`. `check.py` checks counts, gaps, densities and known cases:

    python3 problems/classic/check.py

## Attribution

A record whose value equals Erich Friedman's published value (inside his cut-off window) is shown under the name and
date his page credits. `python3 problems/classic/friedman_credits.py` reads his live pages (one request a second) and
writes `data/classic/friedman.json`; `build.py` applies it.
