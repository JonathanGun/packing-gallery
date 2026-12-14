# Packing gallery

Pictures of the best known packings of equal pieces, one page per shape, in the spirit of
[Erich Friedman's Packing Center](https://erich-friedman.github.io/packing/), for problems his pages do not cover.

Site: https://jonathangun.github.io/packing-gallery/

## Categories

- **Packing on a torus**: disks and regular 3- to 8-gons of side 1 (disks of diameter 1) on a square or hexagonal flat
  torus, n = 1 to 30. The score is the torus size L; smaller is better. Each picture shows one period in colour inside
  its dashed cell (the points nearer the origin than any other lattice point), with the wrapped copies faded around it.

## Data

`data/torus/<family>-<N>-<P>.json` holds the best configuration of each problem, from the
[PolyPack](https://polypack.fly.dev) torus space: the better of its research record and the site leader, with the
holder's name and date. Poses follow PolyPack's convention: `[x, y, theta]`, vertex k at
`(x, y) + R (cos a_k, sin a_k)`, `a_k = theta + pi/2 + 2 pi k / N`, `R = 1 / (2 sin(pi / N))`.
`data/torus-thumbs.json` picks the packing shown on the index for each page.

## Build

    python3 build.py            # pages and pictures from data/
    python3 build.py DETAILS    # first refresh data/ from PolyPack problem details (api/spaces/torus/problems/<id>)

A category is one function in `CATEGORIES` that returns its title, blurb, pages and drawing function.

## Licence

Pictures and pages CC BY 4.0; build.py MIT. Packings belong to the people named on each one.
