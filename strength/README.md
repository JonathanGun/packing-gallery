# Strength

How hard each record is to find again. Every record got 8 independent restarts of its category's own solver, each
cold from a fresh random seed (never from the record), at a fixed time budget. A record that most restarts find again
is probably the solver's best basin; one that no restart finds is a lucky or derived packing (a trim, a seeded run), or
a weak spot where more search may pay.

## Files

`strength/<cat>.json`, one per category (`torus`, `mixed`, `flowers`, `ring`, `consecutive`, `star`, `star-free`,
`reuleaux`, `reuleaux-free`), maps the record's file name in `data/<cat>/` (without `.json`) to:

| key | meaning |
| --- | --- |
| `runs` | restarts that finished (8) |
| `hits` | restarts that ended within 1e-6 relative of the record, or better (the current record, after any improvement) |
| `best` | the best score any restart reached |
| `budget_s` | seconds per restart |
| `improved` | a restart beat the record by more than 1e-6 relative and was proven |
| `record` | the record the hits count against |
| `record_before` | the record before a restart improved it (only when `improved`) |
| `hits_1e9` | the same count at 1e-9 relative |
| `values` | the 8 restart scores, sorted |

Lower scores are better in every category.

## Rule

- **likely optimal:** `hits` ≥ 3 of 8
- **weak:** `hits` ≤ 1

## Tolerance

A hit counts at 1e-6 relative, not 1e-9. The solvers shrink the container until the step falls under 2e-8 with a 1e-7
hinge margin, so restarts that land in the record's basin stop 1e-8 to 3e-8 apart (ring-4-5 restarts at +1.8e-8 and
+2.8e-8 of the record, flower-4-9 at −1.7e-8 to −3.1e-8). At 1e-9 a restart in the same basin counts or not by chance.
`hits_1e9` keeps the stricter count. The same 1e-6 bar decides an improvement: a restart better by less than that is
the record's own packing stopped a little later, and the record stays.

## Improvements

A restart better than its record by more than 1e-6 relative is proven with the category's `verify.py` (which rounds
the score as for every record) and replaces the record in `data/<cat>/`. Torus records are PolyPack problems: those
were checked against the live leader, posted to PolyPack and then written to `data/torus/`. `strength/improved.json`
lists every one, old and new.

## Budgets

The budget is half of what one run of the category's original cold sweep spent on that record, so the whole batch fit
in about two hours:

| category | sweep budget per run |
| --- | --- |
| torus | 45 s (the cold arm of the PolyPack torus cloud pass: `solveSpaceProblem`, 3 rounds, no start) |
| flowers, ring | 10 + 4n s (trivial flowers: none, r = 0) |
| consecutive | 0.45n min (0.2 min for n ≤ 2) |
| mixed, one each, side 1 | 1.5 min (k ≤ 3), 5 min (k ≤ 6), 12 min |
| mixed, one each, circumradius 1 | 60 + 30k s |
| mixed, decreasing counts | 0.3, 0.6, 1.2, 2.5, 5, 7, 11, 15, 20, 27 min for k = 1..10 |
| mixed, halving counts | 0.5, 1.5, 5, 12, 28, 43 min for k = 1..6 |
| star, star-free, reuleaux, reuleaux-free | 0.1 + 0.03P min per count (no start from P − 1) |

Gravity piles are not measured yet: they were being regenerated.

The python runs went to Claude cloud sessions (4 cpus each) and some local cores. Cloud cpus ran 10 to 50% slower
than the machine the sweep budgets came from (repair bench 0.70 to 1.5 s against 0.63 s), so a cloud restart had a
little less search than its budget says. Lost sessions were run again, so every record has 8 runs.

## Running it

    python3 strength/restart.py tasks TASKS.jsonl 0.5                       # 8 runs per record at half the sweep budget
    uv run -q --with numpy --with scipy python3 strength/restart.py one TASKS.jsonl LINE OUT.jsonl
    uv run -q --with numpy --with scipy python3 strength/restart.py better OUT*.jsonl   # prove and write improvements
    python3 strength/restart.py tally OUT*.jsonl                            # write strength/<cat>.json

Torus tasks run in PolyPack's repo (`state/gallery-strength/torus.mts`, PolyPack's torus search).
