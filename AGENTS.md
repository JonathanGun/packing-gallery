# Notes for agents

## Page copy

- As short as possible. Titles alone where a title says it.
- No subtitles or captions that restate the title.
- No numbers to look clever: no counts, stats, or values in prose. Numbers appear only as results (a score under a picture).
- Plain words, first person ("my"). No rhetorical questions, no reading instructions ("Left: ...").
- Label cases "n = 12". Links go at the bottom of the page.

## Repo

- `python3 build.py` writes the site to `docs/` (GitHub Pages serves main `/docs`). Never push a commit without `docs/index.html`.
- A category lives in `problems/<key>/` (README, verify.py, solver) and `data/<key>/`, and registers in `CATEGORIES` in `build.py`.
- Commit messages: one subject line, nothing else.
