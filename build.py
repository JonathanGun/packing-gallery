# Build the gallery: python3 build.py [DETAIL_DIR]
# DETAIL_DIR holds PolyPack problem details (api/spaces/torus/problems/<id>), one JSON per problem; when given, the
# best configuration of each is copied into data/torus/ first. Pages and pictures are rebuilt from data/ alone.
# A category is one entry of CATEGORIES: a title, a blurb, its pages, and a draw function. Add a category by adding one.
import html, json, math, os, sys
from pathlib import Path

ROOT = Path(__file__).parent
SITE = "https://jonathangun.github.io/packing-gallery/"
SHAPE = {0: "disks", 3: "triangles", 4: "squares", 5: "pentagons", 6: "hexagons", 7: "heptagons", 8: "octagons",
         9: "nonagons", 10: "decagons", 12: "dodecagons"}
FAMILY = {"sq": "square torus", "hex": "hexagonal torus", "free": "free torus"}
COLOR = {0: "#3d7cc9", 3: "#d0553f", 4: "#3f9b6b", 5: "#8a5cc2", 6: "#d39a2c", 7: "#c2477e", 8: "#2f8f9d",
         9: "#7a8c2e", 10: "#b0653a", 12: "#5466b8"}


# ---------- torus geometry ----------
def lattice(fam, cfg, score):
    if fam == "sq": return (score, 0.0), (0.0, score)
    if fam == "hex": return (score, 0.0), (score / 2, score * math.sqrt(3) / 2)
    return tuple(cfg["lattice"]["b1"]), tuple(cfg["lattice"]["b2"])


def piece(N, x, y, t):
    if N == 0: return None
    R = 1 / (2 * math.sin(math.pi / N))
    return [(x + R * math.cos(t + math.pi / 2 + 2 * math.pi * k / N), y + R * math.sin(t + math.pi / 2 + 2 * math.pi * k / N)) for k in range(N)]


def piece_area(N): return math.pi / 4 if N == 0 else N / (4 * math.tan(math.pi / N))


def cell_area(b1, b2): return abs(b1[0] * b2[1] - b1[1] * b2[0])


def voronoi(b1, b2):
    """The cell of points nearer the origin than any other lattice point (a square, or a hexagon)."""
    R = 4 * (abs(b1[0]) + abs(b1[1]) + abs(b2[0]) + abs(b2[1]))
    poly = [(-R, -R), (R, -R), (R, R), (-R, R)]
    for i, j in ((1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, -1), (-1, 1)):
        v = (i * b1[0] + j * b2[0], i * b1[1] + j * b2[1]); h = (v[0] ** 2 + v[1] ** 2) / 2
        f = lambda p: p[0] * v[0] + p[1] * v[1] - h  # <= 0 inside
        out = []
        for k in range(len(poly)):
            a, b = poly[k], poly[(k + 1) % len(poly)]
            if f(a) <= 0: out.append(a)
            if (f(a) <= 0) != (f(b) <= 0):
                t = f(a) / (f(a) - f(b)); out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        poly = out
    return poly


def draw_torus(rec, px=480):
    """SVG of one torus packing: one period in full colour inside its dashed cell, the neighbouring copies faded."""
    fam, N = rec["family"], rec["N"]
    b1, b2 = lattice(fam, rec["config"], rec["score"])
    det = b1[0] * b2[1] - b1[1] * b2[0]
    cell = voronoi(b1, b2)
    xs, ys = [p[0] for p in cell], [p[1] for p in cell]
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.2
    x0, x1, y0, y1 = -half, half, -half, half
    s = px / (2 * half)
    T = lambda x, y: (round((x - x0) * s, 2), round((y1 - y) * s, 2))  # y up
    shapes = []
    for (x, y, t) in rec["config"]["poses"]:
        u = (x * b2[1] - y * b2[0]) / det; v = (b1[0] * y - b1[1] * x) / det  # lattice coordinates
        u, v = u - math.floor(u), v - math.floor(v)
        cands = [((u + i) * b1[0] + (v + j) * b2[0], (u + i) * b1[1] + (v + j) * b2[1]) for i in (-2, -1, 0, 1) for j in (-2, -1, 0, 1)]
        cx, cy = min(cands, key=lambda c: c[0] ** 2 + c[1] ** 2)  # its copy in the cell
        for i in range(-2, 3):
            for j in range(-2, 3):
                ox, oy = cx + i * b1[0] + j * b2[0], cy + i * b1[1] + j * b2[1]
                if N == 0:
                    if x0 - 1 < ox < x1 + 1 and y0 - 1 < oy < y1 + 1:
                        X, Y = T(ox, oy); shapes.append(f'<circle cx="{X}" cy="{Y}" r="{round(0.5 * s, 2)}"/>')
                else:
                    P = piece(N, ox, oy, t)
                    if max(p[0] for p in P) > x0 and min(p[0] for p in P) < x1 and max(p[1] for p in P) > y0 and min(p[1] for p in P) < y1:
                        shapes.append('<polygon points="' + " ".join(f"{a},{b}" for a, b in (T(*p) for p in P)) + '"/>')
    body = "".join(shapes)
    cellpts = " ".join(f"{a},{b}" for a, b in (T(*p) for p in cell))
    sw = max(0.6, min(1.6, 0.03 * s))
    c = COLOR.get(N, "#555")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}">'
            f'<defs><clipPath id="c"><polygon points="{cellpts}"/></clipPath></defs>'
            f'<rect width="100%" height="100%" fill="#fff"/>'
            f'<g fill="{c}" fill-opacity=".16" stroke="{c}" stroke-opacity=".35" stroke-width="{sw:.2f}">{body}</g>'
            f'<g clip-path="url(#c)" fill="{c}" fill-opacity=".85" stroke="#fff" stroke-width="{sw:.2f}">{body}</g>'
            f'<polygon points="{cellpts}" fill="none" stroke="#222" stroke-width="{sw:.2f}" stroke-dasharray="{3 * sw:.1f} {2 * sw:.1f}"/></svg>')


def torus_caption(rec):
    b1, b2 = lattice(rec["family"], rec["config"], rec["score"])
    d = rec["P"] * piece_area(rec["N"]) / cell_area(b1, b2)
    what = "L" if rec["family"] != "free" else "√|det|"
    return f'{what} = {rec["score"]:.6f}', f'density {d:.4f}'


# ---------- data ----------
def import_details(src):
    """Best of the research record and the site leader for each problem, trimmed to what the pages need."""
    for f in sorted(Path(src).glob("*.json")):
        d = json.loads(f.read_text())
        fam, N, P = d["fields"]["family"], d["fields"]["N"], d["fields"]["P"]
        cands = []
        if d.get("certified") and d.get("certified_config"):
            cands.append((d["certified"]["score"], "PolyPack research record", None, d["certified_config"]))
        if d.get("site_best") and d.get("site_config"):
            sb = d["site_best"]; cands.append((sb["score"], sb["name"], sb["created_at"][:10], d["site_config"]))
        if not cands: continue
        score, who, when, cfg = min(cands, key=lambda c: c[0])
        out = ROOT / "data" / "torus" / f"{fam}-{N}-{P}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"id": d["id"], "family": fam, "N": N, "P": P, "score": score, "holder": who,
                                   "date": when, "config": cfg}, separators=(",", ":")))


def load_torus():
    pages = {}
    for f in sorted((ROOT / "data" / "torus").glob("*.json")):
        r = json.loads(f.read_text()); pages.setdefault((r["family"], r["N"]), []).append(r)
    return {k: sorted(v, key=lambda r: r["P"]) for k, v in pages.items()}


# ---------- categories ----------
TORUS_THUMB = {}  # (family, N) -> P drawn on the category index; filled in thumbs.json


def torus_category():
    thumbs = json.loads((ROOT / "data" / "torus-thumbs.json").read_text()) if (ROOT / "data" / "torus-thumbs.json").exists() else {}
    pages = []
    for (fam, N), recs in sorted(load_torus().items(), key=lambda kv: (["sq", "hex", "free"].index(kv[0][0]), kv[0][1])):
        pick = thumbs.get(f"{fam}-{N}")
        thumb = next((r for r in recs if r["P"] == pick), recs[len(recs) // 2])
        pages.append({"slug": f"torus/{fam}-{N}", "title": f"{SHAPE.get(N, f'{N}-gons').capitalize()} on a {FAMILY[fam]}",
                      "short": SHAPE.get(N, f"{N}-gons").capitalize(), "group": FAMILY[fam].capitalize(),
                      "records": recs, "thumb": thumb})
    return {
        "key": "torus", "title": "Packing on a torus",
        "blurb": ("A flat torus is a square, or a hexagon, whose opposite edges are glued: a piece that leaves on one "
                  "side comes back on the other. How small can the torus be and still hold n pieces? There are no walls "
                  "to waste space against, so the question is how well the shape itself packs. Each picture shows one "
                  "period in colour, inside the dashed cell, and its neighbouring copies faded around it."),
        "pages": pages, "draw": draw_torus, "caption": torus_caption,
        "intro": {"sq": "The square torus: each period is a square of side L.",
                  "hex": "The hexagonal torus: the honeycomb lattice, its copies L apart; each period is drawn as a regular hexagon.",
                  "free": "The free torus: any lattice, scored by the square root of its cell area."},
    }


CATEGORIES = [torus_category]


# ---------- pages ----------
CSS = """
  :root { --fg: #1b1b1b; --muted: #6b6b6b; --line: #e6e6e6; --bg: #fdfdfc; }
  @media (prefers-color-scheme: dark) { :root { --fg: #e8e8e6; --muted: #9a9a97; --line: #2c2c2b; --bg: #151515; } }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg); font: 16px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 60rem; margin: 0 auto; padding: 3rem 1.25rem; }
  .back { font-size: .85rem; color: var(--muted); }
  h1 { font-size: 1.5rem; font-weight: 600; margin: 1.5rem 0 .25rem; }
  .lede { color: var(--muted); margin: 0 0 1.5rem; max-width: 42rem; }
  h2 { font-size: .8rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); margin: 2.5rem 0 .5rem; }
  p { max-width: 42rem; }
  h3 { font-size: .95rem; font-weight: 600; margin: 1.5rem 0 .25rem; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(10.5rem, 1fr)); gap: 1.1rem; margin: .75rem 0; }
  .grid.big { grid-template-columns: repeat(auto-fill, minmax(13rem, 1fr)); }
  figure { margin: 0; }
  figure img { width: 100%; height: auto; aspect-ratio: 1; object-fit: contain; border-radius: 8px; display: block; background: #fff; border: 1px solid var(--line); }
  figcaption { font-size: .82rem; margin-top: .35rem; line-height: 1.35; }
  figcaption span { color: var(--muted); display: block; font-variant-numeric: tabular-nums; }
  .note { color: var(--muted); font-size: .85rem; }
  a { color: inherit; text-decoration-color: var(--line); text-underline-offset: 3px; }
  a:hover { text-decoration-color: currentColor; }
  a.card { text-decoration: none; }
  a.card:hover figcaption b { text-decoration: underline; }
  footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--line); font-size: .85rem; color: var(--muted); }
  footer a { margin-right: 1rem; }
"""


def page(title, desc, path, body, image=None, back=("../", "← Packing gallery")):
    url = SITE + path
    og = f'<meta property="og:image" content="{SITE}{image}">' if image else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="canonical" href="{url}">
<meta name="author" content="Jonathan Yudi Gunawan">
<meta property="og:type" content="website">
<meta property="og:url" content="{url}">
<meta property="og:title" content="{html.escape(title)}">
<meta property="og:description" content="{html.escape(desc)}">
{og}
<meta name="theme-color" content="#151515">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(desc)}">
<style>{CSS}</style>
</head>
<body>
<main>
  <a class="back" href="{back[0]}">{back[1]}</a>
{body}
  <footer><a href="https://jonathangun.github.io/">Jonathan Yudi Gunawan</a><a href="https://polypack.fly.dev">PolyPack</a><a href="https://erich-friedman.github.io/packing/">Erich's Packing Center</a><a href="https://github.com/JonathanGun/packing-gallery">Source</a></footer>
</main>
</body>
</html>
"""


def build():
    cats = [c() for c in CATEGORIES]
    sections, total = [], 0
    for cat in cats:
        groups = {}
        for pg in cat["pages"]:
            recs = pg["records"]; total += len(recs)
            out = ROOT / pg["slug"]
            (out.parent / "img").mkdir(parents=True, exist_ok=True)
            figs = []
            for r in recs:
                name = f"img/{Path(pg['slug']).name}-{r['P']}.svg"
                (out.parent / name).write_text(cat["draw"](r))
                a, b = cat["caption"](r)
                who = html.escape(r["holder"]) + (f", {r['date']}" if r.get("date") else "")
                figs.append(f'<figure id="n{r["P"]}"><img src="{name}" loading="lazy" alt="{r["P"]} {html.escape(pg["title"].lower())}">'
                            f'<figcaption><b>n = {r["P"]}</b><span>{a}</span><span>{b}</span><span>{who}</span></figcaption></figure>')
            ps = [r["P"] for r in recs]
            body = (f'  <h1>{html.escape(pg["title"])}</h1>\n  <p class="lede">{cat["intro"].get(pg["slug"].split("/")[1].split("-")[0], "")} '
                    f'The best known packings of n = {min(ps)} to {max(ps)}, from <a href="https://polypack.fly.dev/spaces/torus.html">PolyPack</a>. '
                    f'Smaller is better; density is the share of the cell the pieces cover.</p>\n'
                    f'  <div class="grid big">\n' + "\n".join(figs) + "\n  </div>\n")
            thumb = f"img/{Path(pg['slug']).name}-{pg['thumb']['P']}.svg"
            out.with_suffix(".html").write_text(page(pg["title"], f"Best known packings of {pg['title'].lower()}, n = {min(ps)} to {max(ps)}.",
                                                     pg["slug"] + ".html", body, image=f"{cat['key']}/{thumb}"))
            groups.setdefault(pg.get("group", ""), []).append(
                f'<a class="card" href="{pg["slug"]}.html"><figure><img src="{cat["key"]}/{thumb}" loading="lazy" alt="{html.escape(pg["title"])}">'
                f'<figcaption><b>{html.escape(pg.get("short", pg["title"]))}</b><span>n = {min(ps)}–{max(ps)}</span></figcaption></figure></a>')
        sections.append(f'  <h2>{html.escape(cat["title"])}</h2>\n  <p>{cat["blurb"]}</p>\n' + "".join(
            (f'  <h3>{html.escape(g)}</h3>\n' if g else "") + '  <div class="grid">\n' + "\n".join(cs) + "\n  </div>\n" for g, cs in groups.items()))
    body = ('  <h1>Packing gallery</h1>\n  <p class="lede">Pictures of the best known packings of equal pieces, one page per shape, in the '
            'spirit of <a href="https://erich-friedman.github.io/packing/">Erich Friedman\'s Packing Center</a>, for problems his pages '
            f'do not cover. {total} packings so far, most of them found on <a href="https://polypack.fly.dev">PolyPack</a>.</p>\n' + "".join(sections))
    (ROOT / "index.html").write_text(page("Packing gallery", "Best known packings of equal pieces on a torus and other spaces, one page per shape.",
                                          "", body, back=("https://jonathangun.github.io/", "← Jonathan Yudi Gunawan")))
    (ROOT / ".nojekyll").write_text("")
    print(f"{total} packings on {sum(len(c['pages']) for c in cats)} pages")


if __name__ == "__main__":
    if len(sys.argv) > 1: import_details(sys.argv[1])
    build()
