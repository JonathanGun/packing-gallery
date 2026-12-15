# Build the gallery into docs/: python3 build.py [DETAIL_DIR]
# DETAIL_DIR holds PolyPack problem details (api/spaces/torus/problems/<id>), one JSON per problem; when given, the
# best configuration of each is copied into data/torus/ first. Pages and pictures are rebuilt from data/ alone.
# A category is one function in CATEGORIES returning a dict: key (its folder name in problems/, data/ and docs/), title, blurb,
# pages, and the hooks draw, num, figure, desc, lede, with optional label (default "n"), links, after, top (HTML above
# the pictures), planned ([(group or None for the last, title)]: dimmed cards for what is not built yet) and problem (the
# problems/ folder, default key). Every page links to problems/<problem>/verify.py and data/<key>/. Add a category by adding one function; see torus_category and mixed_category.
import hashlib, html, json, math, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).parent
DOCS = ROOT / "docs"  # GitHub Pages serves this folder
SITE = "https://jonathangun.github.io/packing-gallery/"
REPO = "https://github.com/JonathanGun/packing-gallery"
SHAPE = {0: "disks", 3: "triangles", 4: "squares", 5: "pentagons", 6: "hexagons", 7: "heptagons", 8: "octagons",
         9: "nonagons", 10: "decagons", 11: "hendecagons", 12: "dodecagons"}
FAMILY = {"sq": "square torus", "hex": "hexagonal torus", "free": "free torus"}
COLOR = {0: "#3d7cc9", 3: "#d0553f", 4: "#3f9b6b", 5: "#8a5cc2", 6: "#d39a2c", 7: "#c2477e", 8: "#2f8f9d",
         9: "#7a8c2e", 10: "#b0653a", 11: "#7d7468", 12: "#5466b8"}


# ---------- torus geometry ----------
def lattice(fam, cfg, score):
    if fam == "sq": return (score, 0.0), (0.0, score)
    if fam == "hex": return (score, 0.0), (score / 2, score * math.sqrt(3) / 2)
    return tuple(cfg["lattice"]["b1"]), tuple(cfg["lattice"]["b2"])


def piece(N, x, y, t, unit="side"):
    """Vertices of a regular N-gon of side 1, or of circumradius 1 when unit is "r1", or inradius 1 when "in1"."""
    if N == 0: return None
    R = 1.0 if unit == "r1" else 1 / math.cos(math.pi / N) if unit == "in1" else 1 / (2 * math.sin(math.pi / N))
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


def poly_gap(A, B):
    """Distance between two separated convex polygons (vertex to edge, both ways); about 0 when they touch."""
    def seg(p, a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
        return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)
    return min(min(seg(p, Q[k], Q[(k + 1) % len(Q)]) for p in P for k in range(len(Q))) for P, Q in ((A, B), (B, A)))


TOUCH = 1e-5  # pieces closer than this count as touching


def contacts(rec, b1, b2):
    """How many neighbours each piece touches, across the glued edges too."""
    N, det = rec["N"], b1[0] * b2[1] - b1[1] * b2[0]
    poses = []
    for x, y, t in rec["config"]["poses"]:  # fold each centre into the base cell, so the 3 x 3 neighbouring cells are enough
        u = (x * b2[1] - y * b2[0]) / det; v = (b1[0] * y - b1[1] * x) / det
        u, v = u - math.floor(u), v - math.floor(v)
        poses.append((u * b1[0] + v * b2[0], u * b1[1] + v * b2[1], t))
    reach = 1.0 if N == 0 else 1 / math.sin(math.pi / N)  # two circumradii
    count = [0] * len(poses)
    for i, (xi, yi, ti) in enumerate(poses):
        for j in range(i, len(poses)):
            xj, yj, tj = poses[j]
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    if i == j and (a, b) <= (0, 0): continue  # a piece meets its own copies once per pair of offsets
                    ox, oy = xj + a * b1[0] + b * b2[0], yj + a * b1[1] + b * b2[1]
                    d = math.hypot(ox - xi, oy - yi)
                    if d > reach + TOUCH: continue
                    gap = d - 1 if N == 0 else poly_gap(piece(N, xi, yi, ti), piece(N, ox, oy, tj))
                    if gap < TOUCH:
                        count[i] += 1; count[j] += 1
    return count


def shade(base, c, top=6):
    """Light to dark in the page's colour as a piece touches more neighbours; grey when it touches none."""
    if c == 0: return "#c4c4c4"
    t = 0.3 + 0.7 * min(c, top) / top
    r, g, b = (int(base[k:k + 2], 16) for k in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(255 + (v - 255) * t) for v in (r, g, b))


def draw_torus(rec, px=480):
    """SVG of one torus packing: one period inside its dashed cell, the neighbouring copies faded; darker pieces touch more."""
    fam, N = rec["family"], rec["N"]
    b1, b2 = lattice(fam, rec["config"], rec["score"])
    fills = [shade(COLOR.get(N, "#555555"), c) for c in contacts(rec, b1, b2)]
    det = b1[0] * b2[1] - b1[1] * b2[0]
    cell = voronoi(b1, b2)
    xs, ys = [p[0] for p in cell], [p[1] for p in cell]
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.2
    x0, x1, y0, y1 = -half, half, -half, half
    s = px / (2 * half)
    T = lambda x, y: (round((x - x0) * s, 2), round((y1 - y) * s, 2))  # y up
    shapes = []
    for pi, (x, y, t) in enumerate(rec["config"]["poses"]):
        fc = fills[pi]
        u = (x * b2[1] - y * b2[0]) / det; v = (b1[0] * y - b1[1] * x) / det  # lattice coordinates
        u, v = u - math.floor(u), v - math.floor(v)
        cands = [((u + i) * b1[0] + (v + j) * b2[0], (u + i) * b1[1] + (v + j) * b2[1]) for i in (-2, -1, 0, 1) for j in (-2, -1, 0, 1)]
        cx, cy = min(cands, key=lambda c: c[0] ** 2 + c[1] ** 2)  # its copy in the cell
        for i in range(-2, 3):
            for j in range(-2, 3):
                ox, oy = cx + i * b1[0] + j * b2[0], cy + i * b1[1] + j * b2[1]
                if N == 0:
                    if x0 - 1 < ox < x1 + 1 and y0 - 1 < oy < y1 + 1:
                        X, Y = T(ox, oy); shapes.append(f'<circle fill="{fc}" cx="{X}" cy="{Y}" r="{round(0.5 * s, 2)}"/>')
                else:
                    P = piece(N, ox, oy, t)
                    if max(p[0] for p in P) > x0 and min(p[0] for p in P) < x1 and max(p[1] for p in P) > y0 and min(p[1] for p in P) < y1:
                        shapes.append(f'<polygon fill="{fc}" points="' + " ".join(f"{a},{b}" for a, b in (T(*p) for p in P)) + '"/>')
    body = "".join(shapes)
    cellpts = " ".join(f"{a},{b}" for a, b in (T(*p) for p in cell))
    sw = max(0.6, min(1.6, 0.03 * s))
    c = COLOR.get(N, "#555")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}">'
            f'<defs><clipPath id="c"><polygon points="{cellpts}"/></clipPath></defs>'
            f'<rect width="100%" height="100%" fill="#fff"/>'
            f'<g fill-opacity=".16" stroke="{c}" stroke-opacity=".35" stroke-width="{sw:.2f}">{body}</g>'
            f'<g clip-path="url(#c)" fill-opacity=".92" stroke="#fff" stroke-width="{sw:.2f}">{body}</g>'
            f'<polygon points="{cellpts}" fill="none" stroke="#222" stroke-width="{sw:.2f}" stroke-dasharray="{3 * sw:.1f} {2 * sw:.1f}"/></svg>')


def torus_density(rec): return rec["P"] * piece_area(rec["N"]) / cell_area(*lattice(rec["family"], rec["config"], rec["score"]))


def torus_caption(rec):
    d = torus_density(rec)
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


def torus_figure(pg, r, name):
    a, b = torus_caption(r)
    who = html.escape(r["holder"]) + (f", {r['date']}" if r.get("date") else "")
    board = f'href="https://polypack.fly.dev/#space={r["id"]}" target="_blank" rel="noopener"'
    return (f'<figure id="n{r["P"]}"><a {board}><img src="{name}" loading="lazy" alt="{r["P"]} {html.escape(pg["title"].lower())}"></a>'
            f'<figcaption><a class="t" {board}>n = {r["P"]}</a><span>{a}</span><span>{b}</span><span>{who}</span></figcaption></figure>')


# Densest packing of the plane by each shape, the dashed line on the density chart: the hexagonal disk lattice; triangles,
# squares and hexagons tile; pentagons (5 - sqrt 5)/3 and octagons (4 + 4 sqrt 2)/(5 + 4 sqrt 2) in closed form, which
# problems/torus/construct.py's lattice search reproduces (0.92128, 0.906164); heptagons its double lattice, 0.892683.
PLANE_DENSITY = {0: (math.pi / math.sqrt(12), "hexagonal lattice"), 3: (1.0, "tiles the plane"), 4: (1.0, "tiles the plane"),
                 5: ((5 - math.sqrt(5)) / 3, "densest double lattice"), 6: (1.0, "tiles the plane"),
                 7: (0.892683, "densest double lattice"), 8: ((4 + 4 * math.sqrt(2)) / (5 + 4 * math.sqrt(2)), "densest lattice")}


def nice_ticks(lo, hi, k=4):
    """About k round tick values covering [lo, hi]."""
    raw = (hi - lo) / k or 1
    step = min((m * 10 ** math.floor(math.log10(raw)) for m in (1, 2, 2.5, 5, 10)), key=lambda t: abs(t - raw))
    first = math.ceil(lo / step - 1e-9) * step
    return [round(first + i * step, 10) for i in range(int((hi - first) / step + 1e-9) + 1)]


def viz(ns, panels):
    """Charts stacked on one n axis, one series each. A panel is a dict: name, vals, fmt (value -> tooltip text) and
    optional refs [(value, or one value per n, label)] drawn dashed; log puts it on a log scale, where values at or above
    cap (or infinite) sit on the top edge labelled top. Hover or focus a column for its values; click to jump to it."""
    W, left, right, H, gap = 640, 52, 16, 104, 46
    lo_n, hi_n = min(ns), max(ns)
    X = lambda n: round(left + (W - left - right) * ((n - lo_n) / (hi_n - lo_n) if hi_n > lo_n else 0.5), 2)
    out, ys = [], []
    for k, pn in enumerate(panels):
        top = 26 + k * (H + gap)
        log, cap = pn.get("log", False), pn.get("cap", math.inf)
        f = math.log10 if log else (lambda v: v)
        refs = pn.get("refs", [])
        vals = pn["vals"] + [w for v, _ in refs for w in (v if isinstance(v, list) else [v])]
        over = any(v >= cap for v in pn["vals"])
        fin = [f(v) for v in vals if v < cap]
        lo, hi = min(fin), max(fin)
        pad = (hi - lo) * 0.08 or abs(hi) * 0.05 or 0.1
        if log: ticks = [math.log10(t) for t in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if lo - pad <= math.log10(t) <= hi + pad]
        else: ticks = nice_ticks(lo - pad, hi + pad)
        y0, y1 = min(ticks + [lo - pad]), max(ticks + [hi + pad])
        t0 = top + (16 if over else 0)  # the top band holds values off the scale
        Y = lambda v, y0=y0, y1=y1, t0=t0, top=top, f=f, cap=cap: top if v >= cap else round(t0 + (top + H - t0) * (y1 - f(v)) / (y1 - y0), 2)
        ys.append(Y)
        out.append(f'<text x="{left}" y="{top - 10}" class="vt">{pn["name"]}</text>')
        for t in ticks:
            v = 10 ** t if log else t
            out.append(f'<line x1="{left}" x2="{W - right}" y1="{Y(v)}" y2="{Y(v)}" class="vg"/>'
                       f'<text x="{left - 6}" y="{Y(v) + 4}" class="vk" text-anchor="end">{round(v, 6):g}</text>')
        if over: out.append(f'<text x="{left - 6}" y="{top + 4}" class="vk" text-anchor="end">{pn.get("top", "∞")}</text>')
        out.append(f'<line x1="{left}" x2="{W - right}" y1="{top + H}" y2="{top + H}" class="va"/>')
        for v, label in refs:
            if isinstance(v, list):
                out.append('<polyline class="vr" points="' + " ".join(f"{X(n)},{Y(w)}" for n, w in zip(ns, v)) + '"/>'
                           f'<text x="{X(ns[-1]) - 4}" y="{Y(v[-1]) + 14}" class="vk" text-anchor="end">{label}</text>')
            else:
                out.append(f'<line x1="{left}" x2="{W - right}" y1="{Y(v)}" y2="{Y(v)}" class="vr"/>'
                           f'<text x="{W - right}" y="{Y(v) - 5}" class="vk" text-anchor="end">{label}</text>')
        pts = [(X(n), Y(v)) for n, v in zip(ns, pn["vals"])]
        out.append('<polyline class="vl" points="' + " ".join(f"{a},{b}" for a, b in pts) + '"/>'
                   + "".join(f'<circle cx="{a}" cy="{b}" r="4" class="vd"/>' for a, b in pts))
    bottom = 26 + (len(panels) - 1) * (H + gap) + H
    for t in nice_ticks(lo_n, hi_n, 5):
        if lo_n <= t <= hi_n: out.append(f'<text x="{X(t)}" y="{bottom + 16}" class="vk" text-anchor="middle">{t:g}</text>')
    out.append(f'<text x="{W - right}" y="{bottom + 32}" class="vt" text-anchor="end">n</text>')
    out.append(f'<line class="vx" y1="20" y2="{bottom}"/>' + '<circle class="vh" r="6"/>' * len(panels))
    step = max((W - left - right) / max(len(ns) - 1, 1), 12)
    rows = [[pn["fmt"](v) for pn in panels for v in [pn["vals"][i]]] for i in range(len(ns))]
    for i, n in enumerate(ns):  # one column per n: the hit target spans every panel, wider than the dot
        label = ", ".join(f"{pn['name']} {t}" for pn, t in zip(panels, rows[i]))
        out.append(f'<a href="#n{n}" data-i="{i}" aria-label="n = {n}, {html.escape(label)}">'
                   f'<rect x="{X(n) - step / 2:.2f}" y="16" width="{step:.2f}" height="{bottom - 12}" fill="transparent"/></a>')
    data = json.dumps([[n, rows[i], X(n), [Y(pn["vals"][i]) for Y, pn in zip(ys, panels)]] for i, n in enumerate(ns)], separators=(",", ":"))
    names = json.dumps([pn["name"] for pn in panels])
    return (f"  <div class=\"viz\" data-pts='{html.escape(data, quote=False)}' data-names='{html.escape(names, quote=False)}'>"
            f'<svg viewBox="0 0 {W} {bottom + 40}" role="img" aria-label="{" and ".join(pn["name"] for pn in panels)} for each n">'
            f'{"".join(out)}</svg><div class="vtip" hidden></div></div>\n' + VIZ_JS)


def full(ds): return [(1.0, "full")] if max(ds) > 0.999 else []  # a dashed line at density 1 only where a packing reaches it


def torus_charts(pg):
    recs = pg["records"]
    if recs[0]["family"] not in ("sq", "hex"): return ""
    ref, name = PLANE_DENSITY.get(recs[0]["N"], (None, ""))
    return viz([r["P"] for r in recs], [
        {"name": "L", "vals": [r["score"] for r in recs], "fmt": lambda v: f"{v:.6f}"},
        {"name": "density", "vals": [torus_density(r) for r in recs], "fmt": lambda v: f"{v:.4f}",
         "refs": [(ref, name if ref == 1 else f"{name} {ref:.4f}")] if ref else []}])


def dens_panel(ds, refs=None):
    return {"name": "density", "vals": ds, "fmt": lambda v: f"{v:.4f}", "refs": full(ds) if refs is None else refs}


def curved_area(C):
    if C["shape"] == "star": return C["n"] * C["R"] * C["r"] * math.sin(math.pi / C["n"])
    tau = C["tau"]; th = 2 * math.asin(tau / 2)
    return C["s"] ** 2 * (math.sqrt(3) / 4 + (0 if tau == 0 else 3 * (th - math.sin(th)) / (2 * tau * tau)))


def curved_charts(pg):
    recs = pg["records"]
    ns, C = [r["count"] for r in recs], recs[0]["container"]
    ds = [r["count"] * piece_area(PIECE[r["piece"]]) / curved_area(r["container"]) for r in recs]
    if not C["free"]: return viz(ns, [dens_panel(ds)])
    if C["shape"] == "star":
        n = C["n"]
        shape = {"name": "r/R", "vals": [r["container"]["r"] / r["container"]["R"] for r in recs], "fmt": lambda v: f"{v:.4f}",
                 "refs": [(math.cos(math.pi / n), f"{n}-gon"), (math.cos(2 * math.pi / n) / math.cos(math.pi / n), "regular star")]}
    else:
        shape = {"name": "ρ/s", "vals": [math.inf if r["container"]["tau"] == 0 else 1 / r["container"]["tau"] for r in recs],
                 "fmt": lambda v: "∞" if v == math.inf else f"{v:.4f}" if v < 1000 else f"{v:.0f}",
                 "log": True, "cap": 100, "top": "flat", "refs": [(1.0, "Reuleaux"), (1 / math.sqrt(3), "circle")]}
    return viz(ns, [shape, dens_panel(ds)])


def consecutive_charts(pg):
    recs = pg["records"]
    return viz([r["n"] for r in recs], [dens_panel([sum(k * k for k in range(1, r["n"] + 1)) / r["container"]["size"] ** 2 for r in recs])])


def ring_charts(pg):
    recs = pg["records"]
    return viz([r["n"] for r in recs], [dens_panel([r["n"] * piece_area(r["k"]) / r["score"] for r in recs])])


def flower_charts(pg):
    """Density in the circle about the hub that holds every piece."""
    recs = pg["records"]
    out = lambda r: max(math.hypot(a, b) for _, x, y, t in r["pieces"] for a, b in piece(r["k"], x, y, t))
    return viz([r["n"] for r in recs], [dens_panel([r["n"] * piece_area(r["k"]) / (math.pi * out(r) ** 2) for r in recs])])


def gravity_charts(pg):
    recs = pg["records"]
    if recs[0].get("cup"): return viz([r["n"] for r in recs], [{"name": "s", "vals": [r["score"] for r in recs], "fmt": lambda v: f"{v:.6f}"}])
    return viz([r["n"] for r in recs], [{"name": "height", "vals": [r["score"] for r in recs], "fmt": lambda v: f"{v:.6f}",
                                         "refs": [([r["n"] * IN1_AREA(r["k"]) / GRAVITY_W for r in recs], f"area / {GRAVITY_W}")]}])


VIZ_JS = """  <script>
  document.querySelectorAll('.viz').forEach(function (v) {
    var d = JSON.parse(v.dataset.pts), names = JSON.parse(v.dataset.names), svg = v.querySelector('svg'), tip = v.querySelector('.vtip');
    var cross = v.querySelector('.vx'), hi = v.querySelectorAll('.vh');
    function row(label, value) {
      var p = document.createElement('div'), b = document.createElement('b');
      b.textContent = value; p.append(b, ' ' + label); return p;
    }
    function show(i) {
      var p = d[i], k = svg.getBoundingClientRect().width / svg.viewBox.baseVal.width;
      cross.setAttribute('x1', p[2]); cross.setAttribute('x2', p[2]); cross.style.display = 'block';
      hi.forEach(function (c, j) { c.setAttribute('cx', p[2]); c.setAttribute('cy', p[3][j]); c.style.display = 'block'; });
      var n = document.createElement('div'); n.textContent = 'n = ' + p[0];
      tip.replaceChildren.apply(tip, [n].concat(names.map(function (m, j) { return row(m, p[1][j]); })));
      tip.hidden = false;
      var x = p[2] * k, w = tip.offsetWidth;
      tip.style.left = (x + 12 + w > svg.clientWidth ? Math.max(x - 12 - w, 0) : x + 12) + 'px';
    }
    function hide() { tip.hidden = true; cross.style.display = 'none'; hi.forEach(function (c) { c.style.display = 'none'; }); }
    v.querySelectorAll('a[data-i]').forEach(function (a) {
      a.addEventListener('pointerenter', function () { show(+a.dataset.i); });
      a.addEventListener('focus', function () { show(+a.dataset.i); });
      a.addEventListener('blur', hide);
    });
    svg.addEventListener('pointerleave', hide);
  });
  </script>
"""


TORUS_INTRO = {"sq": "Square torus of side L.", "hex": "Hexagonal torus, lattice points L apart.", "free": "Any lattice; the size is the square root of its cell area."}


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
        "planned": [("Square torus", "9- to 20-gons"), ("Hexagonal torus", "9- to 20-gons")],
        "blurb": ("Pack n pieces on the smallest flat torus: a square or hexagon whose opposite edges are glued, so a piece "
                  "leaving one side comes back on the other. The dashed line marks one period."),
        "pages": pages, "draw": draw_torus, "num": lambda r: r["P"], "figure": torus_figure,
        "desc": lambda pg: f"Best known packings of {pg['title'].lower()}.",
        "lede": lambda pg: (f'{TORUS_INTRO[pg["slug"].split("/")[1].split("-")[0]]} Best known packings from '
                            '<a href="https://polypack.fly.dev/spaces/torus.html">PolyPack</a>. Darker pieces touch more neighbours; '
                            'grey ones touch none. Click one to open its board and try to beat it.'),
        "links": lambda pg: ['<a href="https://polypack.fly.dev/records.html#space=torus" target="_blank" rel="noopener">Full list on PolyPack</a>'],
        "top": torus_charts,
    }


# ---------- consecutive polygons: one regular n-gon of each n = 3..k+2, side 1, in a circle or square ----------
NAME = {3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon", 9: "nonagon",
        10: "decagon", 11: "hendecagon", 12: "dodecagon"}
# piece set: file stem and the k drawn on the category index per container
MIXED_SETS = {"one": ("one-each", {"circle": 10, "square": 10}), "staircase": ("staircase", {"circle": 6, "square": 6}),
              "halving": ("halving", {"circle": 5, "square": 5})}


def draw_mixed(rec, px=480):
    """SVG of one packing: the container outline and the pieces, each coloured by its side count."""
    S, shape = rec["container"]["size"], rec["container"]["shape"]
    half = (S if shape == "circle" else S / 2) * 1.04
    s = px / (2 * half)
    T = lambda x, y: (round((x + half) * s, 2), round((half - y) * s, 2))  # y up
    sw = max(0.6, min(1.6, 0.03 * s))
    unit = rec.get("unit", "side")
    polys = "".join(f'<polygon fill="{COLOR[n]}" points="' + " ".join(f"{a},{b}" for a, b in (T(*p) for p in piece(n, x, y, t, unit))) + '"/>'
                    for n, x, y, t in rec["pieces"])
    c = round(px / 2, 2)
    box = (f'<circle cx="{c}" cy="{c}" r="{round(S * s, 2)}"/>' if shape == "circle" else
           f'<rect x="{round((half - S / 2) * s, 2)}" y="{round((half - S / 2) * s, 2)}" width="{round(S * s, 2)}" height="{round(S * s, 2)}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}">'
            f'<rect width="100%" height="100%" fill="#fff"/>'
            f'<g fill="none" stroke="#222" stroke-width="{sw:.2f}">{box}</g>'
            f'<g fill-opacity=".85" stroke="#fff" stroke-width="{sw:.2f}" stroke-linejoin="round">{polys}</g></svg>')


def mixed_range(k):
    top = NAME[k + 2]
    return "triangle" if k == 1 else f"triangle and {top}" if k == 2 else f"triangle to {top}"


def mixed_figure(pg, r, name):
    k, shape = r["k"], r["container"]["shape"]
    score = math.ceil(r["score"] * 1e6) / 1e6  # shown rounded up, so it never claims more than was proven
    return (f'<figure id="k{k}"><img src="{name}" loading="lazy" alt="{mixed_range(k).capitalize()} in a {shape}">'
            f'<figcaption><b>k = {k}</b><span>{"r" if shape == "circle" else "s"} = {score:.6f}</span>'
            f'<span>{mixed_range(k)}</span>' + (f'<span>{html.escape(r["holder"])}</span>' if r.get("holder") else "")
            + (f'<span>circles: {CIRCLES[shape][k - 1]:.6f}</span>' if r.get("unit") == "r1" and pg["set"] == "one" else "")
            + (f'<span>one each: {math.ceil(pg["one"][k] * 1e6) / 1e6:.6f}</span>' if k in pg.get("one", {}) else "") + '</figcaption></figure>')


# Circumradius-1 pieces each fit in a unit disk, so k unit circles packed in the container bound the problem from above.
# Packomania (packomania.com, cci and csq tables): circle radius for k unit circles; square side for k unit circles.
CIRCLES = {"circle": [1 / r for r in (1, 0.5, 0.464101615138, 0.414213562373, 0.370191908159, 1 / 3, 1 / 3, 0.302593388349, 0.276768653914, 0.262258924190)],
           "square": [2, 3.4142135624, 3.9318516526, 4, 4.8284271247, 5.3282011774, 5.7320508076, 5.8637033052, 6, 6.7474415232]}


def mixed_category():
    pages = []
    for unit, shape, kind in [(u, s, "one") for u in ("side", "r1") for s in ("circle", "square")] + \
                             [("r1", s, kind) for kind in ("staircase", "halving") for s in ("circle", "square")]:
        stem = f"{MIXED_SETS[kind][0]}-{'r1-' if unit == 'r1' else ''}{shape}"
        recs = []
        for f in (ROOT / "data" / "mixed").glob(f"{stem}-*.json"):
            r = json.loads(f.read_text())
            if r.get("verified") and r.get("unit", "side") == unit: recs.append(dict(r, k=r["pieces"][-1][0] - 2))
        recs.sort(key=lambda r: r["k"])
        if not recs: continue
        one = {} if kind == "one" else {r["k"]: r["score"] for p in pages if p["slug"] == f"mixed/one-each-r1-{shape}" for r in p["records"]}
        title = {"one": "One of each", "staircase": "Decreasing counts", "halving": "Halving counts"}[kind]
        pages.append({"slug": f"mixed/{stem}", "title": f"{title} in a {shape}" + (", circumradius 1" if unit == "r1" and kind == "one" else ""),
                      "short": f"In a {shape}", "shape": shape, "unit": unit, "set": kind, "one": one,
                      "group": "Circumradius 1" if kind == "one" and unit == "r1" else title if kind != "one" else "",
                      "records": recs, "thumb": next((r for r in recs if r["k"] == MIXED_SETS[kind][1].get(shape)), recs[-1])})
    size = lambda pg: "circumradius 1" if pg["unit"] == "r1" else "side 1"
    return {
        "key": "mixed", "title": "Mixed polygons",
        "planned": [("Decreasing counts", "In a hexagon"), ("Halving counts", "In a hexagon")],
        "blurb": "Pack regular polygons, from a triangle up, into the smallest circle or square: one of each with side 1 or circumradius 1, or more of the small ones.",
        "pages": pages, "draw": draw_mixed, "num": lambda r: r["k"], "label": "k", "figure": mixed_figure,
        "desc": lambda pg: {"one": f"Smallest known {pg['shape']} holding one regular polygon of each size, from a triangle up" + (", all with circumradius 1." if pg["unit"] == "r1" else "."),
                            "staircase": f"Smallest known {pg['shape']} holding k triangles, k - 1 squares, down to one (k + 2)-gon, all with circumradius 1.",
                            "halving": f"Smallest known {pg['shape']} holding 2^(k-1) triangles, half as many squares, down to one (k + 2)-gon, all with circumradius 1."}[pg["set"]],
        "lede": lambda pg: {"one": f"Pack one regular polygon of each {'side count' if pg['unit'] == 'r1' else 'size'}, from a triangle up, "
                                   f"all with {size(pg)}, into the smallest {pg['shape']}.",
                            "staircase": f"<i>k</i> triangles, <i>k</i> − 1 squares, and so on down to one (<i>k</i> + 2)-gon, all with circumradius 1, in the smallest {pg['shape']}.",
                            "halving": f"2<sup><i>k</i>−1</sup> triangles, half as many squares, and so on down to one (<i>k</i> + 2)-gon, all with circumradius 1, in the smallest {pg['shape']}."}[pg["set"]],
        "after": lambda pg: f'Found a smaller one? <a href="{REPO}/issues/new">Open an issue.</a>',
    }


# ---------- flowers: n regular k-gons of side 1 around a circle, each touching it ----------
FLOWER_THUMB = 12  # n drawn on the category index


def draw_flower(rec, px=480):
    """SVG of one flower: the central circle (a dot when r = 0) and the pieces round it, coloured by side count."""
    k, r = rec["k"], rec["r"]
    half = max(math.hypot(a, b) for _, x, y, t in rec["pieces"] for a, b in piece(k, x, y, t)) * 1.04
    s = px / (2 * half)
    T = lambda x, y: (round((x + half) * s, 2), round((half - y) * s, 2))  # y up
    sw = max(0.6, min(1.6, 0.03 * s))
    polys = "".join(f'<polygon fill="{COLOR[k]}" points="' + " ".join(f"{a},{b}" for a, b in (T(*p) for p in piece(k, x, y, t))) + '"/>'
                    for _, x, y, t in rec["pieces"])
    c = round(px / 2, 2)
    hub = (f'<circle cx="{c}" cy="{c}" r="{round(r * s, 2)}" fill="#ecebe6" stroke="#222" stroke-width="{sw:.2f}"/>' if r > 0 else
           f'<circle cx="{c}" cy="{c}" r="{1.6 * sw:.2f}" fill="#222"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}">'
            f'<rect width="100%" height="100%" fill="#fff"/>{hub}'
            f'<g fill-opacity=".85" stroke="#fff" stroke-width="{sw:.2f}" stroke-linejoin="round">{polys}</g></svg>')


def flower_figure(pg, r, name):
    score = math.ceil(r["score"] * 1e6) / 1e6  # shown rounded up, so it never claims more than was proven
    return (f'<figure id="n{r["n"]}"><img src="{name}" loading="lazy" alt="{r["n"]} {SHAPE[r["k"]]} around a circle">'
            f'<figcaption><b>n = {r["n"]}</b><span>r = {"0" if r.get("trivial") else f"{score:.6f}"}</span></figcaption></figure>')


def flowers_category():
    pages = []
    for k in range(3, 9):
        recs = [r for r in (json.loads(f.read_text()) for f in (ROOT / "data" / "flowers").glob(f"flower-{k}-*.json")) if r.get("verified")]
        recs.sort(key=lambda r: r["n"])
        if not recs: continue
        pages.append({"slug": f"flowers/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} around a circle", "short": SHAPE[k].capitalize(),
                      "shape": SHAPE[k], "records": recs, "thumb": next((r for r in recs if r["n"] == FLOWER_THUMB), recs[-1])})
    return {
        "key": "flowers", "title": "Polygons around a circle", "top": flower_charts,
        "blurb": "Equal polygons of side 1, each touching a central circle from outside. The smallest circle wins.",
        "pages": pages, "draw": draw_flower, "num": lambda r: r["n"], "figure": flower_figure,
        "desc": lambda pg: f"Smallest known circle that n {pg['shape']} of side 1 all touch from outside.",
        "lede": lambda pg: f"My smallest circles that n {pg['shape']} of side 1 all touch from outside.",
        "after": lambda pg: f'Found a smaller one? <a href="{REPO}/issues/new">Open an issue.</a>',
    }


# ---------- ring: n regular k-gons of side 1 in the annulus of least area, both radii free ----------
def draw_ring(rec, px=480):
    """SVG of one ring: the annulus shaded between its circles (a disk when r = 0) and the pieces in it."""
    k, r, R = rec["k"], rec["r"], rec["R"]
    half = R * 1.04
    s = px / (2 * half)
    T = lambda x, y: (round((x + half) * s, 2), round((half - y) * s, 2))  # y up
    sw = max(0.6, min(1.6, 0.03 * s))
    polys = "".join(f'<polygon fill="{COLOR[k]}" points="' + " ".join(f"{a},{b}" for a, b in (T(*p) for p in piece(k, x, y, t))) + '"/>'
                    for _, x, y, t in rec["pieces"])
    c = round(px / 2, 2)
    ring = (f'<circle cx="{c}" cy="{c}" r="{round(R * s, 2)}" fill="#ecebe6" stroke="#222" stroke-width="{sw:.2f}"/>'
            + (f'<circle cx="{c}" cy="{c}" r="{round(r * s, 2)}" fill="#fff" stroke="#222" stroke-width="{sw:.2f}"/>' if r > 0 else ""))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}">'
            f'<rect width="100%" height="100%" fill="#fff"/>{ring}'
            f'<g fill-opacity=".85" stroke="#fff" stroke-width="{sw:.2f}" stroke-linejoin="round">{polys}</g></svg>')


def ring_figure(pg, r, name):
    area = math.ceil(r["score"] * 1e6) / 1e6  # shown rounded up, so it never claims more than was proven
    return (f'<figure id="n{r["n"]}"><img src="{name}" loading="lazy" alt="{r["n"]} {SHAPE[r["k"]]} in a ring">'
            f'<figcaption><b>n = {r["n"]}</b><span>area = {area:.6f}</span><span>r = {r["r"]:.4f}, R = {r["R"]:.4f}</span></figcaption></figure>')


def ring_category():
    pages = []
    for k in range(3, 9):
        recs = [r for r in (json.loads(f.read_text()) for f in (ROOT / "data" / "ring").glob(f"ring-{k}-*.json")) if r.get("verified")]
        recs.sort(key=lambda r: r["n"])
        if not recs: continue
        pages.append({"slug": f"ring/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} in a ring", "short": SHAPE[k].capitalize(),
                      "shape": SHAPE[k], "records": recs, "thumb": max(recs, key=lambda r: r["r"])})  # the widest hole
    return {
        "key": "ring", "title": "Polygons in a ring", "top": ring_charts,
        "blurb": "Equal polygons of side 1 in a ring whose two radii are both free. The smallest ring area wins.",
        "pages": pages, "draw": draw_ring, "num": lambda r: r["n"], "figure": ring_figure,
        "desc": lambda pg: f"Smallest known ring holding n {pg['shape']} of side 1.",
        "lede": lambda pg: f"My smallest rings, or disks, holding n {pg['shape']} of side 1.",
        "after": lambda pg: f'Found a smaller one? <a href="{REPO}/issues/new">Open an issue.</a>',
    }


# ---------- consecutive: equilateral triangles of sides 1..n in the smallest equilateral triangle ----------
CONSEC_THUMB = 10  # n drawn on the category index


def draw_consecutive(rec, px=480):
    """SVG of one packing: the container triangle and the pieces, larger pieces more opaque."""
    S, n = rec["container"]["size"], rec["n"]
    s, mid = px / (1.08 * S), S / (4 * math.sqrt(3))  # mid: halfway between the container's base and apex
    T = lambda x, y: (round(px / 2 + x * s, 2), round(px / 2 - (y - mid) * s, 2))
    tri = lambda side, x, y, t: [(x + side * (a - x), y + side * (b - y)) for a, b in piece(3, x, y, t)]  # piece() has side 1; scale about the centroid
    pts = lambda P: " ".join(f"{a},{b}" for a, b in (T(*v) for v in P))
    sw = max(0.6, min(1.6, 0.03 * s))
    polys = "".join(f'<polygon fill="{COLOR[3]}" fill-opacity="{0.35 + 0.6 * (side - 1) / max(n - 1, 1):.2f}" points="{pts(tri(side, x, y, t))}"/>'
                    for side, x, y, t in rec["pieces"])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}">'
            f'<rect width="100%" height="100%" fill="#fff"/>'
            f'<polygon points="{pts(tri(S, 0, 0, 0))}" fill="none" stroke="#222" stroke-width="{sw:.2f}"/>'
            f'<g stroke="#fff" stroke-width="{sw:.2f}" stroke-linejoin="round">{polys}</g></svg>')


def consecutive_figure(pg, r, name):
    score = math.ceil(r["score"] * 1e6) / 1e6  # shown rounded up, so it never claims more than was proven
    return (f'<figure id="n{r["n"]}"><img src="{name}" loading="lazy" alt="Triangles of sides 1 to {r["n"]} in a triangle">'
            f'<figcaption><b>n = {r["n"]}</b><span>s = {score:.6f}</span></figcaption></figure>')


def consecutive_category():
    recs = sorted((r for r in (json.loads(f.read_text()) for f in (ROOT / "data" / "consecutive").glob("tri-*.json")) if r.get("verified")),
                  key=lambda r: r["n"])
    pages = [{"slug": "consecutive/triangles", "title": "Triangles of sides 1 to n", "short": "Triangles",
              "records": recs, "thumb": next((r for r in recs if r["n"] == CONSEC_THUMB), recs[-1])}] if recs else []
    return {
        "key": "consecutive", "title": "Consecutive polygons", "top": consecutive_charts,
        "planned": [(None, "Squares"), (None, "Pentagons"), (None, "Hexagons")],
        "blurb": "Regular polygons of sides 1, 2, ..., n in the smallest polygon of the same kind.",
        "pages": pages, "draw": draw_consecutive, "num": lambda r: r["n"], "figure": consecutive_figure,
        "desc": lambda pg: "Smallest known equilateral triangle holding equilateral triangles of sides 1 to n.",
        "lede": lambda pg: "My smallest equilateral triangles holding equilateral triangles of sides 1 to <i>n</i>.",
        "after": lambda pg: f'Found a smaller one? <a href="{REPO}/issues/new">Open an issue.</a>',
    }


# ---------- gravity: n regular k-gons of inradius 1 piled in an open box of width 5, or in an open square cup ----------
GRAVITY_THUMB = 8  # n drawn on the category index
GRAVITY_W = 5
IN1_AREA = lambda k: k * math.tan(math.pi / k)  # regular k-gon of inradius 1


def draw_gravity(rec, px=480):
    """SVG of one pile: the open box or cup (box walls drawn a little above the pile, cup walls up to its rim) and the pieces."""
    k, cup = rec["k"], rec.get("cup")
    W = rec["width"] if cup else GRAVITY_W
    H = W if cup else max(rec["score"], 1)
    side = max(W, H) * 1.1
    s = px / side
    x0, y0 = (side - W) / 2, (side - H) / 2  # pile centred in the square picture
    T = lambda x, y: (round((x + x0) * s, 2), round((side - y0 - y) * s, 2))
    sw = max(0.6, min(1.6, 0.03 * s))
    polys = "".join(f'<polygon fill="{COLOR[k]}" points="' + " ".join(f"{a},{b}" for a, b in (T(*p) for p in piece(k, x, y, t, "in1"))) + '"/>'
                    for _, x, y, t in rec["pieces"])
    top = H if cup else H + min(0.5, (side - H) / 2 * 0.8)
    box = " ".join(f"{a},{b}" for a, b in (T(0, top), T(0, 0), T(W, 0), T(W, top)))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}">'
            f'<rect width="100%" height="100%" fill="#fff"/>'
            f'<polyline points="{box}" fill="none" stroke="#222" stroke-width="{2 * sw:.2f}"/>'
            f'<g fill-opacity=".85" stroke="#fff" stroke-width="{sw:.2f}" stroke-linejoin="round">{polys}</g></svg>')


def gravity_figure(pg, r, name):
    score = math.ceil(r["score"] * 1e6) / 1e6  # shown rounded up, so it never claims more than was proven
    where = "in a cup" if r.get("cup") else "piled in a box"
    return (f'<figure id="n{r["n"]}"><img src="{name}" loading="lazy" alt="{r["n"]} {SHAPE[r["k"]]} {where}">'
            f'<figcaption><b>n = {r["n"]}</b><span>{"s" if r.get("cup") else "height"} = {score:.6f}</span></figcaption></figure>')


def gravity_category(cup=False):
    key = "gravity-cup" if cup else "gravity"
    pages = []
    for k in range(3, 9):
        recs = sorted((r for r in (json.loads(f.read_text()) for f in (ROOT / "data" / key).glob(f"{k}-*.json")) if r.get("verified")),
                      key=lambda r: r["n"])
        if not recs: continue
        pages.append({"slug": f"{key}/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} in a cup" if cup else f"{SHAPE[k].capitalize()} piled in a box",
                      "short": SHAPE[k].capitalize(), "shape": SHAPE[k], "records": recs,
                      "thumb": next((r for r in recs if r["n"] == GRAVITY_THUMB), recs[-1])})
    if cup: return {
        "key": key, "problem": "gravity", "title": "Gravity cup", "top": gravity_charts,
        "blurb": "Equal polygons of inradius 1 in an open square cup, each one balanced under gravity with no friction and none above the rim. The smallest cup wins.",
        "pages": pages, "draw": draw_gravity, "num": lambda r: r["n"], "figure": gravity_figure,
        "desc": lambda pg: f"Smallest known open square cup holding n {pg['shape']} of inradius 1, balanced with no friction.",
        "lede": lambda pg: f"My smallest open square cups, as wide as they are tall, holding n {pg['shape']} of inradius 1, each piece balanced under gravity with no friction.",
        "after": lambda pg: f'Found a smaller one? <a href="{REPO}/issues/new">Open an issue.</a>',
    }
    return {
        "key": key, "title": "Gravity piles", "top": gravity_charts,
        "planned": [(None, "Lowest centre of mass"), (None, "V-shaped hopper")],
        "blurb": f"Equal polygons of inradius 1 in an open box of width {GRAVITY_W}, each one balanced under gravity with no friction. The lowest pile wins.",
        "pages": pages, "draw": draw_gravity, "num": lambda r: r["n"], "figure": gravity_figure,
        "desc": lambda pg: f"Lowest known frictionless pile of n {pg['shape']} of inradius 1 in an open box of width {GRAVITY_W}.",
        "lede": lambda pg: f"My lowest piles of n {pg['shape']} of inradius 1 in an open box of width {GRAVITY_W}, each piece balanced under gravity with no friction.",
        "after": lambda pg: f'Found a lower one? <a href="{REPO}/issues/new">Open an issue.</a>',
    }


# ---------- stars and curved triangles: equal pieces (side 1, or disks of diameter 1) in a star {n/2} or a curved triangle ----------
CURVED_THUMB = 12  # n drawn on the category index
PIECE = {"triangle": 3, "square": 4, "pentagon": 5, "disk": 0}
STAR = {5: "pentagram", 6: "hexagram", 7: "heptagram", 8: "octagram"}


def curved_outline(C, steps=24):
    """Container corners (math coordinates, y up): the star's 2n corners, or each arc of the curved triangle in steps."""
    if C["shape"] == "star":
        n = C["n"]
        return [((C["R"] if k % 2 == 0 else C["r"]) * math.cos(math.pi / 2 + k * math.pi / n),
                 (C["R"] if k % 2 == 0 else C["r"]) * math.sin(math.pi / 2 + k * math.pi / n)) for k in range(2 * n)]
    s, tau = C["s"], C["tau"]
    P = [(s / math.sqrt(3) * math.cos(a), s / math.sqrt(3) * math.sin(a)) for a in (math.pi / 2, 7 * math.pi / 6, 11 * math.pi / 6)]
    out = []
    for k in range(3):
        (ax, ay), (bx, by) = P[k], P[(k + 1) % 3]
        mx, my = (ax + bx) / 2, (ay + by) / 2
        h = math.hypot(mx, my)
        sag = 0 if tau < 1e-9 else s / tau - math.sqrt((s / tau) ** 2 - s * s / 4)  # how far the arc bulges past the chord
        for i in range(steps):  # the arc through a, the bulge point and b: a circle through three points, sampled by angle
            u = i / steps
            if sag == 0: out.append((ax + u * (bx - ax), ay + u * (by - ay))); continue
            rho = s / tau
            cx, cy = mx - (rho - sag) * mx / h, my - (rho - sag) * my / h
            a0 = math.atan2(ay - cy, ax - cx)
            d = (math.atan2(by - cy, bx - cx) - a0 + math.pi) % (2 * math.pi) - math.pi  # the short way round: arcs span at most 120 degrees
            a = a0 + u * d
            out.append((cx + rho * math.cos(a), cy + rho * math.sin(a)))
    return out


def draw_curved(rec, px=480):
    """SVG of one packing: the star or curved triangle and the pieces."""
    k, box = PIECE[rec["piece"]], curved_outline(rec["container"])
    xs, ys = [x for x, _ in box], [y for _, y in box]
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.04
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    s = px / (2 * half)
    T = lambda x, y: (round((x - cx + half) * s, 2), round((half - y + cy) * s, 2))  # y up
    sw = max(0.6, min(1.6, 0.03 * s))
    pts = lambda P: " ".join(f"{a},{b}" for a, b in (T(*v) for v in P))
    if k == 0: pieces = "".join(f'<circle cx="{T(x, y)[0]}" cy="{T(x, y)[1]}" r="{round(0.5 * s, 2)}" fill="{COLOR[0]}"/>' for x, y, _ in rec["pieces"])
    else: pieces = "".join(f'<polygon fill="{COLOR[k]}" points="{pts(piece(k, x, y, t))}"/>' for x, y, t in rec["pieces"])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}">'
            f'<rect width="100%" height="100%" fill="#fff"/>'
            f'<polygon points="{pts(box)}" fill="#ecebe6" stroke="#222" stroke-width="{sw:.2f}" stroke-linejoin="round"/>'
            f'<g fill-opacity=".85" stroke="#fff" stroke-width="{sw:.2f}" stroke-linejoin="round">{pieces}</g></svg>')


def curved_figure(pg, r, name):
    score, C = math.ceil(r["score"] * 1e6) / 1e6, r["container"]  # shown rounded up, so it never claims more than was proven
    if C["shape"] == "star": val = f"area = {score:.6f}</span><span>r/R = {C['r'] / C['R']:.4f}" if C["free"] else f"R = {score:.6f}"
    else:
        rs = "∞" if C["tau"] == 0 else f"{1 / C['tau']:.4f}" if C["tau"] > 1e-3 else f"{1 / C['tau']:.0f}"
        val = f"area = {score:.6f}</span><span>ρ/s = {rs}" if C["free"] else f"s = {score:.6f}"
    return (f'<figure id="n{r["count"]}"><img src="{name}" loading="lazy" alt="{r["count"]} {pg["shape"]} in a {pg["box"]}">'
            f'<figcaption><b>n = {r["count"]}</b><span>{val}</span></figcaption></figure>')


def curved_records(key, stem):
    return sorted((r for r in (json.loads(f.read_text()) for f in (ROOT / "data" / key).glob(f"{stem}-*.json")) if r.get("verified")),
                  key=lambda r: r["count"])


def unit(shape): return "diameter 1" if shape == "disks" else "side 1"


def star_category(free=False):
    key, pages = ("star-free" if free else "star"), []
    for n in STAR:
        for p, k in PIECE.items():
            recs = curved_records(key, f"{p}-{n}")
            if not recs: continue
            box = f"dented {NAME[n]}" if free else STAR[n]
            pages.append({"slug": f"{key}/{SHAPE[k]}-{n}", "title": f"{SHAPE[k].capitalize()} in a {box}", "short": SHAPE[k].capitalize(),
                          "group": f"Dented {NAME[n]}" if free else f"{STAR[n].capitalize()} {{{n}/2}}", "shape": SHAPE[k], "box": box, "n": n,
                          "records": recs, "thumb": next((r for r in recs if r["count"] == CURVED_THUMB), recs[-1])})
    return {
        "key": key, "problem": "star", "title": "Dented polygons" if free else "Stars", "top": curved_charts,
        "planned": [] if free else [("{n/3} stars", "Heptagram {7/3}"), ("{n/3} stars", "Octagram {8/3}"), ("Free sizes", "Pieces of any size")],
        "blurb": ("Equal pieces in the polygon of least area whose sides are pushed inward, from a plain polygon to a spiky star." if free else
                  "Equal polygons of side 1, or disks of diameter 1, in the smallest regular star with 5 to 8 points."),
        "pages": pages, "draw": draw_curved, "num": lambda r: r["count"], "figure": curved_figure,
        "desc": lambda pg: (f"Least-area known {pg['box']} holding n {pg['shape']} of {unit(pg['shape'])}." if free else
                            f"Smallest known {pg['box']} holding n {pg['shape']} of {unit(pg['shape'])}."),
        "lede": lambda pg: (f"My least-area {pg['box']}s holding n {pg['shape']} of {unit(pg['shape'])}, the depth of the dents free." if free else
                            f"My smallest {pg['box']}s holding n {pg['shape']} of {unit(pg['shape'])}."),
        "after": lambda pg: f'Found a smaller one? <a href="{REPO}/issues/new">Open an issue.</a>',
    }


def reuleaux_category(free=False):
    key, pages = ("reuleaux-free" if free else "reuleaux"), []
    box = "curved triangle" if free else "Reuleaux triangle"
    for p, k in PIECE.items():
        recs = curved_records(key, p)
        if not recs: continue
        pages.append({"slug": f"{key}/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} in a {box}", "short": SHAPE[k].capitalize(),
                      "shape": SHAPE[k], "box": box, "records": recs, "thumb": next((r for r in recs if r["count"] == CURVED_THUMB), recs[-1])})
    return {
        "key": key, "problem": "reuleaux", "title": "Curved triangles" if free else "Reuleaux triangles", "top": curved_charts,
        "planned": [(None, "Inward-bending arcs")] if free else [(None, "Reuleaux pentagon")],
        "blurb": ("The same pieces in a triangle whose sides are arcs of any curvature, from flat to a circle. The least area wins." if free else
                  "Equal polygons of side 1, or disks of diameter 1, in the smallest Reuleaux triangle."),
        "pages": pages, "draw": draw_curved, "num": lambda r: r["count"], "figure": curved_figure,
        "desc": lambda pg: f"{'Least-area' if free else 'Smallest'} known {box} holding n {pg['shape']} of {unit(pg['shape'])}.",
        "lede": lambda pg: (f"My least-area curved triangles holding n {pg['shape']} of {unit(pg['shape'])}, the curvature of the sides free." if free else
                            f"My smallest Reuleaux triangles holding n {pg['shape']} of {unit(pg['shape'])}."),
        "after": lambda pg: f'Found a smaller one? <a href="{REPO}/issues/new">Open an issue.</a>',
    }


CATEGORIES = [torus_category, lambda: reuleaux_category(True), reuleaux_category, lambda: star_category(True), star_category,
              consecutive_category, gravity_category, lambda: gravity_category(True), flowers_category, ring_category, mixed_category]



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
  .card figure { position: relative; }
  .card .at { position: absolute; top: .4rem; right: .4rem; padding: .05rem .4rem; border-radius: 6px; font-size: .75rem; background: rgba(20, 20, 20, .72); color: #fff; font-variant-numeric: tabular-nums; pointer-events: none; }
  .card .at:empty { display: none; }
  .card.planned { opacity: .45; cursor: default; }
  .card .ph { aspect-ratio: 1; border-radius: 8px; border: 1px solid var(--line); }
  a.card figcaption b, figcaption a.t { font-weight: 600; text-decoration: underline; text-decoration-color: var(--muted); text-underline-offset: 3px; }
  a.card:hover figcaption b, figcaption a.t:hover { text-decoration-color: currentColor; }
  figure a img { transition: opacity .15s; } figure a:hover img { opacity: .85; }
  footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--line); font-size: .85rem; color: var(--muted); }
  footer a { margin-right: 1rem; }
  .viz { --series: #257de0; position: relative; max-width: 40rem; margin: 0 0 1.75rem; }
  @media (prefers-color-scheme: dark) { .viz { --series: #338ced; } }
  .viz svg { width: 100%; height: auto; display: block; overflow: visible; font: 11px ui-sans-serif, system-ui, sans-serif; }
  .viz .vt { fill: var(--muted); font-size: 12px; }
  .viz .vk { fill: var(--muted); font-variant-numeric: tabular-nums; }
  .viz .vg { stroke: var(--line); stroke-width: 1; }
  .viz .va { stroke: var(--muted); stroke-width: 1; opacity: .5; }
  .viz .vr { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 3; }
  .viz .vl { fill: none; stroke: var(--series); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
  .viz .vd { fill: var(--series); stroke: var(--bg); stroke-width: 2; }
  .viz .vh { fill: var(--series); stroke: var(--bg); stroke-width: 2; display: none; pointer-events: none; }
  .viz .vx { stroke: var(--muted); stroke-width: 1; display: none; pointer-events: none; }
  .viz a { cursor: pointer; outline: none; }
  .vtip { position: absolute; top: 0; padding: .35rem .55rem; border: 1px solid var(--line); border-radius: 6px; background: var(--bg);
          font-size: .8rem; line-height: 1.4; color: var(--muted); pointer-events: none; white-space: nowrap; font-variant-numeric: tabular-nums; }
  .vtip b { color: var(--fg); font-weight: 600; }
"""


# Hovering a card on the index plays its page's packings in order, then it returns to its thumbnail.
GROW = """  <script>
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches)
    for (const img of document.querySelectorAll("img[data-frames]")) {
      const card = img.closest("a"), at = card.querySelector(".at"), still = img.getAttribute("src");
      const frames = img.dataset.frames.split(","), ns = img.dataset.ns.split(",");
      let timer = null, i = 0, loaded = false;
      const show = () => { img.src = frames[i]; at.textContent = img.dataset.k + " = " + ns[i]; };
      card.addEventListener("mouseenter", () => {
        if (!loaded) { frames.forEach((f) => { new Image().src = f; }); loaded = true; }
        i = 0; show(); timer = setInterval(() => { i = (i + 1) % frames.length; show(); }, 200);
      });
      card.addEventListener("mouseleave", () => { clearInterval(timer); img.src = still; at.textContent = ""; });
    }
  </script>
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
  <footer><a href="https://jonathangun.github.io/">Jonathan Yudi Gunawan</a><a href="https://polypack.fly.dev">PolyPack</a><a href="https://erich-friedman.github.io/packing/">Erich's Packing Center</a><a href="{REPO}">Source</a></footer>
</main>
</body>
</html>
"""


def build():
    cats = [c for c in (f() for f in CATEGORIES) if c["pages"]]
    sections, total = [], 0
    for cat in cats:
        groups = {}
        for pg in cat["pages"]:
            recs = pg["records"]; total += len(recs)
            out = DOCS / pg["slug"]
            (out.parent / "img").mkdir(parents=True, exist_ok=True)
            figs, ver = [], {}  # ver: picture name -> name?v=<content hash>, so Pages' cache never pairs a new caption with an old picture
            for r in recs:
                name = f"img/{Path(pg['slug']).name}-{cat['num'](r)}.svg"
                svg = cat["draw"](r)
                (out.parent / name).write_text(svg)
                ver[name] = f"{name}?v={hashlib.sha1(svg.encode()).hexdigest()[:8]}"
                figs.append(cat["figure"](pg, r, ver[name]))
            links = " · ".join(cat.get("links", lambda pg: [])(pg) + [f'<a href="{REPO}/blob/main/problems/{cat.get("problem", cat["key"])}/verify.py">My proof checker</a>',
                                                                        f'<a href="{REPO}/tree/main/data/{cat["key"]}">The packings as JSON</a>'])
            body = (f'  <h1>{html.escape(pg["title"])}</h1>\n  <p class="lede">{cat["lede"](pg)}</p>\n' + cat.get("top", lambda pg: "")(pg) +
                    f'  <div class="grid big">\n' + "\n".join(figs) + "\n  </div>\n"
                    f'  <p>{links}</p>\n' + (f'  <p>{cat["after"](pg)}</p>\n' if "after" in cat else ""))
            thumb = ver[f"img/{Path(pg['slug']).name}-{cat['num'](pg['thumb'])}.svg"]
            out.with_suffix(".html").write_text(page(pg["title"], cat["desc"](pg), pg["slug"] + ".html", body, image=f"{cat['key']}/{thumb}"))
            frames = ",".join(f"{cat['key']}/{v}" for v in ver.values())  # in record order
            ns = ",".join(str(cat["num"](r)) for r in recs)
            groups.setdefault(pg.get("group", ""), []).append(
                f'<a class="card" href="{pg["slug"]}.html"><figure><img src="{cat["key"]}/{thumb}" loading="lazy" alt="{html.escape(pg["title"])}" '
                f'data-frames="{frames}" data-ns="{ns}" data-k="{cat.get("label", "n")}">'
                f'<span class="at"></span><figcaption><b>{html.escape(pg.get("short", pg["title"]))}</b></figcaption></figure></a>')
        for g, t in cat.get("planned", []):  # dimmed, not links, after the live cards of their group (default the last)
            groups.setdefault(g if g is not None else list(groups)[-1], []).append(
                f'<div class="card planned" aria-disabled="true"><figure><div class="ph"></div><span class="at">planned</span>'
                f'<figcaption><b>{html.escape(t)}</b></figcaption></figure></div>')
        sections.append(f'  <h2>{html.escape(cat["title"])}</h2>\n  <p>{cat["blurb"]}</p>\n' + "".join(
            (f'  <h3>{html.escape(g)}</h3>\n' if g else "") + '  <div class="grid">\n' + "\n".join(cs) + "\n  </div>\n" for g, cs in groups.items()))
    body = ('  <h1>Packing gallery</h1>\n  <p class="lede">Best known packings, one page per shape, like '
            '<a href="https://erich-friedman.github.io/packing/">Erich Friedman\'s Packing Center</a>.</p>\n' + "".join(sections) + GROW)
    (DOCS / "index.html").write_text(page("Packing gallery", "Best known packings, one page per shape.",
                                          "", body, back=("https://jonathangun.github.io/", "← Jonathan Yudi Gunawan")))
    (DOCS / ".nojekyll").write_text("")
    print(f"{total} packings on {sum(len(c['pages']) for c in cats)} pages")


if __name__ == "__main__":
    if len(sys.argv) > 1: import_details(sys.argv[1])
    build()
