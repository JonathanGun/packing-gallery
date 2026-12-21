# Build the gallery into docs/: python3 build.py [DETAIL_DIR]
# DETAIL_DIR holds PolyPack problem details (api/spaces/torus/problems/<id>), one JSON per problem; when given, the
# best configuration of each is copied into data/torus/ first. Pages and pictures are rebuilt from data/ alone.
# A category is one function in CATEGORIES returning a dict:
#   key (its folder in data/ and docs/), problem (its folder in problems/, default key), title, blurb, pages, draw, num,
#   label (default "n"), desc, lede, alt (picture alt text), better (the word in "Found a smaller one?", None for no line),
#   links, planned ([(group or None for the last, title)]: dimmed cards for what is not built yet);
#   metrics, read by both the captions and the charts: value (the score) with vname, density, and shape with sname and sfmt;
#   spans (caption lines, default the value, the shape, then extra), chart ([(metric, refs)] panels above the pictures).
# Every page links to problems/<problem>/verify.py and data/<key>/. Add a category by adding one function.
import re, hashlib, html, json, math, os, sys, time
from pathlib import Path

ROOT = Path(__file__).parent
DOCS = Path(os.environ.get("DOCS", ROOT / "docs"))  # GitHub Pages serves docs/; PREVIEW=1 DOCS=<dir> also builds draft categories
SITE = "https://jonathangun.github.io/packing-gallery/"
REPO = "https://github.com/JonathanGun/packing-gallery"
SHAPE = {0: "disks", 3: "triangles", 4: "squares", 5: "pentagons", 6: "hexagons", 7: "heptagons", 8: "octagons"}
FAMILY = {"sq": "square torus", "hex": "hexagonal torus", "free": "free torus"}
COLOR = {0: "#3d7cc9", 3: "#d0553f", 4: "#3f9b6b", 5: "#8a5cc2", 6: "#d39a2c", 7: "#c2477e", 8: "#2f8f9d",
         9: "#7a8c2e", 10: "#b0653a", 11: "#7d7468", 12: "#5466b8"}


# ---------- torus geometry ----------
def lattice(fam, cfg, score):
    if fam == "sq": return (score, 0.0), (0.0, score)
    if fam == "hex": return (score, 0.0), (score / 2, score * math.sqrt(3) / 2)
    return tuple(cfg["lattice"]["b1"]), tuple(cfg["lattice"]["b2"])


def piece(N, x, y, t, unit="side"):
    """Vertices of a regular N-gon of side 1, or of circumradius 1 when unit is "r1", or inscribed diameter 1 when "d1"."""
    if N == 0: return None
    R = 1.0 if unit == "r1" else 0.5 / math.cos(math.pi / N) if unit == "d1" else 1 / (2 * math.sin(math.pi / N))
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


# ---------- shared drawing: every picture is a white px x px square, math coordinates (y up) mapped into it ----------
def view(half, px, cx=0.0, cy=0.0):
    """Scale and map that put the square of half-width half around (cx, cy) on the picture."""
    s = px / (2 * half)
    return s, lambda x, y: (round((x - cx + half) * s, 2), round((half - y + cy) * s, 2))


def stroke(s): return max(0.6, min(1.6, 0.03 * s))  # outline width for a picture at scale s


def pts(T, P): return " ".join(f"{a},{b}" for a, b in (T(*p) for p in P))


def poly(fill, T, P): return f'<polygon fill="{fill}" points="{pts(T, P)}"/>'


def pieces_g(sw, body): return f'<g fill-opacity=".85" stroke="#fff" stroke-width="{sw:.2f}" stroke-linejoin="round">{body}</g>'


def walls(*els):
    """A container in two layers: its fill under the pieces, its outline over them, so a piece's white spacer stroke never
    cuts the wall line. Each element carries its own fill and stroke attributes. Returns (under, over)."""
    under = "".join(re.sub(r' stroke[-a-z]*="[^"]*"', "", e) for e in els if 'fill="none"' not in e)
    over = "".join(re.sub(r' fill="[^"]*"', ' fill="none"', e) for e in els if " stroke=" in e)
    return under, over


def frame(px, body, defs=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {px} {px}" width="{px}" height="{px}">{defs}'
            f'<rect width="100%" height="100%" fill="#fff"/>{body}</svg>')


def draw_torus(rec, px=480):
    """SVG of one torus packing: one period inside its dashed cell, the neighbouring copies faded; darker pieces touch more."""
    fam, N = rec["family"], rec["N"]
    b1, b2 = lattice(fam, rec["config"], rec["score"])
    fills = [shade(COLOR.get(N, "#555555"), c) for c in contacts(rec, b1, b2)]
    det = b1[0] * b2[1] - b1[1] * b2[0]
    cell = voronoi(b1, b2)
    xs, ys = [p[0] for p in cell], [p[1] for p in cell]
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.2
    s, T = view(half, px)
    shapes = []
    for pi, (x, y, t) in enumerate(rec["config"]["poses"]):
        fc = fills[pi]
        u = (x * b2[1] - y * b2[0]) / det; v = (b1[0] * y - b1[1] * x) / det  # lattice coordinates
        u, v = u - math.floor(u), v - math.floor(v)
        cands = [((u + i) * b1[0] + (v + j) * b2[0], (u + i) * b1[1] + (v + j) * b2[1]) for i in (-2, -1, 0, 1) for j in (-2, -1, 0, 1)]
        cx, cy = min(cands, key=lambda c: c[0] ** 2 + c[1] ** 2)  # its copy in the cell
        for i in range(-2, 3):  # the periodic images that reach into the picture
            for j in range(-2, 3):
                ox, oy = cx + i * b1[0] + j * b2[0], cy + i * b1[1] + j * b2[1]
                if N == 0:
                    if -half - 1 < ox < half + 1 and -half - 1 < oy < half + 1:
                        X, Y = T(ox, oy); shapes.append(f'<circle fill="{fc}" cx="{X}" cy="{Y}" r="{round(0.5 * s, 2)}"/>')
                else:
                    P = piece(N, ox, oy, t)
                    if max(p[0] for p in P) > -half and min(p[0] for p in P) < half and max(p[1] for p in P) > -half and min(p[1] for p in P) < half:
                        shapes.append(poly(fc, T, P))
    body = "".join(shapes)
    cellpts = pts(T, cell)
    sw = stroke(s)
    c = COLOR.get(N, "#555")
    return frame(px, f'<g fill-opacity=".16" stroke="{c}" stroke-opacity=".35" stroke-width="{sw:.2f}">{body}</g>'
                     f'<g clip-path="url(#c)" fill-opacity=".92" stroke="#fff" stroke-width="{sw:.2f}">{body}</g>'
                     f'<polygon points="{cellpts}" fill="none" stroke="#222" stroke-width="{sw:.2f}" stroke-dasharray="{3 * sw:.1f} {2 * sw:.1f}"/>',
                 defs=f'<defs><clipPath id="c"><polygon points="{cellpts}"/></clipPath></defs>')


def torus_density(rec): return rec["P"] * piece_area(rec["N"]) / cell_area(*lattice(rec["family"], rec["config"], rec["score"]))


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
        r = exact_floats(dict(json.loads(f.read_text()), _id=f.stem)); pages.setdefault((r["family"], r["N"]), []).append(r)
    return {k: sorted(v, key=lambda r: r["P"]) for k, v in pages.items()}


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


def viz(ns, panels, marks=None):
    """Charts stacked on one n axis, one series each. A panel is a dict: name, vals, fmt (value -> tooltip text) and
    optional refs [(value, or one value per n, label)] drawn dashed; log puts it on a log scale, where values at or above
    cap (or infinite) sit on the top edge labelled top. Hover or focus a column for its values; click to jump to it.
    marks gives each n "proven", "trivial", "weak" or None: on the density panel proven points are larger green dots,
    trivial ones grey dots (each in the legend, and the tooltip says so) and weak ones hollow grey dots."""
    marks = marks or [None] * len(ns)
    opt = [MARK_WORDS.get(m) for m in marks]
    W, left, right, H, gap = 640, 52, 16, 104, 46
    lo_n, hi_n = min(ns), max(ns)
    X = lambda n: round(left + (W - left - right) * ((n - lo_n) / (hi_n - lo_n) if hi_n > lo_n else 0.5), 2)
    out, ys = [], []
    for k, pn in enumerate(panels):
        top = 26 + k * (H + gap)
        log, cap = pn.get("log", False), pn.get("cap", math.inf)
        f = math.log10 if log else (lambda v: v)
        refs = pn.get("refs", [])
        vals = [v for v in pn["vals"] if v is not None] + [w for v, _ in refs for w in (v if isinstance(v, list) else [v])]
        over = any(v is not None and v >= cap for v in pn["vals"])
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
        pts = [(X(n), Y(v), m) for n, v, m in zip(ns, pn["vals"], marks) if v is not None]  # None: no value at this n
        dens = pn["name"] == "density"
        dot = {None: ("4", "vd"), "proven": ("5.5", "vd vo"), "trivial": ("5", "vd vtr"), "weak": ("3.5", "vd vw")}
        out.append('<polyline class="vl" points="' + " ".join(f"{a},{b}" for a, b, _ in pts) + '"/>'
                   + "".join('<circle cx="{}" cy="{}" r="{}" class="{}"/>'.format(a, b, *dot[m if dens else None]) for a, b, m in pts))
        x = left + 66
        for m, words in MARK_WORDS.items():  # legend: each mark that occurs and its meaning, on the panel's title line
            if not dens or m not in marks: continue
            out.append(f'<circle cx="{x}" cy="{top - 14}" r="{dot[m][0]}" class="{dot[m][1]}"/>'
                       f'<text x="{x + 10}" y="{top - 10}" class="vk">{words}</text>')
            x += 30 + 6.5 * len(words)
    bottom = 26 + (len(panels) - 1) * (H + gap) + H
    for t in nice_ticks(lo_n, hi_n, 5):
        if lo_n <= t <= hi_n: out.append(f'<text x="{X(t)}" y="{bottom + 16}" class="vk" text-anchor="middle">{t:g}</text>')
    out.append(f'<text x="{W - right}" y="{bottom + 32}" class="vt" text-anchor="end">n</text>')
    out.append(f'<line class="vx" y1="20" y2="{bottom}"/>' + '<circle class="vh" r="6"/>' * len(panels))
    step = max((W - left - right) / max(len(ns) - 1, 1), 12)
    rows = [["none" if v is None else pn["fmt"](v) for pn in panels for v in [pn["vals"][i]]] for i in range(len(ns))]
    for i, n in enumerate(ns):  # one column per n: the hit target spans every panel, wider than the dot
        label = ", ".join(f"{pn['name']} {t}" for pn, t in zip(panels, rows[i])) + (f", {opt[i]}" if opt[i] else "")
        out.append(f'<a href="#n{n}" data-i="{i}" aria-label="n = {n}, {html.escape(label)}">'
                   f'<rect x="{X(n) - step / 2:.2f}" y="16" width="{step:.2f}" height="{bottom - 12}" fill="transparent"/></a>')
    data = json.dumps([[n, rows[i], X(n), [None if pn["vals"][i] is None else Y(pn["vals"][i]) for Y, pn in zip(ys, panels)]] + ([opt[i]] if opt[i] else []) for i, n in enumerate(ns)], separators=(",", ":"))
    names = json.dumps([pn["name"] for pn in panels])
    return (f"  <div class=\"viz\" data-pts='{html.escape(data, quote=False)}' data-names='{html.escape(names, quote=False)}'>"
            f'<svg viewBox="0 0 {W} {bottom + 40}" role="img" aria-label="{" and ".join(pn["name"] for pn in panels)} for each n">'
            f'{"".join(out)}</svg><div class="vtip" hidden></div></div>\n' + VIZ_JS)


def full(ds): return [(1.0, "full")] if max((d for d in ds if d is not None), default=0) > 0.999 else []  # a dashed line at density 1 only where a packing reaches it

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
      hi.forEach(function (c, j) { c.setAttribute('cx', p[2]); c.setAttribute('cy', p[3][j]); c.style.display = p[3][j] == null ? 'none' : 'block'; });
      var n = document.createElement('div'); n.textContent = 'n = ' + p[0];
      var o = document.createElement('div'); o.className = p[4] == 'trivially optimal' ? 'vot tr' : 'vot'; o.textContent = p[4];
      tip.replaceChildren.apply(tip, [n].concat(names.map(function (m, j) { return row(m, p[1][j]); }), p[4] ? [o] : []));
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

# ---------- shared category pieces ----------
def exact_floats(r):
    """A record with a proven closed form (problems/common/verify_exact.py) takes its exact numbers in place of the stored ones."""
    for k, v in r.get("exact_floats", {}).items():
        if isinstance(v, dict): r[k].update(v)
        else: r[k] = v
    return r


def records(key, pattern, num):
    """Verified records in data/<key>/ whose file names match pattern, in order of num."""
    return sorted((exact_floats(r) for r in (dict(json.loads(f.read_text()), _id=f.stem) for f in (ROOT / "data" / key).glob(pattern)) if r.get("verified")), key=num)


def pick(recs, num, want): return next((r for r in recs if num(r) == want), recs[-1])  # the record drawn on the index


def closed_form(e):
    """SymPy's string of a proven value, as text: sqrt(3) as √3, pi as π, no * signs."""
    e = re.sub(r"(\d+)\*\*\(1/4\)", r"∜\1", e)  # powers first: 3**(1/4) as ∜3, x**2 as x², x**(3/2) as x^(3/2)
    e = re.sub(r"\*\*2(?![\d.])", "²", e).replace("**", "^")
    e = re.sub(r"sqrt\((\d+)\)", r"√\1", e).replace("sqrt(", "√(").replace("pi", "π")
    return re.sub(r"(?<=\d)\*(?=\d)", "·", e).replace("*", "")  # √2·3 stays apart; other products just touch


def up6(v): return "0" if v == 0 else f"{math.ceil(v * 1e6) / 1e6:.6f}"  # rounded up, so it never claims more than was proven


def dens_fmt(v): return f"{v:.4f}"


def fills(density):
    """Optimal hook: the pieces fill the container, so nothing can be smaller. With a proven closed form the density is
    exact (1 - 1e-9 allows for float rounding); without, 1 - 1e-5, as a stored container is the proven one rounded up (the
    hexagram of 12 triangles has R = sqrt 3 + 5e-7), so a filling packing misses 1 by ~1e-6."""
    return lambda r: density(r) >= 1 - (1e-9 if "exact" in r else 1e-5)


def strength(key):
    """strength/<key>.json from the independent-restart runs: record id -> hits (or {"hits": h}); {} when absent."""
    f = ROOT / "strength" / f"{key}.json"
    return json.loads(f.read_text()) if f.exists() else {}


MARK_WORDS = {"proven": "proven optimal", "trivial": "trivially optimal"}
TIER_WORDS = {"trivial": ("Trivial", "optimal for an obvious reason, like a perfect fill"), "proven": ("Proven", "shown optimal"),
              "likely": ("Likely optimal", "3 or more of 8 independent restarts found the same value")}  # chip text, meaning


def trivial(cat, r):
    """Why a record is optimal for an obvious reason ("" when its data just says so), or None: marked trivial, one piece
    the shape of its container, or a perfect fill (fills)."""
    if r.get("trivial"): return "r = 0" if r.get("r") == 0 else ""  # flowers: the hub shrinks to a point
    if r.get("n") == 1 and r.get("N", -1) == r.get("M"): return "one piece"
    if "density" in cat and fills(cat["density"])(r): return "perfect fill"
    return None


def tier(cat, r):
    """'trivial' (optimal for an obvious reason), 'proven' (shown optimal: the category's optimal hook, which may return its
    source), 'likely' (an independent restart found it again in at least 3 of 8), or None."""
    if trivial(cat, r) is not None: return "trivial"
    if cat.get("optimal", lambda r: False)(r): return "proven"
    h = cat.setdefault("_strength", strength(cat["key"])).get(r.get("_id"))
    return "likely" if (h.get("hits", 0) if isinstance(h, dict) else h or 0) >= 3 else None


def tier_words(cat, r, t):
    """A picture's tier in its tooltip, with the reason or source where known."""
    if t == "trivial": w = trivial(cat, r); return "trivially optimal" + (f" ({w})" if w else "")
    if t == "proven": w = cat["optimal"](r); return "proven optimal" + (f" ({w})" if isinstance(w, str) else "")
    if t == "likely": return "likely optimal (found again by 3 or more of 8 restarts)"


def tier_legend(tiers):
    """One line saying what each tier on the page means."""
    return " ".join(f"{a}: {b}." for t, (a, b) in TIER_WORDS.items() if t in tiers)


def marks(cat, pg):
    """Chart mark per record: "proven", "trivial", "weak" (strength data says at most 1 hit of 8), or None. Dips stay private."""
    def mark(r):
        t = tier(cat, r)
        if t or not cat["_strength"]: return t if t in MARK_WORDS else None
        h = cat["_strength"].get(r.get("_id"))
        h = h.get("hits", 0) if isinstance(h, dict) else h
        return "weak" if h is not None and h <= 1 else None
    return [mark(r) for r in pg["records"]]


def dips(cat, pg):
    """Records whose density is more than 1% (torus 3%, its density zigzags with n) below the median of their n - 2..n + 2
    neighbours on the page. A triage signal for strength/status.json, never shown on the site."""
    if "density" not in cat: return []
    d = {cat["num"](r): cat["density"](r) for r in pg["records"]}
    out = []
    for n, v in d.items():
        nb = sorted(d[m] for m in (n - 2, n - 1, n + 1, n + 2) if m in d)
        med = (nb[len(nb) // 2] + nb[(len(nb) - 1) // 2]) / 2 if nb else None
        if med and v < (0.97 if cat["key"] == "torus" else 0.99) * med: out.append({"page": pg["slug"], "n": n, "density": round(v, 6), "median": round(med, 6)})
    return out


def chart(cat, pg):
    """The category's chart panels for this page: each a metric hook (value, density or shape) plus its dashed refs."""
    spec = cat.get("chart", [])
    spec = spec(pg) if callable(spec) else spec
    if not spec: return ""
    recs, panels = pg["records"], []
    for metric, refs in spec:
        vals = [cat[metric](r) for r in recs]
        if metric == "value": pn = {"name": cat["vname"](recs[0]), "fmt": lambda v: f"{v:.6f}"}
        elif metric == "density": pn = {"name": "density", "fmt": dens_fmt}
        else: pn = dict({"name": cat["sname"], "fmt": cat["sfmt"]}, **cat.get("saxis", {}))
        pn.update(vals=vals, refs=full(vals) if refs is None else refs(recs))
        panels.append(pn)
    return viz([cat["num"](r) for r in recs], panels, marks(cat, pg))


def spans(cat, pg, r):
    """Caption lines under a picture: the value, the shape when the category has one, then anything extra."""
    v = cat["value"](r)
    e = closed_form(r["exact"]) if "exact" in r else None
    out = [f'{cat["vname"](r)} = ' + (up6(v) if e is None else e if e.isdigit() else f"{e} ≈ {v:.6f}")]
    if "shape" in cat: out.append(f'{cat["sname"]} = {cat["sfmt"](cat["shape"](r))}')
    return out + cat.get("extra", lambda pg, r: [])(pg, r)


# ---------- torus ----------
TORUS_INTRO = {"sq": "Square torus of side L.", "hex": "Hexagonal torus, lattice points L apart.", "free": "Any lattice; the size is the square root of its cell area."}


# Where the densest plane packing cannot fit the torus: the triangular lattice (behind the triangle and hexagon tilings and
# the disk lattice) has no square sublattice, and the square lattice has no hexagonal one.
UNREACHABLE = {("sq", 0), ("sq", 3), ("sq", 6), ("hex", 4)}
PLANE_PROVEN = {0, 3, 4, 5, 6}  # plane maxima that are theorems: disks (Fejes Toth), the three tilings, pentagons (Hales and Kusner)


def torus_optimal(r):
    """A torus packing is a periodic plane packing, so one at the proven plane maximum is optimal (perfect fills are trivial)."""
    ref = PLANE_DENSITY.get(r["N"], (None,))[0]
    if r["N"] not in PLANE_PROVEN or r["family"] == "free" or torus_density(r) < ref * (1 - 1e-9): return False
    if (r["family"], r["N"]) in UNREACHABLE: print(f"BUG: torus {r['family']}-{r['N']} P={r['P']} reaches a density this torus cannot hold"); return False
    return "theorem"


def torus_chart(pg):
    recs = pg["records"]
    fam, N = recs[0]["family"], recs[0]["N"]
    if fam not in ("sq", "hex"): return []
    ref, name = PLANE_DENSITY.get(N, (None, ""))
    if (fam, N) in UNREACHABLE: name = "plane density, not reachable on this torus"
    return [("value", lambda recs: []), ("density", lambda recs: [(ref, name if ref == 1 or (fam, N) in UNREACHABLE else f"{name} {ref:.4f}")] if ref else [])]


def torus_category():
    thumbs = json.loads((ROOT / "data" / "torus-thumbs.json").read_text()) if (ROOT / "data" / "torus-thumbs.json").exists() else {}
    pages = []
    for (fam, N), recs in sorted(load_torus().items(), key=lambda kv: (["sq", "hex", "free"].index(kv[0][0]), kv[0][1])):
        pick_ = thumbs.get(f"{fam}-{N}")
        thumb = next((r for r in recs if r["P"] == pick_), recs[len(recs) // 2])
        pages.append({"slug": f"torus/{fam}-{N}", "title": f"{SHAPE.get(N, f'{N}-gons').capitalize()} on a {FAMILY[fam]}",
                      "short": SHAPE.get(N, f"{N}-gons").capitalize(), "group": FAMILY[fam].capitalize(),
                      "records": recs, "thumb": thumb})
    board = lambda r: f'href="https://polypack.fly.dev/#space={r["id"]}" target="_blank" rel="noopener"'
    cat = {
        "key": "torus", "title": "Packing on a torus", "better": None,
        "blurb": ("Pack n pieces on the smallest flat torus: a square or hexagon whose opposite edges are glued, so a piece "
                  "leaving one side comes back on the other. The dashed line marks one period."),
        "pages": pages, "draw": draw_torus, "num": lambda r: r["P"], "href": board,
        "value": lambda r: r["score"], "vname": lambda r: "L" if r["family"] != "free" else "√|det|", "density": torus_density,
        "optimal": torus_optimal,
        "alt": lambda pg, r: f'{r["P"]} {html.escape(pg["title"].lower())}',
        "desc": lambda pg: f"Best known packings of {pg['title'].lower()}.",
        "lede": lambda pg: (f'{TORUS_INTRO[pg["slug"].split("/")[1].split("-")[0]]} Best known packings from '
                            '<a href="https://polypack.fly.dev/spaces/torus.html">PolyPack</a>. Darker pieces touch more neighbours; '
                            'grey ones touch none. Click one to open its board and try to beat it.'),
        "links": lambda pg: ['<a href="https://polypack.fly.dev/records.html#space=torus" target="_blank" rel="noopener">Full list on PolyPack</a>'],
        "chart": torus_chart,
    }
    # site scores to the nearest 1e-6, or my closed form where verify_exact.py proved one, with the holder
    cat["spans"] = lambda pg, r: [spans(cat, pg, r)[0] if "exact" in r else f'{cat["vname"](r)} = {r["score"]:.6f}', f'density {dens_fmt(torus_density(r))}',
                                  html.escape(classic_holder(r["holder"])) + (f", {r['date']}" if r.get("date") else "")]
    return cat




# ---------- mixed polygons: one regular n-gon of each n = 3..k+2, side 1, in a circle or square ----------
NAME = {3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon"}
# piece set: file stem and the k drawn on the category index per container
MIXED_SETS = {"one": ("one-each", {"circle": 6, "square": 6}), "staircase": ("staircase", {"circle": 6, "square": 6}),
              "halving": ("halving", {"circle": 5, "square": 5})}


def draw_mixed(rec, px=480):
    """SVG of one packing: the container outline and the pieces, each coloured by its side count."""
    S, shape = rec["container"]["size"], rec["container"]["shape"]
    half = (S if shape == "circle" else S / 2) * 1.04
    s, T = view(half, px)
    sw = stroke(s)
    unit = rec.get("unit", "side")
    polys = "".join(poly(COLOR[n], T, piece(n, x, y, t, unit)) for n, x, y, t in rec["pieces"])
    c = round(px / 2, 2)
    st = f'fill="none" stroke="#222" stroke-width="{sw:.2f}"'
    box = (f'<circle cx="{c}" cy="{c}" r="{round(S * s, 2)}" {st}/>' if shape == "circle" else
           f'<rect x="{round((half - S / 2) * s, 2)}" y="{round((half - S / 2) * s, 2)}" width="{round(S * s, 2)}" height="{round(S * s, 2)}" {st}/>')
    under, over = walls(box)
    return frame(px, under + pieces_g(sw, polys) + over)


def mixed_range(k):
    top = NAME[k + 2]
    return "triangle" if k == 1 else f"triangle and {top}" if k == 2 else f"triangle to {top}"


# Circumradius-1 pieces each fit in a unit disk, so k unit circles packed in the container bound the problem from above.
# Packomania (packomania.com, cci and csq tables): circle radius for k unit circles; square side for k unit circles.
CIRCLES = {"circle": [1 / r for r in (1, 0.5, 0.464101615138, 0.414213562373, 0.370191908159, 1 / 3, 1 / 3, 0.302593388349, 0.276768653914, 0.262258924190)],
           "square": [2, 3.4142135624, 3.9318516526, 4, 4.8284271247, 5.3282011774, 5.7320508076, 5.8637033052, 6, 6.7474415232]}


def mixed_category():
    pages = []
    for unit, shape, kind in [("r1", s, kind) for kind in ("one", "staircase", "halving") for s in ("circle", "square")] + \
                             [("side", s, "one") for s in ("circle", "square")]:  # side 1 last
        stem = f"{MIXED_SETS[kind][0]}-{'r1-' if unit == 'r1' else ''}{shape}"
        recs = []
        for f in (ROOT / "data" / "mixed").glob(f"{stem}-*.json"):
            r = json.loads(f.read_text())
            if r.get("verified") and r.get("unit", "side") == unit: recs.append(exact_floats(dict(r, k=r["pieces"][-1][0] - 2, _id=f.stem)))
        recs.sort(key=lambda r: r["k"])
        if not recs: continue
        one = {} if kind == "one" else {r["k"]: r["score"] for p in pages if p["slug"] == f"mixed/one-each-r1-{shape}" for r in p["records"]}
        title = {"one": "One of each", "staircase": "Decreasing counts", "halving": "Halving counts"}[kind]
        pages.append({"slug": f"mixed/{stem}", "title": f"{title} in a {shape}" + (", side 1" if unit == "side" else ""),
                      "short": f"In a {shape}", "shape": shape, "unit": unit, "set": kind, "one": one,
                      "group": "Side 1" if unit == "side" else title if kind != "one" else "",  # circumradius 1 is the default
                      "records": recs, "thumb": pick(recs, lambda r: r["k"], MIXED_SETS[kind][1].get(shape))})
    size = lambda pg: "circumradius 1" if pg["unit"] == "r1" else "side 1"
    return {
        "key": "mixed", "title": "Mixed polygons",
        "planned": [("Decreasing counts", "In a hexagon", "hexagon", [3, 4, 5]), ("Halving counts", "In a hexagon", "hexagon", [3, 3, 4])],
        "blurb": "Pack regular polygons, from a triangle up, into the smallest circle or square: one of each with circumradius 1 (or side 1), or more of the small ones.",
        "pages": pages, "draw": draw_mixed, "num": lambda r: r["k"], "label": "k",
        "value": lambda r: r["score"], "vname": lambda r: "r" if r["container"]["shape"] == "circle" else "s",
        "alt": lambda pg, r: f'{mixed_range(r["k"]).capitalize()} in a {r["container"]["shape"]}',
        "extra": lambda pg, r: ([mixed_range(r["k"])] + ([html.escape(classic_holder(r["holder"]))] if r.get("holder") else [])
                                + ([f'circles: {CIRCLES[pg["shape"]][r["k"] - 1]:.6f}'] if r.get("unit") == "r1" and pg["set"] == "one" else [])
                                + ([f'one each: {up6(pg["one"][r["k"]])}'] if r["k"] in pg.get("one", {}) else [])),
        "desc": lambda pg: {"one": f"Smallest known {pg['shape']} holding one regular polygon of each size, from a triangle up" + (", all with circumradius 1." if pg["unit"] == "r1" else "."),
                            "staircase": f"Smallest known {pg['shape']} holding k triangles, k - 1 squares, down to one (k + 2)-gon, all with circumradius 1.",
                            "halving": f"Smallest known {pg['shape']} holding 2^(k-1) triangles, half as many squares, down to one (k + 2)-gon, all with circumradius 1."}[pg["set"]],
        "lede": lambda pg: {"one": f"Pack one regular polygon of each {'side count' if pg['unit'] == 'r1' else 'size'}, from a triangle up, "
                                   f"all with {size(pg)}, into the smallest {pg['shape']}.",
                            "staircase": f"<i>k</i> triangles, <i>k</i> − 1 squares, and so on down to one (<i>k</i> + 2)-gon, all with circumradius 1, in the smallest {pg['shape']}.",
                            "halving": f"2<sup><i>k</i>−1</sup> triangles, half as many squares, and so on down to one (<i>k</i> + 2)-gon, all with circumradius 1, in the smallest {pg['shape']}."}[pg["set"]],
    }


# ---------- flowers: n regular k-gons of side 1 around a circle, each touching it ----------
FLOWER_THUMB = 12  # n drawn on the category index


def flower_reach(r): return max(math.hypot(a, b) for _, x, y, t in r["pieces"] for a, b in piece(r["k"], x, y, t))  # farthest corner from the hub


def draw_flower(rec, px=480):
    """SVG of one flower: the central circle (a dot when r = 0) and the pieces round it, coloured by side count."""
    k, r = rec["k"], rec["r"]
    s, T = view(flower_reach(rec) * 1.04, px)
    sw = stroke(s)
    polys = "".join(poly(COLOR[k], T, piece(k, x, y, t)) for _, x, y, t in rec["pieces"])
    c = round(px / 2, 2)
    hub = (f'<circle cx="{c}" cy="{c}" r="{round(r * s, 2)}" fill="#ecebe6" stroke="#222" stroke-width="{sw:.2f}"/>' if r > 0 else
           f'<circle cx="{c}" cy="{c}" r="{1.6 * sw:.2f}" fill="#222"/>')
    under, over = walls(hub)
    return frame(px, under + pieces_g(sw, polys) + over)


def per_k(key, pattern, num=lambda r: r["n"]):
    """One record list per piece k = 3..8, for the categories with a page per piece."""
    for k in range(3, 9):
        recs = records(key, pattern.format(k=k), num)
        if recs: yield k, recs


def flowers_category():
    pages = [{"slug": f"flowers/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} around a circle", "short": SHAPE[k].capitalize(),
              "shape": SHAPE[k], "records": recs, "thumb": pick(recs, lambda r: r["n"], FLOWER_THUMB)} for k, recs in per_k("flowers", "flower-{k}-*.json")]
    return {
        "key": "flowers", "title": "Polygons around a circle",
        "blurb": "Equal polygons of side 1, each touching a central circle from outside. The smallest circle wins.",
        "pages": pages, "draw": draw_flower, "num": lambda r: r["n"],
        "value": lambda r: r["score"], "vname": lambda r: "r",
        "density": lambda r: r["n"] * piece_area(r["k"]) / (math.pi * flower_reach(r) ** 2),  # in the circle about the hub that holds every piece
        "chart": [("density", None)],
        "alt": lambda pg, r: f'{r["n"]} {SHAPE[r["k"]]} around a circle',
        "desc": lambda pg: f"Smallest known circle that n {pg['shape']} of side 1 all touch from outside.",
        "lede": lambda pg: f"My smallest circles that n {pg['shape']} of side 1 all touch from outside.",
    }


# ---------- twin: n regular k-gons of side 1 around two touching circles of radius r, each touching one ----------
def twin_reach(r): return max([2 * r["r"]] + [math.hypot(a, b) for _, x, y, t in r["pieces"] for a, b in piece(r["k"], x, y, t)])


def draw_twin(rec, px=480):
    """SVG of one packing: the two circles (a dot when r = 0) and the pieces round them."""
    k, r = rec["k"], rec["r"]
    pts = [v for _, x, y, t in rec["pieces"] for v in piece(k, x, y, t)] + [(-2 * r, -r), (2 * r, r)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    s, T = view(max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.04, px, (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2)
    sw = stroke(s)
    polys = "".join(poly(COLOR[k], T, piece(k, x, y, t)) for _, x, y, t in rec["pieces"])
    hubs = ("".join(f'<circle cx="{T(c, 0)[0]}" cy="{T(c, 0)[1]}" r="{round(r * s, 2)}" fill="#ecebe6" stroke="#222" stroke-width="{sw:.2f}"/>' for c in (-r, r))
            if r > 0 else f'<circle cx="{T(0, 0)[0]}" cy="{T(0, 0)[1]}" r="{1.6 * sw:.2f}" fill="#222"/>')
    under, over = walls(hubs)
    return frame(px, under + pieces_g(sw, polys) + over)


def twin_category():
    pages = [{"slug": f"twin/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} around two circles", "short": SHAPE[k].capitalize(),
              "shape": SHAPE[k], "records": recs, "thumb": pick(recs, lambda r: r["n"], FLOWER_THUMB)} for k, recs in per_k("twin", "twin-{k}-*.json")]
    return {
        "key": "twin", "title": "Polygons around two circles",
        "blurb": "Equal polygons of side 1, each touching one of two equal circles that touch each other. The smallest circles win.",
        "pages": pages, "draw": draw_twin, "num": lambda r: r["n"],
        "value": lambda r: r["score"], "vname": lambda r: "r",
        "density": lambda r: r["n"] * piece_area(r["k"]) / (math.pi * twin_reach(r) ** 2),  # in the circle about the touching point that holds everything
        "chart": [("value", lambda recs: [([records_flower(r) for r in recs], "one circle")]), ("density", None)],
        "alt": lambda pg, r: f'{r["n"]} {SHAPE[r["k"]]} around two circles',
        "desc": lambda pg: f"Smallest known pair of touching circles that n {pg['shape']} of side 1 each touch from outside.",
        "lede": lambda pg: f"My smallest pairs of touching circles that n {pg['shape']} of side 1 each touch from outside. The dashed line is the best radius for one circle.",
    }


def records_flower(r):
    """The flower record's radius for the same k and n (one circle), or the twin's own when there is none."""
    f = ROOT / "data" / "flowers" / f"flower-{r['k']}-{r['n']}.json"
    return json.loads(f.read_text())["score"] if f.exists() else r["score"]


# ---------- ring: n regular k-gons of side 1 in the annulus of least area, both radii free ----------
def draw_ring(rec, px=480):
    """SVG of one ring: the annulus shaded between its circles (a disk when r = 0) and the pieces in it."""
    k, r, R = rec["k"], rec["r"], rec["R"]
    s, T = view(R * 1.04, px)
    sw = stroke(s)
    polys = "".join(poly(COLOR[k], T, piece(k, x, y, t)) for _, x, y, t in rec["pieces"])
    c = round(px / 2, 2)
    under, over = walls(f'<circle cx="{c}" cy="{c}" r="{round(R * s, 2)}" fill="#ecebe6" stroke="#222" stroke-width="{sw:.2f}"/>',
                        *([f'<circle cx="{c}" cy="{c}" r="{round(r * s, 2)}" fill="#fff" stroke="#222" stroke-width="{sw:.2f}"/>'] if r > 0 else []))
    return frame(px, under + pieces_g(sw, polys) + over)


def ring_density(r): return r["n"] * piece_area(r["k"]) / r["score"]


def ring_category():
    pages = [{"slug": f"ring/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} in a ring", "short": SHAPE[k].capitalize(),
              "shape": SHAPE[k], "records": recs, "thumb": max(recs, key=lambda r: r["r"])} for k, recs in per_k("ring", "ring-{k}-*.json")]  # the widest hole
    return {
        "key": "ring", "title": "Polygons in a ring",
        "blurb": "Equal polygons of side 1 in a ring whose two radii are both free. The smallest ring area wins.",
        "pages": pages, "draw": draw_ring, "num": lambda r: r["n"],
        "value": lambda r: r["score"], "vname": lambda r: "area", "density": ring_density,
        "chart": [("density", None)],
        "alt": lambda pg, r: f'{r["n"]} {SHAPE[r["k"]]} in a ring',
        "extra": lambda pg, r: [f'r = {r["r"]:.4f}, R = {r["R"]:.4f}'],
        "desc": lambda pg: f"Smallest known ring holding n {pg['shape']} of side 1.",
        "lede": lambda pg: f"My smallest rings, or disks, holding n {pg['shape']} of side 1.",
    }


# ---------- Klein bottle and Moebius strip: n regular N-gons of side 1 on the square [0, L)^2 with flipped gluing ----------
def surface_copy(surface, L, x, y, t, a, b):
    """Pose of a piece's copy in cell (a, b): problems/surfaces/geometry.py image()."""
    if surface == "klein": return (x + a * L, y + b * L, t) if b % 2 == 0 else (-x + a * L, y + b * L, -t)
    if surface == "cylinder": return (x + a * L, y, t)
    return (x + a * L, y, t) if a % 2 == 0 else (x + a * L, L - y, -t - math.pi)


def surface_contacts(rec):
    """How many neighbours (and Moebius walls) each piece touches, its copies across the glued edges included."""
    surf, N, L, P = rec["surface"], rec["N"], rec["score"], rec["config"]["poses"]
    reach, count = 1.0 if N == 0 else 1 / math.sin(math.pi / N), [0] * len(P)
    cells = [(a, b) for a in (-1, 0, 1, 2) for b in ((-1, 0, 1, 2) if surf == "klein" else (0,))]  # a mirrored copy in cell a sits in [(a - 1) L, a L]
    for i, (xi, yi, ti) in enumerate(P):
        if surf != "klein":  # a wall is a neighbour too
            ys = [yi - 0.5, yi + 0.5] if N == 0 else [y for _, y in piece(N, xi, yi, ti)]; count[i] += (min(ys) < TOUCH) + (max(ys) > L - TOUCH)
        for j in range(i, len(P)):
            for a, b in cells:
                if i == j and (a, b) == (0, 0): continue
                ox, oy, tj = surface_copy(surf, L, *P[j], a, b)
                if math.hypot(ox - xi, oy - yi) > reach + TOUCH: continue
                if (math.hypot(ox - xi, oy - yi) - 1 if N == 0 else poly_gap(piece(N, xi, yi, ti), piece(N, ox, oy, tj))) < TOUCH:
                    count[i] += 1
                    if i != j: count[j] += 1
    return count


def draw_surface(rec, px=480):
    """SVG of one packing: the cell (dashed where it is glued, solid at the Moebius walls), the copies around it faded;
    darker pieces touch more (as on the torus)."""
    surf, N, L = rec["surface"], rec["N"], rec["score"]
    half = 0.7 * L
    s, T = view(half, px, L / 2, L / 2)
    sw = stroke(s)
    cells = [(a, b) for a in (-2, -1, 0, 1, 2) for b in ((-1, 0, 1) if surf == "klein" else (0,))]  # a mirrored copy in cell a sits in [(a - 1) L, a L]
    fills = [shade(COLOR[N], c) for c in surface_contacts(rec)]
    disk = lambda f, x, y: f'<circle fill="{f}" cx="{T(x, y)[0]}" cy="{T(x, y)[1]}" r="{round(0.5 * s, 2)}"/>'
    body = "".join(disk(fills[i], *surface_copy(surf, L, x, y, t, a, b)[:2]) if N == 0 else poly(fills[i], T, piece(N, *surface_copy(surf, L, x, y, t, a, b)))
                   for i, (x, y, t) in enumerate(rec["config"]["poses"]) for a, b in cells)
    cell = [(0, 0), (L, 0), (L, L), (0, L)]
    dash = f'stroke="#222" stroke-width="{sw:.2f}" stroke-dasharray="{3 * sw:.1f} {2 * sw:.1f}"'
    line = lambda p, q, st: f'<line x1="{T(*p)[0]}" y1="{T(*p)[1]}" x2="{T(*q)[0]}" y2="{T(*q)[1]}" {st}/>'
    solid = f'stroke="#222" stroke-width="{1.5 * sw:.2f}"'
    edges = (line((0, 0), (L, 0), dash if surf == "klein" else solid) + line((0, L), (L, L), dash if surf == "klein" else solid)
             + line((0, 0), (0, L), dash) + line((L, 0), (L, L), dash))
    c = COLOR[N]
    return frame(px, f'<g fill-opacity=".16" stroke="{c}" stroke-opacity=".35" stroke-width="{sw:.2f}">{body}</g>'
                     f'<g clip-path="url(#c)" fill-opacity=".92" stroke="#fff" stroke-width="{sw:.2f}" stroke-linejoin="round">{body}</g>' + edges,
                 defs=f'<defs><clipPath id="c"><polygon points="{pts(T, cell)}"/></clipPath></defs>')


SURFACE_WORDS = {"klein": ("Packing on a Klein bottle", "Klein bottle",
                           "A square glued like a torus, except that a piece leaving through the top comes back mirrored at the bottom."),
                 "mobius": ("Packing on a Möbius strip", "Möbius strip",
                            "A strip whose ends are glued with a flip, so a piece leaving one end comes back mirrored. Top and bottom are walls."),
                 "cylinder": ("Packing on a cylinder", "cylinder",
                              "A strip whose ends are glued straight, so a piece leaving one end comes back at the other. Top and bottom are walls.")}


def surface_category(surf):
    title, name, blurb = SURFACE_WORDS[surf]
    pages = [{"slug": f"{surf}/{SHAPE[N]}", "title": f"{SHAPE[N].capitalize()} on a {name}", "short": SHAPE[N].capitalize(),
              "shape": SHAPE[N], "records": recs, "thumb": pick(recs, lambda r: r["n"], 9)}
             for N in (0, *range(3, 9)) for recs in [records(surf, f"{N}-*.json", lambda r: r["n"])] if recs]
    return {
        "key": surf, "problem": "surfaces", "title": title, "blurb": blurb,
        "pages": pages, "draw": draw_surface, "num": lambda r: r["n"],
        "value": lambda r: r["score"], "vname": lambda r: "L",
        "density": lambda r: r["n"] * piece_area(r["N"]) / r["score"] ** 2,
        "chart": [("density", None)],
        "alt": lambda pg, r: f'{r["n"]} {pg["shape"]} on a {name}',
        "desc": lambda pg: f"Smallest known {name} holding n {pg['shape']} of {'diameter' if pg['shape'] == 'disks' else 'side'} 1.",
        "lede": lambda pg: f"My smallest {name}s holding n {pg['shape']} of {'diameter' if pg['shape'] == 'disks' else 'side'} 1. The dashed lines are glued.",
    }


# ---------- symmetric: n regular N-gons of side 1 in the smallest circle, forced to have a mirror or k-fold rotation ----------
SYM_WORDS = {"m": ("1 mirror", "with a mirror line"), **{f"c{k}": (f"{k}-fold", f"with {k}-fold rotation") for k in range(2, 7)},
             **{f"d{k}": (f"{k} mirrors", f"with {k} mirror lines") for k in range(2, 7)}}  # dihedral: k-fold rotation and k mirrors


def free_circle(N, n):
    """Diameter of the best packing of n N-gons in a circle without the symmetry (data/classic), or None."""
    f = ROOT / "data" / "classic" / f"{N}-0-{n}.json"
    return json.loads(f.read_text())["container"]["size"] if f.exists() else None  # "score" is Friedman's truncated value for literature records


def sym_gap(r):
    if r["N"] is None: return None  # mixed sets have no free reference
    free = free_circle(r["N"], r["n"])
    return None if free is None else r["score"] / free - 1


def draw_symmetric(rec, px=480):
    """SVG of one symmetric packing: the circle, the pieces, and over them its symmetry as dashed lines (the mirror line,
    or k rays from the centre bounding the k equal wedges)."""
    S = rec["container"]["size"]
    s, T = view(S * 1.04, px)
    sw = stroke(s)
    k = 1 if rec["sym"] == "m" else int(rec["sym"][1:])
    line = lambda a: ((-S * math.cos(a), -S * math.sin(a)), (S * math.cos(a), S * math.sin(a)))
    ends = ([((0, -S), (0, S))] if rec["sym"] == "m" else [line(math.pi / 2 + math.pi * j / k) for j in range(k)] if rec["sym"][0] == "d" else
            [((0, 0), (S * math.cos(math.pi / 2 + 2 * math.pi * j / k), S * math.sin(math.pi / 2 + 2 * math.pi * j / k))) for j in range(k)])
    axes = "".join(f'<line x1="{T(*a)[0]}" y1="{T(*a)[1]}" x2="{T(*b)[0]}" y2="{T(*b)[1]}"/>' for a, b in ends)
    c = round(px / 2, 2)
    under, over = walls(f'<circle cx="{c}" cy="{c}" r="{round(S * s, 2)}" fill="none" stroke="#222" stroke-width="{sw:.2f}"/>')
    polys = "".join(poly(COLOR[n], T, piece(n, x, y, t, rec.get("unit", "side"))) for n, x, y, t in rec["pieces"])
    return frame(px, under + pieces_g(sw, polys) + over
                 + f'<g stroke="#222" stroke-opacity=".7" stroke-width="{1.3 * sw:.2f}" stroke-dasharray="{4 * sw:.1f} {3 * sw:.1f}">{axes}</g>')


def symmetric_category():
    pages = []
    for sym, (group, words) in SYM_WORDS.items():
        for N in (3, 4, 5, 6, "mixed"):  # mixed: k, 2k, 3k, ... each of triangles to hexagons, circumradius 1 (dihedral only)
            recs = records("symmetric", f"{sym}-{N}-*.json", lambda r: r["n"])
            shape = "mixed polygons" if N == "mixed" else SHAPE[N]
            if recs: pages.append({"slug": f"symmetric/{sym}-{'mixed' if N == 'mixed' else shape}", "title": f"{shape.capitalize()} in a circle {words}",
                                   "short": "Mixed" if N == "mixed" else shape.capitalize(), "group": group, "part": "symmetric" if sym[0] == "c" else "mirror", "shape": shape, "words": words,
                                   "unitw": "triangles to hexagons, the same number of each, of circumradius 1" if N == "mixed" else f"{shape} of side 1",
                                   "records": recs, "thumb": min(recs, key=lambda r: (abs(r["n"] - 24), -r["n"]))})  # n nearest 24: 5-fold has no 24
    return {
        "key": "symmetric", "title": "Symmetric packings in a circle", 
        "planned": [(g, "Mixed", "circle", [3, 4, 5, 6], (1,) * 4) for sym, (g, _) in SYM_WORDS.items()
                    if not any(pg["slug"] == f"symmetric/{sym}-mixed" for pg in pages)],
        "parts": {  # shown as two categories on the grouped site; cover: the page whose thumbnail the group card shows
            "symmetric": {"title": "In a circle", "cover": "symmetric/c5-triangles",
                          "blurb": "Equal polygons of side 1 in the smallest circle. Each is compared with the best packing without the symmetry."},
            "mirror": {"title": "In a circle", "cover": "symmetric/d6-mixed",
                       "blurb": "Equal polygons of side 1 in the smallest circle. Each is compared with the best packing without the mirrors. Mixed sets have circumradius 1."}},
        "blurb": "Equal polygons of side 1 in the smallest circle, forced to have a mirror line or a rotation. Each is compared with the best packing without it.",
        "pages": pages, "draw": draw_symmetric, "num": lambda r: r["n"],
        "value": lambda r: r["score"], "vname": lambda r: "d",
        "gap": sym_gap, "sname": "over the best without symmetry", "sfmt": lambda v: f"{v:+.2%}",
        "chart": lambda pg: [("value", lambda recs: [])] + ([("gap", None)] if any(sym_gap(r) is not None for r in pg["records"]) else []),
        "extra": lambda pg, r: [] if sym_gap(r) is None else [f"{sym_gap(r):+.2%} over free"],
        "alt": lambda pg, r: f'{r["n"]} {pg["shape"]} in a circle {pg["words"]}',
        "desc": lambda pg: f"Smallest known circle holding n {pg['unitw']} {pg['words']}.",
        "lede": lambda pg: f"My smallest circles holding n {pg['unitw']} {pg['words']}" + ("." if pg["shape"] == "mixed polygons" else ", against the best packing without it."),
    }


# ---------- consecutive: equilateral triangles of sides 1..n in the smallest equilateral triangle ----------
CONSEC_THUMB = 10  # n drawn on the category index


CONSEC_KINDS = [("tri", 3, "Triangles"), ("sq", 4, "Squares"), ("pent", 5, "Pentagons"), ("hex", 6, "Hexagons")]
CONSEC_BOX = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6}


def consec_box(rec):
    """The container's outline: a regular polygon of side S with a flat base, centred at the origin; None for a circle."""
    S, shape = rec["container"]["size"], rec["container"]["shape"]
    if shape == "circle": return None
    m = CONSEC_BOX[shape]; R = S / (2 * math.sin(math.pi / m))
    return [(R * math.cos(-math.pi / 2 + math.pi / m + 2 * math.pi * j / m), R * math.sin(-math.pi / 2 + math.pi / m + 2 * math.pi * j / m)) for j in range(m)]


def draw_consecutive(rec, px=480):
    """SVG of one packing: the container and the pieces, larger pieces more opaque."""
    S, n, k = rec["container"]["size"], rec["n"], rec.get("k", 3)
    box = consec_box(rec)
    xs, ys = zip(*box) if box else ((-S, S), (-S, S))
    s, cx, cy = px / (1.08 * max(max(xs) - min(xs), max(ys) - min(ys))), (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    T = lambda x, y: (round(px / 2 + (x - cx) * s, 2), round(px / 2 - (y - cy) * s, 2))
    big = lambda side, x, y, t: [(x + side * (a - x), y + side * (b - y)) for a, b in piece(k, x, y, t)]  # piece() has side 1; scale about the centre
    sw = stroke(s)
    polys = "".join(f'<polygon fill="{COLOR[k]}" fill-opacity="{0.35 + 0.6 * (side - 1) / max(n - 1, 1):.2f}" points="{pts(T, big(side, x, y, t))}"/>'
                    for side, x, y, t in rec["pieces"])
    edge = (f'<polygon points="{pts(T, box)}"' if box else f'<circle cx="{px / 2 - cx * s:.2f}" cy="{px / 2 + cy * s:.2f}" r="{S * s:.2f}"') + f' fill="none" stroke="#222" stroke-width="{sw:.2f}"/>'
    return frame(px, f'<g stroke="#fff" stroke-width="{sw:.2f}" stroke-linejoin="round">{polys}</g>' + edge)


def consec_density(r):
    S, k = r["container"]["size"], r.get("k", 3)
    box = math.pi * S * S if r["container"]["shape"] == "circle" else piece_area(CONSEC_BOX[r["container"]["shape"]]) * S * S
    return piece_area(k) * sum(i * i for i in range(1, r["n"] + 1)) / box


def consecutive_category():
    pages = []
    for circle in (False, True):
        for pre, k, name in CONSEC_KINDS:
            recs = [r for r in records("consecutive", f"{pre}-*.json", lambda r: r["n"]) if (r["container"]["shape"] == "circle") == circle]
            if recs: pages.append({"slug": f"consecutive/{name.lower()}{'-circle' if circle else ''}", "title": f"{name} of sides 1 to n{' in a circle' if circle else ''}",
                                   "short": f"{name} in a circle" if circle else name, "name": name.lower(), "circle": circle,
                                   "records": recs, "thumb": pick(recs, lambda r: r["n"], CONSEC_THUMB)})
    live = {pg["short"] for pg in pages}
    box = lambda pg: "circle" if pg["circle"] else "polygon of the same kind"
    return {
        "key": "consecutive", "title": "Consecutive polygons",
        "planned": [x for x in [(None, "Squares", "square", 4, (1, .7, .45)), (None, "Pentagons", "pentagon", 5, (1, .7, .45)),
                                (None, "Hexagons", "hexagon", 6, (1, .7, .45)), (None, "In a circle", "circle", 3, (1.1, .85, .6, .35))]
                    if x[1] not in live and not (x[1] == "In a circle" and any(pg["circle"] for pg in pages))],
        "blurb": "Regular polygons of sides 1, 2, ..., n in the smallest polygon of the same kind, or the smallest circle.",
        "pages": pages, "draw": draw_consecutive, "num": lambda r: r["n"],
        "value": lambda r: r["score"], "vname": lambda r: "r" if r["container"]["shape"] == "circle" else "s",
        "density": consec_density, "chart": [("density", None)],
        "alt": lambda pg, r: f'{pg["name"].capitalize()} of sides 1 to {r["n"]} in a {"circle" if pg["circle"] else pg["name"][:-1]}',
        "desc": lambda pg: f"Smallest known {box(pg)} holding {pg['name']} of sides 1 to n.",
        "lede": lambda pg: f"My smallest {'circles' if pg['circle'] else pg['name']} holding {pg['name']} of sides 1 to <i>n</i>" + (", with the radius as the size." if pg["circle"] else "."),
    }


# ---------- classic: PolyPack's best N-gons (side 1) or circles (diameter 1) in the smallest M-gon or circle, n = 1..100 ----------
CLASSIC = {0: "circle", 3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon"}
CLASSIC_THUMB = 10


HOLDER_NAMES = {"jg-claude": "Jonathan Gunawan"}  # PolyPack account -> the person


def classic_holder(h):
    """Literature holders as short names, PolyPack accounts as their people."""
    if h in HOLDER_NAMES: return HOLDER_NAMES[h]
    if h.startswith("Eckard Specht"): return "Packomania (Specht)"
    if h.startswith("Erich Friedman"): return "Friedman's Packing Center"
    if h.startswith("PolyPack (derived"): return "PolyPack (derived)"
    return h.split(",")[0] if h.startswith("David Ellsworth") else h


def draw_classic(rec, px=480):
    """SVG of one record: the container (side size, or diameter size for a circle; vertex k at phi - pi/2 + pi/M + 2 pi k/M, drawn at phi = 0;
    the PolyPack convention) and the pieces (side 1, vertex k at theta + pi/2 + 2 pi k/N; circles of diameter 1)."""
    N, M, C = rec["N"], rec["M"], rec["container"]
    phi = rec.get("container_phi", 0) if M else 0  # PolyPack lets the container turn: draw in its frame, so it sits square
    c, s_ = math.cos(phi), math.sin(phi)
    turn = lambda x, y: (C["cx"] + c * (x - C["cx"]) + s_ * (y - C["cy"]), C["cy"] - s_ * (x - C["cx"]) + c * (y - C["cy"]))
    rec = dict(rec, pieces=[[*turn(p[0], p[1]), *([p[2] - phi] if len(p) > 2 else [])] for p in rec["pieces"]])
    R = C["size"] / 2 if M == 0 else C["size"] / (2 * math.sin(math.pi / M))
    V = [(C["cx"] + R * math.cos(-math.pi / 2 + math.pi / M + 2 * math.pi * k / M), C["cy"] + R * math.sin(-math.pi / 2 + math.pi / M + 2 * math.pi * k / M))
         for k in range(M)] if M else [(C["cx"] - R, C["cy"] - R), (C["cx"] + R, C["cy"] + R)]
    xs, ys = [v[0] for v in V], [v[1] for v in V]  # centre the picture on the container's bounding box
    s, T = view(max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.02, px, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    sw = stroke(s)
    if M == 0: box = f'<circle cx="{T(C["cx"], C["cy"])[0]}" cy="{T(C["cx"], C["cy"])[1]}" r="{round(R * s, 2)}" fill="#ecebe6" stroke="#222" stroke-width="{sw:.2f}"/>'
    else: box = f'<polygon points="{pts(T, V)}" fill="#ecebe6" stroke="#222" stroke-width="{sw:.2f}" stroke-linejoin="round"/>'
    if N == 0: pieces = "".join(f'<circle cx="{T(x, y)[0]}" cy="{T(x, y)[1]}" r="{round(0.5 * s, 2)}" fill="{COLOR[0]}"/>' for x, y, *_ in rec["pieces"])
    else: pieces = "".join(poly(COLOR[N], T, piece(N, x, y, t)) for x, y, t in rec["pieces"])
    under, over = walls(box)
    return frame(px, under + pieces_g(sw, pieces) + over)


def classic_category():
    pairs = {(p["N"], p["M"]): p for p in json.loads((ROOT / "data" / "classic" / "pairs.json").read_text())} \
        if (ROOT / "data" / "classic" / "pairs.json").exists() else {}
    cf = ROOT / "data" / "classic" / "friedman.json"  # from problems/classic/friedman_credits.py
    credits = json.loads(cf.read_text()) if cf.exists() else {}
    pages = []
    for N in CLASSIC:
        for M in CLASSIC:
            recs = sorted((dict(r, _id=f.stem) for f in (ROOT / "data" / "classic").glob(f"{N}-{M}-*.json")
                           for r in [json.loads(f.read_text())] if r.get("pieces")), key=lambda r: r["n"])
            if not recs: continue
            for r in recs:  # a record equal to Friedman's value goes under the name his page credits
                c = credits.get(f"{N}-{M}", {}).get(str(r["n"]))
                if c and c["lo"] <= r["score"] < c["hi"]: r["holder"], r["date"] = c["name"], c["when"]
            pr = pairs.get((N, M), {})
            title = pr.get("title", f"{CLASSIC[N].capitalize()}s in {CLASSIC[M].capitalize()}s")
            pages.append({"slug": f"classic/{CLASSIC[N]}s-in-{CLASSIC[M]}s", "title": title, "short": f"In {CLASSIC[M]}s",
                          "group": f"{CLASSIC[N].capitalize()}s", "records": recs, "thumb": pick(recs, lambda r: r["n"], CLASSIC_THUMB),
                          "friedman": pr.get("friedman"), "gaps": pr.get("gaps", []), "N": N, "M": M})
    board = lambda r: f'href="{html.escape(r["polypack_url"])}" target="_blank" rel="noopener"'
    lit = lambda r: r.get("literature") or {}
    proven = lambda r: lit(r).get("status") == "proven" and ("Friedman" if "erich-friedman" in lit(r).get("source_url", "") else True)
    return {
        "key": "classic", "title": "Classic packings", "better": None,
        "blurb": ('Best known packings of circles and regular polygons in a circle or regular polygon, from '
                  '<a href="https://polypack.fly.dev/">PolyPack</a> and '
                  '<a href="https://erich-friedman.github.io/packing/">Erich Friedman\'s Packing Center</a>.'),
        "pages": pages, "draw": draw_classic, "num": lambda r: r["n"], "href": board,
        "value": lambda r: r["score"], "vname": lambda r: "d" if r["M"] == 0 else "s", "density": lambda r: r["density"],
        "optimal": proven, "chart": [("density", None)],
        "alt": lambda pg, r: f'{r["n"]} {html.escape(pg["title"].lower())}',
        "desc": lambda pg: f"Best known packings of {pg['title'].lower()}, n = 1 to 100.",
        "lede": lambda pg: (f'{"Circles of diameter 1" if pg["N"] == 0 else CLASSIC[pg["N"]].capitalize() + "s of side 1"} in the smallest '
                            f'{CLASSIC[pg["M"]]}, of {"diameter d" if pg["M"] == 0 else "side s"}. Best known packings from '
                            '<a href="https://polypack.fly.dev/">PolyPack</a>. Click one to open its board.'),
        "links": lambda pg: ([f'<a href="{pg["friedman"]["url"]}">{html.escape(pg["friedman"]["title"])} on Erich Friedman\'s Packing Center</a>']
                             if pg.get("friedman") else []),
        "spans": lambda pg, r: [f'{"d" if r["M"] == 0 else "s"} = {r["score"]:.6f}', f'density {dens_fmt(r["density"])}',
                                html.escape(classic_holder(r["holder"]))],
        "no_checker": True, "gap_name": lambda pg: "d" if pg["M"] == 0 else "s",
    }


# ---------- shrinking: k-gons of sides 0.9^i, i < n, in the smallest k-gon (problems/shrinking) ----------
def draw_shrinking(rec, px=480):
    """SVG of one packing: the container k-gon (flat base) and the pieces, larger pieces more opaque."""
    k, S, n = rec["k"], rec["container"]["size"], rec["n"]
    box = [(S * x, S * y) for x, y in piece(k, 0, 0, math.pi / k - math.pi)]
    lo, hi = min(y for _, y in box), max(y for _, y in box)
    s = px / (1.08 * max(max(x for x, _ in box) - min(x for x, _ in box), hi - lo))
    T = lambda x, y: (round(px / 2 + x * s, 2), round(px / 2 - (y - (lo + hi) / 2) * s, 2))
    gon = lambda side, x, y, t: [(x + side * (a - x), y + side * (b - y)) for a, b in piece(k, x, y, t)]  # piece() has side 1
    sw = stroke(s)
    polys = "".join(f'<polygon fill="{COLOR[k]}" fill-opacity="{0.95 - 0.6 * i / max(n - 1, 1):.2f}" points="{pts(T, gon(0.9 ** i, x, y, t))}"/>'
                    for i, (_, x, y, t) in enumerate(rec["pieces"]))
    return frame(px, f'<g stroke="#fff" stroke-width="{sw:.2f}" stroke-linejoin="round">{polys}</g>'
                     f'<polygon points="{pts(T, box)}" fill="none" stroke="#222" stroke-width="{sw:.2f}"/>')


def shrinking_category():
    dens = lambda r: sum(0.81 ** i for i in range(r["n"])) / r["container"]["size"] ** 2
    pages = [{"slug": f"shrinking/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} of sides 0.9ⁱ", "short": SHAPE[k].capitalize(),
              "shape": SHAPE[k], "records": recs, "thumb": pick(recs, lambda r: r["n"], 10)} for k, recs in per_k("shrinking", "{k}-*.json")]
    return {
        "key": "shrinking", "title": "Shrinking polygons",
        "blurb": "Regular polygons of sides 1, 0.9, 0.81, ... in the smallest polygon of the same kind.",
        "pages": pages, "draw": draw_shrinking, "num": lambda r: r["n"],
        "value": lambda r: r["score"], "vname": lambda r: "s", "density": dens, "chart": [("density", None)],
        "alt": lambda pg, r: f'{pg["shape"].capitalize()} of sides 0.9^i, i < {r["n"]}, in one',
        "desc": lambda pg: f"Smallest known regular polygon holding {pg['shape']} of sides 1, 0.9, 0.81, ...",
        "lede": lambda pg: f"My smallest regular polygons holding n {pg['shape']} of sides 1, 0.9, 0.81, ..., 0.9<sup>n−1</sup>.",
    }


# ---------- gravity: n regular k-gons of inscribed diameter 1 piled in an open box of width 2.5, or in an open square cup ----------
GRAVITY_THUMB = 8  # n drawn on the category index
GRAVITY_W = 2.5
D1_AREA = lambda k: k * math.tan(math.pi / k) / 4  # regular k-gon of inscribed diameter 1


def draw_gravity(rec, px=480):
    """SVG of one pile: the open box or cup (box walls drawn a little above the pile, cup walls up to its rim) and the pieces."""
    k, cup = rec["k"], rec.get("cup")
    R = rec["container"]["R"] if rec.get("container", {}).get("shape") == "bowl" else None
    W = 2 * R if R else rec["width"] if cup else GRAVITY_W
    H = R if R else W if cup else max(rec.get("height", rec["score"]), 0.5)
    side = max(W, H) * 1.1
    s = px / side
    x0, y0 = (side - W) / 2, (side - H) / 2  # pile centred in the square picture
    dx, dy = (R, R) if R else (0, 0)  # a bowl's centre is the origin
    T = lambda x, y: (round((x + dx + x0) * s, 2), round((side - y0 - y - dy) * s, 2))
    sw = stroke(s)
    polys = "".join(poly(COLOR[k], T, piece(k, x, y, t, "d1")) for _, x, y, t in rec["pieces"])
    if R:
        (ax, ay), (bx, _) = T(-R, 0), T(R, 0)
        return frame(px, pieces_g(sw, polys) + f'<path d="M{ax},{ay} A{R * s:.2f},{R * s:.2f} 0 0 0 {bx},{ay}" fill="none" stroke="#222" stroke-width="{2 * sw:.2f}"/>')
    top = H if cup else H + min(0.25, (side - H) / 2 * 0.8)
    box = pts(T, (( 0, top), (0, 0), (W, 0), (W, top)))
    return frame(px, pieces_g(sw, polys) + f'<polyline points="{box}" fill="none" stroke="#222" stroke-width="{2 * sw:.2f}" stroke-linejoin="round"/>')


def gravity_bowl_category():
    pages = [{"slug": f"gravity-bowl/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} in a bowl", "short": SHAPE[k].capitalize(), "shape": SHAPE[k],
              "records": recs, "thumb": pick(recs, lambda r: r["n"], GRAVITY_THUMB)} for k, recs in per_k("gravity-bowl", "{k}-*.json")]
    return {"key": "gravity-bowl", "problem": "gravity", "title": "Gravity bowl", "pages": pages, "draw": draw_gravity, "num": lambda r: r["n"],
            "value": lambda r: r["score"], "vname": lambda r: "R", "chart": [("value", lambda recs: [])],
            "alt": lambda pg, r: f'{r["n"]} {SHAPE[r["k"]]} in a bowl',
            "blurb": "Equal polygons of inscribed diameter 1 in a half disk, each one balanced under gravity with no friction and none above the rim. The smallest bowl wins.",
            "desc": lambda pg: f"Smallest known bowl (a half disk) holding n {pg['shape']} of inscribed diameter 1, balanced with no friction.",
            "lede": lambda pg: f"My smallest bowls, half disks of radius R, holding n {pg['shape']} of inscribed diameter 1, each piece balanced under gravity with no friction."}


def gravity_tilt_category():
    pages = [{"slug": f"gravity-tilt/{SHAPE[k]}", "title": f"Tilt-proof {SHAPE[k]}", "short": SHAPE[k].capitalize(), "shape": SHAPE[k],
              "records": recs, "thumb": pick(recs, lambda r: r["n"], GRAVITY_THUMB)} for k, recs in per_k("gravity-tilt", "{k}-*.json")]
    return {"key": "gravity-tilt", "problem": "gravity", "title": "Tilt-proof piles", "better": "steeper", "pages": pages, "draw": draw_gravity,
            "num": lambda r: r["n"], "value": lambda r: r["score"], "vname": lambda r: "tilt°", "chart": [("value", lambda recs: [])],
            "alt": lambda pg, r: f'{r["n"]} {SHAPE[r["k"]]} in a box, still balanced when tilted {r["score"]:.1f} degrees',
            "blurb": f"Equal polygons of inscribed diameter 1 in an open box of width {GRAVITY_W}, balanced with no friction when gravity turns either way. The steepest tilt wins; 0 means it tips at once.",
            "desc": lambda pg: f"Steepest known tilt, either way, at which a frictionless pile of n {pg['shape']} in a box of width {GRAVITY_W} stays balanced.",
            "lede": lambda pg: f"My piles of n {pg['shape']} of inscribed diameter 1 in an open box of width {GRAVITY_W} that stay balanced, with no friction, at the steepest tilt either way."}


def gravity_category(cup=False):
    key = "gravity-cup" if cup else "gravity"
    pages = [{"slug": f"{key}/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} in a cup" if cup else f"{SHAPE[k].capitalize()} piled in a box",
              "short": SHAPE[k].capitalize(), "shape": SHAPE[k], "records": recs, "thumb": pick(recs, lambda r: r["n"], GRAVITY_THUMB)}
             for k, recs in per_k(key, "{k}-*.json")]
    cat = {"key": key, "pages": pages, "draw": draw_gravity, "num": lambda r: r["n"],
           "value": lambda r: r["score"], "vname": lambda r: "s" if cup else "height",
           "alt": lambda pg, r: f'{r["n"]} {SHAPE[r["k"]]} {"in a cup" if cup else "piled in a box"}'}
    if cup: return dict(cat, **{
        "problem": "gravity", "title": "Gravity cup", "chart": [("value", lambda recs: [])],
        "blurb": "Equal polygons of inscribed diameter 1 (a square is 1 wide; a triangle is 1.5 tall) in an open square cup, each one balanced under gravity with no friction and none above the rim. The smallest cup wins.",
        "desc": lambda pg: f"Smallest known open square cup holding n {pg['shape']} of inscribed diameter 1, balanced with no friction.",
        "lede": lambda pg: f"My smallest open square cups, as wide as they are tall, holding n {pg['shape']} of inscribed diameter 1, each piece balanced under gravity with no friction.",
    })
    return dict(cat, **{
        "title": "Gravity piles", "better": "lower",
        "chart": [("value", lambda recs: [([r["n"] * D1_AREA(r["k"]) / GRAVITY_W for r in recs], f"area / {GRAVITY_W}")])],
        "blurb": f"Equal polygons of inscribed diameter 1 in an open box of width {GRAVITY_W}, each one balanced under gravity with no friction. The lowest pile wins.",
        "desc": lambda pg: f"Lowest known frictionless pile of n {pg['shape']} of inscribed diameter 1 in an open box of width {GRAVITY_W}.",
        "lede": lambda pg: f"My lowest piles of n {pg['shape']} of inscribed diameter 1 in an open box of width {GRAVITY_W}, each piece balanced under gravity with no friction.",
    })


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
    n, s, tau = C.get("n", 3), C["s"], C["tau"]
    R = s / (2 * math.sin(math.pi / n))
    P = [(R * math.cos(a), R * math.sin(a)) for a in (-math.pi / 2 - math.pi / n + 2 * math.pi * k / n for k in range(n))]
    out = []
    for k in range(n):  # side k, from corner k to corner k + 1, outward normal at -90 + 360 k / n degrees
        (ax, ay), (bx, by) = P[k], P[(k + 1) % n]
        if abs(tau) < 1e-9: out += [(ax + i / steps * (bx - ax), ay + i / steps * (by - ay)) for i in range(steps)]; continue
        nx, ny = math.cos(-math.pi / 2 + 2 * math.pi * k / n), math.sin(-math.pi / 2 + 2 * math.pi * k / n)
        rho, e = s / tau, math.sqrt(1 - tau * tau / 4)  # signed: the centre is inside for tau > 0, beyond the side for tau < 0
        cx, cy = (ax + bx) / 2 - rho * e * nx, (ay + by) / 2 - rho * e * ny
        a0 = math.atan2(ay - cy, ax - cx)
        d = (math.atan2(by - cy, bx - cx) - a0 + math.pi) % (2 * math.pi) - math.pi  # the short way round: arcs span under 180 degrees
        out += [(cx + abs(rho) * math.cos(a0 + i / steps * d), cy + abs(rho) * math.sin(a0 + i / steps * d)) for i in range(steps)]
    return out


def curved_area(C):
    if C["shape"] == "star": return C["n"] * C["R"] * C["r"] * math.sin(math.pi / C["n"])
    n, tau = C.get("n", 3), C["tau"]; th = 2 * math.asin(tau / 2)
    return C["s"] ** 2 * (n / (4 * math.tan(math.pi / n)) + (0 if tau == 0 else n * (th - math.sin(th)) / (2 * tau * tau)))


def draw_curved(rec, px=480):
    """SVG of one packing: the star or curved triangle and the pieces."""
    k, box = PIECE[rec["piece"]], curved_outline(rec["container"])
    xs, ys = [x for x, _ in box], [y for _, y in box]
    s, T = view(max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.04, px, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    sw = stroke(s)
    if k == 0: pieces = "".join(f'<circle cx="{T(x, y)[0]}" cy="{T(x, y)[1]}" r="{round(0.5 * s, 2)}" fill="{COLOR[0]}"/>' for x, y, _ in rec["pieces"])
    else: pieces = "".join(poly(COLOR[k], T, piece(k, x, y, t)) for x, y, t in rec["pieces"])
    under, over = walls(f'<polygon points="{pts(T, box)}" fill="#ecebe6" stroke="#222" stroke-width="{sw:.2f}" stroke-linejoin="round"/>')
    return frame(px, under + pieces_g(sw, pieces) + over)


def unit(shape): return "diameter 1" if shape == "disks" else "side 1"


def curved_metrics(free, fixed_name):
    """Shared hooks of the four star and curved-triangle categories: the score is the area when the shape is free."""
    m = {"num": lambda r: r["count"], "draw": draw_curved, "value": lambda r: r["score"], "vname": lambda r: "area" if free else fixed_name,
         "density": lambda r: r["count"] * piece_area(PIECE[r["piece"]]) / curved_area(r["container"]),
         "alt": lambda pg, r: f'{r["count"]} {pg["shape"]} in a {pg["box"]}'}
    m["chart"] = [("shape", None), ("density", None)] if free else [("density", None)]
    return m


def star_category(free=False):
    key, pages = ("star-free" if free else "star"), []
    for n in STAR:
        for p, k in PIECE.items():
            recs = records(key, f"{p}-{n}-*.json", lambda r: r["count"])
            if not recs: continue
            box = f"dented {NAME[n]}" if free else STAR[n]
            pages.append({"slug": f"{key}/{SHAPE[k]}-{n}", "title": f"{SHAPE[k].capitalize()} in a {box}", "short": SHAPE[k].capitalize(),
                          "group": f"Dented {NAME[n]}" if free else f"{STAR[n].capitalize()} {{{n}/2}}", "shape": SHAPE[k], "box": box, "n": n,
                          "records": recs, "thumb": pick(recs, lambda r: r["count"], CURVED_THUMB)})
    cat = dict(curved_metrics(free, "R"), **{
        "key": key, "problem": "star", "title": "Dented polygons" if free else "Stars",
        "planned": [] if free else [("{n/3} stars", "Heptagram {7/3}", "star 7 3", 3), ("{n/3} stars", "Octagram {8/3}", "star 8 3", 4),
                                    ("Free sizes", "Pieces of any size", "star 5 2", 0, (1.5, .7, .45))],
        "blurb": ("Equal pieces in the polygon of least area whose sides are pushed inward, from a plain polygon to a spiky star." if free else
                  "Equal polygons of side 1, or disks of diameter 1, in the smallest regular star with 5 to 8 points."),
        "pages": pages,
        "desc": lambda pg: (f"Least-area known {pg['box']} holding n {pg['shape']} of {unit(pg['shape'])}." if free else
                            f"Smallest known {pg['box']} holding n {pg['shape']} of {unit(pg['shape'])}."),
        "lede": lambda pg: (f"My least-area {pg['box']}s holding n {pg['shape']} of {unit(pg['shape'])}, the depth of the dents free." if free else
                            f"My smallest {pg['box']}s holding n {pg['shape']} of {unit(pg['shape'])}."),
    })
    if free:
        cat.update(shape=lambda r: r["container"]["r"] / r["container"]["R"], sname="r/R", sfmt=lambda v: f"{v:.4f}")
        n_of = lambda recs: recs[0]["container"]["n"]
        cat["chart"] = [("shape", lambda recs: [(math.cos(math.pi / n_of(recs)), f"{n_of(recs)}-gon"),
                                                (math.cos(2 * math.pi / n_of(recs)) / math.cos(math.pi / n_of(recs)), "regular star")]), ("density", None)]
    return cat


def reuleaux_category(free=False):
    key, pages = ("reuleaux-free" if free else "reuleaux"), []
    box = "curved triangle" if free else "Reuleaux triangle"
    for p, k in PIECE.items():
        recs = records(key, f"{p}-*.json", lambda r: r["count"])
        if not recs: continue
        pages.append({"slug": f"{key}/{SHAPE[k]}", "title": f"{SHAPE[k].capitalize()} in a {box}", "short": SHAPE[k].capitalize(),
                      "shape": SHAPE[k], "box": box, "records": recs, "thumb": pick(recs, lambda r: r["count"], CURVED_THUMB)})
    cat = dict(curved_metrics(free, "s"), **{
        "key": key, "problem": "reuleaux", "title": "Curved triangles" if free else "Reuleaux triangles",
        "planned": [(None, "Curved polygons", "dented 5", 4)] if free else [(None, "Reuleaux polygons", "reuleaux 5", 0)],
        "blurb": ("The same pieces in a triangle whose sides are arcs of any curvature, from flat to a circle. The least area wins." if free else
                  "Equal polygons of side 1, or disks of diameter 1, in the smallest Reuleaux triangle."),
        "pages": pages,
        "desc": lambda pg: f"{'Least-area' if free else 'Smallest'} known {box} holding n {pg['shape']} of {unit(pg['shape'])}.",
        "lede": lambda pg: (f"My least-area curved triangles holding n {pg['shape']} of {unit(pg['shape'])}, the curvature of the sides free." if free else
                            f"My smallest Reuleaux triangles holding n {pg['shape']} of {unit(pg['shape'])}."),
    })
    if free:  # rho/s on a log scale; a flat side (tau = 0) is infinite and sits on the top edge
        cat.update(shape=lambda r: math.inf if r["container"]["tau"] == 0 else 1 / r["container"]["tau"], sname="ρ/s",
                   sfmt=lambda v: "∞" if v == math.inf else f"{v:.4f}" if v < 1000 else f"{v:.0f}",
                   saxis={"log": True, "cap": 100, "top": "flat"})
        cat["chart"] = [("shape", lambda recs: [(1.0, "Reuleaux"), (1 / math.sqrt(3), "circle")]), ("density", None)]
    return cat


# ---------- Malfatti stars: m pieces of any size covering the most of a star {n/2} (problems/malfatti) ----------
def gain4(v): return f"{v if abs(v) >= 5e-5 else 0.0:+.4f}"  # no "-0.0000"


def malfatti_pieces(rec, M):
    """The pieces (x, y, turn, size: side, or a disk's diameter) through the map M, larger pieces more opaque."""
    k, big = PIECE[rec["piece"]], max(p[3] for p in rec["pieces"])
    out = []
    for x, y, t, sz in rec["pieces"]:
        op = f'{0.4 + 0.55 * sz / big:.2f}'
        if k == 0:
            (cx, cy), (ex, _) = M(x, y), M(x + sz / 2, y)
            out.append(f'<circle cx="{cx}" cy="{cy}" r="{round(ex - cx, 2)}" fill="{COLOR[0]}" fill-opacity="{op}"/>')
        else: out.append(f'<polygon fill="{COLOR[k]}" fill-opacity="{op}" points="{pts(M, [(x + sz * (a - x), y + sz * (b - y)) for a, b in piece(k, x, y, t)])}"/>')
    return "".join(out)


def draw_malfatti(rec, px=480):
    """SVG: the best packing in the star, and the greedy one small in the lower right corner (which no star tip reaches)."""
    side = 2.6; s = px / side
    T = lambda c: (lambda x, y: (round((x * c[2] + c[0]) * s, 2), round((side - (y * c[2] + c[1])) * s, 2)))
    box = curved_outline(rec["container"])
    sw = stroke(s)
    def one(r, c, w):
        M = T(c)
        under, over = walls(f'<polygon points="{pts(M, box)}" fill="#ecebe6" stroke="#222" stroke-width="{w:.2f}" stroke-linejoin="round"/>')
        return under + f'<g stroke="#fff" stroke-width="{w / 2:.2f}" stroke-linejoin="round">{malfatti_pieces(r, M)}</g>' + over
    out = one(rec, (1.04, 1.56, 1.0), sw)
    g = rec.get("_greedy")
    if g: out += one(g, (2.25, 0.35, 0.33), sw * 0.5) + f'<text x="{round(2.25 * s, 2)}" y="{round((side - 0.02) * s, 2)}" font-size="{round(0.1 * s, 1)}" text-anchor="middle" fill="#666" font-family="system-ui, sans-serif">greedy</text>'
    return frame(px, out)


def malfatti_category():
    pages, D = [], ROOT / "data" / "malfatti" / "greedy"
    for n in STAR:
        for p, k in PIECE.items():
            recs = records("malfatti", f"{p}-{n}-*.json", lambda r: r["count"])
            if not recs: continue
            last = None
            for r in recs:  # greedy stops when nothing fits: its fraction stays where it stopped
                f = D / f"{r['_id']}.json"
                g = json.loads(f.read_text()) if f.exists() else None
                if g and g.get("verified"): last = g
                r["_greedy"], r["_gscore"], r["_gstop"] = (g if g and g.get("verified") else None), last["score"] if last else 0.0, g is None
            pages.append({"slug": f"malfatti/{SHAPE[k]}-{n}", "title": f"{SHAPE[k].capitalize()} of any size in a {STAR[n]}", "short": SHAPE[k].capitalize(),
                          "group": f"{STAR[n].capitalize()} {{{n}/2}}", "shape": SHAPE[k], "box": STAR[n], "records": recs,
                          "thumb": pick(recs, lambda r: r["count"], 8)})
    down6 = lambda v: f"{math.floor(v * 1e6) / 1e6:.6f}"  # the stored fraction is a proven lower bound: never round it up
    return {
        "key": "malfatti", "title": "Malfatti stars", "better": "better", "label": "m",
        "blurb": "m pieces of any size covering as much of a regular star as they can, against placing the largest that fits, one at a time.",
        "pages": pages, "draw": draw_malfatti, "num": lambda r: r["count"],
        "value": lambda r: r["score"], "vname": lambda r: "covered", "density": lambda r: r["score"],
        "shape": lambda r: r["score"] - r["_gscore"], "sname": "gain over greedy", "sfmt": lambda v: gain4(v),
        "chart": [("value", lambda recs: [([r["_gscore"] for r in recs], "greedy")]), ("shape", None)],
        "spans": lambda pg, r: [f"covered {down6(r['score'])}",
                                f"greedy {down6(r['_gscore'])}" + (" (stopped)" if r["_gstop"] else "") + f", gain {gain4(r['score'] - r['_gscore'])}"],
        "alt": lambda pg, r: f'{r["count"]} {pg["shape"]} of any size in a {pg["box"]}',
        "desc": lambda pg: f"The most of a {pg['box']} that m {pg['shape']} of any size are known to cover.",
        "lede": lambda pg: (f"My best coverings of a {pg['box']} with tips at radius 1 by m {pg['shape']} of any size, each against greedy "
                            "(the largest piece that fits, one at a time), drawn small in the corner. Larger pieces are darker."),
    }


def curved_category(reuleaux=False):
    """Curved polygons (the curvature free, in or out; least area) and Reuleaux polygons (odd n; smallest side)."""
    key, pages = ("reuleaux-polygons" if reuleaux else "curved"), []
    for n in ((3, 5, 7) if reuleaux else range(3, 9)):
        for p, k in PIECE.items():
            recs = records(key, f"{p}-{n}-*.json", lambda r: r["count"])
            if not recs: continue
            box = f"Reuleaux {NAME[n]}" if reuleaux else f"curved {NAME[n]}"
            pages.append({"slug": f"{key}/{SHAPE[k]}-{n}", "title": f"{SHAPE[k].capitalize()} in a {box}", "short": SHAPE[k].capitalize(),
                          "group": box[0].upper() + box[1:], "shape": SHAPE[k], "box": box, "n": n,
                          "records": recs, "thumb": pick(recs, lambda r: r["count"], CURVED_THUMB)})
    cat = dict(curved_metrics(not reuleaux, "s"), **{
        "key": key, "problem": "curved", "title": "Reuleaux polygons" if reuleaux else "Curved polygons",
        "blurb": ("Equal polygons of side 1, or disks of diameter 1, in the smallest Reuleaux polygon with 3, 5 or 7 corners." if reuleaux else
                  "Equal pieces in the polygon of least area whose sides are arcs of any curvature, bent in or out."),
        "pages": pages,
        "desc": lambda pg: f"{'Smallest' if reuleaux else 'Least-area'} known {pg['box']} holding n {pg['shape']} of {unit(pg['shape'])}.",
        "lede": lambda pg: (f"My smallest {pg['box']}s holding n {pg['shape']} of {unit(pg['shape'])}." if reuleaux else
                            f"My least-area {pg['box']}s holding n {pg['shape']} of {unit(pg['shape'])}, the curvature of the sides free."),
    })
    if not reuleaux:  # tau = curvature times side: below 0 the sides bend in
        def refs(recs):
            n = recs[0]["container"]["n"]
            return [(0.0, "flat"), (2 * math.sin(math.pi / n), "circle")] + ([(2 * math.sin(math.pi / (2 * n)), "Reuleaux")] if n % 2 else [])
        cat.update(shape=lambda r: r["container"]["tau"], sname="curvature × side", sfmt=gain4)
        cat["chart"] = [("shape", refs), ("density", None)]
    return cat


CATEGORIES = [torus_category, classic_category, lambda: curved_category(), lambda: curved_category(True), lambda: star_category(True), star_category,
              consecutive_category, shrinking_category, malfatti_category, gravity_category, lambda: gravity_category(True), gravity_bowl_category, gravity_tilt_category, flowers_category, twin_category, ring_category, mixed_category,
              lambda: surface_category("klein"), lambda: surface_category("cylinder"), lambda: surface_category("mobius"), symmetric_category]


# ---------- groups: the index shows one card per group; each group has a page of its categories ----------
NEW = os.environ.get("REDESIGN", "1") != "0"  # the grouped site; REDESIGN=0 builds the old single index
GROUPS = [  # slug, title, one line, category keys in order, upcoming categories (title, sketch container, piece, sizes)
    ("symmetric", "Rotational symmetry", "Packings that look the same after a turn.", ["symmetric"], [("In polygons", "turns 5", 4, (1,) * 5)]),
    ("mirror", "Mirror symmetry", "Packings that look the same in a mirror.", ["mirror"], [("In polygons", "mirrors 5", 5, (1,) * 5)]),
    ("torus", "Wrap-around surfaces", "Pieces wrap around the edges; on a Klein bottle or Möbius strip some come back mirrored.", ["torus", "klein", "cylinder", "mobius"], [("Mixed polygons", "square", [3, 4, 5])]),
    ("polygons", "Polygons in polygons", "Friedman's classic problems, PolyPack's records.", ["classic"], []),
    ("star", "Star containers", "Familiar pieces in a star.", ["star", "star-free"], [("Mixed polygons", "star 5 2", [3, 4, 5]), ("Plus cross", "plus", 4)]),
    ("curved", "Curved containers", "Familiar pieces in a Reuleaux triangle and other curved shapes.", ["curved", "reuleaux-polygons"],
     [("Mixed polygons", "reuleaux 3", [3, 4, 5]), ("Ellipse", "ellipse", 4), ("Pizza slice", "slice", 3)]),
    ("mixed", "Mixed polygons", "Different regular polygons in one container.", ["mixed"], [("Two shapes", "square", [3, 3, 4])]),
    ("sizes", "Mixed sizes", "Pieces of different sizes in one container.", ["consecutive", "shrinking", "malfatti"],
     [("Shrinking polygons", "triangle", 3, (1, .78, .6)), ("Malfatti stars", "star 5 2", 0, (1.5, .7, .45))]),
    ("gravity", "Under gravity", "Every piece must rest in balance; nothing is glued.", ["gravity", "gravity-cup", "gravity-bowl", "gravity-tilt"],
     [("Mixed piles", "box", [3, 4, 6]), ("Towers", "box", 3, (1, .8, .6)), ("Overhangs", "table", 4), ("Arches", "arch", 4, (1,) * 5)]),
    ("circle", "Around a circle", "Polygons around a circle, and polygons in a ring.", ["flowers", "twin", "ring"],
     [("Mixed flowers", "circle", [3, 4, 5, 6], (1,) * 4)]),
]
RENAME = {"gravity": "Piles in a box", "gravity-cup": "Piles in a cup", "gravity-bowl": "Piles in a bowl", "gravity-tilt": "Tilt-proof piles"}  # category titles on the grouped site
LOOP_FRAMES, LOOP_PX, LOOP_KB = 8, 200, 60


def last_dates():
    """data file (repo path) -> date of the last commit that touched it, from one git log."""
    import subprocess
    out, date = {}, None
    try: log = subprocess.run(["git", "log", "--format=%x00%as", "--name-only", "--", "data"], cwd=ROOT, capture_output=True, text=True).stdout
    except OSError: return out
    for line in log.splitlines():
        if line.startswith("\0"): date = line[1:]
        elif line and line not in out: out[line] = date
    return out


# Clicking a packing's picture opens a panel on the page (address #<figure id>): the picture large, its caption, links
# (its PolyPack board when it has one, the JSON, the checker) and its history from hist/<page>.json (histories()).
PANEL_JS = r"""  <dialog class="panel" aria-label="Packing details"><button class="x" aria-label="Close">×</button><div class="pb"></div></dialog>
  <script>
  (() => {
    const dlg = document.querySelector("dialog.panel"), body = dlg.querySelector(".pb");
    let hist = null;
    const who = (h) => !h || h === "jg-claude" ? "Jonathan Gunawan" : h;
    const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
    const link = (href, text) => { const a = el("a", text); a.href = href; if (/^https?:/.test(href)) { a.target = "_blank"; a.rel = "noopener"; } return a; };
    async function open(f) {
      const img = f.querySelector("img"), cap = f.querySelector("figcaption"), board = f.querySelector("a[href]:not(.t)");
      const pic = el("img"); pic.src = img.currentSrc || img.src; pic.alt = img.alt;
      const head = el("div", null, "ph"), title = el("h2", cap.querySelector("b, a.t").textContent);
      head.append(title, ...[...cap.querySelectorAll("span")].map((s) => el("p", s.textContent)));
      const links = el("p", null, "pl");
      if (board) links.append(link(board.href, "Open its PolyPack board"));
      links.append(link("@DATA@" + f.dataset.id + ".json", "JSON"));
      if ("@CHECK@") links.append(link("@CHECK@", "Proof checker"));
      head.append(links);
      const h = el("div", null, "hist"); h.append(el("h3", "History"));
      body.replaceChildren(pic, head, h);
      if (!dlg.open) dlg.showModal();
      try { hist = hist || await (await fetch("@HIST@")).json(); } catch { hist = {}; }
      const rows = (hist[f.dataset.id] || []).slice();
      if (!rows.length) { h.append(el("p", "No earlier versions in the gallery's history.", "muted")); return; }
      const t = el("table"), tr = el("tr");
      const notes = rows.some((r) => r[3]);
      for (const c of ["Date", "Value", "Change", "Holder"].concat(notes ? ["Remarks"] : [])) tr.append(el("th", c));
      t.append(tr);
      rows.forEach((r, i) => {
        const row = el("tr"), prev = i ? rows[i - 1][1] : null;
        row.append(el("td", r[0]), el("td", (+r[1]).toPrecision(10)), el("td", prev ? ((r[1] - prev) / prev * 100).toFixed(3) + "%" : "first"),
                   el("td", who(r[2])));
        if (notes) row.append(el("td", r[3]));
        t.prepend(row);
      });
      t.prepend(tr);
      h.append(t);
      if (board) h.append(el("p", "PolyPack keeps the full submission history on the board.", "muted"));
    }
    const fromHash = () => { const f = location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1)));
                             if (f && f.matches("figure[data-id]")) open(f); else if (dlg.open) dlg.close(); };
    document.addEventListener("click", (e) => {
      const f = e.target.closest("figure[data-id]");
      if (!f || !e.target.closest("img, .chip") || e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault(); location.hash = f.id;
    });
    document.addEventListener("keydown", (e) => { const f = e.key === "Enter" && e.target.closest && e.target.closest("figure[data-id]"); if (f && !e.target.closest("a.t")) { e.preventDefault(); location.hash = f.id; } });
    dlg.querySelector(".x").addEventListener("click", () => dlg.close());
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
    dlg.addEventListener("close", () => { if (location.hash) history.replaceState(null, "", location.pathname + location.search); });
    addEventListener("hashchange", fromHash); fromHash();
  })();
  </script>
"""

def histories():
    """data file (repo path) -> its score history, oldest first: [date, score, holder, remark] for each commit that changed
    the score (remark: "proven exact = ..." once a closed form is proven). One git log, then every past version read at
    once with git cat-file --batch."""
    import subprocess
    revs, subj, h = {}, {}, None
    try: log = subprocess.run(["git", "log", "--format=%x00%H %as", "--name-only", "--", "data"], cwd=ROOT, capture_output=True, text=True).stdout
    except OSError: return {}
    for line in log.splitlines():
        if line.startswith("\0"): h, date = line[1:].split(" ", 1); subj[h] = date
        elif line.endswith(".json"): revs.setdefault(line, []).append(h)
    keys = [(path, h) for path, hs in revs.items() for h in reversed(hs)]
    out = subprocess.run(["git", "cat-file", "--batch"], cwd=ROOT, input="".join(f"{h}:{p}\n" for p, h in keys).encode(), capture_output=True).stdout
    hist, at = {}, 0
    for path, h in keys:
        end = out.index(b"\n", at); head = out[at:end].split(); at = end + 1
        if head[-1] == b"missing": continue
        size = int(head[2]); blob = out[at:at + size]; at += size + 1
        try: d = json.loads(blob)
        except ValueError: continue
        if not isinstance(d, dict) or not isinstance(d.get("score"), (int, float)): continue
        L, note = hist.setdefault(path, []), f'proven exact = {closed_form(d["exact"])}' if d.get("exact") else ""
        if L and abs(L[-1][1] - d["score"]) <= 1e-12 * abs(d["score"]):  # same score: a re-proof or a reformat
            if note and not L[-1][3]: L[-1][3] = note
            continue
        L.append([subj[h], d["score"], d.get("holder"), note])
    return hist


def loop_svg(cat, pg):
    """The page's first packings (n = 1, 2, ...) as one small SVG that shows each in turn (CSS keyframes), at most LOOP_KB."""
    recs = pg["records"][:LOOP_FRAMES]
    while True:
        k, d = len(recs), 0.6
        frames = []
        for i, r in enumerate(recs):
            body = re.sub(r'^<svg[^>]*>|</svg>$', "", cat["draw"](r, LOOP_PX)).replace('id="c"', f'id="c{i}"').replace("url(#c)", f"url(#c{i})")
            frames.append(f'<g class="f" style="animation-delay:-{((k - i) % k) * d:.1f}s">{body}</g>')
        css = (f"<style>.f{{visibility:hidden;animation:s {k * d:.1f}s step-end infinite}}@keyframes s{{0%{{visibility:visible}}{100 / k:.3f}%{{visibility:hidden}}}}"
               "@media (prefers-reduced-motion:reduce){.f{animation:none}.f:first-of-type{visibility:visible}}</style>")
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {LOOP_PX} {LOOP_PX}" width="{LOOP_PX}" height="{LOOP_PX}">{css}{"".join(frames)}</svg>'
        if len(svg) <= LOOP_KB * 1024 or len(recs) <= 2: break
        recs = recs[:-1]
    name = f"img/{Path(pg['slug']).name}-loop.svg"
    (DOCS / pg["slug"]).parent.joinpath(name).write_text(svg)
    return f"{name}?v={hashlib.sha1(svg.encode()).hexdigest()[:8]}"


def tipattr(lines, bar=None):
    """The shared tooltip's data: lines (the first in bold), and optionally a strength bar (0..1)."""
    return f' data-tip="{html.escape("|".join(lines))}"' + (f' data-bar="{bar:.3f}"' if bar is not None else "")


# ---------- pages ----------
CSS = """
  :root { --fg: #1b1b1b; --muted: #6b6b6b; --line: #e6e6e6; --bg: #fdfdfc; --opt: #008a17; }
  @media (prefers-color-scheme: dark) { :root { --fg: #e8e8e6; --muted: #9a9a97; --line: #2c2c2b; --bg: #151515; --opt: #0aac23; } }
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
  @media (max-width: 34rem) { .grid:not(.groups) { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .75rem; } }  /* phones: two a row */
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
  .card.upcoming { opacity: .8; cursor: default; }
  .card .ph { aspect-ratio: 1; border-radius: 8px; border: 1px solid var(--line); }
  .card .ph svg { width: 100%; height: 100%; display: block; }
  .sk * { fill: none; stroke: var(--muted); stroke-width: .03; stroke-dasharray: .09 .06; stroke-linejoin: round; }
  .sk .gp { stroke-dasharray: .05 .045; opacity: .8; }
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
  .viz .vr { fill: none; stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 3; }
  .viz .vl { fill: none; stroke: var(--series); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
  .viz .vd { fill: var(--series); stroke: var(--bg); stroke-width: 2; }
  .viz .vh { fill: var(--series); stroke: var(--bg); stroke-width: 2; display: none; pointer-events: none; }
  .viz .vx { stroke: var(--muted); stroke-width: 1; display: none; pointer-events: none; }
  .viz a { cursor: pointer; outline: none; }
  .vtip { position: absolute; top: 0; padding: .35rem .55rem; border: 1px solid var(--line); border-radius: 6px; background: var(--bg);
          font-size: .8rem; line-height: 1.4; color: var(--muted); pointer-events: none; white-space: nowrap; font-variant-numeric: tabular-nums; }
  .vtip b { color: var(--fg); font-weight: 600; }
  .viz .vo { fill: var(--opt); }
  .viz .vw { fill: var(--bg); stroke: var(--muted); stroke-width: 1.5; }
  .vtip .vot { color: var(--opt); font-weight: 600; }
  .viz .vtr { fill: var(--muted); }
  .vtip .vot.tr { color: var(--muted); }
  .grid.big figure { position: relative; }
  figure[data-id] img { cursor: zoom-in; }
  dialog.panel { width: min(56rem, calc(100vw - 2rem)); max-height: calc(100vh - 2rem); padding: 1.25rem; border: 1px solid var(--line);
                 border-radius: 12px; background: var(--bg); color: var(--fg); }
  dialog.panel::backdrop { background: rgba(0,0,0,.45); }
  .panel .x { position: absolute; top: .5rem; right: .75rem; border: 0; background: none; color: var(--muted); font-size: 1.6rem; cursor: pointer; }
  .panel .pb { display: grid; grid-template-columns: minmax(0, 22rem) 1fr; gap: 1.25rem; }
  .panel .pb > img { width: 100%; height: auto; border: 1px solid var(--line); border-radius: 8px; }
  .panel h2 { margin: 0 0 .4rem; font-size: 1.2rem; text-transform: none; }
  .panel .ph p { margin: .15rem 0; font-size: .9rem; color: var(--muted); }
  .panel .pl { display: flex; flex-wrap: wrap; gap: .4rem 1rem; margin-top: .8rem !important; }
  .panel .hist { grid-column: 1 / -1; }
  .panel h3 { margin: .25rem 0 .5rem; font-size: 1rem; }
  .panel table { width: 100%; border-collapse: collapse; font-size: .85rem; font-variant-numeric: tabular-nums; }
  .panel th, .panel td { text-align: left; padding: .3rem .5rem; border-bottom: 1px solid var(--line); vertical-align: top; }
  .panel th { color: var(--muted); font-weight: 500; }
  .panel .muted { color: var(--muted); font-size: .85rem; }
  @media (max-width: 40rem) { .panel .pb { grid-template-columns: 1fr; } }
  .gap .nopic { aspect-ratio: 1; display: grid; place-items: center; border: 1px dashed var(--line); border-radius: 8px; color: var(--muted); font-size: .85rem; }
  .chip { position: absolute; top: .4rem; right: .4rem; display: flex; align-items: center; gap: .3rem; padding: .05rem .4rem;
          border-radius: 999px; font-size: .75rem; line-height: 1.35; color: #fff; background: rgba(20,20,20,.62);
          -webkit-backdrop-filter: blur(4px); backdrop-filter: blur(4px); border: 1px solid rgba(255,255,255,.35); }
  .chip::before { content: ""; width: .5rem; height: .5rem; border-radius: 50%; box-sizing: border-box; }
  .chip.proven { font-weight: 600; }
  .chip.proven::before { background: #0aac23; }  /* the dark-mode green: the pill is dark in both modes */
  .chip.likely { color: rgba(255,255,255,.8); }
  .chip.likely::before { border: 1.5px solid #b5b5b2; }
  .chip.trivial::before { background: #b5b5b2; }
  .legend { color: var(--muted); font-size: .85rem; margin-top: -.4rem; }
"""


NEW_CSS = """
  @media (prefers-reduced-motion: no-preference) { @view-transition { navigation: auto; } }
  .crumbs { font-size: .85rem; color: var(--muted); }
  .crumbs a { color: var(--muted); }
  h1.g { font: 600 2.6rem/1.15 ui-serif, Georgia, "Times New Roman", serif; letter-spacing: -.01em; margin: .5rem 0 .4rem; }
  h2.c { font-size: 1.5rem; font-weight: 700; letter-spacing: -.005em; text-transform: none; color: var(--fg); margin: 2.75rem 0 .35rem; }
  .ghead { display: flex; gap: 1.5rem; align-items: center; margin: 1.25rem 0 .5rem; }
  .ghead img { width: 9rem; height: 9rem; border-radius: 10px; border: 1px solid var(--line); background: #fff; flex: none; }
  .jump { position: sticky; top: 0; z-index: 5; display: flex; flex-wrap: wrap; gap: .25rem 1rem; padding: .5rem 0; margin: 0 0 1rem;
          background: var(--bg); border-bottom: 1px solid var(--line); font-size: .85rem; }
  .jump a { color: var(--muted); text-decoration: none; } .jump a[aria-current] { color: var(--fg); font-weight: 600; }
  .grid.groups { grid-template-columns: repeat(auto-fill, minmax(16rem, 1fr)); gap: 1.5rem; }
  .gcard figcaption b { font: 600 1.35rem/1.2 ui-serif, Georgia, serif; text-decoration: none !important; }
  .gcard figcaption span { margin-top: .15rem; }
  .fact { display: none !important; }
  @media (hover: none) { .fact { display: block !important; } }
  @media (max-width: 34rem) { .grid.groups { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem .75rem; }
    .gcard figcaption b { font-size: 1.05rem; } .gcard figcaption { font-size: .85rem; } }  /* phones: two groups a row */
  .tip { position: absolute; z-index: 20; max-width: 19rem; padding: .45rem .65rem; border-radius: 8px; font-size: .8rem; line-height: 1.45;
         color: #fff; background: rgba(20,20,20,.72); -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px);
         border: 1px solid rgba(255,255,255,.35); pointer-events: none; opacity: 0; visibility: hidden; transition: opacity .15s, visibility .15s;
         font-variant-numeric: tabular-nums; }
  .tip.on { opacity: 1; visibility: visible; }
  .tip b { display: block; font-weight: 600; }
  .tip div { color: rgba(255,255,255,.85); }
  .tip::after { content: ""; position: absolute; left: calc(var(--ax, 50%) - 6px); bottom: -6px; border: 6px solid transparent;
                border-bottom: 0; border-top-color: rgba(20,20,20,.72); }
  .tip.below::after { bottom: auto; top: -6px; border: 6px solid transparent; border-top: 0; border-bottom-color: rgba(20,20,20,.72); }
  .tip .bar { display: block; height: 5px; margin-top: .4rem; border-radius: 3px; background: linear-gradient(90deg, #0aac23 calc(var(--v) * 100%), rgba(255,255,255,.25) 0); }
"""


# The grouped site's one script: a card's preview loops only while that card is hovered or focused (never on touch screens
# or under reduced motion), and one shared
# tooltip for every [data-tip] element: 0.3 s delay, above or below to stay in view, hover and keyboard focus, Esc closes.
# Touch screens get no tooltip; their cards show a fact line instead (CSS).
TIP_JS = """  <script>
  (() => {
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches && matchMedia("(hover: hover)").matches)
      for (const i of document.querySelectorAll("img[data-loop]")) {  // still until its own card is hovered or focused
        const still = i.getAttribute("src"), a = i.closest("a") || i;
        const play = () => { i.src = i.dataset.loop; }, stop = () => { i.src = still; };
        a.addEventListener("mouseenter", play); a.addEventListener("mouseleave", stop);
        a.addEventListener("focus", play); a.addEventListener("blur", stop);
      }
    if (matchMedia("(hover: none)").matches) return;
    const tip = document.createElement("div"); tip.className = "tip"; tip.setAttribute("role", "tooltip"); document.body.append(tip);
    let timer = null, cur = null;
    const hide = () => { clearTimeout(timer); tip.classList.remove("on"); cur = null; };
    const show = (el) => {
      tip.replaceChildren(...el.dataset.tip.split("|").map((t, i) => { const d = document.createElement(i ? "div" : "b"); d.textContent = t; return d; }));
      if (el.dataset.bar) { const b = document.createElement("i"); b.className = "bar"; b.style.setProperty("--v", el.dataset.bar); tip.append(b); }
      const r = el.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight, below = r.top - h - 10 < 0;
      const x = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), innerWidth - w - 8);
      tip.classList.toggle("below", below);
      tip.style.left = x + scrollX + "px"; tip.style.top = (below ? r.bottom + 10 : r.top - h - 10) + scrollY + "px";
      tip.style.setProperty("--ax", Math.min(Math.max(12, r.left + r.width / 2 - x), w - 12) + "px");
      tip.classList.add("on");
    };
    const on = (e) => { const el = e.target.closest && e.target.closest("[data-tip]"); if (!el || el === cur) return; hide(); cur = el; timer = setTimeout(() => show(el), 300); };
    const off = (e) => { const el = e.target.closest && e.target.closest("[data-tip]"); if (el && !el.contains(e.relatedTarget)) hide(); };
    document.addEventListener("mouseover", on); document.addEventListener("mouseout", off);
    document.addEventListener("focusin", on); document.addEventListener("focusout", off);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
  })();
  </script>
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



# ---------- page components: each returns its HTML; a page and the index are compositions of them ----------
def head(title, desc, path, image=None):
    url = SITE + path
    og = f'<meta property="og:image" content="{SITE}{image}">' if image else ""
    return f"""<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="canonical" href="{url}">
<meta name="author" content="Jonathan Gunawan">
<meta property="og:type" content="website">
<meta property="og:url" content="{url}">
<meta property="og:title" content="{html.escape(title)}">
<meta property="og:description" content="{html.escape(desc)}">
{og}
<meta name="theme-color" content="#151515">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(desc)}">
<style>{CSS}{NEW_CSS if NEW else ""}</style>
</head>"""


def back_link(href, text): return f'  <a class="back" href="{href}">{text}</a>'


def footer():
    return ('  <footer><a href="https://jonathangun.github.io/">Jonathan Gunawan</a><a href="https://polypack.fly.dev">PolyPack</a>'
            f'<a href="https://erich-friedman.github.io/packing/">Erich\'s Packing Center</a><a href="{REPO}">Source</a></footer>')


def header(title, lede): return f'  <h1>{html.escape(title)}</h1>\n  <p class="lede">{lede}</p>\n'


def para(text): return f'  <p>{text}</p>\n'


def grid(items, big=False): return f'  <div class="grid{" big" if big else ""}">\n' + "\n".join(items) + "\n  </div>\n"


def figure(fid, img, alt, title, lines, href=None, tier=None, tip="", data=""):
    """One picture on a category page with its caption; with href the picture and the title link out. A tier (TIER_WORDS)
    is a chip in the picture's top-right corner with its meaning as a tooltip. tip: the shared tooltip's attributes (tipattr)."""
    a, b = TIER_WORDS.get(tier, ("", ""))
    pic = f'<img src="{img}" loading="lazy" width="480" height="480" alt="{alt}">' + (f'<span class="chip {tier}"{tipattr([a, b[:1].upper() + b[1:]])}>{a.lower()}</span>' if tier else "")
    title = f'<a {href}{tip}>{pic}</a><figcaption><a class="t" {href}>{title}</a>' if href else f'<div{tip}{" tabindex=\"0\"" if tip else ""}>{pic}</div><figcaption><b>{title}</b>'
    return f'<figure id="{fid}"{data}>{title}' + "".join(f"<span>{s}</span>" for s in lines) + '</figcaption></figure>'


def card(href, img, alt, frames, ns, label, title):
    """A page's card on the index; hovering it plays the page's pictures (GROW)."""
    return (f'<a class="card" href="{href}"><figure><img src="{img}" loading="lazy" alt="{html.escape(alt)}" '
            f'data-frames="{frames}" data-ns="{ns}" data-k="{label}">'
            f'<span class="at"></span><figcaption><b>{html.escape(title)}</b></figcaption></figure></a>')


# Rough sketch for an upcoming card: the container outline and a few ghost pieces, dashed, in a 2 x 2 box about 0 (y up).
# It only hints at the problem; the pieces need not fit. Slots: (x, y) and base radius per container kind.
SKETCH_SLOTS = {"star": ([(0, .32), (-.3, -.12), (.3, -.12)], .17), "box": ([(-.38, -.6), (.3, -.6), (-.05, -.05)], .3),
                "V": ([(0, -.42), (-.28, .05), (.28, .05)], .24), "dented": ([(0, .2), (-.2, -.15), (.2, -.15)], .15),
                "bowl": ([(-.4, -.02), (.4, -.02), (0, -.35)], .25), "table": ([(-.2, -.2), (.05, .06), (.35, .32)], .184),
                "arch": ([(-.7, -.5), (-.5, .08), (0, .36), (.5, .08), (.7, -.5)], .24), "plus": ([(0, 0), (0, .6), (.6, 0)], .3),
                "ellipse": ([(-.5, 0), (0, 0), (.5, 0)], .26), "slice": ([(0, -.2), (-.2, .35), (.2, .35)], .2),
                "circle": ([(0, .5), (.5, 0), (0, -.5), (-.5, 0)], .3), "twocircles": ([(0, .5), (-.62, -.5), (.62, -.5)], .2)}


def ngon(k, r, cx=0, cy=0, t=0):
    return [(cx + r * math.cos(t + math.pi / 2 + 2 * math.pi * j / k), cy + r * math.sin(t + math.pi / 2 + 2 * math.pi * j / k)) for j in range(k)]


def sketch(container, piece, sizes=(1, 1, 1)):
    """container: circle, ellipse, slice, plus, bowl, table, arch, square, triangle, pentagon, hexagon, box, V, twocircles, "star n q", "reuleaux k", "dented k", "mirrors k" or "turns k"; piece: k (0 a disk)
    or a list of k, one per ghost; sizes scale the ghosts."""
    P = lambda V: "M" + " L".join(f"{x:.3f},{-y:.3f}" for x, y in V) + "Z"
    kind, *arg = container.split()
    if kind in ("square", "triangle", "pentagon", "hexagon"):
        k = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6}[kind]
        out = P(ngon(k, .92, 0, -.08 if k == 3 else 0, math.pi / k if k == 4 else 0))
    elif kind == "bowl": out = "M-.9,-.35 A.9,.9 0 0 0 .9,-.35"
    elif kind == "table": out = "M-.9,.33 L.1,.33 L.1,.95"
    elif kind == "arch": out = "M-.95,.75 L.95,.75"
    elif kind == "plus": out = "M-.31,-.92 L.31,-.92 L.31,-.31 L.92,-.31 L.92,.31 L.31,.31 L.31,.92 L-.31,.92 L-.31,.31 L-.92,.31 L-.92,-.31 L-.31,-.31Z"
    elif kind == "ellipse": out = "M-.92,0 A.92,.55 0 1 0 .92,0 A.92,.55 0 1 0 -.92,0Z"
    elif kind == "slice": out = "M0,.9 L-.62,-.62 A1.65,1.65 0 0 1 .62,-.62Z"
    elif kind == "circle": out = "M-.92,0 A.92,.92 0 1 0 .92,0 A.92,.92 0 1 0 -.92,0Z"
    elif kind in ("mirrors", "turns"): out = P(ngon(int(arg[0]), .92))
    elif kind == "star":
        n, q = int(arg[0]), int(arg[1]); r = .92 * math.cos(math.pi * q / n) / math.cos(math.pi * (q - 1) / n)
        out = P([((.92 if j % 2 == 0 else r) * math.cos(math.pi / 2 + j * math.pi / n), (.92 if j % 2 == 0 else r) * math.sin(math.pi / 2 + j * math.pi / n)) for j in range(2 * n)])
    elif kind in ("reuleaux", "dented"):  # arcs between the corners of a k-gon, bulging out or in
        k = int(arg[0]); V = ngon(k, .86 if kind == "reuleaux" else .95, 0, -.06 if k == 3 else 0)
        rad = math.dist(V[0], V[k // 2]) if kind == "reuleaux" else 2.2
        out = f"M{V[0][0]:.3f},{-V[0][1]:.3f}" + "".join(f" A{rad:.3f},{rad:.3f} 0 0 {0 if kind == 'reuleaux' else 1} {x:.3f},{-y:.3f}" for x, y in V[1:] + V[:1])
    elif kind == "twocircles": out = "".join(f"M{c - .3:.2f},0 A.3,.3 0 1 0 {c + .3:.2f},0 A.3,.3 0 1 0 {c - .3:.2f},0" for c in (-.34, .34))
    elif kind == "box": out = "M-.8,-.75 L-.8,.95 L.8,.95 L.8,-.75"
    else: out = "M-.9,-.8 L0,.9 L.9,-.8"  # V
    slots, r0 = SKETCH_SLOTS.get(kind, ([(-.33, -.28), (.33, -.28), (0, .3)], .28))
    tilt = [0] * 9
    if kind in ("mirrors", "turns"):  # one piece towards each corner; "turns" tilts them off the mirror lines
        slots, r0, tilt = ngon(int(arg[0]), .5), .24, [2 * math.pi * j / int(arg[0]) + (.3 if kind == "turns" else 0) for j in range(int(arg[0]))]
    ks = piece if isinstance(piece, list) else [piece] * len(slots)
    ghosts = "".join(f'<circle class="gp" cx="{x:.3f}" cy="{-y:.3f}" r="{r0 * z:.3f}"/>' if k == 0 else
                     f'<path class="gp" d="{P(ngon(k, r0 * z, x, y, t + (math.pi / k if k % 2 == 0 else 0)))}"/>'
                     for (x, y), k, z, t in zip(slots, ks, sizes, tilt))
    return f'<svg class="sk" viewBox="-1 -1 2 2" aria-hidden="true"><path d="{out}"/>{ghosts}</svg>'


def upcoming_card(title, container, piece, sizes=(1, 1, 1)):
    return (f'<div class="card upcoming" aria-disabled="true"><figure><div class="ph">{sketch(container, piece, sizes)}</div>'
            f'<span class="at">upcoming</span><figcaption><b>{html.escape(title)}</b></figcaption></figure></div>')


def section(title, blurb, groups):
    return f'  <h2>{html.escape(title)}</h2>\n' + para(blurb) + "".join(
        (f'  <h3>{html.escape(g)}</h3>\n' if g else "") + grid(cs) for g, cs in groups.items())


def pcard(href, still, loop, alt, title, tip, fact, cls="card", vt=None, line=None):
    """A card on the grouped site: a still picture that loops (TIP_JS) while on screen, a tooltip, and a fact line for touch
    screens. vt names the picture and title for the view transition into the group page."""
    v = lambda part: f' style="view-transition-name: {vt}-{part}"' if vt else ""
    return (f'<a class="{cls}" href="{href}"{tip}><figure><img src="{still}" data-loop="{loop}" loading="lazy" width="480" height="480" '
            f'alt="{html.escape(alt)}"{v("pic")}><figcaption><b{v("title")}>{html.escape(title)}</b>'
            + (f'<span>{html.escape(line)}</span>' if line else "") + f'<span class="fact">{html.escape(fact)}</span></figcaption></figure></a>')


def crumbs(*parts):
    """Breadcrumbs: (text, href or None) pairs."""
    return '  <nav class="crumbs" aria-label="Breadcrumbs">' + " › ".join(f'<a href="{h}">{html.escape(t)}</a>' if h else html.escape(t) for t, h in parts) + "</nav>"


def page(title, desc, path, body, image=None, back=("../", "← Packing gallery"), nav=None):
    return f"""<!DOCTYPE html>
<html lang="en">
{head(title, desc, path, image)}
<body>
<main>
{nav or back_link(*back)}
{body}
{footer()}
</main>
</body>
</html>
"""


def pictures(cat, pg):
    """Draw every record of a page into its img/ folder; return picture name -> name?v=<content hash> in record order, so
    Pages' cache never pairs a new caption with an old picture."""
    out, ver = DOCS / pg["slug"], {}
    (out.parent / "img").mkdir(parents=True, exist_ok=True)
    for r in pg["records"]:
        name = f"img/{Path(pg['slug']).name}-{cat['num'](r)}.svg"
        svg = cat["draw"](r)
        (out.parent / name).write_text(svg)
        ver[name] = f"{name}?v={hashlib.sha1(svg.encode()).hexdigest()[:8]}"
    return ver


def record_tip(cat, pg, r, mark, dates):
    """A packing's tooltip: n, the value, density, tier, holder and date (and where a click goes)."""
    label, sp = cat.get("label", "n"), cat.get("spans", lambda pg, r: spans(cat, pg, r))(pg, r)
    t = tier(cat, r)
    lines = [f"{label} = {cat['num'](r)}", re.sub(r"<[^>]+>", "", sp[0])]
    if "density" in cat and cat["key"] != "malfatti": lines.append(f"density {dens_fmt(cat['density'](r))}")
    lines.append(tier_words(cat, r, t) or ("weak: at most 1 of 8 restarts found it" if mark == "weak" else "best known"))
    who = classic_holder(r["holder"]) if "holder" in r else "Jonathan Gunawan"
    when = r.get("date") or dates.get(f"data/{cat['key']}/{r.get('_id')}.json")
    lines.append(who + (f", {str(when)[:10] if re.match(r'\d{4}-', str(when)) else when}" if when else ""))
    if cat["key"] == "classic": lines.append("opens on PolyPack")
    elif "href" in cat: lines.append("opens its PolyPack board")
    return tipattr(lines)


def category_page(cat, pg, ver, dates=None):
    label = cat.get("label", "n")
    mk = marks(cat, pg) if NEW else [None] * len(pg["records"])
    figs = [figure(f"{label}{cat['num'](r)}", ver[name], cat["alt"](pg, r), f"{label} = {cat['num'](r)}",
                   cat.get("spans", lambda pg, r: spans(cat, pg, r))(pg, r), cat["href"](r) if "href" in cat else None,
                   tier(cat, r), record_tip(cat, pg, r, m, dates or {}) if NEW else "",
                   f' data-id="{r.get("_id", "")}"' if NEW else "")
            for (name, r), m in zip(zip(ver, pg["records"]), mk)]
    for g in pg.get("gaps", []):  # a value with no published coordinates: a caption, no picture
        n = g["n"]; at = next((i for i, r in enumerate(pg["records"]) if cat["num"](r) > n), len(figs))
        figs.insert(at, f'<figure id="{label}{n}" class="gap"><div class="nopic">no coordinates published</div>'
                        f'<figcaption><b>{label} = {n}</b><span>{cat["gap_name"](pg)} = {g["score"]}, {html.escape(g["status"])}</span>'
                        f'<span>{html.escape(classic_holder(g["holder"]))}</span></figcaption></figure>')
    links = " · ".join(cat.get("links", lambda pg: [])(pg) + ([] if cat.get("no_checker") else [f'<a href="{REPO}/blob/main/problems/{cat.get("problem", cat["key"])}/verify.py">My proof checker</a>'])
                       + [f'<a href="{REPO}/tree/main/data/{cat["key"]}">The packings as JSON</a>'])
    better = cat.get("better", "smaller")
    legend = tier_legend({tier(cat, r) for r in pg["records"]})
    return (header(pg["title"], cat["lede"](pg)) + (f'  <p class="legend">{legend}</p>\n' if legend else "") + chart(cat, pg) + grid(figs, big=True) + para(links)
            + (para(f'Found a {better} one? <a href="{REPO}/issues/new">Open an issue.</a>') if better else "") + (TIP_JS + PANEL_JS.replace("@HIST@", f"hist/{Path(pg['slug']).name}.json").replace("@DATA@", f"{REPO}/blob/main/data/{cat['key']}/").replace("@CHECK@", "" if cat.get("no_checker") else f"{REPO}/blob/main/problems/{cat.get('problem', cat['key'])}/verify.py") if NEW else ""))


def page_card(cat, pg, thumb, loop, dates):
    """A category page's card on its group page: tooltip with the problem, the n range, the tiers and the last change."""
    label, recs, mk = cat.get("label", "n"), pg["records"], marks(cat, pg)
    ns = [cat["num"](r) for r in recs]
    tiers = [tier(cat, r) for r in recs]
    tri, opt, lik, weak = tiers.count("trivial"), tiers.count("proven"), tiers.count("likely"), mk.count("weak")
    when = max((str(r.get("date") or dates.get(f"data/{cat['key']}/{r.get('_id')}.json") or "")[:10] for r in recs), default="")
    counts = " · ".join(f"{c} {w}" for c, w in ((tri, "trivial"), (opt, "proven"), (lik, "likely optimal"), (weak, "weak")) if c) or "no tier yet"
    tip = tipattr([pg["title"], cat["desc"](pg), f"{label} = {min(ns)} to {max(ns)}", counts] + ([f"last improved {when}"] if when else []))
    fact = f"{label} = {min(ns)}–{max(ns)}" + "".join(f" · {c} {w}" for c, w in ((tri, "trivial"), (opt, "proven"), (lik, "likely optimal")) if c)
    return pcard(f'{pg["slug"]}.html', f'{cat["key"]}/{thumb}', f'{cat["key"]}/{loop}', pg["title"], pg.get("short", pg["title"]), tip, fact)


def group_pages(info, status):
    """The index (one card per group) and one page per group with its categories, breadcrumbs and a jump bar."""
    groups = [(g, [k for k in keys if k in info], up) for g, *_, keys, up in [(x[0], x[3], x[4]) for x in GROUPS]]
    meta = {x[0]: x for x in GROUPS}
    gcards = []
    for slug, keys, up in groups:
        if not keys: continue
        _, title, line, *_ = meta[slug]
        live = {RENAME.get(k, info[k][0]["title"]) for k in keys}
        up = [u for u in up if u[0] not in live]
        n = {k: sum(len(pg["records"]) for pg in info[k][0]["pages"]) for k in keys}
        st = [status[k] for k in keys]
        good = sum(x["proven"] + x["likely"] for x in st) / max(1, sum(n.values()))  # trivial ones count apart
        triv = sum(x["trivial"] for x in st) / max(1, sum(n.values()))
        first = info[keys[0]]
        rated = any((ROOT / "strength" / f"{k}.json").exists() for k in keys) or good > 0  # gravity has no restart data yet: no bar
        tip = tipattr([title, line] + [f"{RENAME.get(k, info[k][0]['title'])}: {n[k]} packings" for k in keys] + [f"{u[0]}: upcoming" for u in up]
                      + ([f"proven or likely optimal: {good:.0%}"] if rated else []) + ([f"trivially optimal: {triv:.0%}"] if triv else []),
                      bar=good if rated else None)
        fact = f"{len(keys)} {'category' if len(keys) == 1 else 'categories'} · {sum(n.values())} packings"
        gcards.append(pcard(f"g-{slug}.html", first[2], first[3], title, title, tip, fact, cls="card gcard", vt=f"g-{slug}", line=line))
        jump = '  <nav class="jump" aria-label="Groups">' + "".join(
            f'<a href="g-{s}.html"{" aria-current=\"page\"" if s == slug else ""}>{html.escape(meta[s][1])}</a>' for s, ks, _ in groups if ks) + "</nav>\n"
        body = (f'  <div class="ghead"><img src="{first[2]}" data-loop="{first[3]}" width="480" height="480" alt="" style="view-transition-name: g-{slug}-pic">'
                f'<div><h1 class="g" style="view-transition-name: g-{slug}-title">{html.escape(title)}</h1><p class="lede">{html.escape(line)}</p></div></div>\n' + jump)
        for k in keys:
            cat, subs = info[k][0], info[k][1]
            body += f'  <h2 class="c" id="{k}">{html.escape(RENAME.get(k, cat["title"]))}</h2>\n' + para(cat["blurb"]) + "".join(
                (f'  <h3>{html.escape(g)}</h3>\n' if g else "") + grid(cs) for g, cs in subs.items())
        if up: body += '  <h2 class="c">Upcoming</h2>\n' + grid([upcoming_card(*u) for u in up])
        (DOCS / f"g-{slug}.html").write_text(page(title, line, f"g-{slug}.html", body + TIP_JS, nav=crumbs(("Packing gallery", "./"), (title, None))))
    body = (header("Packing gallery", 'Best known packings, one page per shape, like '
                   '<a href="https://erich-friedman.github.io/packing/">Erich Friedman\'s Packing Center</a>.')
            + '  <div class="grid groups">\n' + "\n".join(gcards) + "\n  </div>\n" + para('<a href="recent.html">Recent improvements</a>') + TIP_JS)
    (DOCS / "index.html").write_text(page("Packing gallery", "Best known packings, one page per shape.", "", body,
                                          back=("https://jonathangun.github.io/", "← Jonathan Gunawan")))


RECENT = 10  # entries on the recent page
RECENT_SKIP = {("2026-12-21", "curved"), ("2026-12-21", "reuleaux-polygons")}  # the old triangle pages' packings moved in, nothing new


def recent_page(moves, group_of):
    """One entry per category and day an improvement was published, newest first: how many records got better, and the
    picture of the biggest gain."""
    days = {}
    for key, cat, pg, r, img, h in moves:
        up = cat.get("better") in ("better", "steeper")  # bigger is better
        for (_, a, *_), (day, b, *_) in zip(h, h[1:]):
            g = (b / a - 1 if up else 1 - b / a) if a else 0
            if g > 1e-9 and (day, key) not in RECENT_SKIP:
                e = days.setdefault((day, key), {"cat": cat, "key": key, "n": set(), "best": None})
                e["n"].add(id(r))
                if not e["best"] or g > e["best"][0]: e["best"] = (g, pg, r, img, a, b)
    f = lambda v: f"{v:.6f}".rstrip("0").rstrip(".")
    figs = []
    for (day, key), e in sorted(days.items(), key=lambda x: (x[0][0], len(x[1]["n"])), reverse=True)[:RECENT]:
        g, pg, r, img, a, b = e["best"]; cat = e["cat"]; n = cat["num"](r); label = cat.get("label", "n")
        grp = group_of.get(key)
        title = RENAME.get(key) or (grp[1] if cat.get("parts") and grp else cat["title"])  # the symmetric parts are both "In a circle"
        date = time.strftime("%-d %b", time.strptime(day, "%Y-%m-%d"))
        figs.append(figure(f"{day}-{key}", img, html.escape(pg["title"]), f"{date} · {html.escape(title)}",
                           [f'{len(e["n"])} better, up to {100 * g:.1f}%', f'{html.escape(pg.get("short", pg["title"]))}, {label} = {n}: {f(a)} → {f(b)}'],
                           href=f'href="{pg["slug"]}.html#{label}{n}"'))
    body = header("Recent improvements", "The latest days a category got better, one entry per category and day.") + grid(figs) + TIP_JS
    (DOCS / "recent.html").write_text(page("Recent improvements", "The latest improvements in the packing gallery.", "recent.html", body,
                                           nav=crumbs(("Packing gallery", "./"), ("Recent improvements", None))))


def build():
    cats = [c for c in (f() for f in CATEGORIES) if c["pages"] and (os.environ.get("PREVIEW") or not c.get("draft"))]
    sections, total, status, info = [], 0, {}, {}
    dates = last_dates() if NEW else {}
    hist = histories() if NEW else {}
    group_of = {k: x for x in GROUPS for k in x[3]}
    moves = []  # (part key, category, page, record, picture, score history) for the recent page
    for cat in cats:
        groups, parts = {}, {}
        for pg in cat["pages"]:
            total += len(pg["records"])
            key = pg.get("part", cat["key"]) if NEW else cat["key"]
            part = dict(cat, **cat.get("parts", {}).get(key, {}), pages=[q for q in cat["pages"] if q.get("part", key) == key])
            groups = parts.setdefault(key, {})
            st = status.setdefault(key, {"trivial": 0, "proven": 0, "likely": 0, "none": 0, "weak": 0, "dips": []})
            for r in pg["records"]: st[tier(cat, r) or "none"] += 1
            st["weak"] += marks(cat, pg).count("weak")
            st["dips"] += dips(cat, pg)
            ver = pictures(cat, pg)
            if NEW:
                for r, v in zip(pg["records"], ver.values()):
                    if (h := hist.get(f"data/{cat['key']}/{r.get('_id')}.json")): moves.append((key, part, pg, r, f"{cat['key']}/{v}", h))
                hf = (DOCS / pg["slug"]).parent / "hist" / f"{Path(pg['slug']).name}.json"; hf.parent.mkdir(parents=True, exist_ok=True)
                hf.write_text(json.dumps({r["_id"]: hist[k] for r in pg["records"] if (k := f"data/{cat['key']}/{r.get('_id')}.json") in hist}, separators=(",", ":")))
            thumb = ver[f"img/{Path(pg['slug']).name}-{cat['num'](pg['thumb'])}.svg"]
            g = group_of.get(key)
            nav = crumbs(("Packing gallery", "../"), (g[1], f"../g-{g[0]}.html"), (RENAME.get(key, part["title"]), f"../g-{g[0]}.html#{key}")) if NEW and g else None
            (DOCS / pg["slug"]).with_suffix(".html").write_text(
                page(pg["title"], cat["desc"](pg), pg["slug"] + ".html", category_page(cat, pg, ver, dates), image=f"{cat['key']}/{thumb}", nav=nav))
            if NEW:
                loop = loop_svg(cat, pg)
                if key not in info or pg["slug"] == part.get("cover"): info[key] = [part, groups, f"{cat['key']}/{thumb}", f"{cat['key']}/{loop}"]
                groups.setdefault(pg.get("group", ""), []).append(page_card(cat, pg, thumb, loop, dates)); continue
            groups.setdefault(pg.get("group", ""), []).append(card(
                f'{pg["slug"]}.html', f'{cat["key"]}/{thumb}', pg["title"], ",".join(f"{cat['key']}/{v}" for v in ver.values()),
                ",".join(str(cat["num"](r)) for r in pg["records"]), cat.get("label", "n"), pg.get("short", pg["title"])))
        for g, *card_ in cat.get("planned", []):  # dimmed, not links, after the live cards of their group (default the last)
            if NEW and card_[0] in ("Shrinking polygons", "Pieces of any size"): continue  # upcoming categories of their group now
            home = next((p for p in parts.values() if g in p), groups)  # the part that has this group
            home.setdefault(g if g is not None else list(home)[-1], []).append(upcoming_card(*card_))
        sections.append(section(cat["title"], cat["blurb"], groups))
    if NEW: group_pages(info, status); recent_page(moves, group_of)
    else:
      body = header("Packing gallery", 'Best known packings, one page per shape, like '
                    '<a href="https://erich-friedman.github.io/packing/">Erich Friedman\'s Packing Center</a>.') + "".join(sections) + GROW
      (DOCS / "index.html").write_text(page("Packing gallery", "Best known packings, one page per shape.",
                                            "", body, back=("https://jonathangun.github.io/", "← Jonathan Gunawan")))
    for old, new in (("reuleaux", "reuleaux-polygons"), ("reuleaux-free", "curved")):  # replaced by the n-corner pages: n = 3 lives on
        for f in (DOCS / old).glob("*.html"):
            to = f"../{new}/{f.stem}-3.html"
            f.write_text(f'<!DOCTYPE html><meta charset="utf-8"><title>Moved</title><meta http-equiv="refresh" content="0; url={to}">'
                         f'<link rel="canonical" href="{to}"><a href="{to}">Moved here.</a>')
    (DOCS / ".nojekyll").write_text("")
    status["gravity-cup"]["known_weak"] = [{"page": "gravity-cup/pentagons", "n": 11, "note": "7.979 while n = 12 is 7.882; dropping a piece unbalances the pile"}]
    if not os.environ.get("PREVIEW") and DOCS == ROOT / "docs":  # private status of the live categories: tiers and dips, not on the site
        (ROOT / "strength").mkdir(exist_ok=True)
        (ROOT / "strength" / "status.json").write_text(json.dumps(status, indent=1))
    print(f"{total} packings on {sum(len(c['pages']) for c in cats)} pages")


if __name__ == "__main__":
    if len(sys.argv) > 1: import_details(sys.argv[1])
    build()
