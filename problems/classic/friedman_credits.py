# Who Erich Friedman's live pages credit for each value, for the classic pages: a record whose score lands in his printed
# value's window (his number is cut off, so [v, v + 10^-places), converted to PolyPack units with pairs.json's ratio)
# is shown under his finder's name and date.
# usage: python3 problems/classic/friedman_credits.py [--cache DIR]   (DIR holds <slug>.html; fetched pages are saved there)
# writes data/classic/friedman.json: {"N-M": {"n": {"value": "2.154+", "lo": .., "hi": .., "name": .., "when": ..}}}
import html, json, re, sys, time, unicodedata, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
cache = Path(sys.argv[sys.argv.index("--cache") + 1]) if "--cache" in sys.argv else None

def page(slug):
    if cache and (cache / f"{slug}.html").exists(): return (cache / f"{slug}.html").read_text(encoding="utf-8", errors="replace")
    t0 = time.time()
    h = urllib.request.urlopen(urllib.request.Request(f"https://erich-friedman.github.io/packing/{slug}/", headers={"User-Agent": "packing-gallery"}), timeout=60).read().decode("utf-8", "replace")
    time.sleep(max(1, time.time() - t0))
    if cache: cache.mkdir(parents=True, exist_ok=True); (cache / f"{slug}.html").write_text(h)
    return h

def parse(h):  # {n: (number, plus, credit)}: per table, the i-th label ("7." or "30-31.") goes with the i-th value cell
    out = {}
    for t in re.split(r"<table", h, flags=re.I)[1:]:
        labels, vals = [], []
        for c in re.split(r"<td", t, flags=re.I)[1:]:
            for a, b in re.findall(r"size=\+3>\s*(\d+)\.?(?:\s*[-–]\s*(\d+))?\.", c): labels.append(range(int(a), int(b or a) + 1))
            x = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c)))
            m = re.search(r"(?<![A-Za-z])[a-zA-Z] ?= (.*?)((?:Found|Trivial|Proved|Improved|Conjectured|Optimal).*|$)", x)
            if m:
                v = re.findall(r"(\d*\.?\d+) ?(\+?)", m.group(1).replace("–", "-"))
                vals.append((v[-1] if v else None, m.group(2).strip()))
        for r, (v, cr) in zip(labels, vals):
            for n in r:
                if v: out[n] = ("0" + v[0] if v[0].startswith(".") else v[0], v[1] == "+", cr)
    return out

def who(cr):  # "Found by Beppe Björkland in October 2026." -> ("Beppe Björkland", "October 2026"); the first finder only
    cr = unicodedata.normalize("NFC", re.split(r"\.\s+(?=(?:Proved|More|Improved|Found|See|Conjectured)\b)", cr)[0])
    cr = re.sub(r" and Proved by .*?(?= in \d| in [A-Z]|\.?$)", "", cr)
    m = re.match(r"(?:Found|Proved|Improved|Conjectured)(?: optimal)? by (.+?)(?: in ((?:[A-Z][a-z]+ )?\d{4}))?\.?$", cr)
    return (m.group(1).strip(), m.group(2)) if m else (None, None)

out = {}
for p in json.loads((ROOT / "data" / "classic" / "pairs.json").read_text()):
    if not p.get("friedman"): continue
    slug, ratio = p["friedman"]["url"].rstrip("/").split("/")[-1], p["friedman_ratio"]
    rows = {}
    for n, (v, plus, cr) in parse(page(slug)).items():
        name, when = who(cr)
        if not name: continue
        places = len(v.split(".")[1]) if "." in v else 0
        top = float(v) + (10 ** -places if plus else 1e-9 * float(v))
        rows[str(n)] = {"value": v + ("+" if plus else ""), "lo": float(v) / ratio - 1e-12, "hi": top / ratio, "name": name, "when": when}
    out[f"{p['N']}-{p['M']}"] = rows
    print(slug, len(rows))
(ROOT / "data" / "classic" / "friedman.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

