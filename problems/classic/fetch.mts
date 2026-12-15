// Fetch PolyPack's current records for the classic pairs: piece N in container M, N, M in {circle, 3, 4, 5, 6}, n = 1..100.
//   POLYPACK=../polypack node <tsx> problems/classic/fetch.mts [--refresh]
// Two GETs a pair: /api/records (leaders with holder names, and the published values) and /api/atlas (the packing PolyPack
// draws for each n: the site leader, or the published coordinates where those are better or the problem is closed).
// GETs only, one at a time, max(1 s, last response time) apart. A pair already in data/classic/pairs.json is skipped
// unless --refresh. Container centre, size and density come from PolyPack's own geometry (vendor/PolyPack).
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { setTimeout as sleep } from "node:timers/promises";

const BASE = "https://polypack.fly.dev", OUT = "data/classic", SHAPES = [0, 3, 4, 5, 6], NMAX = 100;
const geo = await import(pathToFileURL(resolve(process.env.POLYPACK ?? "../polypack", "vendor/PolyPack/packages/geometry/src/index.ts")).href);
const NAME: Record<number, string> = { 0: "circle", 3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon" };
const PLURAL: Record<number, string> = { 0: "Circles", 3: "Triangles", 4: "Squares", 5: "Pentagons", 6: "Hexagons" };
// Friedman's units against PolyPack's: his disks have radius 1 (PolyPack: diameter 1) and he gives a circle container by its
// radius (PolyPack: diameter). Same as state/friedman/live.json's per-page ratios in the fleet repo.
const ratio = (N: number, M: number) => (N === 0 && M !== 0 ? 2 : N !== 0 && M === 0 ? 0.5 : 1);
const CONVERSION: Record<string, string> = {
  "2": "his side s = 2 x PolyPack score (his disks have radius 1, PolyPack's diameter 1)",
  "0.5": "his radius r = PolyPack score / 2 (PolyPack scores a circle container by its diameter)",
  "1": "same number (circles in circles: both scales halve together; polygons: both use side 1 and container side)",
};
// PolyPack lists David Ellsworth for squares in squares; Friedman's page is now a pointer to Ellsworth's.
const FRIEDMAN_EXTRA: Record<string, { title: string; url: string; note: string }> = {
  "4-4": { title: "Squares in Squares", url: "https://erich-friedman.github.io/packing/squinsqu/", note: "now a pointer to David Ellsworth's page, https://kingbird.myphotos.cc/packing/squares_in_squares.html" },
};

let gets = 0, nextAt = 0;
async function get(path: string): Promise<any> {
  for (let attempt = 0; ; attempt++) {
    const wait = nextAt - Date.now();
    if (wait > 0) await sleep(wait);
    const t0 = Date.now();
    let res: Response | null = null, body: any = null;
    try {
      res = await fetch(BASE + path, { headers: { "User-Agent": "packing-gallery/0.1", "Accept-Encoding": "gzip" } });
      if (res.status === 200) body = await res.json();
    } catch (e) { if (attempt >= 4) throw e; }
    gets++;
    nextAt = Date.now() + Math.max(1000, Date.now() - t0); // response time includes the body
    if (body !== null) return body;
    if (res && res.status !== 429 && res.status < 500) throw new Error(`HTTP ${res.status} from ${path}`);
    if (attempt >= 4) throw new Error(`HTTP ${res?.status} from ${path}, gave up`);
    // 429 without Retry-After: ask again in 5 s; 5xx and network errors back off 5, 10, 20, 40 s
    const ra = Number(res?.headers.get("retry-after"));
    nextAt = Date.now() + (res?.status === 429 ? (ra > 0 ? ra * 1000 : 5000) : 5000 * 2 ** attempt);
  }
}

mkdirSync(OUT, { recursive: true });
const pairsFile = `${OUT}/pairs.json`;
const pairs: any[] = existsSync(pairsFile) ? JSON.parse(readFileSync(pairsFile, "utf8")) : [];
const refresh = process.argv.includes("--refresh"), t0 = Date.now(), odd: string[] = [];
for (const N of SHAPES) for (const M of SHAPES) {
  const key = `${N}-${M}`;
  if (!refresh && pairs.some((p) => p.N === N && p.M === M)) continue;
  const fetched_at = new Date().toISOString();
  const rec = await get(`/api/records?N=${N}&M=${M}`);
  const tiles: any[] = [];
  for (let from: number | null = 1; from !== null; ) {
    const a = await get(`/api/atlas?N=${N}&M=${M}&from=${from}&to=${NMAX}`);
    tiles.push(...a.tiles); from = a.next;
  }
  const leader = new Map<number, any>(), lit = new Map<number, any>();
  // site: the leader of each n; site_verified: where that leader awaits review, the best reviewed entry, which atlas draws
  for (const e of rec.site) leader.set(e.P, e);
  const byId = new Map<number, any>([...rec.site, ...(rec.site_verified ?? [])].map((e: any) => [e.id, e]));
  for (const l of rec.literature) lit.set(l.P, l);
  const have = new Set<number>(), bySource: Record<string, number> = {};
  for (const t of tiles) {
    const n = t.P, site = leader.get(n), l = lit.get(n);
    const pieces = t.pieces.map((p: any) => [p.x, p.y, p.theta]);
    const ev = geo.evaluate({ N, M, P: n, pieces: t.pieces, container_phi: t.container_phi });
    const c = ev.container;
    const density = (n * geo.pieceArea(N)) / geo.containerArea(M, c.size);
    const r: any = {
      N, M, n, score: t.score, source: t.source,
      holder: t.source === "site" ? (byId.get(t.id)?.name ?? null) : (l?.source_name ?? null),
      polypack_id: t.id ?? null, polypack_url: `${BASE}/#p=${N},${M},${n}&record`,
      container_phi: t.container_phi, container: { cx: c.cx, cy: c.cy, size: c.size },
      pieces, density, fetched_at,
    };
    if (t.verification) r.verification = t.verification;
    if (t.source === "literature") {
      r.literature = { value: l?.value, display: l?.display, status: l?.status, source_url: l?.source_url, coordinates_note: l?.coordinates_note };
    }
    // the site's leader when it is not the packing drawn: worse than the published value, or awaiting review
    if (site && site.id !== t.id) r.site_leader = { name: site.name, score: site.score, id: site.id, verification: site.verification };
    if (r.holder === null) odd.push(`${key}-${n}: no holder name for ${t.source} tile ${t.id ?? ""}`);
    if (!ev.valid) odd.push(`${key}-${n}: PolyPack's own check says invalid: ${ev.reasons.join("; ")}`);
    if (density > 1 + 1e-9) odd.push(`${key}-${n}: density ${density}`);
    // a published value is printed truncated (circle containers: his radius doubled, so twice the step)
    const slack = t.source === "literature" ? 2 * 10 ** -(l?.display_precision ?? 12) : 0;
    if (c.size < t.score * (1 - 1e-9) || c.size > t.score * (1 + 1e-9) + slack) odd.push(`${key}-${n}: score ${t.score}, arrangement's size ${c.size} (${t.source})`);
    writeFileSync(`${OUT}/${key}-${n}.json`, JSON.stringify(r));
    have.add(n); bySource[t.source] = (bySource[t.source] ?? 0) + 1;
  }
  const gaps: { n: number; score: number | null; holder: string | null; status: string | null }[] = [];
  // a gap is a problem with nothing to draw: closed, with a published value but no coordinates
  for (let n = 1; n <= NMAX; n++) if (!have.has(n)) { const l = lit.get(n); gaps.push({ n, score: l?.value ?? null, holder: l?.source_name ?? null, status: l?.status ?? null }); }
  const fl = rec.literature.find((l: any) => String(l.source_name).startsWith("Erich Friedman"));
  const friedman = fl ? { title: fl.source_name.split(": ").pop(), url: fl.source_url } : FRIEDMAN_EXTRA[key] ?? null;
  const sources = [...new Map(rec.literature.map((l: any) => [l.source_name, { name: l.source_name, url: l.source_url }])).values()];
  const entry = {
    N, M, piece: NAME[N], container: NAME[M], title: `${PLURAL[N]} in ${PLURAL[M]}`,
    friedman, friedman_ratio: ratio(N, M), friedman_conversion: CONVERSION[String(ratio(N, M))],
    literature_sources: sources, fetched: have.size, by_source: bySource, gaps, fetched_at,
  };
  const i = pairs.findIndex((p) => p.N === N && p.M === M);
  if (i >= 0) pairs[i] = entry; else pairs.push(entry);
  pairs.sort((a, b) => a.N - b.N || a.M - b.M);
  writeFileSync(pairsFile, JSON.stringify(pairs, null, 1) + "\n");
  console.log(`${key}: ${have.size} records ${JSON.stringify(bySource)}${gaps.length ? `, gaps ${gaps.map((g) => g.n).join(",")}` : ""}`);
}
for (const o of odd) console.log("odd:", o);
console.log(`${gets} GETs, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
