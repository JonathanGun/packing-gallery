# Draw a Malfatti-star packing (problems/malfatti) as a square SVG, each piece shaded by its size.
#   python3 problems/malfatti/draw.py data/malfatti/disk-5-6.json out.svg [px]
import importlib.util, json, math, sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("star_draw", Path(__file__).resolve().parents[1] / "star" / "draw.py")
star = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(star)


def svg(d, px=480):
    path, _ = star.outline(d["container"])
    L, n = 1.04, star.SIDES[d["piece"]]
    smax = max(p[3] for p in d["pieces"])
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-L} {-L} {2 * L} {2 * L}" width="{px}" height="{px}">',
           f'<rect x="{-L}" y="{-L}" width="{2 * L}" height="{2 * L}" fill="#fff"/>',
           f'<g transform="scale(1,-1)"><path d="{path}" fill="#f4f4f4" stroke="#111" stroke-width="{L * 0.006:.4f}"/>']
    for x, y, t, s in d["pieces"]:
        fill = f'hsl(9,60%,{70 - 40 * s / smax:.0f}%)'  # big pieces dark, small light
        if n == 0: out.append(f'<circle cx="{x:.5f}" cy="{y:.5f}" r="{s / 2:.5f}" fill="{fill}" stroke="#fff" stroke-width="{L * 0.004:.4f}"/>'); continue
        rho = s / (2 * math.sin(math.pi / n))
        pts = " ".join(f"{x + rho * math.cos(t + math.pi / 2 + 2 * math.pi * k / n):.5f},{y + rho * math.sin(t + math.pi / 2 + 2 * math.pi * k / n):.5f}" for k in range(n))
        out.append(f'<polygon points="{pts}" fill="{fill}" stroke="#fff" stroke-width="{L * 0.004:.4f}"/>')
    return "".join(out) + "</g></svg>"


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(svg(json.loads(Path(sys.argv[1]).read_text()), int(sys.argv[3]) if len(sys.argv) > 3 else 480))
