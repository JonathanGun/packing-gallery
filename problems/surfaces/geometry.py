# Flat Klein bottle and Moebius strip on the cell [0, L)^2: where the copies of a piece are.
# Klein bottle: (x, y) -> (x + L, y) and the glide (x, y) -> (-x, y + L); a copy b cells up is mirrored when b is odd.
# Moebius strip: (x, y) -> (x + L, L - y), walls at y = 0 and y = L; a copy a cells across is mirrored when a is odd.
# Cylinder: (x, y) -> (x + L, y), walls at y = 0 and y = L (the Moebius strip without the twist).
# Mirroring a pose x -> -x takes theta to -theta; y -> L - y takes it to -theta - pi (PolyPack vertex convention).
import math

SURFACES = ("klein", "mobius", "cylinder")
WALLED = ("mobius", "cylinder")


def image(surface, L, x, y, th, a, b, pi=math.pi):
    """Pose of the copy of (x, y, th) in cell (a, b); pass mpmath's iv.pi to get intervals."""
    if surface == "klein":
        return (x + a * L, y + b * L, th) if b % 2 == 0 else (-x + a * L, y + b * L, -th)
    assert surface in WALLED and b == 0, (surface, b)
    if surface == "cylinder": return (x + a * L, y, th)
    return (x + a * L, y, th) if a % 2 == 0 else (x + a * L, L - y, -th - pi)


def offsets(surface, reach, L):
    """Cells whose copies can come within reach of a piece in the cell."""
    k = math.ceil(reach / L) + 1
    bs = range(-k, k + 1) if surface == "klein" else [0]
    return [(a, b) for a in range(-k, k + 1) for b in bs]


def verts(N, x, y, th):
    R = 1 / (2 * math.sin(math.pi / N))
    return [(x + R * math.cos(th + math.pi / 2 + 2 * math.pi * k / N), y + R * math.sin(th + math.pi / 2 + 2 * math.pi * k / N)) for k in range(N)]
