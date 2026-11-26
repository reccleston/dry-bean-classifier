"""Draw a pixel-art picture of a bean from its measurements.

The outline is an ellipse as long as MajorAxisLength and as wide as MinorAxisLength.
A dent is cut into one side, sized so that area ÷ convex area matches the bean's
Solidity: the more solid the bean, the shallower the dent. Every bean is drawn at the
same scale, so big beans look big and small beans look small.
"""
import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull

CELL = 12      # one square in the picture = 12×12 pixels of the original photo
FINE = 6       # each square is sampled 6×6 times to decide whether it's filled
CANVAS = (64, 42)   # squares across × down; fits the largest bean in the dataset
ZOOM = 6       # screen pixels per square

COLORS = {
    "bg": (246, 243, 236), "bg_alt": (238, 234, 225),
    "fill": (236, 219, 186), "shade": (214, 190, 148),
    "highlight": (250, 242, 222), "outline": (112, 78, 42),
}


def _dented_ellipse(x, y, a, b, depth):
    """Ellipse with semi-axes a, b and a circular bite of the given depth taken from the top edge."""
    inside = (x / a) ** 2 + (y / b) ** 2 <= 1
    if depth <= 0:
        return inside
    r = 0.75 * a                       # radius of the bite: wide and shallow, like a kidney bean
    cy = -b - r + depth                # bite circle sits above the bean and dips in by `depth`
    return inside & (x ** 2 + (y - cy) ** 2 > r ** 2)


def bean_mask(major, minor, solidity):
    """Boolean grid (rows × cols) of the squares the bean covers, centred on the canvas."""
    a, b = major / 2, minor / 2
    cols, rows = CANVAS
    # sample points at the centres of FINE×FINE sub-squares, in original-photo pixels
    xs = (np.arange(cols * FINE) + 0.5) * CELL / FINE - cols * CELL / 2
    ys = (np.arange(rows * FINE) + 0.5) * CELL / FINE - rows * CELL / 2
    x, y = np.meshgrid(xs, ys)

    sample_area = (CELL / FINE) ** 2
    target = np.clip(solidity, 0.6, 1.0)

    def solidity_of(depth):
        inside = _dented_ellipse(x, y, a, b, depth)
        hull = ConvexHull(np.column_stack([x[inside], y[inside]]))
        # hull.volume is the hull's area; add half its perimeter to cover the samples' own squares
        return inside.sum() * sample_area / (hull.volume + hull.area * CELL / FINE / 2)

    base = solidity_of(0.0)            # a plain ellipse, as drawn on this grid
    lo, hi = 0.0, b                    # find the dent depth that gives the right solidity
    for _ in range(18):
        mid = (lo + hi) / 2
        if solidity_of(mid) / base > target:
            lo = mid
        else:
            hi = mid
    fine = _dented_ellipse(x, y, a, b, lo)

    # a square is filled when at least half of its samples are inside the bean
    coverage = fine.reshape(rows, FINE, cols, FINE).mean(axis=(1, 3))
    mask = coverage >= 0.5
    # tidy the outline: drop squares that stick out with fewer than two filled neighbours
    for _ in range(2):
        p = np.pad(mask, 1)
        neighbours = p[:-2, 1:-1].astype(int) + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
        mask &= neighbours >= 2
    return mask


def bean_image(major, minor, solidity):
    """Pixel-art PIL image of the bean."""
    mask = bean_mask(major, minor, solidity)
    rows, cols = mask.shape
    r, c = np.indices(mask.shape)

    img = np.empty((rows, cols, 3), dtype=np.uint8)
    img[:] = COLORS["bg"]
    img[(r + c) % 2 == 1] = COLORS["bg_alt"]   # checkerboard shows the individual squares

    if mask.any():
        top, bottom = r[mask].min(), r[mask].max()
        left, right = c[mask].min(), c[mask].max()
        h, w = max(bottom - top, 1), max(right - left, 1)
        rel_y, rel_x = (r - top) / h, (c - left) / w

        img[mask] = COLORS["fill"]
        # shadow: squares near the bottom edge of the bean, following its curve
        below = np.zeros_like(mask)
        for k in range(1, max(2, h // 4) + 1):
            below[:-k] |= ~mask[k:]
        below[-1:] = True
        img[mask & (below | (rel_y > 0.8))] = COLORS["shade"]
        hl = mask & (rel_y > 0.15) & (rel_y < 0.4) & (rel_x > 0.18) & (rel_x < 0.42)
        img[hl] = COLORS["highlight"]                                   # shine near the top left

        # outline: filled squares with an empty neighbour
        padded = np.pad(mask, 1)
        edge = mask & ~(padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
        img[edge] = COLORS["outline"]

    big = np.kron(img, np.ones((ZOOM, ZOOM, 1), dtype=np.uint8))
    return Image.fromarray(big)
