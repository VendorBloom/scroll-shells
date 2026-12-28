"""Find the outside of a scroll: for every slice and ray the outermost sheet that belongs to the body.

1. Papyrus is told from air by one brightness, found from the scroll's own histogram (Otsu's method).
2. What hangs together in all three directions is one piece; the largest is the body. Crumbs, dust and the remains of
   the holder are other pieces and do not count.
3. The outermost place of the body on a ray is moved to the outermost sheet of the surface prediction, if there is one
   within a sheet's reach. That is where a fit wants its last winding.
4. A place that differs from its surroundings by more than about one winding is doubtful and stays empty."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .sample import FINE, RAYS, SHEET_RAYS

EMPTY = np.nan


def bright(p, take=60):
    """The brightness between air and papyrus."""
    count = np.zeros(256)
    for n in np.linspace(0, len(p.z) - 1, min(take, len(p.z))).astype(int):
        count += np.bincount(p.get("ct", n).ravel(), minlength=256)
    count[0] = 0  # outside the mask
    share = count / count.sum()
    low, mean = np.cumsum(share), np.cumsum(share * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mean[-1] * low - mean) ** 2 / (low * (1 - low))
    return int(np.nanargmax(between))


def pieces(solid):
    """Label what hangs together in a stack of polar pictures (slice, ray, radius); the angle closes on itself."""
    label, count = ndimage.label(solid, np.ones((3, 3, 3), bool))
    parent = np.arange(count + 1)

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for shift in (-1, 0, 1):
        a, b = label[:, -1, max(0, shift):label.shape[2] + min(0, shift)], label[:, 0, max(0, -shift):label.shape[2] - max(0, shift)]
        both = (a > 0) & (b > 0)
        for i, j in np.unique(np.stack([a[both], b[both]], -1), axis=0):
            parent[root(i)] = root(j)
    names = np.array([root(k) for k in range(count + 1)])
    size = np.bincount(names, np.bincount(label.ravel(), minlength=count + 1))
    size[0] = 0
    return names, label, int(np.argmax(size))


def outline(p, threshold=None):
    """Outermost radius of the body for every slice and ray, in voxels, and the radius of the mask's edge."""
    threshold = threshold or bright(p)
    solid = np.zeros((len(p.z), RAYS, p.reach // FINE), bool)
    mask = np.zeros((len(p.z), RAYS))
    for n in range(len(p.z)):
        ct = p.get("ct", n)
        solid[n] = ct > threshold
        full = ct > 0
        mask[n] = np.where(full.any(1), full.shape[1] - np.argmax(full[:, ::-1], 1), 0) * FINE
    # neighbouring cells of a leaning sheet may miss each other between rays and slices: thicken along the ray to label
    joined = ndimage.binary_dilation(solid, np.ones((1, 1, 3), bool))
    names, label, main = pieces(joined)
    out = np.zeros((len(p.z), RAYS))
    for n in range(len(p.z)):
        own = solid[n] & (names[label[n]] == main)
        out[n] = np.where(own.any(1), own.shape[1] - np.argmax(own[:, ::-1], 1), 0) * FINE
    return np.where(out > 0, out, EMPTY), mask, threshold


def lengths(count, pairs):
    """For every run the number of runs in its sheet, as far as the links around hold together."""
    _, name = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (count, count)), directed=False)
    return np.bincount(name)[name]


def to_sheet(edge, ray, at, length, inside=28.0, beyond=8.0, least=40):
    """Move the edge of a slice to the outermost sheet of the prediction within reach that goes on for a while.
    `ray`, `at`, `length`: its runs and how far their sheets go on (40 runs are 10 degrees)."""
    every = SHEET_RAYS // RAYS
    row = ray // every
    near = (at < edge[row] + beyond) & (at > edge[row] - inside) & (length >= least)
    best = np.full(RAYS, EMPTY)
    top = np.full(SHEET_RAYS, -1.0)
    np.maximum.at(top, ray[near], at[near])
    pair = top.reshape(RAYS, every)
    seen = pair > 0
    best = np.where(seen.any(1), np.where(seen, pair, 0).sum(1) / np.maximum(seen.sum(1), 1), EMPTY)
    spread = np.where(seen.all(1), pair.max(1) - pair.min(1), 0)
    return np.where(spread < 12, best, EMPTY)


def smooth_median(r, size=(3, 7)):
    """Median over neighbouring slices and rays, empty cells left out."""
    a, b = size[0] // 2, size[1] // 2
    wide = np.pad(np.pad(r, ((a, a), (0, 0)), constant_values=np.nan), ((0, 0), (b, b)), mode="wrap")
    view = np.lib.stride_tricks.sliding_window_view(wide, size).reshape(*r.shape, -1)
    out = np.full(r.shape, np.nan)
    many = np.isfinite(view).sum(-1) >= size[0] * size[1] // 2
    out[many] = np.nanmedian(view[many], -1)
    return out


def clean(r, most=12.0, size=(3, 7)):
    """Empty the cells that stand out from their surroundings, twice, then the small islands."""
    r = r.copy()
    for _ in range(2):
        middle = smooth_median(r, size)
        slope = np.abs(np.roll(middle, -1, 1) - np.roll(middle, 1, 1)) / 2  # a leaning side may move this much per ray
        r[~(np.abs(r - middle) <= most + 2 * np.nan_to_num(slope))] = np.nan
    label, count = ndimage.label(np.isfinite(r))
    size = np.bincount(label.ravel())
    r[(label > 0) & (size[label] < 60)] = np.nan
    return r
