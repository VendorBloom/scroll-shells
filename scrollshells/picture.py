"""Small technical pictures: a slice of the CT with the shell drawn on it, whole and close up. Plain CT, below 512 pixels."""

from __future__ import annotations

import os

import numpy as np

from .inputs import ct_levels, published
from .sample import RAYS, angles

OURS, THEIRS = np.array([1.0, 0.45, 0.05]), np.array([0.1, 0.85, 1.0])
SIDE = 500


def line(image, y, x, colour, wide=1):
    """Draw points as small squares."""
    y, x = np.rint(y).astype(int), np.rint(x).astype(int)
    for a in range(wide):
        for b in range(wide):
            ok = (y + a >= 0) & (x + b >= 0) & (y + a < image.shape[0]) & (x + b < image.shape[1])
            image[y[ok] + a, x[ok] + b] = colour


def curve(r, centre, many=12):
    """Points along a shell row: straight between neighbouring rays that both have a radius, otherwise nothing."""
    a = angles(RAYS)
    y, x = centre[0] + r * np.sin(a), centre[1] + r * np.cos(a)
    t = np.arange(many)[:, None] / many
    y, x = (v[None] + t * (np.roll(v, -1) - v)[None] for v in (y, x))
    ok = np.isfinite(y) & np.isfinite(x)
    return y[ok], x[ok]


def slice_picture(scroll, ct, z, centre, shells, corner=None, step=1):
    """The CT of slice z at one value per `step` voxels, `shells`: (row of radii, colour). corner: top left, or the whole slice."""
    level = ct[scroll.level + int(np.log2(step))]  # each level halves the one before
    if corner is None:
        corner = (0, 0)
        shape = level.shape[1:]
    else:
        shape = (SIDE, SIDE)
    low = [int(z // step), int(corner[0] // step), int(corner[1] // step)]
    image = level.read(low, [low[0] + 1, low[1] + shape[0], low[2] + shape[1]])[0].astype(float)
    dark, light = np.percentile(image[image > 0], [2, 99.6]) if (image > 0).any() else (0, 1)
    while max(image.shape) > SIDE:  # never more than 500 pixels
        image = image[:image.shape[0] // 2 * 2, :image.shape[1] // 2 * 2].reshape(image.shape[0] // 2, 2, -1, 2).mean((1, 3))
        step, low = step * 2, [low[0], low[1] // 2, low[2] // 2]
    rgb = np.repeat(np.clip((image - dark) / (light - dark), 0, 1)[..., None], 3, -1)
    for r, colour in shells:
        y, x = curve(r, centre)
        line(rgb, y / step - low[1], x / step - low[2], colour, 2)
    return rgb


def pictures(name, z, centre, rows, out, where=(0.3, 0.55, 0.8)):
    """For some heights of a scroll: the whole slice and one close-up at the rim. rows: list of (all radii, colour)."""
    from matplotlib import image as files

    s, small = published(name), 8
    ct = ct_levels(s)
    while max(s.shape[1:]) / small > 512 and s.level + int(np.log2(small)) + 1 < len(ct):
        small *= 2
    os.makedirs(out, exist_ok=True)
    for part in where:
        n = int(part * (len(z) - 1))
        shells = [(r[n], c) for r, c in rows]
        files.imsave(os.path.join(out, f"slice-{z[n]}.png"), np.clip(slice_picture(s, ct, z[n], centre[n], shells, step=small), 0, 1))
        good = np.flatnonzero(np.isfinite(shells[0][0]))
        if len(good):
            j = good[int(part * 7919) % len(good)]
            a, r = angles(RAYS)[j], shells[0][0][j]
            for step in (1, 2):
                middle = centre[n] + (r - 0.2 * SIDE * step) * np.array([np.sin(a), np.cos(a)])
                files.imsave(os.path.join(out, f"rim-{z[n]}-x{step}.png"), np.clip(slice_picture(s, ct, z[n], centre[n], shells, middle - SIDE * step / 2, step), 0, 1))
