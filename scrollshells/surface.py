"""Write a shell as the project's tifxyz surface: rows go up the scroll, columns once around the centre line."""

from __future__ import annotations

import json
import os

import numpy as np
import tifffile

from .sample import RAYS, angles

SPACING = 10  # slices between rows: close enough for the spiral fit's table, which smooths over four slices


def grid(z, centre, shell, number=None, spacing=SPACING, step=32, most=25.0):
    """Points (rows, columns, zyx) between the measured slices: straight from one measured slice to the next where both
    have the shell at about the same radius; other places stay empty (nan). Also the winding number at every point."""
    rows = np.arange(np.ceil(z[0] / spacing) * spacing, z[-1] + 1, spacing)
    low = np.clip(np.searchsorted(z, rows, side="right") - 1, 0, len(z) - 2)
    t = (rows - z[low]) / (z[low + 1] - z[low])
    a, b = shell[low], shell[low + 1]
    near = (np.abs(a - b) <= most) & ((z[low + 1] - z[low]) <= step + 1)[:, None]
    r = np.where(near, a + t[:, None] * (b - a), np.where(np.abs(t)[:, None] < 0.16, a, np.where(np.abs(1 - t)[:, None] < 0.16, b, np.nan)))
    c = centre[low] + t[:, None] * (centre[low + 1] - centre[low])
    ang = angles(RAYS)
    points = np.stack([np.repeat(rows[:, None], RAYS, 1), c[:, :1] + r * np.sin(ang), c[:, 1:] + r * np.cos(ang)], -1)
    points[~np.isfinite(r)] = np.nan
    if number is None:
        return points, None
    closer = np.where(t < 0.5, low, low + 1)
    w = number[closer]
    return points, np.where(np.isfinite(r), w, np.nan)


def write(folder, points, facts, extra=None):
    """A tifxyz folder: x.tif, y.tif, z.tif, meta.json; empty cells are -1. `extra`: more pictures on the same grid."""
    os.makedirs(folder, exist_ok=True)
    good = np.isfinite(points).all(-1)
    out = np.where(good[..., None], np.round(points * 8) / 8, -1).astype(np.float32)
    for k, name in enumerate("zyx"):
        tifffile.imwrite(os.path.join(folder, f"{name}.tif"), out[..., k], compression="zlib", compressionargs={"level": 9})
    for name, picture in (extra or {}).items():
        tifffile.imwrite(os.path.join(folder, f"{name}.tif"), np.nan_to_num(np.round(picture * 4) / 4, nan=-1).astype(np.float32),
                         compression="zlib", compressionargs={"level": 9})
    used = out[good]
    across = np.linalg.norm(np.diff(out, axis=1), axis=-1)[good[:, 1:] & good[:, :-1]]
    up = np.linalg.norm(np.diff(out, axis=0), axis=-1)[good[1:] & good[:-1]]
    meta = {"format": "tifxyz", "type": "seg", "uuid": facts["uuid"], "scale": [1 / float(np.median(across)), 1 / float(np.median(up))],
            "bbox": [used.min(0)[::-1].tolist(), used.max(0)[::-1].tolist()]} | {k: v for k, v in facts.items() if k != "uuid"}
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def read(folder):
    """Points (rows, columns, zyx) of a tifxyz folder, empty cells nan."""
    p = np.stack([tifffile.imread(os.path.join(folder, f"{n}.tif")) for n in "zyx"], -1).astype(np.float64)
    p[(p == -1).all(-1)] = np.nan
    return p


def carry(points, through):
    """Points through a frame map (a `framemaps.surfaces.Map`, which takes x, y, z)."""
    out = np.full(points.shape, np.nan)
    good = np.isfinite(points).all(-1)
    out[good] = through(points[good][:, ::-1])[:, ::-1]
    return out
