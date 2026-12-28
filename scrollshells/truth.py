"""What people have settled by hand or published before: winding anchors, numbered surfaces, outer shells."""

from __future__ import annotations

import io

import numpy as np
import tifffile
from framemaps.catalogue import by_id

from .inputs import BUCKET, SPIRAL_SETS, catalogue, fetch

SETS = {"PHerc0332": "PHerc0332/20251211183505/", "PHercParis4": "PHercParis4/"}


def tifxyz(address):
    """Points (rows, columns, zyx) of a published tifxyz folder; empty cells are nan."""
    x, y, z = (tifffile.imread(io.BytesIO(fetch(f"{address.rstrip('/')}/{n}.tif", "bytes"))).astype(np.float64) for n in "xyz")
    points = np.stack([z, y, x], -1)
    points[(points == -1).all(-1) | ~np.isfinite(points).all(-1)] = np.nan
    return points


def published_shell(name):
    """The shell in the project's spiral data set, in voxels of our grid, or None."""
    return tifxyz(SPIRAL_SETS + SETS[name] + "outer_shell") if name in SETS else None


def anchors(name, level=0):
    """Places with a winding number set by hand: rows of (z, y, x, number), and how the numbers count."""
    if name == "PHerc0332":  # `w_cont` already counts on along the sheet
        rows = [r for f in ("train", "held") for r in fetch(f"{SPIRAL_SETS}{SETS[name]}anchors/anchors_{f}_records.json")]
        return np.array([[*r["p"][::-1], r["w_cont"]] for r in rows]), "continuous"
    if name == "PHercParis4":  # one whole number for a turn of the sheet
        sets = fetch(SPIRAL_SETS + SETS[name] + "abs_winding.json")["collections"]
        rows = [[*q["p"][::-1], q["wind_a"]] for c in sets.values() for q in c["points"].values() if q.get("wind_a") is not None]
        return np.array(rows, float), "whole"
    if name == "PHerc0139":  # surfaces named after their winding
        rows = []
        for _, s in by_id(catalogue()[name].get("segments")):
            suffix = s.get("suffix") or ""
            if not (suffix[:1] == "w" and suffix[1:4].isdigit()):
                continue
            for d in s.get("data") or []:
                if d.get("type") == "tifxyz-transformed" and (d.get("parameters") or {}).get("target_volume") == "20260102150214":
                    p = tifxyz(BUCKET + d["origins"][0]["path"])
                    p = p[::max(1, len(p) // 60), ::max(1, p.shape[1] // 120)].reshape(-1, 3)
                    p = p[np.isfinite(p).all(1)] / 2**level
                    rows.append(np.column_stack([p, np.full(len(p), float(suffix[1:4]))]))
                    break
        return (np.concatenate(rows) if rows else np.zeros((0, 4))), "whole"
    return np.zeros((0, 4)), "none"


def as_polar(points, p):
    """(z, y, x) to (angle, radius) about the centre line of the polar pictures."""
    c = np.stack([np.interp(points[..., 0], p.axis[:, 0], p.axis[:, k]) for k in (1, 2)], -1)
    d = points[..., 1:3] - c
    return np.mod(np.arctan2(d[..., 0], d[..., 1]), 2 * np.pi), np.hypot(d[..., 0], d[..., 1])
