"""Does a shell lie on the outside of the papyrus? Asked of the CT itself, with no other shell as judge.

At places spread over the shell the CT is read along the way out from the centre line, one value per two voxels. A place
is right if there is papyrus at the shell (within `on` voxels of it) and only air in the stretch from `gap` to `far`
voxels outside it. Brightness halfway between air and papyrus, both taken from the scroll, parts the two."""

from __future__ import annotations

import numpy as np

from .inputs import IO
from .sample import RAYS, angles


def judge(level, scale, z, centre, shell, threshold, places=6000, on=6.0, gap=14.0, far=44.0, seed=1):
    """`level`: a CT array; `scale`: voxels of the shell's frame per voxel of it. Returns the shares of the places with
    papyrus at the shell, with air outside, with both, and the distance from the shell out to the last papyrus."""
    rng = np.random.default_rng(seed)
    row, ray = np.nonzero(np.isfinite(shell))
    if not len(row):
        return None
    pick = rng.choice(len(row), min(places, len(row)), replace=False)
    row, ray = row[pick], ray[pick]
    out = np.arange(-on, far + 1, 2.0)
    r = shell[row, ray][:, None] + out[None]
    y = centre[row, 0][:, None] + r * np.sin(angles(RAYS)[ray])[:, None]
    x = centre[row, 1][:, None] + r * np.cos(angles(RAYS)[ray])[:, None]
    p = np.stack([np.repeat(z[row][:, None], len(out), 1), y, x], -1) / scale

    def one(q):
        low = np.floor(q.min(0)).astype(int)
        box = level.read(low, np.floor(q.max(0)).astype(int) + 1)
        k = np.floor(q).astype(int) - low
        return box[k[:, 0], k[:, 1], k[:, 2]]

    v = np.array(list(IO.map(one, p))).astype(float)
    solid = v > threshold
    there = solid[:, np.abs(out) <= on].any(1)
    clear = solid[:, out >= gap].mean(1) < 0.1
    last = np.where(solid.any(1), out[solid.shape[1] - 1 - np.argmax(solid[:, ::-1], 1)], np.nan)
    return {"places": len(v), "papyrus_at_shell": round(float(there.mean()), 3), "air_outside": round(float(clear.mean()), 3),
            "both": round(float((there & clear).mean()), 3), "papyrus_ends_beyond_shell_by": np.round(np.nanquantile(last, [0.1, 0.5, 0.9]), 1).tolist()}
