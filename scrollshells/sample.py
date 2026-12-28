"""Read a scroll once along rays from its centre line and keep that: a polar picture every 32 slices.

    sheet    surface prediction, 0 or 1, one value per voxel along the ray (packed to bits)
    density  windings per voxel after the project's lasagna model, one value per 4 voxels, stored as published
    across   how squarely the ray meets the sheets: the part of the sheet normal along the ray, times 127
    along    the part of the sheet normal around the axis, times 127
    ct       CT, mean over 4 x 4 x 4 voxels

Rays leave the centre line within the slice, every half degree: ray j at (j + 0.5) / 2 degrees, counted from x to y."""

from __future__ import annotations

import os
import time

import numpy as np
from numcodecs import Blosc

from .inputs import ct_levels, lasagna_arrays, prediction_level, published, read_slices

RAYS, STEP, FINE = 720, 32, 4
ANGLES = (np.arange(RAYS) + 0.5) * 2 * np.pi / RAYS
PACK = Blosc(cname="zstd", clevel=4, shuffle=Blosc.SHUFFLE)


def rays(plane, centre, radius, step):
    """Values of a slice along all rays, nearest voxel. `centre` and `radius` in voxels of the slice."""
    r = (np.arange(radius) + 0.5) * step
    y = np.floor(centre[0] + r[None] * np.sin(ANGLES)[:, None]).astype(int)
    x = np.floor(centre[1] + r[None] * np.cos(ANGLES)[:, None]).astype(int)
    inside = (y >= 0) & (x >= 0) & (y < plane.shape[0]) & (x < plane.shape[1])
    return np.where(inside, plane[np.clip(y, 0, plane.shape[0] - 1), np.clip(x, 0, plane.shape[1] - 1)], 0)


def sample(name, folder, say=print):
    """Write the polar pictures of a scroll into `folder`. Slices without any CT are left out."""
    s = published(name)
    os.makedirs(folder, exist_ok=True)
    start = time.time()
    sheet = prediction_level(s.prediction, s.level)
    fields, unit, step = lasagna_arrays(s)
    ct = ct_levels(s)[s.level + 2]
    assert step == FINE and ct.factor == 4 * 2**s.level, (step, ct.factor)
    say(f"{s}\nsheet {sheet.shape} {sheet.chunk}, density {fields['grad_mag'].shape} {fields['grad_mag'].chunk} unit {unit}, "
        f"ct {ct.shape} {ct.chunk} {ct.dtype}, axis z {s.axis[0, 0]:.0f} to {s.axis[-1, 0]:.0f}, {len(s.axis)} points")
    zs = np.arange(STEP // 2, s.shape[0], STEP)
    zs = zs[(zs >= s.axis[0, 0] - 64) & (zs <= s.axis[-1, 0] + 64)]  # no centre line, no rays
    thick = sheet.chunk[0]
    parts, kept = {k: [] for k in ("sheet", "density", "across", "along", "ct")}, []
    corners = np.array([[0, 0], [0, s.shape[2]], [s.shape[1], 0], [s.shape[1], s.shape[2]]])
    reach = int(max(np.hypot(*(corners - c).T).max() for c in s.centre(zs)))  # farthest corner
    reach = min(reach, int(0.75 * max(s.shape[1:]))) // 8 * 8
    widest = 0
    for layer in np.unique(zs // thick):
        rows = zs[zs // thick == layer]
        slab = {"ct": read_slices(ct, rows // FINE)}
        if not slab["ct"].any():
            continue
        slab["sheet"] = read_slices(sheet, rows)
        for k in ("grad_mag", "nx", "ny"):
            slab[k] = read_slices(fields[k], rows // FINE)
        for n, z in enumerate(rows):
            if not slab["ct"][n].any():
                continue
            c = s.centre(z)
            fine = rays(slab["sheet"][n], c, reach, 1.0) > 0
            coarse = {k: rays(slab[k][n], c / FINE, reach // FINE, 1.0) for k in ("ct", "grad_mag", "nx", "ny")}
            known = (coarse["nx"] != 0) | (coarse["ny"] != 0)
            nx, ny = (np.where(known, (coarse[k].astype(np.float32) - 128) / 127, 0) for k in ("nx", "ny"))
            sin, cos = np.sin(ANGLES)[:, None], np.cos(ANGLES)[:, None]
            parts["sheet"].append(PACK.encode(np.packbits(fine, axis=1)))
            parts["density"].append(PACK.encode(coarse["grad_mag"].astype(np.uint8)))
            parts["across"].append(PACK.encode(np.rint(127 * np.clip(nx * cos + ny * sin, -1, 1)).astype(np.int8)))
            parts["along"].append(PACK.encode(np.rint(127 * np.clip(ny * cos - nx * sin, -1, 1)).astype(np.int8)))
            parts["ct"].append(PACK.encode(coarse["ct"].astype(np.uint8)))
            widest = max(widest, int(np.flatnonzero(coarse["ct"].any(0)).max(initial=0)))
            kept.append(z)
        if layer % 10 == 0:
            say(f"  z {rows[0]} of {s.shape[0]}, {time.time() - start:.0f} s")
    np.savez(os.path.join(folder, "polar.npz"), z=np.array(kept), centre=s.centre(kept), reach=reach, unit=unit, widest=widest * FINE,
             name=name, volume=s.volume, level=s.level, um=s.um, shape=s.shape, axis=s.axis, axis_from=s.axis_from,
             **{f"{k}_{n:04d}": np.frombuffer(b, np.uint8) for k, v in parts.items() for n, b in enumerate(v)})
    size = os.path.getsize(os.path.join(folder, "polar.npz"))
    say(f"{len(kept)} slices, reach {reach}, scroll out to {widest * FINE}, {size / 1e6:.0f} MB, {time.time() - start:.0f} s")


class Polar:
    """The polar pictures of a scroll, read slice by slice."""

    def __init__(self, folder):
        self.file = np.load(os.path.join(folder, "polar.npz"))
        f = self.file
        self.z, self.centre, self.axis = f["z"], f["centre"], f["axis"]
        self.reach, self.unit, self.um, self.level = int(f["reach"]), float(f["unit"]), float(f["um"]), int(f["level"])
        self.name, self.volume, self.shape, self.axis_from = str(f["name"]), str(f["volume"]), tuple(f["shape"]), str(f["axis_from"])

    def get(self, what, n):
        raw = PACK.decode(self.file[f"{what}_{n:04d}"].tobytes())
        if what == "sheet":
            return np.unpackbits(np.frombuffer(raw, np.uint8).reshape(RAYS, -1), axis=1)[:, :self.reach].astype(bool)
        return np.frombuffer(raw, np.int8 if what in ("across", "along") else np.uint8).reshape(RAYS, -1)
