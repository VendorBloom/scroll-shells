"""Read a scroll once along rays from its centre line and keep that: a polar picture every 32 slices.

    sheet    surface prediction, 0 or 1, one value per voxel along the ray (packed to bits)
    density  windings per voxel after the project's lasagna model, one value per 4 voxels, stored as published
    across   how squarely the ray meets the sheets: the part of the sheet normal along the ray, times 127
    along    the part of the sheet normal around the axis, times 127
    ct       CT, mean over 4 x 4 x 4 voxels

Rays leave the centre line within the slice, every half degree: ray j at (j + 0.5) / 2 degrees, counted from x to y.
For the surface prediction they lie twice as dense: ray j at (j + 0.5) / 4 degrees."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from numcodecs import Blosc

from .inputs import ct_levels, lasagna_arrays, prediction_level, published, read_slices

RAYS, SHEET_RAYS, STEP, FINE = 720, 1440, 32, 4


def angles(count):
    return (np.arange(count) + 0.5) * 2 * np.pi / count


PACK = Blosc(cname="zstd", clevel=4, shuffle=Blosc.SHUFFLE)


def rays(plane, centre, radius, count=RAYS):
    """Values of a slice along all rays, nearest voxel. `centre` and `radius` in voxels of the slice."""
    r, a = np.arange(radius) + 0.5, angles(count)
    y = np.floor(centre[0] + r[None] * np.sin(a)[:, None]).astype(int)
    x = np.floor(centre[1] + r[None] * np.cos(a)[:, None]).astype(int)
    inside = (y >= 0) & (x >= 0) & (y < plane.shape[0]) & (x < plane.shape[1])
    return np.where(inside, plane[np.clip(y, 0, plane.shape[0] - 1), np.clip(x, 0, plane.shape[1] - 1)], 0)


def polar(planes, centre, reach):
    """The polar pictures of one slice. `planes`: sheet on the grid; ct, grad_mag, nx, ny on every fourth voxel."""
    fine = rays(planes["sheet"], centre, reach, SHEET_RAYS) > 0
    coarse = {k: rays(planes[k], np.asarray(centre) / FINE, reach // FINE) for k in ("ct", "grad_mag", "nx", "ny")}
    known = (coarse["nx"] != 0) | (coarse["ny"] != 0)
    nx, ny = (np.where(known, (coarse[k].astype(np.float32) - 128) / 127, 0) for k in ("nx", "ny"))
    sin, cos = np.sin(angles(RAYS))[:, None], np.cos(angles(RAYS))[:, None]
    return {"sheet": np.packbits(fine, axis=1), "density": coarse["grad_mag"].astype(np.uint8),
            "across": np.rint(127 * np.clip(nx * cos + ny * sin, -1, 1)).astype(np.int8),
            "along": np.rint(127 * np.clip(ny * cos - nx * sin, -1, 1)).astype(np.int8), "ct": coarse["ct"].astype(np.uint8)}


_open = {}


def _stores(name):
    """The arrays of a scroll, opened once in every process."""
    if name not in _open:
        s = published(name)
        fields, unit, step = lasagna_arrays(s)
        _open[name] = s, prediction_level(s.prediction, s.level), fields, unit, step, ct_levels(s)[s.level + 2]
    return _open[name]


def _rows(job):
    """Polar pictures of some slices that share the chunks they need."""
    name, rows, reach = job
    s, sheet, fields, *_, ct = _stores(name)
    slab = {"ct": read_slices(ct, rows // FINE)}
    if not slab["ct"].any():
        return []
    wanted = slab["ct"].any(0)
    slab["sheet"] = read_slices(sheet, rows, wanted)
    for k in ("grad_mag", "nx", "ny"):
        slab[k] = read_slices(fields[k], rows // FINE, wanted)
    out = []
    for n, z in enumerate(rows):
        if slab["ct"][n].any():
            got = polar({k: v[n] for k, v in slab.items()}, s.centre(z), reach)
            out.append((int(z), {k: PACK.encode(v) for k, v in got.items()}, int(np.flatnonzero(got["ct"].any(0)).max(initial=0))))
    return out


def sample(name, folder, workers=4, say=print):
    """Write the polar pictures of a scroll into `folder`. Slices without any CT are left out."""
    s, sheet, fields, unit, step, ct = _stores(name)
    os.makedirs(folder, exist_ok=True)
    start = time.time()
    if step != FINE or ct.factor != 4 * 2**s.level:
        raise ValueError(f"density every {step} voxels, CT every {ct.factor}: not the expected grids")
    say(f"{s}\nsheet {sheet.shape} {sheet.chunk}, density {fields['grad_mag'].shape} {fields['grad_mag'].chunk} unit {unit}, "
        f"ct {ct.shape} {ct.chunk} {ct.dtype}, centre line z {s.axis[0, 0]:.0f} to {s.axis[-1, 0]:.0f}, {len(s.axis)} points")
    zs = np.arange(STEP // 2, s.shape[0], STEP)
    zs = zs[(zs >= s.axis[0, 0] - 64) & (zs <= s.axis[-1, 0] + 64)]  # no centre line, no rays
    corners = np.array([[0, 0], [0, s.shape[2]], [s.shape[1], 0], [s.shape[1], s.shape[2]]])
    reach = int(max(np.hypot(*(corners - c).T).max() for c in s.centre(zs)))  # farthest corner
    reach = min(reach, int(0.75 * max(s.shape[1:]))) // 8 * 8
    layer = zs // sheet.chunk[0]
    jobs = [(name, zs[layer == k], reach) for k in np.unique(layer)]
    parts, kept, widest = {}, [], 0
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for done, got in enumerate(pool.map(_rows, jobs)):
            for z, packed, far in got:
                parts.update({f"{k}_{len(kept):04d}": np.frombuffer(v, np.uint8) for k, v in packed.items()})
                kept.append(z)
                widest = max(widest, far)
            if done % 20 == 0:
                say(f"  {done + 1} of {len(jobs)} layers, {time.time() - start:.0f} s", flush=True)
    path = os.path.join(folder, "polar.npz")
    np.savez(path, z=np.array(kept), centre=s.centre(kept), reach=reach, unit=unit, widest=widest * FINE, name=name, volume=s.volume,
             level=s.level, um=s.um, shape=s.shape, axis=s.axis, axis_from=s.axis_from, **parts)
    say(f"{len(kept)} slices, reach {reach}, scroll out to {widest * FINE}, {os.path.getsize(path) / 1e6:.0f} MB, {time.time() - start:.0f} s")


class Polar:
    """The polar pictures of a scroll, read slice by slice."""

    # the made-up scrolls of the tests offer the same names

    def __init__(self, folder):
        self.file = np.load(os.path.join(folder, "polar.npz"))
        f = self.file
        self.z, self.centre, self.axis = f["z"], f["centre"], f["axis"]
        self.reach, self.unit, self.um, self.level = int(f["reach"]), float(f["unit"]), float(f["um"]), int(f["level"])
        self.name, self.volume, self.shape, self.axis_from = str(f["name"]), str(f["volume"]), tuple(f["shape"]), str(f["axis_from"])

    def get(self, what, n):
        raw = PACK.decode(self.file[f"{what}_{n:04d}"].tobytes())
        if what == "sheet":
            return np.unpackbits(np.frombuffer(raw, np.uint8).reshape(SHEET_RAYS, -1), axis=1)[:, :self.reach].astype(bool)
        return np.frombuffer(raw, np.int8 if what in ("across", "along") else np.uint8).reshape(RAYS, -1)
