"""What is published for a scroll, and how to read it: surface prediction, winding density, CT, centre line.

Everything is brought to one grid, the one of the surface prediction: level 0 of the 8.64 and 9.36 micrometre
volumes, level 2 of the 2.4 micrometre ones. Points are (z, y, x) in voxels of that grid unless a name says xyz."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np
import requests
from framemaps.stores import BUCKET, IO, open_levels

CENTRE_LINES = "https://raw.githubusercontent.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici/de7642a/{}_umbilicus.json"
SPIRAL_SETS = "https://dl.ash2txt.org/datasets/spiral_datasets/"
MODEL = "surface-20260413222639-surface-m7"  # the published surface model with the widest cover
# PHerc0139 has its winding density on another volume than its m7 prediction: there the 2.4 micrometre prediction is used
OTHER_PREDICTION = {"PHerc0139": "surface-20260203205514-surface-recto-2um-ps192-L0-th0.5.zarr"}
_catalogue = None


def fetch(url, kind="json"):
    for attempt in range(6):
        try:
            reply = requests.get(url, timeout=120)
            if reply.status_code < 500:
                reply.raise_for_status()
                return reply.json() if kind == "json" else reply.content
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 5:
                raise
    raise IOError(f"cannot read {url}")


def catalogue():
    global _catalogue
    if _catalogue is None:
        _catalogue = fetch(BUCKET + "metadata.min.json")["samples"]
    return _catalogue


def _path(data):
    return data["origins"][0]["path"] if data.get("origins") else ""


@dataclass
class Scroll:
    name: str
    volume: str  # id of the volume the grid belongs to
    level: int  # the grid is this level of that volume
    um: float  # voxel of the grid in micrometres
    shape: tuple  # of the grid
    prediction: str
    lasagna: str
    ct: str
    axis_from: str
    axis: np.ndarray = field(repr=False, default=None)  # rows of (z, y, x)

    def centre(self, z):
        """Centre line at heights z: (y, x). Straight on beyond its ends."""
        z = np.asarray(z, float)
        return np.stack([np.interp(z, self.axis[:, 0], self.axis[:, k]) for k in (1, 2)], -1)


def published(name):
    """The inputs of a scroll by its name in the catalogue. Raises LookupError where one is missing."""
    volumes = catalogue()[name]["volumes"]
    volumes = volumes.items() if isinstance(volumes, dict) else [(v["id"], v) for v in volumes]
    want = OTHER_PREDICTION.get(name, MODEL)
    for vid, v in volumes:
        kinds = {}
        for d in v.get("data") or []:
            path = _path(d)
            if d["type"] == "surface-prediction-zarr" and want in path:
                kinds["prediction"] = path
            elif d["type"] == "lasagna" and "/lasagna/" in path and ("lasagna" not in kinds):
                kinds["lasagna"] = path
            elif d["type"] == "ome-zarr":
                kinds["ct"] = path
            elif d["type"] == "umbilicus":
                kinds["axis"] = path
        if not {"prediction", "lasagna", "ct"} <= set(kinds):
            continue
        level = 2 if (v.get("properties") or {}).get("pixel_size_um", 9) < 4 else 0
        um = float(v["properties"]["pixel_size_um"]) * 2**level
        prediction = prediction_level(kinds["prediction"], level)
        if "axis" in kinds:
            line, source = fetch(BUCKET + kinds["axis"]), "the project, " + kinds["axis"].rsplit("/", 1)[-1]
        else:
            line, source = fetch(CENTRE_LINES.format(name)), "herculaneum-umbilici (Alexey Drobkov, MIT)"
        points = np.array([[p["z"], p["y"], p["x"]] for p in line["control_points"]], float)
        slices = (line.get("metadata") or {}).get("volume_slices")
        scale = round(slices / prediction.shape[0]) if slices else (2**level if points[:, 0].max() > prediction.shape[0] else 1)
        points = points[np.argsort(points[:, 0], kind="stable")] / scale
        z, where = np.unique(points[:, 0], return_inverse=True)  # several points at one height: their mean
        points = np.stack([z] + [np.bincount(where, points[:, k]) / np.bincount(where) for k in (1, 2)], -1)
        return Scroll(name, vid, level, um, tuple(prediction.shape), kinds["prediction"], kinds["lasagna"], kinds["ct"], source, points)
    raise LookupError(f"{name}: no volume with a surface prediction, a winding density and plain CT")


def prediction_level(path, level):
    """The array of a surface prediction that lies on the grid."""
    levels = open_levels(BUCKET + path)
    return levels[level if "-L0-" in path and level else 0]


def lasagna_arrays(scroll):
    """The density and normal arrays, with the density of one count in windings per grid voxel and the grid step."""
    text = fetch(f"{BUCKET}?list-type=2&delimiter=/&prefix={scroll.lasagna}", "text").decode()
    manifest = [k for k in re.findall(r"<Key>([^<]+)</Key>", text) if k.endswith(".lasagna.json")][0]
    facts = fetch(BUCKET + manifest)
    out = {}
    from framemaps.stores import Level, Web

    for group in facts["groups"].values():
        for name in group["channels"]:
            if name in ("grad_mag", "nx", "ny"):
                store, level = group["zarr"].rsplit("/", 1)
                out[name] = Level(Web(BUCKET + scroll.lasagna + store), level, 2.0 ** group["scaledown"])
                step = 2 ** group["scaledown"] // 2**scroll.level
    unit = facts["grad_mag_factor"] / facts["grad_mag_encode_scale"] * 2**scroll.level
    return out, unit, step


def ct_levels(scroll):
    """CT pyramid of the volume; index with scroll.level + n for the grid made 2**n times coarser."""
    return open_levels(BUCKET + scroll.ct)


def read_slices(level, zs, wanted=None):
    """Whole slices of an array, by reading only the chunks they need. `wanted`: a coarser picture of the slice that is
    zero where nothing is of interest; chunks that lie there altogether are left out."""
    zs = np.asarray(zs, int)
    _, ny, nx = level.shape
    cz, cy, cx = level.chunk
    out = np.zeros((len(zs), ny, nx), np.uint8)
    good = (zs >= 0) & (zs < level.shape[0])
    grid = [(j, i) for j in range(-(-ny // cy)) for i in range(-(-nx // cx))]
    if wanted is not None:
        sy, sx = wanted.shape[0] / ny, wanted.shape[1] / nx
        grid = [(j, i) for j, i in grid if wanted[int(j * cy * sy):int((j + 1) * cy * sy) + 1, int(i * cx * sx):int((i + 1) * cx * sx) + 1].any()]
    jobs = [(int(k), j, i) for k in np.unique(zs[good] // cz) for j, i in grid]

    def one(index):
        data = level._chunk(index)
        if data is None:
            return
        k, j, i = index
        rows = np.flatnonzero(good & (zs // cz == k))
        y, x = out.shape[1] - j * cy, out.shape[2] - i * cx
        part = data[zs[rows] - k * cz, :min(y, cy), :min(x, cx)]
        out[rows, j * cy:j * cy + part.shape[1], i * cx:i * cx + part.shape[2]] = part

    for _ in IO.map(one, jobs):
        pass
    return out
