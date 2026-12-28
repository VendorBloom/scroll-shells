"""Make the files of a scroll from its measurement, in the frame it was measured in and in the volume of 23 December 2026,
and judge each by the CT it is meant for (rule in PLAN.md). Files are written only for shells that pass."""

from __future__ import annotations

import io
import json
import os

import numpy as np
from framemaps.catalogue import volumes
from framemaps.stores import open_levels
from framemaps.surfaces import load_map

from . import edge, surface, truth
from .inputs import catalogue, fetch, published
from .sample import RAYS

RESULTS = "https://raw.githubusercontent.com/VendorBloom/scroll-shells/results/"
MAPS = "https://raw.githubusercontent.com/VendorBloom/scroll-frame-maps/09c911f/maps/"
NEW = {"PHerc0125": "20261223220532", "PHerc0139": "20261223220525", "PHerc0191": "20261223220531", "PHerc0211": "20261223201402",
       "PHerc0257": "20261223202814", "PHerc0268": "20261223214137", "PHerc0358": "20261223203033", "PHerc0813": "20261223203449",
       "PHerc1203": "20261223201356", "PHerc1218": "20261223210333", "PHerc1447": "20261223155235"}
PLACES, SEED = 3000, 2
# from the catalogue (z_direction_is_top_to_bottom and left_handed_coordinates, by the project's rule), PHerc0332 from its data set
SENSE = {"PHerc0139": "ACW", "PHerc0191": "CW", "PHerc0211": "ACW", "PHerc0257": "CW", "PHerc0268": "CW", "PHerc0332": "ACW", "PHerc0358": "ACW",
         "PHerc0800": "CW", "PHerc0813": "CW", "PHerc0826": "ACW", "PHerc1218": "CW", "PHerc1447": "ACW", "PHerc1545": "ACW", "PHercMANB": "CW",
         "PHercParis4": "CW"}


def centre_of(axis):
    return lambda z: np.stack([np.interp(z, axis[:, 0], axis[:, k]) for k in (1, 2)], -1)


def judged(address, scale, points, axis, others=None, level=0):
    """The rule on a surface. `others(row, column) -> name: offset`."""
    centre = centre_of(axis)
    row, col = edge.places(points, PLACES, SEED)
    start = points[row, col]
    way = start[:, 1:] - centre(start[:, 0])
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    step, ct = edge.lines(open_levels(address)[level], scale, start, way)
    return edge.judge(step, ct, others(row, col, start) if others else None)


def frame(folder, points, axis, volume, um, shape, name, source, verdict):
    """One folder a fit can start from: outer_shell, umbilicus.json, spiral-inputs.json, check.json."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "check.json"), "w") as f:
        json.dump(verdict, f, indent=1)
    if not verdict["pass"]:
        return
    surface.write(os.path.join(folder, "outer_shell"), points, {
        "uuid": f"{name}-{volume}-outer-shell", "source": "scroll-shells: outermost papyrus sheet around the centre line", "volume": volume,
        "voxel_size_um": um, "rows": "z", "columns": "angle about the centre line, x to y", "theta_step_deg": 360 / RAYS})
    with open(os.path.join(folder, "umbilicus.json"), "w") as f:
        json.dump({"control_points": [{"x": round(float(x), 2), "y": round(float(y), 2), "z": round(float(z), 2)} for z, y, x in axis],
                   "metadata": {"source": source, "volume": volume, "voxelsize_um": um, "volume_slices": int(shape[0]),
                                "volume_height": int(shape[1]), "volume_width": int(shape[2])}}, f)
    scroll = {"name": name, "voxel_size_um": um, "base_shape_zyx": [int(v) for v in shape]}
    if name in SENSE:
        scroll["spiral_outward_sense"] = SENSE[name]
    with open(os.path.join(folder, "spiral-inputs.json"), "w") as f:
        json.dump({"schema_version": 1, "volume_uuid": volume, "scroll": scroll, "umbilicus": {"path": "umbilicus.json"}}, f, indent=1)


def build(run, name, out):
    m = np.load(io.BytesIO(fetch(f"{RESULTS}{run}/{name}/measure.npz", "bytes")))
    s = published(name)
    points, _ = surface.grid(m["z"].astype(float), m["centre"], m["shell"].astype(float))
    have = volumes(catalogue()[name])
    theirs = truth.published_shell(name)
    table = None
    if theirs is not None:  # radius of the project's shell on our rows and columns, straight between its measured heights
        good = theirs[np.isfinite(theirs).all(-1)]
        class P: axis = s.axis  # noqa: E701
        angle, r = truth.as_polar(good, P)
        rows = points[:, :, 0][:, 0] if np.isfinite(points[:, 0, 0]).all() else np.nanmax(points[..., 0], 1)
        height = np.arange(np.nanmin(rows), np.nanmax(rows) + 1, 20.0)
        n, c = np.rint((good[:, 0] - height[0]) / 20).astype(int), (angle / (2 * np.pi) * 360).astype(int) % 360
        ok = (n >= 0) & (n < len(height))
        total, count = np.zeros((len(height), 360)), np.zeros((len(height), 360))
        np.add.at(total, (n[ok], c[ok]), r[ok])
        np.add.at(count, (n[ok], c[ok]), 1)
        table = np.where(count > 0, total / np.maximum(count, 1), np.nan)

        def others(row, col, start):
            ours = np.hypot(*(start[:, 1:] - centre_of(s.axis)(start[:, 0])).T)
            at = np.clip((start[:, 0] - height[0]) / 20, 0, len(height) - 1.001)
            k = at.astype(int)
            side = (col + 0.5) / 2 - 0.5
            a, t = np.floor(side).astype(int) % 360, side - np.floor(side)
            read = lambda n: table[n, a] * (1 - t) + table[n, (a + 1) % 360] * t  # noqa: E731
            return {"published": read(k) + (at - k) * (read(k + 1) - read(k)) - ours}
    say = {"scroll": name, "covered": round(float(np.isfinite(points).all(-1).mean()), 3), "frames": {}}
    old = have[s.volume]
    scale = 1.0
    verdict, _ = judged(old["small_url"], scale, points, s.axis, others if table is not None else None, s.level)
    if table is not None:  # the project's shell over the whole of its own surface as well
        whole, _ = judged(old["small_url"], scale, theirs, s.axis, None, s.level)
        verdict["published_on_its_own_places"] = {k: whole["shells"]["ours"][k] for k in ("places", "papyrus_inside", "papyrus_outside", "to_outermost_papyrus", "middle_distance", "within_one_winding")}
    frame(os.path.join(out, name, s.volume), points, s.axis, s.volume, s.um, s.shape, name, s.axis_from, verdict)
    say["frames"][s.volume] = verdict
    if name in NEW:
        with open("fine_map.json", "wb") as f:
            f.write(fetch(f"{MAPS}{name}/{s.volume}-{NEW[name]}/fine_map.json", "bytes"))
        through = load_map("fine_map.json")
        k = 2.0**s.level  # the map takes level 0 voxels: the middle of a grid voxel there
        there = surface.carry(points * k + (k - 1) / 2, through)
        axis = surface.carry(s.axis * k + (k - 1) / 2, through)
        new = have[NEW[name]]
        shape = open_levels(new["small_url"])[0].shape
        verdict, _ = judged(new["small_url"], 1.0, there, axis)
        frame(os.path.join(out, name, NEW[name]), there, axis, NEW[name], new["um"], shape, name, s.axis_from + ", carried with scroll-frame-maps", verdict)
        say["frames"][NEW[name]] = verdict
    print(json.dumps(say))
    return say
