"""Numbers for people: what was found and how far it can be trusted."""

from __future__ import annotations

import json
import os

import numpy as np

from . import truth
from .measure import measure


def spread(v, digits=2):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {"count": len(v)} | ({k: round(float(q), digits) for k, q in zip(("p10", "median", "p90"), np.quantile(v, [0.1, 0.5, 0.9]))} if len(v) else {})


def scroll_count(z, shell, number, share=(0.15, 0.85), wide=2.5):
    """One number for a scroll: the winding on which most of its outside lies, between 15 and 85 % of its height.

    The ends are left out: there rays run through torn and tilted sheets. The numbers are first smoothed over five slices
    and seven degrees. Returns the number, and the share of the outside within five windings of it."""
    from .shell import smooth_median

    w = smooth_median(np.where(np.isfinite(shell), number, np.nan), (5, 15))
    low, high = np.quantile(z, share)
    v = w[(z >= low) & (z <= high)]
    v = v[np.isfinite(v)]
    if len(v) < 1000:
        return np.nan, 0.0
    grid = np.arange(0, 400, 0.25)
    count = np.histogram(v, np.append(grid, 400))[0]
    k = np.exp(-0.5 * (np.arange(-40, 41) * 0.25 / wide) ** 2)
    top = float(grid[np.argmax(np.convolve(count, k, "same"))])
    return top, float(np.mean(np.abs(v - top) <= 5))


def against_anchors(check, sense, kind):
    """Our three counts against numbers set by hand, by winding. check: cell, r, angle, theirs, sheet number, weighed, density, weight, z."""
    angle, theirs = check[:, 2], check[:, 3]
    if kind == "whole":  # a whole number for one turn: let it grow along the sheet as ours does
        theirs = theirs + sense * angle / (2 * np.pi)
    out = {}
    for name, column in (("sheets", 4), ("weighed", 5), ("density", 6), ("weight", 7)):
        d = check[:, column] - theirs
        d = d - 0.0
        bins = {}
        for low in range(0, 200, 10):
            k = (theirs >= low) & (theirs < low + 10)
            if k.sum() >= 30:
                bins[f"{low}+"] = spread(d[k])
        out[name] = {"all": spread(d), "by winding": bins}
    return out


def against_shell(ours, points, p):
    """Radius of our shell minus that of a published one, on the cells both have."""
    angle, r = truth.as_polar(points[np.isfinite(points).all(-1)], p)
    z = points[np.isfinite(points).all(-1)][:, 0]
    row = np.abs(z[:, None] - p.z[None]).argmin(1) if len(z) * len(p.z) < 4e8 else np.searchsorted((p.z[1:] + p.z[:-1]) / 2, z)
    cell = (angle / (2 * np.pi) * 720).astype(int) % 720
    total, count = np.zeros((len(p.z), 720)), np.zeros((len(p.z), 720))
    np.add.at(total, (row, cell), r)
    np.add.at(count, (row, cell), 1)
    theirs = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return theirs


def study(name, folder, out, every=1, draw=True):
    from .sample import Polar

    level = Polar(folder).level
    places, kind = truth.anchors(name, level)
    print(name, len(places), "places with a number set by hand,", kind)
    got = measure(folder, out, places, every)
    p, rows = got["p"], got["rows"]
    facts = {"scroll": name, "volume": p.volume, "sense": got["sense"], "sense_votes": round(float(np.mean(np.sign(got["votes"]) == got["sense"])), 3),
             "slices": len(rows), "shell_filled": round(float(np.isfinite(got["shell"]).mean()), 3),
             "sense_deviations": round(float(got["sure"]), 1), "number": spread(got["number"]), "weighed": spread(got["weighed"]), "density": spread(got["density"]), "weight": spread(got["weight"]),
             "by_height": [[int(p.z[rows[k]])] + [round(float(np.nanmedian(got[w][k:k + 24])), 1) for w in ("number", "weighed", "density", "weight", "shell")]
                           for k in range(0, len(rows), 24)]}
    c = got["counted"]
    for what in ("number", "weighed", "density"):
        facts[f"count_{what}"] = [round(v, 2) for v in scroll_count(p.z[rows][c], got["shell"][c], got[what][c])]
    if got["check"] is not None:
        facts["anchors"] = against_anchors(got["check"], got["sense"], kind)
        np.savez_compressed(os.path.join(out, "anchors.npz"), check=got["check"].astype(np.float32))
    theirs = truth.published_shell(name)
    if theirs is not None:
        t = against_shell(got["shell"], theirs, p)[rows]
        for what in ("shell", "raw", "edge", "mask"):
            d = got[what] - t
            facts[f"{what}_minus_published"] = spread(d, 1) | {"median_abs": round(float(np.nanmedian(np.abs(d))), 1), "within_15": round(float(np.nanmean(np.abs(d[np.isfinite(d)]) < 15)), 3)}
        np.savez_compressed(os.path.join(out, "published_shell.npz"), r=t.astype(np.float32))
        close = np.abs(got["shell"] - t) < 15
        facts["number_at_published_shell"] = {w: spread(got[w][close]) for w in ("number", "weighed", "density")}
    else:
        t = None
    with open(os.path.join(out, "facts.json"), "w") as f:
        json.dump(facts, f, indent=1)
    print(json.dumps({k: v for k, v in facts.items() if k != "by_height"}))
    if draw:
        from . import picture

        rows_ = [(got["shell"], picture.OURS)] if t is None else [(t, picture.THEIRS), (got["shell"], picture.OURS)][::-1]
        picture.pictures(name, p.z[rows], p.centre[rows], rows_, os.path.join(out, "pictures"))


def sense(folder, out):
    """Which way the sheet of a scroll goes, from its normals alone."""
    from concurrent.futures import ProcessPoolExecutor

    from . import measure as m
    from . import shell
    from .sample import Polar

    p = Polar(folder)
    edge, _, _ = shell.outline(p)
    with ProcessPoolExecutor(4, initializer=m._open, initargs=(folder,)) as pool:
        table, (whole, *zones) = m.around(pool, np.arange(len(p.z)), edge)
    facts = {"scroll": p.name, "slices": len(p.z), "windings_gained": np.round(whole, 3).tolist(), "zones": np.round(zones, 3).tolist(),
             "slices_same_sign": round(float(np.mean(np.sign(table[:, 0][np.isfinite(table[:, 0])]) == np.sign(whole[0]))), 3)}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "around.json"), "w") as f:
        json.dump(facts, f)
    print(json.dumps(facts))
