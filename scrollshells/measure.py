"""From the polar pictures of a scroll to its shell, its winding numbers and an honest account of both."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

from . import shell, turns
from .sample import FINE, RAYS, SHEET_RAYS, Polar

EVERY = SHEET_RAYS // RAYS
_p = None


def _open(folder):
    global _p
    _p = Polar(folder) if isinstance(folder, str) else folder


def vote(job):
    """Which way the sheets of a slice go: how many sheets fit better going around outwards (+1) than inwards (-1)."""
    s = turns.Slice(_p, *job)
    if len(s.ray) < 500:
        return np.nan
    return (turns.solve(s, -1)[1] - turns.solve(s, 1)[1]) / 2


def heart(n):
    return turns.heart(_p, n)


def swirl(job):
    return turns.once_around(_p, *job)


def around(pool, rows, edge, zones=((0.2, 0.45), (0.45, 0.7), (0.7, 0.92))):
    """Windings gained on one way around: for each slice the middle value, and for three zones from inside to outside
    mean and standard error over the slices (ten neighbouring slices count as one)."""
    got = list(pool.map(swirl, [(int(n), edge[n]) for n in rows], chunksize=4))
    table = np.array([[np.median(g[k, 1]) if (k := (g[:, 0] >= a) & (g[:, 0] < b)).sum() > 9 else np.nan
                       for a, b in ((0.2, 0.92), *zones)] for g in got])
    block = np.arange(len(table)) // 10
    out = []
    for column in table.T:
        v = np.array([np.nanmean(column[block == b]) for b in np.unique(block) if np.isfinite(column[block == b]).any()])
        out.append((float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))) if len(v) > 2 else (np.nan, np.nan))
    return table, out


def slice_numbers(job):
    """Shell radius and winding numbers of one slice."""
    n, edge, sense, air, mass, places, middle, count = job
    s = turns.Slice(_p, n, middle)
    if len(s.ray) < 500:
        return None
    at_sheet = shell.to_sheet(edge, s.ray, s.at, shell.lengths(len(s.ray), s.pairs[0]))
    if not count:  # the shell only
        none = np.full(RAYS, np.nan)
        return {"n": n, "at": at_sheet, "cost": np.nan, "each": [np.nan] * 3, "sheets": len(s.ray)} | dict.fromkeys(("number", "weighed", "density", "weight"), none)
    ct = _p.get("ct", n).astype(np.float32)
    weight = np.where(ct > 0, ct - air, 0) * s.way * FINE
    total = np.concatenate([np.zeros((RAYS, 1)), np.cumsum(weight, 1)], 1)
    cell = np.clip(s.at / FINE, 0, total.shape[1] - 1.001)
    low, row = cell.astype(int), s.ray // EVERY
    heavy = total[row, low] + (cell - low) * (total[row, low + 1] - total[row, low])
    out, (whole, clear) = s.next, s.outwards()
    one = (whole == 1) & (clear > 0.7)
    third = np.minimum((s.at[out[:, 0]] / np.maximum(np.nan_to_num(edge[s.ray[out[:, 0]] // EVERY], nan=1e9), 1) * 3).astype(int), 2)
    each = [float(np.median((heavy[out[:, 1]] - heavy[out[:, 0]])[one & (third == k)])) if (one & (third == k)).sum() > 50 else np.nan for k in range(3)]
    mass = float(np.median((heavy[out[:, 1]] - heavy[out[:, 0]])[one])) if mass is None else mass
    x, cost = turns.solve(s, sense, heavy / mass)
    begin = 0.5 - float(np.median(total[s.towards, s.near])) / mass  # half of a sheet lies inside its own middle
    by_weight = turns.solve(s, sense, heavy / mass + begin, by_weight=True)[0]
    got, other = {"ray": s.ray, "r": s.at, "x": x}, {"ray": s.ray, "r": s.at, "x": by_weight}
    rows = np.arange(RAYS)
    reach = np.nan_to_num(at_sheet)
    line = lambda table, row, r: table[row, np.clip((r / FINE).astype(int), 0, table.shape[1] - 1)]
    here = {"n": n, "at": at_sheet, "cost": cost, "each": each, "sheets": len(s.ray), "number": number_at(got, rows, at_sheet), "weighed": number_at(other, rows, at_sheet),
            "density": np.where(reach > 0, line(s.sum, rows, reach), np.nan), "weight": np.where(reach > 0, line(total, rows, reach) / mass + begin, np.nan)}
    if places is not None and len(places):
        row, r = places[:, 0].astype(int), places[:, 1]
        here["places"] = np.column_stack([number_at(got, row, r), number_at(other, row, r), line(s.sum, row, r), line(total, row, r) / mass + begin])
    return here


def number_at(got, row, radius, reach=8.0):
    """Winding number of the sheet nearest to a place (cell `row` of 720, radius), or nan where none is within reach."""
    key = got["ray"].astype(np.int64) // EVERY * 100000 + got["r"]
    order = np.argsort(key)
    want = np.asarray(row) * 100000 + np.nan_to_num(radius, nan=-9e4)
    pos = np.searchsorted(key[order], want)
    best, dist = np.zeros(len(want), int), np.full(len(want), np.inf)
    for k in (pos - 2, pos - 1, pos, pos + 1):
        k = np.clip(k, 0, len(key) - 1)
        d = np.abs(key[order][k] - want)
        best, dist = np.where(d < dist, k, best), np.minimum(d, dist)
    return np.where(dist < reach, got["x"][order][best], np.nan)


def near_slices(p, points):
    """For places (z, y, x, number): the slice next to each, its ray and radius. Those farther than half a step are left out."""
    from .truth import as_polar

    angle, r = as_polar(points[:, :3], p)
    n = np.abs(points[:, 0][:, None] - p.z[None]).argmin(1)
    ok = np.abs(points[:, 0] - p.z[n]) <= 16
    return n[ok], np.column_stack([(angle[ok] / (2 * np.pi) * RAYS).astype(int) % RAYS, r[ok], angle[ok], points[ok, 3]])


def measure(folder, out, places=None, every=1, workers=4, say=print):
    """The shell of a scroll on all slices, the winding numbers on every n-th. Writes measure.npz and returns what a report needs."""
    _open(folder)
    p = _p
    edge, mask, threshold = shell.outline(p)
    say(f"{p.name}: brightness {threshold}, body found on {np.isfinite(edge).mean():.1%} of the rays, "
        f"mask edge beyond it by {np.nanmedian(mask - edge):.0f} voxels (median)", flush=True)
    dark = np.zeros((2, 256))  # brightness of air: its commonest value between the body and the edge of the mask
    for n in np.linspace(0, len(p.z) - 1, 60).astype(int):
        ct = p.get("ct", n)
        r, rim = (np.arange(ct.shape[1])[None] + 0.5) * FINE, np.nan_to_num(edge[n], nan=1e9)[:, None]
        for k, there in enumerate(((r > rim + 10) & (r < mask[n][:, None] - 6), r < rim - 40)):
            dark[k] += np.bincount(ct[there], minlength=256)
    dark[:, 0] = 0
    air, within = (float(np.argmax(np.convolve(d[:threshold + 1], np.ones(5) / 5, "same"))) for d in dark)
    if dark[0].sum() < 5000:
        air = within
    say(f"  brightness of air outside {air:.0f}, commonest dark value inside {within:.0f}")
    where, table = near_slices(p, places) if places is not None and len(places) else (np.zeros(0, int), None)
    with ProcessPoolExecutor(workers, initializer=_open, initargs=(folder,)) as pool:
        some = np.linspace(0, len(p.z) - 1, 48).astype(int)[2:-2]
        middle = np.array(list(pool.map(heart, range(len(p.z)), chunksize=8)))
        middle = np.stack([ndimage.median_filter(middle[:, k], 9, mode="nearest") for k in (0, 1)], -1)
        say(f"  heart of the scroll beside the centre line by {np.median(np.hypot(*middle.T)):.0f} voxels (median), {np.quantile(np.hypot(*middle.T), 0.9):.0f} (90 %)")
        votes = np.array(list(pool.map(vote, [(n, middle[n]) for n in some])))
        votes = votes[np.isfinite(votes)]
        sense = 1 if votes.sum() > 0 else -1
        sure = abs(votes.sum()) / max(np.sqrt((votes**2).sum()), 1e-9)
        say(f"  air {air:.0f}, sense {sense:+d}: {np.mean(np.sign(votes) == sense):.0%} of {len(votes)} slices, {votes.mean():+.1f} sheets a slice, {sure:.1f} deviations", flush=True)
        each = np.array([g["each"] for g in pool.map(slice_numbers, [(int(n), edge[n], sense, air, None, None, middle[n], True) for n in some[::2]]) if g])
        mass = float(np.nanmedian(each[:, 1]))
        jobs = [(int(n), edge[n], sense, air, mass, table[where == n, :2] if table is not None and n % every == 0 else None, middle[n], n % every == 0) for n in range(len(p.z))]
        got = [g for g in pool.map(slice_numbers, jobs, chunksize=2) if g]
    rows = np.array([g["n"] for g in got])
    at, number, weighed, density, weight = (np.stack([g[k] for g in got]) for k in ("at", "number", "weighed", "density", "weight"))
    each = np.array([g["each"] for g in got])
    kept = shell.clean(at)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "measure.npz"), heart=middle[rows], z=p.z[rows], centre=p.centre[rows], shell=kept.astype(np.float32), raw=at.astype(np.float32),
                        edge=edge[rows].astype(np.float32), mask=mask[rows].astype(np.float32), number=number.astype(np.float32),
                        weighed=weighed.astype(np.float32), density=density.astype(np.float32), weight=weight.astype(np.float32), each=each, mass=mass, sense=sense, votes=votes,
                        cost=[g["cost"] for g in got], um=p.um, name=p.name, volume=p.volume, shape=p.shape, axis=p.axis)
    seen = [(g["n"], g["places"]) for g in got if "places" in g]
    check = np.concatenate([np.column_stack([table[where == n], v, np.full(len(v), p.z[n])]) for n, v in seen]) if seen else None
    say(f"  mass of one winding, inner middle outer third: {np.nanmedian(each, 0).round(0)}, disagreement per sheet {np.nanmedian([g['cost'] / g['sheets'] for g in got]):.4f}")
    return {"p": p, "sense": sense, "shell": kept, "raw": at, "edge": edge[rows], "mask": mask[rows], "number": number, "weighed": weighed,
            "density": density, "weight": weight, "rows": rows, "check": check, "votes": votes, "sure": sure, "counted": rows % every == 0}
