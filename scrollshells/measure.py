"""From the polar pictures of a scroll to its shell, its winding numbers and an honest account of both."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import shell, turns
from .sample import FINE, RAYS, SHEET_RAYS, Polar

EVERY = SHEET_RAYS // RAYS
_p = None


def _open(folder):
    global _p
    _p = Polar(folder) if isinstance(folder, str) else folder


def vote(n):
    """Which way the sheets of slice n go: numbers settled without the links over angle zero, compared across it."""
    s = turns.Slice(_p, n)
    pairs, crossing = s.around()
    x, _ = turns.settled(s, 0, pairs[~crossing], np.zeros((~crossing).sum()), pull=1e-6)
    a, b = pairs[crossing].T
    ok = (s.at[a] > 0.1 * _p.reach) if len(a) else np.zeros(0, bool)
    d = x[b[ok]] - x[a[ok]]
    return (float(np.median(d)), int(len(d))) if len(d) > 8 else (np.nan, len(d))


def slice_numbers(job):
    """Shell radius and winding numbers of one slice."""
    n, edge, sense, air, places = job
    s = turns.Slice(_p, n)
    if len(s.ray) < 500:
        return None
    at_sheet = shell.to_sheet(_p, n, edge, s.ray, s.at)
    x, cost, links = turns.solve(s, sense)
    weight = np.maximum(_p.get("ct", n).astype(np.float32) - air, 0) * np.abs(_p.get("across", n)) / 127.0 * FINE
    total = np.concatenate([np.zeros((RAYS, 1)), np.cumsum(weight, 1)], 1)
    cell = np.minimum((s.at / FINE).astype(int), total.shape[1] - 1)
    heavy = total[s.ray // EVERY, cell]
    out, whole, clear = s.outwards()
    one = (whole == 1) & (clear > 0.7)
    third = np.minimum((s.at[out[:, 0]] / np.maximum(np.nan_to_num(edge[s.ray[out[:, 0]] // EVERY], nan=1e9), 1) * 3).astype(int), 2)
    each = [float(np.median((heavy[out[:, 1]] - heavy[out[:, 0]])[one & (third == k)])) if (one & (third == k)).sum() > 50 else np.nan for k in range(3)]
    got = {"ray": s.ray, "r": s.at, "x": x}
    rows = np.arange(RAYS)
    reach = np.nan_to_num(at_sheet)
    line = lambda table, row, r: table[row, np.clip((r / FINE).astype(int), 0, table.shape[1] - 1)]
    here = {"n": n, "at": at_sheet, "cost": cost, "each": each, "links": links, "sheets": len(s.ray), "number": number_at(got, rows, at_sheet),
            "density": np.where(reach > 0, line(s.sum, rows, reach), np.nan), "weight": np.where(reach > 0, line(total, rows, reach), np.nan)}
    if places is not None and len(places):
        row, r = places[:, 0].astype(int), places[:, 1]
        here["places"] = np.column_stack([number_at(got, row, r), line(s.sum, row, r), line(total, row, r)])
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
    """Shell and winding numbers of a scroll. Writes measure.npz and returns what a report needs."""
    _open(folder)
    p = _p
    edge, mask, threshold = shell.outline(p)
    say(f"{p.name}: brightness {threshold}, body found on {np.isfinite(edge).mean():.1%} of the rays, "
        f"mask edge beyond it by {np.nanmedian(mask - edge):.0f} voxels (median)", flush=True)
    dark = np.zeros(256)
    for n in np.linspace(0, len(p.z) - 1, 40).astype(int):
        dark += np.bincount(p.get("ct", n).ravel(), minlength=256)
    air = float((dark[1:threshold + 1] * np.arange(1, threshold + 1)).sum() / dark[1:threshold + 1].sum())
    use = np.arange(0, len(p.z), every)
    where, table = near_slices(p, places) if places is not None and len(places) else (np.zeros(0, int), None)
    with ProcessPoolExecutor(workers, initializer=_open, initargs=(folder,)) as pool:
        votes = list(pool.map(vote, np.linspace(0, len(p.z) - 1, 48).astype(int)[2:-2]))
        turn = np.array([v[0] for v in votes])
        turn = turn[np.isfinite(turn)]
        sense = 1 if np.median(turn) > 0 else -1
        say(f"  sense {sense:+d}: {np.mean(np.sign(turn) == sense):.0%} of {len(turn)} slices, step over angle zero {np.median(turn):+.2f}", flush=True)
        jobs = [(int(n), edge[n], sense, air, table[where == n, :2] if table is not None else None) for n in use]
        got = [g for g in pool.map(slice_numbers, jobs, chunksize=2) if g]
    rows = np.array([g["n"] for g in got])
    at, number, density, weight = (np.stack([g[k] for g in got]) for k in ("at", "number", "density", "weight"))
    each = np.array([g["each"] for g in got])
    one = float(np.nanmedian(each[:, 1]))
    kept = shell.clean(at)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "measure.npz"), z=p.z[rows], centre=p.centre[rows], shell=kept.astype(np.float32), raw=at.astype(np.float32),
                        edge=edge[rows].astype(np.float32), mask=mask[rows].astype(np.float32), number=number.astype(np.float32),
                        density=density.astype(np.float32), weight=(weight / one).astype(np.float32), each=each, sense=sense, votes=turn,
                        cost=[g["cost"] for g in got], um=p.um, name=p.name, volume=p.volume, shape=p.shape, axis=p.axis)
    seen = [(g["n"], g["places"]) for g in got if "places" in g]
    check = np.concatenate([np.column_stack([table[where == n], v[:, 0], v[:, 1], v[:, 2] / one, np.full(len(v), p.z[n])]) for n, v in seen]) if seen else None
    say(f"  mass of one winding, inner middle outer third: {np.nanmedian(each, 0).round(0)}, disagreement per sheet {np.median([g['cost'] for g in got]):.4f}")
    return {"p": p, "sense": sense, "shell": kept, "raw": at, "edge": edge[rows], "mask": mask[rows], "number": number, "density": density,
            "weight": weight / one, "rows": rows, "check": check, "votes": turn}
