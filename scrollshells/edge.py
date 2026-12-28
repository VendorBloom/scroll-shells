"""Does a shell lie on the outside of the papyrus? Asked of the CT itself. The rule is in PLAN.md, written before the first run.

From places spread evenly over the shell the CT is read along straight lines, outwards from the centre line within the
slice, one value per voxel. Other shells are judged on the very same lines."""

from __future__ import annotations

import numpy as np

from .inputs import IO

INSIDE, OUTSIDE = 160, 400  # how far along the line the CT is read, from the place on our shell
WINDING = 15  # voxels
THICK = 5  # a sheet is more than this many voxels of papyrus in a row; dust and the thin traces on the case are not


def places(points, count, seed):
    """Rows and columns of `count` places spread evenly over a surface (rows, columns, zyx): equal steps of its area."""
    good = np.isfinite(points).all(-1)
    wide, tall = np.full(good.shape, np.nan), np.full(good.shape, np.nan)
    wide[:, :-1] = np.linalg.norm(np.diff(points, axis=1), axis=-1)
    tall[:-1] = np.linalg.norm(np.diff(points, axis=0), axis=-1)
    wide, tall = (np.where(np.isfinite(v), v, np.nanmedian(v)) for v in (wide, tall))
    row, col = np.nonzero(good)
    area = np.cumsum(wide[row, col] * tall[row, col])
    at = (np.arange(count) + np.random.default_rng(seed).random()) * area[-1] / count
    pick = np.unique(np.searchsorted(area, at))
    return row[pick], col[pick]


def lines(level, scale, start, way):
    """CT along lines: start (n, zyx) and unit way (n, yx) in voxels of the shell's frame; `scale` of those are one of the array."""
    step = np.arange(-INSIDE, OUTSIDE + 1)
    p = np.repeat(start[:, None], len(step), 1)
    p[..., 1:] += step[None, :, None] * way[:, None]
    p = np.floor(p / scale + 0.5).astype(int)
    edge = np.asarray(level.chunk)

    def one(q):
        out = np.zeros(len(q), np.uint8)
        block = q // edge
        change = np.flatnonzero(np.any(np.diff(block, axis=0) != 0, axis=1)) + 1
        for part in np.split(np.arange(len(q)), change):
            low, high = q[part].min(0), q[part].max(0) + 1
            box = level.read(low, high)
            k = q[part] - low
            out[part] = box[k[:, 0], k[:, 1], k[:, 2]]
        return out

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(24) as pool:
        return step, np.stack(list(pool.map(one, p)))


def brightness(step, ct):
    """Air: the commonest value in the last 30 voxels before the edge of the mask. Papyrus: the middle value of the bright
    class in the stretch 10 to 60 voxels inside our shell, bright being above the best cut of that stretch (Otsu)."""
    full = ct > 0
    last = np.where(full.any(1), ct.shape[1] - 1 - np.argmax(full[:, ::-1], 1), -1)
    away = last[:, None] - np.arange(ct.shape[1])[None]
    rim = ct[(away >= 5) & (away <= 30) & (last[:, None] < ct.shape[1] - 1) & full]
    air = int(np.argmax(np.convolve(np.bincount(rim, minlength=256), np.ones(3), "same")))
    v = ct[:, (step >= -60) & (step <= -10)]
    share = np.bincount(v[v > 0], minlength=256) / max((v > 0).sum(), 1)
    low, mean = np.cumsum(share), np.cumsum(share * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = int(np.nanargmax((mean[-1] * low - mean) ** 2 / (low * (1 - low))))
    return air, float(np.median(v[v > cut])), last


def judge(step, ct, others=None, share=0.5):
    """The numbers of the rule. `others`: name -> offset of another shell on each line, in voxels outwards from ours."""
    air, paper, last = brightness(step, ct)
    solid = ct > air + share * (paper - air)
    run = np.lib.stride_tricks.sliding_window_view(solid, THICK + 1, axis=1).all(-1)  # starts of long enough stretches
    end = np.where(run.any(1), step[np.clip(run.shape[1] - 1 - np.argmax(run[:, ::-1], 1) + THICK, 0, len(step) - 1)] + 0.5, np.nan)
    total = np.concatenate([np.zeros((len(ct), 1)), np.cumsum(solid, 1)], 1)
    rim = np.where(last >= 0, step[np.clip(last, 0, None)], np.nan)  # last voxel inside the mask
    out = {"places": len(ct), "air": air, "papyrus": paper, "no_papyrus_on_line": int(np.isnan(end).sum()), "shells": {}}
    far = {}
    for name, off in {"ours": np.zeros(len(ct)), "mask": rim - 4.0, **(others or {})}.items():
        ok = np.isfinite(off) & np.isfinite(end)
        k = np.clip(np.rint(np.where(ok, off, 0)).astype(int) + INSIDE, WINDING, len(step) - WINDING - 1)
        row = np.arange(len(ct))
        inside, outside = (total[row, k] - total[row, k - WINDING]) / WINDING, (total[row, k + 1 + WINDING] - total[row, k + 1]) / WINDING
        e = end - off
        far[name] = np.where(ok, e, np.nan)
        q = lambda v: np.round(np.quantile(v[ok], [0.1, 0.5, 0.9]), 2).tolist()  # noqa: E731
        out["shells"][name] = {"places": int(ok.sum()), "papyrus_inside": q(inside), "papyrus_outside": q(outside), "to_outermost_papyrus": q(e),
                               "middle_distance": round(float(np.median(np.abs(e[ok]))), 1), "within_one_winding": round(float(np.mean(np.abs(e[ok]) <= WINDING)), 3)}
        if name != "ours":
            d = np.abs(far[name]) - np.abs(end)
            d = d[ok]
            out["shells"][name] |= {"better_than_ours": round(float(np.mean(d < -2)), 3), "as_good": round(float(np.mean(np.abs(d) <= 2)), 3)}
    mine = out["shells"]["ours"]
    out["pass"] = bool(mine["middle_distance"] <= 10 and mine["within_one_winding"] >= 0.8)
    return out, end
