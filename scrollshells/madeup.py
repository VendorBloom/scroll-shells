"""Made-up scrolls with everything known: for the tests, and to see what the method can and cannot do."""

from __future__ import annotations

import numpy as np

from .sample import FINE, polar


def noise(rng, length, scale):
    """A smooth random curve around a circle, about -1 to 1."""
    k = np.arange(1, scale + 1)
    a, b = rng.normal(size=(2, scale)) / np.sqrt(scale)
    t = np.arange(length) * 2 * np.pi / length
    return (a[:, None] * np.cos(k[:, None] * t) + b[:, None] * np.sin(k[:, None] * t)).sum(0)


class MadeUp:
    """Slices of a made-up scroll, offered like `sample.Polar`.

    windings: turns of the sheet; sense +1: the sheet moves outwards as the angle grows; squeeze: how much flatter
    one side is; split: share of the inner sheets that have come apart into two leaves; missing: share of the sheets the prediction misses, in patches; low: factor on the density;
    off: how far (y, x) the centre line misses the heart; lost: outer turns broken off over a third of the circle; crumb: a loose piece outside."""

    um, level, unit, name, volume, axis_from = 9.362, 0, 0.001, "made-up", "none", "exact"

    def __init__(self, windings=40, pitch=13.0, sense=1, squeeze=0.3, missing=0.1, low=1.0, lost=0, split=0.0, crumb=True, slices=2,
                 thick=8.0, seed=0, blur=3.0, off=(0.0, 0.0)):
        rng = np.random.default_rng(seed)
        self.windings, self.sense, self.lost = windings, sense, lost
        half = int(windings * pitch * (1 + squeeze) * 1.12 + 60) // 8 * 8
        self.shape, self.reach = (32 * slices, 2 * half, 2 * half), half // 8 * 8
        self.z = 16 + 32 * np.arange(slices)
        self.centre = np.stack([half + 7.3 + 0.1 * self.z, half - 5.2 - 0.05 * self.z], -1)
        self.axis = np.column_stack([self.z, self.centre])
        self.parts, self.edge = [], []
        yy, xx = np.mgrid[0:2 * half, 0:2 * half].astype(np.float32)
        gaps = np.stack([noise(rng, 720, 14) for _ in range(windings + 3)])
        cut = np.quantile(gaps, 1 - missing) if missing else np.inf
        splits = np.stack([noise(rng, 720, 9) for _ in range(windings + 3)])
        bumps = 0.02 * noise(rng, 7200, 7)
        for n in range(slices):
            y, x = yy + 0.5 - self.centre[n, 0], xx + 0.5 - self.centre[n, 1]
            r, a = np.hypot(y, x), np.mod(np.arctan2(y, x), 2 * np.pi)
            form = 1 + squeeze * np.cos(2 * (a - 0.7 - 0.02 * n)) + bumps[(a * 7200 / (2 * np.pi)).astype(int) % 7200]
            level = r / form / pitch  # windings from the centre, going straight out
            turn = level - sense * a / (2 * np.pi)
            gy, gx = np.gradient(np.where(r < 3, 0, level))  # without the jump of the angle
            gy, gx = gy - sense * x / (2 * np.pi * np.maximum(r, 3)**2), gx + sense * y / (2 * np.pi * np.maximum(r, 3)**2)
            dense = np.hypot(gy, gx) + 1e-9
            k = np.rint(turn).astype(int)
            away = np.abs(turn - k) / dense
            far = k + sense * a / (2 * np.pi)
            last = np.full_like(r, windings)
            if lost:
                last[(a > 2.5) & (a < 4.6)] = windings - lost
            there = (far <= last) & (far > 0.8)
            paper = there & (away < thick / 2)
            leaves = np.zeros_like(there)
            if split:  # two half sheets with air between them, and a prediction and a density that take them for two
                open_ = splits[np.clip(k, 0, windings + 2), (a * 720 / (2 * np.pi)).astype(int) % 720]
                aside = np.clip((open_ - np.quantile(splits, 1 - split)) * 25, 0, 0.27 / dense) * (k < 0.4 * windings)
                leaves = there & (aside > 3)
                near = np.abs(np.abs(turn - k) / dense - aside)
                paper = np.where(leaves, there & (near < thick / 4), paper)
                away = np.where(leaves, near, away)
            hidden = gaps[np.clip(k, 0, windings + 2), (a * 720 / (2 * np.pi)).astype(int) % 720] > cut
            sheet = there & (away < np.where(leaves, 1.6, 2.3)) & ~hidden
            close = there & (dense > 1 / 7.0)  # the prediction runs sheets together where they lie close
            sheet |= close & (rng.random(sheet.shape) < 0.5)
            body = level <= last + 1.2
            ct = np.where(paper, 118, 40) + rng.normal(0, 8, r.shape)
            if crumb:
                piece = np.hypot(y - 0.93 * half, x - 0.2 * half) < 0.02 * half
                ct, body = np.where(piece, 118, ct), body | piece
            ct = np.where(body, np.clip(ct, 1, 255), 0).astype(np.float32)
            small = lambda v: v[:2 * half // FINE * FINE, :2 * half // FINE * FINE].reshape(2 * half // FINE, FINE, -1, FINE).mean((1, 3))
            flip = np.where(rng.random(small(r).shape) < 0.5, 1, -1)
            tilt = np.deg2rad(rng.normal(0, blur, flip.shape))
            uy, ux = small(gy / dense), small(gx / dense)
            size = np.maximum(np.hypot(uy, ux), 1e-6)
            uy, ux = uy / size, ux / size
            uy, ux = uy * np.cos(tilt) + ux * np.sin(tilt), ux * np.cos(tilt) - uy * np.sin(tilt)
            density = np.where(small(ct) > 0, np.clip(small(np.where(leaves, 1.7, 1) * dense) * low * 1000 * rng.normal(1, 0.1, flip.shape), 1, 255), 0)
            planes = {"sheet": sheet, "ct": small(ct), "grad_mag": density,
                      "nx": np.rint(128 + 127 * ux * flip), "ny": np.rint(128 + 127 * uy * flip)}
            self.parts.append(polar(planes, self.centre[n] + np.asarray(off), self.reach))
            t = (np.arange(720) + 0.5) * np.pi / 360
            f = 1 + squeeze * np.cos(2 * (t - 0.7 - 0.02 * n)) + bumps[(t * 7200 / (2 * np.pi)).astype(int)]
            end = np.full(720, float(windings))
            if lost:
                end[(t > 2.5) & (t < 4.6)] = windings - lost
            whole = np.floor(end - sense * t / (2 * np.pi)) + sense * t / (2 * np.pi)  # height of the outermost sheet
            self.edge.append((whole * pitch * f, whole))

    def get(self, what, n):
        raw = self.parts[n][what]
        return np.unpackbits(raw, axis=1)[:, :self.reach].astype(bool) if what == "sheet" else raw
