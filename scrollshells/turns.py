"""Give every sheet that a slice shows its winding number.

Along each ray the published surface prediction shows the sheets as short runs. Two kinds of links hold between runs:

* same sheet: runs of neighbouring rays that continue each other, in the direction of the published sheet normals.
  Their winding number is the same, but it moves by one where the sheet has gone once around.
* next sheet: neighbouring runs of one ray. Their numbers differ by the windings the published density counts between.

Both kinds are sometimes wrong: sheets are missed or run together. So the numbers are not added up along one path.
They are chosen for all runs of a slice at once, such that the sum of all disagreements is as small as possible (least
absolute deviations): a wrong link is outvoted by the many right ones around it. A place where sheets cannot be told
apart is counted right as soon as the same sheets are seen apart elsewhere on their way around."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .sample import FINE, RAYS, SHEET_RAYS

TURN = 2 * np.pi


def runs(p, n, least=2):
    """The sheets along all rays of slice n: ray, middle and thickness (across the sheet), sorted by ray and radius."""
    bits = p.get("sheet", n)
    edge = np.diff(np.pad(bits, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    ray, first = np.nonzero(edge == 1)
    last = np.nonzero(edge == -1)[1]
    at = (first + last) / 2
    ct = p.get("ct", n)[ray // (SHEET_RAYS // RAYS), np.minimum(at / FINE, p.reach // FINE - 1).astype(int)]
    good = (last - first >= least) & (ct > 0)  # predictions outside the scroll's mask are not sheets
    return ray[good], at[good], (last - first)[good]


def heart(p, n, reach=200.0, rounds=12, soft=150.0):
    """The point the innermost sheets of slice n turn around, as (y, x) from the given centre line: where the lines along
    their normals come closest to meeting. Centre lines drawn by hand can miss it by several windings."""
    across, along = p.get("across", n) / 127.0, p.get("along", n) / 127.0
    r = (np.arange(across.shape[1]) + 0.5) * FINE
    keep = r < 2 * reach
    across, along, r = across[:, keep], along[:, keep], r[keep]
    a = ((np.arange(RAYS) + 0.5) * TURN / RAYS)[:, None]
    y, x = np.sin(a) * r, np.cos(a) * r
    ny, nx = across * np.sin(a) + along * np.cos(a), across * np.cos(a) - along * np.sin(a)
    weight = p.get("density", n)[:, keep] * r * (across**2 + along**2 > 0.25)
    at = np.zeros(2)
    for turn in range(rounds):
        miss = (at[0] - y) * nx - (at[1] - x) * ny  # how far the normal line passes the point
        near = np.hypot(y - at[0], x - at[1])
        w = weight * (near < reach) / (1 + (miss / soft) ** 2) / (near + 30)
        m = np.array([[(w * nx * nx).sum(), -(w * nx * ny).sum()], [-(w * nx * ny).sum(), (w * ny * ny).sum()]])
        side = np.array([(w * nx * (nx * y - ny * x)).sum(), -(w * ny * (nx * y - ny * x)).sum()])
        if not np.isfinite(m).all() or np.trace(m) <= 0:
            return np.zeros(2)
        # In a flattened core the point can slide along the sheets, which changes no number: hold it near the centre line.
        at = np.linalg.solve(m + 0.03 * np.trace(m) * np.eye(2), side)
        at *= min(1, 0.8 * reach / max(np.hypot(*at), 1e-9))
    return at


class Slice:
    """The sheets of one slice with their links. `at`: the point its sheets turn around, from the centre line."""

    def __init__(self, p, n, heart=(0.0, 0.0)):
        self.ray, self.at, self.length = runs(p, n)
        coarse, cell = self.ray // (SHEET_RAYS // RAYS), np.minimum(self.at / FINE, p.reach // FINE - 1).astype(int)
        across, along = p.get("across", n) / 127.0, p.get("along", n) / 127.0
        # Away from the heart of the scroll the numbers grow, towards it they fall.
        b, r = ((np.arange(RAYS) + 0.5) * TURN / RAYS)[:, None], (np.arange(across.shape[1]) + 0.5) * FINE
        out, side = r - heart[0] * np.sin(b) - heart[1] * np.cos(b), heart[1] * np.sin(b) - heart[0] * np.cos(b)
        self.way = across * np.sign(across * out + along * side)
        self.sum = np.concatenate([np.zeros((RAYS, 1)), np.cumsum(p.get("density", n) * p.unit * self.way * FINE, 1)], 1)
        far = np.hypot(*heart)
        towards = np.arange(-15, 16) + int(np.mod(np.arctan2(heart[0], heart[1]), TURN) / TURN * RAYS)
        self.towards, self.near = towards % RAYS, int(far / FINE)
        self.start = -float(np.median(self.sum[self.towards, self.near]))  # windings between the heart and the centre line
        self.sum = self.sum + self.start
        a, t = across[coarse, cell], along[coarse, cell]
        self.square = np.abs(a)
        self.slope = np.where(np.abs(a) > 0.25, -t / np.where(np.abs(a) > 0.25, a, 1), 0.0).clip(-2.5, 2.5)
        self.level = self.density(self.ray, self.at)
        self.angle = (self.ray + 0.5) * TURN / SHEET_RAYS
        i = np.flatnonzero(np.diff(self.ray) == 0)
        self.next = np.column_stack([i, i + 1])
        self.pairs = self.around()

    def density(self, ray, at):
        """Windings from the centre to a place on a ray, by adding up the density."""
        x = np.clip(np.asarray(at) / FINE, 0, self.sum.shape[1] - 1.001)
        k = x.astype(int)
        row = np.asarray(ray) // (SHEET_RAYS // RAYS)
        return self.sum[row, k] + (x - k) * (self.sum[row, k + 1] - self.sum[row, k])

    def around(self, reach=(1, 2, 3, 5), most=5.0, share=0.35):
        """Links to the same sheet on a neighbouring ray: pairs of runs, and whether the pair crosses angle zero."""
        count = len(self.ray)
        same = np.append(np.diff(self.ray) == 0, False)
        gap = np.where(same, np.append(np.diff(self.at), 0), 60.0)  # to the next sheet out
        near = np.minimum(gap, np.concatenate([[60.0], np.where(same[:-1], gap[:-1], 60.0)]))
        loose = np.clip(share * near, 1.5, most)
        free_out, free_in = np.ones(count, bool), np.ones(count, bool)
        big = 1 << 20
        found = []
        for step in reach:
            half = self.slope * self.at * step * TURN / SHEET_RAYS / 2
            to, back = self.at + half, self.at - half
            i, j = np.flatnonzero(free_out), np.flatnonzero(free_in)
            if not len(i) or not len(j):
                break
            keys = self.ray[j] * big + np.clip(back[j], 0, big - 1)
            order = np.argsort(keys, kind="stable")
            keys, j = keys[order], j[order]
            want = (self.ray[i] + step) % SHEET_RAYS * big + np.clip(to[i], 0, big - 1)
            pos = np.searchsorted(keys, want)
            best, dist = np.full(len(i), -1), np.full(len(i), np.inf)
            for k in (pos - 1, pos):
                k = np.clip(k, 0, len(keys) - 1)
                d = np.abs(keys[k] - want)
                best, dist = np.where(d < dist, k, best), np.minimum(d, dist)
            ok = dist < np.minimum(loose[i], loose[j[best]])
            i, b, d = i[ok], j[best[ok]], dist[ok]
            order = np.lexsort((d, b))  # one partner for each: the nearest
            first = np.append(True, np.diff(b[order]) != 0) if len(b) else np.zeros(0, bool)
            i, b = i[order][first], b[order][first]
            free_out[i], free_in[b] = False, False
            found.append(np.column_stack([i, b]))
        pairs = np.concatenate(found) if found else np.zeros((0, 2), int)
        return pairs, self.ray[pairs[:, 1]] < self.ray[pairs[:, 0]]

    def leaves(self, heavy, light=0.75):
        """Links that close split sheets: where one of two neighbouring runs goes on and the other ends at the same sheet,
        and there is too little papyrus between the two for a winding, both belong to that sheet."""
        count, big = len(self.ray), 1 << 20
        place = self.ray * big + self.at
        found = []
        for (a, b), turn in ((self.pairs[0].T, 1), (self.pairs[0].T[::-1], -1)):
            goes, comes = np.full(count, -1), np.full(count, -1)
            goes[a], comes[b] = b, a
            i = np.flatnonzero(goes < 0)
            want = (self.ray[i] + turn) % SHEET_RAYS * big + np.clip(self.at[i] * (1 + turn * self.slope[i] * TURN / SHEET_RAYS), 0, big - 1)
            pos = np.clip(np.searchsorted(place, want), 1, count - 1)
            best = np.where(np.abs(place[pos - 1] - want) < np.abs(place[pos] - want), pos - 1, pos)
            other = comes[best]  # the neighbour that goes on
            ok = (np.abs(place[best] - want) < 0.5 * np.maximum(self.length[i], self.length[best]) + 1.5) & (np.abs(other - i) == 1)
            ok &= (other >= 0) & (np.abs(heavy[other] - heavy[i]) < light)
            i, best = i[ok], best[ok]
            found.append(np.column_stack([i, best] if turn > 0 else [best, i]))
        pairs = np.concatenate(found)
        return pairs, self.ray[pairs[:, 1]] < self.ray[pairs[:, 0]]

    def outwards(self, heavy=None):
        """For the links to the next sheet on the same ray: whole windings between the two, and how clear that number is.
        `heavy`: windings from the centre to every run by the weight of the papyrus in between. Where there is too little
        papyrus for the step the density asks for, the two may be leaves of one split sheet: then the step hardly counts,
        and what decides is whether the two join elsewhere."""
        between = self.level[self.next[:, 1]] - self.level[self.next[:, 0]]
        whole = np.rint(between)
        clear = 1 - 2 * np.abs(between - whole).clip(0, 0.45)
        if heavy is not None:
            clear = clear * np.clip(np.abs(heavy[self.next[:, 1]] - heavy[self.next[:, 0]]) / np.maximum(np.abs(whole), 1) * 2.5 - 1, 0.1, 1)
        return whole, clear


def settle(count, pairs, steps, weight, centre, target, pull, mild=None, rounds=14, start=None):
    """Numbers x with the least sum of weight * |x[j] - x[i] - step| + pull * |x[c] - target| (repeated least squares).
    `mild`: for each link the size of disagreement up to which it counts by its square, as for measured steps."""
    x = np.zeros(count) if start is None else start.copy()
    a, b = pairs[:, 0], pairs[:, 1]
    mild = np.zeros(len(pairs)) if mild is None else mild
    soft = 1.0
    for turn in range(rounds):
        if turn == 0 and start is None:
            w, v = weight, pull
        else:
            w = weight / np.maximum(np.abs(x[b] - x[a] - steps), np.maximum(soft, mild))
            v = pull / np.maximum(np.abs(x[centre] - target), soft)
        diagonal = np.bincount(a, w, count) + np.bincount(b, w, count) + np.bincount(centre, v, count) + 1e-9
        side = np.bincount(b, w * steps, count) - np.bincount(a, w * steps, count) + np.bincount(centre, v * target, count)
        rows, cols = np.concatenate([a, b, np.arange(count)]), np.concatenate([b, a, np.arange(count)])
        matrix = coo_matrix((np.concatenate([-w, -w, diagonal]), (rows, cols)), (count, count)).tocsc()
        new = splu(matrix, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(side)
        moved = np.abs(new - x).max()
        x = new
        soft = max(0.02, soft * 0.6)
        if moved < 0.01 and soft <= 0.02:
            break
    cost = float((weight * np.abs(x[b] - x[a] - steps)).sum() + (pull * np.abs(x[centre] - target)).sum())
    return x, cost


def settled(s, sense, around, whole, clear, start, same=1.0, following=0.12, pull=0.02, mild=0.0):
    """Numbers for the runs of a slice. around: links to the same sheet, and which of them cross angle zero; whole: steps
    along the links outwards, clear: how much those count; start: windings from the centre to the first sheet of a ray."""
    pairs, crossing = around
    steps = np.where(crossing, float(sense), 0.0)
    first = np.flatnonzero(np.append(True, np.diff(s.ray) != 0))
    links = np.concatenate([pairs, s.next])
    weight = np.concatenate([np.full(len(pairs), same), following * clear])
    soft = np.concatenate([np.zeros(len(pairs)), np.full(len(whole), mild)])
    return settle(len(s.ray), links, np.concatenate([steps, whole]), weight, first,
                  start[first] - sense * s.angle[first] / TURN, np.full(len(first), pull), soft)


def solve(s, sense, heavy=None, by_weight=False):
    """Winding numbers of all sheets of a slice, for sheets that move outwards (+1) or inwards (-1) as the angle grows.

    The number of a sheet at angle a counts the windings from the centre; it grows by sense * a / 360 degrees on the
    way around, like the numbers of the published fits. The steps between neighbouring sheets are whole numbers after the
    density, or, `by_weight`, what the weight of the papyrus between them says (`heavy`, in windings from the centre to
    every run). Returns the numbers and the sum of disagreements."""
    around = s.pairs
    if heavy is not None:
        around = tuple(np.concatenate(both) for both in zip(around, s.leaves(heavy)))
    if by_weight:
        x, cost = settled(s, sense, around, heavy[s.next[:, 1]] - heavy[s.next[:, 0]], np.ones(len(s.next)), heavy, mild=0.5)
    else:
        x, cost = settled(s, sense, around, *s.outwards(heavy), s.level)
    return x + sense * s.angle / TURN, cost


def once_around(p, n, edge, step=16.0, starts=6):
    """Follow the published sheet normals once around the centre from many places of a slice: how many windings farther
    out (+) or in (-) one arrives. For a sheet that moves outwards as the angle grows this is +1, for the other sense -1. If the density counts too many or too
    few windings, it shows here by how much. Rows of (start, as a share of the scroll's radius there; windings gained)."""
    across, along = p.get("across", n) / 127.0, p.get("along", n) / 127.0
    good = np.abs(across) > 0.3
    slope = np.where(good, -along / np.where(good, across, 1), 0.0).clip(-2, 2)
    level = np.cumsum(p.get("density", n) * p.unit * np.abs(across) * FINE, 1)
    width, turn = slope.shape[1], TURN / RAYS
    out = []
    for begin in range(0, RAYS, RAYS // starts):
        far = edge[begin]
        if not np.isfinite(far):
            continue
        r = np.arange(0.2 * far, 0.92 * far, step)
        first, alive = level[begin, (r / FINE).astype(int)], np.ones(len(r), bool)
        for k in range(RAYS):
            j = (begin + k) % RAYS
            half = r * (1 + slope[j, np.clip(r / FINE, 0, width - 1).astype(int)] * turn / 2)
            r = r + half * slope[j, np.clip(half / FINE, 0, width - 1).astype(int)] * turn
            alive &= (r > 20) & (r < np.nan_to_num(edge[(j + 1) % RAYS], nan=1e9))
        if alive.any():
            out.append(np.column_stack([np.arange(0.2 * far, 0.92 * far, step) / far, level[begin, np.clip(r / FINE, 0, width - 1).astype(int)] - first])[alive])
    return np.concatenate(out) if out else np.zeros((0, 2))
