"""Draw the shells of a finished measurement again: python tools/draw.py RUN SCROLL [height ...]"""
import io, os, sys
import numpy as np
from matplotlib import image as files
sys.path.insert(0, ".")
from scrollshells.inputs import ct_levels, fetch, published
from scrollshells.picture import OURS, SIDE, THEIRS, slice_picture
from scrollshells.sample import RAYS, angles
run, name, parts = sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3:]] or [0.35, 0.55, 0.75]
root = f"https://raw.githubusercontent.com/VendorBloom/scroll-shells/results/{run}/{name}/"
m = np.load(io.BytesIO(fetch(root + "measure.npz", "bytes")))
try:
    theirs = np.load(io.BytesIO(fetch(root + "published_shell.npz", "bytes")))["r"]
except Exception:
    theirs = None
s = published(name)
ct = ct_levels(s)
out = f"out/{name}/pictures"
os.makedirs(out, exist_ok=True)
small = 8
while max(s.shape[1:]) / small > 512 and s.level + int(np.log2(small)) + 1 < len(ct):
    small *= 2
for part in parts:
    n = int(part * (len(m["z"]) - 1))
    z, c = int(m["z"][n]), m["centre"][n]
    shells = ([(theirs[n], THEIRS)] if theirs is not None else []) + [(m["shell"][n], OURS)]
    whole = slice_picture(s, ct, z, c, shells, step=small)
    whole = np.pad(whole, ((0, max(0, SIDE - whole.shape[0])), (0, 0), (0, 0)))[:max(SIDE, whole.shape[0])]
    files.imsave(f"{out}/slice-{z}.png", np.clip(whole, 0, 1))
    panels = []
    for j in (90, 270, 450, 630):
        have = np.flatnonzero(np.isfinite(m["shell"][n]))
        if not len(have):
            continue
        j = have[np.abs(have - j).argmin()]
        r, a = m["shell"][n][j], angles(RAYS)[j]
        middle = c + (r - 0.12 * SIDE) * np.array([np.sin(a), np.cos(a)])
        panels.append(slice_picture(s, ct, z, c, shells, middle - SIDE / 2, 1))
        panels.append(np.ones((SIDE, 6, 3)))
    files.imsave(f"{out}/rims-{z}.png", np.clip(np.concatenate(panels[:-1], 1), 0, 1))
print("drawn", name, parts)
