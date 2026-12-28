"""Small technical pictures of the inside of a slice, to see what the numbers mean: python tools/peek.py SCROLL Z [Z ...]
Left the CT around the centre line, right the same with the sheets of the surface prediction."""
import os, sys
import numpy as np
from matplotlib import image
sys.path.insert(0, ".")
from scrollshells.inputs import ct_levels, prediction_level, published
name, zs, half = sys.argv[1], [int(z) for z in sys.argv[2:]], 250
s = published(name)
ct, sheet = ct_levels(s)[s.level], prediction_level(s.prediction, s.level)
os.makedirs("out/peek", exist_ok=True)
for z in zs:
    c = np.rint(s.centre(z)).astype(int)
    for scale, tag in ((1, "near"), (4, "far")):
        lv = ct if scale == 1 else ct_levels(s)[s.level + 2]
        lo = [z // scale, *(c // scale - half)]
        a = lv.read(lo, np.add(lo, [1, 2 * half, 2 * half]))[0].astype(float)
        if scale == 1:
            m = sheet.read(lo, np.add(lo, [1, 2 * half, 2 * half]))[0] > 0
        else:
            big = sheet.read([z, *(c - half * 4)], [z + 1, *(c + half * 4)])[0] > 0
            m = big.reshape(2 * half, 4, 2 * half, 4).mean((1, 3)) > 0.3
        lo_, hi_ = np.percentile(a[a > 0], [1, 99.5]) if (a > 0).any() else (0, 1)
        g = np.clip((a - lo_) / (hi_ - lo_), 0, 1)
        rgb = np.stack([g] * 3, -1)
        over = rgb.copy()
        over[m] = over[m] * 0.3 + np.array([1, 0.25, 0.1]) * 0.7
        for img in (rgb, over):
            img[half - 3:half + 4, half] = img[half, half - 3:half + 4] = [0, 1, 0]
        image.imsave(f"out/peek/{name}-z{z}-{tag}.png", np.concatenate([rgb, np.ones((2 * half, 6, 3)), over], 1))
