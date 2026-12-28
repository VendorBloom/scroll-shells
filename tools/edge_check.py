"""Judge finished shells by the CT: python tools/edge_check.py RUN SCROLL [SCROLL ...]. Writes out/SCROLL/edge.json."""
import io, json, os, sys
import numpy as np
sys.path.insert(0, ".")
from scrollshells.edge import judge
from scrollshells.inputs import ct_levels, fetch, published
run = sys.argv[1]
for name in sys.argv[2:]:
    root = f"https://raw.githubusercontent.com/VendorBloom/scroll-shells/results/{run}/{name}/"
    m = np.load(io.BytesIO(fetch(root + "measure.npz", "bytes")))
    text = fetch(f"https://raw.githubusercontent.com/VendorBloom/scroll-shells/results/{run}/log-measure-{name}-every-2.txt", "text").decode()
    paper = float(text.split(": brightness ")[1].split(",")[0]); air = float(text.split("brightness of air outside ")[1].split(",")[0])
    s = published(name)
    level = ct_levels(s)[s.level]
    got = {"halfway": (paper + air) / 2, "ours": judge(level, 1.0, m["z"], m["centre"], m["shell"], (paper + air) / 2)}
    try:
        theirs = np.load(io.BytesIO(fetch(root + "published_shell.npz", "bytes")))["r"]
        got["published"] = judge(level, 1.0, m["z"], m["centre"], theirs, (paper + air) / 2)
        both = np.isfinite(theirs) & np.isfinite(m["shell"])
        got["ours_where_both"] = judge(level, 1.0, m["z"], m["centre"], np.where(both, m["shell"], np.nan), (paper + air) / 2)
        got["published_where_both"] = judge(level, 1.0, m["z"], m["centre"], np.where(both, theirs, np.nan), (paper + air) / 2)
    except Exception as e:
        print("no published shell", type(e).__name__)
    for shift in (-30, 30):
        got[f"ours_moved_{shift}"] = judge(level, 1.0, m["z"], m["centre"], m["shell"] + shift, (paper + air) / 2)
    os.makedirs(f"out/{name}", exist_ok=True)
    json.dump(got, open(f"out/{name}/edge.json", "w"), indent=1)
    print(name, json.dumps(got), flush=True)
