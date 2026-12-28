"""What the catalogue says of the orientation of every volume. Writes out/look3/orientation.json."""
import json, os, sys
sys.path.insert(0, ".")
from framemaps.catalogue import by_id
from scrollshells.inputs import BUCKET, fetch
out = {}
for name, s in by_id(fetch(BUCKET + "metadata.json")["samples"]):
    for vid, v in by_id(s.get("volumes")):
        p = v.get("properties") or {}
        got = {k: p.get(k) for k in p if any(w in k for w in ("direction", "handed", "shape"))}
        for d in v.get("data") or []:
            got |= {k: x for k, x in (d.get("properties") or {}).items() if any(w in k for w in ("direction", "handed"))}
        if got:
            out[f"{name} {vid}"] = got
os.makedirs("out/look3", exist_ok=True)
json.dump(out, open("out/look3/orientation.json", "w"), indent=0)
print(len(out), list(out.items())[:4])
