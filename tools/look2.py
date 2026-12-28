"""Second look: how the winding anchors of the two reference scrolls are written down."""
import json, os, re, sys
sys.path.insert(0, ".")
from scrollshells.inputs import SPIRAL_SETS as D, fetch, catalogue
os.makedirs("out/look2", exist_ok=True)
out = {}
def names(url):
    return [h for h in re.findall(r'href="([^"?]+)"', fetch(url, "text").decode()) if not h.startswith(("/", "http", ".."))]
def head(x, n=2, deep=0):
    if isinstance(x, dict):
        return {k: head(v, n, deep + 1) for k, v in list(x.items())[:12 if deep < 2 else 8]} | ({"...": len(x)} if len(x) > 12 else {})
    if isinstance(x, list):
        return [head(v, n, deep + 1) for v in x[:n]] + [f"... {len(x)}"]
    return x if not isinstance(x, str) else x[:200]
P = D + "PHerc0332/20251211183505/"
for f in ("anchors/anchors_train_records.json", "anchors/anchors_held_records.json", "anchors/abs_winding_train_sheet.json"):
    out[f] = head(fetch(P + f))
for f in ("main/README.md", "repro/README.md", "wc21/README.md", "fr20/README.md"):
    t = fetch(P + f, "text").decode()
    out[f] = [l[:300] for l in t.splitlines() if re.search(r"winding|shell|anchor", l, re.I)][:25]
Q = D + "PHercParis4/"
out["paris4"] = names(Q)[:60]
for f in names(Q):
    if f.startswith("outer_shell"):
        out["paris4 shell"] = names(Q + f); out["paris4 shell meta"] = fetch(Q + f + "meta.json")
out["paris4 abs"] = head(fetch(Q + "abs_winding.json"))
s = catalogue()["PHerc0139"]["segments"]
out["0139"] = [(k, e.get("suffix"), e.get("original_volume_id")) for k, e in (s.items() if isinstance(s, dict) else [(e["id"], e) for e in s])]
json.dump(out, open("out/look2/look2.json", "w"), indent=0)
