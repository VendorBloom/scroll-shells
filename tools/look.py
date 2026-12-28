"""Look once at what is published: catalogue, predictions, lasagna manifests, the spiral data sets. Writes out/look/*.json."""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import requests
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
D = "https://dl.ash2txt.org/datasets/spiral_datasets/"
S = requests.Session()
os.makedirs("out/look", exist_ok=True)
def get(url, **k):
    for n in range(4):
        try:
            return S.get(url, timeout=60, **k)
        except Exception as e:
            time.sleep(2 * n + 1); last = e
    raise last
def js(url):
    r = get(url)
    return r.json() if r.status_code == 200 else {"status": r.status_code}
def save(name, what):
    json.dump(what, open(f"out/look/{name}.json", "w"), indent=0)
cat = js(B + "metadata.min.json")
def items(x):
    return x.items() if isinstance(x, dict) else [(e.get("id"), e) for e in x or []]
trim = {}
for name, s in items(cat["samples"]):
    vols = {}
    for v, e in items(s.get("volumes")):
        p = e.get("properties") or {}
        data = []
        for d in e.get("data") or []:
            o = (d.get("origins") or [{}])[0]
            par = d.get("parameters") or {}
            data.append([d.get("type"), o.get("path"), (o.get("access_roots") or [{}])[0].get("url"), par.get("level"), par.get("model_id")])
        vols[v] = {"um": p.get("pixel_size_um"), "data": data}
    trim[name] = {"properties": s.get("sample"), "volumes": vols, "segments": [[k, e.get("suffix"), e.get("original_volume_id"), len(e.get("data") or [])] for k, e in items(s.get("segments"))]}
save("catalogue", trim)
print(len(trim), "samples")
def listing(prefix):
    r = get(B + "?list-type=2&delimiter=/&max-keys=200&prefix=" + prefix)
    return {"status": r.status_code, "keys": re.findall(r"<Key>([^<]+)</Key><LastModified>[^<]*</LastModified><ETag>[^<]*</ETag>(?:<ChecksumAlgorithm>[^<]*</ChecksumAlgorithm>)?(?:<ChecksumType>[^<]*</ChecksumType>)?<Size>(\d+)", r.text)[:60], "folders": re.findall(r"<Prefix>([^<]+)</Prefix>", r.text)[1:40]}
las, pred = {}, {}
def one(job):
    name, v, d = job
    t, path = d[0], d[1]
    if t == "lasagna" and "/lasagna/" in path:
        l = listing(path)
        m = [k for k, _ in l["keys"] if k.endswith(".lasagna.json")]
        return "las", path, {"list": l, "manifest": js(B + m[0]) if m else None}
    if t == "surface-prediction-zarr":
        out = {"zattrs": js(B + path + ".zattrs")}
        for n in range(6):
            a = js(B + path + f"{n}/.zarray")
            out[n] = {k: a.get(k) for k in ("shape", "chunks", "dtype", "compressor", "status", "dimension_separator") if a.get(k) is not None}
        return "pred", path, out
    if t == "umbilicus":
        return "umb", path, js(B + path)
jobs = [(n, v, d) for n, s in trim.items() for v, e in s["volumes"].items() for d in e["data"] if d[0] in ("lasagna", "surface-prediction-zarr", "umbilicus") and "vesuvius-challenge" in (d[2] or "")]
found = {"las": {}, "pred": {}, "umb": {}}
with ThreadPoolExecutor(12) as pool:
    for r in pool.map(one, jobs):
        if r: found[r[0]][r[1]] = r[2]
for k, v in found.items(): save(k, v); print(k, len(v))
def index(url):
    r = get(url)
    return [h for h in re.findall(r'href="([^"?]+)"', r.text) if not h.startswith(("/", "http", ".."))] if r.status_code == 200 else [f"status {r.status_code}"]
dl = {"": index(D)}
for a in list(dl[""])[:12]:
    if a.endswith("/"):
        dl[a] = index(D + a)
        for b in dl[a][:40]:
            if b.endswith("/") and "patches" not in b:
                dl[a + b] = index(D + a + b)[:60]
                for c in dl[a + b][:25]:
                    if c.endswith("/") and "patches" not in c and "fibers" not in c: dl[a + b + c] = index(D + a + b + c)[:40]
save("dl", dl)
small = {}
for folder, names in dl.items():
    for n in names:
        if n.endswith(".json") and not n.startswith("same_") and "patches" not in folder and "fibers" not in folder:
            u = D + folder + n
            try:
                h = S.head(u, timeout=60, allow_redirects=True); size = int(h.headers.get("content-length") or 0)
                small[folder + n] = {"size": size, "json": js(u) if size < 400000 else None}
            except Exception as e:
                small[folder + n] = {"error": str(e)[:200]}
save("dl_json", small)
print(json.dumps({k: v[:20] for k, v in dl.items()})[:3000])
