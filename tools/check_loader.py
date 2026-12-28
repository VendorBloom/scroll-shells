"""Do the project's own programs take our files? Reads every shell with `load_tifxyz` of spiral-fitting and builds the
fit's shell table with its class ShellPolarMap, both unchanged: python tools/check_loader.py VILLA/spiral-fitting shells"""
import ast, glob, json, os, sys
import numpy as np
import scipy.ndimage
import torch
villa, root = sys.argv[1], sys.argv[2]
sys.path.insert(0, villa)
from geom_utils import grid_sample_border, interp1d  # noqa: E402
from sample_spiral import get_theta  # noqa: E402
from tifxyz import load_tifxyz  # noqa: E402

source = open(os.path.join(villa, "fit_spiral.py")).read()
part = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "ShellPolarMap")
space = {"np": np, "scipy": scipy, "torch": torch, "interp1d": interp1d, "get_theta": get_theta, "grid_sample_border": grid_sample_border, "copy": __import__("copy")}
exec(compile(ast.Module([part], []), "fit_spiral.py", "exec"), space)
config = {"shell_table_smooth_sigma_z": 4.0, "shell_table_smooth_sigma_theta": 1.0, "shell_min_confidence": 0.25}  # its defaults
print("|Shell|Rows|Cells used|Table the fit accepts|Radius looked up minus ours, median of size|\n|---|---|---|---|---|")
for folder in sorted(glob.glob(os.path.join(root, "*", "*", "outer_shell"))):
    patch = load_tifxyz(folder)
    line = json.load(open(os.path.join(os.path.dirname(folder), "umbilicus.json")))["control_points"]
    c = np.array(sorted((p["z"], p["y"], p["x"]) for p in line), float)
    centre = lambda z: np.stack([np.interp(z, c[:, 0], c[:, k]) for k in (1, 2)], -1)  # noqa: E731
    p = patch.valid_zyxs.numpy()
    low, high = int(p[:, 0].min()), int(p[:, 0].max())
    sys.stdout = open(os.devnull, "w")
    table = space["ShellPolarMap"](patch, centre, low, high, 720, torch.device("cpu"), config=config)
    sys.stdout = sys.__stdout__
    some = torch.from_numpy(p[:: max(1, len(p) // 20000)])
    target, radius, _, valid = table.lookup(some)
    miss = (target - radius).abs()[valid].median().item()
    whole = (table.lookup_table[1, :, :-1] >= 0.25).float().mean().item()
    print(f"|{'/'.join(folder.split(os.sep)[-3:-1])}|{patch.zyxs.shape[0]}|{patch.valid_vertex_mask.float().mean().item():.0%}|{whole:.0%}|{miss:.1f}|")
