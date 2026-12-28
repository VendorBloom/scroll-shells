"""Command line.

python -m scrollshells sample SCROLL     read a scroll along rays from its centre line (kept in cache/SCROLL)
python -m scrollshells around SCROLL     which way the sheet winds, and whether the published density counts right
python -m scrollshells measure SCROLL    shell and winding numbers, checked against published ones where there are any
python -m scrollshells build RUN SCROLL  the files of a scroll from a finished measurement, judged by the CT (rule in PLAN.md)"""

import argparse
import os

from . import report, sample


def main():
    p = argparse.ArgumentParser(prog="scrollshells", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    for name in ("sample", "around", "measure"):
        a = sub.add_parser(name)
        a.add_argument("scroll")
        a.add_argument("--cache", default="cache")
        a.add_argument("--out", default="out")
        a.add_argument("--every", type=int, default=1, help="number the sheets on every n-th slice only (the shell uses all)")
    a = sub.add_parser("build", help="files of a scroll from a finished measurement, judged by the CT")
    a.add_argument("run")
    a.add_argument("scroll")
    a.add_argument("--out", default="out")
    args = p.parse_args()
    if args.what == "build":
        from . import build

        build.build(args.run, args.scroll, args.out)
        return
    folder = os.path.join(args.cache, args.scroll)
    if not os.path.exists(os.path.join(folder, "polar.npz")):
        sample.sample(args.scroll, folder)
    if args.what == "around":
        report.sense(folder, os.path.join(args.out, args.scroll))
    if args.what == "measure":
        report.study(args.scroll, folder, os.path.join(args.out, args.scroll), args.every)
