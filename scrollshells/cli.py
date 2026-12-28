"""Command line: python -m scrollshells sample SCROLL"""

import argparse
import os

from . import sample


def main():
    p = argparse.ArgumentParser(prog="scrollshells")
    sub = p.add_subparsers(dest="what", required=True)
    a = sub.add_parser("sample", help="read a scroll along rays from its centre line")
    a.add_argument("scroll")
    a.add_argument("--cache", default="cache")
    args = p.parse_args()
    folder = os.path.join(args.cache, args.scroll)
    if args.what == "sample":
        if not os.path.exists(os.path.join(folder, "polar.npz")):
            sample.sample(args.scroll, folder)
        got = sample.Polar(folder)
        print(got.name, len(got.z), "slices", got.reach, got.unit)
