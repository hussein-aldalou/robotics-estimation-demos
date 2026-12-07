"""Helpers shared by the example scripts (path setup and figure saving)."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FIG_DIR = ROOT / "figures"


def parse_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--seed", type=int, default=1, help="random seed (default 1)")
    p.add_argument("--show", action="store_true", help="open the figure window")
    p.add_argument("--no-save", action="store_true", help="do not write the PNG to figures/")
    return p.parse_args()


def finish(fig, name, args):
    import matplotlib.pyplot as plt
    if not args.no_save:
        FIG_DIR.mkdir(exist_ok=True)
        path = FIG_DIR / name
        fig.savefig(path, dpi=160, bbox_inches="tight")
        print(f"saved {path.relative_to(ROOT)}")
    if args.show:
        plt.show()
    plt.close(fig)
