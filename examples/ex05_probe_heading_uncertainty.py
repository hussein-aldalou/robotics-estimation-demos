"""Example 5 - How accurate is a heading taken from a short forward move?

An external camera sees a robot at p0, the robot drives a short distance d straight ahead,
and the camera sees it at p1. Heading = atan2(p1 - p0). Each position has noise sigma_p.

First-order result:  sigma_heading ≈ sqrt(2) * sigma_p / d
So halving the probe distance doubles the heading uncertainty. This script checks the formula
with a Monte Carlo simulation over several probe lengths and position-noise levels.
The noise levels are illustrative assumptions, not measured values from any robot.

Run:  python examples/ex05_probe_heading_uncertainty.py
"""

import numpy as np

from _common import finish, parse_args
from estimation_demos import wrap_angle
from estimation_demos.heading_fusion import heading_from_displacement, probe_heading_std

DISTANCES = np.array([0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5])   # m
SIGMAS = [0.005, 0.01, 0.02]                                       # m
N_TRIALS = 20000


def monte_carlo(sigma_p, d, rng, n=N_TRIALS):
    true_heading = rng.uniform(-np.pi, np.pi, n)
    p0 = rng.normal(0, sigma_p, (n, 2))
    p1 = np.stack([d * np.cos(true_heading), d * np.sin(true_heading)], 1) + rng.normal(0, sigma_p, (n, 2))
    est = np.array([heading_from_displacement(a, b) for a, b in zip(p0, p1)])
    return float(np.sqrt(np.mean(wrap_angle(est - true_heading) ** 2)))


def table(seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for s in SIGMAS:
        for d in DISTANCES:
            rows.append((s, d, monte_carlo(s, d, rng, 4000), float(probe_heading_std(s, d))))
    return rows


def main():
    args = parse_args(__doc__.split("\n")[0])
    rows = table(args.seed)
    print("sigma_p (m)  d (m)   Monte Carlo (deg)   formula (deg)")
    for s, d, mc, f in rows:
        print(f"  {s:6.3f}    {d:5.2f}     {np.rad2deg(mc):8.2f}        {np.rad2deg(f):8.2f}")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for s, c in zip(SIGMAS, ("tab:green", "tab:blue", "tab:red")):
        r = [row for row in rows if row[0] == s]
        ax.plot([x[1] for x in r], [np.rad2deg(x[2]) for x in r], "o", color=c, label=f"Monte Carlo, σp = {s*1000:.0f} mm")
        dd = np.linspace(DISTANCES[0], DISTANCES[-1], 200)
        ax.plot(dd, np.rad2deg(probe_heading_std(s, dd)), "-", color=c, lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("probe distance d (m)")
    ax.set_ylabel("heading error, 1σ (deg)")
    ax.set_title("Heading from a short forward probe: lines = √2·σp/d")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    finish(fig, "ex05_probe_heading_uncertainty.png", args)


if __name__ == "__main__":
    main()
