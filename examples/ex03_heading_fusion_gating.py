"""Example 3 - Fusing a drifting gyro with an unreliable visual heading.

The visual heading is usually good (std 3 deg) but 15 % of the time it is wrong: either
flipped by 180 deg (the classic ambiguity of a nearly symmetric object) or off by a large
random angle. Three estimators are compared:

  * gyro only          - smooth but drifts because of the gyro bias
  * KF, no gating      - accepts every visual measurement, so outliers pull it off
  * KF, with gating    - rejects measurements whose normalised innovation is too large

Run:  python examples/ex03_heading_fusion_gating.py
"""

import numpy as np

from _common import finish, parse_args
from estimation_demos import HeadingFilter, wrap_angle

DT = 0.01
T_END = 90.0
GYRO_BIAS = np.deg2rad(1.2)          # rad/s, unknown to the filter
GYRO_NOISE = np.deg2rad(0.5)         # rad/s
VIS_STD = np.deg2rad(3.0)
VIS_EVERY = 50                       # 2 Hz visual heading
OUTLIER_RATE = 0.15


def true_rate(t):
    return 0.25 * np.sin(2 * np.pi * t / 20.0) + (0.4 if 40 < t < 48 else 0.0)


def simulate(rng):
    n = int(T_END / DT)
    psi = 0.0
    psi_gyro = 0.0
    filters = {
        "no_gate": HeadingFilter(0.0, np.diag([0.01, np.deg2rad(2) ** 2]), GYRO_NOISE, 1e-4, VIS_STD, gate=None),
        "gated": HeadingFilter(0.0, np.diag([0.01, np.deg2rad(2) ** 2]), GYRO_NOISE, 1e-4, VIS_STD),
    }
    log = {k: [] for k in ("t", "truth", "gyro", "no_gate", "gated")}
    vis_t, vis_z, vis_bad, rejected_t = [], [], [], []
    for k in range(n):
        t = k * DT
        w = true_rate(t)
        psi = float(wrap_angle(psi + w * DT))
        w_meas = w + GYRO_BIAS + rng.normal(0, GYRO_NOISE)
        psi_gyro = float(wrap_angle(psi_gyro + w_meas * DT))
        for f in filters.values():
            f.predict(w_meas, DT)
        if k % VIS_EVERY == 0 and k > 0:
            z = psi + rng.normal(0, VIS_STD)
            bad = rng.random() < OUTLIER_RATE
            if bad:
                z = psi + np.pi if rng.random() < 0.5 else psi + rng.uniform(np.deg2rad(30), np.deg2rad(90)) * rng.choice([-1, 1])
            z = float(wrap_angle(z))
            vis_t.append(t); vis_z.append(z); vis_bad.append(bad)
            filters["no_gate"].update(z)
            ok, _ = filters["gated"].update(z)
            if not ok:
                rejected_t.append((t, bad))
        log["t"].append(t); log["truth"].append(psi); log["gyro"].append(psi_gyro)
        log["no_gate"].append(filters["no_gate"].x[0]); log["gated"].append(filters["gated"].x[0])
    log = {k: np.array(v) for k, v in log.items()}
    vis = dict(t=np.array(vis_t), z=np.array(vis_z), bad=np.array(vis_bad))
    return log, vis, rejected_t, filters


def metrics(seed=1):
    log, vis, rejected, filters = simulate(np.random.default_rng(seed))
    err = lambda k: np.rad2deg(np.abs(wrap_angle(log[k] - log["truth"])))
    n_bad = int(vis["bad"].sum())
    rej_bad = sum(1 for _, b in rejected if b)
    rej_good = sum(1 for _, b in rejected if not b)
    return {
        "rms_err_gyro_deg": float(np.sqrt(np.mean(err("gyro") ** 2))),
        "rms_err_no_gate_deg": float(np.sqrt(np.mean(err("no_gate") ** 2))),
        "rms_err_gated_deg": float(np.sqrt(np.mean(err("gated") ** 2))),
        "outliers": n_bad,
        "outliers_rejected": rej_bad,
        "good_rejected": rej_good,
        "good_total": int((~vis["bad"]).sum()),
        "bias_estimate_deg_s": float(np.rad2deg(filters["gated"].x[1])),
    }, (log, vis, rejected)


def main():
    args = parse_args(__doc__.split("\n")[0])
    m, (log, vis, rejected) = metrics(args.seed)
    print(f"RMS heading error  gyro only: {m['rms_err_gyro_deg']:.1f} deg   "
          f"KF no gate: {m['rms_err_no_gate_deg']:.1f} deg   KF gated: {m['rms_err_gated_deg']:.1f} deg")
    print(f"outliers rejected: {m['outliers_rejected']}/{m['outliers']}   "
          f"good measurements rejected: {m['good_rejected']}/{m['good_total']}")
    print(f"estimated gyro bias: {m['bias_estimate_deg_s']:.2f} deg/s (true {np.rad2deg(GYRO_BIAS):.2f})")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.rad2deg
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    ax[0].plot(log["t"], d(log["truth"]), "k", lw=1.4, label="true heading")
    ax[0].plot(vis["t"][~vis["bad"]], d(vis["z"][~vis["bad"]]), ".", color="0.55", ms=4, label="visual heading")
    ax[0].plot(vis["t"][vis["bad"]], d(vis["z"][vis["bad"]]), "x", color="tab:red", ms=5, label="wrong visual heading")
    ax[0].plot(log["t"], d(log["gated"]), color="tab:blue", lw=1.1, label="KF with gating")
    ax[0].set_ylabel("heading (deg)")
    ax[0].legend(fontsize=8, ncol=2, loc="lower left")
    for k, c, lab in (("gyro", "tab:orange", "gyro only"), ("no_gate", "tab:red", "KF, no gating"), ("gated", "tab:blue", "KF, gating")):
        ax[1].plot(log["t"], d(np.abs(wrap_angle(log[k] - log["truth"]))), color=c, lw=1, label=lab)
    ax[1].set_yscale("log")
    ax[1].set_ylim(0.01, 200)
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("|error| (deg)")
    ax[1].legend(fontsize=8)
    fig.suptitle("Gyro + visual heading fusion with innovation gating (simulated data)")
    finish(fig, "ex03_heading_fusion_gating.png", args)


if __name__ == "__main__":
    main()
