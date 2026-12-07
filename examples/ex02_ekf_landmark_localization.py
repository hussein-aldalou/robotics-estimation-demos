"""Example 2 - EKF localisation of a differential-drive robot with range-bearing landmarks.

Odometry alone drifts. Range and bearing to landmarks at known positions (a simple stand-in
for LiDAR or camera features) pull the estimate back.

Run:  python examples/ex02_ekf_landmark_localization.py
"""

import numpy as np

from _common import finish, parse_args
from estimation_demos import DiffDriveModel, EKFLocalization, wrap_angle

DT = 0.05
T_END = 60.0
V_STD, W_STD = 0.03, 0.06           # odometry noise on v (m/s) and omega (rad/s)
RANGE_STD, BEARING_STD = 0.08, np.deg2rad(3.0)
MAX_RANGE = 4.0
MEAS_EVERY = 10                     # landmark measurements at 2 Hz
LANDMARKS = np.array([[4, 0], [4, 4], [0, 5], [-3, 3], [-3, -2], [1, -3]], dtype=float)


def commands(t):
    """A gentle figure-of-eight style path."""
    return 0.35, 0.35 * np.sin(2 * np.pi * t / 30.0)


def simulate(rng):
    model = DiffDriveModel()
    n = int(T_END / DT)
    x_true = np.zeros(3)
    x_dr = np.zeros(3)
    ekf = EKFLocalization(np.zeros(3), np.diag([0.01, 0.01, 0.01]),
                          M=np.diag([V_STD ** 2, W_STD ** 2]),
                          R=np.diag([RANGE_STD ** 2, BEARING_STD ** 2]), model=model)
    out = {k: [] for k in ("truth", "dr", "ekf", "cov")}
    for k in range(n):
        v, w = commands(k * DT)
        x_true = model.step(x_true, v, w, DT)
        v_m, w_m = v + rng.normal(0, V_STD), w + rng.normal(0, W_STD)   # noisy odometry
        x_dr = model.step(x_dr, v_m, w_m, DT)
        ekf.predict(v_m, w_m, DT)
        if k % MEAS_EVERY == 0:
            for lm in LANDMARKS:
                z_true, _ = EKFLocalization.expected_measurement(x_true, lm)
                if z_true[0] > MAX_RANGE:
                    continue
                z = z_true + np.array([rng.normal(0, RANGE_STD), rng.normal(0, BEARING_STD)])
                ekf.update(z, lm)
        out["truth"].append(x_true.copy())
        out["dr"].append(x_dr.copy())
        out["ekf"].append(ekf.x.copy())
        out["cov"].append(ekf.P.copy())
    return {k: np.array(v) for k, v in out.items()}


def metrics(seed=1):
    r = simulate(np.random.default_rng(seed))
    pos_err = lambda a: np.linalg.norm(a[:, :2] - r["truth"][:, :2], axis=1)
    e_ekf = pos_err(r["ekf"])
    return {
        "final_error_dead_reckoning": float(pos_err(r["dr"])[-1]),
        "final_error_ekf": float(e_ekf[-1]),
        "rmse_ekf": float(np.sqrt(np.mean(e_ekf ** 2))),
        "rmse_dead_reckoning": float(np.sqrt(np.mean(pos_err(r["dr"]) ** 2))),
        "heading_rmse_ekf_deg": float(np.rad2deg(np.sqrt(np.mean(wrap_angle(r["ekf"][:, 2] - r["truth"][:, 2]) ** 2)))),
    }, r


def ellipse(mean, cov, n_std=3.0, n=60):
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, n)
    pts = (vecs @ np.diag(n_std * np.sqrt(np.maximum(vals, 0))) @ np.vstack([np.cos(t), np.sin(t)]))
    return pts[0] + mean[0], pts[1] + mean[1]


def main():
    args = parse_args(__doc__.split("\n")[0])
    m, r = metrics(args.seed)
    print(f"position RMSE   dead reckoning: {m['rmse_dead_reckoning']:.3f} m   EKF: {m['rmse_ekf']:.3f} m")
    print(f"final error     dead reckoning: {m['final_error_dead_reckoning']:.3f} m   EKF: {m['final_error_ekf']:.3f} m")
    print(f"heading RMSE    EKF: {m['heading_rmse_ekf_deg']:.2f} deg")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    ax[0].plot(*r["truth"][:, :2].T, "k", lw=1.4, label="true path")
    ax[0].plot(*r["dr"][:, :2].T, color="tab:red", lw=1, label="odometry only")
    ax[0].plot(*r["ekf"][:, :2].T, color="tab:blue", lw=1, label="EKF")
    for k in range(0, len(r["ekf"]), 120):
        ax[0].plot(*ellipse(r["ekf"][k, :2], r["cov"][k, :2, :2]), color="tab:blue", lw=0.6, alpha=0.6)
    ax[0].plot(*LANDMARKS.T, "k^", ms=8, label="landmarks")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    ax[0].legend(fontsize=8, numpoints=1)
    ax[0].set_title("Paths (ellipses: 3σ position uncertainty)")
    t = np.arange(len(r["truth"])) * DT
    ex = r["ekf"][:, 0] - r["truth"][:, 0]
    sx = np.sqrt(r["cov"][:, 0, 0])
    ax[1].plot(t, ex, color="tab:blue", lw=1, label="EKF x error")
    ax[1].plot(t, 3 * sx, "k--", lw=0.8, label="±3σ")
    ax[1].plot(t, -3 * sx, "k--", lw=0.8)
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("x error (m)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Error stays inside the filter's own bounds")
    fig.suptitle("EKF localisation, differential-drive robot (simulated data)")
    finish(fig, "ex02_ekf_landmark_localization.png", args)


if __name__ == "__main__":
    main()
