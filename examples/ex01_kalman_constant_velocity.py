"""Example 1 - Kalman filter for position and velocity from noisy position measurements.

A cart moves along a line with a randomly changing acceleration. We only measure its
position (std 0.5 m, 10 Hz). The filter estimates position AND velocity.

Run:  python examples/ex01_kalman_constant_velocity.py
"""

import numpy as np

from _common import finish, parse_args
from estimation_demos import KalmanFilter, constant_velocity_model

DT = 0.1
T_END = 20.0
ACCEL_STD = 0.5   # true random acceleration (m/s^2)
MEAS_STD = 0.5    # position sensor noise (m)


def simulate(rng):
    n = int(T_END / DT)
    F, H, Q, R = constant_velocity_model(DT, ACCEL_STD, MEAS_STD)
    x = np.array([0.0, 1.0])
    truth, meas = [], []
    for _ in range(n):
        a = rng.normal(0.0, ACCEL_STD)
        x = F @ x + np.array([0.5 * DT ** 2, DT]) * a
        truth.append(x.copy())
        meas.append(x[0] + rng.normal(0.0, MEAS_STD))
    return np.array(truth), np.array(meas)


def run_filter(meas):
    F, H, Q, R = constant_velocity_model(DT, ACCEL_STD, MEAS_STD)
    # Initialise from the first measurement (position known to MEAS_STD, velocity unknown),
    # store that as the first posterior, then predict/update from the second measurement on.
    # This uses each measurement exactly once.
    kf = KalmanFilter(F, H, Q, R, x0=[meas[0], 0.0], P0=np.diag([MEAS_STD ** 2, 4.0]))
    est, cov = [kf.x.copy()], [kf.P.copy()]
    for z in meas[1:]:
        kf.predict()
        kf.update(z)
        est.append(kf.x.copy())
        cov.append(kf.P.copy())
    return np.array(est), np.array(cov)


def nees(truth, est, cov, skip=20):
    """Average normalised estimation error squared (should be close to 2 for 2 states)."""
    e = truth[skip:] - est[skip:]
    vals = [ei @ np.linalg.solve(Pi, ei) for ei, Pi in zip(e, cov[skip:])]
    return float(np.mean(vals))


def metrics(seed=1):
    rng = np.random.default_rng(seed)
    truth, meas = simulate(rng)
    est, cov = run_filter(meas)
    return {
        "rmse_raw_position": float(np.sqrt(np.mean((meas - truth[:, 0]) ** 2))),
        "rmse_kf_position": float(np.sqrt(np.mean((est[:, 0] - truth[:, 0]) ** 2))),
        "rmse_kf_velocity": float(np.sqrt(np.mean((est[20:, 1] - truth[20:, 1]) ** 2))),
        "nees": nees(truth, est, cov),
    }, (truth, meas, est, cov)


def main():
    args = parse_args(__doc__.split("\n")[0])
    m, (truth, meas, est, cov) = metrics(args.seed)
    mc = [metrics(s)[0]["nees"] for s in range(100)]
    print(f"position RMSE  raw: {m['rmse_raw_position']:.3f} m   filtered: {m['rmse_kf_position']:.3f} m")
    print(f"velocity RMSE  filtered (never measured): {m['rmse_kf_velocity']:.3f} m/s")
    print(f"average NEES over 100 runs: {np.mean(mc):.2f}  (consistent filter -> about 2)")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(meas)) * DT
    sd = np.sqrt(cov[:, 0, 0])
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(t, meas, ".", ms=3, color="0.6", label="measured position")
    ax[0].plot(t, truth[:, 0], "k", lw=1.2, label="true")
    ax[0].plot(t, est[:, 0], color="tab:blue", lw=1.2, label="Kalman estimate")
    ax[0].fill_between(t, est[:, 0] - 2 * sd, est[:, 0] + 2 * sd, color="tab:blue", alpha=0.2, label="±2σ")
    ax[0].set_ylabel("position (m)")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[1].plot(t, truth[:, 1], "k", lw=1.2, label="true velocity")
    ax[1].plot(t, est[:, 1], color="tab:orange", lw=1.2, label="estimated velocity (not measured)")
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("velocity (m/s)")
    ax[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Constant-velocity Kalman filter (simulated data)")
    finish(fig, "ex01_kalman_constant_velocity.png", args)


if __name__ == "__main__":
    main()
