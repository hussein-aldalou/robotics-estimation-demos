"""Example 4 - PID depth control of a payload lowered from a heaving boat.

Deliberately simple kinematic model (educational, not a research model):
  * the winch pays out line length L; a first-order motor lag turns the speed command
    into line speed (time constant TAU)
  * the line is rigid, so payload depth z = L - h(t), where h is the boat's heave (up +)
  * a depth sensor measures z with noise
No tether stretch, drag, added mass or current is modelled.

Two controllers are compared while holding 20 m:
  * PID on depth only
  * PID + heave-rate feedforward (the winch also pays out the measured heave rate)

Run:  python examples/ex04_pid_winch_depth.py
"""

import numpy as np

from _common import finish, parse_args
from estimation_demos import PID

DT = 0.02
T_END = 180.0
TARGET = 20.0
V_MAX = 0.30          # line speed limit (m/s)
TAU = 0.4             # motor/winch lag (s)
HEAVE_AMP = 0.25      # m
HEAVE_PERIOD = 7.0    # s
DEPTH_NOISE = 0.02    # m
HEAVE_RATE_NOISE = 0.02  # m/s


def heave(t):
    """Heave starts after 120 s so the descent is shown first."""
    if t < 120.0:
        return 0.0, 0.0
    w = 2 * np.pi / HEAVE_PERIOD
    ramp = min(1.0, (t - 120.0) / 10.0)          # amplitude ramp r(t) over 10 s
    ramp_rate = 0.1 if t < 130.0 else 0.0        # dr/dt during the ramp
    h = ramp * HEAVE_AMP * np.sin(w * t)
    # product rule: d/dt [r A sin(wt)] = A (dr/dt) sin(wt) + r A w cos(wt)
    h_dot = HEAVE_AMP * (ramp_rate * np.sin(w * t) + ramp * w * np.cos(w * t))
    return h, h_dot


def simulate(feedforward, rng):
    pid = PID(kp=0.6, ki=0.05, kd=0.05, dt=DT, u_min=-V_MAX, u_max=V_MAX, d_tau=0.5)
    L, v = 0.0, 0.0
    log = {k: [] for k in ("t", "z", "u", "h")}
    for k in range(int(T_END / DT)):
        t = k * DT
        h, h_dot = heave(t)
        z = L - h
        z_meas = z + rng.normal(0, DEPTH_NOISE)
        # z = L - h: when the boat rises (h_dot > 0) the payload rises too, so the winch must
        # pay out line at the same rate to hold depth. Feedforward = measured heave rate.
        h_dot_meas = h_dot + rng.normal(0, HEAVE_RATE_NOISE)
        ff = h_dot_meas if feedforward else 0.0
        u = pid.update(TARGET, z_meas, feedforward=ff)
        v += (u - v) * DT / TAU
        L += v * DT
        for key, val in (("t", t), ("z", z), ("u", u), ("h", h)):
            log[key].append(val)
    return {k: np.array(v) for k, v in log.items()}


def metrics(seed=1):
    out = {}
    logs = {}
    for name, ff in (("pid", False), ("pid_ff", True)):
        lg = simulate(ff, np.random.default_rng(seed))
        logs[name] = lg
        hold = lg["t"] > 135.0
        settle = lg["t"] < 120.0
        out[f"{name}_rms_hold_error"] = float(np.sqrt(np.mean((lg["z"][hold] - TARGET) ** 2)))
        out[f"{name}_overshoot"] = float(max(0.0, lg["z"][settle].max() - TARGET))
        out[f"{name}_max_speed_cmd"] = float(np.abs(lg["u"]).max())
    return out, logs


def main():
    args = parse_args(__doc__.split("\n")[0])
    m, logs = metrics(args.seed)
    print(f"descent overshoot          PID: {m['pid_overshoot']*100:.1f} cm")
    print(f"RMS depth error in heave   PID: {m['pid_rms_hold_error']*100:.1f} cm   "
          f"PID + heave feedforward: {m['pid_ff_rms_hold_error']*100:.1f} cm")
    print(f"largest speed command: {m['pid_ff_max_speed_cmd']:.2f} m/s (limit {V_MAX} m/s)")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1, 1.4]})
    lp, lf = logs["pid"], logs["pid_ff"]
    ax[0, 0].plot(lp["t"], lp["z"], color="tab:blue")
    ax[0, 0].axhline(TARGET, color="k", ls="--", lw=0.8)
    ax[0, 0].invert_yaxis()
    ax[0, 0].set_ylabel("depth (m)")
    ax[0, 0].set_title("Descent to 20 m (speed-limited)")
    ax[1, 0].plot(lp["t"], lp["u"], color="tab:blue")
    ax[1, 0].set_ylabel("line speed command (m/s)")
    ax[1, 0].set_xlabel("time (s)")
    w = lp["t"] > 125
    ax[0, 1].plot(lp["t"][w], lp["z"][w] - TARGET, color="tab:red", lw=1, label="PID only")
    ax[0, 1].plot(lf["t"][w], lf["z"][w] - TARGET, color="tab:blue", lw=1, label="PID + heave feedforward")
    ax[0, 1].set_ylabel("depth error (m)")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].set_title("Holding depth while the boat heaves")
    ax[1, 1].plot(lp["t"][w], lp["h"][w], color="0.4", lw=1)
    ax[1, 1].set_ylabel("boat heave (m)")
    ax[1, 1].set_xlabel("time (s)")
    fig.suptitle("PID depth control of a winch-lowered payload (simplified kinematic model, simulated)")
    fig.tight_layout()
    finish(fig, "ex04_pid_winch_depth.png", args)


if __name__ == "__main__":
    main()
