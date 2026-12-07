# Robotics estimation and control demos

Small Python demonstrations of state estimation and control methods I use or study:
a linear Kalman filter, an EKF for a differential-drive robot, gyro + visual heading fusion
with outlier rejection, the accuracy of a heading taken from a short forward move, and PID
depth control of a winch-lowered payload.

> **What this repository is.** Educational code created with AI-assisted coding in December 2026
> to study and explain these methods. It is **not** code from my internship at Hochschule Zittau/Görlitz,
> my senior design project or my unpublished research at the University of Sharjah, and all
> data are simulated. Examples 3 and 5 are motivated by a problem I met on real robots (an
> ambiguous visual orientation estimate checked against an IMU), but they reproduce the idea,
> not the original system.

## Contents

| Example | Method | What it shows |
|---|---|---|
| `ex01_kalman_constant_velocity.py` | Linear Kalman filter | Estimating velocity that is never measured; filter consistency (NEES) |
| `ex02_ekf_landmark_localization.py` | EKF, differential-drive kinematics | Odometry drift corrected with range-bearing landmarks; ±3σ bounds |
| `ex03_heading_fusion_gating.py` | 2-state KF (heading + gyro bias), chi-square gating | Rejecting wrong visual headings (e.g. 180° flips) using the gyro prediction |
| `ex05_probe_heading_uncertainty.py` | Error propagation, Monte Carlo | Heading from a short forward move: σψ ≈ √2·σp / d |
| `ex04_pid_winch_depth.py` | PID with anti-windup, feedforward | Holding a payload at 20 m while the boat heaves |

```
robotics-estimation-demos/
├── src/estimation_demos/   library: kalman.py, diff_drive.py, ekf_localization.py,
│                           heading_fusion.py, pid.py, utils.py
├── examples/               runnable scripts (one per method)
├── tests/                  unit tests (unittest, no extra dependencies)
├── figures/                PNGs produced by the examples
└── docs/THEORY.md          the equations behind each example
```

## Installation

Python 3.9 or newer.

```bash
git clone https://github.com/hussein-aldalou/robotics-estimation-demos.git
cd robotics-estimation-demos
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies: `numpy`, `matplotlib`. No ROS installation is needed.

## Usage

```bash
python examples/ex01_kalman_constant_velocity.py          # prints metrics, saves figures/ex01_...png
python examples/ex03_heading_fusion_gating.py --show      # also opens the plot window
python examples/ex02_ekf_landmark_localization.py --seed 7 --no-save
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The 21 tests check angle wrapping, Kalman filter convergence and covariance symmetry, filter
consistency (average NEES ≈ 2), the motion and measurement Jacobians against finite differences,
outlier gating, the probe-heading formula against Monte Carlo, PID limits and anti-windup, and the
headline result of each example over several random seeds, and that invalid inputs (zero probe
displacement, a landmark at the robot position, non-positive time steps or noise values) raise an error.
Tested with Python 3.12.10, numpy 2.5.5 and matplotlib 3.11.2; the GitHub Actions workflow in
`.github/workflows/tests.yml` runs the tests on every push.

## Example results (seed 1, simulated)

| Example | Result |
|---|---|
| 1 Kalman filter | Position RMSE 0.45 m raw → 0.148 m filtered; velocity RMSE 0.18 m/s without measuring it; average NEES 1.92 over 100 runs |
| 2 EKF | Position RMSE 0.135 m odometry only → 0.037 m with landmarks; heading RMSE 1.2° |
| 3 Heading fusion | RMS heading error: gyro only 62°, KF without gating 20.5°, KF with gating 1.2°; 29/29 wrong measurements rejected, 1/150 good ones rejected; gyro bias estimated as 1.21 °/s (true 1.20) |
| 4 PID depth | RMS depth error under 0.25 m heave: 18 cm PID only, 6 cm with heave-rate feedforward |
| 5 Probe heading | Formula and Monte Carlo agree when σp ≪ d (e.g. σp = 5 mm, d = 0.2 m: 2.0° both); the formula underestimates when the probe is short compared with the noise |

![Heading fusion](figures/ex03_heading_fusion_gating.png)
![EKF localisation](figures/ex02_ekf_landmark_localization.png)

## Limitations

* All data are simulated with simple noise models (Gaussian noise, constant gyro bias).
* Example 4 is a kinematic model: rigid line, no tether stretch, drag, added mass or current.
  It is a teaching example, not a model of any real winch.
* The EKF assumes known landmark positions and known data association.
* Nothing here has been run on hardware.

## Development and purpose

This educational repository was created with AI-assisted coding in December 2026 to support my study
of robotics, state estimation and control. The examples use synthetic data and are separate from my
internship and university research projects.

Maintainer: Hussein Aldalou, Mechanical Engineering, University of Sharjah.
[LinkedIn](https://www.linkedin.com/in/hussein-aldalou)

## Licence

MIT - see [LICENSE](LICENSE).
