"""Gyro + visual heading fusion with innovation gating.

Problem this illustrates: a vision system gives an absolute heading, but sometimes the answer
is wrong (for a nearly symmetric object the estimator can pick the pose turned by 180 deg, or a
badly wrong hypothesis). A gyro gives a smooth relative heading but drifts because of bias.
A small Kalman filter can use both and refuse visual measurements that disagree too much with
the gyro-propagated prediction.
"""

import numpy as np

from .utils import joseph_update, wrap_angle

CHI2_1DOF_99 = 6.635  # 99 % point of the chi-square distribution with 1 degree of freedom


class HeadingFilter:
    """Two-state Kalman filter: x = [heading psi (rad), gyro bias b (rad/s)].

    Prediction:  psi[k+1] = psi[k] + (omega_meas - b) dt,   b[k+1] = b[k] + random walk
    Measurement: z = psi + noise  (absolute visual heading)
    """

    def __init__(self, psi0, P0, gyro_noise_std, bias_walk_std, visual_std,
                 gate=CHI2_1DOF_99):
        if min(gyro_noise_std, bias_walk_std) < 0 or visual_std <= 0:
            raise ValueError("noise standard deviations must be non-negative (visual_std positive)")
        self.x = np.array([float(psi0), 0.0])
        self.P = np.asarray(P0, dtype=float).copy()
        self.gyro_noise_std = gyro_noise_std    # rad/s, white noise on the rate
        self.bias_walk_std = bias_walk_std      # rad/s/sqrt(s), bias random walk
        self.R = np.array([[visual_std ** 2]])
        self.gate = gate                        # None disables gating
        self.H = np.array([[1.0, 0.0]])

    def predict(self, omega_meas, dt):
        if dt <= 0:
            raise ValueError("dt must be positive")
        F = np.array([[1.0, -dt], [0.0, 1.0]])
        self.x = np.array([float(wrap_angle(self.x[0] + (omega_meas - self.x[1]) * dt)),
                           self.x[1]])
        Q = np.diag([(self.gyro_noise_std * dt) ** 2, (self.bias_walk_std ** 2) * dt])
        self.P = F @ self.P @ F.T + Q

    def update(self, z_heading):
        """Returns (accepted, nis). Rejected measurements leave the state unchanged."""
        y = float(wrap_angle(z_heading - self.x[0]))
        S = (self.H @ self.P @ self.H.T + self.R).item()
        nis = y * y / S
        if self.gate is not None and nis > self.gate:
            return False, nis
        K = (self.P @ self.H.T) / S
        self.x = self.x + (K * y).reshape(-1)
        self.x[0] = wrap_angle(self.x[0])
        self.P = joseph_update(self.P, K, self.H, self.R)
        return True, nis


def heading_from_displacement(p_before, p_after, min_distance=1e-6):
    """Heading of a short straight move, from two observed positions (rad).

    An external observer sees the robot at p_before, the robot drives a short distance
    forward, and the observer sees it at p_after. The direction of travel is the heading.
    """
    d = np.asarray(p_after, dtype=float) - np.asarray(p_before, dtype=float)
    if np.hypot(d[0], d[1]) < min_distance:
        raise ValueError("probe displacement is (almost) zero, so the heading is undefined")
    return float(np.arctan2(d[1], d[0]))


def probe_heading_std(position_std, probe_distance):
    """First-order standard deviation (rad) of heading_from_displacement.

    Each observed position has independent noise with std position_std in x and y.
    The displacement then has noise std sqrt(2)*position_std perpendicular to the motion,
    and for small angles the heading error is that lateral error divided by the distance.
    """
    position_std = np.asarray(position_std, dtype=float)
    probe_distance = np.asarray(probe_distance, dtype=float)
    if np.any(probe_distance <= 0):
        raise ValueError("probe_distance must be positive")
    if np.any(position_std < 0):
        raise ValueError("position_std must not be negative")
    return np.sqrt(2.0) * position_std / probe_distance
