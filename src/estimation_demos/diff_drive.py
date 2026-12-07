"""Differential-drive kinematics."""

from dataclasses import dataclass

import numpy as np

from .utils import wrap_angle


@dataclass
class DiffDriveModel:
    """Unicycle / differential-drive model with pose [x, y, theta].

    wheel_radius and track_width are in metres. Defaults are generic values for a small
    indoor robot, not the parameters of any particular platform.
    """

    wheel_radius: float = 0.045
    track_width: float = 0.17

    # --- wheel <-> body velocities -------------------------------------------------
    def wheels_to_body(self, w_left, w_right):
        """Wheel angular speeds (rad/s) -> forward speed v (m/s) and yaw rate omega (rad/s)."""
        v = self.wheel_radius * (w_right + w_left) / 2.0
        omega = self.wheel_radius * (w_right - w_left) / self.track_width
        return v, omega

    def body_to_wheels(self, v, omega):
        """Inverse of wheels_to_body."""
        w_right = (v + omega * self.track_width / 2.0) / self.wheel_radius
        w_left = (v - omega * self.track_width / 2.0) / self.wheel_radius
        return w_left, w_right

    # --- motion model ---------------------------------------------------------------
    @staticmethod
    def step(pose, v, omega, dt):
        """Propagate the pose by dt with constant v and omega (midpoint heading)."""
        x, y, th = pose
        th_mid = th + 0.5 * omega * dt
        return np.array([
            x + v * dt * np.cos(th_mid),
            y + v * dt * np.sin(th_mid),
            float(wrap_angle(th + omega * dt)),
        ])

    @staticmethod
    def jacobian_pose(pose, v, omega, dt):
        """d(step)/d(pose), used by the EKF covariance prediction."""
        th_mid = pose[2] + 0.5 * omega * dt
        return np.array([
            [1.0, 0.0, -v * dt * np.sin(th_mid)],
            [0.0, 1.0, v * dt * np.cos(th_mid)],
            [0.0, 0.0, 1.0],
        ])

    @staticmethod
    def jacobian_input(pose, v, omega, dt):
        """d(step)/d([v, omega]), maps odometry noise into pose noise."""
        th_mid = pose[2] + 0.5 * omega * dt
        return np.array([
            [dt * np.cos(th_mid), -0.5 * v * dt ** 2 * np.sin(th_mid)],
            [dt * np.sin(th_mid), 0.5 * v * dt ** 2 * np.cos(th_mid)],
            [0.0, dt],
        ])
