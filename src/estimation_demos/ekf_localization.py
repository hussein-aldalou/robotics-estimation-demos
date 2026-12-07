"""EKF localisation of a differential-drive robot with known landmarks."""

import numpy as np

from .diff_drive import DiffDriveModel
from .utils import joseph_update, wrap_angle


class EKFLocalization:
    """Extended Kalman filter for pose [x, y, theta].

    Prediction uses odometry (v, omega) with noise covariance M.
    Correction uses range-bearing measurements to landmarks at known positions,
    with noise covariance R = diag(range_std^2, bearing_std^2).
    """

    def __init__(self, x0, P0, M, R, model=None):
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.asarray(P0, dtype=float).copy()
        self.M = np.asarray(M, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.model = model or DiffDriveModel()

    def predict(self, v, omega, dt):
        if dt <= 0:
            raise ValueError("dt must be positive")
        F = self.model.jacobian_pose(self.x, v, omega, dt)
        G = self.model.jacobian_input(self.x, v, omega, dt)
        self.x = self.model.step(self.x, v, omega, dt)
        self.P = F @ self.P @ F.T + G @ self.M @ G.T
        return self.x

    @staticmethod
    def expected_measurement(pose, landmark):
        """Predicted range and bearing from pose to landmark, plus the Jacobian H."""
        dx = landmark[0] - pose[0]
        dy = landmark[1] - pose[1]
        q = dx * dx + dy * dy
        if q < 1e-12:
            raise ValueError("landmark is at the robot position: range-bearing Jacobian is singular")
        r = np.sqrt(q)
        z_hat = np.array([r, float(wrap_angle(np.arctan2(dy, dx) - pose[2]))])
        H = np.array([
            [-dx / r, -dy / r, 0.0],
            [dy / q, -dx / q, -1.0],
        ])
        return z_hat, H

    def update(self, z, landmark, gate=None):
        """Correct with one range-bearing measurement.

        If gate is given (a chi-square threshold for 2 degrees of freedom), measurements
        whose normalised innovation squared exceeds it are rejected.
        Returns (accepted, nis).
        """
        z_hat, H = self.expected_measurement(self.x, landmark)
        y = np.asarray(z, dtype=float) - z_hat
        y[1] = wrap_angle(y[1])
        S = H @ self.P @ H.T + self.R
        nis = float(y @ np.linalg.solve(S, y))
        if gate is not None and nis > gate:
            return False, nis
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ y
        self.x[2] = wrap_angle(self.x[2])
        self.P = joseph_update(self.P, K, H, self.R)
        return True, nis
