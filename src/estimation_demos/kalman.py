"""Linear Kalman filter."""

import numpy as np

from .utils import joseph_update


class KalmanFilter:
    """Discrete linear Kalman filter.

    Model:
        x[k+1] = F x[k] + B u[k] + w,   w ~ N(0, Q)
        z[k]   = H x[k] + v,            v ~ N(0, R)
    """

    def __init__(self, F, H, Q, R, x0, P0, B=None):
        self.F = np.atleast_2d(np.asarray(F, dtype=float))
        self.H = np.atleast_2d(np.asarray(H, dtype=float))
        self.Q = np.atleast_2d(np.asarray(Q, dtype=float))
        self.R = np.atleast_2d(np.asarray(R, dtype=float))
        self.B = None if B is None else np.atleast_2d(np.asarray(B, dtype=float))
        self.x = np.asarray(x0, dtype=float).reshape(-1)
        self.P = np.atleast_2d(np.asarray(P0, dtype=float))

    def predict(self, u=None):
        """Propagate the state and its covariance one step."""
        self.x = self.F @ self.x
        if self.B is not None and u is not None:
            self.x = self.x + self.B @ np.atleast_1d(u)
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z):
        """Correct with measurement z. Returns (innovation, innovation covariance)."""
        z = np.atleast_1d(np.asarray(z, dtype=float))
        y = z - self.H @ self.x                      # innovation
        S = self.H @ self.P @ self.H.T + self.R      # innovation covariance
        K = np.linalg.solve(S, self.H @ self.P).T    # K = P H^T S^-1 (S is symmetric)
        self.x = self.x + K @ y
        self.P = joseph_update(self.P, K, self.H, self.R)
        return y, S


def constant_velocity_model(dt, accel_std, meas_std):
    """1-D constant-velocity model with a position measurement.

    State x = [position, velocity]. Process noise model: "discrete white-noise
    acceleration" - the acceleration is a random value with standard deviation
    accel_std (m/s^2) that stays constant during each step and is independent between
    steps. That gives Q = accel_std^2 * G G^T with G = [dt^2/2, dt]^T.
    (The exact discretisation of CONTINUOUS white acceleration with spectral density q
    is different: Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]].) The simulated data in
    example 1 are generated with the same discrete model, so filter and data match.
    meas_std is in metres.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    if accel_std < 0 or meas_std <= 0:
        raise ValueError("accel_std must be >= 0 and meas_std > 0")
    F = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    G = np.array([[0.5 * dt ** 2], [dt]])
    Q = (accel_std ** 2) * (G @ G.T)
    R = np.array([[meas_std ** 2]])
    return F, H, Q, R
