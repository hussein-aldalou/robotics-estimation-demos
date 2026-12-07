"""Shared helpers."""

import numpy as np


def wrap_angle(angle):
    """Wrap an angle (rad) to the interval [-pi, pi).

    Works on scalars and numpy arrays. Use it on every angle difference: subtracting
    179 deg from -179 deg must give 2 deg, not -358 deg.
    """
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def joseph_update(P, K, H, R):
    """Covariance update in Joseph form: (I - KH) P (I - KH)^T + K R K^T.

    Algebraically equal to (I - KH) P, but it stays symmetric and positive
    semi-definite when K is slightly off because of rounding.
    """
    n = P.shape[0]
    A = np.eye(n) - K @ H
    P_new = A @ P @ A.T + K @ R @ K.T
    return 0.5 * (P_new + P_new.T)
