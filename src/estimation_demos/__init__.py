"""Small, self-contained state-estimation and control demonstrations.

Written from scratch in December 2026 as learning material. They are not code from any
internship, university project or unpublished research.
"""

from .utils import wrap_angle
from .kalman import KalmanFilter, constant_velocity_model
from .diff_drive import DiffDriveModel
from .ekf_localization import EKFLocalization
from .heading_fusion import HeadingFilter, heading_from_displacement
from .pid import PID

__all__ = [
    "wrap_angle",
    "KalmanFilter",
    "constant_velocity_model",
    "DiffDriveModel",
    "EKFLocalization",
    "HeadingFilter",
    "heading_from_displacement",
    "PID",
]
