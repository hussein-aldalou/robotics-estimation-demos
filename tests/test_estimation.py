"""Unit tests. Run from the repository root with:  python -m unittest discover -s tests -v"""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from estimation_demos import (DiffDriveModel, EKFLocalization, HeadingFilter, KalmanFilter,  # noqa: E402
                              PID, constant_velocity_model, wrap_angle)
from estimation_demos.heading_fusion import heading_from_displacement, probe_heading_std  # noqa: E402


def load_example(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestUtils(unittest.TestCase):
    def test_wrap_angle(self):
        self.assertAlmostEqual(float(wrap_angle(np.deg2rad(181))), np.deg2rad(-179))
        self.assertAlmostEqual(float(wrap_angle(np.deg2rad(-179) - np.deg2rad(179))), np.deg2rad(2))
        a = wrap_angle(np.linspace(-20, 20, 101))
        self.assertTrue(np.all(a >= -np.pi) and np.all(a < np.pi))


class TestKalman(unittest.TestCase):
    def test_static_value_converges_to_mean(self):
        rng = np.random.default_rng(0)
        kf = KalmanFilter(F=[[1]], H=[[1]], Q=[[0]], R=[[1.0]], x0=[0.0], P0=[[100.0]])
        z = 5.0 + rng.normal(0, 1.0, 400)
        for zi in z:
            kf.predict()
            kf.update(zi)
        # with Q = 0 the filter is a running average
        self.assertAlmostEqual(kf.x[0], float(np.mean(z)), delta=0.02)
        self.assertAlmostEqual(kf.P[0, 0], 1.0 / 400, delta=1e-3)

    def test_covariance_stays_symmetric_positive(self):
        F, H, Q, R = constant_velocity_model(0.1, 0.5, 0.5)
        kf = KalmanFilter(F, H, Q, R, x0=[0, 0], P0=np.eye(2))
        rng = np.random.default_rng(1)
        for _ in range(500):
            kf.predict()
            kf.update(rng.normal())
            self.assertTrue(np.allclose(kf.P, kf.P.T))
            self.assertTrue(np.all(np.linalg.eigvalsh(kf.P) > 0))

    def test_example_filter_beats_raw_and_is_consistent(self):
        ex = load_example("ex01_kalman_constant_velocity")
        nees = []
        for seed in range(30):
            m, _ = ex.metrics(seed)
            self.assertLess(m["rmse_kf_position"], 0.6 * m["rmse_raw_position"])
            nees.append(m["nees"])
        # a consistent 2-state filter has average NEES close to 2
        self.assertTrue(1.5 < np.mean(nees) < 2.5, np.mean(nees))


class TestDiffDrive(unittest.TestCase):
    def setUp(self):
        self.m = DiffDriveModel(wheel_radius=0.05, track_width=0.2)

    def test_wheel_body_round_trip(self):
        wl, wr = self.m.body_to_wheels(0.3, 0.8)
        v, w = self.m.wheels_to_body(wl, wr)
        self.assertAlmostEqual(v, 0.3)
        self.assertAlmostEqual(w, 0.8)

    def test_straight_line_and_spin(self):
        p = self.m.step(np.array([0.0, 0.0, np.pi / 2]), 1.0, 0.0, 2.0)
        self.assertTrue(np.allclose(p, [0.0, 2.0, np.pi / 2]))
        p = self.m.step(np.zeros(3), 0.0, 1.0, 0.5)
        self.assertTrue(np.allclose(p, [0.0, 0.0, 0.5]))

    def test_jacobians_match_finite_differences(self):
        pose, v, w, dt, eps = np.array([0.3, -0.2, 0.7]), 0.4, 0.3, 0.1, 1e-6
        J = self.m.jacobian_pose(pose, v, w, dt)
        G = self.m.jacobian_input(pose, v, w, dt)
        for i in range(3):
            d = np.zeros(3); d[i] = eps
            num = (self.m.step(pose + d, v, w, dt) - self.m.step(pose - d, v, w, dt)) / (2 * eps)
            self.assertTrue(np.allclose(J[:, i], num, atol=1e-6))
        num_v = (self.m.step(pose, v + eps, w, dt) - self.m.step(pose, v - eps, w, dt)) / (2 * eps)
        num_w = (self.m.step(pose, v, w + eps, dt) - self.m.step(pose, v, w - eps, dt)) / (2 * eps)
        self.assertTrue(np.allclose(G[:, 0], num_v, atol=1e-6))
        self.assertTrue(np.allclose(G[:, 1], num_w, atol=1e-6))


class TestEKF(unittest.TestCase):
    def test_measurement_jacobian(self):
        pose, lm, eps = np.array([1.0, 2.0, 0.4]), np.array([3.0, -1.0]), 1e-6
        _, H = EKFLocalization.expected_measurement(pose, lm)
        for i in range(3):
            d = np.zeros(3); d[i] = eps
            zp, _ = EKFLocalization.expected_measurement(pose + d, lm)
            zm, _ = EKFLocalization.expected_measurement(pose - d, lm)
            num = zp - zm
            num[1] = wrap_angle(num[1])
            self.assertTrue(np.allclose(H[:, i], num / (2 * eps), atol=1e-5))

    def test_example_ekf_beats_dead_reckoning(self):
        ex = load_example("ex02_ekf_landmark_localization")
        wins = 0
        for seed in range(10):
            m, _ = ex.metrics(seed)
            self.assertLess(m["rmse_ekf"], 0.15)
            wins += m["rmse_ekf"] < m["rmse_dead_reckoning"]
        self.assertGreaterEqual(wins, 9)

    def test_gate_rejects_gross_outlier(self):
        ekf = EKFLocalization(np.zeros(3), np.eye(3) * 0.01, np.eye(2) * 1e-3, np.diag([0.01, 0.01]))
        lm = np.array([2.0, 0.0])
        accepted, nis = ekf.update(np.array([2.0, np.pi / 2]), lm, gate=9.21)  # 99 % for 2 DoF
        self.assertFalse(accepted)
        self.assertGreater(nis, 9.21)
        self.assertTrue(np.allclose(ekf.x, 0.0))


class TestHeading(unittest.TestCase):
    def test_heading_from_displacement(self):
        self.assertAlmostEqual(heading_from_displacement([0, 0], [0, 1]), np.pi / 2)
        self.assertAlmostEqual(heading_from_displacement([1, 1], [0, 1]), np.pi)

    def test_probe_formula_matches_monte_carlo_when_noise_is_small(self):
        ex = load_example("ex05_probe_heading_uncertainty")
        rng = np.random.default_rng(3)
        mc = ex.monte_carlo(0.005, 0.2, rng, n=6000)
        self.assertAlmostEqual(mc, probe_heading_std(0.005, 0.2), delta=0.1 * mc)

    def test_gate_rejects_flipped_heading(self):
        f = HeadingFilter(0.0, np.diag([np.deg2rad(2) ** 2, 1e-6]), 0.01, 1e-4, np.deg2rad(3))
        accepted, _ = f.update(np.pi)
        self.assertFalse(accepted)
        self.assertAlmostEqual(f.x[0], 0.0)
        accepted, _ = f.update(np.deg2rad(2))
        self.assertTrue(accepted)

    def test_example_gating_helps(self):
        ex = load_example("ex03_heading_fusion_gating")
        for seed in range(5):
            m, _ = ex.metrics(seed)
            self.assertLess(m["rms_err_gated_deg"], 5.0)
            self.assertLess(m["rms_err_gated_deg"], m["rms_err_no_gate_deg"])
            self.assertLess(m["rms_err_gated_deg"], m["rms_err_gyro_deg"])
            self.assertLessEqual(m["good_rejected"], 0.05 * m["good_total"])


class TestPID(unittest.TestCase):
    def test_first_order_plant_reaches_setpoint(self):
        pid = PID(kp=2.0, ki=1.0, kd=0.0, dt=0.01, u_min=-1, u_max=1)
        y = 0.0
        for _ in range(3000):
            u = pid.update(1.0, y)
            y += (u - y) * 0.01 / 0.5
        self.assertAlmostEqual(y, 1.0, delta=0.01)

    def test_output_limits_and_anti_windup(self):
        pid = PID(kp=1.0, ki=5.0, kd=0.0, dt=0.01, u_min=-0.3, u_max=0.3)
        for _ in range(1000):
            u = pid.update(10.0, 0.0)   # unreachable setpoint, output saturated
            self.assertLessEqual(u, 0.3)
        self.assertLess(pid.integral, 0.5)   # integrator did not wind up to ~100

    def test_example_feedforward_reduces_heave_error(self):
        ex = load_example("ex04_pid_winch_depth")
        m, _ = ex.metrics(1)
        self.assertLess(m["pid_ff_rms_hold_error"], 0.5 * m["pid_rms_hold_error"])
        self.assertLessEqual(m["pid_ff_max_speed_cmd"], ex.V_MAX + 1e-9)


class TestInputValidation(unittest.TestCase):
    """Edge cases that must fail loudly instead of returning a meaningless number."""

    def test_zero_probe_displacement_is_rejected(self):
        with self.assertRaises(ValueError):
            heading_from_displacement([1.0, 2.0], [1.0, 2.0])

    def test_non_positive_probe_length_is_rejected(self):
        with self.assertRaises(ValueError):
            probe_heading_std(0.01, 0.0)
        with self.assertRaises(ValueError):
            probe_heading_std(0.01, np.array([0.1, -0.2]))
        with self.assertRaises(ValueError):
            probe_heading_std(-0.01, 0.1)

    def test_landmark_at_robot_position_is_rejected(self):
        with self.assertRaises(ValueError):
            EKFLocalization.expected_measurement(np.array([1.0, 1.0, 0.0]), np.array([1.0, 1.0]))

    def test_invalid_time_steps_and_noise(self):
        with self.assertRaises(ValueError):
            constant_velocity_model(0.0, 0.5, 0.5)
        with self.assertRaises(ValueError):
            constant_velocity_model(0.1, 0.5, 0.0)
        with self.assertRaises(ValueError):
            PID(1, 0, 0, dt=0.0)
        f = HeadingFilter(0.0, np.eye(2), 0.01, 1e-4, 0.05)
        with self.assertRaises(ValueError):
            f.predict(0.1, 0.0)
        with self.assertRaises(ValueError):
            HeadingFilter(0.0, np.eye(2), 0.01, 1e-4, 0.0)
        ekf = EKFLocalization(np.zeros(3), np.eye(3), np.eye(2), np.eye(2))
        with self.assertRaises(ValueError):
            ekf.predict(0.1, 0.0, -0.01)


if __name__ == "__main__":
    unittest.main()
