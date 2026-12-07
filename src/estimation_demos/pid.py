"""Discrete PID controller with output limits and anti-windup."""


class PID:
    """PID controller.

    * Derivative acts on the measurement (not the error) so a setpoint step does not
      produce a derivative kick. It is low-pass filtered with time constant d_tau.
    * Output is clamped to [u_min, u_max].
    * Anti-windup by conditional integration: the integrator stops growing while the
      output is saturated in the same direction as the error.
    """

    def __init__(self, kp, ki, kd, dt, u_min=-float("inf"), u_max=float("inf"), d_tau=0.0):
        if dt <= 0:
            raise ValueError("dt must be positive")
        if u_min >= u_max:
            raise ValueError("u_min must be smaller than u_max")
        self.kp, self.ki, self.kd = kp, ki, kd
        self.dt = dt
        self.u_min, self.u_max = u_min, u_max
        self.d_tau = d_tau
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_meas = None
        self.d_filt = 0.0

    def update(self, setpoint, measurement, feedforward=0.0):
        error = setpoint - measurement

        # derivative on measurement, first-order filtered
        if self.prev_meas is None:
            d_raw = 0.0
        else:
            d_raw = -(measurement - self.prev_meas) / self.dt
        self.prev_meas = measurement
        alpha = self.dt / (self.d_tau + self.dt) if self.d_tau > 0 else 1.0
        self.d_filt += alpha * (d_raw - self.d_filt)

        u_unsat = (self.kp * error + self.ki * (self.integral + error * self.dt)
                   + self.kd * self.d_filt + feedforward)
        u = min(max(u_unsat, self.u_min), self.u_max)

        saturated_high = u_unsat > self.u_max and error > 0
        saturated_low = u_unsat < self.u_min and error < 0
        if not (saturated_high or saturated_low):
            self.integral += error * self.dt
        return u
