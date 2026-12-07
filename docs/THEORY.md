# Theory notes

Plain explanations of each example, written so I can explain and modify the code.
Notation: x state, P state covariance, z measurement, F/H model matrices, Q process noise,
R measurement noise, k time step.

---

## 1. Linear Kalman filter (`kalman.py`, example 1)

**Model**

    x[k+1] = F x[k] + w,   w ~ N(0, Q)      (how the state moves)
    z[k]   = H x[k] + v,   v ~ N(0, R)      (what the sensor sees)

**Predict** - move the estimate forward and grow its uncertainty:

    x⁻ = F x
    P⁻ = F P Fᵀ + Q

**Update** - compare with the measurement:

    y = z − H x⁻             innovation (measurement surprise)
    S = H P⁻ Hᵀ + R           how big y is expected to be
    K = P⁻ Hᵀ S⁻¹             Kalman gain
    x = x⁻ + K y
    P = (I − K H) P⁻ (I − K H)ᵀ + K R Kᵀ     (Joseph form, stays symmetric)

**How to explain K.** K weighs the model against the sensor. If R is large (bad sensor) K is
small and the filter trusts its prediction. If P is large (uncertain prediction) K is large and
the filter follows the measurement.

**Constant-velocity model.** State [position, velocity], dt time step:

    F = [[1, dt], [0, 1]]    H = [1, 0]
    Q = σa² · G Gᵀ,  G = [dt²/2, dt]ᵀ

This is the **discrete white-noise acceleration** model: the acceleration is a random value
(standard deviation σa in m/s²) that stays constant during one step and is independent between
steps. It is not the same as discretising **continuous** white acceleration with spectral density
q (units m²/s³), which gives Q = q [[dt³/3, dt²/2], [dt²/2, dt]]. Example 1 generates its data with
the discrete model, so filter and data match. Initialisation: the filter starts from the first
measurement and then predicts/updates from the second one, so no measurement is used twice.

Velocity is never measured. It is estimated because F links it to how position changes.

**Consistency check (NEES).** e = x_true − x̂. NEES = eᵀ P⁻¹ e. If the filter's P is honest,
NEES follows a chi-square distribution with n degrees of freedom, so its average is n (here 2).
Average ≫ n: the filter is over-confident (Q or R too small). Average ≪ n: too cautious.

**Questions I should be able to answer**
* What happens if Q = 0? The filter becomes a running average and stops following changes.
* Why `np.linalg.solve` instead of `inv`? Same result, better numerically.

---

## 2. Differential drive and EKF localisation (`diff_drive.py`, `ekf_localization.py`, example 2)

**Wheel kinematics** (r wheel radius, b track width):

    v = r (ωR + ωL) / 2          ω = r (ωR − ωL) / b

**Motion model** (pose [x, y, θ], midpoint heading θm = θ + ω dt / 2):

    x' = x + v dt cos θm
    y' = y + v dt sin θm
    θ' = θ + ω dt

This is non-linear (cos, sin of θ), so the **EKF** linearises it with Jacobians:

    Fx = ∂f/∂pose = [[1, 0, −v dt sin θm], [0, 1, v dt cos θm], [0, 0, 1]]
    Fu = ∂f/∂[v, ω]  maps odometry noise M into pose noise
    P⁻ = Fx P Fxᵀ + Fu M Fuᵀ

**Range-bearing measurement** to a landmark at (lx, ly), with dx = lx − x, dy = ly − y, q = dx² + dy²:

    r = √q          φ = atan2(dy, dx) − θ
    H = [[−dx/√q, −dy/√q, 0], [dy/q, −dx/q, −1]]

**Angle wrapping.** Every angle difference (innovation, heading error) is wrapped to [−π, π).
Without it, a robot at 179° seeing 181° gets an error of −358° instead of 2°.

**Checks in the tests.** Both Jacobians are compared with finite differences. This catches most
EKF bugs (wrong sign, missing term).

---

## 3. Gyro + visual heading fusion with gating (`heading_fusion.py`, example 3)

**State** [ψ heading, b gyro bias]. The gyro measures ωm = ω + b + noise.

    ψ[k+1] = ψ[k] + (ωm − b) dt          b[k+1] = b[k] + small random walk
    F = [[1, −dt], [0, 1]]

The visual system measures ψ directly (H = [1, 0]). Because ψ and b are coupled through F, every
accepted visual heading also corrects the bias estimate - that is why the bias converges to
1.21 °/s although it is never measured.

**Innovation gating.** Before using a measurement:

    y = wrap(z − ψ̂)     S = H P Hᵀ + R     NIS = y² / S

If the model is right, NIS follows chi-square with 1 degree of freedom, so NIS > 6.63 happens
only 1 % of the time by chance. A measurement above the threshold is far more likely wrong than
unlucky, so it is rejected and the gyro prediction is kept.

**Why this matters on real robots.** A markerless pose estimator can return a pose rotated by
180° for a nearly symmetric object with a high score. Projected yaw can look plausible while the
full 3-D pose is wrong. An independent sensor (IMU) and a consistency test stop the robot from
acting on it. Trade-off: if the filter's own uncertainty is too small, gating can also reject
good measurements after a real fast change (here 1 of 150).

---

## 4. Heading from a short forward probe (example 5)

An observer sees the robot at p0, the robot drives distance d straight, the observer sees p1:

    ψ = atan2(p1y − p0y, p1x − p0x)

Each position has noise σp in x and y. The displacement error perpendicular to the motion has
std √2·σp, and for small angles

    σψ ≈ √2 · σp / d    (radians)

Example: σp = 10 mm, d = 0.08 m → σψ ≈ 10°. To halve the heading error, double the probe length
or halve the position noise (e.g. by averaging several frames before and after the move).
The formula is first-order: when σp is not much smaller than d, the real error is larger
(see the table printed by example 5).

---

## 5. PID depth control with heave feedforward (`pid.py`, example 4)

    u = Kp e + Ki ∫e dt − Kd d(measurement)/dt + feedforward,   e = setpoint − measurement

* **Derivative on measurement** avoids a spike when the setpoint changes; it is low-pass
  filtered because differentiating a noisy depth sensor amplifies noise.
* **Saturation** at the line-speed limit (0.3 m/s here).
* **Anti-windup**: while the output is saturated in the direction of the error, the integral
  stops growing. Otherwise it would build up during the long descent and cause overshoot.

**Feedforward.** Payload depth z = L − h (L line paid out, h boat heave). If the boat rises at
ḣ, the payload rises too, unless the winch pays out at the same rate. Adding the measured ḣ to
the command cancels most of the disturbance before any depth error appears. The PID then only
corrects what is left, mostly caused by the winch lag. This is the basic idea of active heave
compensation. In the example it cuts the RMS depth error from 18 cm to 6 cm.

**Not modelled:** tether elasticity (spring-mass resonance), hydrodynamic drag and added mass,
current, sensor delay. Each would change the tuning.
