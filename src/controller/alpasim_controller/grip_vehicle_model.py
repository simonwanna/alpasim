# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Experimental flat-road bicycle model with axle friction-circle saturation.

Static axle loads, linear slip-angle tire forces, no wheel-speed/ABS, load
transfer, suspension or collision model. This is a sensitivity-test model, not
a calibrated wet-road tire model. Steering and acceleration-command lags match
the original model. State[7] is the lagged acceleration *demand*, while the
accelerations property reports realized CG acceleration in body coordinates.
"""

import math

import numpy as np
from alpasim_controller.vehicle_model import VehicleModel
from alpasim_utils.geometry import Pose


class GripVehicleModel(VehicleModel):
    GRAVITY = 9.81
    BRAKE_SPEED_FLOOR = 0.1  # Smooth braking to rest without commanding reverse.

    def __init__(
        self,
        initial_velocity: np.ndarray,
        initial_yaw_rate: float,
        grip_coefficient: float = 0.9,
        slip_speed_floor: float = 0.5,
        max_step_s: float = 0.002,
    ):
        initial_velocity = np.asarray(initial_velocity, dtype=float)
        if initial_velocity.shape != (2,) or not np.isfinite(initial_velocity).all():
            raise ValueError("initial_velocity must contain two finite values")
        if not math.isfinite(initial_yaw_rate):
            raise ValueError("initial_yaw_rate must be finite")
        if not math.isfinite(grip_coefficient) or grip_coefficient < 0:
            raise ValueError("grip_coefficient must be finite and nonnegative")
        if not math.isfinite(slip_speed_floor) or slip_speed_floor <= 0:
            raise ValueError("slip_speed_floor must be finite and positive")
        if not math.isfinite(max_step_s) or not 0 < max_step_s <= 0.01:
            raise ValueError("max_step_s must be in (0, 0.01]")
        super().__init__(initial_velocity, initial_yaw_rate)
        self.grip_coefficient = float(grip_coefficient)
        self.slip_speed_floor = float(slip_speed_floor)
        self.max_step_s = float(max_step_s)
        # The RPC supplies rig velocity; internal velocities are at the CG.
        self._state[4] += self.parameters.l_rig_to_cg * initial_yaw_rate
        self._update_accelerations()

    @property
    def normal_loads(self) -> np.ndarray:
        p = self.parameters
        front_fraction = p.l_rig_to_cg / p.wheelbase
        return p.mass * self.GRAVITY * np.array([front_fraction, 1 - front_fraction])

    @property
    def tire_forces(self) -> np.ndarray:
        """Realized [longitudinal, lateral] force per axle in its tire frame."""
        return self._tire_forces(self._state)

    def _wheel_velocities(self, state):
        p = self.parameters
        vx, vy, yaw_rate, steering = state[3:7]
        front_vy = vy + (p.wheelbase - p.l_rig_to_cg) * yaw_rate
        c, s = math.cos(steering), math.sin(steering)
        return (
            (vx * c + front_vy * s, front_vy * c - vx * s),
            (vx, vy - p.l_rig_to_cg * yaw_rate),
        )

    def _tire_forces(self, state):
        p = self.parameters
        # Original equations use 2*C per axle; preserve their small-slip slope.
        stiffnesses = (2 * p.front_cornering_stiffness, 2 * p.rear_cornering_stiffness)
        forces = []
        for (along, across), stiffness, load in zip(
            self._wheel_velocities(state), stiffnesses, self.normal_loads
        ):
            slip_angle = math.atan2(across, max(abs(along), self.slip_speed_floor))
            lateral = -stiffness * slip_angle
            # Approximate drive/brake distribution by static axle weight share.
            longitudinal = state[7] * load / self.GRAVITY
            if state[7] < 0:
                # A brake opposes rolling motion, including during a slide/spin.
                longitudinal *= max(-1.0, min(1.0, along / self.BRAKE_SPEED_FLOOR))
            demand = math.hypot(longitudinal, lateral)
            limit = self.grip_coefficient * load
            scale = min(1.0, limit / demand) if demand > 0 else 1.0
            forces.append((longitudinal * scale, lateral * scale))
        return np.array(forces)

    def _body_accelerations(self, state):
        front, rear = self._tire_forces(state)
        c, s = math.cos(state[6]), math.sin(state[6])
        front_x = front[0] * c - front[1] * s
        front_y = front[0] * s + front[1] * c
        p = self.parameters
        lf = p.wheelbase - p.l_rig_to_cg
        return np.array(
            [
                (front_x + rear[0]) / p.mass,
                (front_y + rear[1]) / p.mass,
                (lf * front_y - p.l_rig_to_cg * rear[1]) / p.inertia,
            ]
        )

    def _derivs(self, state, u):
        p = self.parameters
        yaw, vx, vy, yaw_rate, steering, demand = state[2:]
        ax, ay, yaw_acceleration = self._body_accelerations(state)
        vy_rig = vy - p.l_rig_to_cg * yaw_rate
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array(
            [
                vx * c - vy_rig * s,
                vx * s + vy_rig * c,
                yaw_rate,
                ax + yaw_rate * vy,
                ay - yaw_rate * vx,
                yaw_acceleration,
                (u[0] - steering) / p.steering_time_constant,
                (u[1] - demand) / p.acceleration_time_constant,
            ]
        )

    def _step_limit(self, state, u):
        """Resolve the stiff low-speed tire response instead of imposing no slip."""
        p = self.parameters
        lf, lr = p.wheelbase - p.l_rig_to_cg, p.l_rig_to_cg
        cf, cr = 2 * p.front_cornering_stiffness, 2 * p.rear_cornering_stiffness
        speed = max(
            self.slip_speed_floor, min(abs(v[0]) for v in self._wheel_velocities(state))
        )
        # Conservative rate bound for linearized lateral/yaw relaxation plus
        # low-speed braking and actuator lags. Convergence is tested separately.
        rate = ((cf + cr) / p.mass + (cf * lf**2 + cr * lr**2) / p.inertia) / speed
        rate += max(abs(state[7]), abs(u[1])) / self.BRAKE_SPEED_FLOOR
        rate += (
            1 / p.steering_time_constant
            + 1 / p.acceleration_time_constant
            + abs(state[5])
        )
        return min(self.max_step_s, 0.5 / rate)

    def _update_accelerations(self):
        self._accelerations = self._body_accelerations(self._state)

    def coerce_dynamic_state(self, v_cg_x, v_cg_y, yaw_rate, longitudinal_acceleration):
        values = (v_cg_x, v_cg_y, yaw_rate, longitudinal_acceleration)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("coerced state must be finite")
        super().coerce_dynamic_state(*values)
        self._update_accelerations()

    def advance(self, u: np.ndarray, dt: float) -> Pose:
        u = np.asarray(u, dtype=float)
        if u.shape != (2,) or not np.isfinite(u).all():
            raise ValueError(
                "control must contain finite steering and acceleration commands"
            )
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        remaining = dt
        while remaining > 0:
            h = min(remaining, self._step_limit(self._state, u))
            midpoint = self._state + 0.5 * h * self._derivs(self._state, u)
            self._state += h * self._derivs(midpoint, u)
            remaining = max(0.0, remaining - h)
        # No vx clamp: the body can turn relative to its direction of travel.
        # Braking is dissipative and tapers to zero near rest rather than reverse.
        self._update_accelerations()
        if not np.isfinite(self._state).all():
            raise FloatingPointError("non-finite grip-model state")
        return Pose(
            np.array([self._state[0], self._state[1], 0], dtype=np.float32),
            np.array(
                [0, 0, math.sin(self._state[2] / 2), math.cos(self._state[2] / 2)],
                dtype=np.float32,
            ),
        )
