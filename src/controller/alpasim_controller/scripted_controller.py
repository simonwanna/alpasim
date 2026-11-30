# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Fixed brake/steer inputs; policy trajectories intentionally do not control ego."""

import math

import numpy as np
from alpasim_controller.mpc_controller import (
    ControllerInput,
    ControllerOutput,
    MPCController,
    ScriptedControlConfig,
)


class ScriptedController(MPCController):
    def __init__(self, config: ScriptedControlConfig, dt_mpc: float):
        if not config.enabled:
            raise ValueError("Scripted control requires explicit enabled: true")
        if not math.isfinite(dt_mpc) or dt_mpc < 0.001:
            raise ValueError("Scripted control dt_mpc must be finite and >= 0.001 s")
        if (
            not math.isfinite(config.steering_angle_rad)
            or abs(config.steering_angle_rad) > 0.6
        ):
            raise ValueError("Scripted steering must be finite and within +/-0.6 rad")
        if (
            not math.isfinite(config.acceleration_mps2)
            or not -15 <= config.acceleration_mps2 <= 0
        ):
            raise ValueError("Scripted braking must be finite and in [-15, 0] m/s^2")
        self._dt_mpc = dt_mpc
        self._control = np.array([config.steering_angle_rad, config.acceleration_mps2])

    @property
    def name(self) -> str:
        return "scripted-brake-turn"

    def compute_control(self, input: ControllerInput) -> ControllerOutput:
        return ControllerOutput(self._control.copy(), 0.0, "scripted-brake-turn")
