# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Select simulated vehicle dynamics from trusted experiment configuration."""

from dataclasses import dataclass, field
from importlib import import_module

import numpy as np
from alpasim_controller.vehicle_model import VehicleModel


@dataclass
class DynamicsConfig:
    """An importable VehicleModel subclass and its extra constructor parameters.

    This selects the simulated vehicle only, not the MPC prediction model.
    Configuration is trusted Python code selection, like controller plugins.
    """

    model: str = "alpasim_controller.vehicle_model:VehicleModel"
    parameters: dict[str, float] = field(default_factory=dict)


def create_vehicle_model(
    config: DynamicsConfig,
    initial_velocity: np.ndarray,
    initial_yaw_rate: float,
) -> VehicleModel:
    module_name, separator, class_name = config.model.partition(":")
    if not separator or not module_name or not class_name.isidentifier():
        raise ValueError("dynamics.model must have the form 'python.module:ClassName'")
    model_class = getattr(import_module(module_name), class_name)
    if not isinstance(model_class, type) or not issubclass(model_class, VehicleModel):
        raise TypeError("dynamics.model must select a VehicleModel subclass")
    if {"initial_velocity", "initial_yaw_rate"} & config.parameters.keys():
        raise ValueError(
            "dynamics.parameters cannot override the initial vehicle state"
        )
    return model_class(
        initial_velocity=initial_velocity,
        initial_yaw_rate=initial_yaw_rate,
        **config.parameters,
    )
