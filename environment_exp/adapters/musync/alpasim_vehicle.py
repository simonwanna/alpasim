"""Causal muSync-GS vehicle for AlpaSim's controller service (closed loop with a policy).

Selected through a controller YAML (`dynamics.model: alpasim_vehicle:MuSyncVehicleModel`);
`controller_service.py` puts this folder on the import path. Weather sets the tire
curve exactly as in the offline reproduction (surface.py); the wheel/brake/ABS and
half-car equations follow vehicle.py, stepped forward in time instead of solved
over a whole trajectory.

Differences from the offline model, all forced by closed loop:
- The policy commands acceleration, not brake pressure. A negative lagged demand
  becomes the brake torque that would give that deceleration without slip
  (m |a| R), capped at max_brake_mpa; a positive one becomes drive torque split
  by static axle load. The tire then limits what is achieved.
- Steering exists: lateral forces are GripVehicleModel's linear cornering forces,
  limited by the friction circle of the same mu_eff.
- The planar body (mass, yaw inertia, wheelbase, cornering stiffness) is AlpaSim's
  default vehicle, so the MPC's prediction model still matches. Wheels, brake,
  ABS, CG height and the half-car are muSync's Table S4.
- No low-speed pitch hold rule (B.4 needs the future stop time): the half-car is
  driven by the realized deceleration, so the nose rebounds when the car stops.
- Flat road only; the load transfer uses the previous internal step's
  acceleration (2 ms lag at most).

The rig pose returned to AlpaSim carries heave and pitch: P = planar pose
composed with the body correction about the CG (camera.py), so the renderer sees
the brake dive. body_motion=0 keeps the pose planar.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
from alpasim_controller.grip_vehicle_model import GripVehicleModel
from alpasim_utils.geometry import Pose


def load_sibling(name):
    spec = importlib.util.spec_from_file_location(f"musync_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


surface_model = load_sibling("surface")
camera = load_sibling("camera")
VEHICLE = load_sibling("vehicle").VEHICLE
GRAVITY = 9.81

TELEMETRY = ("time_s", "speed_mps", "accel_mps2", "demand_mps2", "brake_mpa", "slip_front",
             "slip_rear", "abs_front", "abs_rear", "load_front_n", "load_rear_n", "heave_m",
             "pitch_deg", "at_rest")


def quaternion(rotation):
    """Unit quaternion (x, y, z, w) of a proper rotation matrix."""
    w = math.sqrt(max(0.0, 1 + rotation[0, 0] + rotation[1, 1] + rotation[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])) / 2,
                      rotation[2, 1] - rotation[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - rotation[0, 0] + rotation[1, 1] - rotation[2, 2])) / 2,
                      rotation[0, 2] - rotation[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - rotation[0, 0] - rotation[1, 1] + rotation[2, 2])) / 2,
                      rotation[1, 0] - rotation[0, 1])
    return np.array([x, y, z, w])


class MuSyncVehicleModel(GripVehicleModel):
    STOP_SPEED = 0.05  # vehicle.py SOLVER stop_speed
    WHEEL_STEP_FACTOR = 0.5

    def __init__(
        self,
        initial_velocity: np.ndarray,
        initial_yaw_rate: float,
        rain_mm_h: float = 0.0,
        snow_mm_h: float = 0.0,
        snow_accumulation_h: float = 1.0,
        max_brake_mpa: float = 10.0,
        body_motion: float = 1.0,
        telemetry: float = 1.0,
        slip_speed_floor: float = 0.5,
        max_step_s: float = 0.002,
    ):
        if rain_mm_h and snow_mm_h:
            raise ValueError("Give rain_mm_h or snow_mm_h, not both")
        if not (math.isfinite(max_brake_mpa) and max_brake_mpa > 0):
            raise ValueError("max_brake_mpa must be positive")
        if body_motion not in (0.0, 1.0) or telemetry not in (0.0, 1.0):
            raise ValueError("body_motion and telemetry are 0 or 1")
        weather, rate = ("rain", rain_mm_h) if rain_mm_h else ("snow", snow_mm_h) if snow_mm_h else ("dry", 0.0)
        self.surface, self.curve = surface_model.surface(weather, rate, snow_accumulation_h)
        self.max_brake_mpa, self.body_motion = float(max_brake_mpa), bool(body_motion)
        self._omega = None  # Wheel speeds per axle; None until the body state exists.
        self._ax = 0.0
        super().__init__(initial_velocity, initial_yaw_rate, grip_coefficient=self.surface["mu_eff"],
                         slip_speed_floor=slip_speed_floor, max_step_s=max_step_s)
        p, v = self.parameters, VEHICLE
        self.lr = p.l_rig_to_cg  # Rig origin at the rear axle in AlpaSim's model.
        self.lf = p.wheelbase - self.lr
        self.static_share = (self.lr / p.wheelbase, self.lf / p.wheelbase)
        self.pivot = (self.lr, 0.0, v["cg_height"])
        peak_torque = self.max_brake_mpa * v["brake_gain"] * max(v["front_bias"], 1 - v["front_bias"])
        # vehicle.py's wheel stiffness bound with this body's mass.
        self._wheel_stiffness_v = (v["wheel_radius"] ** 2 * self.curve.max_slope() * 1.5 * p.mass * GRAVITY
                                   + peak_torque * v["wheel_radius"]
                                   / (v["abs_release_width"] * self.curve.target_slip)) / v["wheel_inertia"]
        self._time = 0.0
        self._telemetry = None
        if telemetry:
            # The controller runs with its output folder as the working directory.
            self._telemetry = Path("musync-telemetry.csv").open("w")
            self._telemetry.write(",".join(TELEMETRY) + "\n")
        self._settle(self._state[3])
        self._attitude = np.eye(4)  # Body correction already in AlpaSim's trajectory.

    # --- Wheels -----------------------------------------------------------------

    def _settle(self, speed):
        """Free-rolling wheels, half-car at rest, no braking (start and handover)."""
        self._omega = [max(speed, 0.0) / VEHICLE["wheel_radius"]] * 2
        self._car = np.zeros(8)  # (z_s, theta, z_uf, z_ur) and their rates, as vehicle.half_car
        self._at_rest = False
        self._brake_mpa = 0.0
        self._abs = (1.0, 1.0)
        self._ax = 0.0

    def _slip(self, axle, along):
        """Longitudinal slip, positive under traction, in [-1, 1]."""
        rolling = VEHICLE["wheel_radius"] * self._omega[axle]
        return min(max((rolling - along) / max(abs(along), rolling, self.slip_speed_floor), -1.0), 1.0)

    def _longitudinal(self, axle, along, load):
        if self._at_rest:
            return 0.0
        slip = self._slip(axle, along)
        return math.copysign(self.curve(abs(slip)), slip) * load

    def _wheel_torques(self, axle, along):
        """Drive torque and ABS-scaled brake torque on one axle, from the lagged demand."""
        v, demand = VEHICLE, self._state[7]
        torque = self.parameters.mass * abs(demand) * v["wheel_radius"]
        if demand >= 0:
            return torque * self.static_share[axle], 0.0, 1.0
        pressure = min(torque / v["brake_gain"], self.max_brake_mpa)
        self._brake_mpa = pressure
        # Eq. S9 proportional ABS about the target slip, on braking slip.
        braking = max(-self._slip(axle, along), 0.0)
        target, width = self.curve.target_slip, v["abs_release_width"]
        scale = min(max((target * (1 + width) - braking) / (width * target), 0.0), 1.0)
        bias = v["front_bias"] if axle == 0 else 1 - v["front_bias"]
        return 0.0, bias * scale * v["brake_gain"] * pressure, scale

    def _advance_wheels(self, h):
        v = VEHICLE
        alongs = [w[0] for w in self._wheel_velocities(self._state)]
        loads = self.normal_loads
        if self._state[7] >= 0:
            self._brake_mpa = 0.0
        speed = max(min(abs(a) for a in alongs), self.slip_speed_floor)
        substeps = max(1, math.ceil(h * self._wheel_stiffness_v / speed / self.WHEEL_STEP_FACTOR))
        sub = h / substeps
        scales = [1.0, 1.0]
        for _ in range(substeps):
            for axle in (0, 1):
                drive, brake, scales[axle] = self._wheel_torques(axle, alongs[axle])
                force = self._longitudinal(axle, alongs[axle], loads[axle])
                omega = self._omega[axle] + sub * (drive - brake - v["wheel_radius"] * force) / v["wheel_inertia"]
                self._omega[axle] = max(omega, 0.0)
        self._abs = tuple(scales)

    # --- Forces used by GripVehicleModel's body equations ------------------------

    @property
    def normal_loads(self) -> np.ndarray:
        p = self.parameters
        h = VEHICLE["cg_height"]
        front = p.mass * (GRAVITY * self.lr - self._ax * h) / p.wheelbase
        rear = p.mass * (GRAVITY * self.lf + self._ax * h) / p.wheelbase
        return np.array([max(front, 0.0), max(rear, 0.0)])

    def _tire_forces(self, state):
        if self._omega is None:  # Called by the parent constructor: free rolling.
            return np.zeros((2, 2))
        p = self.parameters
        stiffnesses = (2 * p.front_cornering_stiffness, 2 * p.rear_cornering_stiffness)
        forces = []
        for axle, ((along, across), stiffness, load) in enumerate(
            zip(self._wheel_velocities(state), stiffnesses, self.normal_loads)
        ):
            if self._at_rest:
                forces.append((0.0, 0.0))
                continue
            longitudinal = self._longitudinal(axle, along, load)
            lateral = -stiffness * math.atan2(across, max(abs(along), self.slip_speed_floor))
            # Friction circle of the same tire: lateral gets what braking leaves.
            room = math.sqrt(max((self.grip_coefficient * load) ** 2 - longitudinal ** 2, 0.0))
            forces.append((longitudinal, min(max(lateral, -room), room)))
        return np.array(forces)

    # --- Half-car (vehicle.half_car's equations, flat road) ----------------------

    def _car_derivative(self, y, decel):
        v = VEHICLE
        lf, lr = v["cg_to_front"], v["cg_to_rear"]
        zs, th, uf, ur, vs, vth, vuf, vur = y
        Fsf = v["spring_front"] * (zs - uf - lf * th) + v["damper_front"] * (vs - vuf - lf * vth)
        Fsr = v["spring_rear"] * (zs - ur + lr * th) + v["damper_rear"] * (vs - vur + lr * vth)
        static = (v["unsprung_front"] + v["sprung_mass"] * lr / (lf + lr)) * GRAVITY, \
                 (v["unsprung_rear"] + v["sprung_mass"] * lf / (lf + lr)) * GRAVITY
        Ftf = max(-v["tire_stiffness"] * uf, -static[0])
        Ftr = max(-v["tire_stiffness"] * ur, -static[1])
        moment = self.surface["gamma"] * v["sprung_mass"] * v["cg_height"] * decel
        return np.array([vs, vth, vuf, vur, (-Fsf - Fsr) / v["sprung_mass"],
                         (lf * Fsf - lr * Fsr + moment) / v["pitch_inertia"],
                         (Fsf + Ftf) / v["unsprung_front"], (Fsr + Ftr) / v["unsprung_rear"]])

    def _advance_car(self, h, decel):
        y = self._car
        k1 = self._car_derivative(y, decel)
        k2 = self._car_derivative(y + h / 2 * k1, decel)
        k3 = self._car_derivative(y + h / 2 * k2, decel)
        k4 = self._car_derivative(y + h * k3, decel)
        self._car = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    # --- AlpaSim interface ---------------------------------------------------------

    def coerce_dynamic_state(self, v_cg_x, v_cg_y, yaw_rate, longitudinal_acceleration):
        super().coerce_dynamic_state(v_cg_x, v_cg_y, yaw_rate, longitudinal_acceleration)
        # Recorded warmup and handover: AlpaSim's pose is the recorded one again.
        self._settle(v_cg_x)
        self._attitude = np.eye(4)

    def advance(self, u: np.ndarray, dt: float) -> Pose:
        u = np.asarray(u, dtype=float)
        if u.shape != (2,) or not np.isfinite(u).all():
            raise ValueError("control must contain finite steering and acceleration commands")
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        remaining = dt
        while remaining > 0:
            h = min(remaining, self._step_limit(self._state, u))
            if self._at_rest and self._state[7] > 0:
                self._at_rest = False  # The lagged demand asks for drive again.
            if self._at_rest:
                # Held by the brakes: only the actuator lags move.
                derivative = self._derivs(self._state, u)
                self._state[6:] += h * derivative[6:]
            else:
                self._advance_wheels(h)
                midpoint = self._state + 0.5 * h * self._derivs(self._state, u)
                self._state += h * self._derivs(midpoint, u)
                if self._state[7] <= 0 and self._state[3] <= self.STOP_SPEED:
                    # vehicle.py's stop rule; released by a positive command.
                    self._state[3:6] = 0.0
                    self._omega = [0.0, 0.0]
                    self._at_rest = True
            self._ax = 0.0 if self._at_rest else float(self._body_accelerations(self._state)[0])
            self._advance_car(h, max(-self._ax, 0.0))
            self._time += h
            remaining = max(0.0, remaining - h)
        self._update_accelerations()
        if not (np.isfinite(self._state).all() and np.isfinite(self._car).all()):
            raise FloatingPointError("non-finite muSync vehicle state")
        self._write_telemetry()
        return self._relative_pose()

    def _relative_pose(self):
        """Planar motion since reset_origin, with the body correction swapped in."""
        x, y, yaw = self._state[:3]
        planar = np.eye(4)
        planar[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        planar[:2, 3] = [x, y]
        attitude = (camera.body_correction(self._car[0], self._car[1], self.pivot)
                    if self.body_motion else np.eye(4))
        relative = np.linalg.inv(self._attitude) @ planar @ attitude
        self._attitude = attitude
        return Pose(relative[:3, 3].astype(np.float32), quaternion(relative[:3, :3]).astype(np.float32))

    def _write_telemetry(self):
        if self._telemetry is None:
            return
        alongs = [w[0] for w in self._wheel_velocities(self._state)]
        loads = self.normal_loads
        row = (self._time, self._state[3], self._ax, self._state[7], self._brake_mpa,
               self._slip(0, alongs[0]), self._slip(1, alongs[1]), *self._abs, *loads,
               self._car[0], math.degrees(self._car[1]), int(self._at_rest))
        self._telemetry.write(",".join(f"{value:.6g}" for value in row) + "\n")
        self._telemetry.flush()
