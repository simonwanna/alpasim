"""muSync-GS vehicle response: wheel/brake/ABS longitudinal model and 4-DOF half-car.

Equation numbers refer to arXiv:2608.04412v1 Appendix B; parameters are its
Table S4. NumPy only. Conventions: s is the front-axle route coordinate (m);
tire forces F_x are positive when they decelerate the vehicle; pitch theta is
positive nose-down and heave z_s positive up, both about static equilibrium.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np


def load_sibling(name):
    # By path: launchers run python -I from a copied folder (no script dir on sys.path).
    spec = importlib.util.spec_from_file_location(f"musync_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


surface_model = load_sibling("surface")
COUPLED_PITCH_SCALE = surface_model.COUPLED_PITCH_SCALE
HOLD_RATIO = surface_model.HOLD_RATIO
STATIC_PITCH_DEG = surface_model.STATIC_PITCH_DEG

GRAVITY = 9.81

# Table S4 (per-axle values; one tire stiffness for both axles).
VEHICLE = dict(
    sprung_mass=1200.0,
    unsprung_front=54.0,
    unsprung_rear=54.0,
    cg_to_front=1.2,  # l_f, CG to front axle
    cg_to_rear=1.5,  # l_r
    cg_height=0.55,
    pitch_inertia=1800.0,
    spring_front=27000.0,
    spring_rear=27000.0,
    damper_front=3920.0,
    damper_rear=3920.0,
    tire_stiffness=193268.620855,
    wheel_radius=0.32,
    wheel_inertia=2.4,  # per axle
    brake_gain=1000.0,  # N m per MPa, total
    front_bias=0.65,
    abs_release_width=0.20,  # delta_a
    coast_decel=0.004,
)
SOLVER = dict(
    dt=0.0005,
    output_dt=0.001,
    slip_speed_floor=0.5,  # v_epsilon
    stop_speed=0.05,
    passes=5,  # road-feature fixed-point passes (B.4)
    # Explicit wheel substeps keep h * (wheel stiffness) at or below this.
    # Not from the paper, which does not state the wheel integrator.
    wheel_step_factor=0.5,
)


class BrakeCommand:
    """Ramp/hold/release brake-pressure command, triggered by time or route position."""

    def __init__(self, peak_mpa, ramp_s, onset_time_s=None, onset_station_m=None,
                 hold_s=None, release_s=None):
        if (onset_time_s is None) == (onset_station_m is None):
            raise ValueError("Give exactly one of onset_time_s and onset_station_m")
        values = [peak_mpa, ramp_s] + [v for v in (onset_time_s, onset_station_m, hold_s, release_s)
                                       if v is not None]
        if not all(math.isfinite(v) and v >= 0 for v in values) or peak_mpa <= 0:
            raise ValueError("Brake values must be finite and non-negative, with a positive peak")
        if release_s is not None and hold_s is None:
            raise ValueError("release_s needs hold_s")
        self.peak_mpa, self.ramp_s = float(peak_mpa), float(ramp_s)
        self.onset_time_s, self.onset_station_m = onset_time_s, onset_station_m
        self.hold_s = hold_s
        self.release_s = ramp_s if release_s is None else release_s

    def pressure(self, since_onset):
        """Pressure in MPa, since_onset seconds after the onset (None: not yet)."""
        if since_onset is None or since_onset < 0:
            return 0.0
        if since_onset < self.ramp_s:
            return self.peak_mpa * since_onset / self.ramp_s
        released = since_onset - self.ramp_s - (math.inf if self.hold_s is None else self.hold_s)
        if released <= 0:
            return self.peak_mpa
        if released >= self.release_s:
            return 0.0
        return self.peak_mpa * (1 - released / self.release_s)


class RoadProfile:
    """Eq. 6 raised-cosine road elevation: A > 0 speed hump, A < 0 depression."""

    def __init__(self, height_m=0.0, length_m=0.0, center_m=0.0):
        if not all(math.isfinite(v) for v in (height_m, length_m, center_m)):
            raise ValueError("Road profile values must be finite")
        if height_m and length_m <= 0:
            raise ValueError("A road feature needs a positive length")
        self.height_m, self.length_m, self.center_m = float(height_m), float(length_m), float(center_m)
        self.flat = height_m == 0

    def height(self, s):
        if self.flat:
            return 0.0
        offset = s - self.center_m
        if abs(offset) > self.length_m / 2:
            return 0.0
        return self.height_m / 2 * (1 + math.cos(2 * math.pi * offset / self.length_m))

    def slope(self, s):
        if self.flat:
            return 0.0
        offset = s - self.center_m
        if abs(offset) > self.length_m / 2:
            return 0.0
        return -math.pi * self.height_m / self.length_m * math.sin(2 * math.pi * offset / self.length_m)


def static_loads(vehicle=VEHICLE):
    """Eq. S13 static axle loads (sprung share plus unsprung weight)."""
    p = vehicle
    wheelbase = p["cg_to_front"] + p["cg_to_rear"]
    front = p["sprung_mass"] * GRAVITY * p["cg_to_rear"] / wheelbase + p["unsprung_front"] * GRAVITY
    rear = p["sprung_mass"] * GRAVITY * p["cg_to_front"] / wheelbase + p["unsprung_rear"] * GRAVITY
    return front, rear


def longitudinal(curve, brake, road, initial_speed, duration, vehicle=VEHICLE, solver=SOLVER, loads=None):
    """Wheel rotation, brake/ABS, speed and station on the internal grid (Eqs. S5-S11).

    loads=None uses the analytic acceleration-dependent load transfer (Eq. S18),
    solved together with the acceleration rather than lagged by a step. Otherwise
    loads(t) returns dynamic (front, rear) half-car loads for road-feature passes.
    The wheel equations are stiff at low speed (time constant ~ v), so each
    internal step is split into explicit substeps that keep h * stiffness <=
    wheel_step_factor; plain 0.5 ms steps oscillate in the last few m/s.
    """
    p, q = vehicle, solver
    mass = p["sprung_mass"] + p["unsprung_front"] + p["unsprung_rear"]
    lf, lr, h = p["cg_to_front"], p["cg_to_rear"], p["cg_height"]
    wheelbase = lf + lr
    R, inertia = p["wheel_radius"], p["wheel_inertia"]
    bias = (p["front_bias"], 1 - p["front_bias"])
    delta, kstar = p["abs_release_width"], curve.target_slip
    floor, dt = q["slip_speed_floor"], q["dt"]
    steps = round(duration / dt)
    if not math.isclose(steps * dt, duration, abs_tol=1e-9):
        raise ValueError("duration must be a multiple of the internal step")
    # Bound on |d omega_dot / d omega| * v: tire-slip stiffness plus ABS gain.
    peak_torque = p["brake_gain"] * (brake.peak_mpa if brake else 0.0) * max(bias)
    stiffness_v = (R * R * curve.max_slope() * 1.5 * mass * GRAVITY
                   + peak_torque * R / (delta * kstar)) / inertia

    names = ("speed", "station", "accel", "pressure", "abs_front", "abs_rear", "wheel_front",
             "wheel_rear", "slip_front", "slip_rear", "force_front", "force_rear",
             "load_front", "load_rear")
    out = {name: np.zeros(steps + 1) for name in names}
    v, s = float(initial_speed), 0.0
    omega = [v / R, v / R]
    onset = brake.onset_time_s if brake else None
    onset_station = stop = stop_station = None

    def evaluate(t, v, s, omega):
        pressure = brake.pressure(None if onset is None else t - onset) if brake else 0.0
        if stop is not None:
            front, rear = loads(t) if loads else transfer(0.0)
            return dict(accel=0.0, pressure=pressure, abs=(1.0, 1.0), slip=(0.0, 0.0),
                        force=(0.0, 0.0), load=(front, rear), wheel_accel=(0.0, 0.0))
        slip = tuple(min(max((v - R * w) / max(v, floor), 0.0), 1.0) for w in omega)
        mu = tuple(curve(k) for k in slip)
        slopes = (road.slope(s), road.slope(s - wheelbase))
        if loads is None:
            # m a = -(mu_f + H'_f) F_zf - (mu_r + H'_r) F_zr - m a_coast, F_z from Eq. S18.
            alpha = (mu[0] + slopes[0], mu[1] + slopes[1])
            accel = -(GRAVITY * (alpha[0] * lr + alpha[1] * lf) / wheelbase + p["coast_decel"]) / (
                1 - h * (alpha[0] - alpha[1]) / wheelbase)
            load = transfer(accel)
        else:
            load = loads(t)
            road_force = -load[0] * slopes[0] - load[1] * slopes[1]
            accel = (road_force - mu[0] * load[0] - mu[1] * load[1]) / mass - p["coast_decel"]
        force = (mu[0] * load[0], mu[1] * load[1])
        # Eq. S9 proportional ABS, algebraic pressure response (q_a = q_a^cmd).
        scale = tuple(min(max((kstar * (1 + delta) - k) / (delta * kstar), 0.0), 1.0) for k in slip)
        torque = p["brake_gain"] * pressure
        wheel_accel = tuple((R * force[a] - bias[a] * scale[a] * torque) / inertia for a in (0, 1))
        return dict(accel=accel, pressure=pressure, abs=scale, slip=slip, force=force,
                    load=load, wheel_accel=wheel_accel)

    def transfer(accel):
        front = mass * (GRAVITY * lr - accel * h) / wheelbase
        rear = mass * (GRAVITY * lf + accel * h) / wheelbase
        if front < 0 or rear < 0:
            raise ValueError("Axle lift-off: outside the model's contact regime")
        return front, rear

    for i in range(steps + 1):
        t = i * dt
        if brake and onset is None and s >= brake.onset_station_m:
            onset, onset_station = t, s
        f = evaluate(t, v, s, omega)
        row = dict(speed=v, station=s, accel=f["accel"], pressure=f["pressure"],
                   abs_front=f["abs"][0], abs_rear=f["abs"][1], wheel_front=omega[0],
                   wheel_rear=omega[1], slip_front=f["slip"][0], slip_rear=f["slip"][1],
                   force_front=f["force"][0], force_rear=f["force"][1],
                   load_front=f["load"][0], load_rear=f["load"][1])
        for name, value in row.items():
            out[name][i] = value
        if i == steps or stop is not None:
            continue
        substeps = max(1, math.ceil(dt * stiffness_v / max(v, floor) / q["wheel_step_factor"]))
        sub = dt / substeps
        for k in range(substeps):
            tk = t + k * sub
            if k:
                if brake and onset is None and s >= brake.onset_station_m:
                    onset, onset_station = tk, s
                f = evaluate(tk, v, s, omega)
            omega = [max(omega[a] + sub * f["wheel_accel"][a], 0.0) for a in (0, 1)]
            v_next = v + sub * f["accel"]
            s += sub * (v + max(v_next, 0.0)) / 2
            v = v_next
            if v <= q["stop_speed"]:
                # Stop rule: v, wheel speeds and slips to zero; ABS scales reset.
                v, omega, stop, stop_station = 0.0, [0.0, 0.0], tk + sub, s
                break
    out["time"] = np.arange(steps + 1) * dt
    if onset is not None and onset > out["time"][-1]:
        onset = None  # Time trigger after the end: no braking happened.
    if onset is not None and onset_station is None:
        onset_station = float(np.interp(onset, out["time"], out["station"]))
    out.update(onset=onset, onset_station=onset_station, stop=stop, stop_station=stop_station)
    return out


def pitch_deceleration(time, accel, onset, stop, hold_s, release_s, ratio=HOLD_RATIO):
    """Brake-pitch input d_theta(t) with the low-speed rule of B.4.

    Away from the stop, d_theta = max(-v_dot, 0). Interpretations where the paper
    is terse: the 0.6 s reference window precedes t_h, and the value held at the
    last sample before the stop is the one released linearly over release_s.
    """
    decel = np.maximum(-accel, 0.0)
    if stop is None:
        return decel
    hold_start = stop - hold_s if onset is None else max(onset, stop - hold_s)
    window = decel[(time >= hold_start - 0.6) & (time < hold_start)]
    window = window[window > 0]
    if not len(window):
        return decel
    reference = float(np.median(window))
    before = time < stop
    final = decel[(time >= stop - 0.1) & before]
    if len(final) and np.median(final) < ratio * reference:
        decel[(time >= hold_start) & before] = reference
    else:
        tail = (time >= stop - 0.2) & before
        decel[tail] = np.minimum(decel[tail], 1.05 * reference)
    held = decel[before][-1]
    after = ~before
    decel[after] = held * np.maximum(0.0, 1 - (time[after] - stop) / release_s)
    return decel


def half_car(time, road_front, road_rear, decel, gamma, vehicle=VEHICLE):
    """Eqs. S12-S16 from static equilibrium, RK4 with linearly interpolated inputs.

    Returns heave, pitch, unsprung displacements and dynamic axle loads, plus
    whether the unilateral contact clamp (Eq. S14) was ever active.
    """
    p = vehicle
    ms, Iy, h = p["sprung_mass"], p["pitch_inertia"], p["cg_height"]
    lf, lr = p["cg_to_front"], p["cg_to_rear"]
    kf, kr, cf, cr = p["spring_front"], p["spring_rear"], p["damper_front"], p["damper_rear"]
    kt, muf, mur = p["tire_stiffness"], p["unsprung_front"], p["unsprung_rear"]
    static = static_loads(vehicle)
    moment_gain = gamma * ms * h
    clamped = False

    def forces(y, zf, zr):
        zs, th, uf, ur, vs, vth, vuf, vur = y
        Fsf = kf * (zs - uf - lf * th) + cf * (vs - vuf - lf * vth)
        Fsr = kr * (zs - ur + lr * th) + cr * (vs - vur + lr * vth)
        Ftf = kt * (zf - uf)
        Ftr = kt * (zr - ur)
        return Fsf, Fsr, max(Ftf, -static[0]), max(Ftr, -static[1]), Ftf < -static[0] or Ftr < -static[1]

    def derivative(y, zf, zr, d):
        nonlocal clamped
        Fsf, Fsr, Ftf, Ftr, lost = forces(y, zf, zr)
        clamped = clamped or lost
        return (y[4], y[5], y[6], y[7], (-Fsf - Fsr) / ms,
                (lf * Fsf - lr * Fsr + moment_gain * d) / Iy, (Fsf + Ftf) / muf, (Fsr + Ftr) / mur)

    n = len(time)
    states = np.zeros((n, 8))
    y = (0.0,) * 8
    for i in range(n - 1):
        dt = time[i + 1] - time[i]
        u0 = (road_front[i], road_rear[i], decel[i])
        u1 = (road_front[i + 1], road_rear[i + 1], decel[i + 1])
        um = tuple((a + b) / 2 for a, b in zip(u0, u1))
        k1 = derivative(y, *u0)
        k2 = derivative(tuple(a + dt / 2 * b for a, b in zip(y, k1)), *um)
        k3 = derivative(tuple(a + dt / 2 * b for a, b in zip(y, k2)), *um)
        k4 = derivative(tuple(a + dt * b for a, b in zip(y, k3)), *u1)
        y = tuple(a + dt / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(y, k1, k2, k3, k4))
        states[i + 1] = y
    loads = np.array([forces(states[i], road_front[i], road_rear[i])[2:4] for i in range(n)])
    return dict(heave=states[:, 0], pitch=states[:, 1], unsprung_front=states[:, 2],
                unsprung_rear=states[:, 3], load_front=static[0] + loads[:, 0],
                load_rear=static[1] + loads[:, 1], contact_clamped=bool(clamped))


def rollout(weather="dry", rate_mm_h=0.0, accumulation_h=1.0, initial_speed_kmh=60.0,
            brake=None, road=None, duration_s=10.0, vehicle=VEHICLE, solver=SOLVER):
    """Complete vehicle response for one scenario; telemetry on the output grid.

    Flat road: one longitudinal solve with analytic load transfer, then the
    half-car supplies heave, pitch and the reported dynamic loads. Road feature:
    fixed-point passes in which half-car loads drive the tire solver (B.4),
    then a final half-car pass on the converged path.
    """
    info, curve = surface_model.surface(weather, rate_mm_h, accumulation_h)
    brake = BrakeCommand(**brake) if brake else None
    road = RoadProfile(**(road or {}))
    v0 = initial_speed_kmh / 3.6
    if not (math.isfinite(v0) and 0 < v0 <= 70):
        raise ValueError("initial_speed_kmh must be in (0, 252]")
    wheelbase = vehicle["cg_to_front"] + vehicle["cg_to_rear"]
    gamma = info["gamma"] * (1.0 if road.flat else COUPLED_PITCH_SCALE)

    def vertical(path):
        time = path["time"]
        front = np.array([road.height(s) for s in path["station"]])
        rear = np.array([road.height(s - wheelbase) for s in path["station"]])
        decel = pitch_deceleration(time, path["accel"], path["onset"], path["stop"],
                                   info["hold_s"], info["release_s"])
        return dict(half_car(time, front, rear, decel, gamma, vehicle),
                    road_front=front, road_rear=rear, pitch_decel=decel)

    path = longitudinal(curve, brake, road, v0, duration_s, vehicle, solver)
    residuals = []
    if not road.flat:
        for _ in range(solver["passes"]):
            car = vertical(path)
            time = path["time"]

            def loads(t, car=car, time=time):
                return (float(np.interp(t, time, car["load_front"])),
                        float(np.interp(t, time, car["load_rear"])))

            updated = longitudinal(curve, brake, road, v0, duration_s, vehicle, solver, loads)
            residuals.append(float(np.abs(updated["station"] - path["station"]).max()))
            path = updated
    car = vertical(path)

    every = round(solver["output_dt"] / solver["dt"])
    if not math.isclose(every * solver["dt"], solver["output_dt"]):
        raise ValueError("output_dt must be a multiple of dt")
    pick = slice(None, None, every)
    telemetry = dict(
        time_s=path["time"][pick],
        station_m=path["station"][pick],
        speed_mps=path["speed"][pick],
        accel_mps2=path["accel"][pick],
        brake_pressure_mpa=path["pressure"][pick],
        abs_scale_front=path["abs_front"][pick],
        abs_scale_rear=path["abs_rear"][pick],
        wheel_speed_front_radps=path["wheel_front"][pick],
        wheel_speed_rear_radps=path["wheel_rear"][pick],
        slip_front=path["slip_front"][pick],
        slip_rear=path["slip_rear"][pick],
        tire_force_front_n=path["force_front"][pick],
        tire_force_rear_n=path["force_rear"][pick],
        solver_load_front_n=path["load_front"][pick],
        solver_load_rear_n=path["load_rear"][pick],
        normal_load_front_n=car["load_front"][pick],
        normal_load_rear_n=car["load_rear"][pick],
        heave_m=car["heave"][pick],
        pitch_deg=np.degrees(car["pitch"][pick]),
        total_pitch_deg=np.degrees(car["pitch"][pick]) + STATIC_PITCH_DEG,
        road_front_m=car["road_front"][pick],
        road_rear_m=car["road_rear"][pick],
        pitch_decel_mps2=car["pitch_decel"][pick],
    )
    summary = dict(
        surface=dict(info, gamma_effective=gamma),
        initial_speed_mps=v0,
        brake_onset_s=path["onset"],
        brake_onset_station_m=path["onset_station"],
        stop_s=path["stop"],
        stop_station_m=path["stop_station"],
        stopping_distance_m=(path["stop_station"] - path["onset_station"]
                             if path["stop"] is not None and path["onset"] is not None else None),
        final_station_m=float(path["station"][-1]),
        max_pitch_deg=float(np.degrees(car["pitch"].max())),
        min_pitch_deg=float(np.degrees(car["pitch"].min())),
        max_abs_heave_m=float(np.abs(car["heave"]).max()),
        max_normal_load_front_n=float(car["load_front"].max()),
        contact_clamped=car["contact_clamped"],
        coupled_pass_station_change_m=residuals,
    )
    if not road.flat:
        stations = path["station"]
        if stations[-1] >= road.center_m:
            summary["feature_center_speed_kmh"] = 3.6 * float(np.interp(road.center_m, stations, path["speed"]))
    return telemetry, summary
