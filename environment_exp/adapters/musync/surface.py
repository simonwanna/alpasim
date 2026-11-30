"""Precipitation-derived surface state and the frozen muSync-GS calibration.

Equation and table numbers refer to muSync-GS, arXiv:2608.04412v1, main text
and supplement. Standard library only, so login-node tools can use it.
Weather families: dry, rain, snow.
"""

import bisect
import math

# Table S11 nominal surface parameters (the sensitivity bounds are not used).
SURFACE = dict(
    mu_dry=0.82,
    mu_flooded=0.34,
    texture_depth_mm=0.50,  # MTD
    drainage_length_m=3.75,  # L_d
    crossfall=0.020,  # S, m/m
    film_decay_mm=0.30,  # h_c
    snow_density=100.0,  # rho_s, kg/m3
    cover_depth_mm=20.0,  # h_cover
    mu_bare_wet=0.60,
    mu_snow=0.24,
)
WATER_DENSITY = 1000.0

# Eq. S7 Burckhardt (c1, c2, c3) per family: dry asphalt, wet asphalt, snow.
BURCKHARDT = {
    "dry": (1.2801, 23.99, 0.52),
    "rain": (0.857, 33.822, 0.347),
    "snow": (0.1946, 94.129, 0.0646),
}

# Table S5, one entry per ascending mu_c knot. Interpolated piecewise linearly
# in mu_c within the family; outside the knots the nearest endpoint is used.
CALIBRATION = {
    "dry": dict(
        mu_c=[0.82], eta=[1.0100], beta=[1.65], gamma=[1.104778], hold_s=[0.20], release_s=[0.08]
    ),
    "rain": dict(
        mu_c=[0.347126, 0.369279, 0.434150, 0.595585],
        eta=[0.9278, 0.9320, 0.9427, 1.0000],
        beta=[1.00, 1.00, 1.00, 1.63],
        gamma=[1.133213, 1.129315, 1.123202, 1.105687],
        hold_s=[0.20, 0.20, 0.20, 0.20],
        release_s=[0.06, 0.06, 0.06, 0.08],
    ),
    "snow": dict(
        mu_c=[0.24, 0.42, 0.51],
        eta=[0.9588, 0.9932, 0.9835],
        beta=[1.00, 1.00, 1.00],
        gamma=[1.142519, 1.111734, 1.107972],
        hold_s=[0.20, 0.20, 0.05],
        release_s=[0.06, 0.04, 0.06],
    ),
}
# Additional frozen scalars listed under Table S5.
STATIC_PITCH_DEG = 0.154150  # CarSim total-pitch offset; never applied to the camera
HOLD_RATIO = 0.8  # rho_h of the low-speed pitch rule (B.4)
COUPLED_PITCH_SCALE = 0.98  # brake-pitch scale in road-feature (coupled) cases


# Eq. 4 atmospheric branch xi_atm = psi_atm(w, r): WeatherEdit precipitation
# particles. The paper states only that the count is monotonic in the rate (A.4).
# Assumption here: count linear in the rate, anchored at WeatherEdit's PandaSet
# default count (rain 10 mm/h, snow 1 mm/h water equivalent); fall speed is its
# per-frame setting at PandaSet's 10 Hz (rain 0.3, snow 0.4 m/frame). Real
# terminal speeds are about 4-9 m/s for rain and 1 m/s for snow.
PARTICLES = {
    "rain": dict(weatheredit="rainy", reference_count=100_000, reference_rate_mm_h=10.0, fall_mps=3.0),
    "snow": dict(weatheredit="snowy", reference_count=200_000, reference_rate_mm_h=1.0, fall_mps=4.0),
}
MAX_PARTICLES = 1_000_000


def atmosphere(weather, rate_mm_h=0.0):
    """Particle controls for the weather, or None for dry."""
    if weather == "dry":
        return None
    p = PARTICLES[weather]
    count = round(p["reference_count"] * rate_mm_h / p["reference_rate_mm_h"])
    return dict(weather=p["weatheredit"], count=max(1, min(count, MAX_PARTICLES)), fall_mps=p["fall_mps"])


def surface_state(weather, rate_mm_h=0.0, accumulation_h=1.0, params=SURFACE):
    """Eqs. 2-3, S21 and S23: water film (rain) or snow depth and coverage.

    rate_mm_h is rainfall for rain and water-equivalent snowfall for snow.
    Variables of the other family are zero. A zero rate is rejected for rain and
    snow: the family also selects the tire curve, so use weather "dry" instead.
    """
    if weather not in BURCKHARDT:
        raise ValueError("weather must be dry, rain or snow")
    state = dict(weather=weather, rate_mm_h=float(rate_mm_h), water_film_mm=0.0,
                 free_water_mm=0.0, snow_depth_mm=0.0, snow_coverage=0.0)
    if weather == "dry":
        if rate_mm_h:
            raise ValueError("Dry weather takes no precipitation rate")
        return state
    if not (math.isfinite(rate_mm_h) and rate_mm_h > 0):
        raise ValueError(f"{weather} needs a positive rate in mm/h; use weather dry for none")
    if weather == "rain":
        p = params
        # Metric Gallaway relation; total depth from the bottom of the macrotexture.
        h_t = (0.01485 * p["texture_depth_mm"] ** 0.11 * p["drainage_length_m"] ** 0.43
               * rate_mm_h ** 0.59 * p["crossfall"] ** -0.42)
        state.update(water_film_mm=h_t, free_water_mm=max(0.0, h_t - p["texture_depth_mm"]))
    else:
        if not (math.isfinite(accumulation_h) and accumulation_h > 0):
            raise ValueError("Snow needs a positive accumulation time in hours")
        h_s = rate_mm_h * accumulation_h * WATER_DENSITY / params["snow_density"]
        state.update(snow_depth_mm=h_s, snow_coverage=min(1.0, h_s / params["cover_depth_mm"]))
    return state


def surface_coefficient(state, params=SURFACE):
    """Eq. 5 / S22 / S23: reference surface friction coefficient mu_c."""
    p, weather = params, state["weather"]
    if weather == "dry":
        return p["mu_dry"]
    if weather == "rain":
        r_f = p["mu_flooded"] / p["mu_dry"]
        return p["mu_dry"] * (r_f + (1 - r_f) * math.exp(-state["water_film_mm"] / p["film_decay_mm"]))
    return p["mu_bare_wet"] - (p["mu_bare_wet"] - p["mu_snow"]) * state["snow_coverage"]


def interpolate(x, knots, values):
    """Piecewise-linear interpolation, holding the end values outside the knots."""
    if x <= knots[0]:
        return float(values[0])
    if x >= knots[-1]:
        return float(values[-1])
    i = bisect.bisect_right(knots, x) - 1
    alpha = (x - knots[i]) / (knots[i + 1] - knots[i])
    return float(values[i] + alpha * (values[i + 1] - values[i]))


def calibration(weather, mu_c):
    """Frozen eta_tire, beta_kappa, gamma_theta and hold/release times at mu_c."""
    table = CALIBRATION[weather]
    return {key: interpolate(mu_c, table["mu_c"], table[key]) for key in table if key != "mu_c"}


class TireCurve:
    """Peak-normalised Burckhardt curve, Eq. S7, with slip scale beta (Eq. S5)."""

    def __init__(self, weather, mu_eff, beta):
        self.c1, self.c2, self.c3 = BURCKHARDT[weather]
        self.mu_eff, self.beta = float(mu_eff), float(beta)
        # b(k) = c1 (1 - exp(-c2 k)) - c3 k peaks where c1 c2 exp(-c2 k) = c3.
        self.peak_slip = min(max(math.log(self.c1 * self.c2 / self.c3) / self.c2, 0.0), 1.0)
        self.scale = self.mu_eff / self.base(self.peak_slip)
        # Target slip of the ABS, kappa* = argmax over kappa of mu_B(beta kappa).
        self.target_slip = self.peak_slip / self.beta

    def base(self, k):
        return self.c1 * (1 - math.exp(-self.c2 * k)) - self.c3 * k

    def __call__(self, kappa):
        """Force coefficient F_x / F_z at braking slip kappa in [0, 1]."""
        return self.scale * self.base(self.beta * kappa)

    def max_slope(self):
        """Largest d mu / d kappa (at kappa = 0), for the integrator's step bound."""
        return self.scale * self.beta * (self.c1 * self.c2 - self.c3)


def surface(weather, rate_mm_h=0.0, accumulation_h=1.0, params=SURFACE):
    """Surface state, mu_c, frozen calibration, mu_eff and the tire curve."""
    state = surface_state(weather, rate_mm_h, accumulation_h, params)
    mu_c = surface_coefficient(state, params)
    frozen = calibration(weather, mu_c)
    mu_eff = frozen["eta"] * mu_c  # Eq. 8
    curve = TireCurve(weather, mu_eff, frozen["beta"])
    return dict(state=state, mu_c=mu_c, mu_eff=mu_eff, target_slip=curve.target_slip,
                **({"accumulation_h": accumulation_h} if weather == "snow" else {}), **frozen), curve
