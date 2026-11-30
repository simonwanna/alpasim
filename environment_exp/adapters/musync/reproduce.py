"""Compare this implementation with the numbers published in muSync-GS (arXiv:2608.04412v1).

Usage: python3 reproduce.py --output NEW_FOLDER
Writes reproduction.json (paper value, ours, difference) and, with matplotlib,
reproduction.png: surface coefficient and stopping distance against
precipitation (cf. Fig. S7 nominal curves) and the 60 km/h braking response
(cf. Fig. 3 / S1). CPU only, about a minute.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

# Reference data-viz palette, light surface.
SURFACE, INK, INK_SECONDARY, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")


def load(name):
    spec = importlib.util.spec_from_file_location(f"musync_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vehicle = load("vehicle")
surface = vehicle.surface_model
BRAKE = dict(peak_mpa=2.3, ramp_s=0.5, onset_time_s=1.0)  # E.3 / development protocol, 60 km/h


def stop(weather, rate):
    _, summary = vehicle.rollout(weather, rate, brake=BRAKE)
    return summary["stopping_distance_m"]


def checks():
    rows = []

    def add(item, paper, ours, kind):
        rows.append(dict(item=item, paper=paper, ours=round(ours, 6), kind=kind,
                         difference=None if isinstance(paper, list) else round(ours - paper, 6)))

    for weather, rate, knot in (("dry", 0, 0.82), ("rain", 2, 0.595585), ("rain", 10, 0.434150),
                                ("rain", 25, 0.369279), ("rain", 50, 0.347126), ("snow", 0.5, 0.51),
                                ("snow", 1, 0.42), ("snow", 2, 0.24)):
        add(f"mu_c {weather} {rate:g} mm/h", knot, surface.surface(weather, rate)[0]["mu_c"], "Table S5 knot")
    for weather, rate, mu in (("rain", 5, 0.503), ("rain", 15, 0.401), ("rain", 35, 0.356),
                              ("snow", 0.75, 0.465), ("snow", 1.5, 0.330)):
        add(f"mu_c {weather} {rate:g} mm/h", mu, surface.surface(weather, rate)[0]["mu_c"], "Table S7 holdout (3 d.p.)")
    add("stopping distance rain 50 mm/h (m)", 46.70, stop("rain", 50), "E.4 nominal")
    for weather, rate, envelope in (("rain", 50, [43.16, 50.50]), ("snow", 1, [34.07, 42.53]),
                                    ("snow", 3, [58.39, 69.35])):
        add(f"stopping distance {weather} {rate:g} mm/h (m)", envelope, stop(weather, rate),
            "E.4 sensitivity envelope (5-95%)")
    return rows


def figure(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_SECONDARY, "axes.labelcolor": INK,
                         "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY, "text.color": INK})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), facecolor=SURFACE, constrained_layout=True)
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    rain, snow = np.linspace(0.5, 50, 40), np.linspace(0.1, 3, 30)
    for row, weather, rates, label in ((0, "rain", rain, "Rainfall (mm/h)"),
                                       (1, "snow", snow, "Snowfall (mm/h water equivalent, 1 h)")):
        mu = [surface.surface(weather, r)[0]["mu_c"] for r in rates]
        axes[row, 0].plot(rates, mu, color=SERIES[0], linewidth=2)
        axes[row, 0].set(xlabel=label, ylabel="Surface coefficient mu_c", title=f"{weather.title()}: mu_c")
        distances = [stop(weather, r) for r in rates]
        axes[row, 1].plot(rates, distances, color=SERIES[0], linewidth=2, label="This implementation")
        axes[row, 1].set(xlabel=label, ylabel="Stopping distance (m)",
                         title=f"{weather.title()}: stopping distance, 60 km/h, 2.3 MPa")
        envelopes = {"rain": {50: (43.16, 50.50)}, "snow": {1: (34.07, 42.53), 3: (58.39, 69.35)}}[weather]
        for rate, (low, high) in envelopes.items():
            axes[row, 1].plot([rate, rate], [low, high], color=INK_SECONDARY, linewidth=2)
        if weather == "rain":
            axes[row, 1].plot([50], [46.70], "o", color=SERIES[1], markersize=8,
                              markeredgecolor=SURFACE, label="Paper nominal (E.4)")
        axes[row, 1].plot([], [], color=INK_SECONDARY, linewidth=2, label="Paper 5-95% envelope (E.4)")
        axes[row, 1].legend(frameon=False, loc="upper left")

    cases = (("dry", 0, "Dry"), ("rain", 10, "Rain 10 mm/h"), ("rain", 50, "Rain 50 mm/h"))
    for i, (weather, rate, label) in enumerate(cases):
        telemetry, _ = vehicle.rollout(weather, rate, brake=BRAKE)
        t = telemetry["time_s"]
        axes[0, 2].plot(t, telemetry["speed_mps"], color=SERIES[i], linewidth=2, label=label)
        axes[1, 2].plot(t, telemetry["pitch_deg"], color=SERIES[i], linewidth=2, label=label)
    axes[0, 2].set(xlabel="Time (s)", ylabel="Speed (m/s)", title="Braking from 60 km/h at 1 s")
    axes[1, 2].set(xlabel="Time (s)", ylabel="Body pitch, nose-down + (deg)",
                   title="Dynamic pitch (static 0.154 deg not added)")
    for ax in axes[:, 2]:
        ax.legend(frameon=False)
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New folder (must not exist)")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rows = checks()
    (args.output / "reproduction.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        paper = row["paper"]
        verdict = (f"diff {row['difference']:+.6f}" if row["difference"] is not None
                   else ("inside" if paper[0] <= row["ours"] <= paper[1] else "OUTSIDE"))
        print(f"{row['item']:44} paper {str(paper):18} ours {row['ours']:<12g} {verdict}  [{row['kind']}]")
    try:
        figure(args.output / "reproduction.png")
        print(f"Wrote {args.output}/reproduction.json and reproduction.png")
    except ImportError:
        print(f"Wrote {args.output}/reproduction.json (matplotlib not installed: no figure)")


if __name__ == "__main__":
    main()
