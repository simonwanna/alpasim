"""Trajectory-synchronised ego poses, Eq. 11: P(t) = P0(s(t)) (+) (z_s(t), theta(t)).

P0 is the recorded rig trajectory resampled by distance travelled, so the
simulated speed, not the recording's, sets where the camera is. The body
correction pitches the rig nose-down about the sprung-mass CG and lifts it by
the heave. Rig frame as in adapters/omnire/scene.py: x forward, y left, z up,
origin on the ground. NumPy only.
"""

import math

import numpy as np


class Route:
    """Recorded rig trajectory indexed by distance travelled along it.

    Stations are cumulative 3D distances between recorded rig origins; between
    samples, time is linear in station. Samples that do not advance (a stopped
    recording) are dropped so station -> time is single-valued.
    """

    def __init__(self, times_us, rig_to_local, pose_at, min_step_m=1e-3):
        times = np.asarray(times_us, dtype=float)
        poses = np.asarray(rig_to_local, dtype=float)
        steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        keep = np.concatenate([[True], steps > min_step_m])
        self.stations = np.concatenate([[0.0], np.cumsum(steps)])[keep]
        self.times_us = times[keep]
        if len(self.stations) < 2:
            raise ValueError("The recorded rig does not move")
        # pose_at is adapters/omnire/scene.py's interpolation (lists of times and 4x4 poses).
        self.all_times_us, self.poses, self.pose_at = list(times), list(poses), pose_at
        self.length_m = float(self.stations[-1])

    def time_at(self, station):
        if not -1e-9 <= station <= self.length_m + 1e-9:
            raise ValueError(f"Station {station:.3f} m outside the recorded route (0-{self.length_m:.3f} m)")
        return float(np.interp(station, self.stations, self.times_us))

    def rig_at(self, station):
        """Recorded rig-to-local pose where the rig had travelled `station` metres."""
        t = min(max(self.time_at(station), self.all_times_us[0]), self.all_times_us[-1])
        return self.pose_at(self.all_times_us, self.poses, t)


def body_correction(heave_m, pitch_rad, pivot):
    """Rig-frame transform of the sprung body about its static pose.

    Rotation by +pitch about the rig y axis (left) takes the forward axis
    towards -z, i.e. nose-down, about the pivot (the CG); heave lifts along z.
    """
    c, s = math.cos(pitch_rad), math.sin(pitch_rad)
    rotation = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    pivot = np.asarray(pivot, dtype=float)
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = pivot - rotation @ pivot + [0.0, 0.0, heave_m]
    return matrix


def corrected_rig(route, station, heave_m, pitch_rad, pivot):
    """Eq. 11 rig-to-local pose; compose with camera-to-rig for each camera."""
    return route.rig_at(station) @ body_correction(heave_m, pitch_rad, pivot)


def nearest_frame(timestamps_us, t_us):
    """Index of the recorded camera frame nearest t_us (actors and appearance)."""
    times = np.asarray(timestamps_us, dtype=float)
    return int(np.argmin(np.abs(times - t_us)))
