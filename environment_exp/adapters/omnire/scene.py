"""AlpaSim rig, camera catalog and scene artifact for an OmniRe PandaSet scene.

NumPy only; loaded by service.py in the AlpaSim core Python. Frames:
- local: OmniRe world = inverse(first LiDAR pose) @ PandaSet world.
- PandaSet LiDAR pose axes: x right, y forward, z up.
- rig: AlpaSim "DS rig", x forward, y left, z up, origin on the ground.
  PandaSet has no rear-axle calibration, so the origin is the ground point
  below the LiDAR-pose origin, moved `forward_m` along the vehicle axis.
- camera: OpenCV, x right, y down, z forward.
"""

import io
import json
import uuid
import zipfile

import numpy as np

# Alpamayo accepts a fixed camera-name set; these are the nearest slots.
LOGICAL_IDS = {
    "front_camera": "camera_front_wide_120fov",
    "front_left_camera": "camera_cross_left_120fov",
    "front_right_camera": "camera_cross_right_120fov",
}
PANDASET_NAMES = {alpamayo: pandaset for pandaset, alpamayo in LOGICAL_IDS.items()}
THREE_CAMERA_IDS = dict(LOGICAL_IDS)


def configure_logical_ids(raw):
    """Logical ids of the sequence at `raw`, set in place in LOGICAL_IDS/PANDASET_NAMES.

    A PhysicalAI-AV conversion records each
    PandaSet folder's source camera in physicalai-av.json; with --cameras six its
    left/right/back folders hold the rear-left, rear-right and tele cameras. Other
    sequences keep the three front slots. Returns the mapping.
    """
    from pathlib import Path

    path = Path(raw) / "physicalai-av.json"
    ids = dict(THREE_CAMERA_IDS)
    if path.exists():
        cameras = json.loads(path.read_text()).get("cameras") or {}
        ids = {folder: entry["source"] for folder, entry in cameras.items()}
        allowed = set(FTHETA_NAMES.values())
        if any(ids.get(k) != v for k, v in THREE_CAMERA_IDS.items()) or set(ids.values()) - allowed \
                or len(set(ids.values())) != len(ids):
            raise ValueError(f"{path}: unexpected camera sources {ids}")
    LOGICAL_IDS.clear()
    LOGICAL_IDS.update(ids)
    PANDASET_NAMES.clear()
    PANDASET_NAMES.update({alpamayo: pandaset for pandaset, alpamayo in ids.items()})
    return ids
# Columns: rig x (forward), y (left), z (up) in LiDAR-pose coordinates.
RIG_AXES_IN_LIDAR = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
# Chrysler Pacifica (PandaSet vehicle), public dimensions; approximate box.
VEHICLE_DIM_M = (5.17, 2.02, 1.78)
LABELS = {"RigidNodes": "automobile", "DeformableNodes": "person"}
# PandaSet cameras fire up to 100 ms before the LiDAR frame that times the
# actor poses; holding each track's first pose this long keeps an actor in the
# render requests for its first visible camera frame.
TRACK_LEAD_US = 120_000


def heading_pose(record):
    """PandaSet {position, heading(wxyz)} record to a 4x4 matrix."""
    q = [record["heading"][k] for k in "wxyz"]
    matrix = np.eye(4)
    matrix[:3, :3] = quat_to_rotation(q)
    matrix[:3, 3] = [record["position"][k] for k in "xyz"]
    return matrix


def quat_to_rotation(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_to_quat(R):
    """Rotation matrix to unit wxyz quaternion with w >= 0 (eigenvector method)."""
    R = np.asarray(R, dtype=float)
    K = np.array(
        [
            [R[0, 0] - R[1, 1] - R[2, 2], R[0, 1] + R[1, 0], R[0, 2] + R[2, 0], R[2, 1] - R[1, 2]],
            [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], R[1, 2] + R[2, 1], R[0, 2] - R[2, 0]],
            [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], R[1, 0] - R[0, 1]],
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)],
        ]
    ) / 3
    x, y, z, w = np.linalg.eigh(K)[1][:, -1]
    q = np.array([w, x, y, z])
    return q if w >= 0 else -q


def interpolate_pose(a, b, alpha):
    """Linear translation and spherical rotation interpolation of 4x4 poses."""
    qa, qb = rotation_to_quat(a[:3, :3]), rotation_to_quat(b[:3, :3])
    dot = float(qa @ qb)
    if dot < 0:
        qb, dot = -qb, -dot
    if dot > 0.9995:
        q = qa + alpha * (qb - qa)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1 - alpha) * theta) * qa + np.sin(alpha * theta) * qb) / np.sin(theta)
    result = np.eye(4)
    result[:3, :3] = quat_to_rotation(q)
    result[:3, 3] = (1 - alpha) * a[:3, 3] + alpha * b[:3, 3]
    return result


def pose_at(times, poses, t):
    """Pose at time t (same units as times), interpolated; t must be in range."""
    if not times[0] <= t <= times[-1]:
        raise ValueError(f"Time {t} outside [{times[0]}, {times[-1]}]")
    i = min(max(int(np.searchsorted(times, t, side="right")) - 1, 0), len(times) - 2)
    return interpolate_pose(poses[i], poses[i + 1], (t - times[i]) / (times[i + 1] - times[i]))


def rotation_error_deg(a, b):
    cosine = (np.trace(np.asarray(a).T @ np.asarray(b)) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def ground_height(clouds, half_width=2.5, ahead=(3.0, 12.0)):
    """Ground z in the LiDAR-pose frame: median over frames of the 20th
    percentile of points in a road patch ahead of the vehicle."""
    heights = []
    for points in clouds:
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        patch = z[(np.abs(x) < half_width) & (y > ahead[0]) & (y < ahead[1])]
        if len(patch) >= 50:
            heights.append(float(np.percentile(patch, 20)))
    if not heights:
        raise ValueError("No LiDAR ground points ahead of the vehicle")
    return float(np.median(heights)), float(np.ptp(heights))


def rig_model(metadata, lidar_records, lidar_times_us, ground_z, forward_m=0.0,
              max_translation_m=0.05, max_rotation_deg=1.0):
    """Rig trajectory and fixed camera-to-rig extrinsics.

    Camera poses are compared with the rig pose interpolated to each camera
    timestamp (PandaSet cameras fire 19-100 ms before the LiDAR frame), and
    the scatter of the derived extrinsic is checked against the limits.
    """
    first = int(metadata["first_frame"])
    count = len(metadata["cameras"][0]["frames"])
    lidar = [heading_pose(r) for r in lidar_records[first : first + count]]
    times = [int(round(float(t) * 1e6)) for t in lidar_times_us[first : first + count]]
    if len(lidar) != count or len(times) != count or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Missing or unordered raw LiDAR poses/timestamps")
    rig_in_lidar = np.eye(4)
    rig_in_lidar[:3, :3] = RIG_AXES_IN_LIDAR
    rig_in_lidar[:3, 3] = [0.0, forward_m, ground_z]
    to_local = np.linalg.inv(lidar[0])
    rig = [to_local @ pose @ rig_in_lidar for pose in lidar]
    cameras = []
    for camera in metadata["cameras"]:
        samples = [
            (f["timestamp_us"], np.linalg.inv(pose_at(times, rig, f["timestamp_us"])) @ np.array(f["camera_to_world"]))
            for f in camera["frames"]
            if times[0] <= f["timestamp_us"] <= times[-1]
        ]
        if len(samples) < 2:
            raise ValueError(f"{camera['name']}: too few frames inside the rig trajectory")
        extrinsics = np.array([e for _, e in samples])
        # Chordal mean rotation, mean translation.
        u, _, vt = np.linalg.svd(extrinsics[:, :3, :3].sum(axis=0))
        mean = np.eye(4)
        mean[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        mean[:3, 3] = extrinsics[:, :3, 3].mean(axis=0)
        translation = float(np.abs(extrinsics[:, :3, 3] - mean[:3, 3]).max())
        rotation = max(rotation_error_deg(mean[:3, :3], e[:3, :3]) for e in extrinsics)
        if translation > max_translation_m or rotation > max_rotation_deg:
            raise ValueError(
                f"{camera['name']}: camera-to-rig is not fixed after time alignment "
                f"({translation:.3f} m, {rotation:.2f} deg)"
            )
        cameras.append(
            dict(
                name=camera["name"],
                logical_id=LOGICAL_IDS[camera["name"]],
                width=camera["width"],
                height=camera["height"],
                intrinsics=camera["frames"][0]["intrinsics"],
                camera_to_rig=mean.tolist(),
                max_translation_error_m=translation,
                max_rotation_error_deg=rotation,
                timestamps_us=[t for t, _ in samples],
            )
        )
    return dict(
        timestamps_us=times,
        rig_to_local=[p.tolist() for p in rig],
        ground_z_in_lidar_m=ground_z,
        forward_m=forward_m,
        cameras=cameras,
    )


def served_camera_to_rig(camera, lenses=None, mounts=None):
    """Camera-to-rig as the renderer reports it in camera discovery.

    PandaSet's time-aligned extrinsic, except that a camera served with a wide
    lens and an NVIDIA mount (--lens-mount nvidia) keeps PandaSet's position but
    takes NVIDIA's orientation. Shared by the service and loop_config.py so that
    camera offsets apply to the camera actually rendered.
    """
    matrix = np.array(camera["camera_to_rig"], dtype=float)
    logical_id = camera["logical_id"]
    if lenses and mounts and logical_id in lenses and logical_id in mounts:
        matrix[:3, :3] = mounts[logical_id]
    return matrix


def offset_camera(camera_to_rig, up_m=0.0, pitch_down_deg=0.0):
    """Camera-to-rig raised up_m along rig z and pitched down about its own x axis.

    Pitching about the camera's own x axis (OpenCV: x right, y down, z forward)
    tilts the optical axis towards the ground without rolling the image, so
    side cameras tilt down along their own viewing direction.
    """
    matrix = np.array(camera_to_rig, dtype=float)
    c, s = np.cos(np.radians(pitch_down_deg)), np.sin(np.radians(pitch_down_deg))
    # Takes the optical axis z to (0, s, c): positive angles look down (+y).
    matrix[:3, :3] = matrix[:3, :3] @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    matrix[2, 3] += up_m
    return matrix


def artifact_files(metadata, rig, shutter_us=30000, version="omnire-adapter-0.2"):
    """metadata.yaml, rig_trajectories.json and sequence_tracks.json contents."""
    scene_id = metadata["scene_id"]
    times = rig["timestamps_us"]
    unsupported = [a["track_id"] for a in metadata["actors"] if not a["override_supported"]]
    if unsupported:
        # AlpaSim needs every actor posable; SMPL actors cannot be posed or hidden.
        raise ValueError(f"Actors without pose overrides cannot be exported: {unsupported[:5]}")
    # Exposures centred on the recorded image times: the service renders at
    # the exposure midpoint, so AlpaSim's first frame reproduces the recording.
    half = shutter_us // 2
    windows = {
        c["name"]: [
            [t - half, t + shutter_us - half]
            for t in c["timestamps_us"]
            if times[0] <= t - half and t + shutter_us - half <= times[-1]
        ]
        for c in rig["cameras"]
    }
    length, width, height = VEHICLE_DIM_M
    rigs = dict(
        world_to_nre=dict(matrix=np.eye(4).tolist()),
        camera_calibrations={c["name"]: dict(logical_sensor_name=c["logical_id"]) for c in rig["cameras"]},
        rig_trajectories=[
            dict(
                sequence_id=scene_id,
                T_rig_world_timestamps_us=times,
                T_rig_worlds=rig["rig_to_local"],
                cameras_frame_timestamps_us=windows,
                # Box centred above the rig origin; no rear-axle calibration exists.
                rig_bbox=dict(centroid=[0.0, 0.0, height / 2], dim=[length, width, height], rot=[0.0, 0.0, 0.0]),
            )
        ],
    )
    tracks = dict(tracks_id=[], tracks_label_class=[], tracks_flags=[], tracks_timestamps_us=[], tracks_poses=[])
    dims = []
    for actor in metadata["actors"]:
        samples = [(times[f], np.array(m)) for f, m in enumerate(actor["frames"]) if m is not None]
        if len(samples) < 2:
            continue
        lead = max(times[0], samples[0][0] - TRACK_LEAD_US)
        if lead < samples[0][0]:
            samples.insert(0, (lead, samples[0][1]))
        tracks["tracks_id"].append(actor["track_id"])
        tracks["tracks_label_class"].append(LABELS[actor["node"]])
        # Every reconstructed actor must be sent with each render request;
        # AlpaSim never sends static (non-CONTROLLABLE) tracks.
        tracks["tracks_flags"].append(["CONTROLLABLE"])
        tracks["tracks_timestamps_us"].append([t for t, _ in samples])
        poses = []
        for _, m in samples:
            w, x, y, z = rotation_to_quat(m[:3, :3])
            poses.append([*m[:3, 3].tolist(), x, y, z, w])
        tracks["tracks_poses"].append(poses)
        dims.append([float(v) for v in actor["size"]])
    sequence = {scene_id: dict(tracks_data=tracks, cuboidtracks_data=dict(cuboids_dims=dims))}
    meta = dict(
        scene_id=scene_id,
        version_string=version,
        training_date=metadata.get("training_date", "unknown"),
        dataset_hash=scene_id,
        uuid=str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"omnire:{scene_id}:{metadata.get('checkpoint_id', '')}:{version}:"
                f"{rig['forward_m']}:{rig['ground_z_in_lidar_m']}:{shutter_us}",
            )
        ),
        is_resumable=False,
        sensors=dict(camera_ids=[c["logical_id"] for c in rig["cameras"]], lidar_ids=[]),
        logger=dict(name="omnire", run_id=metadata.get("checkpoint_id"), run_url=None),
        time_range=dict(start=times[0], end=times[-1]),
    )
    return {
        # JSON is valid YAML; avoids a YAML writer dependency.
        "metadata.yaml": json.dumps(meta, indent=2),
        "rig_trajectories.json": json.dumps(rigs),
        "sequence_tracks.json": json.dumps(sequence),
    }


def write_artifact(path, files):
    """Uncompressed zip with a .usdz name, as AlpaSim's scene loader expects."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, text in files.items():
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), text)
    with open(path, "xb") as stream:
        stream.write(buffer.getvalue())


# --- Wide f-theta cameras --------------------------------------------------
# Alpamayo's camera slots are 120-degree f-theta lenses. gsplat 1.3 rasterises
# pinhole views only, so an f-theta image is resampled from a few yawed pinhole
# tiles. Conventions: f-theta pixel centres are at integer coordinates (AlpaSim
# rectification); OmniRe/gsplat pinhole pixel centres are at index + 0.5.
FTHETA_NAMES = {
    "camera:front:wide:120fov": "camera_front_wide_120fov",
    "camera:cross:left:120fov": "camera_cross_left_120fov",
    "camera:cross:right:120fov": "camera_cross_right_120fov",
    "camera:rear:left:70fov": "camera_rear_left_70fov",
    "camera:rear:right:70fov": "camera_rear_right_70fov",
    "camera:front:tele:30fov": "camera_front_tele_30fov",
}
# Lenses narrower than this (half the horizontal field of view) fit one pinhole tile.
SINGLE_TILE_HALF_FOV_DEG = 55.0


def ftheta_from_properties(props):
    """NVIDIA clipgt calibration `properties` of one camera to an f-theta dict."""
    if props.get("Model") != "ftheta":
        raise ValueError(f"Not an f-theta camera: {props.get('Model')!r}")
    kinds = {"pixeldistance-to-angle": "pixeldist_to_angle", "angle-to-pixeldistance": "angle_to_pixeldist"}
    kind = props.get("polynomial-type", "pixeldistance-to-angle")
    if kind not in kinds:
        raise ValueError(f"Unknown polynomial-type: {kind!r}")
    return dict(
        width=int(props["width"]),
        height=int(props["height"]),
        principal_point=[float(props["cx"]), float(props["cy"])],
        linear=[[float(props.get("linear-c", 1.0)), float(props.get("linear-d", 0.0))],
                [float(props.get("linear-e", 0.0)), 1.0]],
        polynomial=[float(c) for c in str(props["polynomial"]).split()],
        reference=kinds[kind],
    )


# OpenCV camera axes (x right, y down, z forward) in a sensor FLU frame.
OPENCV_IN_FLU = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def rpy_rotation(rpy_deg):
    """DriveWorks roll-pitch-yaw (degrees) as AlpaSim reads it:
    scipy Rotation.from_euler("xyz", rpy) = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = np.radians(np.asarray(rpy_deg, dtype=float))
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def mount_from_sensor(sensor):
    """NVIDIA camera mount: OpenCV-camera-to-rig rotation (rig x forward, y left,
    z up), composed as AlpaSim's video_model/usdz_calibration.py does."""
    if "nominalSensor2Rig_FLU" not in sensor:
        raise ValueError(f"{sensor.get('name')}: no nominalSensor2Rig_FLU mount")
    nominal = rpy_rotation(sensor["nominalSensor2Rig_FLU"].get("roll-pitch-yaw", [0, 0, 0]))
    correction = rpy_rotation(sensor.get("correction_sensor_R_FLU", {}).get("roll-pitch-yaw", [0, 0, 0]))
    return nominal @ correction @ OPENCV_IN_FLU


def mount_angles(rotation):
    """Optical axis yaw (left positive) and pitch (down positive) in the rig, degrees."""
    forward = np.asarray(rotation)[:, 2]
    return (float(np.degrees(np.arctan2(forward[1], forward[0]))),
            float(np.degrees(np.arctan2(-forward[2], np.hypot(forward[0], forward[1])))))


def ftheta_resized(lens, width, height):
    """The same lens imaged at another resolution: pixel = S @ native pixel."""
    S = np.diag([width / lens["width"], height / lens["height"]])
    return dict(lens, width=int(width), height=int(height),
                principal_point=(S @ np.asarray(lens["principal_point"])).tolist(),
                linear=(S @ np.asarray(lens["linear"])).tolist())


def ftheta_rays(lens):
    """(height, width, 3) unit rays in OpenCV camera axes for every pixel."""
    v, u = np.mgrid[0:lens["height"], 0:lens["width"]].astype(float)
    pixels = np.stack([u, v], -1) - np.asarray(lens["principal_point"])
    offsets = pixels @ np.linalg.inv(np.asarray(lens["linear"])).T
    radius = np.linalg.norm(offsets, axis=-1)
    poly = np.polynomial.Polynomial(lens["polynomial"])
    if lens["reference"] == "pixeldist_to_angle":
        theta = poly(radius)
    else:
        # Invert the forward polynomial by a monotone lookup table.
        angles = np.linspace(0.0, np.pi * 0.75, 8193)
        radii = poly(angles)
        usable = np.concatenate([[True], np.cumprod(np.diff(radii) > 0).astype(bool)])
        theta = np.interp(radius, radii[usable], angles[usable], right=np.nan)
    if not np.isfinite(theta).all() or theta.max() >= np.pi / 2:
        raise ValueError("Lens maps pixels beyond 90 degrees or outside its calibration")
    scale = np.divide(np.sin(theta), radius, out=np.ones_like(radius), where=radius > 1e-12)
    return np.concatenate([offsets * scale[..., None], np.cos(theta)[..., None]], -1)


def yaw(degrees):
    """Rotation about the camera's down (y) axis; positive turns towards +x (right)."""
    a = np.radians(degrees)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def tile_yaws(lens, step_deg=None):
    """One centred tile for a narrow lens (70 or 30 degrees). A wide (120-degree) lens
    gets three tiles at -50/0/+50 degrees (step_deg None, the legacy layout) or an odd
    number of tiles step_deg apart, enough that each spans at most step_deg."""
    rays = ftheta_rays(lens)
    half = np.degrees(np.arctan2(np.abs(rays[..., 0]), rays[..., 2])).max()
    if half <= SINGLE_TILE_HALF_FOV_DEG:
        return (0.0,)
    if step_deg is None:
        return (-50.0, 0.0, 50.0)
    count = int(np.ceil(2 * half / step_deg))
    count += 1 - count % 2  # keep a centred tile
    return tuple(float(a) for a in (np.arange(count) - (count - 1) / 2) * step_deg)


# How wide f-theta lenses are assembled from pinhole tiles. "legacy" switches hard
# between three tiles at +-25 degrees, which shows brightness steps at those
# seams on the near road (likely the splat projection approximation far off a tile's
# axis). "blended" uses tiles 30 degrees apart (at most about 15 degrees off-axis
# horizontally at a seam) and fades neighbours linearly across a 10-degree band.
FTHETA_TILINGS = {
    "blended": dict(step_deg=30.0, blend_deg=10.0),
    "legacy": dict(step_deg=None, blend_deg=0.0),
}
DEFAULT_FTHETA_TILING = "blended"


def ftheta_tile_plan(lens, tiling=DEFAULT_FTHETA_TILING, max_size=2048):
    """Pinhole tiles for an f-theta lens and how they combine into it.

    Returns a list of tiles with `rotation` (tile camera -> lens camera),
    `intrinsics`, `width`, `height`, `pixels` (flat output pixel indices the tile
    contributes to), `grid` (their sampling positions, grid_sample's normalised
    coordinates, align_corners=False) and `weight`. Tiles are separated by ray
    azimuth (atan2(x, z) in the lens camera); with a blend band, the two tiles at a
    boundary share the pixels within half the band of it, with linear weights.
    The weights of all tiles sum to 1 at every pixel.
    """
    if tiling not in FTHETA_TILINGS:
        raise ValueError(f"Unknown f-theta tiling {tiling!r}; expected one of {sorted(FTHETA_TILINGS)}")
    settings = FTHETA_TILINGS[tiling]
    band = float(settings["blend_deg"])
    rays = ftheta_rays(lens).reshape(-1, 3)
    azimuth = np.degrees(np.arctan2(rays[:, 0], rays[:, 2]))
    yaws = tile_yaws(lens, settings["step_deg"])
    bounds = [(a + b) / 2 for a, b in zip(yaws, yaws[1:])]
    slope = np.polynomial.Polynomial(lens["polynomial"]).deriv()(0.0)
    if slope <= 0:
        raise ValueError("Lens polynomial must increase at the centre")
    scale = np.sqrt(abs(np.linalg.det(np.asarray(lens["linear"]))))
    focal = scale * (1.0 / slope if lens["reference"] == "pixeldist_to_angle" else slope)
    tiles, total = [], np.zeros(len(rays))
    # Without a band, the nearest tile axis wins (ftheta_tiles' rule, ties included).
    nearest = np.argmax(rays @ np.stack([yaw(a)[:, 2] for a in yaws]).T, axis=-1)
    for i, angle in enumerate(yaws):
        lo = bounds[i - 1] if i > 0 else -np.inf
        hi = bounds[i] if i < len(bounds) else np.inf
        if band > 0:
            weight = np.clip((azimuth - (lo - band / 2)) / band, 0, 1) * np.clip(((hi + band / 2) - azimuth) / band, 0, 1)
        else:
            weight = (nearest == i).astype(float)
        pixels = np.flatnonzero(weight > 0)
        if not len(pixels):
            raise ValueError(f"Tile at {angle} degrees covers no pixels")
        R = yaw(angle)
        local = rays[pixels] @ R  # rows: R^T ray
        if local[:, 2].min() < 0.2:
            raise ValueError("Tile rays too oblique; add tiles")
        x, y = local[:, 0] / local[:, 2], local[:, 1] / local[:, 2]
        half_w, half_h = np.abs(x).max() * 1.02 + 1e-3, np.abs(y).max() * 1.02 + 1e-3
        f = min(focal, max_size / (2 * half_w), max_size / (2 * half_h))
        width, height = int(np.ceil(2 * f * half_w)) + 2, int(np.ceil(2 * f * half_h)) + 2
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        grid = np.stack([(f * x + width / 2) / width * 2 - 1, (f * y + height / 2) / height * 2 - 1], -1)
        total[pixels] += weight[pixels]
        tiles.append(dict(rotation=R.tolist(), intrinsics=K.tolist(), width=width, height=height,
                          yaw_deg=angle, pixels=pixels, grid=grid, weight=weight[pixels]))
    if not np.allclose(total, 1.0, atol=1e-9):
        raise AssertionError("Tile weights do not sum to 1")
    return tiles


def tile_boundaries_deg(lens, tiling=DEFAULT_FTHETA_TILING):
    """Azimuths (degrees, lens camera) where neighbouring tiles meet."""
    yaws = tile_yaws(lens, FTHETA_TILINGS[tiling]["step_deg"])
    return [(a + b) / 2 for a, b in zip(yaws, yaws[1:])]


def ftheta_tiles(lens, yaws=None, max_size=2048):
    """Pinhole tiles covering an f-theta lens, and where each output pixel samples.

    Returns (tiles, index, grid): tile i has `rotation` (tile camera -> lens camera),
    `intrinsics`, `width`, `height`; `index[v, u]` is the tile for that pixel and
    `grid[v, u]` its sampling position in grid_sample's normalised coordinates
    (align_corners=False). Tile focal length matches the lens centre.
    """
    rays = ftheta_rays(lens)
    if yaws is None:
        yaws = tile_yaws(lens)
    rotations = [yaw(a) for a in yaws]
    axes = np.stack([R[:, 2] for R in rotations])
    index = np.argmax(rays @ axes.T, axis=-1)
    # Lens focal length at the centre, in pixels per radian: the polynomial's
    # slope at zero, times the linear transform's mean scale.
    slope = np.polynomial.Polynomial(lens["polynomial"]).deriv()(0.0)
    if slope <= 0:
        raise ValueError("Lens polynomial must increase at the centre")
    scale = np.sqrt(abs(np.linalg.det(np.asarray(lens["linear"]))))
    focal = scale * (1.0 / slope if lens["reference"] == "pixeldist_to_angle" else slope)
    tiles, grid = [], np.zeros(rays.shape[:2] + (2,))
    for i, R in enumerate(rotations):
        local = rays[index == i] @ R  # rows: R^T ray
        if not len(local):
            raise ValueError(f"Tile at {yaws[i]} degrees covers no pixels")
        if local[:, 2].min() < 0.2:
            raise ValueError("Tile rays too oblique; add tiles")
        x, y = local[:, 0] / local[:, 2], local[:, 1] / local[:, 2]
        half_w, half_h = np.abs(x).max() * 1.02 + 1e-3, np.abs(y).max() * 1.02 + 1e-3
        f = min(focal, max_size / (2 * half_w), max_size / (2 * half_h))
        width, height = int(np.ceil(2 * f * half_w)) + 2, int(np.ceil(2 * f * half_h)) + 2
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        # Image coordinates (corner origin); grid_sample: -1..1 over the image edges.
        grid[index == i] = np.stack([(f * x + width / 2) / width * 2 - 1,
                                     (f * y + height / 2) / height * 2 - 1], -1)
        tiles.append(dict(rotation=R.tolist(), intrinsics=K.tolist(), width=width, height=height))
    return tiles, index, grid


def ftheta_project(lens, points):
    """Camera-frame points (N, 3), OpenCV axes, to f-theta pixels and a validity mask."""
    points = np.asarray(points, dtype=float)
    xy, z = points[:, :2], points[:, 2]
    norm = np.linalg.norm(xy, axis=1)
    theta = np.arctan2(norm, z)
    poly = np.polynomial.Polynomial(lens["polynomial"])
    if lens["reference"] == "angle_to_pixeldist":
        radius = poly(theta)
    else:
        # Invert angle(radius) over the image's radial range.
        corners = np.array([[0, 0], [lens["width"], 0], [0, lens["height"]], [lens["width"], lens["height"]]])
        offsets = (corners - 0.5 - np.asarray(lens["principal_point"])) @ np.linalg.inv(np.asarray(lens["linear"])).T
        radii = np.linspace(0.0, np.linalg.norm(offsets, axis=1).max(), 8193)
        radius = np.interp(theta, poly(radii), radii, right=np.nan)
    unit = np.divide(xy, norm[:, None], out=np.zeros_like(xy), where=norm[:, None] > 1e-12)
    pixels = (unit * radius[:, None]) @ np.asarray(lens["linear"]).T + np.asarray(lens["principal_point"])
    valid = (z > 0) & np.isfinite(pixels).all(1) & (pixels[:, 0] >= -0.5) & (pixels[:, 0] <= lens["width"] - 0.5) \
        & (pixels[:, 1] >= -0.5) & (pixels[:, 1] <= lens["height"] - 0.5)
    return pixels, valid
