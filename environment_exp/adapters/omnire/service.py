"""Dry OmniRe implementation of AlpaSim's Sensorsim RGB wire contract.

Run with the existing AlpaSim core Python; its worker uses the OmniRe Python.
Scope: global-shutter pinhole RGB in OmniRe world coordinates, rendered at the
exposure midpoint (no motion blur); camera discovery with time-aligned
camera-to-rig extrinsics; recorded actor states by default. With --actors
requested, each request's dynamic_objects replace every actor state: listed
reconstructed actors are posed, unlisted ones are hidden. Unsupported
simulation semantics fail explicitly.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
import time

import importlib.util

import grpc
import numpy as np
from PIL import Image
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import (
    common_pb2 as common,
    sensorsim_pb2 as pb,
    sensorsim_pb2_grpc as rpc,
)


class Unsupported(ValueError):
    pass


def load_scene_module():
    # Loaded by path: the service runs with python -I from a copied folder.
    spec = importlib.util.spec_from_file_location(
        "omnire_scene", Path(__file__).with_name("scene.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scene = load_scene_module()


def pose_matrix(pose):
    q = np.array([pose.quat.w, pose.quat.x, pose.quat.y, pose.quat.z], dtype=float)
    t = np.array([pose.vec.x, pose.vec.y, pose.vec.z], dtype=float)
    if (
        not np.isfinite(q).all()
        or not np.isfinite(t).all()
        or abs(np.linalg.norm(q) - 1) > 1e-3
    ):
        raise ValueError(
            "Pose must contain finite translation and a unit wxyz quaternion"
        )
    result = np.eye(4)
    result[:3, :3] = scene.quat_to_rotation(q)
    result[:3, 3] = t
    return result


def matrix_pose(matrix):
    # Eigenvector quaternion conversion also handles rotations near 180 degrees.
    w, x, y, z = scene.rotation_to_quat(np.asarray(matrix)[:3, :3])
    return common.Pose(
        vec=common.Vec3(x=matrix[0][3], y=matrix[1][3], z=matrix[2][3]),
        quat=common.Quat(w=w, x=x, y=y, z=z),
    )


def midpoint(pair, request):
    """Pose at the exposure midpoint; start/end must match for instantaneous requests."""
    start, end = pose_matrix(pair.start_pose), pose_matrix(pair.end_pose)
    if request.frame_start_us == request.frame_end_us:
        if not np.allclose(start, end, atol=1e-6, rtol=0):
            raise ValueError("Instantaneous start/end poses must match")
        return start
    return scene.interpolate_pose(start, end, 0.5)


def ftheta_lens(spec):
    """CameraSpec f-theta parameters as a lens dict (native resolution)."""
    p = spec.ftheta_param
    backward = p.reference_poly == pb.FthetaCameraParam.PIXELDIST_TO_ANGLE
    poly = list(p.pixeldist_to_angle_poly if backward else p.angle_to_pixeldist_poly)
    if p.reference_poly == pb.FthetaCameraParam.UNKNOWN or len(poly) < 2 or not np.isfinite(poly).all():
        raise ValueError("f-theta camera needs a reference polynomial")
    cde = p.linear_cde if p.HasField("linear_cde") else None
    return dict(
        width=spec.resolution_w,
        height=spec.resolution_h,
        principal_point=[p.principal_point_x, p.principal_point_y],
        linear=[[cde.linear_c, cde.linear_d], [cde.linear_e, 1.0]] if cde else [[1.0, 0.0], [0.0, 1.0]],
        polynomial=poly,
        reference="pixeldist_to_angle" if backward else "angle_to_pixeldist",
    )


def ftheta_spec(lens, logical_id):
    """A lens dict as an AlpaSim f-theta CameraSpec."""
    spec = pb.CameraSpec(
        logical_id=logical_id,
        resolution_w=lens["width"],
        resolution_h=lens["height"],
        shutter_type=pb.GLOBAL,
    )
    p = spec.ftheta_param
    p.principal_point_x, p.principal_point_y = lens["principal_point"]
    if lens["reference"] == "pixeldist_to_angle":
        p.reference_poly = pb.FthetaCameraParam.PIXELDIST_TO_ANGLE
        p.pixeldist_to_angle_poly.extend(lens["polynomial"])
    else:
        p.reference_poly = pb.FthetaCameraParam.ANGLE_TO_PIXELDIST
        p.angle_to_pixeldist_poly.extend(lens["polynomial"])
    (c, d), (e, _) = lens["linear"]
    p.linear_cde.linear_c, p.linear_cde.linear_d, p.linear_cde.linear_e = c, d, e
    return spec


def nvidia_sensors(usdz):
    """Camera sensors of Alpamayo's slots in a scene USDZ's
    clipgt/calibration_estimate.parquet, as AlpaSim's video-model parser reads it."""
    import zipfile
    import pandas as pd

    with zipfile.ZipFile(usdz) as archive:
        table = pd.read_parquet(io.BytesIO(archive.read("clipgt/calibration_estimate.parquet")))
    calibration = table.iloc[0]["calibration_estimate"]
    if isinstance(calibration, str):
        calibration = json.loads(calibration)
    if "rig_json" in calibration:
        rig = calibration["rig_json"]
        rig = json.loads(rig) if isinstance(rig, str) else rig
        rig = rig.get("rig", rig)
    else:
        rig = calibration.get("rig", calibration)
    sensors = {scene.FTHETA_NAMES[s["name"]]: s for s in rig.get("sensors", [])
               if s.get("name") in scene.FTHETA_NAMES}
    if not sensors:
        raise ValueError(f"No Alpamayo f-theta cameras in {usdz}")
    return sensors


def load_lenses(usdz):
    """NVIDIA f-theta calibrations of Alpamayo's camera slots: from a scene USDZ,
    or a lenses.json {slot: lens} from a PhysicalAI-AV conversion."""
    if str(usdz).endswith(".json"):
        lenses = json.loads(Path(usdz).read_text())
        if not lenses or set(lenses) - set(scene.FTHETA_NAMES.values()):
            raise ValueError(f"{usdz}: expected lenses for {sorted(set(scene.FTHETA_NAMES.values()))}")
        return lenses
    return {slot: scene.ftheta_from_properties(s.get("properties") or {})
            for slot, s in nvidia_sensors(usdz).items()}


def load_mounts(usdz):
    """NVIDIA camera mounts of Alpamayo's slots: OpenCV-camera-to-rig rotations."""
    return {slot: scene.mount_from_sensor(s) for slot, s in nvidia_sensors(usdz).items()}


def find_camera(metadata, logical_id):
    """Accept PandaSet camera names or their Alpamayo logical ids."""
    name = scene.PANDASET_NAMES.get(logical_id, logical_id)
    cameras = [c for c in metadata["cameras"] if c["name"] == name]
    if len(cameras) != 1:
        raise ValueError("Unknown camera logical_id")
    return cameras[0]


def translate_actors(request, metadata):
    """Map AlpaSim dynamic objects to reconstructed actors (object-to-world)."""
    known = {actor["track_id"]: actor for actor in metadata.get("actors", [])}
    actors = []
    for item in request.dynamic_objects:
        if any(a["track_id"] == item.track_id for a in actors):
            raise ValueError("Duplicate actor track_id")
        actor = known.get(item.track_id)
        if actor is None:
            raise Unsupported("Unknown actor track_id; inserting new actors is unsupported")
        if not actor["override_supported"]:
            raise Unsupported(f"{actor['node']} actor overrides are not implemented")
        middle = midpoint(item.pose_pair, request)
        actors.append(dict(track_id=item.track_id, object_to_world=middle.tolist()))
    return actors


def translate(request, metadata, actor_mode="recorded"):
    if request.scene_id != metadata["scene_id"]:
        raise ValueError("Unknown scene_id")
    if request.insert_ego_mask:
        raise Unsupported("Ego masks are not implemented")
    if actor_mode == "recorded" and request.dynamic_objects:
        raise Unsupported("Actor overrides require the service's --actors requested mode")
    if request.frame_end_us < request.frame_start_us:
        raise ValueError("Exposure must end after it starts")
    if request.image_format not in (pb.PNG, pb.JPEG):
        raise Unsupported("Only PNG/JPEG output is supported")
    spec = request.camera_intrinsics
    model = spec.WhichOneof("camera_param")
    if model not in ("opencv_pinhole_param", "ftheta_param") or spec.WhichOneof(
        "external_distortion"
    ):
        raise Unsupported("Only undistorted OpenCV pinhole or f-theta cameras are supported")
    if spec.shutter_type != pb.GLOBAL:
        raise Unsupported("Only global shutter is supported")
    camera = find_camera(metadata, spec.logical_id)
    width, height = request.resolution_w, request.resolution_h
    if not (
        0 < width <= 2048
        and 0 < height <= 2048
        and spec.resolution_w
        and spec.resolution_h
    ):
        raise ValueError("Invalid image/calibration dimensions (maximum 2048 each)")
    lens = None
    if model == "ftheta_param":
        lens = scene.ftheta_resized(ftheta_lens(spec), width, height)
    else:
        p = spec.opencv_pinhole_param
        if any(
            v != 0 for v in [*p.radial_coeffs, *p.tangential_coeffs, *p.thin_prism_coeffs]
        ):
            raise Unsupported("Distortion coefficients must be zero")
        values = [
            p.focal_length_x,
            p.focal_length_y,
            p.principal_point_x,
            p.principal_point_y,
        ]
        if not np.isfinite(values).all() or min(values[:2]) <= 0:
            raise ValueError("Invalid intrinsics")
    pose = midpoint(request.sensor_pose, request)
    times = [f["timestamp_us"] for f in camera["frames"]]
    when = (request.frame_start_us + request.frame_end_us) // 2
    # AlpaSim renders on its own clock; allow half a frame beyond the clip ends.
    slack = float(np.median(np.diff(times))) / 2 if len(times) > 1 else 0.0
    if when < times[0] - slack or when > times[-1] + slack:
        raise ValueError("Timestamp outside the reconstructed clip")
    frame = min(range(len(times)), key=lambda i: abs(times[i] - when))
    # Upstream OmniRe chooses nearest frame for actor states. State that limitation.
    quality = request.image_quality
    if request.image_format == pb.JPEG and (
        not np.isfinite(quality) or not 1 <= quality <= 100
    ):
        raise ValueError("JPEG quality must be 1..100")
    decoded = dict(
        camera=camera["index"],
        frame=frame,
        camera_to_world=pose.tolist(),
        width=width,
        height=height,
        format="PNG" if request.image_format == pb.PNG else "JPEG",
        quality=int(quality) if request.image_format == pb.JPEG else 95,
    )
    if lens is not None:
        decoded["ftheta"] = lens
    else:
        sx, sy = width / spec.resolution_w, height / spec.resolution_h
        decoded["intrinsics"] = [
            [values[0] * sx, 0, values[2] * sx],
            [0, values[1] * sy, values[3] * sy],
            [0, 0, 1],
        ]
    if actor_mode == "requested":
        decoded["actors"] = translate_actors(request, metadata)
    elif actor_mode != "recorded":
        raise ValueError("actor_mode must be recorded or requested")
    return decoded


class Worker:
    def __init__(self, command):
        self.lock = threading.Lock()
        self.buffer = bytearray()
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
        )
        try:
            self.metadata = self.read()
        except BaseException:
            self.close()
            raise

    def read(self):
        deadline = time.monotonic() + 300
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if (
                remaining <= 0
                or not select.select([self.process.stdout], [], [], remaining)[0]
            ):
                raise TimeoutError("OmniRe worker timed out")
            block = os.read(self.process.stdout.fileno(), 65536)
            if not block:
                raise RuntimeError("OmniRe worker exited; see backend log")
            self.buffer.extend(block)
            if len(self.buffer) > 64 * 1024 * 1024:
                raise ValueError("Oversized worker response")
        line, _, rest = self.buffer.partition(b"\n")
        self.buffer = bytearray(rest)
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def render(self, request):
        with self.lock:
            try:
                self.process.stdin.write((json.dumps(request) + "\n").encode())
                self.process.stdin.flush()
                return base64.b64decode(self.read()["image"], validate=True)
            except Exception:
                self.close()
                raise

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


def camera_catalog(rig, lenses=None, mounts=None):
    """AvailableCamera entries; rig_to_camera carries camera-to-rig, as AlpaSim uses it.
    Cameras with a lens are reported with it, at the PandaSet camera's position
    and, with mounts, at NVIDIA's camera orientation instead of PandaSet's."""
    cameras = []
    for camera in rig["cameras"]:
        if lenses and camera["logical_id"] in lenses:
            camera_to_rig = scene.served_camera_to_rig(camera, lenses, mounts)
            cameras.append(
                pb.AvailableCamerasReturn.AvailableCamera(
                    intrinsics=ftheta_spec(lenses[camera["logical_id"]], camera["logical_id"]),
                    rig_to_camera=matrix_pose(camera_to_rig.tolist()),
                    logical_id=camera["logical_id"],
                )
            )
            continue
        K = camera["intrinsics"]
        spec = pb.CameraSpec(
            logical_id=camera["logical_id"],
            resolution_w=camera["width"],
            resolution_h=camera["height"],
            shutter_type=pb.GLOBAL,
            opencv_pinhole_param=pb.OpenCVPinholeCameraParam(
                principal_point_x=K[0][2],
                principal_point_y=K[1][2],
                focal_length_x=K[0][0],
                focal_length_y=K[1][1],
            ),
        )
        cameras.append(
            pb.AvailableCamerasReturn.AvailableCamera(
                intrinsics=spec,
                rig_to_camera=matrix_pose(camera["camera_to_rig"]),
                logical_id=camera["logical_id"],
            )
        )
    return cameras


def parse_precipitation(text):
    """'rainy|snowy,COUNT,SEED,FALL_MPS' (closed_loop.py --particles) as the worker's particle settings."""
    try:
        weather, count, seed, fall = text.split(",")
        settings = dict(weather=weather, count=int(count), seed=int(seed), fall_mps=float(fall))
    except ValueError:
        raise ValueError(f"Precipitation must be WEATHER,COUNT,SEED,FALL_MPS, not {text!r}") from None
    if weather not in ("rainy", "snowy") or not 0 < settings["count"] <= 2_000_000 or not (
        np.isfinite(settings["fall_mps"]) and settings["fall_mps"] >= 0
    ):
        raise ValueError(f"Invalid precipitation {text!r}")
    return settings


class Service(rpc.SensorsimServiceServicer):
    def __init__(self, worker, actor_mode="recorded", rig=None, lenses=None, mounts=None, precipitation=None,
                 ftheta_tiling=scene.DEFAULT_FTHETA_TILING):
        """precipitation: parse_precipitation() settings plus start_us, the scene clock's origin.
        ftheta_tiling: how f-theta requests are assembled from pinhole tiles (scene.FTHETA_TILINGS)."""
        if ftheta_tiling not in scene.FTHETA_TILINGS:
            raise ValueError(f"Unknown f-theta tiling {ftheta_tiling!r}")
        self.worker = worker
        self.actor_mode = actor_mode
        self.cameras = camera_catalog(rig, lenses, mounts) if rig else None
        self.precipitation = precipitation
        self.ftheta_tiling = ftheta_tiling

    def decode(self, request):
        """translate() plus, with precipitation, the particle state at this exposure.

        Particles are a function of simulation time; each camera's field is
        centred on that camera, and the field wraps periodically in world
        coordinates, so overlapping views see the same world-fixed particles.
        """
        decoded = translate(request, self.worker.metadata, self.actor_mode)
        if "ftheta" in decoded:
            decoded["ftheta_tiling"] = self.ftheta_tiling
        if self.precipitation:
            p = self.precipitation
            when = (request.frame_start_us + request.frame_end_us) // 2
            decoded["particles"] = dict(
                weather=p["weather"], count=p["count"], seed=p["seed"], fall_mps=p["fall_mps"],
                time_s=(when - p["start_us"]) / 1e6,
                center_xy=[float(v) for v in np.asarray(decoded["camera_to_world"])[:2, 3]],
            )
        return decoded

    def get_version(self, request, context):
        return common.VersionId(
            version_id="omnire-adapter-0.1", grpc_api_version=API_VERSION_MESSAGE
        )

    def get_available_scenes(self, request, context):
        return common.AvailableScenesReturn(
            scene_ids=[self.worker.metadata["scene_id"]]
        )

    def get_available_ego_masks(self, request, context):
        return pb.AvailableEgoMasksReturn()

    def get_available_cameras(self, request, context):
        if request.scene_id != self.worker.metadata["scene_id"]:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Unknown scene_id")
        if self.cameras is None:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, "No rig model loaded")
        return pb.AvailableCamerasReturn(available_cameras=self.cameras)

    def render_rgb(self, request, context):
        try:
            decoded = self.decode(request)
        except Unsupported as error:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, str(error))
        except ValueError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        try:
            return pb.RGBRenderReturn(image_bytes=self.worker.render(decoded))
        except Exception as error:
            context.abort(grpc.StatusCode.INTERNAL, str(error))

    def batch_render_rgb(self, request, context):
        if len(request.items) > 16:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "At most 16 images per request"
            )
        items = []
        for item in request.items:
            try:
                decoded = self.decode(item.request)
                result = pb.RGBRenderReturn(image_bytes=self.worker.render(decoded))
                items.append(
                    pb.BatchRGBRenderReturnItem(
                        camera_name=item.camera_name, result=result, success=True
                    )
                )
            except Exception as error:
                items.append(
                    pb.BatchRGBRenderReturnItem(
                        camera_name=item.camera_name,
                        success=False,
                        error_message=str(error),
                    )
                )
        return pb.BatchRGBRenderReturn(items=items)


def recorded_request(metadata, camera, frame):
    record = camera["frames"][frame]
    K = record["intrinsics"]
    pose = matrix_pose(record["camera_to_world"])
    return pb.RGBRenderRequest(
        scene_id=metadata["scene_id"],
        resolution_w=camera["width"],
        resolution_h=camera["height"],
        camera_intrinsics=pb.CameraSpec(
            logical_id=camera["name"],
            resolution_w=camera["width"],
            resolution_h=camera["height"],
            shutter_type=pb.GLOBAL,
            opencv_pinhole_param=pb.OpenCVPinholeCameraParam(
                focal_length_x=K[0][0],
                focal_length_y=K[1][1],
                principal_point_x=K[0][2],
                principal_point_y=K[1][2],
            ),
        ),
        frame_start_us=record["timestamp_us"],
        frame_end_us=record["timestamp_us"],
        sensor_pose=pb.PosePair(start_pose=pose, end_pose=pose),
        image_format=pb.PNG,
    )


def smoke_camera_input(metadata, camera, frame):
    """Separate camera conversion accuracy from image transport parity."""
    request = recorded_request(metadata, camera, frame)
    decoded = translate(request, metadata)
    record = camera["frames"][frame]
    pose_error = float(
        np.abs(np.asarray(decoded["camera_to_world"]) - record["camera_to_world"]).max()
    )
    calibration_error = float(
        np.abs(np.asarray(decoded["intrinsics"]) - record["intrinsics"]).max()
    )
    if pose_error > 1e-6 or calibration_error > 1e-6:
        raise ValueError(
            f"Camera conversion failed: pose={pose_error}, intrinsics={calibration_error}"
        )
    return request, decoded, pose_error, calibration_error


def smoke(worker, stub, out, checkpoint):
    out.mkdir()
    results = []
    for camera in worker.metadata["cameras"]:
        frame = min(4, len(camera["frames"]) - 1)
        request, decoded, pose_error, calibration_error = smoke_camera_input(
            worker.metadata, camera, frame
        )
        record = camera["frames"][frame]
        original = worker.render(
            dict(
                camera=camera["index"],
                frame=frame,
                camera_to_world=record["camera_to_world"],
                intrinsics=record["intrinsics"],
                width=camera["width"],
                height=camera["height"],
                format="PNG",
            )
        )
        # Quaternion conversion projects the stored float32 matrix onto SO(3).
        # Compare transport using identical camera inputs; measure the original
        # matrix difference separately instead of conflating it with RPC errors.
        direct = worker.render(decoded)
        remote = stub.render_rgb(request, timeout=300).image_bytes
        for label, payload in (
            ("original", original),
            ("direct", direct),
            ("rpc", remote),
        ):
            (out / f'{camera["name"]}-{label}.png').write_bytes(payload)
        a, b = [
            np.asarray(Image.open(io.BytesIO(v)).convert("RGB")).astype(int)
            for v in (direct, remote)
        ]
        maximum = int(np.abs(a - b).max())
        original_array = np.asarray(
            Image.open(io.BytesIO(original)).convert("RGB")
        ).astype(int)
        original_difference = np.abs(original_array - a)
        result = dict(
            camera=camera["name"],
            pose_max_abs_error=pose_error,
            intrinsics_max_abs_error=calibration_error,
            original_matrix_max_byte_difference=int(original_difference.max()),
            original_matrix_mean_byte_difference=float(original_difference.mean()),
            rpc_max_byte_error=maximum,
        )
        results.append(result)
        report = out / "report.json"
        report.write_text(json.dumps(results, indent=2) + "\n")
        if maximum > 2:
            raise ValueError(
                f"RPC/direct parity failed with identical camera inputs: {maximum}/255"
            )
        # Replay with trained camera refinement, compared separately to the saved pilot.
        replay = worker.render(
            dict(camera=camera["index"], frame=frame, recorded_replay=True)
        )
        short = camera["name"][: -len("_camera")]  # front, front_left, ... as the pilot names previews
        preview = Path(checkpoint) / "previews" / f"{frame:03d}_{short}.png"
        with Image.open(preview) as saved:
            saved = np.asarray(saved.convert("RGB"))[:, saved.width // 2 :].astype(int)
        replay_array = np.asarray(Image.open(io.BytesIO(replay))).astype(int)
        if saved.shape != replay_array.shape or np.abs(saved - replay_array).max() > 2:
            raise ValueError("Checkpoint replay differs from saved preview")
        shifted = recorded_request(worker.metadata, camera, frame)
        R = np.array(camera["frames"][frame]["camera_to_world"])[:3, :3]
        delta = R[:, 0] * 0.5  # half a metre along the camera-right axis
        for p in (shifted.sensor_pose.start_pose, shifted.sensor_pose.end_pose):
            p.vec.x += delta[0]
            p.vec.y += delta[1]
            p.vec.z += delta[2]
        moved = stub.render_rgb(shifted, timeout=300).image_bytes
        moved_array = np.asarray(Image.open(io.BytesIO(moved))).astype(int)
        difference = float(np.abs(b - moved_array).mean())
        if difference <= 0:
            raise ValueError("Shifted pose did not change the rendered image")
        (out / f'{camera["name"]}-right-0.5m.png').write_bytes(moved)
        result["shifted_mean_byte_difference"] = difference
        result["passed"] = True
        report.write_text(json.dumps(results, indent=2) + "\n")
    (out / "report.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        "PASS: saved-checkpoint replay, RGB RPC parity and shifted-pose image response",
        flush=True,
    )


def image_array(payload):
    return np.asarray(Image.open(io.BytesIO(payload)).convert("RGB")).astype(int)


def project_box(camera, frame, actor, object_to_world):
    """Pixel bounds of an actor box in one recorded camera, or None if behind it."""
    record = camera["frames"][frame]
    corners = np.array(
        [[x, y, z, 1] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
    )
    corners[:, :3] *= actor["size"]
    points = np.linalg.inv(record["camera_to_world"]) @ object_to_world @ corners.T
    if (points[2] <= 0.5).any():
        return None
    pixels = (np.asarray(record["intrinsics"]) @ points[:3]) / points[2]
    left, top = np.clip(pixels[:2].min(axis=1), 0, [camera["width"], camera["height"]])
    right, bottom = np.clip(
        pixels[:2].max(axis=1), 0, [camera["width"], camera["height"]]
    )
    if right - left < 8 or bottom - top < 8:
        return None
    return [int(left), int(top), int(np.ceil(right)), int(np.ceil(bottom))]


def choose_actor(metadata):
    """Nearest fully visible rigid actor in the front camera on a training frame."""
    camera = metadata["cameras"][0]
    test = set(metadata["test_frames"])
    candidates = []
    for frame in range(len(camera["frames"])):
        if frame in test or frame == 0 or frame == len(camera["frames"]) - 1:
            continue
        c2w = np.asarray(camera["frames"][frame]["camera_to_world"])
        for actor in metadata["actors"]:
            pose = actor["frames"][frame]
            if actor["node"] != "RigidNodes" or pose is None:
                continue
            box = project_box(camera, frame, actor, np.asarray(pose))
            if box is None or box[0] == 0 or box[2] == camera["width"]:
                continue
            distance = float(np.linalg.norm(np.asarray(pose)[:3, 3] - c2w[:3, 3]))
            candidates.append((distance, frame, actor["track_id"], box))
    if not candidates:
        raise ValueError("No fully visible rigid actor in the front camera")
    return camera, *min(candidates)


def actor_request(metadata, camera, frame, poses):
    request = recorded_request(metadata, camera, frame)
    for track_id, matrix in poses.items():
        pose = matrix_pose(matrix)
        request.dynamic_objects.add(
            track_id=track_id, pose_pair=pb.PosePair(start_pose=pose, end_pose=pose)
        )
    return request


def actor_smoke(worker, stub, out):
    """Explicit recorded actors must match recorded rendering; edits must show."""
    out.mkdir()
    metadata = worker.metadata
    camera, distance, frame, track_id, box = choose_actor(metadata)
    actors = {a["track_id"]: a for a in metadata["actors"]}
    recorded = {
        key: actor["frames"][frame]
        for key, actor in actors.items()
        if actor["frames"][frame] is not None
    }
    base = recorded_request(metadata, camera, frame)
    baseline = worker.render(translate(base, metadata))
    left, top, right, bottom = box
    inside = np.zeros((camera["height"], camera["width"]), dtype=bool)
    inside[top:bottom, left:right] = True
    pose = np.asarray(recorded[track_id])
    moved = pose.copy()
    moved[:3, 3] += pose[:3, 0] * 3.0  # three metres along the actor box x axis
    cases = dict(
        explicit=recorded,
        hidden={k: v for k, v in recorded.items() if k != track_id},
        moved={**recorded, track_id: moved.tolist()},
    )
    report = dict(
        camera=camera["name"],
        frame=frame,
        track_id=track_id,
        actor_distance_m=distance,
        actor_box_px=box,
        visible_actors=len(recorded),
    )
    (out / "baseline.png").write_bytes(baseline)
    for label, poses in cases.items():
        payload = stub.render_rgb(
            actor_request(metadata, camera, frame, poses), timeout=300
        ).image_bytes
        (out / f"{label}.png").write_bytes(payload)
        difference = np.abs(image_array(payload) - image_array(baseline)).max(axis=2)
        report[label] = dict(
            max_byte_difference=int(difference.max()),
            mean_inside_box=float(difference[inside].mean()),
            mean_outside_box=float(difference[~inside].mean()),
        )
    restored = worker.render(translate(base, metadata))
    report["restored_max_byte_difference"] = int(
        np.abs(image_array(restored) - image_array(baseline)).max()
    )
    errors = {}
    for label, request, expected in (
        (
            "unknown_track",
            actor_request(metadata, camera, frame, {"not-an-actor": pose}),
            grpc.StatusCode.UNIMPLEMENTED,
        ),
        (
            "duplicate_track",
            actor_request(metadata, camera, frame, {track_id: pose}),
            grpc.StatusCode.INVALID_ARGUMENT,
        ),
    ):
        if label == "duplicate_track":
            request.dynamic_objects.append(request.dynamic_objects[0])
        try:
            stub.render_rgb(request, timeout=300)
            errors[label] = "accepted"
        except grpc.RpcError as error:
            errors[label] = error.code().name
        if errors[label] != expected.name:
            raise ValueError(f"{label}: expected {expected.name}, got {errors[label]}")
    report["rejections"] = errors
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["explicit"]["max_byte_difference"] > 2:
        raise ValueError("Explicit recorded actor poses do not reproduce the recorded render")
    if report["restored_max_byte_difference"] > 2:
        raise ValueError("Actor state was not restored after overrides")
    for label in ("hidden", "moved"):
        if report[label]["mean_inside_box"] <= 1:
            raise ValueError(f"{label} actor did not change its image region")
    print(
        f"PASS: actor overrides ({track_id}, {camera['name']} frame {frame}): explicit "
        "recorded parity, hidden and moved actor changed, state restored",
        flush=True,
    )


def choose_replay_actor(metadata, track_id=None):
    """Rigid actor seen in most front-camera frames, preferring one that moves."""
    camera = metadata["cameras"][0]
    scores = []
    for actor in metadata["actors"]:
        if actor["node"] != "RigidNodes" or (track_id and actor["track_id"] != track_id):
            continue
        poses = [(f, np.asarray(p)) for f, p in enumerate(actor["frames"]) if p]
        seen = sum(project_box(camera, f, actor, p) is not None for f, p in poses)
        travel = float(np.linalg.norm(poses[-1][1][:3, 3] - poses[0][1][:3, 3])) if poses else 0
        scores.append((seen > 0 and travel > 2, seen, travel, actor["track_id"]))
    if track_id and not scores:
        raise ValueError(f"{track_id} is not a rigid actor in this checkpoint")
    moving, seen, travel, chosen = max(scores, default=(False, 0, 0, None))
    if not seen:
        raise ValueError("No rigid actor appears in the front camera")
    return chosen, seen, travel


def choose_pedestrian(metadata):
    """Deformable actor seen largest/most often in any camera, or None."""
    best = None
    for actor in metadata["actors"]:
        if actor["node"] != "DeformableNodes":
            continue
        views = 0
        for camera in metadata["cameras"]:
            for frame, pose in enumerate(actor["frames"]):
                box = pose and project_box(camera, frame, actor, np.asarray(pose))
                views += bool(box) and box[3] - box[1] >= 40
        if views and (best is None or views > best[0]):
            best = (views, actor["track_id"])
    return best and best[1]


def pedestrian_in_path(metadata, rig, track_id, ahead_m, after_us=1_600_000,
                       motion="standing", offset_m=3.0, speed_mps=1.0):
    """Per-frame poses putting a pedestrian on the recorded ego path, at the point
    ahead_m beyond the ego's recorded position after_us into the clip (the policy
    handover).

    standing: it stands there for the whole clip, in its best-observed pose turned
    about the vertical so the observed side faces the approaching ego.
    backing: it starts offset_m to the side it was recorded on, facing away from
    the path (box x axis = facing), and from after_us walks backwards at speed_mps
    until it stands in the middle of the path.
    Heights keep the observed height above the ego ground (flat road assumed).
    """
    actor = next(a for a in metadata["actors"] if a["track_id"] == track_id)
    best = None
    for camera in metadata["cameras"]:
        for frame, pose in enumerate(actor["frames"]):
            box = pose and project_box(camera, frame, actor, np.asarray(pose))
            if box and (best is None or box[3] - box[1] > best[0]):
                best = (box[3] - box[1], frame, camera)
    if best is None:
        raise ValueError(f"{track_id} is never visible in a camera")
    _, frame, camera = best
    observed = np.asarray(actor["frames"][frame])
    times = rig["timestamps_us"]
    rigs = [np.asarray(p) for p in rig["rig_to_local"]]
    positions = np.array([p[:3, 3] for p in rigs])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1))])
    start = scene.pose_at(times, rigs, times[0] + after_us)[:3, 3]
    nearest = int(np.argmin(np.linalg.norm(positions[:, :2] - start[:2], axis=1)))
    target = arc[nearest] + ahead_m
    if target > arc[-1]:
        raise ValueError(f"The recorded path is only {arc[-1] - arc[nearest]:.1f} m long after the handover")
    k = min(int(np.searchsorted(arc, target, side="right")) - 1, len(arc) - 2)
    share = (target - arc[k]) / max(arc[k + 1] - arc[k], 1e-9)
    point = positions[k] + share * (positions[k + 1] - positions[k])
    tangent = (positions[k + 1] - positions[k]) / max(np.linalg.norm(positions[k + 1] - positions[k]), 1e-9)
    height = observed[2, 3] - rigs[frame][2, 3]
    info = dict(track_id=track_id, motion=motion, ahead_m=ahead_m, after_us=after_us,
                observed_frame=frame, observed_camera=camera["name"])
    if motion == "standing":
        to_camera = np.asarray(camera["frames"][frame]["camera_to_world"])[:3, 3] - observed[:3, 3]
        # Turn so the observed side faces back along the path, towards the ego.
        yaw = np.arctan2(-tangent[1], -tangent[0]) - np.arctan2(to_camera[1], to_camera[0])
        pose = np.eye(4)
        pose[:3, :3] = rotation_about([0, 0, 1], yaw) @ observed[:3, :3]
        pose[:3, 3] = [point[0], point[1], point[2] + height]
        info["position_local_m"] = pose[:3, 3].tolist()
        return [pose.tolist()] * len(actor["frames"]), info
    if motion != "backing":
        raise ValueError("motion must be standing or backing")
    left = np.array([-tangent[1], tangent[0], 0.0])
    # Same side of the road as recorded, judged from the ego's left at that frame.
    side = 1.0 if (observed[:3, 3] - rigs[frame][:3, 3]) @ rigs[frame][:3, 1] >= 0 else -1.0
    outward = side * left
    facing = observed[:3, 0]
    yaw = np.arctan2(outward[1], outward[0]) - np.arctan2(facing[1], facing[0])
    rotation = rotation_about([0, 0, 1], yaw) @ observed[:3, :3]
    poses = []
    for f in range(len(actor["frames"])):
        walked = min(offset_m, speed_mps * max(0.0, (times[f] - times[0] - after_us) / 1e6))
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = point + outward * (offset_m - walked)
        pose[2, 3] = point[2] + height
        poses.append(pose.tolist())
    info.update(offset_m=offset_m, speed_mps=speed_mps, side="left" if side > 0 else "right",
                path_point_local_m=point.tolist())
    return poses, info


def rotation_about(axis, angle):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def braking_path(actor, times, start_after=2.0, deceleration=4.0):
    """Recorded path re-timed so the actor brakes to a stop, or None if too slow."""
    visible = [f for f, p in enumerate(actor["frames"]) if p]
    poses = [np.asarray(actor["frames"][f]) for f in visible]
    arc = np.concatenate(
        [[0], np.cumsum([np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(poses, poses[1:])])]
    )
    t = (np.asarray([times[f] for f in visible]) - times[visible[0]]) / 1e6
    i = int(np.searchsorted(t, start_after))
    if i < 1 or i >= len(t) - 1:
        return None
    speed = (arc[i + 1] - arc[i - 1]) / (t[i + 1] - t[i - 1])
    if speed < 1:
        return None
    path = {}
    for j, frame in enumerate(visible):
        tau = max(0.0, t[j] - t[i])
        tau = min(tau, speed / deceleration)
        target = arc[min(j, i)] + (speed * tau - 0.5 * deceleration * tau * tau if j > i else 0)
        k = min(int(np.searchsorted(arc, target, side="right")) - 1, len(arc) - 2)
        share = (target - arc[k]) / max(arc[k + 1] - arc[k], 1e-9)
        pose = poses[k].copy()
        pose[:3, 3] = poses[k][:3, 3] + share * (poses[k + 1][:3, 3] - poses[k][:3, 3])
        path[frame] = pose.tolist()
    return dict(path=path, start_frame=visible[i], speed_mps=float(speed),
                deceleration_mps2=deceleration)


def crossing_path(metadata, track_id, frames, ahead=30.0, anchor=None, start=None, speed=1.4):
    """Pedestrian walking across the road ahead of the recorded ego path.

    The crossing point is `ahead` metres in front of the front camera at frame
    `anchor` (default: mid-clip); the walk starts 4 m to the left at frame `start`
    (default: 3/8 of the clip). Height relative to the camera and the body
    orientation come from the actor's recorded poses.
    """
    anchor = frames // 2 if anchor is None else anchor
    start = frames * 3 // 8 if start is None else start
    camera = metadata["cameras"][0]
    actor = next(a for a in metadata["actors"] if a["track_id"] == track_id)
    c2w = np.asarray(camera["frames"][anchor]["camera_to_world"])
    right, up, forward = c2w[:3, 0], -c2w[:3, 1], c2w[:3, 2]
    visible = [f for f, p in enumerate(actor["frames"]) if p]
    first, last = (np.asarray(actor["frames"][f]) for f in (visible[0], visible[-1]))
    seen_camera = np.asarray(camera["frames"][visible[0]]["camera_to_world"])[:3, 3]
    height = float(up @ (first[:3, 3] - seen_camera))
    rotation = first[:3, :3]
    walked = last[:3, 3] - first[:3, 3]
    walked -= up * (up @ walked)
    if np.linalg.norm(walked) > 1:
        heading = walked / np.linalg.norm(walked)
        angle = np.arctan2(up @ np.cross(heading, right), heading @ right)
        rotation = rotation_about(up, angle) @ rotation
    centre = c2w[:3, 3] + forward * ahead + up * height
    times = [f["timestamp_us"] for f in camera["frames"]]
    path = {}
    for frame in range(start, frames):
        pose = np.eye(4)
        pose[:3, :3] = rotation
        walked = speed * (times[frame] - times[start]) / 1e6
        pose[:3, 3] = centre + right * (walked - 4.0)
        path[frame] = pose.tolist()
    return dict(path=path, ahead_m=ahead, anchor_frame=anchor, start_frame=start,
                speed_mps=speed, height_m=height)


def replay_variants(metadata, track_id, pedestrian=None, rig=None):
    """Per-frame actor poses (and optional recolouring) for each open-loop variant."""
    camera = metadata["cameras"][0]
    frames = len(camera["frames"])
    times = [f["timestamp_us"] for f in camera["frames"]]
    actor = next(a for a in metadata["actors"] if a["track_id"] == track_id)
    visible = [f for f, p in enumerate(actor["frames"]) if p]
    first = np.asarray(actor["frames"][visible[0]])
    # One fixed world offset: 3 m along the front camera's right axis at frame 0.
    right = np.asarray(camera["frames"][0]["camera_to_world"])[:3, 0] * 3.0
    braking = braking_path(actor, times)
    deformable = {a["track_id"] for a in metadata["actors"] if a["node"] == "DeformableNodes"}
    crossing = pedestrian and crossing_path(metadata, pedestrian, frames)
    backing = None
    if pedestrian and rig:
        try:
            backing = pedestrian_in_path(metadata, rig, pedestrian, 15.0, motion="backing")
        except ValueError as error:
            print(f"No pedestrian_backing variant: {error}", flush=True)
    names = ["recorded", "hidden", "shifted", "stopped", "recolour", "braking",
             "pedestrians_hidden", "pedestrian_crossing", "pedestrian_backing"]
    variants = {name: [] for name in names}
    red = [dict(track_id=track_id, color=[0.75, 0.06, 0.05])]
    for frame in range(frames):
        recorded = {
            a["track_id"]: a["frames"][frame]
            for a in metadata["actors"]
            if a["frames"][frame] is not None and a["override_supported"]
        }
        others = {k: v for k, v in recorded.items() if k != track_id}
        shifted = dict(others)
        if track_id in recorded:
            pose = np.asarray(recorded[track_id]).copy()
            pose[:3, 3] += right
            shifted[track_id] = pose.tolist()
        stopped = dict(others)
        if frame >= visible[0]:  # stays where it first appeared, for the rest of the clip
            stopped[track_id] = first.tolist()
        brake = dict(recorded)
        if braking and frame in braking["path"]:
            brake[track_id] = braking["path"][frame]
        cross = {k: v for k, v in recorded.items() if k != pedestrian}
        if crossing and frame in crossing["path"]:
            cross[pedestrian] = crossing["path"][frame]
        back = dict(recorded)
        if backing:
            back[pedestrian] = backing[0][frame]
        for name, poses, appearance in (
            ("recorded", recorded, None),
            ("hidden", others, None),
            ("shifted", shifted, None),
            ("stopped", stopped, None),
            ("recolour", recorded, red),
            ("braking", brake, None),
            ("pedestrians_hidden", {k: v for k, v in recorded.items() if k not in deformable}, None),
            ("pedestrian_crossing", cross, None),
            ("pedestrian_backing", back, None),
        ):
            variants[name].append(dict(actors=poses, appearance=appearance))
    details = dict(
        recorded="all reconstructed actors at their recorded poses",
        hidden=f"{track_id} removed",
        shifted=f"{track_id} moved 3 m along the frame-0 camera-right axis",
        stopped=f"{track_id} held at the pose where it first appears",
        recolour=f"{track_id} recoloured red, keeping relative shading",
        braking=(
            f"{track_id} follows its recorded path but brakes from "
            f"{braking['speed_mps']:.1f} m/s at {braking['deceleration_mps2']} m/s^2 "
            f"from frame {braking['start_frame']}"
            if braking else f"{track_id} too slow to brake; same as recorded"
        ),
        pedestrians_hidden=f"all {len(deformable)} deformable actors removed",
        pedestrian_crossing=(
            f"{pedestrian} walks across {crossing['ahead_m']} m ahead of the frame-"
            f"{crossing['anchor_frame']} front camera at {crossing['speed_mps']} m/s "
            f"from frame {crossing['start_frame']}; never observed from this viewpoint"
            if crossing else "no deformable actor observed; same as recorded"
        ),
        pedestrian_backing=(
            f"{pedestrian} starts {backing[1]['offset_m']} m {backing[1]['side']} of the ego path, "
            f"15 m ahead of the recorded ego at 1.6 s, facing away from the path, then walks "
            f"backwards into the middle of the path at {backing[1]['speed_mps']} m/s from 1.6 s"
            if backing else "no pedestrian or rig model; same as recorded"
        ),
    )
    return variants, details


def labelled(payload, label, width):
    from PIL import ImageDraw

    image = Image.open(io.BytesIO(payload)).convert("RGB")
    image = image.resize((width, round(image.height * width / image.width)))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 8 * len(label) + 12, 18), fill=(0, 0, 0))
    draw.text((6, 4), label, fill=(255, 255, 255))
    return image


def replay(worker, out, track_id=None, rig=None):
    """Open-loop replay of the recorded front-camera path with actor variants."""
    out.mkdir()
    metadata = worker.metadata
    if any(not a["override_supported"] for a in metadata["actors"]):
        raise ValueError("Replay variants need every actor to support overrides")
    camera = metadata["cameras"][0]
    track_id, seen, travel = choose_replay_actor(metadata, track_id)
    pedestrian = choose_pedestrian(metadata)
    variants, details = replay_variants(metadata, track_id, pedestrian, rig)
    frames = {name: [] for name in variants}
    report = dict(
        camera=camera["name"],
        track_id=track_id,
        front_camera_frames_with_actor=seen,
        actor_travel_m=travel,
        pedestrian=pedestrian,
        variants=details,
        mode="open loop: recorded ego camera path; no policy, controller or physics",
        mean_byte_difference_vs_recorded={},
    )
    started = time.monotonic()
    for frame in range(len(camera["frames"])):
        for name, states in variants.items():
            state = states[frame]
            decoded = translate(
                actor_request(metadata, camera, frame, state["actors"]), metadata, "requested"
            )
            if state["appearance"]:
                decoded["appearance"] = state["appearance"]
            payload = worker.render(decoded)
            (out / name).mkdir(exist_ok=True)
            (out / name / f"{frame:03d}.png").write_bytes(payload)
            frames[name].append(payload)
        print(f"Rendered frame {frame + 1}/{len(camera['frames'])}", flush=True)
    for name, payloads in frames.items():
        report["mean_byte_difference_vs_recorded"][name] = float(
            np.mean(
                [
                    np.abs(image_array(a) - image_array(b)).mean()
                    for a, b in zip(payloads, frames["recorded"])
                ]
            )
        )
    times = [f["timestamp_us"] for f in camera["frames"]]
    duration = max(20, round((times[-1] - times[0]) / 1000 / (len(times) - 1)))
    for name, payloads in frames.items():
        images = [labelled(p, name, 480) for p in payloads]
        images[0].save(
            out / f"{name}.gif", save_all=True, append_images=images[1:],
            duration=duration, loop=0,
        )
    grid = []
    for i in range(len(camera["frames"])):
        tiles = [labelled(frames[name][i], name, 480) for name in variants]
        w, h = tiles[0].size
        rows = (len(tiles) + 1) // 2
        sheet = Image.new("RGB", (2 * w, rows * h))
        for j, tile in enumerate(tiles):
            sheet.paste(tile, ((j % 2) * w, (j // 2) * h))
        grid.append(sheet)
    grid[0].save(
        out / "comparison.gif", save_all=True, append_images=grid[1:],
        duration=duration, loop=0,
    )
    report["render_seconds"] = round(time.monotonic() - started, 1)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: replayed {len(grid)} frames x {len(variants)} variants for {track_id}; "
          f"see {out / 'comparison.gif'}", flush=True)


def camera_preview(worker, stub, out, rig, up_m, pitch_down_deg):
    """Every camera at early/middle/late frames: recorded, raised, raised and tilted.

    Each recorded camera pose is moved as the closed loop moves it: back to the
    rig through the time-aligned extrinsic, then out through the offset one.
    Rendered over RPC with recorded actors; no policy, controller or physics.
    """
    if rig is None:
        raise ValueError("Camera preview needs the rig model")
    variants = [("recorded", 0.0, 0.0), (f"up {up_m:g} m", up_m, 0.0)]
    if pitch_down_deg:
        variants.append((f"up {up_m:g} m, {pitch_down_deg:g} deg down", up_m, pitch_down_deg))
    out.mkdir()
    report = dict(
        up_m=up_m, pitch_down_deg=pitch_down_deg, variants=[v[0] for v in variants],
        mode="recorded camera path, recorded actors; no policy, controller or physics",
        cameras={},
    )
    for camera in worker.metadata["cameras"]:
        extrinsic = next(c for c in rig["cameras"] if c["name"] == camera["name"])["camera_to_rig"]
        count = len(camera["frames"])
        frames = sorted({count // 8, count // 2, count - 1 - count // 8})
        rows, differences = [], {name: [] for name, _, _ in variants[1:]}
        for frame in frames:
            to_rig = np.array(camera["frames"][frame]["camera_to_world"]) @ np.linalg.inv(extrinsic)
            tiles, recorded = [], None
            for name, up, pitch in variants:
                request = recorded_request(worker.metadata, camera, frame)
                pose = matrix_pose(to_rig @ scene.offset_camera(extrinsic, up, pitch))
                request.sensor_pose.start_pose.CopyFrom(pose)
                request.sensor_pose.end_pose.CopyFrom(pose)
                payload = stub.render_rgb(request, timeout=300).image_bytes
                slug = name.replace(" ", "-").replace(",", "")
                (out / f"{camera['name']}-{frame:03d}-{slug}.png").write_bytes(payload)
                if recorded is None:
                    recorded = image_array(payload)
                else:
                    differences[name].append(float(np.abs(image_array(payload) - recorded).mean()))
                tiles.append(labelled(payload, f"{name}, frame {frame}", 480))
            rows.append(tiles)
        w, h = rows[0][0].size
        sheet = Image.new("RGB", (len(variants) * w, len(rows) * h))
        for i, tiles in enumerate(rows):
            for j, tile in enumerate(tiles):
                sheet.paste(tile, (j * w, i * h))
        sheet.save(out / f"{camera['name']}-sheet.jpg", quality=92)
        report["cameras"][camera["name"]] = dict(
            frames=frames,
            recorded_height_above_rig_m=float(extrinsic[2][3]),
            mean_byte_difference_vs_recorded={k: float(np.mean(v)) for k, v in differences.items()},
        )
        print(f"Rendered {camera['name']}: frames {frames} x {len(variants)} variants", flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: camera preview; see {out}/*-sheet.jpg", flush=True)


# Rig +y is left (FLU). Recorded path, then one and two metres either side of it.
SLOT_SHIFTS_M = (0.0, 1.0, -1.0, 2.0, -2.0)
# Alpamayo 2 Edge's camera order (rig indices 0, 1, 2, 3, 5, 6).
EDGE_SLOTS = ("camera_cross_left_120fov", "camera_front_wide_120fov", "camera_cross_right_120fov",
              "camera_rear_left_70fov", "camera_rear_right_70fov", "camera_front_tele_30fov")


def shift_label(left_m):
    if left_m == 0:
        return "recorded"
    return f"{abs(left_m):g} m {'left' if left_m > 0 else 'right'}"


def seam_score(payload, lens, boundaries_deg, bottom_fraction=0.4):
    """Mean colour step between horizontally adjacent pixels that straddle a tile
    boundary, relative to the mean step over the same rows: about 1 when the seam
    is invisible. Returns (whole image, bottom rows), or None without boundaries."""
    if not boundaries_deg:
        return None
    image = image_array(payload).astype(float)
    rays = scene.ftheta_rays(lens)
    azimuth = np.degrees(np.arctan2(rays[..., 0], rays[..., 2]))
    if azimuth.shape != image.shape[:2]:
        raise ValueError("Lens and image sizes differ")
    step = np.abs(image[:, 1:] - image[:, :-1]).mean(-1)
    crossing = np.zeros(step.shape, bool)
    for b in boundaries_deg:
        crossing |= (azimuth[:, :-1] < b) & (azimuth[:, 1:] >= b)
    first = int(round(image.shape[0] * (1 - bottom_fraction)))

    def ratio(at, rows):
        # NaN when nothing straddles a boundary or the image has no steps at all.
        return float(at.mean() / rows.mean()) if at.size and rows.mean() > 0 else float("nan")
    return ratio(step[crossing], step), ratio(step[first:][crossing[first:]], step[first:])


def tiling_comparison(worker, metadata, out, catalog, order, rig, width, tilings=("legacy", "blended")):
    """Wide slots at mid-clip on the recorded path, rendered with each tiling side by side,
    with seam scores at each tiling's own boundaries and at the legacy ones."""
    rig_times = rig["timestamps_us"]
    rig_poses = [np.array(p, dtype=float) for p in rig["rig_to_local"]]
    by_slot = {c["logical_id"]: c for c in rig["cameras"]}
    rows, report = [], {}
    for slot in order:
        spec = catalog[slot].intrinsics
        height = round(width * spec.resolution_h / spec.resolution_w)
        lens = scene.ftheta_resized(ftheta_lens(spec), width, height)
        if not any(scene.tile_boundaries_deg(lens, t) for t in tilings):
            continue
        times = by_slot[slot]["timestamps_us"]
        t = int(times[len(times) // 2])
        pose = matrix_pose(scene.pose_at(rig_times, rig_poses, t) @ pose_matrix(catalog[slot].rig_to_camera))
        request = pb.RGBRenderRequest(
            scene_id=metadata["scene_id"], resolution_w=width, resolution_h=height, camera_intrinsics=spec,
            frame_start_us=t, frame_end_us=t, sensor_pose=pb.PosePair(start_pose=pose, end_pose=pose),
            image_format=pb.PNG,
        )
        decoded = translate(request, metadata)
        tiles, scores = [], {}
        legacy_bounds = scene.tile_boundaries_deg(lens, "legacy")
        for tiling in tilings:
            payload = worker.render(dict(decoded, ftheta_tiling=tiling))
            (out / f"{slot}-tiling-{tiling}.png").write_bytes(payload)
            own = seam_score(payload, lens, scene.tile_boundaries_deg(lens, tiling))
            at_legacy = seam_score(payload, lens, legacy_bounds)
            scores[tiling] = dict(boundaries_deg=scene.tile_boundaries_deg(lens, tiling),
                                  seam_score_own=own, seam_score_at_legacy_boundaries=at_legacy)
            label = f"{slot.removeprefix('camera_')} {tiling}; seam (whole/bottom) {own[0]:.2f}/{own[1]:.2f}"
            tiles.append(labelled(payload, label, 640))
        rows.append(tiles)
        report[slot] = dict(frame=len(times) // 2, **scores)
        print(f"Tiling {slot}: " + "; ".join(
            f"{k} seam score {v['seam_score_own'][0]:.2f} whole, {v['seam_score_own'][1]:.2f} bottom"
            for k, v in scores.items()), flush=True)
    if rows:
        w, h = rows[0][0].size
        sheet = Image.new("RGB", (len(tilings) * w, len(rows) * h))
        for i, tiles in enumerate(rows):
            for j, tile in enumerate(tiles):
                sheet.paste(tile, (j * w, i * h))
        sheet.save(out / "tiling-comparison.jpg", quality=92)
    return report


def slot_preview(stub, metadata, out, rig, lenses, mounts=None, shifts=SLOT_SHIFTS_M, width=960,
                 worker=None, tiling=scene.DEFAULT_FTHETA_TILING):
    """Every served lens slot as AlpaSim requests it, on and beside the recorded path.

    For each slot of the camera catalog (lens and camera-to-rig exactly as camera
    discovery reports them), renders over RPC at early, middle and late frames
    with the rig on its recorded pose and shifted sideways by `shifts` metres
    (rig y, left positive), recorded actors, no policy, controller or physics.
    Writes <frame>-sheet.jpg (rows: slots in Edge's order; columns: shifts),
    the PNGs and report.json with each slot's field of view and the mean byte
    difference of every shift from the recorded render. The service's tiling
    renders the sheets; with `worker`, tiling-comparison.jpg also shows each wide
    slot mid-clip with the legacy and blended tilings and their seam scores.
    """
    if rig is None:
        raise ValueError("Slot preview needs the rig model")
    catalog = {c.logical_id: c for c in camera_catalog(rig, lenses, mounts)}
    missing = sorted(k for k, c in catalog.items() if c.intrinsics.WhichOneof("camera_param") != "ftheta_param")
    if not lenses or missing:
        raise ValueError(f"Slot preview needs a lens for every served slot; without one: {missing or sorted(catalog)}")
    order = [s for s in EDGE_SLOTS if s in catalog] + sorted(set(catalog) - set(EDGE_SLOTS))
    rig_times = rig["timestamps_us"]
    rig_poses = [np.array(p, dtype=float) for p in rig["rig_to_local"]]
    by_slot = {c["logical_id"]: c for c in rig["cameras"]}
    out.mkdir()
    report = dict(
        shifts_left_m=list(shifts), variants=[shift_label(s) for s in shifts], slots=order,
        mode="served camera catalog, rig shifted sideways, recorded actors; no policy, controller or physics",
        ftheta_tiling=tiling, cameras={},
    )
    positions = (0.2, 0.5, 0.8)
    rows = {p: [] for p in positions}
    for slot in order:
        entry = catalog[slot]
        camera_to_rig = pose_matrix(entry.rig_to_camera)
        spec = entry.intrinsics
        height = round(width * spec.resolution_h / spec.resolution_w)
        times = by_slot[slot]["timestamps_us"]
        frames = [min(int(p * len(times)), len(times) - 1) for p in positions]
        differences = {shift_label(s): [] for s in shifts if s}
        for position, frame in zip(positions, frames):
            t = int(times[frame])
            rig_pose = scene.pose_at(rig_times, rig_poses, t)
            tiles, recorded = [], None
            for left in shifts:
                shift = np.eye(4)
                shift[1, 3] = left
                pose = matrix_pose(rig_pose @ shift @ camera_to_rig)
                request = pb.RGBRenderRequest(
                    scene_id=metadata["scene_id"], resolution_w=width, resolution_h=height,
                    camera_intrinsics=spec, frame_start_us=t, frame_end_us=t,
                    sensor_pose=pb.PosePair(start_pose=pose, end_pose=pose), image_format=pb.PNG,
                )
                payload = stub.render_rgb(request, timeout=300).image_bytes
                label = shift_label(left)
                (out / f"{slot}-{frame:03d}-{label.replace(' ', '-')}.png").write_bytes(payload)
                if recorded is None:
                    recorded = image_array(payload)
                else:
                    differences[label].append(float(np.abs(image_array(payload) - recorded).mean()))
                tiles.append(labelled(payload, f"{slot.removeprefix('camera_')} {label}, frame {frame}", 384))
            rows[position].append(tiles)
        lens = scene.ftheta_resized(ftheta_lens(spec), width, height)
        hfov, vfov = lens_fov(lens)
        report["cameras"][slot] = dict(
            frames=frames, field_of_view_deg=[hfov, vfov],
            camera_to_rig_translation_m=camera_to_rig[:3, 3].tolist(),
            mean_byte_difference_vs_recorded={k: float(np.mean(v)) for k, v in differences.items()},
        )
        print(f"Rendered {slot} ({hfov:.0f} x {vfov:.0f} deg): frames {frames} x {len(shifts)} shifts", flush=True)
    for position in positions:
        tiles = rows[position]
        w = max(t.width for row in tiles for t in row)
        h = max(t.height for row in tiles for t in row)
        sheet = Image.new("RGB", (len(shifts) * w, len(tiles) * h))
        for i, row in enumerate(tiles):
            for j, tile in enumerate(row):
                sheet.paste(tile, (j * w, i * h))
        sheet.save(out / f"at-{round(position * 100):02d}pct-sheet.jpg", quality=90)
    if worker is not None:
        report["tiling_comparison"] = tiling_comparison(worker, metadata, out, catalog, order, rig, width)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: slot preview; see {out}/at-*-sheet.jpg", flush=True)


def build_rig(metadata, raw, processed, forward_m=0.0):
    """Time-aligned rig model from raw LiDAR poses and processed LiDAR ground."""
    raw, processed = Path(raw), Path(processed) / metadata["sequence"]
    first, count = metadata["first_frame"], len(metadata["cameras"][0]["frames"])
    clouds = [
        np.fromfile(processed / f"lidar/{first + j:03d}.bin", dtype=np.float32).reshape(-1, 5)[:, :3]
        for j in range(0, count, 5)
    ]
    ground, ground_range = scene.ground_height(clouds)
    rig = scene.rig_model(
        metadata,
        json.loads((raw / "lidar/poses.json").read_text()),
        json.loads((raw / "lidar/timestamps.json").read_text()),
        ground,
        forward_m,
    )
    rig["ground_range_m"] = ground_range
    return rig


def lens_fov(lens):
    """Horizontal and vertical field of view (degrees) through the principal point."""
    rays = scene.ftheta_rays(lens)
    cx, cy = (int(round(c)) for c in lens["principal_point"])
    row, column = rays[cy], rays[:, cx]
    across = np.degrees(np.arctan2(row[-1, 0], row[-1, 2]) - np.arctan2(row[0, 0], row[0, 2]))
    down = np.degrees(np.arctan2(column[-1, 1], column[-1, 2]) - np.arctan2(column[0, 1], column[0, 2]))
    return float(across), float(down)


def photo_through_lens(photo, K, lens, rotation=np.eye(3)):
    """A recorded pinhole photo resampled into an f-theta lens at the same pose.

    Lens geometry only (scene.ftheta_rays), independent of the worker's tile
    renderer. K is for the photo's resolution with pixel centres at index + 0.5
    (OmniRe's convention); rotation maps lens rays into the photo camera's axes.
    Returns (H, W, 3) float image and the mask of lens pixels the photo covers.
    """
    rays = scene.ftheta_rays(lens) @ np.asarray(rotation).T
    z = rays[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0][0] * rays[..., 0] / z + K[0][2] - 0.5
        v = K[1][1] * rays[..., 1] / z + K[1][2] - 0.5
    height, width = photo.shape[:2]
    inside = (z > 0.05) & (u >= 0) & (v >= 0) & (u <= width - 1) & (v <= height - 1)
    u, v = np.where(inside, u, 0), np.where(inside, v, 0)
    u0, v0 = np.minimum(u.astype(int), width - 2), np.minimum(v.astype(int), height - 2)
    a, b = (u - u0)[..., None], (v - v0)[..., None]
    out = ((1 - a) * (1 - b) * photo[v0, u0] + a * (1 - b) * photo[v0, u0 + 1]
           + (1 - a) * b * photo[v0 + 1, u0] + a * b * photo[v0 + 1, u0 + 1])
    return out, inside


def ncc(a, b, mask):
    """Normalised cross-correlation of two images' grey levels inside mask."""
    a, b = a[mask].mean(-1), b[mask].mean(-1)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def lens_preview(worker, metadata, lenses, folder, raw, width=960, height=540,
                 tiling=scene.DEFAULT_FTHETA_TILING):
    """Check the wide f-theta renders against the recorded photos, mid-clip.

    For each lens camera: its field of view, and the recorded PandaSet photo
    resampled into the lens (lens maths only) compared with the worker's
    f-theta render at the same pose. If the lens geometry and the tile
    resampling are right, the photo lines up with the render as well as it
    does with OmniRe's own pinhole render, and better than with the lens 5%
    zoomed in or out or turned 2 degrees. Writes <slot>.png (PandaSet render |
    f-theta render | photo blended into it, its edge in magenta) and check.json;
    raises if any camera fails.
    """
    from PIL import ImageDraw

    folder.mkdir()
    results = {}
    for camera in metadata["cameras"]:
        logical = scene.LOGICAL_IDS[camera["name"]]
        if logical not in lenses:
            continue
        frame = len(camera["frames"]) // 2
        record = camera["frames"][frame]
        base = dict(camera=camera["index"], frame=frame, camera_to_world=record["camera_to_world"],
                    format="PNG", quality=95)
        narrow = worker.render(dict(base, width=camera["width"], height=camera["height"],
                                    intrinsics=record["intrinsics"]))
        lens = scene.ftheta_resized(lenses[logical], width, height)
        wide = worker.render(dict(base, width=width, height=height, ftheta=lens, ftheta_tiling=tiling))
        # PandaSet names frames 00..79; converted PhysicalAI-AV clips 000..199.
        index = metadata["first_frame"] + frame
        folder_raw = Path(raw) / "camera" / camera["name"]
        path = next((p for p in (folder_raw / f"{index:02d}.jpg", folder_raw / f"{index:03d}.jpg") if p.exists()),
                    folder_raw / f"{index:02d}.jpg")
        photo_image = Image.open(path).convert("RGB")
        photo = np.asarray(photo_image, dtype=float)
        # Recorded intrinsics are for the rendered resolution; scale to the photo's.
        S = np.diag([photo.shape[1] / camera["width"], photo.shape[0] / camera["height"], 1.0])
        K = S @ np.asarray(record["intrinsics"])
        rendered = np.asarray(Image.open(io.BytesIO(wide)).convert("RGB"), dtype=float)
        through, mask = photo_through_lens(photo, K, lens)
        pinhole = np.asarray(Image.open(io.BytesIO(narrow)).convert("RGB"), dtype=float)
        small = np.asarray(photo_image.resize((camera["width"], camera["height"]), Image.BILINEAR), dtype=float)
        hfov, vfov = lens_fov(lens)
        result = dict(
            photo=str(path), horizontal_fov_deg=hfov, vertical_fov_deg=vfov,
            photo_covers_fraction=float(mask.mean()),
            ncc_photo_vs_ftheta_render=ncc(through, rendered, mask),
            ncc_photo_vs_pinhole_render=ncc(small, pinhole, np.ones(pinhole.shape[:2], bool)),
        )
        perturbed = {}
        for name, scale, angle in (("zoom_in_5pct", 1.05, 0.0), ("zoom_out_5pct", 1 / 1.05, 0.0),
                                   ("yaw_left_2deg", 1.0, -2.0), ("yaw_right_2deg", 1.0, 2.0)):
            # Wrong geometry: photo focal length scaled, or the photo camera turned.
            K2 = np.asarray(K, dtype=float).copy()
            K2[0, 0] *= scale
            K2[1, 1] *= scale
            other, other_mask = photo_through_lens(photo, K2, lens, scene.yaw(angle))
            perturbed[name] = ncc(other, rendered, mask & other_mask)
        result["ncc_wrong_geometry"] = perturbed
        best_wrong = max(perturbed.values())
        result["passed"] = bool(
            result["ncc_photo_vs_ftheta_render"] > best_wrong + 0.02
            and result["ncc_photo_vs_ftheta_render"] > result["ncc_photo_vs_pinhole_render"] - 0.1
        )
        results[logical] = result
        print(f"{logical}: field of view {hfov:.1f} x {vfov:.1f} deg; recorded photo vs f-theta render "
              f"NCC {result['ncc_photo_vs_ftheta_render']:.3f} (pinhole render {result['ncc_photo_vs_pinhole_render']:.3f}; "
              f"wrong geometry at most {best_wrong:.3f}): {'PASS' if result['passed'] else 'FAIL'}", flush=True)
        blend = rendered.copy()
        blend[mask] = 0.5 * rendered[mask] + 0.5 * through[mask]
        edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
        blend[edge] = (255, 0, 255)
        blended = io.BytesIO()
        Image.fromarray(blend.clip(0, 255).astype(np.uint8)).save(blended, format="PNG")
        tiles = [labelled(narrow, f"{camera['name']} (PandaSet render)", 640),
                 labelled(wide, f"{logical} (f-theta render, {hfov:.0f} deg)", 640),
                 labelled(blended.getvalue(), "recorded photo through the lens, 50% blend", 640)]
        sheet = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)))
        for k, tile in enumerate(tiles):
            sheet.paste(tile, (k * 640, 0))
        sheet.save(folder / f"{logical}.png")
    (folder / "check.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Lens previews: {folder}", flush=True)
    failed = sorted(k for k, r in results.items() if not r["passed"])
    if failed:
        raise RuntimeError(f"Lens check FAILED for {failed}; see {folder / 'check.json'}")
    print("PASS: wide-lens renders match the recorded photos", flush=True)


def check_artifact(path, metadata, rig, alpasim_source=None):
    """Load the artifact with AlpaSim's own parser and summarise it."""
    if alpasim_source:
        # AlpaSim's own launchers expose its packages from source the same way.
        sys.path.insert(0, str(Path(alpasim_source) / "src/utils"))
    from alpasim_utils.artifact import Artifact

    artifact = Artifact(str(path))
    names = sorted(c.logical_name for c in artifact.rig.camera_ids)
    expected = sorted(c["logical_id"] for c in rig["cameras"])
    if artifact.scene_id != metadata["scene_id"] or names != expected:
        raise ValueError(f"Artifact cameras {names} != {expected}")
    return dict(
        scene_id=artifact.scene_id,
        uuid=artifact.metadata.uuid,
        rig_time_range_us=[rig["timestamps_us"][0], rig["timestamps_us"][-1]],
        cameras=names,
        tracks=len(artifact.traffic_objects),
        ground_z_in_lidar_m=rig["ground_z_in_lidar_m"],
        ground_range_m=rig["ground_range_m"],
        camera_height_above_ground_m={
            c["logical_id"]: c["camera_to_rig"][2][3] for c in rig["cameras"]
        },
        camera_extrinsic_scatter={
            c["logical_id"]: [c["max_translation_error_m"], c["max_rotation_error_deg"]]
            for c in rig["cameras"]
        },
    )


def export_scene(metadata, rig, folder, alpasim_source=None):
    """Write <scene_id>.usdz once AlpaSim's own loader accepts it."""
    folder.mkdir()
    path = folder / f"{metadata['scene_id']}.usdz"
    # Checked under a temporary name: a failure leaves no usable-looking file.
    checking = folder / f".checking-{metadata['scene_id']}.usdz"
    scene.write_artifact(checking, scene.artifact_files(metadata, rig))
    try:
        report = dict(
            artifact=str(path), **check_artifact(checking, metadata, rig, alpasim_source)
        )
    except BaseException:
        checking.unlink()
        raise
    checking.rename(path)
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-python", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--alpasim-source", help="AlpaSim checkout, for the scene loader check")
    parser.add_argument(
        "--lenses", type=Path,
        help="NVIDIA scene USDZ whose f-theta calibration replaces PandaSet lenses in camera discovery",
    )
    parser.add_argument(
        "--lens-mount", choices=("pandaset", "nvidia"), default="pandaset",
        help="Orientation of the --lenses cameras: PandaSet's cameras' or NVIDIA's own mount",
    )
    parser.add_argument("--actors", choices=("recorded", "requested"), default="recorded")
    parser.add_argument("--weatheredit", help="Pinned WeatherEdit checkout, for --precipitation")
    parser.add_argument("--precipitation",
                        help="WeatherEdit particles in every RPC render: rainy|snowy,COUNT,SEED,FALL_MPS")
    parser.add_argument(
        "--rig-forward-m",
        type=float,
        default=0.0,
        help="Rig origin ahead of the LiDAR-pose origin (no rear-axle calibration)",
    )
    tests = parser.add_mutually_exclusive_group()
    tests.add_argument("--smoke", action="store_true")
    tests.add_argument("--actor-smoke", action="store_true")
    tests.add_argument("--replay", action="store_true")
    tests.add_argument("--export", action="store_true", help="Write and check the scene artifact, then exit")
    tests.add_argument("--camera-preview", action="store_true",
                       help="Render every camera recorded, raised (--camera-up-m) and tilted (--camera-pitch-down-deg)")
    tests.add_argument("--slot-preview", action="store_true",
                       help="Render every served lens slot on and beside the recorded path (needs --lenses)")
    parser.add_argument("--ftheta-tiling", choices=sorted(scene.FTHETA_TILINGS), default=scene.DEFAULT_FTHETA_TILING,
                        help="How wide f-theta lenses are assembled from pinhole tiles (legacy: hard seams)")
    parser.add_argument("--camera-up-m", type=float, default=0.0)
    parser.add_argument("--camera-pitch-down-deg", type=float, default=0.0)
    parser.add_argument("--track", help="Replay actor track id (default: chosen)")
    parser.add_argument(
        "--pedestrian-ahead", type=float,
        help="Scene export: hold a pedestrian on the ego path this many metres ahead of the handover",
    )
    parser.add_argument("--pedestrian", help="Pedestrian track for --pedestrian-ahead (default: best observed)")
    parser.add_argument("--pedestrian-motion", choices=("standing", "backing"), default="standing")
    args = parser.parse_args()
    testing = args.smoke or args.actor_smoke or args.replay or args.camera_preview or args.slot_preview
    if args.slot_preview and not args.lenses:
        parser.error("--slot-preview needs --lenses (a scene USDZ or a converted clip's lenses.json)")
    if args.pedestrian_ahead is not None and (testing or not 0 < args.pedestrian_ahead <= 200):
        parser.error("--pedestrian-ahead needs serve/--export mode and 0 < metres <= 200")
    if args.camera_preview and not (
        0 < abs(args.camera_up_m) <= 3 and abs(args.camera_pitch_down_deg) <= 30
    ):
        parser.error("--camera-preview needs 0 < |--camera-up-m| <= 3 and |--camera-pitch-down-deg| <= 30")
    if args.actor_smoke or args.replay:
        args.actors = "requested"
    precipitation = None
    if args.precipitation:
        if not args.weatheredit:
            parser.error("--precipitation needs --weatheredit")
        try:
            precipitation = parse_precipitation(args.precipitation)
        except ValueError as error:
            parser.error(str(error))
    if not testing and not args.export and args.actors != "requested":
        # AlpaSim sends every exported track with each request.
        parser.error("Serving AlpaSim requires --actors requested")
    worker = Worker(
        [
            args.worker_python,
            "-u",
            str(Path(__file__).with_name("backend.py")),
            args.source,
            args.checkpoint,
            args.processed,
            args.raw,
            *([args.weatheredit] if args.precipitation else []),
        ]
    )
    server = grpc.server(
        ThreadPoolExecutor(max_workers=1),
        options=[("grpc.max_send_message_length", 64 * 1024 * 1024)],
    )
    try:
        ids = scene.configure_logical_ids(args.raw)
        missing = [c["name"] for c in worker.metadata["cameras"] if c["name"] not in ids]
        if missing:
            raise ValueError(f"No Alpamayo camera slot for {missing}; six-camera checkpoints need a "
                             "PhysicalAI-AV conversion (physicalai-av.json) naming each folder's source")
        print(f"Camera slots: {json.dumps({c['name']: ids[c['name']] for c in worker.metadata['cameras']})}",
              flush=True)
        (args.output / "scene-metadata.json").write_text(
            json.dumps(worker.metadata, indent=2) + "\n"
        )
        rig = None
        try:
            rig = build_rig(worker.metadata, args.raw, args.processed, args.rig_forward_m)
            (args.output / "rig.json").write_text(json.dumps(rig, indent=2) + "\n")
            metadata, edit = worker.metadata, None
            if args.pedestrian_ahead is not None:
                track = args.pedestrian or choose_pedestrian(worker.metadata)
                if track is None:
                    raise ValueError("No pedestrian to place")
                frames, edit = pedestrian_in_path(
                    worker.metadata, rig, track, args.pedestrian_ahead, motion=args.pedestrian_motion
                )
                metadata = dict(worker.metadata, actors=[
                    dict(a, frames=frames) if a["track_id"] == track else a
                    for a in worker.metadata["actors"]
                ])
                print(f"Scene edit: {json.dumps(edit)}", flush=True)
            report = export_scene(metadata, rig, args.output / "scene", args.alpasim_source)
            if edit:
                (args.output / "scene" / "edit.json").write_text(json.dumps(edit, indent=2) + "\n")
            print(f"Scene artifact: {report['artifact']} ({report['tracks']} tracks)", flush=True)
        except Exception as error:
            # Rendering tests do not need the rig; the AlpaSim scene paths do.
            if args.export or not testing:
                raise
            print(f"WARNING: scene artifact not written ({error}); rig kept: {rig is not None}", flush=True)
        lenses = load_lenses(args.lenses) if args.lenses else None
        if lenses:
            print(f"Wide f-theta lenses for {sorted(lenses)} from {args.lenses}", flush=True)
            (args.output / "lenses.json").write_text(json.dumps(lenses, indent=2) + "\n")
        mounts = None
        if args.lens_mount == "nvidia":
            if not lenses:
                raise ValueError("--lens-mount nvidia needs --lenses")
            mounts = load_mounts(args.lenses)
            for camera in (rig or {}).get("cameras", []):
                if camera["logical_id"] in mounts:
                    old = scene.mount_angles(np.array(camera["camera_to_rig"])[:3, :3])
                    new = scene.mount_angles(mounts[camera["logical_id"]])
                    print(f"Mount {camera['logical_id']}: NVIDIA yaw {new[0]:+.1f} pitch {new[1]:+.1f} deg "
                          f"(PandaSet yaw {old[0]:+.1f} pitch {old[1]:+.1f})", flush=True)
            (args.output / "mounts.json").write_text(
                json.dumps({k: v.tolist() for k, v in mounts.items()}, indent=2) + "\n")
        if args.export:
            print(json.dumps(report, indent=2), flush=True)
            if lenses:
                lens_preview(worker, worker.metadata, lenses, args.output / "lens-preview", args.raw,
                             tiling=args.ftheta_tiling)
            return
        if precipitation:
            if rig is None:
                raise ValueError("--precipitation needs the rig model (its clock origin)")
            # Simulation time counts from the first recorded LiDAR frame, as in the offline renderer.
            precipitation["start_us"] = rig["timestamps_us"][0]
            print(f"Precipitation in every render: {json.dumps(precipitation)}", flush=True)
            (args.output / "precipitation.json").write_text(json.dumps(precipitation, indent=2) + "\n")
        rpc.add_SensorsimServiceServicer_to_server(
            Service(worker, args.actors, rig, lenses, mounts, precipitation, args.ftheta_tiling), server
        )
        port = server.add_insecure_port(f"127.0.0.1:{args.port}")
        if not port:
            raise RuntimeError("Cannot bind renderer port")
        server.start()
        print(f"OmniRe RGB service listening on 127.0.0.1:{port}", flush=True)
        if testing:
            with grpc.insecure_channel(
                f"127.0.0.1:{port}",
                options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)],
            ) as channel:
                stub = rpc.SensorsimServiceStub(channel)
                if args.smoke:
                    smoke(worker, stub, args.output / "smoke", args.checkpoint)
                elif args.actor_smoke:
                    actor_smoke(worker, stub, args.output / "actor-smoke")
                elif args.camera_preview:
                    camera_preview(worker, stub, args.output / "camera-preview", rig,
                                   args.camera_up_m, args.camera_pitch_down_deg)
                elif args.slot_preview:
                    slot_preview(stub, worker.metadata, args.output / "slot-preview", rig, lenses, mounts,
                                 worker=worker, tiling=args.ftheta_tiling)
                else:
                    replay(worker, args.output / "replay", args.track, rig)
        else:

            def stop(signum, frame):
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, stop)
            server.wait_for_termination()
    finally:
        server.stop(0).wait()
        worker.close()


if __name__ == "__main__":
    main()
