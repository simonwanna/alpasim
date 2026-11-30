"""Write and check AlpaSim configs for an OmniRe PandaSet closed loop.

Runs in the AlpaSim core environment (inside the container), with AlpaSim's
packages taken from the pinned source checkout, as AlpaSim's own launchers do.
Pure config building lives in build_configs() so it can be tested without AlpaSim.
"""

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

FRAME_INTERVAL_US = 100_000  # PandaSet cameras run at 10 Hz
SHUTTER_US = 30_000
HISTORY_US = 1_600_000  # Alpamayo 2 Super needs 1.5 s of ego history before t0
POLICIES = ("alpamayo2",)


def load_module(name, path):
    # Loaded by path: this runs with python -I, which leaves its folder off sys.path.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_scene_module():
    return load_module("omnire_scene", Path(__file__).with_name("scene.py"))


def recorded_history_us(policy):
    """Recorded driving before the policy's first decision, enough for its inputs.

    Super: 1.6 s (16 poses over 1.5 s, four frames).
    """
    return HISTORY_US


def camera_overrides(rig_cameras, up_m=0.0, pitch_down_deg=0.0, lenses=None, mounts=None):
    """AlpaSim extra_cameras overrides and each camera's effective camera-to-rig.

    The runtime renders each camera at rig pose @ rig_to_camera; despite its
    name that pose is camera-to-rig, as the renderer's discovery reports it.
    Offsets apply to the camera as served (with an NVIDIA lens mount, NVIDIA's
    orientation), and an override replaces only the extrinsic, so wide lenses
    are kept. No override is sent when both offsets are zero, so baselines are
    unchanged.
    """
    scene = load_scene_module()
    overrides, extrinsics = [], {}
    for camera in rig_cameras:
        served = scene.served_camera_to_rig(camera, lenses, mounts)
        matrix = scene.offset_camera(served, up_m, pitch_down_deg)
        extrinsics[camera["logical_id"]] = dict(
            recorded=camera["camera_to_rig"], served=served.tolist(), effective=matrix.tolist())
        if up_m or pitch_down_deg:
            w, x, y, z = (float(v) for v in scene.rotation_to_quat(matrix[:3, :3]))
            overrides.append(dict(
                logical_id=camera["logical_id"],
                rig_to_camera=dict(translation_m=matrix[:3, 3].tolist(), rotation_xyzw=[x, y, z, w]),
            ))
    return overrides, extrinsics


def select_cameras(rig_cameras, wanted=None):
    """The rig cameras the model gets: all, or the logical ids in `wanted` (rig order kept)."""
    if wanted is None:
        return list(rig_cameras)
    served = [c["logical_id"] for c in rig_cameras]
    if not wanted or len(set(wanted)) != len(wanted) or set(wanted) - set(served):
        raise ValueError(f"Cameras {wanted} must be distinct and served by the renderer ({served})")
    return [c for c in rig_cameras if c["logical_id"] in wanted]


def validate_navigation(spec):
    """Fixed instruction or route text, optional CFG on it, optional sampling seed."""
    instruction = spec.get("navigation_instruction")
    from_route = spec.get("navigation_from_route", False)
    if not isinstance(from_route, bool):
        raise ValueError("navigation_from_route must be true or false")
    if from_route and instruction is not None:
        raise ValueError("Route navigation and a fixed instruction are exclusive")
    weight = spec.get("cfg_guidance_weight")
    if weight is not None:
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) \
                or weight <= 0:
            raise ValueError("CFG guidance weight must be finite and positive")
        if instruction is None and not from_route:
            raise ValueError("Navigation CFG needs an instruction or route navigation")
    seed = spec.get("sampling_seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError("Sampling seed must be a nonnegative integer")


def build_configs(spec, scene_id, cameras, render_start_us, rig_end_us, extra_cameras=()):
    """User, network and driver configs; cameras: [(logical_id, width, height)];
    extra_cameras: camera_overrides() entries. spec["policy"]: alpamayo2 (Super)."""
    policy = spec.get("policy", "alpamayo2")
    if policy not in POLICIES:
        raise ValueError(f"Policy must be one of {POLICIES}, not {policy!r}")
    validate_navigation(spec)
    control = spec["control_timestep_us"]
    if control % FRAME_INTERVAL_US:
        raise ValueError("Control timestep must be a multiple of the 100 ms camera interval")
    history = recorded_history_us(policy)
    # The runtime clips steps to (rig end - 1 - first policy time) // control.
    available = (rig_end_us - 1 - render_start_us) // control
    steps = min(spec.get("steps") or available, available)
    if steps * control < history + 2 * control:
        raise ValueError(f"Scene too short: {steps} steps of {control} us leave no policy time")
    names = [c[0] for c in cameras]
    # Four frames at the cameras' 10 Hz, as Alpamayo samples them.
    context_length = 4
    model = {
        "model_type": policy,
        "checkpoint_path": spec["checkpoint"],
        "device": "cuda:0",
        "image_decode_device": "cpu",
        "num_trajectory_samples": 1,
        "cfg_guidance_weight": None,
    }
    user = {
        "nr_workers": 1,
        "max_rollout_retries": 0,
        "enable_autoresume": False,
        "smooth_trajectories": True,
        "extra_cameras": list(extra_cameras),
        "prometheus": {"url": None, "worker_ports": [0]},
        "scene_provider": {
            "kind": "usdz",
            "usdz": {"data_dir": spec["scene"], "artifact_cache_size": 1},
        },
        "scenes": [{"scene_id": scene_id}],
        "endpoints": {
            **{
                name: {"skip": False, "n_concurrent_rollouts": 1}
                for name in ("driver", "controller", "renderer")
            },
            # No ground mesh: physics is skipped and ego height is not adjusted.
            "physics": {"skip": True, "n_concurrent_rollouts": 1},
            # Recorded actors replay their tracks; they do not react to the ego.
            "trafficsim": {"skip": True, "n_concurrent_rollouts": 1},
            "startup_timeout_s": 900,
            "do_shutdown": False,
        },
        "renderer": {"kind": "sensorsim"},
        "simulation_config": {
            "n_sim_steps": steps,
            "n_rollouts": 1,
            "control_timestep_us": control,
            "force_gt_duration_us": history,
            "skip_driver_during_force_gt": True,
            "planner_delay_us": 0,
            "assert_zero_decision_delay": True,
            "physics_update_mode": "NONE",
            "route_generator_type": "RECORDED",
            "ego_mask_rig_config_id": None,
            # RENDER_AGGREGATED is broken in this runtime; render one image per call.
            "render_bundling": "NONE",
            "cameras": [
                {
                    "logical_id": name,
                    "height": height,
                    "width": width,
                    "frame_interval_us": FRAME_INTERVAL_US,
                    "shutter_duration_us": SHUTTER_US,
                }
                for name, width, height in cameras
            ],
        },
    }
    ports = spec["ports"]
    network = {
        name: {"endpoints": [{"address": f"127.0.0.1:{ports[name]}", "managed": False}]}
        for name in ("driver", "controller", "renderer")
    }
    network["physics"] = {"endpoints": []}
    network["trafficsim"] = {"endpoints": []}
    driver = {
        "host": "127.0.0.1",
        "port": ports["driver"],
        "output_dir": str(Path(spec["work"]) / "driver-output"),
        "model": model,
        "inference": {
            "use_cameras": names,
            "max_batch_size": 1,
            "context_length": context_length,
            "subsample_factor": 1,
        },
        "route": {"use_waypoint_commands": False},
        "trajectory_optimizer": {"enabled": False},
    }
    if spec.get("navigation_instruction"):
        driver["model"]["navigation_instruction"] = spec["navigation_instruction"]
    if spec.get("navigation_from_route"):
        # The driver words the route the runtime submits at every step.
        if user["simulation_config"]["route_generator_type"] != "RECORDED":
            raise ValueError("Route navigation needs the recorded route generator")
        driver["model"]["navigation_from_route"] = True
    if spec.get("cfg_guidance_weight") is not None:
        driver["model"]["cfg_guidance_weight"] = float(spec["cfg_guidance_weight"])
    if spec.get("sampling_seed") is not None:
        driver["model"]["sampling_seed"] = spec["sampling_seed"]
    return user, network, driver, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    alpasim = Path(spec["alpasim"])
    sys.path[:0] = [
        str(alpasim / name)
        for name in ("src/driver/src", "src/runtime", "src/utils", "src/eval/src")
    ]
    import yaml
    from alpasim_driver.schema import DriverConfig
    from alpasim_runtime.config import NetworkSimulatorConfig, UserSimulatorConfig
    from alpasim_utils.scenario import Rig
    from alpasim_utils.yaml_utils import typed_parse_config
    from eval.schema import EvalConfig
    from omegaconf import OmegaConf

    with ZipFile(spec["scene"]) as archive:
        scene_id = yaml.safe_load(archive.read("metadata.yaml"))["scene_id"]
        (rig,) = Rig.load_from_json(archive.read("rig_trajectories.json").decode())
    rig_json = json.loads(Path(spec["rig"]).read_text())
    rig_cameras = select_cameras(rig_json["cameras"], spec.get("cameras"))
    cameras = [(c["logical_id"], c["width"], c["height"]) for c in rig_cameras]
    render_start = rig.first_camera_frame_end_us([c[0] for c in cameras])
    up_m, pitch_down_deg = spec.get("camera_up_m") or 0.0, spec.get("camera_pitch_down_deg") or 0.0
    # The renderer writes these beside rig.json before it starts serving.
    renderer = Path(spec["rig"]).parent
    lenses, mounts = (json.loads((renderer / name).read_text()) if (renderer / name).exists() else None
                      for name in ("lenses.json", "mounts.json"))
    overrides, extrinsics = camera_overrides(rig_cameras, up_m, pitch_down_deg, lenses, mounts)
    user, network, driver, steps = build_configs(
        spec, scene_id, cameras, render_start, rig.trajectory.time_range_us.stop, overrides
    )
    work = Path(spec["work"])
    config_dir = work / "configs"
    config_dir.mkdir()
    # The exporter measures drift from the recording with the cameras as rendered.
    (config_dir / "camera-extrinsics.json").write_text(json.dumps(
        dict(up_m=up_m, pitch_down_deg=pitch_down_deg, cameras=extrinsics), indent=2) + "\n")
    evaluation = yaml.safe_load((alpasim / "src/wizard/configs/base_config.yaml").read_text())["eval"]
    evaluation.update(enabled=False, num_processes=1)
    evaluation["video"]["render_video"] = False
    evaluation["database"] = {
        "upload_metadata": False,
        "upload_leaderboard": False,
        "upload_full_metrics": False,
    }
    for name, content, schema in [
        ("user", user, UserSimulatorConfig),
        ("network", network, NetworkSimulatorConfig),
        ("driver", driver, DriverConfig),
        ("eval", evaluation, EvalConfig),
    ]:
        path = config_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(content, sort_keys=False))
        OmegaConf.to_container(typed_parse_config(path, schema), resolve=True, throw_on_missing=True)
    simulation = work / "simulation"
    simulation.mkdir()
    (simulation / "run_metadata.yaml").write_text("run_name: omnire-closed-loop\n")
    control = spec["control_timestep_us"]
    policy = spec.get("policy", "alpamayo2")
    history = recorded_history_us(policy)
    print(f"PASS: configs parsed; policy {policy}, scene {scene_id}, cameras {[c[0] for c in cameras]}, "
          f"{driver['inference']['context_length']} frames per camera", flush=True)
    navigation = ("text from the recorded route" if spec.get("navigation_from_route")
                  else repr(spec.get("navigation_instruction")))
    print(f"Navigation: {navigation}; CFG weight {spec.get('cfg_guidance_weight')}; "
          f"sampling seed {spec.get('sampling_seed')}", flush=True)
    for name, pair in extrinsics.items():
        print(f"{name}: {pair['recorded'][2][3]:.2f} m -> {pair['effective'][2][3]:.2f} m above the rig origin, "
              f"pitched {pitch_down_deg:g} deg down", flush=True)
    print(
        f"{steps} steps of {control / 1e6:g} s; recorded history {history / 1e6:g} s, "
        f"then policy control for {(steps * control - history) / 1e6:g} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
