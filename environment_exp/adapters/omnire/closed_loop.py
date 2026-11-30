"""Run AlpaSim's native closed loop with the OmniRe renderer. Standard library only.

Started by scripts/omnire-closed-loop.sh inside a GPU allocation. Order: OmniRe
renderer (writes and checks the scene artifact, then serves), config check in the
AlpaSim core environment, controller and driver (Alpamayo 2 Super), runtime.
AlpaSim's own tools/apptainer launchers run the AlpaSim services; physics and
trafficsim are skipped (no ground mesh; recorded actors replay).
"""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


class Loop:
    def __init__(self, args):
        self.args = args
        self.work = args.output
        self.processes = []
        self.logs = []
        self.deadline = time.monotonic() + args.timeout
        self.state = dict(runtime_started=False, runtime_exit=None)

    def inside(self, path):
        """Path as seen in AlpaSim's containers, which mount the project at /workspace."""
        return str(Path("/workspace") / Path(path).resolve().relative_to(self.args.project))

    def remaining(self):
        left = int(self.deadline - time.monotonic())
        if left <= 0:
            raise TimeoutError("Overall run limit reached")
        return left

    def start(self, name, command, env=None):
        log = (self.work / f"{name}.log").open("w")
        self.logs.append(log)
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        self.processes.append(process)
        print(f"Started {name}; log: {self.work / f'{name}.log'}", flush=True)
        return process

    def alpasim(self, name, profile, python_args, gpu=None, limit=None, venv=None, hf_home=None):
        """One process through AlpaSim's apptainer_exec.py (no installs, new output dir)."""
        tools = self.args.alpasim / "tools/apptainer"
        command = [
            sys.executable,
            str(tools / "apptainer_exec.py"),
            "--project", str(self.args.project),
            "--image", str(self.args.image),
            "--profile", profile,
            "--cache-dir", str(self.args.cache / profile),
            "--output-dir", str(self.work / name),
            "--timeout", str(min(self.remaining(), limit or self.remaining())),
        ]
        if venv is not None:
            command += ["--venv", str(venv)]
        if hf_home is not None:
            command += ["--hf-home", str(hf_home)]
        if gpu is not None:
            command += ["--gpu", "--gpu-index", str(gpu)]
        return self.start(name, command + ["--", *python_args])

    def entry(self, module, *arguments):
        return [
            "-I",
            self.inside(self.args.alpasim / "tools/apptainer/service_entry.py"),
            "--module", module, *arguments,
        ]

    def finish(self, process, name):
        while process.poll() is None:
            self.remaining()
            time.sleep(0.5)
        if process.returncode != 0:
            for path in (self.work / f"{name}.log", self.work / name / "process.log"):
                if path.exists():
                    print(f"--- {path} (tail)\n" + path.read_text(errors="replace")[-8000:], flush=True)
            raise RuntimeError(f"{name} failed with exit {process.returncode}")

    def wait_listening(self, services, ports, limit):
        waiting = set(services)
        deadline = min(self.deadline, time.monotonic() + limit)
        report = 0
        while waiting:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Startup limit reached; waiting for {sorted(waiting)}")
            for name in list(waiting):
                if services[name].poll() is not None:
                    raise RuntimeError(f"{name} stopped during startup; see {self.work / (name + '.log')}")
                try:
                    with socket.create_connection(("127.0.0.1", ports[name]), timeout=0.2):
                        waiting.discard(name)
                except OSError:
                    pass
            if waiting and time.monotonic() >= report:
                print("Waiting for:", ", ".join(sorted(waiting)), flush=True)
                report = time.monotonic() + 30
            time.sleep(0.5)

    def run(self):
        args = self.args
        reservations = {}
        for name in ("renderer", "controller", "driver"):
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            reservations[name] = sock
        ports = {name: sock.getsockname()[1] for name, sock in reservations.items()}
        (self.work / "ports.json").write_text(json.dumps(ports) + "\n")

        # 1. Renderer: loads the checkpoint, writes and checks the scene, then serves.
        renderer_dir = self.work / "renderer"
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=args.devices[args.renderer_gpu],
            OMNIRE_RENDERER_OUTPUT=str(renderer_dir),
            OMNIRE_SERVE_LIMIT=f"{max(1, self.remaining() // 60)}m",
            OMNIRE_PEDESTRIAN_AHEAD="" if args.pedestrian_ahead is None else f"{args.pedestrian_ahead:g}",
            OMNIRE_PEDESTRIAN=args.pedestrian or "",
            OMNIRE_PEDESTRIAN_MOTION=args.pedestrian_motion or "",
            OMNIRE_LENSES=str(args.lenses or ""),
            OMNIRE_LENS_MOUNT=args.lens_mount or "",
            OMNIRE_PRECIPITATION=args.precipitation or "",
        )
        reservations.pop("renderer").close()
        renderer = self.start(
            "renderer",
            ["bash", str(args.exp_root / "scripts/omnire-renderer-smoke.sh"), "--serve", str(ports["renderer"])],
            env=env,
        )
        self.wait_listening({"renderer": renderer}, ports, 900)
        (scene,) = (renderer_dir / "scene").glob("*.usdz")
        print(f"Renderer listening; scene {scene}", flush=True)

        # 2. Configs, checked against AlpaSim's schemas before the policy loads.
        spec = dict(
            alpasim=self.inside(args.alpasim),
            work=self.inside(self.work),
            scene=self.inside(scene),
            rig=self.inside(renderer_dir / "rig.json"),
            checkpoint=self.inside(args.checkpoint),
            policy="alpamayo2",
            ports=ports,
            steps=args.steps,
            control_timestep_us=args.control_us,
            navigation_instruction=args.instruction,
            navigation_from_route=args.navigation_from_route,
            cfg_guidance_weight=args.cfg_guidance_weight,
            cameras=args.cameras,
            sampling_seed=args.sampling_seed,
            camera_up_m=args.camera_up_m,
            camera_pitch_down_deg=args.camera_pitch_down_deg,
        )
        (self.work / "launch.json").write_text(json.dumps(spec, indent=2) + "\n")
        self.finish(
            self.alpasim(
                "config", "core",
                ["-I", self.inside(args.exp_root / "adapters/omnire/loop_config.py"),
                 "--spec", self.inside(self.work / "launch.json")],
                limit=180,
            ),
            "config",
        )
        print((self.work / "config" / "process.log").read_text(errors="replace").strip(), flush=True)

        # 3. Controller and Alpamayo 2 driver.
        configs = self.inside(self.work / "configs")
        (self.work / "controller-output").mkdir()
        services = {"renderer": renderer}
        for name in ("controller", "driver"):
            reservations.pop(name).close()
        # Without --config the controller simulates its default bicycle model (no grip).
        # adapters/musync is importable so a config can select its vehicle model.
        services["controller"] = self.alpasim(
            "controller", "core",
            ["-I", self.inside(args.exp_root / "adapters/musync/controller_service.py"),
             *self.entry("alpasim_controller.server", "--host", "127.0.0.1",
                         "--port", str(ports["controller"]),
                         "--log_dir", self.inside(self.work / "controller-output"),
                         *(["--config", self.inside(args.controller_config)] if args.controller_config else []))[1:]],
        )
        driver = self.entry("alpasim_driver", "--config-path", configs, "--config-name", "driver", "hydra.run.dir=.")
        services["driver"] = self.alpasim(
            "driver", "policy", driver,
            gpu=args.policy_gpu, venv=args.policy_venv, hf_home=args.policy_hf_home,
        )
        self.wait_listening(services, ports, 900)
        print("Renderer, controller and driver listening; starting the runtime", flush=True)

        # 4. Runtime.
        runtime = self.alpasim(
            "runtime", "core",
            self.entry("alpasim_runtime.simulate",
                       "--user-config", f"{configs}/user.yaml",
                       "--network-config", f"{configs}/network.yaml",
                       "--eval-config", f"{configs}/eval.yaml",
                       "--log-dir", self.inside(self.work / "simulation")),
        )
        self.state["runtime_started"] = True
        while runtime.poll() is None:
            self.remaining()
            for name, process in services.items():
                if process.poll() is not None:
                    raise RuntimeError(f"{name} stopped during the rollout; see {self.work / (name + '.log')}")
            time.sleep(0.5)
        self.state["runtime_exit"] = runtime.returncode
        self.finish(runtime, "runtime")
        stop(list(services.values()))
        print("PASS: native AlpaSim closed loop with OmniRe completed; rollout log in",
              self.work / "simulation", flush=True)


def stop(processes):
    """Stop each launcher's whole process group (containers included)."""
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 40
    for process in processes:
        try:
            process.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def precipitation(exp_root, weather, seed):
    """muSync weather name (rain-50, snow-3) as the renderer's OMNIRE_PRECIPITATION, or None for dry."""
    import re

    match = re.fullmatch(r"(dry|rain|snow)(?:-([0-9]+(?:\.[0-9]+)?))?", weather)
    if not match or (match.group(1) == "dry") != (match.group(2) is None):
        raise ValueError(f"--particles takes dry, rain-RATE or snow-RATE (mm/h), not {weather!r}")
    if seed < 0:
        raise ValueError("--particle-seed must be non-negative")
    if match.group(1) == "dry":
        return None
    # The same rate -> particles mapping as the offline renderer (standard library only).
    spec = importlib.util.spec_from_file_location("musync_surface", Path(exp_root) / "adapters/musync/surface.py")
    surface = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(surface)
    particles = surface.atmosphere(match.group(1), float(match.group(2)))
    return f"{particles['weather']},{particles['count']},{seed},{particles['fall_mps']:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "exp-root", "alpasim", "image", "output", "cache", "checkpoint", "policy-venv"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--policy-hf-home", type=Path, required=True,
                        help="Offline Hugging Face cache (Alpamayo 2 Super)")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--steps", type=int, help="Simulation steps (default: as many as the scene allows)")
    parser.add_argument("--control-us", type=int, default=200_000)
    parser.add_argument("--instruction", help="Alpamayo 2 navigation text (default: none)")
    parser.add_argument("--navigation-from-route", action="store_true",
                        help="Alpamayo 2 navigation text worded from the recorded route at every decision")
    parser.add_argument("--cfg-guidance-weight", type=float,
                        help="Navigation classifier-free guidance weight (needs --instruction or route text)")
    parser.add_argument("--cameras", type=lambda text: [c.strip() for c in text.split(",") if c.strip()],
                        help="Comma-separated logical camera ids the model gets (default: all the renderer serves)")
    parser.add_argument("--sampling-seed", type=int,
                        help="Seed decision k with this + k, so runs share sampling noise (default: unseeded)")
    parser.add_argument("--camera-up-m", type=float, default=0.0,
                        help="Raise every camera this far along the rig's up axis")
    parser.add_argument("--camera-pitch-down-deg", type=float, default=0.0,
                        help="Tilt every camera down this far about its own horizontal axis")
    parser.add_argument("--policy-gpu", type=int, default=0)
    parser.add_argument("--renderer-gpu", type=int, default=0)
    parser.add_argument("--lenses", type=Path,
                        help="NVIDIA scene USDZ with f-theta calibration for Alpamayo's 120-degree camera slots")
    parser.add_argument("--lens-mount", choices=("pandaset", "nvidia"),
                        help="With --lenses: point the cameras as PandaSet's (default) or NVIDIA's are mounted")
    parser.add_argument("--pedestrian-ahead", type=float,
                        help="Hold a pedestrian on the ego path this many metres ahead of the handover")
    parser.add_argument("--pedestrian", help="Pedestrian track (default: best observed)")
    parser.add_argument("--pedestrian-motion", choices=("standing", "backing"),
                        help="standing (default): in the path; backing: steps backwards into it at the handover")
    parser.add_argument("--particles", metavar="WEATHER",
                        help="Render WeatherEdit rain/snow particles for this muSync weather, e.g. rain-50 or snow-3 "
                             "(adapters/musync/surface.py atmosphere; the road stays dry)")
    parser.add_argument("--particle-seed", type=int, default=2025, help="Particle seed (default 2025)")
    parser.add_argument("--controller-config", type=Path,
                        help="AlpaSim controller YAML, e.g. src/controller/configs/grip-reduced.yaml "
                             "(default: bicycle model, no grip)")
    args = parser.parse_args()
    args.project = args.project.resolve()
    args.devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not all(0 <= g < len(args.devices) for g in (args.policy_gpu, args.renderer_gpu)):
        parser.error(f"GPU ordinals must be below {len(args.devices)} (CUDA_VISIBLE_DEVICES)")
    if args.timeout <= 0 or (args.steps is not None and args.steps < 1):
        parser.error("Timeout and steps must be positive")
    if args.navigation_from_route and args.instruction is not None:
        parser.error("--navigation-from-route and --instruction are exclusive")
    if args.cfg_guidance_weight is not None and not (
            math.isfinite(args.cfg_guidance_weight) and args.cfg_guidance_weight > 0
            and (args.instruction is not None or args.navigation_from_route)):
        parser.error("--cfg-guidance-weight needs a finite positive weight and --instruction or --navigation-from-route")
    if args.sampling_seed is not None and args.sampling_seed < 0:
        parser.error("--sampling-seed must be nonnegative")
    if args.cameras is not None and (not args.cameras or len(set(args.cameras)) != len(args.cameras)):
        parser.error("--cameras needs distinct logical camera ids")
    if args.lens_mount and not args.lenses:
        parser.error("--lens-mount needs --lenses")
    if not (abs(args.camera_up_m) <= 3 and abs(args.camera_pitch_down_deg) <= 30):
        parser.error("Camera offsets must be within 3 m and 30 degrees")
    args.precipitation = None
    if args.particles:
        try:
            args.precipitation = precipitation(args.exp_root, args.particles, args.particle_seed)
        except ValueError as error:
            parser.error(str(error))
    if (args.pedestrian or args.pedestrian_motion) and args.pedestrian_ahead is None:
        parser.error("--pedestrian and --pedestrian-motion require --pedestrian-ahead")
    if args.controller_config:
        args.controller_config = args.controller_config.resolve()
        if not args.controller_config.is_file():
            parser.error(f"Missing controller config: {args.controller_config}")
        if not args.controller_config.is_relative_to(args.project):
            parser.error("--controller-config must be inside --project (mounted at /workspace)")
    loop = Loop(args)
    status = 1

    def interrupted(signum, frame):
        raise InterruptedError(f"Received signal {signum}")

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    try:
        loop.run()
        status = 0
    except (Exception, KeyboardInterrupt) as error:
        print(f"STOPPED: {type(error).__name__}: {error}", flush=True)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        stop(loop.processes)
        for log in loop.logs:
            log.close()
        (args.output / "status.json").write_text(
            json.dumps(dict(exit_status=status, **loop.state, steps=args.steps,
                            pedestrian_ahead_m=args.pedestrian_ahead, pedestrian=args.pedestrian,
                            pedestrian_motion=args.pedestrian_motion,
                            lenses=str(args.lenses) if args.lenses else None,
                            lens_mount=args.lens_mount,
                            controller_config=str(args.controller_config) if args.controller_config else None,
                            particles=args.particles, precipitation=args.precipitation,
                            control_us=args.control_us, instruction=args.instruction,
                            navigation_from_route=args.navigation_from_route,
                            cfg_guidance_weight=args.cfg_guidance_weight, cameras=args.cameras,
                            sampling_seed=args.sampling_seed, camera_up_m=args.camera_up_m,
                            camera_pitch_down_deg=args.camera_pitch_down_deg,
                            policy_gpu=args.policy_gpu, renderer_gpu=args.renderer_gpu), indent=2)
            + "\n"
        )
    print("Exit status:", status, "Outputs:", args.output, flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
