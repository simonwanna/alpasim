"""Persistent OmniRe worker in its existing venv; JSON lines on stdout only."""

import base64
import contextlib
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import traceback

def load_scene_module():
    # Lens geometry shared with the service; NumPy only.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "omnire_scene", Path(__file__).with_name("scene.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCENE = load_scene_module()

# PandaSet camera folders in drivestudio's processed order (configs/datasets/pandaset).
PANDASET_CAMERAS = (
    "front_camera",
    "front_left_camera",
    "front_right_camera",
    "left_camera",
    "right_camera",
    "back_camera",
)

# OmniRe actor node classes and the track-id prefix exported for each.
ACTOR_NODES = (
    ("RigidNodes", "rigid"),
    ("DeformableNodes", "deformable"),
    ("SMPLNodes", "smpl"),
)


def load_particles_module():
    # By path, beside this file; only loaded when particles are configured.
    import importlib.util

    spec = importlib.util.spec_from_file_location("omnire_particles", Path(__file__).with_name("particles.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Backend:
    def __init__(self, source, checkpoint, processed, raw, weatheredit=None):
        # Optional pinned WeatherEdit checkout: enables per-request precipitation.
        self.weatheredit = weatheredit
        self.particles = load_particles_module() if weatheredit else None
        if self.particles:
            self.particles.verify(weatheredit)
        self.particle_field, self.particle_key = None, None
        os.chdir(source)
        sys.path.insert(0, source)
        import numpy as np
        import torch
        from omegaconf import OmegaConf
        from datasets.driving_dataset import DrivingDataset
        from models.trainers import MultiTrainer

        self.torch, self.np = torch, np
        self.checkpoint = Path(checkpoint)
        cfg = OmegaConf.load(self.checkpoint / "config.yaml")
        random.seed(int(cfg.get("seed", 42)))
        np.random.seed(int(cfg.get("seed", 42)))
        torch.manual_seed(int(cfg.get("seed", 42)))
        trained = list(cfg.data.pixel_source.cameras)
        if cfg.data.dataset != "pandaset" or trained not in (list(range(3)), list(range(6))):
            raise ValueError("Adapter requires a PandaSet checkpoint trained on cameras 0-2 or 0-5")
        # DrivingDataset numbers images frame-major: index = frame * cameras + camera.
        self.camera_count = len(trained)
        cfg.data.data_root = processed
        self.dataset = DrivingDataset(cfg.data)
        self.trainer = MultiTrainer(
            **cfg.trainer,
            num_timesteps=self.dataset.num_img_timesteps,
            model_config=cfg.model,
            num_train_images=len(self.dataset.train_image_set),
            num_full_images=len(self.dataset.full_image_set),
            test_set_indices=self.dataset.test_timesteps,
            scene_aabb=self.dataset.get_aabb().reshape(2, 3),
            device=torch.device("cuda"),
        )
        state = torch.load(
            self.checkpoint / "checkpoint_final.pth",
            map_location=self.trainer.device,
            weights_only=False,
        )
        self.trainer.load_state_dict(state, load_only_model=True, strict=True)
        for name in ("RigidNodes", "DeformableNodes"):
            if name in self.trainer.gaussian_classes:
                actor = self.trainer.models[name]
                for key in ("point_ids", "instances_size", "instances_fv"):
                    if getattr(actor, key).device != actor._means.device:
                        raise ValueError(f"{name}.{key}: checkpoint device mismatch")
        self.trainer.set_eval()
        self.trainer.render_each_class = False
        self.actors = self.recorded_actors()
        self.ftheta_plans = {}  # lens -> (tiles, pixel tile index, sampling grid)
        count = self.dataset.num_img_timesteps
        first = int(cfg.data.start_timestep)
        cameras = []
        for i, name in enumerate(PANDASET_CAMERAS[: self.camera_count]):
            times = json.loads(
                (Path(raw) / "camera" / name / "timestamps.json").read_text()
            )
            times = [int(round(float(t) * 1e6)) for t in times[first : first + count]]
            if len(times) != count or any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError("Missing or unordered raw camera timestamps")
            # Use absolute epoch microseconds in this renderer milestone. No synthetic FPS.
            records = []
            for frame in range(count):
                _, cam = self.inputs(frame * self.camera_count + i)
                records.append(
                    dict(
                        timestamp_us=times[frame],
                        camera_to_world=cam["camera_to_world"].tolist(),
                        intrinsics=cam["intrinsics"].tolist(),
                    )
                )
            cameras.append(
                dict(
                    name=name,
                    index=i,
                    width=int(cam["width"]),
                    height=int(cam["height"]),
                    frames=records,
                )
            )
        final = self.checkpoint / "checkpoint_final.pth"
        self.metadata = dict(
            scene_id=f"pandaset-{int(cfg.data.scene_idx):03d}",
            sequence=f"{int(cfg.data.scene_idx):03d}",
            first_frame=first,
            # The checkpoint folder is a fixed mount point; identify the files instead.
            checkpoint_id=hashlib.sha256(
                (self.checkpoint / "config.yaml").read_bytes()
                + f"{final.stat().st_size}:{final.stat().st_mtime_ns}".encode()
            ).hexdigest()[:16],
            training_date=datetime.fromtimestamp(final.stat().st_mtime).astimezone().isoformat(),
            cameras=cameras,
            coordinate_frame="OmniRe world: inverse(first processed ego/LiDAR pose) @ PandaSet world",
            camera_axes="OpenCV: x right, y down, z forward",
            timestamps="raw camera epoch microseconds",
            actor_mode="recorded checkpoint states by default; requested mode replaces all actor states for one render",
            actors=list(self.actors.values()),
            test_frames=sorted(int(i) for i in self.trainer.test_set_indices)
            if self.trainer.test_set_indices is not None
            else [],
            camera_refinement="disabled for RPC camera poses; recorded replay retains checkpoint refinement",
        )

    def recorded_actors(self):
        """Checkpoint actor poses (object-to-world, OmniRe world) per frame."""
        from gsplat.cuda_legacy._torch_impl import quat_to_rotmat

        actors = {}
        for node, prefix in ACTOR_NODES:
            if node not in self.trainer.gaussian_classes:
                continue
            model = self.trainer.models[node]
            quats = model.instances_quats.detach()
            if quats.dim() == 4:  # SMPLNodes keep a singleton body-root axis
                quats = quats[:, :, 0]
            frames, count = quats.shape[:2]
            rotations = quat_to_rotmat(model.quat_act(quats.reshape(-1, 4)))
            poses = self.torch.eye(4, device=quats.device).repeat(frames * count, 1, 1)
            poses[:, :3, :3] = rotations
            poses[:, :3, 3] = model.instances_trans.detach().reshape(-1, 3)
            poses = poses.reshape(frames, count, 4, 4).cpu().numpy()
            visible = model.instances_fv.detach().cpu().numpy()
            sizes = model.instances_size.detach().cpu().numpy()
            for k in range(count):
                track_id = f"{prefix}-{k:03d}"
                actors[track_id] = dict(
                    track_id=track_id,
                    node=node,
                    index=k,
                    # SMPL body pose is separate from the root pose; not overridable yet.
                    override_supported=node != "SMPLNodes",
                    size=sizes[k].tolist(),
                    frames=[
                        poses[f, k].tolist() if visible[f, k] else None
                        for f in range(frames)
                    ],
                )
        return actors

    @contextlib.contextmanager
    def actor_state(self, frame, actors):
        """Temporarily replace every actor state at one frame, then restore it.

        Listed actors are shown at the requested pose; unlisted actors are hidden.
        Neighbouring rows are written too, because OmniRe interpolates poses from
        frames f-1/f+1 when f is a test frame.
        """
        if actors is None:
            yield
            return
        torch = self.torch
        from gsplat.cuda_legacy._torch_impl import quat_to_rotmat
        from pytorch3d.transforms import matrix_to_quaternion

        requested = {}
        for item in actors:
            actor = self.actors.get(item["track_id"])
            if actor is None:
                raise ValueError("Unknown actor track_id; new actors cannot be inserted")
            if not actor["override_supported"]:
                raise ValueError(f"{actor['node']} actor overrides are not supported")
            if item["track_id"] in requested:
                raise ValueError("Duplicate actor track_id")
            requested[item["track_id"]] = item["object_to_world"]
        if "SMPLNodes" in self.trainer.gaussian_classes:
            raise ValueError("SMPL actors cannot be hidden or posed yet")
        rows = slice(max(frame - 1, 0), frame + 2)
        saved = []
        try:
            for node, _ in ACTOR_NODES:
                if node not in self.trainer.gaussian_classes:
                    continue
                model = self.trainer.models[node]
                saved.append(
                    (
                        model,
                        model.instances_quats.data[rows].clone(),
                        model.instances_trans.data[rows].clone(),
                        model.instances_fv[frame].clone(),
                    )
                )
                model.instances_fv[frame] = False
            for track_id, matrix in requested.items():
                actor = self.actors[track_id]
                model = self.trainer.models[actor["node"]]
                # Validate in float64 on the CPU: CUDA float32 matmuls may use TF32.
                pose = torch.tensor(matrix, dtype=torch.float64)
                R = pose[:3, :3]
                if not torch.isfinite(pose).all():
                    raise ValueError(f"{track_id}: actor pose is not finite")
                error = float((R @ R.T - torch.eye(3, dtype=R.dtype)).abs().max())
                det = float(torch.det(R))
                if error > 1e-4 or det < 0:
                    raise ValueError(
                        f"{track_id}: actor rotation is not rigid "
                        f"(orthonormality error {error:.2e}, det {det:.6f})"
                    )
                q = matrix_to_quaternion(R[None])[0]
                q = q / q.norm()
                error = float((quat_to_rotmat(q[None])[0] - R).abs().max())
                if error > 1e-6:
                    raise ValueError(
                        f"{track_id}: quaternion round trip error {error:.2e}"
                    )
                k = actor["index"]
                device = model.instances_trans.device
                model.instances_quats.data[rows, k] = q.to(
                    device, model.instances_quats.dtype
                )
                model.instances_trans.data[rows, k] = pose[:3, 3].to(
                    device, model.instances_trans.dtype
                )
                model.instances_fv[frame, k] = True
            yield
        finally:
            for model, quats, trans, visible in saved:
                model.instances_quats.data[rows] = quats
                model.instances_trans.data[rows] = trans
                model.instances_fv[frame] = visible

    @contextlib.contextmanager
    def actor_appearance(self, appearance):
        """Temporarily recolour actors, keeping each Gaussian's relative shading.

        Colour becomes target * luminance / median actor luminance, so the actor's
        typical surface takes the target colour and darker parts (windows, tyres)
        stay proportionally darker. Applied linearly to SH coefficients, so
        view-dependent effects are recoloured the same way.
        """
        if not appearance:
            yield
            return
        torch = self.torch
        C0 = 0.28209479177387814  # SH band-0 constant, as in OmniRe RGB2SH
        saved = []
        try:
            for item in appearance:
                actor = self.actors.get(item["track_id"])
                if actor is None or not actor["override_supported"]:
                    raise ValueError("Recolouring needs a reconstructed rigid/deformable actor")
                model = self.trainer.models[actor["node"]]
                mask = model.point_ids[..., 0] == actor["index"]
                device = model._features_dc.device
                target = torch.tensor(item["color"], device=device, dtype=torch.float32)
                if target.shape != (3,) or not ((target >= 0) & (target <= 1)).all():
                    raise ValueError("Recolour target must be three values in 0..1")
                dc = model._features_dc.data[mask]
                rest = model._features_rest.data[mask]
                saved.append((model, mask, dc.clone(), rest.clone()))
                spherical = model.sh_degree > 0
                base = dc * C0 + 0.5 if spherical else torch.sigmoid(dc)
                luma = torch.tensor([0.2126, 0.7152, 0.0722], device=device)
                reference = (base.clamp(0, 1) @ luma).median().clamp(min=0.05)
                gain = target / reference
                L = gain[:, None] * luma[None, :]  # colour -> gain * luminance
                if spherical:
                    model._features_dc.data[mask] = dc @ L.T + (gain - 1) * 0.5 / C0
                    model._features_rest.data[mask] = rest @ L.T
                else:
                    recoloured = (base @ L.T).clamp(1e-4, 1 - 1e-4)
                    model._features_dc.data[mask] = torch.logit(recoloured)
            yield
        finally:
            for model, mask, dc, rest in reversed(saved):
                model._features_dc.data[mask] = dc
                model._features_rest.data[mask] = rest

    def inputs(self, index):
        info, cam = self.dataset.full_image_set.get_image(index, 1.0)

        def gpu(values):
            return {
                k: v.cuda() if isinstance(v, self.torch.Tensor) else v
                for k, v in values.items()
            }

        return gpu(info), gpu(cam)

    def image(self, rgb):
        from PIL import Image

        if not self.torch.isfinite(rgb).all():
            raise ValueError("Nonfinite render")
        return Image.fromarray(
            (rgb.detach().clamp(0, 1).cpu().numpy() * 255).astype("uint8")
        )

    def render(self, request):
        torch = self.torch
        from datasets.base.pixel_source import get_rays

        cam_index, frame = request["camera"], request["frame"]
        camera = self.metadata["cameras"][cam_index]
        if not 0 <= frame < len(camera["frames"]):
            raise ValueError("Frame index outside checkpoint")
        info, cam = self.inputs(frame * self.camera_count + cam_index)
        actors = request.get("actors")
        if actors is not None:
            normed = info["normed_time"].flatten()[0]
            model_frame = int(
                torch.argmin(torch.abs(self.trainer.normalized_timestamps - normed))
            )
            if model_frame != frame:
                raise ValueError("Camera frame does not match the actor frame")
        if request.get("recorded_replay", False):
            if actors is not None or request.get("appearance") or request.get("particles"):
                raise ValueError("Recorded replay uses recorded actors only")
            with torch.no_grad():
                return self.image(self.trainer(info, cam)["rgb"])
        c2w = torch.tensor(
            request["camera_to_world"], device="cuda", dtype=torch.float32
        )
        # Particle positions are fixed for the whole request, so every f-theta tile
        # of one image sees the same particles.
        with torch.no_grad(), self.actor_state(frame, actors), self.actor_appearance(
            request.get("appearance")
        ), self.precipitation(request.get("particles")):
            if "ftheta" in request:
                tiling = request.get("ftheta_tiling", SCENE.DEFAULT_FTHETA_TILING)
                return self.image(self.ftheta(info, c2w, request["ftheta"], tiling))
            K = torch.tensor(request["intrinsics"], device="cuda", dtype=torch.float32)
            return self.image(
                self.pinhole(info, c2w, K, request["height"], request["width"])
            )

    def pinhole(self, recorded, c2w, K, height, width):
        """One pinhole render (H, W, 3) at the recorded frame's time and appearance."""
        torch = self.torch
        from datasets.base.pixel_source import get_rays

        x, y = torch.meshgrid(
            torch.arange(width, device=c2w.device),
            torch.arange(height, device=c2w.device),
            indexing="xy",
        )
        origins, directions, norms = get_rays(x.flatten(), y.flatten(), c2w, K)
        # All view-dependent rays must change with the requested pose, including the sky.
        info = dict(
            origins=origins.reshape(height, width, 3),
            viewdirs=directions.reshape(height, width, 3),
            direction_norm=norms.reshape(height, width, 1),
            pixel_coords=torch.stack((y / height, x / width), dim=-1).float(),
            normed_time=recorded["normed_time"].flatten()[0].expand(height, width),
            img_idx=recorded["img_idx"].flatten()[0].expand(height, width),
            frame_idx=recorded["frame_idx"].flatten()[0].expand(height, width),
        )
        cam = dict(camera_to_world=c2w, intrinsics=K, height=height, width=width)
        return self.trainer(info, cam, novel_view=True)["rgb"]

    def ftheta(self, recorded, c2w, lens, tiling=None):
        """f-theta image combined from yawed pinhole tiles (gsplat is pinhole-only),
        blended across tile boundaries by scene.ftheta_tile_plan weights."""
        torch = self.torch
        tiling = tiling or SCENE.DEFAULT_FTHETA_TILING
        key = json.dumps([lens, tiling], sort_keys=True)
        if key not in self.ftheta_plans:
            self.ftheta_plans[key] = [
                dict(
                    tile,
                    pixels=torch.tensor(tile["pixels"], device=c2w.device, dtype=torch.long),
                    grid=torch.tensor(tile["grid"], device=c2w.device, dtype=torch.float32),
                    weight=torch.tensor(tile["weight"], device=c2w.device, dtype=torch.float32),
                )
                for tile in SCENE.ftheta_tile_plan(lens, tiling)
            ]
        out = torch.zeros(lens["height"] * lens["width"], 3, device=c2w.device)
        for tile in self.ftheta_plans[key]:
            rotation = torch.eye(4, device=c2w.device)
            rotation[:3, :3] = torch.tensor(tile["rotation"], device=c2w.device)
            K = torch.tensor(tile["intrinsics"], device=c2w.device, dtype=torch.float32)
            rgb = self.pinhole(recorded, c2w @ rotation, K, tile["height"], tile["width"])
            sampled = torch.nn.functional.grid_sample(
                rgb.permute(2, 0, 1)[None].float(),
                tile["grid"][None, None],
                mode="bilinear",
                align_corners=False,
            )[0, :, 0].T
            out.index_add_(0, tile["pixels"], sampled * tile["weight"][:, None])
        return out.reshape(lens["height"], lens["width"], 3)

    @contextlib.contextmanager
    def precipitation(self, spec):
        """Temporarily append WeatherEdit particles to the background Gaussians.

        spec: weather (rainy/snowy), count, seed, time_s, fall_mps and center_xy
        (ego position in OmniRe world). Rasterised jointly with the scene, so the
        scene occludes particles behind it; the particle set is cached per
        (weather, count, seed) and only its positions change with time.
        """
        if not spec:
            yield
            return
        if self.particles is None:
            raise ValueError("Particles need the worker's WeatherEdit source argument")
        values = [spec["time_s"], spec["fall_mps"], *spec["center_xy"]]
        if len(spec["center_xy"]) != 2 or not all(math.isfinite(v) for v in values) or spec["fall_mps"] < 0:
            raise ValueError("Particle time, fall speed and centre must be finite (fall speed >= 0)")
        key = (spec["weather"], int(spec["count"]), int(spec["seed"]))
        if key != self.particle_key:
            self.particle_field, self.particle_key = None, None
            self.particle_field = self.particles.ParticleField(self.weatheredit, *key)
            self.particle_key = key
        extra = self.particle_field.gaussians(spec["time_s"], spec["fall_mps"], spec["center_xy"])
        background = self.trainer.models["Background"]
        original = background.get_gaussians

        def with_particles(cam):
            gs = original(cam)
            if set(gs) != set(extra):
                raise ValueError(f"Unexpected background Gaussian fields {sorted(gs)}")
            return {k: self.torch.cat([gs[k], extra[k]], dim=0) for k in gs}

        background.get_gaussians = with_particles
        try:
            yield
        finally:
            del background.get_gaussians  # The class method is visible again.


def main():
    # Capture native-library stdout too, not only Python print/progress output.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with contextlib.redirect_stdout(sys.stderr):
        backend = Backend(*sys.argv[1:])
    print(json.dumps(backend.metadata), file=protocol, flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                image = backend.render(request)
            stream = io.BytesIO()
            fmt = request.get("format", "PNG")
            image.save(
                stream,
                format=fmt,
                **({"quality": request["quality"]} if fmt == "JPEG" else {}),
            )
            response = dict(image=base64.b64encode(stream.getvalue()).decode())
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            response = dict(error=str(error))
        print(json.dumps(response), file=protocol, flush=True)


if __name__ == "__main__":
    main()
