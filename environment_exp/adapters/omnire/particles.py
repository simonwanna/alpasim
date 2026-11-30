"""WeatherEdit precipitation particles as extra OmniRe background Gaussians.

Appearance (per-particle size, tilt, colour, opacity) comes from WeatherEdit's
released `initialize_weather`, pinned and hash-checked, executed unmodified on a
stub. Motion is ours: positions are a
pure function of simulation time, so all cameras at one instant see the same
particles, render order cannot advance them, and they keep falling after the
ego stops. Each particle falls at a constant speed and wraps periodically in
WeatherEdit's PandaSet field (40 m lateral, 80 m forward, 40 m high in OmniRe
world axes), recentred horizontally on the ego, so the field follows any route
while each particle stays fixed in the world between wraps.
Torch is imported only by ParticleField (OmniRe Python); the rest is plain.
"""

import ast
import hashlib
from pathlib import Path
import types

REVISION = "bd7f10e11e58f5292a8d621b276b02c3fecd056c"
METHODS = "Driving_Scene/particle_construction/models/gaussians/vanilla.py"
CONFIG = "Driving_Scene/particle_construction/configs/particle_config.yaml"
FILES = {
    METHODS: "2b1be630db142c2df294328733a834f0640341ad2277abe141192417fda88b14",
    CONFIG: "162ff589c73a16ad4c2daf07667e80f8a1ba7a080f2f2aacf2d8523434210e7a",
    "LICENSE": "9e434bc01dc6c93081aca21cb1eb2ab565491c45c1001dd368622481898883cf",
}
WEATHERS = ("rainy", "snowy")


def verify(root):
    for relative, expected in FILES.items():
        if hashlib.sha256((Path(root) / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"WeatherEdit source differs from pinned {REVISION[:8]}: {relative}")


def released_methods(root, namespace):
    """WeatherEdit's particle initialiser and its helper, unmodified, without the fork's imports."""
    tree = ast.parse((Path(root) / METHODS).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VanillaGaussians")
    names = ("initialize_weather", "_initialize_local_coordinates")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in methods} != set(names):
        raise ValueError("WeatherEdit particle methods not found")
    exec(compile(ast.Module(body=methods, type_ignores=[]), "weatheredit-released-methods", "exec"), namespace)
    return {name: namespace[name] for name in names}


def field_box(field_param):
    """Lower corner and size of the PandaSet particle field (initialize_weather's mapping).

    x = (u - shift) * scale, y = 2 u scale - depth, z = u scale - height, u in [0, 1).
    """
    scale, shift, depth, height = (float(v) for v in field_param)
    return (-shift * scale, -depth, -height), (scale, 2 * scale, scale)


def wrapped_positions(initial, time_s, fall_mps, center_xy, box_min, box_size):
    """Particle positions at time_s (NumPy or torch rows of x, y, z in OmniRe world).

    Falls by fall_mps * time_s along -z, then wraps periodically into the box:
    horizontally around the ego at center_xy, vertically in a fixed world range.
    """
    positions = initial * 1.0
    positions[:, 2] -= fall_mps * time_s
    low = (center_xy[0] + box_min[0], center_xy[1] + box_min[1], box_min[2])
    for axis in range(3):
        positions[:, axis] = low[axis] + (positions[:, axis] - low[axis]) % box_size[axis]
    return positions


class ParticleField:
    """One seeded particle set; positions are computed per render from the time."""

    def __init__(self, root, weather, count, seed, device="cuda"):
        import torch
        from omegaconf import OmegaConf

        if weather not in WEATHERS or not 0 < count <= 2_000_000:
            raise ValueError("Particles need weather rainy/snowy and 1..2,000,000 particles")
        verify(root)
        cfg = OmegaConf.load(Path(root) / CONFIG)
        entry = cfg.dataset.pandaset[weather]
        entry.num_drops = int(count)
        stub = types.SimpleNamespace(device=torch.device(device), particle_cfg=cfg)
        methods = released_methods(root, {"torch": torch})
        stub._initialize_local_coordinates = types.MethodType(methods["_initialize_local_coordinates"], stub)
        state = torch.random.get_rng_state(), torch.cuda.get_rng_state_all()
        try:
            torch.manual_seed(int(seed))
            methods["initialize_weather"](stub, weather, "pandaset")
        finally:
            torch.random.set_rng_state(state[0])
            torch.cuda.set_rng_state_all(state[1])
        self.initial = stub.particle_positions.float()
        self.scales = stub.particle_scaling.float()
        self.quats = stub.particle_rotations.float()
        self.rgbs = stub.particle_features_dc.squeeze(2).float()
        # Released opacities are Normal(mean, std) samples; snow's std 0.2 puts
        # some outside [0, 1], which is not a valid alpha for the rasteriser.
        self.clamped_opacities = int(((stub.particle_opacity < 0) | (stub.particle_opacity > 1)).sum())
        self.opacities = stub.particle_opacity.clamp(0, 1).float()
        self.box_min, self.box_size = field_box(entry.field_param)
        self.config_fall_per_frame = float(entry.fall_speed)
        self.count = int(count)

    def gaussians(self, time_s, fall_mps, center_xy):
        return dict(
            _means=wrapped_positions(self.initial, time_s, fall_mps, center_xy, self.box_min, self.box_size),
            _opacities=self.opacities,
            _rgbs=self.rgbs,
            _scales=self.scales,
            _quats=self.quats,
        )
