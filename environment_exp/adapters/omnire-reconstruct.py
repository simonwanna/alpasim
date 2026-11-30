"""Small real-scene OmniRe test; run only in the prepared cluster container."""
import ast
import difflib
import json
import logging
import os
from pathlib import Path
import random
import shutil
import stat
import sys

ROOT = Path('/output')
SOURCE = ROOT / 'source'
PRESET = os.environ.get('OMNIRE_PRESET', 'pilot')
if PRESET not in ('pilot', 'reconstruction'):
    raise ValueError('OMNIRE_PRESET must be pilot or reconstruction')
STEPS = 1000 if PRESET == 'pilot' else 30000
DOWNSCALE = 4 if PRESET == 'pilot' else 2
SEQUENCE = os.environ.get('OMNIRE_SEQUENCE', '001')
if not (len(SEQUENCE) == 3 and SEQUENCE.isdigit()):
    raise ValueError('OMNIRE_SEQUENCE must be a three-digit PandaSet id')
# A PhysicalAI-AV clip converted to PandaSet layout: three
# cameras (Alpamayo's 120-degree slots, rectified) or all six of Alpamayo 2's
# trajectory profile (rear-left, rear-right and front-tele in PandaSet's left,
# right and back folders), up to 20 s at 10 Hz.
CONVERTED = Path('/data') / SEQUENCE / 'physicalai-av.json'
CLIP = json.loads(CONVERTED.read_text()) if CONVERTED.is_file() else None
# Hand-drawn ego-body polygons for this clip (ego-masks.json,
# copied beside physicalai-av.json); required for six cameras.
EGO_MASKS = Path('/data') / SEQUENCE / 'ego-masks.json'
PANDASET_CAMERAS = ('front_camera', 'front_left_camera', 'front_right_camera',
                    'left_camera', 'right_camera', 'back_camera')
CLIP_SOURCES = {}
if CLIP:
    CLIP_SOURCES = {folder: CLIP['cameras'][folder]['source'] for folder in CLIP['cameras']}
    if list(CLIP_SOURCES) != list(PANDASET_CAMERAS[:len(CLIP_SOURCES)]) or len(CLIP_SOURCES) not in (3, 6):
        raise ValueError(f'Converted clip cameras must be the first 3 or 6 PandaSet folders: {list(CLIP_SOURCES)}')
# Processed per frame, and trained (PandaSet: the three front cameras, as before).
CAMERAS = len(CLIP_SOURCES) if CLIP else 6
TRAIN_CAMERAS = CAMERAS if CLIP else 3
FRAMES = 16 if PRESET == 'pilot' else CLIP['frames'] if CLIP else 80


def prepare_source(source='/repo/omnire'):
    shutil.copytree(source, SOURCE,
                    ignore=shutil.ignore_patterns('.git', '__pycache__', 'Humans4D'))
    # copytree preserves the batch snapshot's read-only modes. Only this new
    # run-owned working copy needs to be writable for the recorded source fixes.
    for path in (SOURCE, *SOURCE.rglob('*')):
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    patches = []
    def edit(name, transform):
        path = SOURCE / name
        before = path.read_text()
        after = transform(before)
        ast.parse(after)
        path.write_text(after)
        patches.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                           fromfile=name, tofile=name))
    def lazy_open3d(text):
        assert text.count('import open3d as o3d\n') == 1
        text = text.replace('import open3d as o3d\n', '')
        lines = text.splitlines(True)
        functions = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)
                     and n.name in ('export_points_to_ply', 'export_gaussians_to_ply')]
        assert len(functions) == 2
        for fn in sorted(functions, key=lambda n: n.lineno, reverse=True):
            lines.insert(fn.body[0].lineno - 1, '    import open3d as o3d\n')
        return ''.join(lines)
    edit('utils/misc.py', lazy_open3d)
    def limit_frames(text):
        old = 'scene_data.load()\n        num_frames = sum(1 for _ in scene_data.timestamps)'
        assert text.count(old) == 1
        return text.replace(old, f'scene_data.load()\n        num_frames = min({FRAMES}, sum(1 for _ in scene_data.timestamps))')
    edit('datasets/pandaset/pandaset_preprocess.py', limit_frames)
    if CAMERAS == 3:
        def three_cameras(text):
            start = text.index('        self.cam_list = [')
            end = text.index(']', start) + 1
            return text[:start] + '        self.cam_list = ["front_camera", "front_left_camera", "front_right_camera"]' + text[end:]
        edit('datasets/pandaset/pandaset_preprocess.py', three_cameras)
    (ROOT / 'source-changes.patch').write_text(''.join(patches))


def enter_source():
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))


def check():
    (ROOT / 'run-settings.json').write_text(json.dumps(dict(preset=PRESET, sequence=SEQUENCE, frames=FRAMES, cameras=CAMERAS, train_cameras=TRAIN_CAMERAS, camera_sources=CLIP_SOURCES or None, ego_masks=EGO_MASKS.is_file(), clip=CLIP and CLIP['clip_id'], final_step=STEPS, optimizer_updates=STEPS+1, downscale=DOWNSCALE), indent=2))
    prepare_source()
    enter_source()
    import torch
    from importlib.metadata import version
    from pytorch3d.ops import knn_points
    import nvdiffrast.torch as dr
    from models.trainers import MultiTrainer
    from models.gaussians import VanillaGaussians
    from models.nodes import RigidNodes, DeformableNodes
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    for line in Path('/workspace/omnire/base-constraints.txt').read_text().splitlines():
        name, expected = line.split('==', 1)
        assert version(name) == expected, (name, version(name), expected)
    assert version('gsplat') == '1.3.0'
    points = torch.rand(1, 32, 3, device='cuda', requires_grad=True)
    distances = knn_points(points, points.detach(), K=2).dists
    distances.sum().backward()
    assert torch.isfinite(points.grad).all() and points.grad.abs().sum() > 0
    tex = torch.rand(1, 6, 4, 4, 3, device='cuda', requires_grad=True)
    uv = torch.randn(1, 4, 4, 3, device='cuda')
    out = dr.texture(tex, uv, filter_mode='linear', boundary_mode='cube')
    out.sum().backward()
    assert torch.isfinite(out).all() and tex.grad.abs().sum() > 0
    metric = LearnedPerceptualImagePatchSimilarity(normalize=True).cuda()
    with torch.no_grad():
        sample = torch.rand(1, 3, 64, 64, device='cuda')
        score = metric(sample, sample)
        assert torch.isfinite(score).all() and score.abs().max() < 1e-6
    print('PASS: OmniRe imports, native GPU gradients and LPIPS evaluation', flush=True)


def preprocess():
    enter_source()
    # The upstream fork expects uncompressed .pkl; our verified raw data is .pkl.gz.
    from pandaset.sensors import Lidar
    from pandaset.annotations import Cuboids, SemanticSegmentation
    for cls in (Lidar, Cuboids, SemanticSegmentation):
        cls._data_file_extension = property(lambda self: 'pkl.gz')
    for part in ('lidar', 'annotations/cuboids'):
        assert len(list((Path('/data') / SEQUENCE / part).glob('*.pkl.gz'))) >= FRAMES, part
    from datasets.pandaset.pandaset_preprocess import PandaSetProcessor
    processor = PandaSetProcessor(
        load_dir='/data', save_dir=str(ROOT / 'processed'), process_id_list=[SEQUENCE], workers=1,
        process_keys=['images', 'lidar', 'calib', 'pose', 'dynamic_masks', 'objects'])
    processor.convert_one(SEQUENCE)
    scene = ROOT / 'processed' / SEQUENCE
    assert len(list((scene / 'ego_pose').glob('*.txt'))) == FRAMES
    assert len(list((scene / 'images').glob('*.jpg'))) == FRAMES * CAMERAS
    assert len(list((scene / 'lidar').glob('*.bin'))) == FRAMES
    assert (scene / 'instances/instances_info.json').is_file()
    print(f'PASS: converted {FRAMES} timestamps with LiDAR, cameras and object tracks', flush=True)


def ego_mask(images, threshold=4.0, margin=0.03, size=(480, 270)):
    """Ego bonnet in a fixed camera: per column, the run of pixels from the bottom
    edge whose mean change between consecutive frames stays below `threshold`
    (grey levels, 0-255). The road moves past; the bonnet only shows slow
    reflections. Returns a uint8 mask at `size` (255 = ego car) and its area share."""
    import numpy as np
    from PIL import Image, ImageFilter
    frames = [np.asarray(Image.open(p).convert('L').resize(size).filter(ImageFilter.BoxBlur(2)), float)
              for p in images]
    change = np.mean([np.abs(b - a) for a, b in zip(frames, frames[1:])], axis=0)
    width, height = size
    still = change < threshold
    top = np.full(width, height)  # First ego row per column (height: none).
    for x in range(width):
        y = height
        while y > 0 and still[y - 1, x]:
            y -= 1
        top[x] = y
    # Isolated still bottom pixels are road, not bonnet.
    top[height - top < 0.02 * height] = height
    # Median over neighbouring columns removes spikes; then grow by the margin.
    smooth = np.array([np.median(top[max(0, x - 8):x + 9]) for x in range(width)])
    top = np.clip(np.where(smooth < height, smooth - margin * height, height), 0, height)
    mask = (np.arange(height)[:, None] >= top[None, :]).astype(np.uint8) * 255
    return mask, float(mask.mean() / 255)


def write_ego_mask():
    """PhysicalAI-AV clips show the ego bonnet in the front camera (OmniRe cam 0).
    OmniRe excludes data/ego_masks/pandaset/<cam>.png from the loss; this run's
    source copy gets one computed from the clip itself."""
    import numpy as np
    from PIL import Image
    images = sorted((ROOT / 'processed' / SEQUENCE / 'images').glob('*_0.jpg'))
    assert len(images) == FRAMES, len(images)
    width, height = Image.open(images[0]).size
    mask, share = ego_mask(images)
    print(f'Ego bonnet mask: {share:.1%} of the front camera', flush=True)
    if not 0.01 <= share <= 0.40:
        raise RuntimeError(f'Ego mask covers {share:.1%} of the front image; expected 1-40 %. '
                           f'Inspect {ROOT / "ego-mask-preview.png"}')
    full = Image.fromarray(mask).resize((width, height), Image.NEAREST)
    path = SOURCE / 'data/ego_masks/pandaset/0.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    full.save(path)
    photo = np.asarray(Image.open(images[len(images) // 2]).convert('RGB'), float)
    shade = np.asarray(full)[..., None] > 0
    Image.fromarray(np.where(shade, 0.4 * photo + [153, 0, 0], photo).astype(np.uint8)).save(
        ROOT / 'ego-mask-preview.png')
    return share


def read_ego_polygons(spec, sources):
    """{camera index: [polygon, ...]} from an ego-masks.json; polygons are lists of
    [x, y] image fractions (0..1) in the rectified (converted) images."""
    if spec.get('clip_id') != CLIP['clip_id']:
        raise ValueError(f"ego-masks.json is for clip {spec.get('clip_id')}, not {CLIP['clip_id']}")
    cameras = spec.get('cameras')
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError('ego-masks.json needs a non-empty "cameras" object')
    index = {source: i for i, source in enumerate(sources)}
    out = {}
    for source, polygons in cameras.items():
        if source not in index:
            raise ValueError(f'ego-masks.json names {source}, which this clip does not hold')
        if not isinstance(polygons, list):
            raise ValueError(f'{source}: expected a list of polygons')
        for polygon in polygons:
            if (not isinstance(polygon, list) or len(polygon) < 3 or not all(
                    isinstance(point, list) and len(point) == 2 and all(
                        isinstance(v, (int, float)) and 0 <= v <= 1 for v in point) for point in polygon)):
                raise ValueError(f'{source}: each polygon needs >= 3 [x, y] points within 0..1')
        out[index[source]] = polygons
    return out


def write_polygon_ego_masks():
    """Rasterise ego-masks.json into data/ego_masks/pandaset/<cam>.png (OmniRe
    excludes those pixels from the loss) and save ego-mask-preview-<cam>.png."""
    import numpy as np
    from PIL import Image, ImageDraw
    sources = [CLIP_SOURCES[folder] for folder in PANDASET_CAMERAS[:CAMERAS]]
    polygons = read_ego_polygons(json.loads(EGO_MASKS.read_text()), sources)
    shares = {}
    for camera, camera_polygons in sorted(polygons.items()):
        images = sorted((ROOT / 'processed' / SEQUENCE / 'images').glob(f'*_{camera}.jpg'))
        assert len(images) == FRAMES, len(images)
        width, height = Image.open(images[0]).size
        mask = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for polygon in camera_polygons:
            draw.polygon([(x * width, y * height) for x, y in polygon], fill=255)
        share = float(np.asarray(mask).mean() / 255)
        path = SOURCE / f'data/ego_masks/pandaset/{camera}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        mask.save(path)
        for which, image in (('first', images[0]), ('last', images[-1])):
            photo = np.asarray(Image.open(image).convert('RGB'), float)
            shade = np.asarray(mask)[..., None] > 0
            Image.fromarray(np.where(shade, 0.4 * photo + [153, 0, 0], photo).astype(np.uint8)).save(
                ROOT / f'ego-mask-preview-{camera}-{which}.png')
        print(f'Ego mask, camera {camera} ({sources[camera]}): {share:.1%} from ego-masks.json', flush=True)
        shares[camera] = share
    return shares


def masks():
    import torch
    import numpy as np
    from PIL import Image
    if CLIP and EGO_MASKS.is_file():
        write_polygon_ego_masks()
    elif CLIP and CAMERAS == 6:
        raise RuntimeError(f'Six-camera clips need hand-drawn ego masks: {EGO_MASKS}')
    elif CLIP:
        write_ego_mask()
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    model_id = 'nvidia/segformer-b0-finetuned-cityscapes-1024-1024'
    processor = SegformerImageProcessor.from_pretrained(model_id)
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).cuda().eval()
    sky_ids = [int(i) for i, name in model.config.id2label.items() if name.lower() == 'sky']
    assert len(sky_ids) == 1, model.config.id2label
    scene = ROOT / 'processed' / SEQUENCE
    with torch.no_grad():
        for frame in range(FRAMES):
            for camera in range(TRAIN_CAMERAS):
                name = f'{frame:03d}_{camera}'
                with Image.open(scene / f'images/{name}.jpg') as raw:
                    image = raw.convert('RGB')
                inputs = processor(images=image, return_tensors='pt').to('cuda')
                outputs = model(**inputs)
                labels = processor.post_process_semantic_segmentation(
                    outputs, target_sizes=[(image.height, image.width)])[0]
                mask = (labels == sky_ids[0]).cpu().numpy().astype(np.uint8) * 255
                Image.fromarray(mask).save(scene / f'sky_masks/{name}.png')
            print(f'Sky masks: {frame + 1}/{FRAMES} timestamps', flush=True)
    (ROOT / 'mask-model.json').write_text(json.dumps({
        'model': model_id, 'commit': getattr(model.config, '_commit_hash', None),
        'sky_label': sky_ids[0]}, indent=2))


def configure_training(cfg):
    cfg.pop('dataset', None)
    cfg.seed = 42
    cfg.model.pop('SMPLNodes')
    cfg.data.data_root = str(ROOT / 'processed')
    cfg.data.scene_idx = int(SEQUENCE)
    cfg.data.start_timestep = 0
    cfg.data.end_timestep = FRAMES - 1
    cfg.data.pixel_source.load_smpl = False
    cfg.data.pixel_source.test_image_stride = 4
    cfg.data.pixel_source.cameras = list(range(TRAIN_CAMERAS))
    cfg.data.pixel_source.downscale_when_loading = [DOWNSCALE] * TRAIN_CAMERAS
    cfg.trainer.optim.num_iters = STEPS
    if PRESET == 'pilot':
        cfg.trainer.res_schedule.downscale_times = 0
        cfg.model.Background.init.from_lidar.num_samples = 200000
        cfg.model.Background.init.near_randoms = 10000
        cfg.model.Background.init.far_randoms = 10000
    # Reconstruction retains upstream densification and resolution schedules.
    # SMPL remains disabled because fitted human templates are not staged.


def train():
    enter_source()
    import numpy as np
    import torch
    from PIL import Image
    from omegaconf import OmegaConf
    from datasets.driving_dataset import DrivingDataset
    from models.trainers import MultiTrainer
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    cfg = OmegaConf.merge(OmegaConf.load('configs/omnire.yaml'),
                          # 6cams keeps images in host memory (preload_device: cpu).
                          OmegaConf.load(f'configs/datasets/pandaset/{TRAIN_CAMERAS}cams.yaml'))
    configure_training(cfg)
    OmegaConf.save(cfg, ROOT / 'config.yaml')
    dataset = DrivingDataset(cfg.data)
    assert dataset.test_image_set is not None and len(dataset.test_image_set) > 0
    trainer = MultiTrainer(
        **cfg.trainer, num_timesteps=dataset.num_img_timesteps, model_config=cfg.model,
        num_train_images=len(dataset.train_image_set), num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps, scene_aabb=dataset.get_aabb().reshape(2, 3),
        device=torch.device('cuda'))
    trainer.init_gaussians_from_dataset(dataset)
    trainer.initialize_optimizer()
    def on_gpu(values):
        return {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in values.items()}
    with (ROOT / 'losses.jsonl').open('w') as log:
        for step in range(STEPS + 1):
            trainer.set_train()
            trainer.preprocess_per_train_step(step)
            trainer.optimizer_zero_grad()
            info, camera = dataset.train_image_set.next(trainer._get_downscale_factor())
            info, camera = on_gpu(info), on_gpu(camera)
            outputs = trainer(info, camera)
            trainer.update_visibility_filter()
            losses = trainer.compute_losses(outputs, info, camera)
            assert losses and all(torch.isfinite(v).all() for v in losses.values()), losses
            trainer.backward(losses)
            trainer.postprocess_per_train_step(step)
            if step % 50 == 0:
                record = {'step': step, **{k: float(v.detach()) for k, v in losses.items()}}
                log.write(json.dumps(record) + '\n')
                log.flush()
                print(f'Step {step}/{STEPS}: loss={sum(record[k] for k in losses):.5f}', flush=True)
            if step in (500, STEPS) or (PRESET == 'reconstruction' and step > 0 and step % 5000 == 0):
                trainer.save_checkpoint(str(ROOT), is_final=(step == STEPS))
    trainer.set_eval()
    previews = ROOT / 'previews'
    previews.mkdir()
    scores = []
    # PandaSet folder names (front, front_left, ...); the renderer smoke test reads them back.
    camera_names = [name[:-len('_camera')] for name in PANDASET_CAMERAS[:TRAIN_CAMERAS]]
    with torch.no_grad():
        for i in range(len(dataset.test_image_set)):
            info, camera = dataset.test_image_set.get_image(i, 1.0)
            info, camera = on_gpu(info), on_gpu(camera)
            outputs = trainer(info, camera)
            assert torch.isfinite(outputs['rgb']).all()
            truth, rgb = info['pixels'], outputs['rgb'].clamp(0, 1)
            assert truth.shape == rgb.shape and torch.isfinite(rgb).all()
            a, b = truth.permute(2, 0, 1)[None], rgb.permute(2, 0, 1)[None]
            trainer.psnr.reset()
            trainer.lpips.reset()
            values = {'psnr': float(trainer.psnr(a, b)), 'ssim': float(trainer.ssim(a, b)),
                      'lpips': float(trainer.lpips(a, b))}
            full_index = dataset.test_indices[i]
            frame, camera_idx = divmod(int(full_index), TRAIN_CAMERAS)
            name = f'{frame:03d}_{camera_names[camera_idx]}.png'
            comparison = torch.cat((truth, rgb), dim=1).clamp(0, 1)
            Image.fromarray((comparison.cpu().numpy() * 255).astype(np.uint8)).save(previews / name)
            scores.append({'frame': frame, 'camera': camera_names[camera_idx], **values})
    (ROOT / 'metrics.json').write_text(json.dumps(scores, indent=2, allow_nan=False))
    title = f'PhysicalAI-AV {CLIP["clip_id"]} as {SEQUENCE}' if CLIP else f'PandaSet{SEQUENCE}'
    (ROOT / 'index.html').write_text(f'<h1>{title} {PRESET}</h1><p>Reference LEFT; reconstruction RIGHT</p>' +
        ''.join(f'<h2>{p.stem}</h2><img style="max-width:100%" src="previews/{p.name}">'
                for p in sorted(previews.glob('*.png'))))
    print(f'PASS: real PandaSet{SEQUENCE} training and held-out renders completed', flush=True)
    print('Previews: reference LEFT, reconstruction RIGHT', flush=True)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    {'check': check, 'preprocess': preprocess, 'masks': masks, 'train': train}[sys.argv[1]]()
