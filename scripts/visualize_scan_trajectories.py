"""Render tracked ultrasound and evaluated trajectory envelopes in image-0 mm."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.nr_rec_fus.models.volume import splat
from geometry import ScanPrediction, calibration_tensors, global_from_labels, image_points


METHOD_COLORS = ("#cc252b", "#2363b0", "#aa6809", "#6e4598", "#18765f", "#c34686")
TRUTH_COLOR = "#484848"
POSE_KEYS = ("tool_global", "tool_relative", "image_global", "image_relative")


@dataclass(frozen=True)
class Method:
    name: str
    path: Path
    color: str


@dataclass(frozen=True)
class Wireframe:
    name: str
    color: str
    corners: np.ndarray


@dataclass(frozen=True)
class Panel:
    scan_id: str
    title: str
    frames_path: Path
    size: tuple[int, int]
    truth: ScanPrediction
    truth_corners: np.ndarray
    wires: list[Wireframe]
    camera: tuple[float, float]


def pose_stack(values, count, source):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (count, 4, 4) or not np.isfinite(values).all():
        raise ValueError(f"{source}: expected {count} finite 4×4 transforms, got {values.shape}")
    rotation = values[:, :3, :3]
    if (not np.allclose(values[:, 3], [0, 0, 0, 1], atol=2e-5, rtol=0)
            or not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3),
                               atol=2e-3, rtol=0)
            or np.any(np.linalg.det(rotation) <= 0)):
        raise ValueError(f"{source}: expected rigid homogeneous transforms")
    return torch.from_numpy(values)


def read_truth(path, count):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as source:
            return pose_stack(source["tool_to_world"], count, path)
    with h5py.File(path, "r") as source:
        return pose_stack(source["tforms"][:], count, path)


def read_prediction(path, labels, scale, spatial):
    """Read evaluated trajectories or compose explicitly named adjacent matrices."""
    with np.load(path, allow_pickle=False) as source:
        inputs = [key for key in POSE_KEYS if key in source]
        if len(inputs) != 1:
            raise ValueError(f"{path}: expected exactly one trajectory key from {POSE_KEYS}")
        key = inputs[0]
        relative = key.endswith("_relative")
        poses = pose_stack(source[key], len(labels) - int(relative), path)
        for name, matrix in (("pixel_to_mm", scale), ("image_mm_to_tool", spatial)):
            if name in source and not np.allclose(source[name], matrix.numpy(), atol=1e-7, rtol=0):
                raise ValueError(f"{path}: archived {name} differs from the scan calibration")

        field, bounds = None, None
        if "field" in source or "bounds" in source:
            if key != "tool_global" or "field" not in source or "bounds" not in source:
                raise ValueError(f"{path}: a refinement requires tool_global, field and bounds")
            field = torch.from_numpy(source["field"])
            limits = torch.from_numpy(source["bounds"]).to(field)
            if (field.ndim != 5 or field.shape[:2] != (1, 3) or min(field.shape[2:]) < 2
                    or not field.is_floating_point() or not torch.isfinite(field).all()
                    or limits.shape != (2, 1, 3) or not torch.isfinite(limits).all()
                    or not (limits[1] > limits[0]).all()):
                raise ValueError(f"{path}: invalid NR deformation field or image-0 bounds")
            bounds = tuple(limits)

    reference = path.with_name("reference.npz")
    if reference.exists() and not torch.allclose(read_truth(reference, len(labels)), labels,
                                                 atol=1e-6, rtol=0):
        raise ValueError(f"{path}: adjacent reference.npz belongs to a different scan or GT")
    if relative:
        from baselines.recon.models import chain_relative

        poses = chain_relative(poses)
    if key.startswith("image_"):
        poses = spatial @ poses @ torch.linalg.inv(spatial)
    # The evaluator uses these archived matrices as-is. Float32 calibration
    # conjugation can leave an identity residual of about 8e-6 mm.
    if not torch.allclose(poses[0], torch.eye(4, dtype=poses.dtype), atol=2e-5, rtol=0):
        raise ValueError(f"{path}: global poses must be expressed in the first-frame reference")
    return ScanPrediction(poses, scale, spatial, field, bounds)


def scan_corners(prediction, height, width):
    # Clockwise in the image, using the pixel centres of the evaluation grid.
    pixels = prediction.pixel_to_mm.new_tensor(
        [[1, width, width, 1], [1, 1, height, height], [0, 0, 0, 0], [1, 1, 1, 1]]
    )
    if prediction.field is not None:
        positions = torch.stack([prediction.positions(i, pixels)
                                 for i in range(len(prediction.tool_global))])
    else:
        positions = (prediction.image_global() @ (prediction.pixel_to_mm @ pixels))[:, :3]
    return positions.transpose(1, 2).numpy()


def frame_indices(count, step):
    return np.r_[np.arange(0, count - 1, step), count - 1]


def wireframe_topology(count, step):
    """Use sparse closed cross-sections and all frames on four corner rails."""
    rectangles = (4 * frame_indices(count, step)[:, None] + np.array([0, 1, 2, 3, 0])).tolist()
    rails = [list(range(corner, count * 4, 4)) for corner in range(4)]
    return np.array([value for line in rectangles + rails for value in (len(line), *line)],
                    dtype=np.int64)


def foreground_mask(frames, threshold):
    # One mask in sensor coordinates preserves dark pixels within the fan in
    # individual frames. Stationary black borders receive no splat weight.
    sample_ids = np.linspace(0, len(frames) - 1, min(len(frames), 32), dtype=int)
    mask = np.any(frames[sample_ids] > threshold, axis=0)
    if not mask.any():
        raise ValueError("No foreground in scan; lower --background-threshold")
    return mask


def compound_volume(frames, truth, corners, mask, spacing, pixel_step, batch_frames, max_voxels):
    """Splat raw intensities with the existing 8-neighbour reconstruction kernel."""
    minimum = np.floor(corners.min(axis=(0, 1)) / spacing) - 1
    maximum = np.ceil(corners.max(axis=(0, 1)) / spacing) + 1
    dimensions = (maximum - minimum + 1).astype(int)
    if math.prod(dimensions) > max_voxels:
        raise ValueError(f"GT volume requires {math.prod(dimensions):,} voxels. "
                         "Increase --voxel-mm or --max-voxels.")
    origin = minimum * spacing
    low = torch.from_numpy(origin).float()[None]
    high = torch.from_numpy(maximum * spacing).float()[None]
    shape = tuple(dimensions[::-1])

    height, width = frames.shape[1:]
    rows, cols = np.where(mask[::pixel_step, ::pixel_step])
    rows, cols = rows * pixel_step, cols * pixel_step
    if not len(rows):
        raise ValueError("Pixel subsampling missed all foreground; lower --pixel-step")
    pixels = image_points(height, width, dtype=truth.pixel_to_mm.dtype)
    base = (truth.pixel_to_mm @ pixels[:, rows * width + cols]).float()
    transforms = truth.image_global().float()
    y0, y1, x0, x1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    crop_rows, crop_cols = rows - y0, cols - x0
    intensity = torch.zeros((1, 1, *shape))
    weight = torch.zeros_like(intensity)
    for start in range(0, len(frames), batch_frames):
        stop = min(start + batch_frames, len(frames))
        values = torch.from_numpy(frames[start:stop, y0:y1, x0:x1][:, crop_rows, crop_cols]).float()
        positions = (transforms[start:stop] @ base)[None, :, :3]
        sums, counts = splat(positions, values[None], (low, high), shape, return_sums=True)
        intensity.add_(sums)
        weight.add_(counts)
    # Suppress only round-off-sized weights before division, so a sample on a
    # grid point cannot leave a visible copy at a nominally zero-weight neighbour.
    minimum_weight = 1e-5
    intensity.masked_fill_(weight < minimum_weight, 0).div_(weight.clamp_min_(minimum_weight))
    return intensity[0, 0].numpy(), origin


def load_panels(args, scale, spatial):
    manifests = [args.manifest] if args.manifest else [
        args.root / "manifests" / f"{split}.jsonl" for split in ("train", "val")
    ]
    wanted = {scan["id"] for scan in args.scans}
    rows = {}
    for manifest in manifests:
        if not manifest.is_file() and not args.manifest:
            continue
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                scan_id = row["id"]
                if scan_id in wanted:
                    if scan_id in rows:
                        raise ValueError(f"Ambiguous scan ID {scan_id}; specify --manifest")
                    rows[scan_id] = row
    if wanted - rows.keys():
        raise ValueError(f"Scan IDs missing from the manifests: {sorted(wanted - rows.keys())}")

    panels = []
    for scan in args.scans:
        scan_id = scan["id"]
        row = rows[scan_id]
        path = args.root / row["frames_path"]
        with h5py.File(path, "r") as source:
            frames = source["frames"]
            expected = (row["num_frames"], row["height"], row["width"])
            if frames.shape != expected or frames.dtype != np.uint8 or len(frames) < 2:
                raise ValueError(f"{path}: expected uint8 frames {expected}, with at least two frames")
            count, height, width = frames.shape
        # Same unresized pixel-to-mm calibration as full-scan evaluation.
        gt_path = scan.get("ground_truth", args.ground_truth) or args.root / row["tforms_path"]
        labels = read_truth(gt_path, count)
        truth = ScanPrediction(global_from_labels(labels), scale, spatial)
        truth_corners = scan_corners(truth, height, width)
        wires = [Wireframe("Ground truth", TRUTH_COLOR, truth_corners)] if args.show_truth else []
        for method in args.methods:
            prediction_path = scan.get("predictions", {}).get(method.name, method.path)
            if prediction_path.is_dir():
                prediction_path = prediction_path / scan_id / "prediction.npz"
            prediction = read_prediction(prediction_path, labels, scale, spatial)
            corners = scan_corners(prediction, height, width)
            wires.append(Wireframe(method.name, method.color, corners))
        panels.append(Panel(scan_id, scan.get("title", scan_id), path, (height, width),
                            truth, truth_corners, wires, scan.get("camera", args.camera)))
    return panels


def fitted_camera(panel, aspect):
    # Image y is depth through the transducer face. Keep shallower tissue up.
    azimuth, elevation = np.deg2rad(panel.camera)
    direction = np.array([np.cos(elevation) * np.sin(azimuth), -np.sin(elevation),
                          np.cos(elevation) * np.cos(azimuth)])
    right = np.array([-np.cos(azimuth), 0, np.sin(azimuth)])
    up = np.cross(direction, right)
    points = np.concatenate([panel.truth_corners, *(wire.corners for wire in panel.wires)])
    points = points.reshape(-1, 3)
    # Use the centre of the visible scene in the camera basis, and keep the
    # same camera distance in all panels so millimetres are comparable.
    basis = np.stack([right, up, direction], axis=1)
    view = points @ basis
    middle = (view.min(axis=0) + view.max(axis=0)) / 2
    horizontal, vertical, depth = (view - middle).T
    tangent = np.tan(np.deg2rad(30 / 2))
    distance = np.max(depth + 1.20 * np.maximum(abs(horizontal) / aspect, abs(vertical)) / tangent)
    return middle @ basis.T, direction, up, distance


def volume_mesh(pv, values, origin, spacing):
    grid = pv.ImageData(dimensions=values.shape[::-1], spacing=(spacing,) * 3, origin=origin)
    grid.point_data["intensity"] = values.ravel(order="C")
    grid.field_data["units"] = ["mm"]
    grid.field_data["coordinate_frame"] = ["first ultrasound image"]
    return grid


def add_textured_slices(pv, plotter, frames, corners, foreground, profile, args):
    height, width = frames.shape[1:]
    left, right = 0.5 / width, 1 - 0.5 / width
    bottom, top = 0.5 / height, 1 - 0.5 / height
    texture_coords = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    greys = np.rint(255 * (0.08 + 0.75 * profile)).astype(np.uint8)
    alpha = np.rint(255 * args.opacity * np.sqrt(profile)).astype(np.uint8)
    for index in frame_indices(len(frames), args.slice_step):
        image = frames[index]
        rgba = np.empty((*image.shape, 4), dtype=np.uint8)
        rgba[..., :3] = greys[image][..., None]
        rgba[..., 3] = foreground * alpha[image]
        plane = pv.PolyData(corners[index], faces=[4, 0, 1, 2, 3])
        plane.active_texture_coordinates = texture_coords
        texture = pv.numpy_to_texture(rgba)
        texture.interpolate = True
        plotter.add_mesh(plane, texture=texture, lighting=False, render=False)


def viewport_label(renderer, text, x, y, size, color):
    from vtkmodules.vtkRenderingCore import vtkTextActor

    actor = vtkTextActor()
    actor.SetInput(text)
    actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    actor.SetPosition(x, y)
    style = actor.GetTextProperty()
    style.SetFontFamilyToArial()
    style.SetFontSize(size)
    style.SetColor(*color)
    style.SetJustificationToCentered()
    style.SetVerticalJustificationToCentered()
    renderer.AddViewProp(actor)


def render(pv, panels, args):
    from matplotlib.colors import LinearSegmentedColormap

    width, height = args.size
    legend = panels[0].wires
    legend_fraction = 0.086 if legend else 0
    cameras = [fitted_camera(panel, width / (len(panels) * height * (1 - legend_fraction)))
               for panel in panels]
    distance = max(camera[-1] for camera in cameras) / args.zoom
    low, high = args.intensity
    profile = np.clip((np.arange(256) - low) / (high - low), 0, 1)
    # Keep low grey values visible without turning bright fascia into white.
    cmap = LinearSegmentedColormap.from_list("ultrasound", np.repeat(
        (0.10 + 0.66 * profile)[:, None], 3, axis=1))
    opacity = np.rint(255 * args.opacity * profile**0.8).astype(np.uint8)
    plotting = args.output or args.interactive
    plotter = None
    if plotting:
        layout = ({"shape": (2, len(panels)), "groups": [(0, range(len(panels)))],
                   "row_weights": [legend_fraction, 1 - legend_fraction]}
                  if legend else {"shape": (1, len(panels))})
        plotter = pv.Plotter(**layout, border=False, window_size=args.size,
                             off_screen=not args.interactive)
    try:
        if plotter and legend:
            plotter.subplot(0, 0)
            plotter.set_background("white")
            spans = np.array([len(wire.name) + 6 for wire in legend])
            positions = (np.cumsum(spans) - spans / 2) / spans.sum()
            text_size = max(12, min(round(height * 0.031), round(width * 1.55 / spans.sum())))
            for x, wire in zip(positions, legend):
                viewport_label(plotter.renderer, f"—  {wire.name}", 0.10 + 0.80 * x, 0.50,
                               text_size, pv.Color(wire.color).float_rgb)
        for index, (panel, camera) in enumerate(zip(panels, cameras)):
            print(f"Processing {panel.scan_id}", flush=True)
            if plotter:
                plotter.subplot(int(bool(legend)), index)
                plotter.set_background("white")
            blocks = pv.MultiBlock()
            with h5py.File(panel.frames_path, "r") as source:
                frames = source["frames"]
                foreground = foreground_mask(frames, args.background_threshold)
                if args.render_mode == "volume" or args.geometry_dir:
                    values, origin = compound_volume(
                        frames, panel.truth, panel.truth_corners, foreground, args.voxel_mm,
                        args.pixel_step, args.batch_frames, args.max_voxels
                    )
                    grid = volume_mesh(pv, values, origin, args.voxel_mm)
                    blocks["Ground truth volume"] = grid
                    if plotter and args.render_mode == "volume":
                        plotter.add_volume(
                            grid, scalars="intensity", clim=(0, 255), cmap=cmap,
                            opacity=opacity, opacity_unit_distance=2.0,
                            show_scalar_bar=False, render=False
                        )
                if plotter and args.render_mode == "slices":
                    add_textured_slices(pv, plotter, frames, panel.truth_corners, foreground,
                                        profile, args)
            for wire in panel.wires:
                count = len(wire.corners)
                mesh = pv.PolyData(wire.corners.reshape(-1, 3),
                                   lines=wireframe_topology(count, args.frame_step))
                mesh.point_data["frame_index"] = np.repeat(np.arange(count), 4)
                mesh.point_data["corner_index"] = np.tile(np.arange(4), count)
                mesh.field_data["color_rgb"] = [pv.Color(wire.color).int_rgb]
                mesh.field_data["units"] = ["mm"]
                blocks[wire.name] = mesh
                if plotter:
                    plotter.add_mesh(mesh, color=wire.color, line_width=args.line_width,
                                     lighting=False, render=False)
            if args.geometry_dir:
                path = args.geometry_dir / panel.scan_id / "scene.vtm"
                path.parent.mkdir(parents=True, exist_ok=True)
                blocks.save(path)
            if plotter:
                viewport_label(plotter.renderer, panel.title, 0.50, 0.94,
                               max(12, round(height * 0.030)), (0.14, 0.14, 0.14))
                target, direction, up, _ = camera
                plotter.camera_position = (target + direction * distance, target, up)
                plotter.camera.view_angle = 30
                plotter.reset_camera_clipping_range()

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.output.parent) as temp:
                candidate = Path(temp) / "figure.png"
                plotter.show(screenshot=candidate, interactive=False, auto_close=False)
                candidate.replace(args.output)
        if args.interactive:
            plotter.show(title="Freehand ultrasound trajectories")
    finally:
        if plotter:
            plotter.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON settings, paths relative to this file")
    parser.add_argument("--root", "--dataset-root", type=Path)
    parser.add_argument("--manifest", type=Path, help="Optional TUS-REC2024 JSONL scan manifest")
    parser.add_argument("--calibration", type=Path, help="Defaults to the dataset calib_matrix.csv")
    parser.add_argument("--scan", dest="scans", action="append", help="Scan ID, repeat for panels")
    parser.add_argument("--ground-truth", type=Path, help="Override GT for a single scan")
    parser.add_argument("--method", dest="methods", action="append", nargs="+",
                        metavar="VALUE", help="NAME PATH [COLOR], repeat for different methods")
    parser.add_argument("--show-truth", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--frame-step", type=int, help="Frame interval for wireframe rectangles")
    parser.add_argument("--camera", nargs=2, type=float, metavar=("AZIMUTH", "ELEVATION"))
    parser.add_argument("--zoom", type=float)
    parser.add_argument("--line-width", type=float)
    parser.add_argument("--render-mode", choices=("volume", "slices"))
    parser.add_argument("--opacity", type=float)
    parser.add_argument("--intensity", nargs=2, type=int, metavar=("LOW", "HIGH"))
    parser.add_argument("--voxel-mm", type=float, help="Isotropic GT volume voxel pitch in mm")
    parser.add_argument("--pixel-step", type=int, help="In-plane sample interval for compounding")
    parser.add_argument("--slice-step", type=int, help="Frame interval for textured slice mode")
    parser.add_argument("--background-threshold", type=int, help="Stationary background threshold")
    parser.add_argument("--batch-frames", type=int, help="Frames per CPU splat batch")
    parser.add_argument("--max-voxels", type=int)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--output", type=Path, help="PNG export path")
    parser.add_argument("--geometry-dir", type=Path, help="Write a VTK multi-block scene per scan")
    parser.add_argument("--interactive", action=argparse.BooleanOptionalAction, default=None)
    cli = vars(parser.parse_args(argv))
    config_path = cli.pop("config")
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path else {}
    if not isinstance(config, dict) or config.keys() - cli.keys():
        parser.error("Config must be an object using the documented option keys")
    for key in ("root", "manifest", "calibration", "ground_truth", "output", "geometry_dir"):
        if config.get(key) is not None:
            config[key] = config_path.parent / config[key]
    settings = {"root": Path("data/tus-rec2024"), "scans": [], "methods": [], "show_truth": True,
                "frame_step": 100, "camera": (48, 23), "zoom": 1.0, "line_width": 2.0,
                "render_mode": "volume", "opacity": 0.72, "intensity": (9, 145), "voxel_mm": 0.65,
                "pixel_step": 1, "slice_step": 8, "background_threshold": 0, "batch_frames": 4,
                "max_voxels": 40_000_000, "cpu_threads": 4, "size": (1500, 1000),
                "interactive": False}
    settings.update({key: value for key, value in config.items() if value is not None})
    settings.update({key: value for key, value in cli.items() if value is not None})
    args = argparse.Namespace(**{key: settings.get(key) for key in cli})

    scans = []
    for scan in args.scans:
        item = {"id": scan} if isinstance(scan, str) else dict(scan)
        scan_id = Path(item["id"])
        if scan_id.is_absolute() or ".." in scan_id.parts or not scan_id.parts:
            parser.error(f"Invalid relative scan ID: {scan_id}")
        if item.get("ground_truth"):
            item["ground_truth"] = config_path.parent / item["ground_truth"]
        if item.get("predictions"):
            item["predictions"] = {name: config_path.parent / path
                                   for name, path in item["predictions"].items()}
        azimuth, elevation = item.get("camera", args.camera)
        if not math.isfinite(azimuth) or not -90 <= elevation <= 90:
            parser.error("Camera requires a finite azimuth and elevation in [-90, 90]")
        scans.append(item)
    args.scans = scans
    if not scans or len({scan["id"] for scan in scans}) != len(scans):
        parser.error("Specify at least one scan, without duplicate IDs")
    if args.ground_truth and len(scans) != 1:
        parser.error("Set ground_truth on individual config scan entries for multiple panels")
    if not (args.output or args.geometry_dir or args.interactive):
        parser.error("Specify --output, --geometry-dir or --interactive")
    if args.output and args.output.suffix.lower() != ".png":
        parser.error("--output must be a PNG path")
    if args.render_mode not in ("volume", "slices"):
        parser.error("render_mode must be volume or slices")
    if not 0 <= args.background_threshold < 255 or not 0 <= args.intensity[0] < args.intensity[1] <= 255:
        parser.error("Invalid background threshold or intensity window")
    if not 0 <= args.opacity <= 1:
        parser.error("Opacity must be in [0, 1]")
    for key in ("frame_step", "pixel_step", "slice_step", "batch_frames", "max_voxels", "cpu_threads"):
        value = getattr(args, key)
        if not isinstance(value, int) or value < 1:
            parser.error(f"{key} must be a positive integer")
    for key in ("voxel_mm", "zoom", "line_width"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{key} must be positive and finite")
    if len(args.size) != 2 or min(args.size) < 100:
        parser.error("Output size must be WIDTH HEIGHT, at least 100 pixels in each dimension")

    methods = []
    names = {"Ground truth", "Ground truth volume"}
    for index, spec in enumerate(args.methods):
        if cli["methods"] is not None:
            if len(spec) not in (2, 3):
                parser.error("Each --method takes NAME PATH [COLOR]")
            name, path, *color = spec
            path = Path(path)
            color = color[0] if color else None
        else:
            name, path, color = spec["name"], config_path.parent / spec["path"], spec.get("color")
        if not name.strip() or name in names:
            parser.error(f"Invalid or duplicate method name {name!r}")
        names.add(name)
        methods.append(Method(name, path, color or METHOD_COLORS[index % len(METHOD_COLORS)]))
    args.methods = methods
    for scan in scans:
        if scan.get("predictions", {}).keys() - {method.name for method in methods}:
            parser.error(f"Unknown method in per-scan prediction paths for {scan['id']}")
    return args


def main():
    args = parse_args()
    try:
        import pyvista as pv
    except ImportError as exc:
        raise SystemExit("Install requirements-visualization.txt to render trajectories.") from exc

    torch.set_num_threads(args.cpu_threads)
    scale, spatial = calibration_tensors(
        args.calibration or args.root / "calib_matrix.csv", dtype=torch.float64
    )
    for method in args.methods:
        pv.Color(method.color)
    panels = load_panels(args, scale, spatial)
    render(pv, panels, args)


if __name__ == "__main__":
    main()
