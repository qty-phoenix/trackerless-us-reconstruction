"""Measure native-resolution patch correlations using tracked TUS-REC2024 poses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from scipy.ndimage import binary_fill_holes

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/tus-rec2024"
sys.path.insert(0, str(ROOT))
from datasets.tus_rec2024 import load_calibration

SPLITS = ("train", "val", "internal_test", "external_val")
CENTER = np.array([319.5, 239.5])  # OpenCV convention
APEX = np.array([319.5, -60.0])
RADII = np.array([42, 54, 66, 78, 90, 102])
ANGLES = np.array([-34, -17, 0, 17, 34])
PATCH = 25
MIN_TEXTURE = 2.0  # 8-bit grayscale units after band-pass
CALIB = load_calibration(DATA / "calib_matrix.csv")
SPACING = CALIB["pixel_to_mm"].diagonal()[:2]
BASIS = CALIB["image_mm_to_tool"].copy()
BASIS[:3, 3] = (BASIS @ [*((CENTER + 1) * SPACING), 0, 1])[:3]
PHI = np.deg2rad(ANGLES)
POLAR = RADII[:, None, None] * np.column_stack([np.sin(PHI), np.cos(PHI)])
PATCH_CENTERS = np.rint(POLAR.reshape(-1, 2) / SPACING + APEX)
OFFSETS = np.stack(np.meshgrid(*([np.arange(PATCH) - PATCH // 2] * 2)), axis=-1)
GRID = PATCH_CENTERS[:, None, :] + OFFSETS.reshape(1, -1, 2)
CENTER_MM = (PATCH_CENTERS - CENTER) * SPACING
GRID_MM = (GRID - CENTER) * SPACING
GRID_MAP = tuple(np.ascontiguousarray(v, dtype=np.float32) for v in GRID.transpose(2, 0, 1))
GRID_INDEX = (GRID[:, :, 1].astype(int), GRID[:, :, 0].astype(int))
CHANNELS = ("texture_before", "texture_after", "texture_cubic_after", "raw_before", "raw_after")


def warp_coordinates(transform):
    # Each anchor pixel is projected orthogonally into the moving image plane.
    moving_mm = GRID_MM @ transform[:2, :2].T + transform[:2, 3]
    moving_pixels = moving_mm / SPACING + CENTER
    return tuple(np.ascontiguousarray(v, dtype=np.float32)
                 for v in moving_pixels.transpose(2, 0, 1))


def remap(image, coordinates, interpolation):
    return cv2.remap(image, *coordinates, interpolation, borderMode=cv2.BORDER_CONSTANT)


def texture(image):
    return cv2.GaussianBlur(image, (0, 0), 0.7) - cv2.GaussianBlur(image, (0, 0), 3.0)


def normalize_patches(values):
    centered = values - values.mean(axis=1, keepdims=True)
    sd = np.sqrt(np.mean(centered * centered, axis=1))
    return centered / np.maximum(sd[:, None], 1e-6), sd


def measure_pair(first, second, transform, field, native_valid):
    coordinates = warp_coordinates(transform)
    valid = native_valid & (remap(field, coordinates, cv2.INTER_LINEAR) == 255).all(1)
    first, second = first.astype(np.float32), second.astype(np.float32)
    first_texture, second_texture = texture(first), texture(second)
    reference, sd_reference = normalize_patches(first_texture[GRID_INDEX])
    moving = [second_texture[GRID_INDEX],
              remap(second_texture, coordinates, cv2.INTER_LINEAR),
              remap(second_texture, coordinates, cv2.INTER_CUBIC)]
    output = np.empty((len(CHANNELS), len(PATCH_CENTERS)), np.float32)
    valid &= sd_reference >= MIN_TEXTURE
    for index, patches in enumerate(moving):
        target, sd = normalize_patches(patches)
        valid &= sd >= MIN_TEXTURE
        output[index] = np.mean(reference * target, axis=1)

    reference, sd_reference = normalize_patches(first[GRID_INDEX])
    valid &= sd_reference > 1e-6
    for index, patches in enumerate(
        (second[GRID_INDEX], remap(second, coordinates, cv2.INTER_LINEAR)), start=3
    ):
        target, sd = normalize_patches(patches)
        valid &= sd > 1e-6
        output[index] = np.mean(reference * target, axis=1)
    output[:, ~valid] = np.nan
    return output


def measure_scan(job):
    row, pairs_per_scan = job
    n = row["num_frames"]
    # Take the midpoint of equally spaced time bins. All selected pairs have lag 1.
    count = min(pairs_per_scan, n - 1)
    index = ((np.arange(count) + 0.5) * (n - 1) / count).astype(int)
    with h5py.File(DATA / row["tforms_path"], "r") as source:
        poses = source["tforms"][:].astype(np.float64)
    if poses.shape != (n, 4, 4) or not np.isfinite(poses).all():
        raise ValueError(f"Unexpected tracked poses for {row['id']}")
    images_to_world = poses @ BASIS
    transforms = np.linalg.solve(images_to_world[index + 1], images_to_world[index])
    separation = transforms[:, 2, :2] @ CENTER_MM.T + transforms[:, 2, 3, None]
    center_motion = transforms[:, :3, 3]
    tilt = np.degrees(np.arctan2(np.linalg.norm(transforms[:, 2, :2], axis=1), transforms[:, 2, 2]))
    motion_xy = CENTER_MM @ transforms[:, :2, :2].transpose(0, 2, 1) + center_motion[:, None, :2]
    motion_xy = np.linalg.norm(motion_xy - CENTER_MM, axis=2)
    measurements = np.empty((count, len(CHANNELS), len(PATCH_CENTERS)), np.float32)
    with h5py.File(DATA / row["frames_path"], "r") as source:
        frames = source["frames"]
        if frames.shape != (n, 480, 640):
            raise ValueError(f"Unexpected frame shape for {row['id']}")
        # Three time points recover the static sector despite zero-valued tissue pixels.
        field = np.logical_or.reduce([frames[i] > 0 for i in (0, n // 2, n - 1)])
        field = binary_fill_holes(field).astype(np.uint8) * 255
        field = cv2.erode(field, np.ones((15, 15), np.uint8), borderType=cv2.BORDER_CONSTANT,
                          borderValue=0)
        native_valid = (field[GRID_INDEX] == 255).all(axis=1)
        for k, i in enumerate(index):
            first, second = frames[i:i + 2]
            measurements[k] = measure_pair(first, second, transforms[k], field, native_valid)

    return dict(index=index, separation_mm=separation, motion_mm=center_motion, tilt_deg=tilt,
                planar_shift_mm=motion_xy, zncc=measurements)


def validate_coordinates():
    identity = np.eye(4)
    np.testing.assert_array_equal(warp_coordinates(identity), GRID_MAP)
    rng = np.random.default_rng(117)
    reference = rng.integers(1, 256, (480, 640), dtype=np.uint8)
    # The same speckle moves right by 4 px and up by 3 px in the moving image.
    moving = np.roll(reference, (-3, 4), axis=(0, 1))
    pose_j = BASIS @ np.eye(4)
    shift = np.eye(4)
    shift[:3, 3] = [4 * SPACING[0], -3 * SPACING[1], 0.4]
    pose_i = BASIS @ shift
    relative = np.linalg.solve(pose_j, pose_i)
    np.testing.assert_allclose(relative, shift, atol=1e-10)
    field = np.full(reference.shape, 255, np.uint8)
    result = measure_pair(reference, moving, relative, field, np.ones(len(PATCH_CENTERS), bool))
    np.testing.assert_allclose(result[[1, 2, 4]], 1, atol=2e-6)
    assert np.mean(np.abs(result[0])) < 0.15


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-per-scan", type=int, default=80)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-scans", type=int)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("measurements.npz"))
    args = parser.parse_args()
    if args.pairs_per_scan < 1 or args.workers < 1:
        parser.error("pairs and workers must be positive")
    cv2.setNumThreads(1)
    validate_coordinates()
    manifest = DATA / "preprocessed/fairbench_v1"
    rows = [dict(json.loads(line), role=split) for split in SPLITS
            for line in (manifest / f"{split}.jsonl").read_text().splitlines()]
    if args.limit_scans is not None:
        rows = rows[:args.limit_scans]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Scan IDs must be unique across roles")
    jobs = [(row, args.pairs_per_scan) for row in rows]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for n, result in enumerate(workers.map(measure_scan, jobs, chunksize=2), start=1):
            results.append(result)
            if n == len(jobs) or n % 48 == 0:
                print(f"{n}/{len(jobs)} scans", flush=True)

    per_pair = {key: np.concatenate([item[key] for item in results]) for key in results[0]}
    scan_sizes = [len(item["index"]) for item in results]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, **per_pair, scan_offsets=np.cumsum([0, *scan_sizes]),
        scan_id=[r["id"] for r in rows], subject=[r["subject"] for r in rows],
        role=[r["role"] for r in rows], available_pairs=[r["num_frames"] - 1 for r in rows],
        channels=CHANNELS, centers=PATCH_CENTERS, radii_mm=RADII, angles_deg=ANGLES,
        spacing_mm=SPACING, pairs_per_scan=args.pairs_per_scan
    )
    print(f"{sum(scan_sizes)} sampled pairs saved in {args.output}", flush=True)


if __name__ == "__main__":
    main()
