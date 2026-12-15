"""Score complete rigid FairBench archives with the SCC-Net forearm metrics.

Run from the repository root with python -m scripts.score_sccnet_archive.
The MICCAI paper specifies the metrics and the FDR ratio. The trajectory
point, alignment and reduction conventions used here are recorded in the output.
"""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

from datasets.tus_rec2024 import load_calibration


PAPER = "https://papers.miccai.org/miccai-2026/paper/0978_paper.pdf"
METRICS = ("RTE_mm", "RRE_deg", "ATE_mm", "F_Drift_mm", "FDR_pct")
FAIRBENCH = ("GPE", "GLE", "LPE", "LLE")
CONVENTIONS = ("image_center", "tool_origin")


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def relative(poses):
    return np.linalg.solve(poses[:-1], poses[1:])


def trajectory_metrics(prediction, truth):
    pred_local, true_local = relative(prediction), relative(truth)
    residual = np.linalg.solve(true_local, pred_local)
    rotation = residual[:, :3, :3]
    skew = rotation - rotation.swapaxes(-1, -2)
    sine = np.linalg.norm(skew[:, (2, 0, 1), (1, 2, 0)], axis=1) / 2
    cosine = (np.trace(rotation, axis1=1, axis2=2) - 1) / 2
    position_error = np.linalg.norm(prediction[:, :3, 3] - truth[:, :3, 3], axis=1)
    length = np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1).sum()
    if length <= 0:
        raise ValueError("Final drift rate requires a nonzero reference path length")
    return {
        "RTE_mm": np.linalg.norm(residual[:, :3, 3], axis=1).mean(),
        "RRE_deg": np.rad2deg(np.arctan2(sine, cosine)).mean(),
        "ATE_mm": np.sqrt(np.mean(position_error**2)),
        "F_Drift_mm": position_error[-1],
        "FDR_pct": 100 * position_error[-1] / length,
        "ATE_mean_mm": position_error.mean(),
        "reference_path_length_mm": length,
    }


@lru_cache(maxsize=256)
def dataset_reference(root, pose_path, landmarks_path, landmarks_key):
    with h5py.File(root / pose_path, "r") as poses, h5py.File(root / landmarks_path, "r") as landmarks:
        return poses["tforms"][:], landmarks[landmarks_key][:]


def require_close(actual, expected, description, *, atol=1e-8, rtol=0):
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=str(description))


def audit_geometry(prediction, truth, scale, spatial, landmarks, errors, original, meta):
    # Recompute landmark errors and approximate the full pixel grid by equal-area midpoints.
    pred_image = np.linalg.solve(spatial, prediction @ spatial)
    true_image = np.linalg.solve(spatial, truth @ spatial)
    global_delta = (pred_image - true_image)[1:, :3] @ scale
    pred_step = np.linalg.inv(pred_image[:-1])[:, :3, :3] @ np.diff(pred_image[:, :3], axis=0)
    true_step = np.linalg.inv(true_image[:-1])[:, :3, :3] @ np.diff(true_image[:, :3], axis=0)
    local_delta = (pred_step - true_step) @ scale
    frame = landmarks[:, 0] - 1  # Official N-1 DDF indexing, including frame 0 -> -1.
    points = np.column_stack((landmarks[:, 1:], np.zeros(len(frame)), np.ones(len(frame))))
    check = {}
    for name, delta, pixel_metric, landmark_metric in (
        ("global", global_delta, "GPE", "GLE"), ("local", local_delta, "LPE", "LLE")
    ):
        archived_pixel = errors[f"{name}_pixel_error_per_frame_mm"]
        archived_landmark = errors[f"{name}_landmark_errors_mm"]
        for metric, values in ((pixel_metric, archived_pixel), (landmark_metric, archived_landmark)):
            require_close(values.mean(), original[metric], f"{original['scan_id']} {metric} log")

        landmark = np.linalg.norm(np.einsum("lij,lj->li", delta[frame], points), axis=1)
        require_close(landmark, archived_landmark, f"{original['scan_id']} {landmark_metric}", atol=5e-6)
        nx, ny = 32, 24
        x, y = np.meshgrid((np.arange(nx) + 0.5) * meta["width"] / nx + 0.5,
                           (np.arange(ny) + 0.5) * meta["height"] / ny + 0.5)
        grid = np.stack((x.ravel(), y.ravel(), np.zeros(x.size), np.ones(x.size)))
        approximate = np.linalg.norm(delta @ grid, axis=1).mean(axis=1)
        require_close(approximate.mean(), archived_pixel.mean(),
                      f"{original['scan_id']} {pixel_metric} pixel quadrature", atol=0.003, rtol=0.001)
        check[f"{pixel_metric}_quadrature_abs_diff_mm"] = abs(approximate.mean() - archived_pixel.mean())
        check[f"{landmark_metric}_max_point_abs_diff_mm"] = np.abs(landmark - archived_landmark).max()
    return check


def check_hash(path, run, hashes):
    if hashes is not None:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != hashes.get(path.relative_to(run).as_posix()):
            raise ValueError(f"Archive SHA-256 mismatch: {path}")


def score_archive(folder, root, calibration):
    run = folder.parent.parent
    hash_file = run / "artifacts_sha256.json"
    hashes = json.loads(hash_file.read_text()) if hash_file.is_file() else None
    metrics_path, log_path = folder / "metrics.json", folder / "per_scan.jsonl"
    for path in (metrics_path, log_path):
        check_hash(path, run, hashes)
    meta = json.loads(metrics_path.read_text())
    manifest_path = Path(meta["manifest"])
    manifest, logs = jsonl(manifest_path), jsonl(log_path)
    ids = [row["id"] for row in manifest]
    if (not ids or len(set(ids)) != len(ids) or meta["partial"] or meta["scan_count"] != len(ids)
            or ids != [row["scan_id"] for row in logs]):
        raise ValueError(f"Archive/log coverage differs from the manifest: {folder}")

    scale = calibration["pixel_to_mm"]
    spatial = calibration["image_mm_to_tool"]
    rows = []
    for entry, original in zip(manifest, logs):
        scan_id = entry["id"]
        prediction_path, reference_path, errors_path = (
            folder / scan_id / name for name in ("prediction.npz", "reference.npz", "errors.npz")
        )
        for path in (prediction_path, reference_path, errors_path):
            check_hash(path, run, hashes)
        with np.load(prediction_path) as p, np.load(reference_path) as r:
            if "field" in p.files:
                raise ValueError(f"A rigid prediction is required: {prediction_path}")
            prediction, raw, landmarks = p["tool_global"], r["tool_to_world"], r["landmarks"]
            require_close(p["pixel_to_mm"], scale, prediction_path)
            require_close(p["image_mm_to_tool"], spatial, prediction_path)
        source_poses, source_landmarks = dataset_reference(
            root, entry["tforms_path"], entry["landmarks_path"], entry["landmarks_key"]
        )
        np.testing.assert_array_equal(raw, source_poses, err_msg=f"{scan_id} tracker poses")
        np.testing.assert_array_equal(landmarks, source_landmarks, err_msg=f"{scan_id} landmarks")
        n = entry["num_frames"]
        if (n < 2 or n != original["num_frames"] or prediction.shape != (n, 4, 4)
                or raw.shape != prediction.shape or not np.isfinite(prediction).all()
                or not np.isfinite(raw).all()):
            raise ValueError(f"Invalid trajectory or frame count: {scan_id}")
        prediction = prediction.astype(np.float64)
        # Some methods conjugate the identity through a float32 calibration.
        require_close(prediction[0], np.eye(4), f"{scan_id} first frame", atol=2e-5)
        truth = np.linalg.solve(raw[:1].astype(np.float64), raw.astype(np.float64))
        center = [(entry["width"] + 1) / 2, (entry["height"] + 1) / 2, 0, 1]
        basis = spatial.copy()
        basis[:, 3] = spatial @ scale @ center
        with np.load(errors_path) as errors:
            audit = audit_geometry(prediction, truth, scale, spatial, landmarks, errors, original, entry)
        prediction = np.linalg.solve(prediction[:1], prediction)
        rows.append({
            "scan_id": scan_id, "num_frames": n,
            "image_center": trajectory_metrics(np.linalg.solve(basis, prediction @ basis),
                                               np.linalg.solve(basis, truth @ basis)),
            "tool_origin": trajectory_metrics(prediction, truth),
            "fairbench": {name: original[name] for name in FAIRBENCH}, "audit": audit,
        })

    for name in FAIRBENCH:
        require_close(np.mean([row["fairbench"][name] for row in rows]), meta["mean"][name], f"{folder} {name}")
    return {
        "archive": str(folder), "method": meta["method"], "seed": meta["checkpoint_config"]["seed"],
        "split": meta["split"], "manifest": str(manifest_path), "checkpoint": meta["checkpoint"],
        "scan_count": len(rows), "sha256_files_verified": 2 + 3 * len(rows) if hashes is not None else 0,
        "metrics": {point: summarize([row[point] for row in rows]) for point in CONVENTIONS},
        "audit_max": {key: max(row["audit"][key] for row in rows) for key in rows[0]["audit"]},
        "per_scan": rows,
    }


def summarize(rows):
    return {key: {"mean": float(np.mean([row[key] for row in rows])),
                  "std": float(np.std([row[key] for row in rows]))} for key in rows[0]}


def across_seeds(archives):
    groups = {}
    for run in archives:
        groups.setdefault((run["method"], run["split"]), []).append(run)
    return [
        {"method": method, "split": split, "seeds": [run["seed"] for run in runs],
         "metrics": {point: summarize([{key: value["mean"] for key, value in run["metrics"][point].items()}
                                       for run in runs]) for point in CONVENTIONS}}
        for (method, split), runs in groups.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path, help="Complete evaluation directories")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/tus-rec2024"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calibration = load_calibration(args.dataset_root / "calib_matrix.csv")
    archives = [score_archive(folder, args.dataset_root, calibration) for folder in args.archives]
    result = {
        "paper": PAPER,
        "protocol": {
            "alignment": "First frame, fixed rigid gauge, no fitted alignment or scaling",
            "image_center": "Rigid image coordinates centered at the full-resolution image midpoint (320.5, 240.5)",
            "tool_origin": "Rigid tracking-tool coordinates, recorded as a sensitivity check",
            "RTE_mm": "Mean adjacent-frame relative translation residual norm",
            "RRE_deg": "Mean adjacent-frame relative rotation residual angle in degrees",
            "ATE_mm": "RMSE of all frame position errors, including the anchored first frame",
            "F_Drift_mm": "Euclidean position error at the final frame",
            "FDR_pct": "100 times final drift divided by the sum of reference frame-to-frame translation lengths",
            "ATE_mean_mm": "Mean frame position error, recorded as a sensitivity check",
            "aggregation": "Equal scan weights within each seed, equal seed weights across seeds, population SD",
        },
        "archives": archives,
        "across_seeds": across_seeds(archives),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for group in result["across_seeds"]:
        print(group["method"], group["split"], json.dumps({key: group["metrics"]["image_center"][key]
                                                           for key in METRICS}))


if __name__ == "__main__":
    main()
