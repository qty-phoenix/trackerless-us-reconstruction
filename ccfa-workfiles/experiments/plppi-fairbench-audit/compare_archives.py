"""Pair archived seed-0 results to exactly the completed PLPPI internal scans."""

from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1] / "trajectory-reliability")]

from audit import archive, centered_calibration, pixel_squared_components, relative, rotation_angle
from baselines.plppi.metrics import paper_metrics
from geometry import ScanPrediction


PRIMARY_METRICS = ("GPE", "GLE", "LPE", "LLE")
BASELINES = ("two_frame_cnn", "dc2_net", "longterm", "recon", "recon_offline",
             "moglo_fixed", "nr_rec_fus_rigid", "cat_longterm")
PLPPI = ROOT / "runs/plppi_journal_fairbench/seed_0/plppi/plppi"
MANIFEST = ROOT / "data/tus-rec2024/preprocessed/fairbench_v1/internal_test.jsonl"


def rows_from(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_geometry(directory):
    with np.load(directory / "reference.npz") as source:
        raw, landmarks = source["tool_to_world"], source["landmarks"]
    with np.load(directory / "prediction.npz") as source:
        assert "field" not in source.files, directory
        pose, scale, spatial = (source[k] for k in ("tool_global", "pixel_to_mm", "image_mm_to_tool"))
    return raw, landmarks, scale, spatial, pose


def compare_geometry(raw, scale, spatial, pose):
    prediction = ScanPrediction(*(torch.from_numpy(value).double() for value in (pose, scale, spatial)))
    metrics = paper_metrics(prediction, raw)
    center, variance, _ = centered_calibration(scale)
    basis = spatial @ center
    truth = relative(np.linalg.inv(basis) @ raw @ basis)
    estimate = relative(np.linalg.inv(basis) @ pose @ basis)
    delta = estimate - truth
    assert np.isclose(metrics["elevational_RMSE_mm"], np.sqrt(np.mean(delta[:, 2, 3]**2)), atol=1e-7)
    errors = pixel_squared_components(delta, variance).mean(axis=0)
    angle = rotation_angle(np.linalg.solve(truth[:, :3, :3], estimate[:, :3, :3]))
    normal = truth[:, 2, 3]
    top = np.argsort(np.abs(normal))[-int(np.ceil(len(normal) / 5)):]
    return metrics | {
        "rotation_MAE_deg": angle.mean(),
        "normal_pixel_squared_error_share": errors[1] / errors.sum(),
        "rotation_pixel_squared_error_share": errors[2:].sum() / errors.sum(),
        "inplane_center_MAE_mm": np.linalg.norm(delta[:, :2, 3], axis=1).mean(),
        "normal_center_MAE_mm": np.abs(delta[:, 2, 3]).mean(),
        "large_normal_motion_reference_mm": np.abs(normal[top]).mean(),
        "large_normal_motion_prediction_along_reference_mm": (
            np.sign(normal[top]) * estimate[top, 2, 3]).mean(),
        "large_normal_motion_MAE_mm": np.abs(delta[top, 2, 3]).mean(),
    }


def train_sampling_summary():
    counts = Counter()
    with (PLPPI / "training/steps.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split") == "train":
                for clip in row["frame_indices"]:
                    assert len(clip) == 4
                    counts.update(b - a for a, b in zip(clip, clip[1:]))
    total = counts.total()
    return {
        "sampled_edges": total,
        "mean_gap_frames": sum(gap * n for gap, n in counts.items()) / total,
        "adjacent_fraction": counts[1] / total,
        "gap_counts": dict(sorted(counts.items())),
    }


def means(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def main():
    evaluation = PLPPI / "internal_test"
    plppi_rows = rows_from(evaluation / "per_scan.jsonl")
    logged_scans = [row["scan_id"] for row in plppi_rows]
    expected_scans = [row["id"] for row in rows_from(MANIFEST)]
    assert logged_scans and logged_scans == expected_scans[:len(logged_scans)]
    reference, incomplete_scans = {}, {}
    for scan in logged_scans:
        files = ("reference.npz", "prediction.npz", "errors.npz")
        invalid = []
        for name in files:
            try:
                with ZipFile(evaluation / scan / name) as source:
                    if source.testzip() is not None:
                        invalid.append(name)
            except (OSError, BadZipFile):
                invalid.append(name)
        if invalid:
            incomplete_scans[scan] = invalid
            continue
        reference[scan] = read_geometry(evaluation / scan)
    scans = list(reference)
    assert scans == expected_scans[:len(scans)], "Expected a complete archival prefix"
    results = {}
    for method in ("plppi", *BASELINES):
        directory = evaluation if method == "plppi" else archive(method, 0, "internal_test")
        records = {r["scan_id"]: r for r in rows_from(directory / "per_scan.jsonl")}
        pairs = []
        for scan in scans:
            raw, points, scale, spatial, pose = (
                reference[scan] if method == "plppi" else read_geometry(directory / scan))
            assert all(np.array_equal(x, y) for x, y in zip(reference[scan][:4], (raw, points, scale, spatial))), (
                method, scan)
            archived = records[scan]
            assert len(raw) == len(pose) == archived["num_frames"], (method, scan)
            metrics = compare_geometry(raw, scale, spatial, pose)
            for key in ("DE", "FE", "FD", "elevational_RMSE_mm"):
                if key in archived:
                    assert np.isclose(metrics[key], archived[key], rtol=1e-8, atol=1e-8), (method, scan, key)
            metrics.update({key: archived[key] for key in (*PRIMARY_METRICS, "inference_seconds")})
            pairs.append(metrics)
        results[method] = {
            "source": str(directory.relative_to(ROOT)),
            "mean": means(pairs),
            "logged_row_sensitivity_check": means([
                {key: records[scan][key] for key in PRIMARY_METRICS} for scan in logged_scans]),
            "by_subject": {
                subject: means([r for scan, r in zip(scans, pairs) if scan.startswith(subject + "/")])
                for subject in sorted({scan.split("/")[0] for scan in scans})
            },
            "per_scan": dict(zip(scans, pairs)),
        }

    candidate = results["plppi"]["per_scan"]
    for baseline in BASELINES:
        comparator = results[baseline]["per_scan"]
        results[baseline]["plppi_better_scans"] = {
            metric: sum(candidate[scan][metric] < comparator[scan][metric] for scan in scans)
            for metric in (*PRIMARY_METRICS, "FD", "elevational_RMSE_mm")
        }
    print(json.dumps({
        "seed": 0, "scan_count": len(scans), "full_split_count": len(expected_scans),
        "logged_row_count": len(logged_scans), "incomplete_scans": incomplete_scans,
        "scans_per_subject": Counter(scan.split("/")[0] for scan in scans),
        "aggregation": "unweighted mean over the common scans",
        "plppi_training_sampling": train_sampling_summary(),
        "methods": results,
    }, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()
