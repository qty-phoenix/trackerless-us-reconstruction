"""Read-only FairBench trajectory failure analysis. Emit the audit as JSON."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"
DATA = ROOT / "data/tus-rec2024/preprocessed"
FORMAL = ("two_frame_cnn", "dc2_net", "longterm", "recon", "recon_offline",
          "nr_rec_fus_rigid", "moglo_fixed")
SPLITS = {"internal_test": 120, "external_val": 72}
WINDOW_EDGES = 9


def archive(method, seed, split):
    if method == "moglo_fixed":
        return RUNS / f"fairbench_v1_moglo_fixed/seed_{seed}/{split}"
    if method == "cat_longterm":
        return RUNS / f"cat_longterm_native_protocol_seed0/cat_flow/{split}"
    if split == "val":
        return RUNS / f"cat_inplane_residual_pair_seed0/{method}/val"
    name = {"recon_offline": "recon", "nr_rec_fus_rigid": "nr_rec_fus"}.get(method, method)
    suffix = "_offline" if method == "recon_offline" else ""
    return RUNS / f"fairbench_v1_formal/seed_{seed}/{name}/{name}/{split}{suffix}"


def relative(trajectory, lag=1):
    return np.linalg.inv(trajectory[:-lag]) @ trajectory[lag:]


def compose(edges):
    trajectory = np.empty((len(edges) + 1, 4, 4))
    trajectory[0] = np.eye(4)
    for index, edge in enumerate(edges, 1):
        trajectory[index] = trajectory[index - 1] @ edge
    return trajectory


def centered_calibration(pixel_to_mm):
    center = np.eye(4)
    center[:3, 3] = (pixel_to_mm @ [320.5, 240.5, 0, 1])[:3]
    # The discrete pixel grid has zero centered first moment and no x-y covariance.
    unit = np.array([pixel_to_mm[0, 0], pixel_to_mm[1, 1]])
    variance = unit**2 * (np.array([640, 480])**2 - 1) / 12
    # Midpoint quadrature for mean Euclidean pixel distance. The decomposition
    # below uses the exact discrete second moment, without quadrature.
    x, y = np.meshgrid((np.arange(16) + 0.5) / 16 - 0.5,
                       (np.arange(12) + 0.5) / 12 - 0.5)
    points = np.stack((x.ravel() * 640 * unit[0], y.ravel() * 480 * unit[1]))
    return center, variance, points


def pixel_squared_components(delta, variance):
    center = delta[:, :3, 3] ** 2
    rotation = (delta[:, :3, :2] ** 2) @ variance
    return np.column_stack((center[:, :2].sum(1), center[:, 2],
                            rotation[:, :2].sum(1), rotation[:, 2]))


def pixel_distance(estimate, target, points):
    delta = estimate - target
    offsets = delta[:, :3, :2] @ points + delta[:, :3, 3, None]
    return np.sqrt((offsets**2).sum(axis=1)).mean(axis=-1)


def rotation_angle(rotation):
    skew = rotation - rotation.transpose(0, 2, 1)
    sine = np.linalg.norm(skew[:, (2, 0, 1), (1, 2, 0)], axis=1) / 2
    cosine = (np.trace(rotation, axis1=1, axis2=2) - 1) / 2
    return np.rad2deg(np.arctan2(sine, cosine))


def scan_image_risk(scan_id, check_length):
    path = DATA / "two_frame_cnn_fairbench_120x160/frames" / f"{scan_id}.npy"
    frames = np.load(path, mmap_mode="r")
    assert frames.shape == (check_length, 120, 160) and frames.dtype == np.uint8, path
    roi = np.asarray(frames[:, 30:102:2, 16:144:2], dtype=np.float32)
    pixels = roi.reshape(len(roi), -1)
    pixels -= pixels.mean(1, keepdims=True)
    pixels /= np.maximum(np.linalg.norm(pixels, axis=1, keepdims=True), 1e-8)
    return 1 - (pixels[:-1] * pixels[1:]).sum(1)


def diagnostics(estimate, truth, lpe, gpe, variance, points):
    p, t = relative(estimate), relative(truth)
    components = pixel_squared_components(p - t, variance)
    q = np.abs(t[:, 2, 3])
    theta = rotation_angle(t[:, :3, :3])
    in_plane = np.linalg.norm(t[:, :2, 3], axis=1)
    n = len(lpe)
    top = np.argsort(lpe)[-int(np.ceil(n / 10)):]
    progress = (np.arange(n) + 0.5) / n
    for prediction, target, saved, tolerance in (
        (p, t, lpe, 0.002),
        (estimate[1:], truth[1:], gpe, 0.008),
    ):
        approximate_mean = pixel_distance(prediction, target, points).mean()
        assert np.isclose(approximate_mean, saved.mean(), rtol=0.003, atol=tolerance), (
            approximate_mean, saved.mean())

    result = dict(
        lpe=lpe.mean(), gpe=gpe.mean(), end_gpe=gpe[-1],
        pixel_mse=components.mean(axis=0),
        pixel_mse_share=components.sum(axis=0) / components.sum(),
        center_inplane_mae=np.linalg.norm(p[:, :2, 3] - t[:, :2, 3], axis=1).mean(),
        center_normal_mae=np.abs(p[:, 2, 3] - t[:, 2, 3]).mean(),
        rotation_deg=rotation_angle(np.linalg.inv(t[:, :3, :3]) @ p[:, :3, :3]).mean(),
        lpe_by_scan_decile=[v.mean() for v in np.array_split(lpe, 10)],
        gpe_by_scan_decile=[v.mean() for v in np.array_split(gpe, 10)],
        top_10pct_lpe_share=lpe[top].sum() / lpe.sum(),
        top_10pct_mse_share=components[top].sum() / components.sum(),
        normal_motion_quintiles=[np.abs(q[i]).mean() for i in np.array_split(np.argsort(q), 5)],
        normal_error_quintiles=[np.abs(p[i, 2, 3] - t[i, 2, 3]).mean()
                                for i in np.array_split(np.argsort(q), 5)],
        normal_prediction_signed_relative_quintiles=[
            (np.sign(t[i, 2, 3]) * p[i, 2, 3]).mean() for i in np.array_split(np.argsort(q), 5)],
        mean_abs_predicted_normal_motion_mm=np.abs(p[:, 2, 3]).mean(),
    )
    for name, key in (("normal_motion", q), ("inplane_motion", in_plane), ("rotation_motion", theta)):
        quintiles = np.array_split(np.argsort(key), 5)
        result[f"lpe_by_{name}_quintile"] = [lpe[i].mean() for i in quintiles]

    # Regular Long-Term stride-9 windows only. Exclude the terminal overlap.
    regular = (n // WINDOW_EDGES) * WINDOW_EDGES
    result["lpe_by_stride9_phase"] = lpe[:regular].reshape(-1, WINDOW_EDGES).mean(0)
    result["true_pixel_motion_by_stride9_phase"] = pixel_distance(
        t[:regular], np.eye(4), points).reshape(-1, WINDOW_EDGES).mean(0)

    # Counterfactual with exact truth for one component at a time. Ground truth
    # is substituted into increments expressed about the center of each slice.
    # These curves diagnose sensitivity; they cannot be obtained at inference.
    for name, field in (
        ("normal", (slice(None), 2, 3)),
        ("inplane", (slice(None), slice(0, 2), 3)),
        ("rotation", (slice(None), slice(0, 3), slice(0, 3))),
        ("worst_10pct_edges", (top, slice(None), slice(None))),
    ):
        candidate = p.copy()
        candidate[field] = t[field]
        result[f"oracle_{name}_lpe"] = pixel_distance(candidate, t, points).mean()
        result[f"oracle_{name}_gpe"] = pixel_distance(compose(candidate)[1:], truth[1:], points).mean()

    # Compare magnitude-only error with the direction of signed step bias.
    scan_direction = np.sign(np.median(t[:, 2, 3]))
    result["signed_normal_bias_mm"] = ((p[:, 2, 3] - t[:, 2, 3]) * scan_direction).mean()
    result["true_normal_per_edge_along_typical_direction_mm"] = (t[:, 2, 3] * scan_direction).mean()
    result["edge_lpe_early_middle_late"] = [lpe[mask].mean() for mask in
        (progress < 0.1, (progress >= 0.1) & (progress < 0.9), progress >= 0.9)]
    return result


def reliability(poses, truth, saved_lpe, image_risk, points):
    """Scores use predictions/images alone. Tracking enters error labels only."""
    n = ((len(truth) - 1) // WINDOW_EDGES) * WINDOW_EDGES
    starts = np.arange(0, n, WINDOW_EDGES)

    def window_average(edges):
        return edges[:n].reshape(-1, WINDOW_EDGES).mean(1)

    result = {}
    for target, comparator in (("longterm", "two_frame_cnn"), ("two_frame_cnn", "longterm"),
                               ("recon", "longterm")):
        primary = poses[target, 0]
        p = relative(primary)
        q = relative(poses[comparator, 0])
        primary_span = relative(primary, WINDOW_EDGES)[starts]
        true_span = relative(truth, WINDOW_EDGES)[starts]
        labels = {
            "window_mean_lpe": window_average(saved_lpe[target, 0]),
            "window_span_pixel_error": pixel_distance(primary_span, true_span, points),
            "window_span_normal_error": np.abs(primary_span[:, 2, 3] - true_span[:, 2, 3]),
        }
        same_model = [relative(poses[target, seed]) for seed in (1, 2)]
        signals = {
            "predicted_abs_normal_motion": window_average(np.abs(p[:, 2, 3])),
            "image_ncc_dissimilarity": window_average(image_risk),
            "cross_method_pixel_disagreement": window_average(pixel_distance(p, q, points)),
            "cross_method_normal_disagreement": window_average(np.abs(p[:, 2, 3] - q[:, 2, 3])),
            "cross_method_span_pixel_disagreement": pixel_distance(
                primary_span, relative(poses[comparator, 0], WINDOW_EDGES)[starts], points),
            "cross_seed_pixel_disagreement": window_average(np.mean(
                [pixel_distance(p, seed_estimate, points) for seed_estimate in same_model], axis=0)),
        }
        for label, errors in labels.items():
            oracle_rank = np.argsort(errors)
            keep = int(round(len(errors) * 0.8))
            row = {"window_count": len(errors), "all_coverage_risk": errors.mean(),
                   "oracle_risk_at_80pct_coverage": errors[oracle_rank[:keep]].mean()}
            for name, risk in signals.items():
                order = np.argsort(risk)
                row[name] = [spearmanr(risk, errors).statistic, errors[order[:keep]].mean()]
            result[f"{target}/{label}"] = row
    return result


def mean_dict(rows):
    return {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in rows[0]}


def read_centered_poses(folder):
    with np.load(folder / "prediction.npz") as pred, np.load(folder / "reference.npz") as ref:
        center, _, points = centered_calibration(pred["pixel_to_mm"])
        basis = pred["image_mm_to_tool"] @ center
        inverse_basis = np.linalg.inv(basis)
        raw = ref["tool_to_world"]
        truth = inverse_basis @ np.linalg.inv(raw[:1]) @ raw @ basis
        estimate = inverse_basis @ pred["tool_global"] @ basis
    return estimate, truth, points


def check_normal_scaling():
    """Compare two one-parameter, calibration-only motion corrections."""
    fit_root = archive("frozen_baseline", 0, "val")
    official = archive("two_frame_cnn", 0, "internal_test")
    fit_meta = json.loads((fit_root / "metrics.json").read_text())
    official_meta = json.loads((official / "metrics.json").read_text())
    source_checkpoint = ROOT / fit_meta["checkpoint_config"]["baseline_checkpoint"]
    assert source_checkpoint.resolve() == Path(official_meta["checkpoint"]).resolve()
    fit_paths = sorted(fit_root.glob("*/*/prediction.npz"))
    assert len(fit_paths) == 120 and {p.parent.parent.name for p in fit_paths} == {
        "040", "041", "042", "043", "044"}
    fit_moments = {"edge_fit": [], "9_edge_average_fit": []}
    for path in fit_paths:
        estimate, truth, _ = read_centered_poses(path.parent)
        p, t = relative(estimate)[:, 2, 3], relative(truth)[:, 2, 3]
        n = (len(p) // WINDOW_EDGES) * WINDOW_EDGES
        for key, a, b in (("edge_fit", p, t), ("9_edge_average_fit",
            p[:n].reshape(-1, WINDOW_EDGES).mean(1),
            t[:n].reshape(-1, WINDOW_EDGES).mean(1))):
            fit_moments[key].append([np.mean(a * b), np.mean(a * a)])
    multipliers = {"identity": 1.0}
    for name, moments in fit_moments.items():
        cross, squared = np.mean(moments, axis=0)
        multipliers[name] = cross / squared

    results = {"multipliers": multipliers, "fit_scans": len(fit_paths)}
    for split, expected in SPLITS.items():
        eval_paths = sorted(archive("two_frame_cnn", 0, split).glob("*/*/prediction.npz"))
        assert len(eval_paths) == expected
        observations = {name: [] for name in multipliers}
        for path in eval_paths:
            estimate, truth, points = read_centered_poses(path.parent)
            p, t = relative(estimate), relative(truth)
            true_normal = t[:, 2, 3]
            high_motion = np.argsort(np.abs(true_normal))[-int(np.ceil(len(t) / 5)):]
            for name, multiplier in multipliers.items():
                candidate = p.copy()
                candidate[:, 2, 3] *= multiplier
                normal_residual = candidate[:, 2, 3] - true_normal
                observations[name].append({
                    "normal_mae": np.abs(normal_residual).mean(),
                    "large_motion_normal_mae": np.abs(normal_residual[high_motion]).mean(),
                    "normal_bias_along_typical_scan_direction": (
                        np.sign(np.median(true_normal)) * normal_residual.mean()),
                    "lpe": pixel_distance(candidate, t, points).mean(),
                    "gpe": pixel_distance(compose(candidate)[1:], truth[1:], points).mean(),
                })
        results[split] = {name: mean_dict(rows) for name, rows in observations.items()}
    return results


def run_split(split, expected):
    if split == "val":
        methods = [("frozen_baseline", 0), ("cat_residual", 0), ("concat_residual", 0)]
    else:
        methods = [(method, seed) for method in FORMAL for seed in range(3)]
        methods.append(("cat_longterm", 0))
    scan_roots = {key: archive(*key, split) for key in methods}
    per_scan = {key: {r["scan_id"]: r for r in map(json.loads, (path / "per_scan.jsonl").read_text().splitlines())}
                for key, path in scan_roots.items()}
    scans = sorted(per_scan[methods[0]])
    assert len(scans) == expected
    for key, rows in per_scan.items():
        assert sorted(rows) == scans, key
    by_method = {key: [] for key in methods}
    reliability_rows = []
    for scan in scans:
        poses = {}
        saved_lpe = {}
        reference = None
        for key, path in scan_roots.items():
            folder = path / scan
            with np.load(folder / "reference.npz") as ref:
                raw = ref["tool_to_world"]
            with np.load(folder / "prediction.npz") as prediction:
                assert "field" not in prediction.files, folder
                scale, spatial, pose = (prediction[k] for k in ("pixel_to_mm", "image_mm_to_tool", "tool_global"))
            with np.load(folder / "errors.npz") as errors:
                lpe = errors["local_pixel_error_per_frame_mm"]
                gpe = errors["global_pixel_error_per_frame_mm"]
            stored = per_scan[key][scan]
            assert len(pose) == stored["num_frames"] == len(raw) == len(lpe) + 1 == len(gpe) + 1
            assert np.isclose(lpe.mean(), stored["LPE"]) and np.isclose(gpe.mean(), stored["GPE"])
            if reference is None:
                reference = raw, scale, spatial
                center, variance, points = centered_calibration(scale)
                basis = spatial @ center
                inverse_basis = np.linalg.inv(basis)
                truth = inverse_basis @ np.linalg.inv(raw[:1]) @ raw @ basis
            assert all(np.array_equal(a, b) for a, b in zip(reference, (raw, scale, spatial)))
            estimate = inverse_basis @ pose @ basis
            poses[key] = estimate
            saved_lpe[key] = lpe
            try:
                row = diagnostics(estimate, truth, lpe, gpe, variance, points)
            except AssertionError as error:
                raise ValueError(f"Geometry check failed for {folder}: {error}") from error
            by_method[key].append(row)
        if split != "val":
            image_risk = scan_image_risk(scan, len(truth))
            reliability_rows.append(reliability(poses, truth, saved_lpe, image_risk, points))

    out = {"scan_count": len(scans), "methods": {}}
    for method in dict.fromkeys(key[0] for key in methods):
        rows = [row for key, rows in by_method.items() if key[0] == method for row in rows]
        groups = [(scan, row) for key, rows in by_method.items() if key[0] == method
                  for scan, row in zip(scans, rows)]
        by_scan_shape = {shape: mean_dict([row for scan, row in groups if scan.split("_")[2] == shape])
                         for shape in "CLS"}
        out["methods"][method] = {
            "overall": mean_dict(rows),
            "by_seed": {str(seed): mean_dict(rows) for (name, seed), rows in by_method.items() if name == method},
            "by_scan_shape": by_scan_shape,
            "by_scan_orientation": {orientation: mean_dict([row for scan, row in groups
                                                           if scan.split("_")[1] == orientation])
                                    for orientation in ("Par", "Per")},
            "by_subject": {subject: mean_dict([row for scan, row in groups if scan.startswith(subject + "/")])
                           for subject in sorted({scan.split("/")[0] for scan in scans})},
            "worst_by_lpe_seed0": sorted(((scan, row["lpe"], row["gpe"]) for scan, row in
                                         zip(scans, by_method[method, 0])), key=lambda row: -row[1])[:5],
            "worst_by_gpe_seed0": sorted(((scan, row["lpe"], row["gpe"]) for scan, row in
                                         zip(scans, by_method[method, 0])), key=lambda row: -row[2])[:5],
        }
    if reliability_rows:
        out["reliability_seed0"] = {key: {
            "overall": mean_dict([row[key] for row in reliability_rows]),
            "by_subject": {subject: mean_dict([row[key] for scan, row in zip(scans, reliability_rows)
                                              if scan.startswith(subject + "/")])
                           for subject in sorted({scan.split("/")[0] for scan in scans})}
        } for key in reliability_rows[0]}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal-scale-only", action="store_true")
    args = parser.parse_args()
    report = {} if args.normal_scale_only else {
        split: run_split(split, expected) for split, expected in (SPLITS | {"val": 120}).items()}
    report["normal_scaling_seed0"] = check_normal_scaling()
    print(json.dumps(report, indent=2, allow_nan=False))
