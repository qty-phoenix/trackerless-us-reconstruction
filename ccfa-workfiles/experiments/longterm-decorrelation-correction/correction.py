"""Monotone decorrelation curves and a bounded normal-translation refiner."""
import numpy as np
from scipy.optimize import isotonic_regression

from prepare import BASIS

UPPER_MM = .60
MAX_UPDATE_MM = .15
MIN_SIGN_MM = .02
STEP_MM = .005
ALPHAS = (.25, .5, 1., 2., 4., 8.)
CURVE_MODES = ("single", "depth_equal", "depth_conf")


def texture_summary(zncc):
    patches = zncc.reshape(len(zncc), 3, 10)
    count = np.isfinite(patches).sum(axis=-1)
    mean = np.nansum(patches, axis=-1) / np.maximum(count, 1)
    mean[count < 4] = np.nan
    return mean, count


def fit_monotone(a, z):
    limits = np.arange(13) * .05
    centers, values, weights = [], [], []
    for lower, upper in zip(limits[:-1], limits[1:]):
        mask = (a >= lower) & (a < upper)
        if mask.sum() >= 50:
            centers.append(a[mask].mean())
            values.append(z[mask].mean())
            weights.append(mask.sum())
    if len(centers) < 5:
        raise ValueError("Insufficient training support for a decorrelation curve")
    fit = isotonic_regression(np.array(values), weights=np.array(weights), increasing=False)
    residual = z - np.interp(a, centers, fit.x)
    return dict(a_mm=np.asarray(centers), zncc=fit.x, bin_count=np.asarray(weights),
                sigma=float(np.maximum(residual.std(), .02)), n=len(a))


def fit_calibration(training):
    a, z, tilt, base_error = [], [], [], []
    gains = {"scale_edge": [], "scale_9_edge": []}
    for scan in training:
        before, target = scan["normal"], scan["true_normal"]
        for name, length in (("scale_edge", 1), ("scale_9_edge", 9)):
            full = len(before) // length * length
            x = before[:full].reshape(-1, length).mean(axis=1)
            y = target[:full].reshape(-1, length).mean(axis=1)
            gains[name].append([np.mean(x * y), np.mean(x * x)])
        idx = scan["idx"]
        score, count = texture_summary(scan["zncc"][:, 1])
        keep = (count >= 4).all(axis=1) & (np.abs(target[idx]) <= UPPER_MM)
        a.append(np.abs(target[idx][keep]))
        z.append(score[keep])
        tilt.append(scan["tilt"][idx][keep])
        base_error.append([before[idx][keep], target[idx][keep]])

    a, z, tilt = np.concatenate(a), np.concatenate(z), np.concatenate(tilt)
    error_pairs = np.concatenate(base_error, axis=1)
    scales = {"original": 1.0}
    for name, moments in gains.items():
        cross, norm = np.mean(moments, axis=0)
        scales[name] = float(cross / norm)
    prior_sigma = {name: float(max((np.abs(error_pairs[0] * factor) -
                                   np.abs(error_pairs[1])).std(), .025))
                   for name, factor in scales.items()}
    return dict(single=fit_monotone(a, z.mean(axis=1)),
                depth=[fit_monotone(a, z[:, i]) for i in range(3)], scales=scales,
                prior_sigma=prior_sigma, tilt_scale_deg=float(max(np.quantile(tilt, .75), .05)),
                training_observations=len(a))


def huber(value):
    distance = np.abs(value)
    return np.where(distance <= 1.5, .5 * value**2, 1.5 * distance - 1.125)


def amplitude_candidates(scan, calibration, prior_name):
    """Compute costs on an amplitude grid around each Long-Term proposal."""
    initial = scan["normal"][scan["idx"]]
    amplitude = np.abs(initial * calibration["scales"][prior_name])
    score, coverage = texture_summary(scan["zncc"][:, 1])
    take = (coverage >= 4).all(axis=1) & (np.abs(initial) >= MIN_SIGN_MM) & (amplitude <= UPPER_MM)
    # Guarantee that the original amplitude is represented exactly in the search.
    offsets = np.arange(-round(MAX_UPDATE_MM / STEP_MM), round(MAX_UPDATE_MM / STEP_MM) + 1) * STEP_MM
    grid = amplitude[take, None] + offsets
    regularizer = np.broadcast_to(.5 * (offsets / calibration["prior_sigma"][prior_name])**2, grid.shape)
    regularizer = np.where((grid < 0.) | (grid > UPPER_MM), np.inf, regularizer)

    curve = calibration["single"]
    avg = score[take].mean(axis=1)
    mean_zncc = np.interp(grid, curve["a_mm"], curve["zncc"])
    single_cost = huber((avg[:, None] - mean_zncc) / curve["sigma"])

    depth_cost, in_range = [], []
    for depth, curve in enumerate(calibration["depth"]):
        z = score[take, depth]
        mean_zncc = np.interp(grid, curve["a_mm"], curve["zncc"])
        depth_cost.append(huber((z[:, None] - mean_zncc) / curve["sigma"]))
        in_range.append((z >= min(curve["zncc"]) - 1.5 * curve["sigma"]) &
                        (z <= max(curve["zncc"]) + 1.5 * curve["sigma"]))
    depth_cost = np.stack(depth_cost, axis=1)
    weight = coverage[take] / 10 * np.array(in_range).T
    tilt = scan["tilt"][scan["idx"]][take]
    reliable_tilt = 1 / (1 + (tilt / calibration["tilt_scale_deg"])**2)
    costs = {"single": single_cost, "depth_equal": depth_cost.mean(axis=1),
             "depth_conf": (depth_cost * weight[:, :, None]).mean(axis=1) * reliable_tilt[:, None]}
    return amplitude, take, grid, regularizer, costs


def propose(scan, calibration, prior_name, modes):
    """Return signed normal motion for sampled edges, retaining initial sign."""
    amplitude, take, grid, regularizer, costs = amplitude_candidates(scan, calibration, prior_name)
    sign = np.sign(scan["normal"][scan["idx"]])
    results = {}
    for mode, alpha in modes:
        result = amplitude.copy()
        idx = (regularizer + alpha * costs[mode]).argmin(axis=1)
        result[take] = grid[np.arange(len(grid)), idx]
        results[mode, alpha] = result * sign
    return results, take


def shifted_trajectory(initial, delta_normal):
    """Add normal increments in the anchor image frame with original rotations."""
    if len(initial) != len(delta_normal) + 1:
        raise ValueError("One normal residual required per adjacent edge")
    normals = initial[:-1, :3, :3] @ BASIS[:3, 2]
    trajectory = initial.copy()
    trajectory[1:, :3, 3] += np.cumsum(normals * delta_normal[:, None], axis=0)
    return trajectory


def validate_update():
    from scipy.spatial.transform import Rotation
    from prepare import image_edges

    q = np.random.default_rng(1350)
    trace = np.broadcast_to(np.eye(4), (25, 4, 4)).copy()
    trace[:, :3, :3] = Rotation.from_rotvec(q.normal(size=(25, 3)) * .02).as_matrix()
    trace[:, :3, 3] = q.normal(size=(25, 3))
    delta = q.normal(size=24) * .05
    original = image_edges(trace)
    updated = shifted_trajectory(trace, delta)
    after = image_edges(updated)
    delta_matrices = np.zeros_like(after)
    delta_matrices[:, 2, 3] = delta
    np.testing.assert_array_equal(shifted_trajectory(trace, np.zeros(24)), trace)
    np.testing.assert_allclose(after - original, delta_matrices, atol=1e-10, rtol=0)
