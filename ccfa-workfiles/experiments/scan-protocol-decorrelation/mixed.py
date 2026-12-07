"""Gaussian nested random-intercept regression on matched scan-depth-separation cells."""
import itertools
import json

import numpy as np
import pandas as pd
from patsy import build_design_matrices, dmatrices
from scipy.optimize import minimize

from analyze import masked_mean
from controls import TABLES, add_cells, common_cells, load_pairs
from prepare import DEPTHS, HERE, ORIENTATIONS, PROTOCOLS, load_archive

FORMULA = (
    "zncc ~ z * C(protocol, Treatment('L')) * C(orientation) * C(depth, Treatment('shallow'))"
    " + I(z ** 2) + planar + tilt + z:planar + z:tilt + C(travel) + C(arm)"
)


def cell_sample():
    archive = load_archive()
    patches = np.isfinite(archive["zncc"][:, 1]).reshape(-1, 3, 10)
    distance = np.abs(archive["separation_mm"]).reshape(-1, 3, 10)
    local = masked_mean(np.where(patches, distance, np.nan), axis=-1)
    data = load_pairs(valid=False)
    for i, depth in enumerate(DEPTHS):
        data[depth] = local[:, i]
    data = add_cells(data.dropna(subset=["texture_after"]))
    keys, matched = common_cells(data)
    eligible = matched[keys].drop_duplicates()
    data = data.merge(eligible, on=keys, how="inner", validate="many_to_one")
    keys = ["subject", "scan_id", "protocol", "orientation", "arm", "travel", "depth", "local_bin"]
    out = []
    for depth in DEPTHS:
        within = data[data[depth] <= .5].copy()
        within["depth"] = depth
        within["z"] = within[depth] / .1
        within["local_bin"] = np.minimum(np.floor(within.z * 2), 9).astype(int)
        within = within.rename(columns={f"texture_after_{depth}": "texture", f"raw_after_{depth}": "raw"})
        out.append(within.groupby(keys, as_index=False).agg(
            pairs=("z", "size"), z=("z", "mean"), planar=("planar", "mean"), tilt=("tilt", "mean"),
            texture=("texture", "mean"), raw=("raw", "mean")))
    cells = pd.concat(out, ignore_index=True)
    cells = cells[cells.pairs >= 3].copy().reset_index(drop=True)
    cells.to_csv(TABLES / "mixed_cells.csv", index=False)
    return cells


def reml(sample, values, design):
    # For each subject, V = I + r_scan * Z_scan Z_scan' + r_subject * 11'.
    # The scan and subject rank-one updates use the Woodbury identity. Cache
    # the sufficient statistics once and optimize the two variance ratios.
    augmented = np.column_stack([design, values[:, 0]])
    subject_keys, subject = np.unique(sample.subject, return_inverse=True)
    scan_keys, scan = np.unique(sample.scan_id, return_inverse=True)
    n_subjects, n_scans = len(subject_keys), len(scan_keys)
    counts = np.bincount(scan)
    sums = np.zeros((n_scans, augmented.shape[1]))
    np.add.at(sums, scan, augmented)
    scan_owner = np.unique(np.column_stack([scan, subject]), axis=0)[:, 1]
    assert len(scan_owner) == n_scans
    subjects_raw = np.array([augmented[subject == n].T @ augmented[subject == n]
                             for n in range(n_subjects)])
    scan_products = sums[:, :, None] * sums[:, None, :]
    df = len(values) - design.shape[1]

    def components(log_ratios):
        scan_ratio, subject_ratio = np.exp(log_ratios)
        scale = 1 + scan_ratio * counts
        gram = subjects_raw.copy()
        np.add.at(gram, scan_owner, -(scan_ratio / scale)[:, None, None] * scan_products)
        sums_subject = np.zeros((n_subjects, augmented.shape[1]))
        np.add.at(sums_subject, scan_owner, sums / scale[:, None])
        n_subject = np.bincount(scan_owner, weights=counts / scale, minlength=n_subjects)
        denominator = 1 + subject_ratio * n_subject
        gram -= (subject_ratio / denominator)[:, None, None] * (
            sums_subject[:, :, None] * sums_subject[:, None, :])
        logdet = np.log(scale).sum() + np.log(denominator).sum()
        return gram, logdet

    def solve(gram):
        return np.linalg.solve(gram[..., :-1, :-1], gram[..., :-1, -1][..., None]).squeeze(-1)

    def objective(log_ratios):
        by_subject, logdet = components(log_ratios)
        gram = by_subject.sum(axis=0)
        beta = solve(gram)
        rss = gram[-1, -1] - gram[-1, :-1] @ beta
        sign, design_logdet = np.linalg.slogdet(gram[:-1, :-1])
        if rss <= 0 or sign <= 0:
            raise ValueError("Nonpositive REML covariance or residual sum")
        return logdet + design_logdet + df * np.log(rss / df)

    fit = minimize(objective, np.log([.4, .1]), method="L-BFGS-B", bounds=[(-12, 9)] * 2)
    if not fit.success:
        raise RuntimeError(f"Mixed-model optimization failed: {fit.message}")
    by_subject, _ = components(fit.x)
    gram = by_subject.sum(axis=0)
    beta = solve(gram)
    residual = (gram[-1, -1] - gram[-1, :-1] @ beta) / df
    rng = np.random.default_rng(202412)
    weights = rng.multinomial(n_subjects, np.repeat(1 / n_subjects, n_subjects), size=4000)
    draws = (weights @ by_subject.reshape(n_subjects, -1)).reshape(-1, *gram.shape)
    bootstrap_beta = solve(draws)
    scan_var, subject_var = np.exp(fit.x) * residual
    return beta, bootstrap_beta, dict(residual_var=residual, scan_var=scan_var,
                                      subject_var=subject_var, reml_objective=float(fit.fun),
                                      scans=n_scans, subjects=n_subjects)


def contrasts(beta, draws, design_info, sample):
    def evaluate(vector):
        lower, upper = np.quantile(draws @ vector, [.025, .975])
        return {"mean": float(beta @ vector), "lo": float(lower), "hi": float(upper)}

    # Endpoints keep all protocol/depth cells in the observed range per orientation.
    endpoints = {"Par": (.05, .19), "Per": (.15, .35)}
    def mapping(q, protocol, orient, depth):
        point = pd.DataFrame(dict(z=[q/.1], protocol=[protocol], orientation=[orient], depth=[depth],
                                  arm=["LH"], travel=["DtP"], planar=[sample.planar.median()],
                                  tilt=[sample.tilt.median()]))
        return np.asarray(build_design_matrices([design_info], point)[0])[0]

    grid = {}
    rows = []
    for shape, orient, depth in itertools.product(PROTOCOLS, ORIENTATIONS, DEPTHS):
        low, high = endpoints[orient]
        v = mapping(high, shape, orient, depth) - mapping(low, shape, orient, depth)
        grid[shape, orient, depth] = v
        rows.append(dict(comparison=shape, orientation=orient, depth=depth, effect="drop",
                         lower_mm=low, upper_mm=high, **evaluate(v)))
    for shape, orient in itertools.product(PROTOCOLS, ORIENTATIONS):
        low, high = endpoints[orient]
        v = grid[shape, orient, "deep"] - grid[shape, orient, "shallow"]
        rows.append(dict(comparison=shape, orientation=orient, depth="Deep–shallow",
                         effect="depth_drop_difference", lower_mm=low, upper_mm=high, **evaluate(v)))
    for orient, depth in itertools.product(ORIENTATIONS, (*DEPTHS, "Mean")):
        low, high = endpoints[orient]
        for first, second in itertools.combinations(PROTOCOLS, 2):
            keys = DEPTHS if depth == "Mean" else (depth,)
            v = np.mean([grid[second, orient, d] - grid[first, orient, d] for d in keys], axis=0)
            rows.append(dict(comparison=f"{second}–{first}", orientation=orient, depth=depth,
                             effect="drop_difference", lower_mm=low, upper_mm=high, **evaluate(v)))
    return rows


def main():
    sample = cell_sample()
    coefficients, comparisons, stats = [], [], []
    for image in ("texture", "raw"):
        design_input = sample.assign(zncc=sample[image])
        y, x = dmatrices(FORMULA, design_input)
        if len(y) != len(sample) or np.linalg.matrix_rank(x) != x.shape[1]:
            raise ValueError("The nested model requires complete, full-rank cells")
        beta, draws, fit = reml(sample, np.asarray(y), np.asarray(x))
        coefficients.extend(dict(input=image, term=name, mean=point, lo=lo, hi=hi) for
                            name, point, (lo, hi) in zip(x.design_info.column_names, beta,
                                                        np.quantile(draws, [.025, .975], axis=0).T))
        comparisons.extend(dict(input=image, **row) for row in contrasts(beta, draws, x.design_info, sample))
        stats.append(dict(input=image, **fit, cells=len(sample), pair_depths=int(sample.pairs.sum()),
                          planar_reference=float(sample.planar.median()), tilt_reference=float(sample.tilt.median()),
                          formula=FORMULA, optimizer="nested random-intercept REML",
                          bootstrap="4000 subject resamples at fitted variance ratios"))
    pd.DataFrame(coefficients).to_csv(TABLES / "mixed_coefficients.csv", index=False)
    estimates = pd.DataFrame(comparisons)
    estimates.to_csv(TABLES / "mixed_contrasts.csv", index=False)
    coverage = []
    for row in estimates[["orientation", "lower_mm", "upper_mm"]].drop_duplicates().itertuples(index=False):
        for end in (row.lower_mm, row.upper_mm):
            near = sample[(sample.orientation == row.orientation) & ((sample.z*.1 - end).abs() <= .025)]
            for (shape, depth), group in near.groupby(["protocol", "depth"]):
                coverage.append(dict(orientation=row.orientation, protocol=shape, depth=depth,
                                     endpoint_mm=end, cells=len(group), subjects=group.subject.nunique()))
    pd.DataFrame(coverage).to_csv(TABLES / "mixed_endpoint_coverage.csv", index=False)
    (HERE / "mixed_fit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"Nested mixed effects fitted to {len(sample)} scan-depth-motion cells.")


if __name__ == "__main__":
    main()
