"""Audit component errors of existing FairBench estimates on the same scans."""
import json

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from compare import OUTPUT, ROOT, ROLES, TWO_FRAME, image_edges, measures, summarize, write_csv, write_json
from prepare import ARCHIVES, CALIB, load_rows
from run import load_scan, scorer_for, verify_archived_score

FORMAL = ROOT / "runs/fairbench_v1_formal/seed_0"
UPDATED = ROOT / "runs/fairbench_v1_dc2_dcl/seed_0"
METHODS = dict(
    longterm={role: ARCHIVES[role] for role in ROLES},
    two_frame_cnn={role: TWO_FRAME / role for role in ROLES},
    recon={role: FORMAL / "recon/recon" / role for role in ROLES},
    dcl_net={role: UPDATED / "dcl_net/dcl_net" / role for role in ROLES},
    dc2_net={role: UPDATED / "dc2_net/dc2_net" / role for role in ROLES},
)


def axial_errors(edge, truth):
    axes = ("x", "y", "z")
    translation = np.abs(edge[:, :3, 3] - truth[:, :3, 3]).mean(axis=0)
    rotation = edge[:, :3, :3] @ np.linalg.inv(truth[:, :3, :3])
    degrees = np.abs(Rotation.from_matrix(rotation).as_rotvec(degrees=True)).mean(axis=0)
    return {f"t{a}_mm": float(v) for a, v in zip(axes, translation)} | {
        f"omega_{a}_deg": float(v) for a, v in zip(axes, degrees)
    }


def main():
    torch.set_num_threads(2)
    descriptors, scores = {}, {}
    for method, paths in METHODS.items():
        descriptors[method], scores[method] = {}, {}
        for role, path in paths.items():
            meta = json.loads((path / "metrics.json").read_text())
            assert meta["method"] == method, meta["method"]
            descriptors[method][role] = dict(path=str(path.relative_to(ROOT)), checkpoint=meta["checkpoint"])
            rows = [json.loads(line) for line in (path / "per_scan.jsonl").read_text().splitlines()]
            scores[method][role] = {row["scan_id"]: row for row in rows}
    results = []
    for i, row in enumerate(load_rows(ROLES), start=1):
        scan = load_scan(row)
        truth = image_edges(scan["truth"])
        role = row["role"]
        scorer = scorer_for(row, scan)
        for method, paths in METHODS.items():
            with np.load(paths[role] / row["id"] / "prediction.npz") as file:
                np.testing.assert_array_equal(file["pixel_to_mm"], CALIB["pixel_to_mm"])
                np.testing.assert_array_equal(file["image_mm_to_tool"], CALIB["image_mm_to_tool"])
                pose = file["tool_global"]
            assert pose.shape == scan["truth"].shape
            metric = scorer.metrics(pose)
            verify_archived_score(row, metric, scores[method])
            edge = image_edges(pose)
            results.append(dict(role=role, scan=row["id"], subject=row["subject"], layout=method,
                                seed=0, **axial_errors(edge, truth), **measures(edge, truth), **metric))
        if i % 24 == 0:
            print(f"Audited {i}/192 scans", flush=True)
    comparisons = [(method, "longterm") for method in METHODS if method != "longterm"]
    write_csv(OUTPUT / "archive_per_scan.csv", results)
    write_json(OUTPUT / "archive.json", dict(archives=descriptors,
               **summarize(results, ("role", "layout"), comparisons)))


if __name__ == "__main__":
    main()
