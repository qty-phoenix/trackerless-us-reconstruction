"""Join original speckle measurements to official protocol labels and full tracked poses."""
import itertools
import json
from pathlib import Path
import re
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "speckle-decorrelation"
sys.path.insert(0, str(PREVIOUS))
from measure import BASIS, DATA, SPLITS
from summarize import depth_mean

PROTOCOLS = ("L", "C", "S")
ORIENTATIONS = ("Par", "Per")
CHANNELS = ("texture_before", "texture_after", "texture_cubic_after", "raw_before", "raw_after")
DEPTHS = ("shallow", "middle", "deep")
SCAN_NAME = re.compile(r"(LH|RH)_(Par|Per)_(L|C|S)_(DtP|PtD)\Z")
TILT_BINS = np.array([0, .1, .2, np.inf])


def load_archive():
    with np.load(PREVIOUS / "measurements.npz") as file:
        data = {key: file[key] for key in file.files}
    if tuple(data["channels"]) != CHANNELS or data["zncc"].shape[1:] != (5, 30):
        raise ValueError("The figures and metrics use the original five channels and 30 patches")
    return data


def angle(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1)))


def path_attributes(points):
    smooth = gaussian_filter1d(points, 3, axis=0, mode="nearest")
    step = np.linalg.norm(np.diff(smooth, axis=0), axis=1)
    s = np.r_[0, np.cumsum(step)]
    total = s[-1]
    raw_total = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    endpoint = np.linalg.norm(points[-1] - points[0])
    # Fixed arclength spacing makes curvature comparable across acquisition speeds.
    if total > 6:
        arclength = np.arange(0, total, 2)
        trace = np.column_stack([np.interp(arclength, s, v) for v in smooth.T])
        actions = np.diff(trace, axis=0)
        turn = angle(actions[:-1], actions[1:])
        direction = np.linalg.svd(trace - trace.mean(0), full_matrices=False)[2][0]
        increments = actions @ direction
        # Remove near-transverse motion and count sustained changes in axial direction.
        signs = np.sign(increments[np.abs(increments) >= .5])
        _, lengths = np.unique(np.cumsum(np.r_[True, signs[1:] != signs[:-1]]),
                               return_counts=True) if len(signs) else ([], [])
        starts = np.cumsum(np.r_[0, lengths])[:-1].astype(int)
        sustained = signs[starts[np.asarray(lengths) >= 3]]
        reversals = int((sustained[1:] != sustained[:-1]).sum())
        turn_total = float(turn.sum())
        mean_curvature = np.deg2rad(turn_total) / (2 * len(turn)) if len(turn) else np.nan
    else:
        turn_total, mean_curvature, reversals = np.nan, np.nan, np.nan
    features = dict(length_mm=raw_total, smooth_length_mm=total, endpoint_mm=endpoint,
                    straightness=endpoint / raw_total if raw_total else np.nan,
                    cumulative_turn_deg=turn_total, curvature_rad_mm=mean_curvature,
                    sustained_axial_reversals=reversals)
    return smooth, features


def local_turn(smooth, index):
    # Compare the trajectory over four frames on either side of the sampled edge.
    left = index >= 4
    right = index + 5 < len(smooth)
    before = smooth[index] - smooth[np.maximum(index - 4, 0)]
    after = smooth[np.minimum(index + 5, len(smooth) - 1)] - smooth[index + 1]
    enough_motion = (np.linalg.norm(before, axis=1) >= .20) & (np.linalg.norm(after, axis=1) >= .20)
    return np.where(left & right & enough_motion, angle(before, after), np.nan)


def build():
    data = load_archive()
    manifest = DATA / "preprocessed/fairbench_v1"
    manifests = [dict(json.loads(line), role=role) for role in SPLITS
                 for line in (manifest / f"{role}.jsonl").read_text().splitlines()]
    expected_scan_ids = [m["id"] for m in manifests]
    np.testing.assert_array_equal(data["scan_id"], expected_scan_ids)
    np.testing.assert_array_equal(data["subject"], [m["subject"] for m in manifests])
    np.testing.assert_array_equal(data["role"], [m["role"] for m in manifests])
    np.testing.assert_array_equal(data["available_pairs"], [m["num_frames"] - 1 for m in manifests])
    with h5py.File(DATA / "val/dataset_keys.h5") as file:
        expected = {f"sub{m['subject']}__{m['scan']}" for m in manifests if m["role"] == "external_val"}
        assert expected == set(file.keys())

    depth_zncc = depth_mean(data["zncc"], minimum=4)
    overall_zncc = depth_zncc.mean(axis=2)   # NaN unless each of the three bands is supported
    data_patches = np.isfinite(data["zncc"][:, 1])
    scans, pairs, tracks, trajectory_offsets = [], [], [], [0]
    for k, row in enumerate(manifests):
        match = SCAN_NAME.fullmatch(row["scan"])
        if match is None:
            raise ValueError(f"No documented official protocol for {row['id']}")
        arm, orientation, protocol, travel = match.groups()
        a, b = data["scan_offsets"][k:k + 2]
        index = data["index"][a:b]
        with h5py.File(DATA / row["tforms_path"], "r") as file:
            poses = file["tforms"][:].astype(np.float64) @ BASIS
        assert len(poses) == row["num_frames"]
        motion = np.linalg.solve(poses[1:], poses[:-1])
        assert np.allclose(motion[index, :3, 3], data["motion_mm"][a:b], atol=1e-9, rtol=0)
        angles = Rotation.from_matrix(motion[:, :3, :3]).as_rotvec(degrees=True)
        tilt = np.degrees(np.arctan2(np.linalg.norm(motion[:, 2, :2], axis=1), motion[:, 2, 2]))
        assert np.allclose(tilt[index], data["tilt_deg"][a:b], atol=1e-9, rtol=0)
        xyz = motion[:, :3, 3]
        xy = np.linalg.norm(xyz[:, :2], axis=1)
        full_step = np.linalg.norm(xyz, axis=1)
        smooth, geometry = path_attributes(poses[:, :3, 3])
        local_points = (poses[:, :3, 3] - poses[0, :3, 3]) @ poses[0, :3, :3]
        tracks.append(local_points)
        trajectory_offsets.append(trajectory_offsets[-1] + len(local_points))
        meta = dict(scan_num=k, scan_id=row["id"], subject=row["subject"], role=row["role"],
                    arm=arm, orientation=orientation, protocol=protocol, travel=travel)
        scans.append(dict(**meta, frames=len(poses), available_pairs=len(motion), sampled_pairs=b - a,
                          valid_pairs=int(np.isfinite(overall_zncc[a:b, 1]).sum()),
                          valid_patch_pairs=int(data_patches[a:b].sum()), **geometry,
                          median_step_mm=np.median(full_step), median_tilt_deg=np.median(tilt),
                          median_rotation_deg=np.median(np.linalg.norm(angles, axis=1)),
                          normal_motion_share=np.abs(xyz[:, 2]).sum() /
                          (xy + np.abs(xyz[:, 2])).sum()))
        pair = pd.DataFrame(dict(**meta, frame_i=index, frame_j=index + 1,
                                 tx=xyz[index, 0], ty=xyz[index, 1], tz=xyz[index, 2],
                                 rx=angles[index, 0], ry=angles[index, 1], rz=angles[index, 2],
                                 normal=np.abs(xyz[index, 2]), planar=xy[index], step=full_step[index],
                                 tilt=tilt[index], total_rotation=np.linalg.norm(angles[index], axis=1),
                                 normal_fraction=np.divide(np.abs(xyz[index, 2]),
                                     (xy + np.abs(xyz[:, 2]))[index],
                                     out=np.zeros(len(index)), where=full_step[index] > 1e-8),
                                 turn=local_turn(smooth, index), valid_patches=data_patches[a:b].sum(1)))
        for j, channel in enumerate(CHANNELS):
            pair[channel] = overall_zncc[a:b, j]
            for w, depth in enumerate(DEPTHS):
                pair[f"{channel}_{depth}"] = depth_zncc[a:b, j, w]
        pairs.append(pair)

    scan_table = pd.DataFrame(scans)
    expected = set(itertools.product(("LH", "RH"), ORIENTATIONS, PROTOCOLS, ("DtP", "PtD")))
    for subject, group in scan_table.groupby("subject"):
        actual = set(group[["arm", "orientation", "protocol", "travel"]].itertuples(index=False, name=None))
        if len(group) != 24 or actual != expected:
            raise ValueError(f"Unexpected protocol combination for {subject}")
    pair_table = pd.concat(pairs, ignore_index=True)
    assert len(pair_table) == data["scan_offsets"][-1]
    assert pair_table["texture_after"].notna().sum() == scan_table["valid_pairs"].sum()
    scan_table.to_csv(HERE / "scans.csv", index=False)
    pair_table.to_csv(HERE / "pairs.csv.gz", index=False, compression="gzip", float_format="%.8g")
    np.savez_compressed(HERE / "trajectories.npz", xyz=np.concatenate(tracks),
                        offsets=trajectory_offsets, scan_ids=expected_scan_ids)
    print(f"{len(scan_table)} scans; {len(pair_table)} pairs; {scan_table['valid_pairs'].sum()} valid")


if __name__ == "__main__":
    build()
