"""Apply calibrated in-plane perturbations to the same existing pairs."""
import argparse
import itertools

import cv2
import h5py
import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.spatial.transform import Rotation
import torch

from compare import (BASIS, OUTPUT, TWO_FRAME, apply, observations, predict_delta, restore, summarize,
                     write_csv, write_json)
import prepare
from prepare import DATA, GRID_INDEX, image_edges, load_rows, texture, texture_pair
from measure import CENTER, SPACING
from run import load_scan
from baselines.two_frame_cnn.models import TwoFrameCNN
from baselines.recon.models import dof_to_matrix
from inference import _window_starts, read_window
from models_longterm import euler_xyz_to_matrix, pair_samples
import routing

LEVELS = {"shift_mm": (0., .1, .2, .5, 1., 2.), "yaw_deg": (0., .1, .25, .5, 1.)}
IDENTITY = np.eye(4)
CACHE_TO_CENTER = np.linalg.solve(prepare.CALIB["image_mm_to_tool"], BASIS)
PIXEL_TO_CENTER = np.diag([*SPACING, 1.])
PIXEL_TO_CENTER[:2, 2] = -CENTER * SPACING


def chosen_scans():
    seen = set()
    for row in load_rows(("internal_test",)):
        arm, orientation, protocol, travel = row["scan"].split("_")
        n = int(row["subject"])
        # Rotate arm/direction deterministically across subjects and protocols.
        want_arm = ("LH", "RH")[(n + (orientation == "Per")) % 2]
        want_travel = ("DtP", "PtD")[(n + ("L","C","S").index(protocol)) % 2]
        if arm == want_arm and travel == want_travel:
            key = (row["subject"], orientation, protocol)
            assert key not in seen
            seen.add(key)
            yield row
    assert len(seen) == 30


def transform(kind, level, pattern):
    h = IDENTITY.copy()
    if kind == "shift_mm":
        h[pattern % 2, 3] = level * (-1 if pattern % 4 >= 2 else 1)
    else:
        h[:3, :3] = Rotation.from_euler("z", level * (-1 if pattern % 2 else 1), degrees=True).as_matrix()
    return h


def warp_image(frame, transform):
    planar = transform[np.ix_([0,1,3], [0,1,3])]
    pixels = np.linalg.solve(PIXEL_TO_CENTER, planar @ PIXEL_TO_CENTER)
    return cv2.warpAffine(frame, pixels[:2], (frame.shape[1], frame.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


@torch.no_grad()
def run_frozen(windows, cnn):
    batch = [read_window(frames, 0, 10, (120, 160), "cpu") for frames in windows]
    images = torch.stack(batch)
    predictions = prepare.MODEL(images.contiguous(memory_format=torch.channels_last))
    e = euler_xyz_to_matrix(predictions)[:, pair_samples()[:, 0] == 0].numpy().astype(np.float64)
    relative = np.concatenate([np.broadcast_to(IDENTITY, (len(windows), 1, 4, 4)), e], axis=1)
    window_edges = np.stack([image_edges(t) for t in relative])
    two = images[:, 4:6].mul(255).round().div(255)
    motion = cnn(two.contiguous(memory_format=torch.channels_last))
    dof = torch.cat([motion[:, :3], torch.deg2rad(motion[:, 3:])], dim=-1)
    raw = dof_to_matrix(dof).numpy().astype(np.float64)
    return window_edges, np.linalg.solve(CACHE_TO_CENTER, raw @ CACHE_TO_CENTER)


def measurement(pred, clean, truth, h):
    observed = pred @ np.linalg.inv(clean)
    return dict(tz_change_mm=float(abs(pred[2,3] - clean[2,3])),
                tz_error_mm=float(abs(pred[2,3] - truth[2,3])),
                plane_error_mm=float(np.linalg.norm(pred[:2,3] - truth[:2,3])),
                shift_response_error_mm=float(np.linalg.norm(observed[:2,3] - h[:2,3])),
                yaw_response_error_deg=float(abs(Rotation.from_matrix(
                    observed[:3,:3] @ h[:3,:3].T).as_rotvec(degrees=True)[2])))


def main(with_routing):
    prepare.initializer(True, 2)
    meta, models = restore()
    if with_routing:
        routed_meta, routed_models = restore(routing.OUTPUT, routing.LAYOUTS, routing.CueHead)
        assert routed_meta["provenance"]["cnn_checkpoint_sha256"] == routing.sha256(routing.CHECKPOINT)
    cnn = TwoFrameCNN(input_size=120, input_width=160).to(memory_format=torch.channels_last).eval()
    checkpoint = TWO_FRAME / "training/best.pt"
    cnn.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    output, checked_edges = [], 0
    replay = dict(translation_mm=0., rotation_matrix_element=0.)
    for j, row in enumerate(chosen_scans()):
        scan = load_scan(row)
        init, truth = image_edges(scan["initial"]), image_edges(scan["truth"])
        manifest = _window_starts(len(scan["initial"]), 10, 9)
        starts = [i for i in manifest if i % 9 == 0]
        choose = np.linspace(0, len(starts)-1, num=6, dtype=int)
        starts = list(dict.fromkeys(starts[i] for i in choose))
        cases = list(itertools.chain.from_iterable(
            ((kind, level) for level in levels) for kind, levels in LEVELS.items()))
        with h5py.File(DATA / row["frames_path"], "r") as f:
            source = f["frames"]
            n = len(source)
            field = np.logical_or.reduce([source[k] > 0 for k in (0, n//2, n-1)])
            windows = [source[start:start+10] for start in starts]
        field = cv2.erode(binary_fill_holes(field).astype(np.uint8)*255, np.ones((15,15), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
        changed, hs = [], []
        for window, start in zip(windows, starts):
            for kind, level in cases:
                h = transform(kind, level, j + start//9)
                current = window.copy()
                current[4] = warp_image(window[4], h)
                if level == 0.:
                    np.testing.assert_array_equal(current[4], window[4])
                changed.append(current)
                hs.append(h)
        lt, two = run_frozen(changed, cnn)
        for s, start in enumerate(starts):
            edge_idx = start + 4
            baseline, estimates = {}, []
            # Evaluate texture on the support shared by every warp of this pair.
            common = field.copy()
            for k in range(s * len(cases), (s + 1) * len(cases)):
                common[warp_image(field, hs[k]) != 255] = 0
            native = (common[GRID_INDEX] == 255).all(axis=1)
            for c, (kind, level) in enumerate(cases):
                k = s*len(cases) + c
                h = hs[k]
                pred = init.copy()
                pred[start:start+9] = lt[k]
                actual_truth = h @ truth[edge_idx]
                np.testing.assert_allclose(actual_truth[2], truth[edge_idx, 2], rtol=0, atol=1.e-12)
                patch = texture_pair(texture(changed[k][4].astype(np.float32)),
                                     texture(changed[k][5].astype(np.float32)),
                                     np.linalg.inv(pred[edge_idx]), common, native)
                features = observations(pred, np.array([edge_idx]), patch[None])
                poses = {("longterm", None): pred[edge_idx], ("two_frame_cnn", None): two[k]}
                for (name, seed), model in models.items():
                    poses[name, seed] = apply(pred[edge_idx:edge_idx+1], predict_delta(model, features, meta))[0]
                if with_routing:
                    routed_data = routing.cue_features(features, two[k:k+1])
                    for (name, seed), model in routed_models.items():
                        poses[name, seed] = apply(pred[edge_idx:edge_idx+1],
                                                  predict_delta(model, routed_data, routed_meta))[0]
                if level == 0.:
                    delta = np.abs(pred[edge_idx] - init[edge_idx])
                    replay["translation_mm"] = max(replay["translation_mm"], float(delta[:3, 3].max()))
                    replay["rotation_matrix_element"] = max(
                        replay["rotation_matrix_element"], float(delta[:3, :3].max()))
                    baseline[kind] = poses
                for (name, seed), pose in poses.items():
                    estimates.append(dict(kind=kind, strength=level, layout=name, seed=seed,
                                          subject=row["subject"], scan=row["id"], edge=edge_idx,
                                          **measurement(pose, baseline[kind][name, seed], actual_truth, h)))
            output.extend(estimates)
            checked_edges += 1
        if (j+1) % 6 == 0:
            print(f"Perturbation scored {j+1}/30 scans", flush=True)
    write_csv(OUTPUT / "perturbation_per_edge.csv", output)
    # Reduce repeated edges within a scan before the subject-level pairing.
    groups = {}
    keys = ("kind", "strength", "layout", "seed", "subject", "scan")
    for r in output:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    rows = [dict(zip(keys, group)) | {
        metric: float(np.mean([r[metric] for r in repeated]))
        for metric in repeated[0] if metric not in {*keys, "edge"}
    } for group, repeated in groups.items()]
    comparisons = [("geometric", "joint"), ("geometric", "mixed")]
    if with_routing:
        comparisons.extend(routing.COMPARISONS)
    # Independent CPU batches and archived GPU predictions have small numerical differences.
    assert replay["translation_mm"] < .005 and replay["rotation_matrix_element"] < 1.e-4, replay
    write_json(OUTPUT / "perturbation.json", dict(edges=checked_edges, longterm_archive_replay_max=replay,
               **summarize(rows, ("kind", "strength", "layout"), comparisons)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing", action="store_true", help="also evaluate the cue-routing heads")
    main(parser.parse_args().routing)
