"""Compare shared versus motion-specific access to existing observations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import compare
from compare import BASIS, ROOT, TWO_FRAME, image_edges, motion_features, sha256
from prepare import CALIB, DATA, load_rows
from run import load_scan
from baselines.recon.models import dof_to_matrix
from baselines.two_frame_cnn.models import TwoFrameCNN

OUTPUT = compare.OUTPUT / "routing"
CHECKPOINT = TWO_FRAME / "training/best.pt"
FRAME_CACHE = DATA / "preprocessed/two_frame_cnn_fairbench_120x160"
ARCHIVES = {
    "val": ROOT / "runs/cat_local_pair_formal_seed0/selection/two_frame_cnn",
    **{role: TWO_FRAME / role for role in compare.ROLES},
}
LAYOUTS = ("cue_joint", "cue_shared", "cue_routed", "cue_swapped")
COMPARISONS = (("cue_shared", "cue_joint"), ("cue_routed", "cue_shared"), ("cue_routed", "cue_swapped"))
TEXTURE_COUNT = 12
CNN_COUNT = 3
PLANE = (0, 1, 5)
CENTER = np.linalg.solve(CALIB["image_mm_to_tool"], BASIS)


class CueHead(nn.Module):
    def __init__(self, dim, layout):
        super().__init__()
        self.common = nn.Sequential(nn.Linear(dim - TEXTURE_COUNT - CNN_COUNT, 44), nn.GELU())
        self.split = layout != "cue_joint"
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(59, width), nn.GELU(), nn.Linear(width, components))
            for width, components in ([(22, 3), (22, 3)] if self.split else [(42, 6)])
        ])
        if self.split:
            masks = torch.ones(2, 59)
            if layout in ("cue_routed", "cue_swapped"):
                plane = int(layout == "cue_swapped")
                masks[plane, 44:44+TEXTURE_COUNT] = 0
                masks[1-plane, -CNN_COUNT:] = 0
            self.register_buffer("masks", masks, persistent=False)
            self.register_buffer("order", torch.tensor(np.argsort(compare.LAYOUTS["geometric"])), persistent=False)
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, value):
        cues = value[:, -TEXTURE_COUNT-CNN_COUNT:]
        common = torch.cat((self.common(value[:, :-TEXTURE_COUNT-CNN_COUNT]), cues), dim=-1)
        if not self.split:
            return self.heads[0](common)
        split = torch.cat([head(common * mask) for head, mask in zip(self.heads, self.masks)], dim=-1)
        return split[..., self.order]


@torch.inference_mode()
def cnn_edges(model, row, indices):
    frames = np.load(FRAME_CACHE / "frames" / f"{row['id']}.npy", mmap_mode="r")
    assert frames.shape == (row["num_frames"], 120, 160) and frames.dtype == np.uint8
    pairs = torch.from_numpy(frames[indices[:, None] + [0, 1]]).float().div_(255)
    motion = torch.cat([model(batch.contiguous(memory_format=torch.channels_last)) for batch in pairs.split(64)])
    raw = dof_to_matrix(torch.cat((motion[:, :3], torch.deg2rad(motion[:, 3:])), dim=-1)).numpy()
    return np.linalg.solve(CENTER, raw.astype(np.float64) @ CENTER)


def archived_edges(row):
    with np.load(ARCHIVES[row["role"]] / row["id"] / "prediction.npz") as file:
        np.testing.assert_array_equal(file["pixel_to_mm"], CALIB["pixel_to_mm"])
        np.testing.assert_array_equal(file["image_mm_to_tool"], CALIB["image_mm_to_tool"])
        return image_edges(file["tool_global"])


def cue_features(common, cnn):
    # The trunk sees Long-Term motion and position. Image cues go to the heads.
    return np.column_stack([common[:, :54], common[:, -2:], common[:, 54:-2],
                            motion_features(cnn)[:, PLANE]]).astype(np.float32)


def check_inputs():
    for role, archive in ARCHIVES.items():
        meta = json.loads((archive / "metrics.json").read_text())
        assert meta["method"] == "two_frame_cnn" and Path(meta["checkpoint"]).resolve() == CHECKPOINT.resolve(), role
    meta = json.loads((FRAME_CACHE / "metadata.json").read_text())
    assert meta["complete"] and [meta["height"], meta["width"], meta["dtype"]] == [120, 160, "uint8"]
    return dict(cnn_checkpoint_sha256=sha256(CHECKPOINT),
                frame_cache_metadata_sha256=sha256(FRAME_CACHE / "metadata.json"),
                archives={role: str(path.relative_to(ROOT)) for role, path in ARCHIVES.items()})


class CueData:
    def __init__(self, training=False):
        self.meta = check_inputs()
        if training:
            self.cnn = TwoFrameCNN(input_size=120, input_width=160).to(memory_format=torch.channels_last).eval()
            self.cnn.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["model"])
            row = load_rows(("val",))[0]
            indices = load_scan(row)["idx"][::8]
            live = cnn_edges(self.cnn, row, indices)
            archived = archived_edges(row)[indices]
            error = np.abs(live - archived)
            per_axis = dict(translation_mm=float(error[:, :3, 3].max()),
                            rotation_matrix_element=float(error[:, :3, :3].max()))
            np.testing.assert_allclose(live, archived, atol=.005, rtol=0)
            assert per_axis["rotation_matrix_element"] < 2e-4, per_axis
            self.meta["cpu_replay"] = dict(scan=row["id"], pairs=len(indices), **per_axis)
            print(f"2-Frame CNN replay: {self.meta['cpu_replay']}", flush=True)

    def __call__(self, row):
        scan, init, truth, common = compare.sample(row)
        indices = scan["idx"]
        if row["role"] == "train":
            cnn = cnn_edges(self.cnn, row, indices)
        else:
            cnn = archived_edges(row)[indices]
        return scan, init, truth, cue_features(common, cnn)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = CueData(training=args.stage == "fit")
    if args.stage == "fit":
        compare.fit(OUTPUT, LAYOUTS, CueHead, data, data.meta)
    else:
        selected = json.loads((OUTPUT / "selection.json").read_text())
        assert all(selected["provenance"][key] == value for key, value in data.meta.items())
        compare.evaluate(OUTPUT, LAYOUTS, CueHead, data, COMPARISONS, audit=False)
