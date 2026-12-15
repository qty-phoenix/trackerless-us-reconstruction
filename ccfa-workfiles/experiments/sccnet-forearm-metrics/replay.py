"""Replay sampled FairBench scans in a specified source tree on the original GPU backend."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys

import h5py
import numpy as np
import torch


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@lru_cache(maxsize=None)
def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_checkpoint(checkpoint):
    run = checkpoint.parents[2]
    hashes = run / "artifacts_sha256.json"
    digest = sha256(checkpoint)
    if hashes.is_file():
        expected = json.loads(hashes.read_text())[checkpoint.relative_to(run).as_posix()]
        if digest != expected:
            raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
    return digest, hashes.is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", help="Manifest indices. Default is 27 times the seed.")
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    from inference import Predictor
    from geometry import ScanPrediction, score_scan

    root = Path("data/tus-rec2024")
    torch.set_num_threads(4)
    results = []
    for folder in args.archives:
        meta = json.loads((folder / "metrics.json").read_text())
        seed = meta["checkpoint_config"]["seed"]
        checkpoint = Path(meta["checkpoint"])
        digest, verified = verify_checkpoint(checkpoint)
        predictor = Predictor(checkpoint, "cuda", meta["method"])
        manifest = read_jsonl(Path(meta["manifest"]))
        scores = read_jsonl(folder / "per_scan.jsonl")
        for index in args.indices if args.indices is not None else [27 * seed]:
            scan, original = manifest[index], scores[index]
            scan_id = scan["id"]
            if scan_id != original["scan_id"]:
                raise ValueError(f"Archive order differs from manifest: {folder}")
            with h5py.File(root / scan["frames_path"], "r") as data:
                replay = predictor.predict_scan(data["frames"], root / "calib_matrix.csv")
            with np.load(folder / scan_id / "prediction.npz") as saved:
                difference = replay.tool_global.numpy() - saved["tool_global"]
                np.testing.assert_array_equal(replay.pixel_to_mm.numpy(), saved["pixel_to_mm"])
                np.testing.assert_array_equal(replay.image_mm_to_tool.numpy(), saved["image_mm_to_tool"])
            scoring = ScanPrediction(replay.tool_global.cuda(), replay.pixel_to_mm.cuda(),
                                     replay.image_mm_to_tool.cuda())
            with np.load(folder / scan_id / "reference.npz") as reference:
                metrics = score_scan(scoring, reference["tool_to_world"], reference["landmarks"],
                                     chunk_size=meta["chunk_size"])
            result = {
                "method": meta["method"], "seed": seed, "split": meta["split"], "scan_id": scan_id,
                "archive": str(folder), "manifest_index": index, "checkpoint_sha256": digest,
                "checkpoint_sha256_verified_against_original_archive": verified,
                "max_translation_diff_mm": float(np.linalg.norm(difference[:, :3, 3], axis=1).max()),
                "max_rotation_element_diff": float(np.abs(difference[:, :3, :3]).max()),
                "fairbench_abs_diff_mm": {key: abs(value - original[key]) for key, value in metrics.items()},
            }
            print(json.dumps(result), flush=True)
            results.append(result)
    provenance = {"source": str(source), "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                  "source_sha256": {name: sha256(source / name) for name in ("inference.py", "geometry.py")}}
    args.output.write_text(json.dumps(provenance | {"replays": results}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
