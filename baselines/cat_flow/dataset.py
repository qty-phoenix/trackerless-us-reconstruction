"""FairBench window loader for the CAT-Flow adaptation."""

import json
from pathlib import Path

from baselines.nr_rec_fus.datasets.nr_rec_dataset import NRRecDataset


class CATFlowDataset(NRRecDataset):
    """Return deterministic contiguous pose-generation windows.

    ``sample_range == num_samples`` in both smoke and formal configurations,
    so the shared loader selects every frame in a contiguous window while
    retaining its subject-disjoint sampling and fixed validation behavior.
    """

    def __init__(self, root, split='train', preprocessed=None, num_samples=4,
                 sample_range=4, size=(120, 160), seed=0, val_windows=3,
                 frame_cache=None):
        cache_size = size
        if frame_cache is not None:
            metadata = json.loads((Path(frame_cache) / 'metadata.json').read_text())
            cache_size = int(metadata['height']), int(metadata['width'])
        super().__init__(root, split, preprocessed, num_samples, sample_range,
                         cache_size, seed, val_windows, frame_cache)
        self.output_size = tuple(size)
