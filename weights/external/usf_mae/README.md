# USF-MAE external weights

This directory contains the upstream 100-epoch USF-MAE checkpoint used only by
the CAT-Flow external-pretraining compatibility track.

- Source: <https://drive.google.com/file/d/1ZPu_7KhMEuaq-XdLhVp2EEgMgLJ4dKhr/view>
- File: `USF-MAE_full_pretrain_43dataset_100epochs.pt`
- Size: 447,746,224 bytes
- SHA256: `f815c629878c17136985af9f4fdc81c2cfa02a94e4d992c026699957f75ccb66`
- Upstream repository: <https://github.com/Yusufii9/USF-MAE>

Results produced with this checkpoint must be labelled
`external_pretraining=true` and kept separate from the train-subject-only
FairBench table.
