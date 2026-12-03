# Stage 5 run instructions

Run with `uv run stage5.py ...` (dependencies and Python 3.12 are declared inside the script, so no environment is needed), or use Python 3.12 with `requirements.txt` and `python stage5.py ...`. Paths default to the directory
containing `stage5.py`, so invocation from a different working directory works.
CLI paths supplied explicitly are relative to your current working directory.

## Complete experiment

```bash
uv run stage5.py --output-dir reproduced_results
```

This trains both variants on all three graphs with seeds 42, 43, and 44. Graph
partitions use seed 170. Training uses full-graph updates, masked cross-entropy,
Adam, and validation checkpoint selection. There is no minibatch sampling.

## Subsets and shorter smoke checks

```bash
uv run stage5.py --datasets cora --variants baseline --seeds 42 --epochs 5 --patience 5 --output-dir smoke_results
```

A smoke check verifies execution; its accuracy is not a replacement for the full
results. For the documented full experiment, use the defaults. Do not mix runs
with different settings or partitions into one comparison.

## Resume and overwrite protection

```bash
uv run stage5.py --output-dir reproduced_results --resume
```

Resume skips completed runs only when the configuration, source hash (computed without the
uv script header; the delivered checkpoints' hash is accepted), dataset
metadata, file hashes, and split indices match. An interrupted run restarts from
its seed; optimizer state is not saved for mid-epoch continuation. Existing
checkpoints cannot be overwritten by a normal invocation. Use a different output
directory for new configurations or modified source.

## Data-free plots

```bash
uv run stage5.py --plots-only
uv run stage5.py --plots-only --datasets cora --variants baseline --seeds 42
```

This reads checkpoints and regenerates summary CSVs and figures. A subset command
replaces that dataset's summary figures/tables with the selected subset; run the
full default plotting command to restore the complete comparisons. Full histories
and embeddings remain inside the checkpoint files.

## Re-evaluate a saved model

```bash
uv run stage5.py --checkpoint results/pubmed/baseline/seed_42/model.pt
```

This needs the raw data. It restores the saved weights and split seed, verifies
data and partitions, and prints held-out test metrics. The checkpoint selects its
own dataset, architecture, and training seed; training CLI settings do not change it.
Load only checkpoints you trust: they are PyTorch serialized Python dictionaries.

## Artifacts

Each `results/<dataset>/<variant>/seed_<seed>/model.pt` contains configuration,
weights, data and source hashes, the exact node ID ordering and partitions,
training history, selected epoch, metrics, test predictions/labels, and all node
embeddings. Embedding row `i` corresponds to `node_ids[i]`. Embeddings are the final
hidden activations, computed in evaluation mode at the selected checkpoint.

The full working folder also contains `metrics.json`, `history.csv`, and
`predictions.csv` per run. These are redundant with checkpoint content and are
excluded from the compact submission ZIP.

The recorded environment is CPU with four threads. `--device cuda` is an untested
optional path and requires an appropriate CUDA-enabled PyTorch installation;
the pinned CPU-tested environment does not certify accelerator reproducibility.
MPS is not supported by this sparse implementation. The CPU run is sufficient for
the required experiments.
