# ECS 170 - Stage 5

Graph embedding and node classification on Cora, Citeseer, and Pubmed. The
single-file layout follows the delivered Stage 3 and Stage 4 code and preserves
the instructor template's dataset, method, evaluation, result, and setting roles.

The implementation trains a two-layer GCN and a three-layer depth comparison
with seeds 42, 43, and 44: 18 checkpoints in total. The depth comparison and
multiple seeds are additional experimental choices; Stage 5 requires a GCN on
each of the three supplied datasets.

The code and experimental artifacts are complete. The two-layer model's mean test
accuracies are 81.11% on Cora, 65.36% on Citeseer, and 76.56% on Pubmed; the deeper
model scores lower on each dataset in this experiment. Seventeen tests passed, and an
independent audit reproduced all 17,100 saved test predictions and 154,422 node
embeddings across the 18 checkpoints. See [verification.json](results/verification.json)
for the recorded source, data, and checkpoint hashes.

The follow-up functional review also exercises fresh training for both depths on
all three datasets, checkpoint evaluation, complete and subset plotting, resume,
overwrite protection, malformed data, and invalid command-line settings. A fresh
200-epoch Cora baseline run reproduced the delivered weights, learning history,
embeddings, predictions, and metrics exactly (excluding elapsed time). See
[functionality.json](results/functionality.json),
[reproduction.json](results/reproduction.json), and [test log](results/tests.txt).

## Run

With [uv](https://docs.astral.sh/uv/), no environment or install step is needed: the
pinned dependencies and Python 3.12 are declared at the top of `stage5.py` and uv
fetches them on first run. From this folder:

```bash
uv run stage5.py --plots-only
```

Without uv, use Python 3.12 and a virtual environment (`python -m pip install -r requirements.txt`),
then replace `uv run stage5.py` with `python stage5.py` in every command below.

Plotting works directly from the submission ZIP. Training and checkpoint
evaluation require the original data in the locations described in
[data/ReadMe.txt](data/ReadMe.txt):

```bash
uv run stage5.py --output-dir reproduced_results
uv run stage5.py --checkpoint results/cora/baseline/seed_42/model.pt
```

Defaults: CPU, four threads, a maximum of 200 epochs, patience 50, hidden width
16, dropout 0.5, Adam learning rate 0.01, and weight decay 0.0005 on all parameters.
Every run restores the minimum validation-loss checkpoint before testing.
See [run instructions](results/RUN_INSTRUCTIONS.md) for subsets and resume.

## Assignment mapping

The supplied project description, page 5, defines the Stage 5 requirements. The
dataset archive's `ReadMe.pdf`, pages 1-2, defines the required random partitions.
The supplied Python loader's index ranges are explicitly examples, so the code
uses the balanced random partitions from the data README.

| Requirement | Implementation and evidence |
|---|---|
| 5-1: inspect the three graph datasets | `Dataset_Loader.load()` reads node IDs, features, labels, and links; validates dimensions and endpoints; records file hashes and graph statistics. See each `results/<dataset>/dataset.json`. |
| 5-2: implement a GCN using the code template | `GraphConvolution` implements sparse graph propagation; `Method_GCN` produces hidden node embeddings and class logits. All five template roles are retained. |
| 5-3: train/test on Cora, plot convergence, report metrics | Six Cora checkpoints, per-seed results, mean/SD comparison, loss/accuracy curves, confusion matrix, and PCA embedding plot. |
| 5-4: repeat on Pubmed and Citeseer | The same experiment pipeline and artifacts are supplied for both datasets. |
| 5-5: report using the instructor template, maximum five pages | [REPORT_METRICS.md](results/REPORT_METRICS.md) provides measured results and explanations. The formatted course report remains separate, as in the earlier stages. |
| 5-6: optional GPU execution | `--device cuda` is available but was not tested; delivered results use CPU. This sparse implementation does not offer MPS execution. |

## Template mapping

The supplied `local_code/stage_5_code/` contains only `__init__.py`. Its Stage 1
examples supply the roles adapted into this implementation:

| Template role | Stage 5 counterpart |
|---|---|
| `base_class/dataset.py` and supplied node-classification loader | `dataset` -> `Dataset_Loader`: graph loading, deterministic labels, preprocessing, and balanced splits. |
| `base_class/method.py` and `Method_MLP.py` | `method` -> `Method_GCN`, with a handwritten `GraphConvolution` layer. |
| `base_class/evaluate.py` and `Evaluate_Accuracy.py` | `evaluate` -> `Evaluate_Metrics`: accuracy, macro/micro/weighted precision, recall, F1, and confusion matrices. |
| `base_class/result.py`, `Result_Saver.py`, `Result_Loader.py` | `result` -> `Result_Saver`, plus `load_model()`: weights, embeddings, indices, history, metrics, and predictions. |
| `base_class/setting.py` and `Setting_Train_Test_Split.py` | `setting` -> `Setting_Graph_Experiment`; `prepare()` wires the components and `load_run_save_evaluate()` executes them. |
| Stage 1 driver script | `main()` orchestrates training, saved-model evaluation, and plotting. |

The base classes are adapted, not byte-for-byte copies. Constructor metadata,
inheritance, and experiment wiring are preserved; unused print helpers are
omitted. The instructor's copyright/license comments are retained.

The supplied loader's invalid `code.base_class` import is avoided by consolidation.
Its nondeterministic set-based class mapping is replaced with sorted names. Graphs
are treated as undirected, as in that loader. Duplicate edges are collapsed, input
self-links are removed before adding exactly one self-loop per node, and features
are row-normalized. These preprocessing choices are recorded in every checkpoint.

## Experimental interpretation

This is **transductive** node classification: every node's features and graph
connections are available to message passing, including test nodes. Only training
labels enter the supervised loss. Validation labels select the epoch, and test
labels are evaluated afterward. Labels are also used to construct the required
class-balanced partitions. This is not an unseen-graph or inductive evaluation.

Every architecture and initialization seed shares the same split, generated with
seed 170. Reported standard deviations measure initialization/dropout variability
on that fixed split, not variability across different dataset partitions.

Embedding plots show held-out test nodes projected from the learned 16-dimensional
hidden representation. PCA is fitted to all node embeddings without using labels;
test labels only color the plot. These visualizations are descriptive and do not
replace held-out classification metrics.

## Package and report checklist

The ZIP contains `stage5.py`, pinned dependencies, these guides, dataset placement
instructions, measured report notes, 18 checkpoints, 15 figures, comparison tables,
dataset metadata, and a verification record. Checkpoints embed histories,
test predictions, all node embeddings, row-to-node-ID mappings, exact splits, and
source/data hashes. Raw data, caches, and duplicate per-run CSV/JSON files are
omitted from the ZIP and retained in the complete working folder.

Recommended code reading order: loader and partitioning, graph normalization,
`GraphConvolution`, `Method_GCN.forward/fit`, evaluation, result saving, experiment
wiring, then `main()` and plotting.

For the separate course report, use the instructor template and include team
details, task description, a GCN architecture diagram, dataset/split statistics,
training settings, metric definitions, measured results, convergence plots, and
the depth comparison. Use this [published source-code folder](https://github.com/daivikb/ECS170-Projects/tree/main/stage_5)
in report section 3.4. Keep the report within five pages. The formatted report
remains separate, and nothing has been submitted to Canvas by this task.
