# Stage 5 explanations and measured results

These notes support the separate course report; they are not the formatted five-page report. All results below come from the completed experiments. The required experiment is a GCN on each of Cora, Citeseer, and Pubmed. The additional three-layer comparison helps examine depth.

## 5-1: Data inspection and required partitions

Each supplied graph has a whitespace-delimited `node` file and `link` file. A node row holds its ID, numeric features, and a class label. A link row holds two node IDs. IDs are mapped to the row ordering, rather than assumed to be contiguous or used as features. Cora uses noncontiguous numeric IDs; the supplied Citeseer and Pubmed files use numeric IDs as well. Cora and Citeseer have binary feature vectors; Pubmed has nonnegative floating-point features. The loader validates every link endpoint and retains the original node ID mapping.

| Dataset | Nodes | Features | Classes | Raw link rows | Unique undirected edges, excluding self-links | Isolated nodes |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 2,708 | 1,433 | 7 | 5,429 | 5,278 | 0 |
| Citeseer | 3,312 | 3,703 | 6 | 4,715 | 4,536 | 48 |
| Pubmed | 19,717 | 500 | 3 | 44,324 | 44,324 | 0 |

The raw directed links are symmetrized as in the instructor loader. Repeated and reverse edges become one binary connection. Input self-links are removed before adding exactly one self-loop to every node. This keeps isolated nodes numerically valid and avoids double weighting existing self-links.

| Dataset | Raw self-link rows | Nodes with zero feature sum | Training | Validation | Test | Remaining unlabeled |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 0 | 0 | 140 | 300 | 1050 | 1218 |
| Citeseer | 124 | 0 | 120 | 300 | 1200 | 1692 |
| Pubmed | 0 | 0 | 60 | 300 | 600 | 18757 |

Training uses exactly 20 nodes per class. The test set has 150 nodes per Cora class and 200 per Citeseer/Pubmed class, as required by the data README. These replace the contiguous example indices in the supplied loader. For each class in sorted order, NumPy `default_rng(170)` shuffles its node indices; training and test sets are taken without replacement. Another random permutation of the combined remainder supplies 300 validation nodes. All four partitions are disjoint and exhaustive.

Validation sampling is an implementation choice and is not class-balanced. This can make validation loss emphasize more common remaining classes, while the required test set weights classes equally. The split is fixed across all models and training seeds. The following counts make that distinction explicit.

| Dataset | Sorted class names | Full-data class counts | Validation class counts |
|---|---|---|---|
| Cora | Case_Based, Genetic_Algorithms, Neural_Networks, Probabilistic_Methods, Reinforcement_Learning, Rule_Learning, Theory | 298, 418, 818, 426, 217, 180, 351 | 21, 49, 135, 56, 9, 1, 29 |
| Citeseer | AI, Agents, DB, HCI, IR, ML | 249, 596, 701, 508, 668, 590 | 6, 57, 71, 38, 61, 67 |
| Pubmed | 0, 1, 2 | 4103, 7739, 7875 | 56, 116, 128 |

## 5-2: GCN implementation and experimental settings

The single-file code keeps the starter-template roles: `Dataset_Loader(dataset)`, `Method_GCN(method, nn.Module)`, `Evaluate_Metrics(evaluate)`, `Result_Saver(result)`, and `Setting_Graph_Experiment(setting)`. `prepare()` connects the components; the experiment loads data, fits the method, evaluates it, and saves all artifacts.

Each node feature vector is divided by its own feature sum; an all-zero vector remains zero. Let A be the binary undirected adjacency, A_tilde = A + I, and D be its degree matrix. The normalized adjacency is S = D^(-1/2) A_tilde D^(-1/2). Each custom `GraphConvolution` computes S(HW) + b using sparse matrix multiplication. Hidden layers apply ReLU; the final layer returns class logits. Cross-entropy includes softmax internally, so no softmax is applied before the loss.

Baseline architecture: row-normalized features -> dropout(0.5) -> graph convolution to 16 units -> ReLU -> dropout(0.5) -> graph convolution to C class logits.

Depth comparison: the same architecture with one additional 16-to-16 graph convolution, ReLU, and dropout before the output layer. The final hidden representation is the 16-dimensional node embedding saved in each checkpoint.

All runs use full-graph updates, cross-entropy on training nodes only, Adam learning rate 0.01, and weight decay 0.0005 on all parameters. Weights use Xavier-uniform initialization; biases start at zero. Training seeds 42, 43, and 44 control initialization and dropout. CPU execution uses four threads and deterministic PyTorch algorithms. There are at most 200 epochs; training stops after 50 epochs without a lower validation loss. The minimum validation-loss state is restored before the test set is evaluated. No hyperparameter search or test-score-based retraining was performed.

This is transductive learning: the complete graph and all node feature vectors participate in message passing. Test and other unlabeled labels do not enter the optimizer, and test labels do not select epochs. Labels are used when constructing the required balanced splits. This protocol does not estimate generalization to a separate, unseen graph.

| Dataset | Variant | Parameters | Selected epochs (42 / 43 / 44) | Epochs run (42 / 43 / 44) |
|---|---|---:|---|---|
| Cora | baseline | 23,063 | 190 / 194 / 180 | 200 / 200 / 200 |
| Cora | deep | 23,335 | 82 / 192 / 166 | 132 / 200 / 200 |
| Citeseer | baseline | 59,366 | 200 / 195 / 200 | 200 / 200 / 200 |
| Citeseer | deep | 59,638 | 110 / 124 / 134 | 160 / 174 / 184 |
| Pubmed | baseline | 8,067 | 182 / 173 / 190 | 200 / 200 / 200 |
| Pubmed | deep | 8,339 | 68 / 47 / 50 | 118 / 97 / 100 |

## 5-3 and 5-4: Held-out results

Values are percentages: mean +/- sample standard deviation over three training seeds. The deviations are percentage points and capture initialization/dropout variability on one fixed split, not variation across dataset partitions.

| Dataset | Variant | Test accuracy (%) | Macro precision (%) | Macro recall (%) | Macro F1 (%) |
|---|---|---:|---:|---:|---:|
| Cora | baseline | 81.11 +/- 0.62 | 82.53 +/- 0.46 | 81.11 +/- 0.62 | 81.30 +/- 0.58 |
| Cora | deep | 78.22 +/- 2.09 | 79.74 +/- 2.42 | 78.22 +/- 2.09 | 78.42 +/- 2.16 |
| Citeseer | baseline | 65.36 +/- 1.06 | 65.54 +/- 1.20 | 65.36 +/- 1.06 | 65.05 +/- 1.25 |
| Citeseer | deep | 60.42 +/- 1.76 | 60.85 +/- 1.22 | 60.42 +/- 1.76 | 59.76 +/- 1.24 |
| Pubmed | baseline | 76.56 +/- 0.42 | 76.92 +/- 0.40 | 76.56 +/- 0.42 | 76.23 +/- 0.49 |
| Pubmed | deep | 75.44 +/- 1.58 | 75.65 +/- 1.53 | 75.44 +/- 1.58 | 75.24 +/- 1.56 |

Accuracy is the fraction of correct test predictions. Precision for a class is TP/(TP+FP), recall is TP/(TP+FN), and F1 is their harmonic mean. Macro averages give each class equal weight; weighted averages use support; micro averages pool decisions. Undefined precision or recall is assigned zero. Class-balanced test sets make macro recall equal accuracy here. Full metrics and confusion matrices are stored per checkpoint.

## Depth comparison and convergence

Cora: the three-layer model changes mean test accuracy by -2.89 percentage points (81.11% -> 78.22%).

Citeseer: the three-layer model changes mean test accuracy by -4.94 percentage points (65.36% -> 60.42%).

Pubmed: the three-layer model changes mean test accuracy by -1.11 percentage points (76.56% -> 75.44%).

This is a controlled depth comparison with matched feature preprocessing, splits, hidden width, optimizer, dropout probability, and epoch budget. The deeper model has an extra 272 parameters and an additional dropout application, so it is not an equal-parameter comparison. Differences are observations for these runs, not proof of statistical significance or a universal benefit from depth. Oversmoothing is a possible issue in deeper GCNs, but these experiments do not directly measure it.

The loss and accuracy figures show each seed separately. Training and validation curves are measured in evaluation mode after each epoch, with dropout disabled, making them directly comparable. The separate `optimization_loss` history field records the dropout-active objective before that epoch's update. Dots mark the selected epoch. Curves can continue after the selected checkpoint because early stopping waits 50 epochs. Continuing training is not evidence that the final epoch is the best one.

| Dataset | Variant | Mean selected training loss | Mean selected validation loss |
|---|---|---:|---:|
| Cora | baseline | 0.2925 | 0.8694 |
| Cora | deep | 0.1847 | 0.7538 |
| Citeseer | baseline | 0.3751 | 1.1726 |
| Citeseer | deep | 0.2107 | 1.2298 |
| Pubmed | baseline | 0.1387 | 0.6281 |
| Pubmed | deep | 0.2248 | 0.6681 |

Lower training loss than validation loss is consistent with a generalization gap. Validation checkpoint selection limits the effect of later overfitting; it does not eliminate uncertainty from the small labeled training sets, the single split, or the fixed epoch budget. Some runs can reach the maximum budget before patience expires. These results should not be presented as fully optimized benchmark scores.

## Node embeddings and figures

Each checkpoint stores a 16-dimensional embedding for every node. Row i corresponds to `node_ids[i]`. PCA is fitted to the complete embedding matrix without labels, then only held-out test nodes are shown and colored by true class. The representative is always baseline seed 42, chosen before inspecting test performance. PCA shows only two directions and may hide useful structure in other dimensions; visual overlap does not directly determine full-dimensional classification accuracy.

| Figure within each dataset's `figures/` folder | Purpose |
|---|---|
| `loss_vs_epoch.png` | Training and validation cross-entropy for both depths and all seeds. |
| `accuracy_vs_epoch.png` | Training and validation accuracy for both depths and all seeds. |
| `accuracy_comparison.png` | Mean test accuracy with sample-SD error bars. |
| `confusion_matrix.png` | Raw test confusion counts for baseline seed 42. |
| `node_embeddings.png` | Two-dimensional PCA projection of test-node embeddings. |

## Verification and formal report

The independent audit checks the raw files against the original ZIP, reconstructs preprocessing and random splits, reloads all 18 models, and recomputes 17,100 test predictions and 154,422 node embeddings. A separate NumPy/SciPy forward pass checks the sparse PyTorch layer computation. Seventeen focused tests cover normalization, gradients, split balance and separation, label isolation, checkpoint selection/reloading, metrics, and incompatible resume requests, plus malformed data, zero-feature nodes, permutation equivariance, unlabeled-label isolation, and early stopping. Fresh command-line training covers both depths on all three datasets. A separate 200-epoch Cora baseline run reproduces the delivered weights, history, embeddings, predictions, and metrics exactly (excluding elapsed time). See `verification.json` for source/model hashes, `functionality.json` for interface checks, `reproduction.json` for the full rerun, and `tests.txt` for the test log.

Use these results in the instructor's report template, within five pages. Add the team details, model diagram, and the [published source-code folder](https://github.com/daivikb/ECS170-Projects/tree/main/stage_5) in section 3.4. The formatted report remains a separate deliverable and has not been submitted by this task.
