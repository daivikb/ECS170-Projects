Use the instructor's original stage_5_data.zip. Extract its contents so that
this directory contains:

    cora/node       cora/link
    citeseer/node   citeseer/link
    pubmed/node     pubmed/link

No files should be renamed. These are whitespace-separated text files without
headers. Each node row is: node_id, feature values, class label. Link rows are
pairs of node IDs. IDs are mapped to contiguous row indices, never treated as
features. Labels are mapped using sorted class names.

The complete working folder includes the six original files. The compact ZIP
omits raw datasets. Training and checkpoint re-evaluation require these files;
--plots-only reads the saved checkpoints and works without raw data.

Required random partitions from the instructor's data README:
  Cora:     20 training and 150 test nodes per class (7 classes).
  Citeseer: 20 training and 200 test nodes per class (6 classes).
  Pubmed:   20 training and 200 test nodes per class (3 classes).

The implementation additionally samples 300 validation nodes uniformly from
each graph's remaining nodes. All four sets are disjoint. Remaining nodes have
no supervised labels used by training or selection. All nodes' features and
graph edges participate in transductive message passing.

Split seed 170 is shared across the two architectures and training seeds
42, 43, and 44. The instructor loader's contiguous example ranges are not used.
