#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "numpy==1.26.4",
#     "scipy==1.13.1",
#     "scikit-learn==1.5.2",
#     "torch==2.2.2",
#     "matplotlib==3.10.9",
# ]
# ///
"""ECS 170 Stage 5: graph convolution, node embeddings, and classification.

The starter template's five roles are consolidated as in Stages 3 and 4.
Run --help for training, checkpoint evaluation, and data-free plotting.
"""

import argparse
import copy
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.nn import functional as F


# Starter-template roles and graph-loader adaptation:
# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD

class dataset:
    def __init__(self, dName=None, dDescription=None):
        self.dataset_name = dName
        self.dataset_descrition = dDescription

    def load(self):
        raise NotImplementedError


class method:
    def __init__(self, mName=None, mDescription=None):
        self.method_name = mName
        self.method_description = mDescription

    def run(self):
        raise NotImplementedError


class evaluate:
    def __init__(self, eName=None, eDescription=None):
        self.evaluate_name = eName
        self.evaluate_description = eDescription

    def evaluate(self):
        raise NotImplementedError


class result:
    def __init__(self, rName=None, rType=None):
        self.result_name = rName
        self.result_description = rType

    def save(self):
        raise NotImplementedError

    def load(self):
        raise NotImplementedError


class setting:
    def __init__(self, sName=None, sDescription=None):
        self.setting_name = sName
        self.setting_description = sDescription

    def prepare(self, sDataset, sMethod, sResult, sEvaluate):
        self.dataset = sDataset
        self.method = sMethod
        self.result = sResult
        self.evaluate = sEvaluate

    def load_run_save_evaluate(self):
        raise NotImplementedError


SPECS = {
    'cora': dict(nodes=2708, features=1433, classes=7, test_per_class=150),
    'citeseer': dict(nodes=3312, features=3703, classes=6, test_per_class=200),
    'pubmed': dict(nodes=19717, features=500, classes=3, test_per_class=200),
}
VARIANTS = {'baseline': 2, 'deep': 3}
SPLITS = ['train', 'validation', 'test', 'unlabeled']


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# Checkpoints made by earlier source versions that stay valid for --resume. The
# 75300987... version differs from this file only by the uv script header and
# this hash handling; training, evaluation, and saving code are unchanged.
LEGACY_SOURCE_SHA256 = {'75300987329f268175897ab3c8c0ef0c047942e3a49eadea137848d7b689cbf4'}


def source_sha256():
    """Hash this file without its leading uv shebang and script-metadata header."""
    lines = Path(__file__).read_bytes().split(b'\n')
    if lines[0].startswith(b'#!'):
        lines = lines[1:]
    if lines[0] == b'# /// script':
        lines = lines[lines.index(b'# ///') + 1:]
    return hashlib.sha256(b'\n'.join(lines)).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_splits(labels, test_per_class, seed=170, train_per_class=20, validation_size=300):
    """Sample disjoint balanced train/test sets, then validation from the remainder."""
    rng = np.random.default_rng(seed)
    train, test, remainder = [], [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        end = train_per_class + test_per_class
        if len(indices) < end:
            raise ValueError(f'Class {label} has too few nodes for the required split')
        train.extend(indices[:train_per_class])
        test.extend(indices[train_per_class:end])
        remainder.extend(indices[end:])
    remainder = rng.permutation(remainder)
    if len(remainder) < validation_size:
        raise ValueError('Not enough remaining nodes for the validation set')
    return {name: torch.tensor(sorted(ix), dtype=torch.long) for name, ix in [
        ('train', train), ('validation', remainder[:validation_size]),
        ('test', test), ('unlabeled', remainder[validation_size:])
    ]}


def normalized_adjacency(edges, nodes):
    """Binary undirected graph with one self-loop per node: D^-1/2 (A+I) D^-1/2."""
    adjacency = sp.coo_matrix((np.ones(len(edges), dtype=np.float32),
                               (edges[:, 0], edges[:, 1])), shape=(nodes, nodes)).tocsr()
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.data[:] = 1
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    degree = np.asarray(adjacency.sum(1)).ravel()
    metadata = dict(undirected_edges=adjacency.nnz // 2,
                    isolated_nodes=int((degree == 0).sum()),
                    raw_self_loops=int((edges[:, 0] == edges[:, 1]).sum()))
    adjacency = adjacency + sp.eye(nodes, dtype=np.float32, format='csr')
    inv = np.power(np.asarray(adjacency.sum(1)).ravel(), -0.5)
    normalized = (sp.diags(inv) @ adjacency @ sp.diags(inv)).tocoo()
    indices = torch.from_numpy(np.vstack((normalized.row, normalized.col)).astype(np.int64))
    tensor = torch.sparse_coo_tensor(indices, torch.from_numpy(normalized.data),
                                    normalized.shape).coalesce()
    return tensor, metadata


class Dataset_Loader(dataset):
    """Read the supplied node/link format without fitting preprocessing to labels."""

    def __init__(self, folder, name, split_seed=170):
        super().__init__(name, 'Instructor citation graph with balanced random train/test sets')
        if name not in SPECS:
            raise ValueError(f'Unknown dataset: {name}')
        self.folder, self.split_seed = Path(folder) / name, split_seed

    def load(self):
        spec = SPECS[self.dataset_name]
        ids, names, features = [], [], []
        with (self.folder / 'node').open() as stream:
            for line_number, line in enumerate(stream, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != spec['features'] + 2:
                    raise ValueError(f'Unexpected node width at line {line_number}')
                ids.append(fields[0])
                names.append(fields[-1])
                features.append(np.asarray(fields[1:-1], dtype=np.float32))
        x = np.asarray(features, dtype=np.float32)
        classes = sorted(set(names))
        if len(ids) != spec['nodes'] or len(set(ids)) != len(ids) or len(classes) != spec['classes']:
            raise ValueError('Node count, unique IDs, or class count does not match the supplied data')
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError('Node features must be finite and nonnegative')
        mapping = {node: i for i, node in enumerate(ids)}
        class_mapping = {name: i for i, name in enumerate(classes)}
        y = np.asarray([class_mapping[name] for name in names], dtype=np.int64)
        edges = []
        with (self.folder / 'link').open() as stream:
            for line_number, line in enumerate(stream, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 2 or any(node not in mapping for node in fields):
                    raise ValueError(f'Invalid link at line {line_number}: {fields}')
                edges.append([mapping[node] for node in fields])
        adjacency, graph_info = normalized_adjacency(np.asarray(edges, dtype=np.int64), len(ids))
        row_sums = x.sum(1, keepdims=True)
        # Per-node normalization uses that node's features only, including at inference.
        x = np.divide(x, row_sums, out=np.zeros_like(x), where=row_sums != 0)
        splits = sample_splits(y, spec['test_per_class'], self.split_seed)
        self.metadata = dict(dataset=self.dataset_name, nodes=len(ids), features=x.shape[1],
                             classes=classes, class_counts=np.bincount(y).tolist(), raw_links=len(edges),
                             zero_feature_nodes=int((row_sums == 0).sum()), **graph_info,
                             files_sha256={name: sha256(self.folder / name) for name in ['node', 'link']},
                             preprocessing='row-normalized features; binary undirected adjacency; single self-loops; symmetric degree normalization',
                             split_seed=self.split_seed,
                             split_counts={key: len(value) for key, value in splits.items()},
                             split_class_counts={key: np.bincount(y[value.numpy()], minlength=len(classes)).tolist()
                                                 for key, value in splits.items()})
        return dict(X=torch.from_numpy(x), y=torch.from_numpy(y), A=adjacency,
                    splits=splits, node_ids=ids, metadata=self.metadata)


class GraphConvolution(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_size, output_size))
        self.bias = nn.Parameter(torch.zeros(output_size))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adjacency):
        return torch.sparse.mm(adjacency, x @ self.weight) + self.bias


def make_config(name, variant, seed, epochs=200, patience=50, device='cpu', threads=4):
    spec = SPECS[name]
    return dict(dataset=name, variant=variant, seed=seed, input_size=spec['features'],
                output_size=spec['classes'], hidden_size=16, layers=VARIANTS[variant],
                dropout=0.5, learning_rate=0.01, weight_decay=5e-4,
                epochs=epochs, patience=patience, device=device, threads=threads)


class Method_GCN(method, nn.Module):
    def __init__(self, config):
        nn.Module.__init__(self)
        method.__init__(self, 'GCN', 'Full-graph convolution with masked supervised loss')
        self.config = config
        sizes = [config['input_size']] + [config['hidden_size']] * (config['layers'] - 1) + [config['output_size']]
        self.layers = nn.ModuleList(GraphConvolution(a, b) for a, b in zip(sizes, sizes[1:]))

    def forward(self, x, adjacency, return_embedding=False):
        for layer in self.layers[:-1]:
            x = F.dropout(x, p=self.config['dropout'], training=self.training)
            x = F.relu(layer(x, adjacency))
        embedding = x
        logits = self.layers[-1](F.dropout(x, p=self.config['dropout'], training=self.training), adjacency)
        return (logits, embedding) if return_embedding else logits

    def fit(self, graph):
        config = self.config
        self.to(config['device'])
        x, adjacency = graph['X'].to(config['device']), graph['A'].to(config['device'])
        train = graph['splits']['train'].to(config['device'])
        valid = graph['splits']['validation'].to(config['device'])
        # Test/unlabeled labels are never read by the optimizer or checkpoint selection.
        y_train = graph['y'][graph['splits']['train']].to(config['device'])
        y_valid = graph['y'][graph['splits']['validation']].to(config['device'])
        optimizer = torch.optim.Adam(self.parameters(), lr=config['learning_rate'],
                                     weight_decay=config['weight_decay'])
        history, best_state, best_loss, best_epoch = [], None, float('inf'), 0
        for epoch in range(1, config['epochs'] + 1):
            self.train()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self(x, adjacency)[train], y_train)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            self.eval()
            with torch.no_grad():
                logits = self(x, adjacency)
                train_loss = F.cross_entropy(logits[train], y_train).item()
                val_loss = F.cross_entropy(logits[valid], y_valid).item()
                row = dict(epoch=epoch, optimization_loss=loss.item(), train_loss=train_loss,
                           validation_loss=val_loss,
                           train_accuracy=(logits[train].argmax(1) == y_train).float().mean().item(),
                           validation_accuracy=(logits[valid].argmax(1) == y_valid).float().mean().item())
            history.append(row)
            if not np.isfinite(list(row.values())).all():
                raise RuntimeError('Nonfinite learning history')
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(self.state_dict())
            if epoch == 1 or epoch % 25 == 0:
                print(f"  epoch {epoch:3d}: train loss={train_loss:.4f}, val loss={val_loss:.4f}, val accuracy={row['validation_accuracy']:.3f}", flush=True)
            if epoch - best_epoch >= config['patience']:
                break
        self.load_state_dict(best_state)
        return history, best_epoch

    @torch.no_grad()
    def predict(self, graph):
        self.eval()
        device = next(self.parameters()).device
        logits, embedding = self(graph['X'].to(device), graph['A'].to(device), return_embedding=True)
        return logits.cpu(), embedding.cpu()


class Evaluate_Metrics(evaluate):
    def __init__(self):
        super().__init__('classification', 'Multiclass accuracy, precision, recall, F1, and confusion matrix')

    def evaluate(self, truth, logits, classes):
        predictions = logits.argmax(1).numpy()
        truth = np.asarray(truth)
        metrics = dict(loss=F.cross_entropy(logits, torch.as_tensor(truth)).item(),
                       accuracy=float(accuracy_score(truth, predictions)),
                       confusion_matrix=confusion_matrix(truth, predictions, labels=range(classes)).tolist())
        for average in ['macro', 'micro', 'weighted']:
            p, r, f, _ = precision_recall_fscore_support(truth, predictions, labels=range(classes),
                                                       average=average, zero_division=0)
            metrics[average] = dict(precision=float(p), recall=float(r), f1=float(f))
        p, r, f, n = precision_recall_fscore_support(truth, predictions, labels=range(classes), zero_division=0)
        metrics['per_class'] = [dict(precision=float(a), recall=float(b), f1=float(c), support=int(d))
                                for a, b, c, d in zip(p, r, f, n)]
        return metrics


class Result_Saver(result):
    def __init__(self, folder):
        super().__init__('GCN results', 'Checkpoint, history, predictions, and node embeddings')
        self.folder = Path(folder)

    def save(self, payload):
        self.folder.mkdir(parents=True, exist_ok=True)
        # Replace only a fully written checkpoint; callers reject existing experiments.
        temporary = self.folder / 'model.pt.tmp'
        torch.save(payload, temporary)
        temporary.replace(self.folder / 'model.pt')
        write_json(self.folder / 'metrics.json', payload['metrics'])
        write_csv(self.folder / 'history.csv', payload['history'])
        test = payload['splits']['test'].tolist()
        rows = [dict(row=i, node_id=payload['node_ids'][i], true_label=int(y), prediction=int(p))
                for i, y, p in zip(test, payload['test_labels'], payload['test_predictions'])]
        write_csv(self.folder / 'predictions.csv', rows)

    def load(self):
        return torch.load(self.folder / 'model.pt', map_location='cpu', weights_only=False)


class Setting_Graph_Experiment(setting):
    def load_run_save_evaluate(self, graph=None):
        graph = self.dataset.load() if graph is None else graph
        start = time.perf_counter()
        history, best_epoch = self.method.fit(graph)
        logits, embedding = self.method.predict(graph)
        scores = {name: self.evaluate.evaluate(graph['y'][ix], logits[ix], logits.shape[1])
                  for name, ix in graph['splits'].items() if name != 'unlabeled'}
        metrics = dict(**scores, best_epoch=best_epoch, epochs_run=len(history),
                       parameters=sum(p.numel() for p in self.method.parameters()),
                       training_seconds=time.perf_counter() - start)
        payload = dict(format_version=1, config=self.method.config,
                       state_dict={k: v.detach().cpu() for k, v in self.method.state_dict().items()},
                       metadata=graph['metadata'], splits=graph['splits'], node_ids=graph['node_ids'],
                       history=history, metrics=metrics, embeddings=embedding,
                       test_labels=graph['y'][graph['splits']['test']],
                       test_predictions=logits[graph['splits']['test']].argmax(1),
                       source_sha256=source_sha256())
        self.result.save(payload)
        print(f"  selected epoch {best_epoch}; test accuracy={metrics['test']['accuracy']:.4f}", flush=True)
        return payload


def load_model(path, device='cpu'):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    model = Method_GCN(payload['config']).to(device)
    model.load_state_dict(payload['state_dict'])
    return model.eval(), payload


def validate_resume(payload, config, graph):
    if (payload['config'] != config or payload['metadata'] != graph['metadata']
            or payload['source_sha256'] not in {source_sha256(), *LEGACY_SOURCE_SHA256}
            or any(not torch.equal(payload['splits'][key], graph['splits'][key]) for key in SPLITS)):
        raise ValueError('Existing checkpoint is incompatible with source, settings, data, or split')


def summarize(folder, name, variants, seeds):
    """Read self-contained checkpoints; raw graph files are not needed for plots."""
    folder = Path(folder) / name
    records, rows, reference = {}, [], None
    for variant in variants:
        records[variant] = []
        for seed in seeds:
            payload = Result_Saver(folder / variant / f'seed_{seed}').load()
            config = payload['config']
            if (config['dataset'], config['variant'], config['seed']) != (name, variant, seed):
                raise ValueError('Checkpoint identity does not match the requested experiment')
            comparable = {k: v for k, v in config.items() if k not in ['variant', 'layers', 'seed']}
            signature = (comparable, payload['metadata'], {k: v.tolist() for k, v in payload['splits'].items()}, payload['source_sha256'])
            if reference is not None and signature != reference:
                raise ValueError('Cannot compare incompatible experiments')
            reference = signature
            records[variant].append(payload)
            metric = payload['metrics']
            rows.append(dict(dataset=name, variant=variant, seed=seed, best_epoch=metric['best_epoch'],
                             epochs_run=metric['epochs_run'], parameters=metric['parameters'],
                             test_accuracy=metric['test']['accuracy'],
                             macro_precision=metric['test']['macro']['precision'],
                             macro_recall=metric['test']['macro']['recall'],
                             macro_f1=metric['test']['macro']['f1'],
                             validation_loss=metric['validation']['loss']))
    write_csv(folder / 'runs.csv', rows)
    summary = []
    for variant in variants:
        subset = [r for r in rows if r['variant'] == variant]
        row = dict(dataset=name, variant=variant, seeds=len(subset), parameters=subset[0]['parameters'])
        for key in ['test_accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'validation_loss']:
            values = [r[key] for r in subset]
            row[key + '_mean'] = float(np.mean(values))
            row[key + '_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary.append(row)
    write_csv(folder / 'comparison.csv', summary)
    figures = folder / 'figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    for metric in ['loss', 'accuracy']:
        fig, axes = plt.subplots(1, len(variants), figsize=(6 * len(variants), 4), squeeze=False)
        for ax, variant in zip(axes[0], variants):
            for run, payload in enumerate(records[variant]):
                for split, color in [('train', '#2864b4'), ('validation', '#cd642c')]:
                    history = payload['history']
                    ax.plot([r['epoch'] for r in history], [r[f'{split}_{metric}'] for r in history],
                            color=color, alpha=0.65, label=split.capitalize() if run == 0 else None)
                    best = payload['metrics']['best_epoch']
                    ax.scatter([best], [history[best - 1][f'{split}_{metric}']], color=color, s=18)
            ax.set(title=f'{name.title()} - {variant}', xlabel='Epoch', ylabel=metric.capitalize())
            if metric == 'accuracy':
                ax.set_ylim(0, 1.03)
            ax.legend()
            ax.grid(alpha=0.15)
        fig.suptitle('Each line is one seed; dots mark validation-selected checkpoints', fontsize=10)
        fig.tight_layout()
        fig.savefig(figures / f'{metric}_vs_epoch.png', dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    means = [r['test_accuracy_mean'] * 100 for r in summary]
    errors = [r['test_accuracy_std'] * 100 for r in summary]
    ax.bar(variants, means, yerr=errors, capsize=5, color=['#2864b4', '#cd642c'][:len(variants)])
    ax.set(ylim=(0, 105), ylabel='Test accuracy (%)', title=f'{name.title()}: mean and sample SD across seeds')
    for i, (mean, error) in enumerate(zip(means, errors)):
        ax.text(i, mean + error + 2, f'{mean:.2f}%', ha='center')
    fig.tight_layout()
    fig.savefig(figures / 'accuracy_comparison.png', dpi=160)
    plt.close(fig)
    # Deterministic representative: first requested variant and seed, never the best test score.
    representative = records[variants[0]][0]
    classes = representative['metadata']['classes']
    cm = np.asarray(representative['metrics']['test']['confusion_matrix'])
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap='Blues')
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha='center', va='center', color='white' if value > cm.max() / 2 else '#20242a')
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes, yticklabels=classes,
           xlabel='Predicted class', ylabel='True class', title=f'{name.title()} - {variants[0]}, seed {seeds[0]}')
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
    fig.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout()
    fig.savefig(figures / 'confusion_matrix.png', dpi=160)
    plt.close(fig)
    embeddings = representative['embeddings'].numpy()
    pca = PCA(n_components=2, svd_solver='full')
    points = pca.fit_transform(embeddings)[representative['splits']['test'].numpy()]
    labels = representative['test_labels'].numpy()
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, label in enumerate(classes):
        ix = labels == i
        ax.scatter(points[ix, 0], points[ix, 1], s=12, alpha=0.6, label=label)
    ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',
           ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)',
           title=f'{name.title()} - held-out test node embeddings\n{variants[0]}, seed {seeds[0]}; PCA fitted without labels')
    ax.legend(fontsize=8, loc='best', markerscale=1.5)
    fig.tight_layout()
    fig.savefig(figures / 'node_embeddings.png', dpi=160)
    plt.close(fig)
    return summary


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=root / 'data')
    parser.add_argument('--output-dir', type=Path, default=root / 'results')
    parser.add_argument('--datasets', nargs='+', choices=list(SPECS), default=list(SPECS))
    parser.add_argument('--variants', nargs='+', choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--split-seed', type=int, default=170)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu', help='Sparse GCN uses CPU or CUDA; MPS is not supported here')
    parser.add_argument('--resume', action='store_true', help='Skip completed, compatible runs; does not resume interrupted epochs')
    parser.add_argument('--plots-only', action='store_true', help='Regenerate tables and plots from checkpoints without raw data')
    parser.add_argument('--checkpoint', type=Path, help='Re-evaluate one checkpoint using the matching raw data')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1 or min(args.seeds + [args.split_seed]) < 0:
        parser.error('Epochs, patience, and threads must be positive; seeds must be nonnegative')
    if any(len(v) != len(set(v)) for v in [args.datasets, args.variants, args.seeds]):
        parser.error('Dataset, variant, and seed selections must not contain duplicates')
    if args.checkpoint and (args.plots_only or args.resume):
        parser.error('--checkpoint cannot be combined with --plots-only or --resume')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available on this computer')
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.checkpoint:
        model, payload = load_model(args.checkpoint, args.device)
        graph = Dataset_Loader(args.data_dir, payload['config']['dataset'], payload['metadata']['split_seed']).load()
        if payload['metadata'] != graph['metadata'] or any(not torch.equal(payload['splits'][key], graph['splits'][key]) for key in SPLITS):
            raise ValueError('Checkpoint data or splits do not match the supplied graph')
        logits, _ = model.predict(graph)
        ix = graph['splits']['test']
        print(json.dumps(Evaluate_Metrics().evaluate(graph['y'][ix], logits[ix], logits.shape[1]), indent=2))
        return
    if not args.plots_only:
        # Reject accidental overwrites before any training or writing.
        destinations = [args.output_dir / name / variant / f'seed_{seed}' / 'model.pt'
                        for name in args.datasets for variant in args.variants for seed in args.seeds]
        if not args.resume and any(p.exists() for p in destinations):
            parser.error('Results already exist. Use --resume or a new --output-dir.')
        environment = dict(python=platform.python_version(), platform=platform.platform(),
                           torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
                           sklearn=sklearn.__version__, matplotlib=matplotlib.__version__,
                           device=args.device, threads=args.threads, source_sha256=source_sha256())
    for name in args.datasets:
        if not args.plots_only:
            loader = Dataset_Loader(args.data_dir, name, args.split_seed)
            graph = loader.load()
            if args.resume:
                for variant in args.variants:
                    for seed in args.seeds:
                        config = make_config(name, variant, seed, args.epochs, args.patience, args.device, args.threads)
                        saver = Result_Saver(args.output_dir / name / variant / f'seed_{seed}')
                        if (saver.folder / 'model.pt').exists():
                            validate_resume(saver.load(), config, graph)
            write_json(args.output_dir / name / 'dataset.json', graph['metadata'])
            for variant in args.variants:
                for seed in args.seeds:
                    config = make_config(name, variant, seed, args.epochs, args.patience, args.device, args.threads)
                    saver = Result_Saver(args.output_dir / name / variant / f'seed_{seed}')
                    if args.resume and (saver.folder / 'model.pt').exists():
                        validate_resume(saver.load(), config, graph)
                        print(f'Skipping verified compatible run: {name}/{variant}/seed_{seed}', flush=True)
                        continue
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    model = Method_GCN(config)
                    experiment = Setting_Graph_Experiment(name, 'Transductive node classification')
                    experiment.prepare(loader, model, saver, Evaluate_Metrics())
                    print(f'Training {name}/{variant}/seed_{seed}', flush=True)
                    experiment.load_run_save_evaluate(graph)
        summarize(args.output_dir, name, args.variants, args.seeds)
    if not args.plots_only:
        write_json(args.output_dir / 'environment.json', environment)


if __name__ == '__main__':
    main()
