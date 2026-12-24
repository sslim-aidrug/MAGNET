"""Loading and consistency checks shared by pre-training, fine-tuning and evaluation."""
import contextlib
import fcntl
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import torch

REPO_ROOT = Path(os.environ.get('MAGNET_BASE_DIR', Path(__file__).resolve().parents[1]))
from .metagraph import node_features as _nf   # noqa: E402
from .metagraph import pos_encoding as _pe  # noqa: E402
from .conf import CHEMBERTA_MODEL, CHEMBERTA_REVISION  # noqa: E402

DESCRIPTOR_DIM = _nf.FEATURE_DIM                                  # 36 RDKit descriptors and 512 Morgan fingerprint bits.


def atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_name(f'{path.name}.tmp.{os.getpid()}')   # Use a process-specific temporary file for concurrent writes.
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, path)


@contextlib.contextmanager
def file_lock(path):
    """Exclusive lock for building a shared cache (one process builds, the others wait and read)."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f'{path.name}.lock')
    with open(lock, 'w') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def locked_cache(cache_path, key, build, check):
    """Tensor cached at cache_path under `key`, built once under a file lock."""
    cache_path = Path(cache_path)
    with file_lock(cache_path):
        if cache_path.is_file():
            c = torch.load(cache_path, map_location='cpu', weights_only=True)
            if c.get('key') != key:
                raise ValueError(f'{cache_path}: cache configuration mismatch. '
                                 f'Delete the cache file and rebuild it.')
            check(c['tensor'])
            return c['tensor']
        t = build()
        check(t)
        atomic_torch_save({'key': key, 'tensor': t}, cache_path)
        return t

def numpy_rng_globals():
    """The NumPy classes allowed when loading a pre-training RNG state with weights_only=True."""
    import numpy as np
    out = [np.core.multiarray._reconstruct, np.ndarray, np.dtype]
    t = getattr(np.dtypes, 'UInt32DType', None)   # numpy >= 1.25 exposes the dtype class itself
    if t is not None:
        out.append(t)
    return out


def pretrain_aggregation(pretrained_path):
    """The graph aggregation recorded beside the pre-trained weights, or None if absent."""
    d = Path(pretrained_path).parent
    sidecar, latest = d / 'pretrain_run_config.json', d / 'checkpoint_latest.pt'
    if sidecar.is_file():
        rc = json.loads(sidecar.read_text())
    elif latest.is_file():
        with torch.serialization.safe_globals(numpy_rng_globals()):
            rc = torch.load(latest, map_location='cpu', weights_only=True).get('run_config') or {}
    else:
        return None
    if 'graph_aggregation' not in rc:
        raise ValueError(f'{d}: pre-training configuration has no graph_aggregation')
    return rc['graph_aggregation']


def load_pretrained_gps_strict(gps, pretrained_path, device):
    path = Path(pretrained_path)
    if not path.is_file():
        raise FileNotFoundError(f'pre-trained GPS not found: {path}')
    state = torch.load(path, map_location=device, weights_only=True)
    gps.load_state_dict(state, strict=True)
    print(f'Loaded pretrained GPS (strict) from: {path}')

def load_graph_bundle(graph_pkl, dataset, aggregation, split_frame_csv=None):
    """Graph bundle -> (filtered_data, graphs, metadata).

    Row k of filtered_data is graph k, which is the row a split index k refers to.  Validates the
    recorded aggregation, the node feature width and one graph per row.
    """
    graph_pkl = Path(graph_pkl)
    with open(graph_pkl, 'rb') as f:
        b = pickle.load(f)
    df, graphs, meta = b[f'{dataset}_filtered_data'], b[f'{dataset}_all_graphs'], b[f'{dataset}_metadata']
    if meta.get('aggregation') != aggregation:
        raise ValueError(f'{graph_pkl}: aggregation {meta.get("aggregation")!r}, expected {aggregation!r}')
    if len(df) != len(graphs) or meta.get('molecules') != len(graphs):
        raise ValueError(f'{graph_pkl}: {len(graphs)} graphs / {len(df)} rows / metadata {meta.get("molecules")}')
    if meta['node_dim'] != _nf.NODE_FEATURE_DIM:
        raise ValueError(f'{graph_pkl}: metadata node_dim {meta["node_dim"]}, expected {_nf.NODE_FEATURE_DIM}')
    for k, g in enumerate(graphs):
        if g.x.ndim != 2 or g.x.shape[1] != _nf.NODE_FEATURE_DIM or g.x.shape[0] == 0:
            raise ValueError(f'{graph_pkl}: graph {k} node features {tuple(g.x.shape)}, '
                             f'expected [n > 0, {_nf.NODE_FEATURE_DIM}]')
        if g.edge_index.ndim != 2 or g.edge_index.shape[0] != 2:
            raise ValueError(f'{graph_pkl}: graph {k} edge_index {tuple(g.edge_index.shape)}, expected [2, E]')
        if not torch.is_floating_point(g.x) or not torch.isfinite(g.x).all():
            raise ValueError(f'{graph_pkl}: graph {k} node features are not all finite floats')
        if g.edge_attr.ndim != 2 or g.edge_attr.shape != (g.edge_index.shape[1], 1):
            raise ValueError(f'{graph_pkl}: graph {k} edge_attr {tuple(g.edge_attr.shape)}, expected '
                             f'[{g.edge_index.shape[1]}, 1]')
        if not torch.isfinite(g.edge_attr).all():
            raise ValueError(f'{graph_pkl}: graph {k} has a non-finite edge weight')
        if g.edge_index.dtype not in (torch.int32, torch.int64):
            raise ValueError(f'{graph_pkl}: graph {k} edge_index dtype {g.edge_index.dtype}, expected integer')
        if g.edge_index.numel():
            lo, hi = int(g.edge_index.min()), int(g.edge_index.max())
            if lo < 0 or hi >= g.x.shape[0]:
                raise ValueError(f'{graph_pkl}: graph {k} edge_index range [{lo}, {hi}] outside '
                                 f'[0, {g.x.shape[0] - 1}]')
        n = g.x.shape[0]
        pe = getattr(g, 'pe', None)
        if pe is None or pe.ndim != 2 or pe.shape != (n, _pe.MAX_FREQS) or not torch.isfinite(pe).all():
            raise ValueError(f'{graph_pkl}: graph {k} needs a finite pe of shape [{n}, {_pe.MAX_FREQS}], '
                             f'got {None if pe is None else tuple(pe.shape)}')
        for name in ('in_degree', 'out_degree'):
            d = getattr(g, name, None)
            if d is None or d.ndim != 1 or d.shape[0] != n or d.dtype not in (torch.int32, torch.int64):
                raise ValueError(f'{graph_pkl}: graph {k} needs an integer {name} of shape [{n}], '
                                 f'got {None if d is None else (tuple(d.shape), d.dtype)}')
            if d.numel():
                dlo, dhi = int(d.min()), int(d.max())
                if dlo < 0 or dhi > _pe.MAX_DEGREE:
                    raise ValueError(f'{graph_pkl}: graph {k} {name} range [{dlo}, {dhi}] outside '
                                     f'[0, {_pe.MAX_DEGREE}]')
        ev = getattr(g, 'eigvals_pe', None)
        if ev is None or ev.numel() != _pe.MAX_FREQS or not torch.isfinite(ev).all():
            raise ValueError(f'{graph_pkl}: graph {k} needs a finite eigvals_pe of {_pe.MAX_FREQS} values')

    for key, want in (('chemberta_model', CHEMBERTA_MODEL), ('chemberta_revision', CHEMBERTA_REVISION)):
        got = meta.get(key)
        if got != want:
            raise ValueError(f'{graph_pkl}: metadata {key} {got!r}, expected {want!r}')

    df = df.reset_index(drop=True)
    for col in ('smiles', 'source_row_id'):
        if col not in df.columns:
            raise ValueError(f'{graph_pkl}: filtered_data has no {col!r} column')
    if split_frame_csv:
        ref = pd.read_csv(split_frame_csv)
        if len(ref) != len(df) or list(ref['smiles']) != list(df['smiles']) or \
                list(ref['source_row_id']) != list(df['source_row_id']):
            raise ValueError(f'{graph_pkl}: filtered_data rows differ from {split_frame_csv}')
    return df, graphs, meta


def load_and_check_split(npz_path, n_rows, conflict=''):
    if conflict:
        raise FileNotFoundError(
            f'two split files exist for this dataset / split / seed:\n  {npz_path}\n  {conflict}\n'
            f'Remove the one you do not want (the released layout is the flat one) or pass '
            f'--split-save-dir explicitly.')
    npz_path = Path(npz_path)
    if not npz_path.is_file():
        raise FileNotFoundError(npz_path)
    z = np.load(npz_path, allow_pickle=False)
    parts = {}
    for part in ('train', 'val', 'test'):
        a = np.asarray(z[part]).reshape(-1)
        if a.size == 0:
            raise ValueError(f'{npz_path}: empty {part}')
        if np.issubdtype(a.dtype, np.floating):
            if not np.all(a == np.round(a)):
                raise ValueError(f'{npz_path}: non-integer index in {part}')
        elif not np.issubdtype(a.dtype, np.integer):
            raise ValueError(f'{npz_path}: {part} dtype {a.dtype}')
        a = a.astype(np.int64)
        if a.min() < 0 or a.max() >= n_rows:
            raise ValueError(f'{npz_path}: {part} index outside 0..{n_rows - 1}')
        if len(np.unique(a)) != len(a):
            raise ValueError(f'{npz_path}: duplicate index in {part}')
        parts[part] = a
    for p, q in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if np.intersect1d(parts[p], parts[q]).size:
            raise ValueError(f'{npz_path}: {p} and {q} overlap')
    n_total = sum(len(parts[p]) for p in ('train', 'val', 'test'))
    if n_total != n_rows:
        raise ValueError(f'{npz_path}: train + val + test cover {n_total} of {n_rows} graph-bundle rows; '
                         f'{n_rows - n_total} row(s) belong to no part')
    return parts['train'], parts['val'], parts['test']

def whole_molecule_548d(smiles_list, cache_path):
    """Compute and cache 548D whole-molecule features.

    Returns a float32 tensor of shape [N, 548].
    """
    key = {'smiles': list(smiles_list),
           'feature_policy': _nf.FEATURE_POLICY,
           'rdkit_version': rdkit.__version__}

    def build():
        feats = np.array([_nf.compute_enhanced_features(s) for s in smiles_list], dtype=np.float64)
        return torch.tensor(feats, dtype=torch.float32)
    return locked_cache(cache_path, key, build, lambda t: check_embedding(t, len(smiles_list), DESCRIPTOR_DIM,
                                                                          'whole-molecule 548D'))


def check_embedding(emb, n, dim, what):
    if tuple(emb.shape) != (n, dim):
        raise ValueError(f'{what}: shape {tuple(emb.shape)}, expected {(n, dim)}')
    if not torch.isfinite(emb).all():
        raise ValueError(f'{what}: non-finite values')

@torch.no_grad()
def predict(model, loader, device, task_type):
    model.eval()
    preds, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        y = batch.y
        out = model(batch)
        if out.dim() == 2 and y.dim() == 1:
            y = y.view(out.shape[0], out.shape[1])
        preds.append((torch.sigmoid(out) if task_type == 'classification' else out).float().cpu())
        labels.append(y.float().cpu())
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


