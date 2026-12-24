"""Build the MAGNET cross-view meta-graphs, one bundle per dataset.

Bundle keys: {ds}_filtered_data, {ds}_all_graphs, {ds}_node_smiles, {ds}_node_atom_sets,
{ds}_node_sources, {ds}_metadata.
"""
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import rdkit
import transformers
from rdkit import RDLogger
from torch_geometric.data import Data

from ..data.datasets import load_config
from . import node_features as nf
from . import pos_encoding as pe
from .fragment_smiles import make_node_smiles, OK
from .graph_builder import build_graph_topology
from .parallel import parallel_map, DEFAULT_WORKERS
from .pipeline import prepare_fragmented_dataset
from .scheme_smiles import collect_scheme_candidates, _decomposition
from ..conf import CHEMBERTA_MODEL, CHEMBERTA_REVISION, MIN_PRETRAIN_NODES

RDLogger.DisableLog('rdApp.*')

EDGE_RULE = (
    "Maximum source-normalized atom-overlap weight "
    "over valid cross-view pairs")
AGGREGATION = 'max'          # recorded in the bundle metadata and checked when a bundle is loaded


def topologies(ds, config, workers):
    """Build molecular graph topologies in filtered-data order."""
    df, records, fragments, _ = prepare_fragmented_dataset(ds, config, workers)
    _decomposition()

    def one(k):
        rec = records[k]
        topo = build_graph_topology(rec, fragments[k])
        res = make_node_smiles(rec, topo, collect_scheme_candidates(rec, fragments[k]))
        bad = [i for i, r in enumerate(res) if r.status != OK]
        if bad:
            raise RuntimeError(f'{ds} source_row_id={rec["source_row_id"]}: nodes {bad} not OK')
        return (rec['source_row_id'], tuple(r.smiles for r in res), tuple(r.source for r in res),
                topo.node_atom_sets, topo.edge_index.numpy(), topo.edge_attr.numpy())

    rows = parallel_map(one, len(records), workers)
    if [r[0] for r in rows] != list(df['source_row_id']):
        raise RuntimeError(f'{ds}: molecule order differs from filtered data')
    return df, rows


def features_548(smiles, workers):
    def one(i):
        v, mode = nf.compute_enhanced_features_with_mode(smiles[i])
        return np.asarray(v, dtype=np.float32), mode
    out = parallel_map(one, len(smiles), workers, chunk=512)
    x = np.stack([o[0] for o in out])
    modes = [o[1] for o in out]
    if x.shape != (len(smiles), nf.FEATURE_DIM) or not np.isfinite(x).all():
        raise RuntimeError('548D feature table invalid')
    return x, modes


def features_384(smiles, device, batch_size):
    emb, n_trunc = nf.chemberta_cls_embeddings(smiles, revision=CHEMBERTA_REVISION, batch_size=batch_size,
                                               device=device)
    emb = emb.numpy().astype(np.float32)
    if emb.shape != (len(smiles), nf.CHEMBERTA_DIM) or not np.isfinite(emb).all():
        raise RuntimeError('384D ChemBERTa table invalid')
    return emb, n_trunc


def assemble(ds, rows, index, x548, x384, workers):
    """PyG graphs in molecule order; the encodings are computed in parallel from the topology only."""
    def pe_one(k):
        _, _, _, atoms, ei, ea = rows[k]
        g = Data(edge_index=torch.from_numpy(ei).long(), num_nodes=len(atoms))
        g = pe.compute_posenc_stats(g)
        return g.pe.numpy(), g.eigvals_pe.numpy(), g.in_degree.numpy(), g.out_degree.numpy()
    pes = parallel_map(pe_one, len(rows), workers)
    graphs = []
    for k, (rid, node_smiles, _, atoms, ei, ea) in enumerate(rows):
        idx = np.fromiter((index[s] for s in node_smiles), dtype=np.int64, count=len(node_smiles))
        x = torch.from_numpy(np.concatenate([x548[idx], x384[idx]], axis=1))
        g = Data(x=x, edge_index=torch.from_numpy(ei).long(), edge_attr=torch.from_numpy(ea).float())
        p, ev, ind, outd = pes[k]
        g.pe, g.eigvals_pe = torch.from_numpy(p), torch.from_numpy(ev)
        g.in_degree, g.out_degree = torch.from_numpy(ind), torch.from_numpy(outd)
        if g.x.shape != (len(atoms), nf.NODE_FEATURE_DIM) or not torch.isfinite(g.x).all():
            raise RuntimeError(f'{ds} source_row_id={rid}: x {tuple(g.x.shape)} invalid')
        if g.edge_index.numel() and int(g.edge_index.max()) >= len(atoms):
            raise RuntimeError(f'{ds} source_row_id={rid}: edge_index out of range')
        if g.edge_attr.shape != (g.edge_index.shape[1], 1):
            raise RuntimeError(f'{ds} source_row_id={rid}: edge_attr shape {tuple(g.edge_attr.shape)}')
        graphs.append(g)
    return graphs


def drop_small_metagraphs(ds, df, rows, min_nodes=MIN_PRETRAIN_NODES):
    """Drop pre-training molecules whose merged meta-graph has fewer than min_nodes nodes."""
    keep = [i for i, r in enumerate(rows) if len(r[1]) >= min_nodes]
    dropped = [i for i, r in enumerate(rows) if len(r[1]) < min_nodes]
    for i in dropped:
        print(f'[{ds}] dropped source_row_id={int(df["source_row_id"].iloc[i])} '
              f'({len(rows[i][1])} nodes): {df["smiles"].iloc[i]}', flush=True)
    if not keep:
        raise RuntimeError(f'{ds}: every molecule was filtered out at min_nodes={min_nodes}')
    print(f'[{ds}] min_nodes={min_nodes}: kept {len(keep)} of {len(rows)} molecules', flush=True)
    return df.iloc[keep].reset_index(drop=True), [rows[i] for i in keep]


def main():
    os.environ.setdefault('HF_HUB_OFFLINE', '0')
    config = load_config()
    out = Path(config['output_dir']) / 'graphs'
    args = sys.argv[1:]
    opt = {'--workers': DEFAULT_WORKERS, '--gpu': 0, '--batch-size': 512}
    for key in list(opt):
        if key in args:
            i = args.index(key); opt[key] = int(args[i + 1]); del args[i:i + 2]
    names = args or list(config['downstream']) + list(config['pretraining'])
    workers, device = opt['--workers'], f"cuda:{opt['--gpu']}" if torch.cuda.is_available() else 'cpu'
    t0 = time.time()

    pretraining = set(config['pretraining'])
    built = {}
    for ds in names:
        df, rows = topologies(ds, config, workers)
        if ds in pretraining:
            df, rows = drop_small_metagraphs(ds, df, rows)
        built[ds] = (df, rows)
        print(f'[{ds}] topology + node SMILES: {len(rows)} molecules, {sum(len(r[1]) for r in rows)} nodes '
              f'({time.time() - t0:.0f}s)', flush=True)

    smiles = sorted({s for _, rows in built.values() for r in rows for s in r[1]})
    index = {s: i for i, s in enumerate(smiles)}
    x548, modes = features_548(smiles, workers)
    print(f'548D: {len(smiles)} unique node SMILES ({time.time() - t0:.0f}s)', flush=True)
    x384, n_trunc = features_384(smiles, device, opt['--batch-size'])
    print(f'384D: {len(smiles)} unique node SMILES, truncated {n_trunc} ({time.time() - t0:.0f}s)', flush=True)
    mode_of = dict(zip(smiles, modes))
    out.mkdir(parents=True, exist_ok=True)

    for ds, (df, rows) in built.items():
        graphs = assemble(ds, rows, index, x548, x384, workers)
        node_smiles = [r[1] for r in rows]
        n_nodes = sum(len(s) for s in node_smiles)
        n_partial = sum(mode_of[s] == nf.PARTIAL_SANITIZE for ns in node_smiles for s in ns)
        meta = {'dataset': ds, 'molecules': len(graphs), 'nodes': n_nodes, 'node_dim': nf.NODE_FEATURE_DIM,
                'rdkit_dim': nf.FEATURE_DIM, 'chemberta_dim': nf.CHEMBERTA_DIM,
                'aggregation': AGGREGATION, 'edge_rule': EDGE_RULE,
                'feature_policy': nf.FEATURE_POLICY,
                'nodes_full_sanitize': n_nodes - n_partial, 'nodes_partial_sanitize': n_partial,
                'chemberta_model': CHEMBERTA_MODEL, 'chemberta_revision': CHEMBERTA_REVISION,
                'chemberta_truncated_unique': int(n_trunc), 'rdkit_version': rdkit.__version__,
                'transformers_version': transformers.__version__, 'torch_version': torch.__version__,
                'pe_types': list(pe.PE_TYPES), 'lap_max_freqs': pe.MAX_FREQS,
                'eigvec_norm': pe.EIGVEC_NORM, 'max_degree': pe.MAX_DEGREE}
        bundle = {f'{ds}_filtered_data': df, f'{ds}_all_graphs': graphs, f'{ds}_node_smiles': node_smiles,
                  f'{ds}_node_atom_sets': [r[3] for r in rows], f'{ds}_node_sources': [r[2] for r in rows],
                  f'{ds}_metadata': meta}
        tmp = out / f'{ds}_graphs.pkl.tmp.{os.getpid()}'
        with open(tmp, 'wb') as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, out / f'{ds}_graphs.pkl')
        print(f'[{ds}] saved {len(graphs)} graphs, {n_nodes} nodes -> {out / f"{ds}_graphs.pkl"} '
              f'({time.time() - t0:.0f}s)', flush=True)
        del graphs, bundle


if __name__ == '__main__':
    main()
