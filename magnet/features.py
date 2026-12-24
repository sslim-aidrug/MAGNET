"""Load molecular records in the order used by the graph bundle."""
import numpy as np
import torch

from .common import load_graph_bundle, whole_molecule_548d

GRAPH_INPUT_KEYS = ('x', 'edge_index', 'edge_attr', 'pe', 'in_degree', 'out_degree')


def copy_graph_inputs(source_graph, row):
    """Copy graph input tensors without labels."""
    from torch_geometric.data import Data
    fields = {}
    for name in GRAPH_INPUT_KEYS:
        value = getattr(source_graph, name, None)
        if value is not None:
            fields[name] = value.detach().clone()
    if 'x' not in fields or 'edge_index' not in fields:
        raise ValueError('Missing graph input')
    graph = Data(**fields)
    graph.sample_row = torch.tensor([int(row)], dtype=torch.long)
    return graph


def load_frame(graph_pkl, dataset, aggregation, split_frame=None):
    """The bundle's filtered_data frame: row k is graph k and is the row split index k refers to.
    This is the single source of the row space and of the label columns; no separate CSV is needed."""
    df, _, meta = load_graph_bundle(graph_pkl, dataset, aggregation, split_frame)
    return df, meta


def load_graphs(graph_pkl, dataset, aggregation, parts, split_frame=None):
    """Load graph inputs for the requested molecular rows.

    Returns graph copies, SMILES and bundle metadata.  Labels are excluded from the copied graph
    inputs.
    """
    df, graphs, meta = load_graph_bundle(graph_pkl, dataset, aggregation, split_frame)
    if meta['aggregation'] != aggregation:
        raise ValueError(f"bundle aggregation {meta['aggregation']!r} != {aggregation!r}")
    smiles = list(df['smiles'])
    srcid = df['source_row_id'].to_numpy()
    del df
    out = {}
    for name, r in parts.items():
        rows = r.graph_row.values
        if not (srcid[rows] == r.source_row_id.values).all():
            raise ValueError(f'{name}: source_row_id does not match the bundle rows')
        if [smiles[i] for i in rows] != list(r.smiles):
            raise ValueError(f'{name}: SMILES does not match the bundle rows')
        out[name] = [copy_graph_inputs(graphs[i], i) for i in rows]
    return out, smiles, meta


def whole548(dataset, smiles_all, rows, cache_dir):
    """Return 548-dimensional molecular features for the selected rows.

    The cache key includes the full list of filtered SMILES.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb = whole_molecule_548d(smiles_all, cache_dir / f'{dataset}_whole_548d.pt')
    return emb[np.asarray(rows)].numpy().astype(np.float32)


def attach_smiles_inputs(graphs, whole, smiles, model_name, revision, max_length=128):
    """Attach 548-dimensional whole-molecule features, token IDs and attention masks to each graph.

    The model computes the 384-dimensional ChemBERTa CLS embedding during the forward pass, allowing
    ChemBERTa to be fine-tuned in full mode.
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    out = []
    for g, w, s in zip(graphs, whole, smiles):
        g = g.clone()
        g.whole_mol_emb = torch.as_tensor(w).view(1, -1)
        t = tok(s, return_tensors='pt', padding='max_length', truncation=True, max_length=max_length)
        g.input_ids, g.attention_mask = t['input_ids'], t['attention_mask']
        out.append(g)
    return out
