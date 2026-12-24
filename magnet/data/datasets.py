import math
from pathlib import Path

import pandas as pd
import yaml
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

import os

REPO_ROOT = Path(os.environ.get('MAGNET_BASE_DIR', Path(__file__).resolve().parents[2]))
DEFAULT_CONFIG = REPO_ROOT / 'configs' / 'datasets.yaml'
REMOVED_COLUMNS = ['source_row_id', 'smiles', 'reason']


def load_config(path=DEFAULT_CONFIG):
    """Load the dataset configuration and resolve relative paths."""
    with open(path) as f:
        config = yaml.safe_load(f)
    for key in ('raw_dir', 'output_dir'):
        if key in config:
            config[key] = str((REPO_ROOT / config[key]).resolve()) if not Path(config[key]).is_absolute() \
                else config[key]
    return config


def dataset_spec(name, config=None):
    """Spec of one dataset plus 'group' ('downstream' / 'pretraining') and absolute 'csv_path'."""
    config = config or load_config()
    for group in ('downstream', 'pretraining'):
        if name in (config.get(group) or {}):
            spec = dict(config[group][name])
            spec['group'] = group
            spec['csv_path'] = str(Path(config['raw_dir']) / spec['path'])
            return spec
    raise KeyError(f"Unknown dataset '{name}'")


def label_columns(df, spec):
    """Target columns named in the config only; 'all_except_smiles' must match the configured n_labels."""
    labels = spec.get('labels')
    if labels is None:
        return []
    if labels == 'all_except_smiles':
        labels = [c for c in df.columns if c not in ('smiles', 'source_row_id')]
        if 'n_labels' not in spec:
            raise ValueError("labels: all_except_smiles requires n_labels in the config")
        if len(labels) != spec['n_labels']:
            raise ValueError(f"Expected {spec['n_labels']} label columns, found {len(labels)}")
    missing = [c for c in labels if c not in df.columns]
    if missing:
        raise KeyError(f"Label columns not found: {missing}")
    non_numeric = [c for c in labels if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric label columns (metadata?): {non_numeric[:5]}")
    return list(labels)


def canonical_smiles(mol):
    """Canonical isomeric SMILES of a copy with atom-map numbers cleared (the input mol is not modified)."""
    m = Chem.Mol(mol)
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def prepare_parent_mol(raw_smiles, source_row_id):
    """Parse the raw SMILES once; this mol defines the atom numbering for every downstream step."""
    if raw_smiles is None or (isinstance(raw_smiles, float) and math.isnan(raw_smiles)) \
            or not isinstance(raw_smiles, str) or not raw_smiles.strip():
        raise ValueError(f"Empty SMILES: {source_row_id}")
    parent_mol = Chem.MolFromSmiles(raw_smiles)
    if parent_mol is None or parent_mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid molecule: {source_row_id}")
    atom_data = [{"Atom Index": atom.GetIdx(), "Atom Symbol": atom.GetSymbol()} for atom in parent_mol.GetAtoms()]
    return {
        "source_row_id": source_row_id,
        "raw_smiles": raw_smiles,
        "canonical_smiles": canonical_smiles(parent_mol),
        "parent_mol": parent_mol,
        "atom_data": atom_data,
    }


def check_alignment(df, records):
    if len(df) != len(records):
        raise ValueError(f"df/records length mismatch: {len(df)} vs {len(records)}")
    bad = [i for i, (sid, r) in enumerate(zip(df['source_row_id'], records)) if int(sid) != r['source_row_id']]
    if bad:
        raise ValueError(f"source_row_id mismatch at positions {bad[:10]}")
    if list(df.index) != list(range(len(df))):
        raise ValueError("df index is not positional 0..n-1")


def drop_rows(df, records, drop_positions):
    """Remove the same positions from df and records together (keeps positional alignment)."""
    if len(df) != len(records):
        raise ValueError(f"df/records length mismatch: {len(df)} vs {len(records)}")
    drop = set()
    for p in drop_positions:
        if isinstance(p, bool) or int(p) != p:
            raise ValueError(f"Non-integer drop position: {p!r}")
        p = int(p)
        if p < 0 or p >= len(df):
            raise IndexError(f"Drop position {p} out of range 0..{len(df) - 1}")
        drop.add(p)
    keep = [i for i in range(len(df)) if i not in drop]
    return df.iloc[keep].reset_index(drop=True), [records[i] for i in keep]


def downstream_canonical_union(config=None):
    """Canonical SMILES of all downstream molecules (for pre-training overlap removal)."""
    config = config or load_config()
    downstream = config.get('downstream') or {}
    if not downstream:
        raise ValueError("No downstream datasets configured; refusing to build an empty overlap filter")
    out = set()
    for name, spec in downstream.items():
        path = Path(config['raw_dir']) / spec['path']
        if not path.exists():
            raise FileNotFoundError(f"Downstream file for '{name}' not found: {path}")
        df = pd.read_csv(path)
        for s in df[spec.get('smiles_col', 'smiles')]:
            if not isinstance(s, str) or not s.strip():
                continue
            m = Chem.MolFromSmiles(s)
            if m is not None and m.GetNumAtoms() > 0:
                out.add(canonical_smiles(m))
    return out


def remove_downstream_overlap(df, records, union):
    """Drop pre-training molecules whose canonical SMILES appears in a downstream benchmark.
    Returns (df, records, removed_rows)."""
    drop = [i for i, r in enumerate(records) if r['canonical_smiles'] in union]
    removed = [{'source_row_id': records[i]['source_row_id'], 'smiles': records[i]['raw_smiles'],
                'reason': 'downstream_overlap'} for i in drop]
    df, records = drop_rows(df, records, drop)
    return df, records, removed


def load_dataset(name, config=None):
    """Return (df, records, removed).

    df      : kept rows, columns = smiles + configured labels + source_row_id, positional index 0..n-1
    records : prepare_parent_mol(...) per row of df, same order
    removed : dropped rows with source_row_id, smiles, reason ('invalid_smiles' / 'downstream_overlap')
    """
    config = config or load_config()
    spec = dataset_spec(name, config)
    raw = pd.read_csv(spec['csv_path'])
    smiles_col = spec.get('smiles_col', 'smiles')
    if smiles_col not in raw.columns:
        raise KeyError(f"SMILES column '{smiles_col}' not found in {spec['csv_path']}")
    if smiles_col != 'smiles':
        if 'smiles' in raw.columns:
            raise ValueError("Both configured smiles_col and a 'smiles' column exist")
        raw = raw.rename(columns={smiles_col: 'smiles'})
    raw['source_row_id'] = range(len(raw))
    df = raw[['smiles'] + label_columns(raw, spec) + ['source_row_id']]

    records, keep, removed = [], [], []
    for pos, (smiles, row_id) in enumerate(zip(df['smiles'], df['source_row_id'])):
        try:
            records.append(prepare_parent_mol(smiles, int(row_id)))
            keep.append(pos)
        except ValueError:
            removed.append({'source_row_id': int(row_id), 'smiles': smiles, 'reason': 'invalid_smiles'})
    df = df.iloc[keep].reset_index(drop=True)

    if spec['group'] == 'pretraining':
        df, records, overlap = remove_downstream_overlap(df, records, downstream_canonical_union(config))
        removed.extend(overlap)

    check_alignment(df, records)
    return df, records, pd.DataFrame(removed, columns=REMOVED_COLUMNS)
