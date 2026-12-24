"""Prepare filtered molecules and fragment data for MAGNET."""
import pandas as pd

from ..data.datasets import load_dataset, drop_rows, check_alignment
from .fragmentation import SCHEMES, fragment_molecule, merge_groups, MissingSchemeFragments
from .parallel import parallel_map, DEFAULT_WORKERS


def prepare_fragmented_dataset(name, config=None, workers=DEFAULT_WORKERS):
    """Return filtered molecules, records, fragments and exclusions.

    df        : filtered rows indexed from 0 to n - 1.  Graphs, labels, splits and node features use
                this order.  source_row_id identifies the original CSV row.
    records   : the prepared parent mol per row of df
    fragments : {scheme: [atom-index tuples]} per row of df
    removed   : exclusions with their reason (invalid_smiles, downstream_overlap, missing_scheme_fragments)

    A molecule is kept only if all three fragmentation methods -- BRICS, Junction Tree and Murcko --
    yield at least one fragment; molecules failing this condition are recorded in `removed`.
    """
    df, records, removed = load_dataset(name, config=config)
    removed = removed.copy()
    if 'detail' not in removed.columns:
        removed['detail'] = ''

    def fragment_one(pos):
        try:
            fragments = fragment_molecule(records[pos], strict_coverage=False, require_three_schemes=True)
            merge_groups(fragments)          # Reject duplicate atom sets within a single view.
            return fragments, None
        except MissingSchemeFragments as e:
            return None, e.empty_schemes

    drop_positions, excluded, kept = [], [], []
    for pos, (fragments, empty_schemes) in enumerate(parallel_map(fragment_one, len(records), workers)):
        if fragments is None:
            record = records[pos]
            drop_positions.append(pos)
            excluded.append({'source_row_id': record['source_row_id'], 'smiles': record['raw_smiles'],
                             'reason': 'missing_scheme_fragments', 'detail': ','.join(empty_schemes)})
            continue
        kept.append(fragments)

    df, records = drop_rows(df, records, drop_positions)
    check_alignment(df, records)
    if len(kept) != len(records):
        raise ValueError(f"fragments/records length mismatch: {len(kept)} vs {len(records)}")
    for record, fragments in zip(records, kept):
        check_three_schemes(fragments, record['source_row_id'])

    if excluded:
        removed = pd.concat([removed, pd.DataFrame(excluded)], ignore_index=True)
    return df, records, kept, removed


def check_three_schemes(fragments, row_id=None):
    """Every graph must contain fragments of all three schemes (merged nodes count for each member scheme)."""
    if not all(len(fragments[s]) > 0 for s in SCHEMES):
        raise ValueError(f"scheme with zero fragments (source_row_id={row_id})")
    present = {scheme for members in merge_groups(fragments).values() for scheme, _ in members}
    if present != set(SCHEMES):
        raise ValueError(f"schemes present {sorted(present)} != {list(SCHEMES)} (source_row_id={row_id})")
