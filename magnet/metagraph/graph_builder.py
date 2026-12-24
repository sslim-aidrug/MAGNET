"""Construct MAGNET meta-graphs with directed overlap weights."""
import copy
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import dense_to_sparse

from .fragmentation import SCHEMES, merge_groups, FragmentationError


def create_atom_fragment_matrix(atom_data, atom_indices, fragments):
    total_atoms = len(atom_data)
    translation_matrix = np.zeros((total_atoms, len(fragments)), dtype=int)

    for frag_idx, indices in enumerate(atom_indices):
        for atom_idx in indices:
            translation_matrix[atom_idx, frag_idx] = 1

    atom_labels = [f"{atom['Atom Symbol']} {atom['Atom Index']}" for atom in atom_data]
    df_translation_matrix = pd.DataFrame(translation_matrix, index=atom_labels, columns=fragments)

    return df_translation_matrix


def index_translation_matrices(graph_data, brics_translation_matrix, jt_translation_matrix, murcko_translation_matrix):
    brics_translation_matrix_index = copy.deepcopy(brics_translation_matrix)
    jt_translation_matrix_index = copy.deepcopy(jt_translation_matrix)
    murcko_translation_matrix_index = copy.deepcopy(murcko_translation_matrix)

    for data in range(len(graph_data)):
        matrices = [
            brics_translation_matrix_index[data],
            jt_translation_matrix_index[data],
            murcko_translation_matrix_index[data]]

        column_counter = 0
        for i, matrix in enumerate(matrices):
            num_columns = matrix.shape[1]
            num_index = range(column_counter, column_counter + num_columns)
            matrix.columns = num_index
            column_counter += num_columns
    return brics_translation_matrix_index, jt_translation_matrix_index, murcko_translation_matrix_index


def calculate_overlap_weights(brics_translation_matrix, jt_translation_matrix, murcko_translation_matrix):
    def compute_adjacency_matrix(matrix_a, matrix_b):
        indices_a = matrix_a.columns.tolist()
        indices_b = matrix_b.columns.tolist()
        indices = indices_a + indices_b

        overlap_matrix = np.dot(matrix_a.T, matrix_b)
        overlap_df = pd.DataFrame(overlap_matrix, index=indices_a, columns=indices_b)

        fragment_atom_a = matrix_a.sum().to_dict()
        fragment_atom_b = matrix_b.sum().to_dict()

        num_a = len(indices_a)
        num_b = len(indices_b)
        total_nodes = num_a + num_b

        adjacency_matrix = np.zeros((total_nodes, total_nodes))
        adjacency_df = pd.DataFrame(adjacency_matrix, index=indices, columns=indices)

        frag_atoms_a_arr = np.array([fragment_atom_a.get(i, 1) for i in indices_a])
        frag_atoms_b_arr = np.array([fragment_atom_b.get(i, 1) for i in indices_b])

        # Normalize each overlap by the size of the source fragment for that direction.
        normalized_a_to_b = overlap_df.values / frag_atoms_a_arr[:, None]  # (num_a, num_b)
        normalized_b_to_a = overlap_df.values.T / frag_atoms_b_arr[:, None]  # (num_b, num_a)

        adjacency_df.iloc[0:num_a, num_a:total_nodes] = normalized_a_to_b
        adjacency_df.iloc[num_a:total_nodes, 0:num_a] = normalized_b_to_a

        return adjacency_df

    brics_jt = compute_adjacency_matrix(brics_translation_matrix, jt_translation_matrix)
    jt_murcko = compute_adjacency_matrix(jt_translation_matrix, murcko_translation_matrix)
    brics_murcko = compute_adjacency_matrix(brics_translation_matrix, murcko_translation_matrix)

    return [brics_jt, jt_murcko, brics_murcko]


def combine_overlap_weights(all_overlap_weights_data):
    brics_jt, jt_murcko, brics_murcko = all_overlap_weights_data

    combined_indices = sorted(set(brics_jt.index).union(set(jt_murcko.index), set(brics_murcko.index)))

    total_nodes = len(combined_indices)
    combined_df = pd.DataFrame(np.zeros((total_nodes, total_nodes)),
                               index=combined_indices, columns=combined_indices)

    for part in (brics_jt, jt_murcko, brics_murcko):
        row_indices = [combined_indices.index(i) for i in part.index]
        col_indices = [combined_indices.index(i) for i in part.columns]
        combined_df.values[np.ix_(row_indices, col_indices)] = part.values

    return combined_df


def build_frag_dict_from_translation_matrices(
        brics_frag_all, jt_frag_all, murcko_frag_all,
        brics_idx_all, jt_idx_all, murcko_idx_all):
    all_frag_dicts = []

    for data in range(len(brics_frag_all)):
        brics_frag = brics_frag_all[data].columns.tolist()
        brics_idx = brics_idx_all[data].columns.tolist()
        tagged_brics = [f"brics_{i}" for i in brics_idx]
        brics_atom_idx = brics_idx_all[data].values.T.tolist()

        frag_dict = {
            tuple(brics_atom_idx[i]): [brics_frag[i], [tagged_brics[i]]]
            for i in range(len(brics_frag))}

        jt_frag = jt_frag_all[data].columns.tolist()
        jt_idx = jt_idx_all[data].columns.tolist()
        tagged_jt = [f"jt_{i}" for i in jt_idx]
        jt_atom_idx = jt_idx_all[data].values.T.tolist()

        for i in range(len(jt_frag)):
            atom_idx_tuple = tuple(jt_atom_idx[i])
            tag = tagged_jt[i]
            if atom_idx_tuple in frag_dict:
                frag_dict[atom_idx_tuple][1].append(tag)
            else:
                frag_dict[atom_idx_tuple] = [jt_frag[i], [tag]]

        murcko_frag = murcko_frag_all[data].columns.tolist()
        murcko_idx = murcko_idx_all[data].columns.tolist()
        tagged_murcko = [f"murcko_{i}" for i in murcko_idx]
        murcko_atom_idx = murcko_idx_all[data].values.T.tolist()

        for i in range(len(murcko_frag)):
            atom_idx_tuple = tuple(murcko_atom_idx[i])
            tag = tagged_murcko[i]
            if atom_idx_tuple in frag_dict:
                frag_dict[atom_idx_tuple][1].append(tag)
            else:
                frag_dict[atom_idx_tuple] = [murcko_frag[i], [tag]]

        all_frag_dicts.append(frag_dict)

    return all_frag_dicts


def merge_node_dictionary(frag_dict):
    node_indices = [
        int(tag.split('_')[-1])
        for _, (_, tagged_list) in frag_dict.items()
        for tag in tagged_list
    ]
    M = max(node_indices)

    new_dict = {}
    next_new_idx = M + 1

    for atom_idx_tuple, (smiles, tagged_list) in frag_dict.items():
        node_idx = [int(tag.split('_')[-1]) for tag in tagged_list]

        if len(tagged_list) == 1:
            key = node_idx[0]
        else:
            key = next_new_idx
            next_new_idx += 1

        new_dict[key] = [smiles, tagged_list]

    sorted_dict = dict(sorted(new_dict.items()))
    return sorted_dict


def change_to_adjacency_matrix_of_combine_overlap_weight(combine_overlap_weight):
    adjacency_matrix = combine_overlap_weight.copy()
    adjacency_matrix.values[adjacency_matrix.values != 0] = 1
    return adjacency_matrix


def create_final_graph(tagged_smiles_dict, weight_df):
    """Directed graph over the merged nodes; build_graph_topology uses it for the node order.

    Each edge keeps the weight of its own direction, w(row -> col) = weight_df.loc[row, col].
    """
    G = nx.DiGraph()
    G.add_nodes_from(tagged_smiles_dict.keys())
    for row in weight_df.index:
        for col in weight_df.columns:
            wt = weight_df.loc[row, col]
            if wt != 0:
                G.add_edge(row, col, weight=wt)
    return G

def merge_weights(combine_all_overlap_weights, dict_list):
    """Directed weight matrix over the merged nodes (index/columns = tagged node keys, sorted).

    For nodes S != T each source fragment s of S contributes the non-zero pre-merge weight from s to the
    fragments of T -- all equal, since T's fragments share one atom set, which is checked -- or 0 when s has
    no cross-view connection to T.  w(S -> T) is the maximum of those contributions, so the target fragment
    count never enters it and the rule is directional: w(S -> T) and w(T -> S) generally differ.  No
    intermediate rounding is applied and self-loops stay 0.
    """
    W = combine_all_overlap_weights
    pos = {idx: i for i, idx in enumerate(W.index)}
    Wv = W.values
    tag_idx = list(dict_list.keys())
    groups = {key: [pos[int(tag.split('_')[-1])] for tag in tagged_list] for key, (_, tagged_list) in dict_list.items()}

    merged = np.zeros((len(tag_idx), len(tag_idx)))
    for a, src in enumerate(tag_idx):
        for b, dst in enumerate(tag_idx):
            if a == b:
                continue  # self-loop
            block = Wv[np.ix_(groups[src], groups[dst])]
            contributions = []
            for s_row, row in zip(groups[src], block):
                nz = row[row != 0]
                if len(nz) and np.any(np.abs(nz - nz[0]) > 1e-12):
                    raise ValueError("pre-merge weights into one merged target disagree "
                                     f"(source={W.index[s_row]}, target_node={dst})")
                contributions.append(nz[0] if len(nz) else 0.0)
            merged[a, b] = np.max(contributions)
    return pd.DataFrame(merged, index=tag_idx, columns=tag_idx)

@dataclass(frozen=True)
class GraphTopology:
    source_row_id: int
    node_keys: tuple           # original tagged node keys, in node order (sorted keys)
    node_atom_sets: tuple      # node -> sorted atom-index tuple
    node_scheme_sets: tuple    # node -> frozenset of schemes merged into the node
    node_members: tuple        # node -> ((scheme, k), ...) with k the index within fragments[scheme]
    tagged_dict: dict          # original tagged_smiles_dict {key: [name, [tags]]}
    weight_df: pd.DataFrame    # final-node weight matrix (merge_weights)
    edge_index: torch.Tensor   # (2, E) long, directed
    edge_attr: torch.Tensor    # (E, 1) float32

    @property
    def num_nodes(self):
        return len(self.node_keys)

    @property
    def num_edges(self):
        return int(self.edge_index.shape[1])


def build_graph_topology(record: dict, fragments: dict) -> GraphTopology:
    """One molecule's meta-graph: fragment atom-index sets -> merged nodes, edge_index and edge_attr."""
    empty = [s for s in SCHEMES if not fragments.get(s)]
    if empty:
        raise ValueError(f"scheme(s) with zero fragments {empty} (source_row_id={record.get('source_row_id')})")
    parent = record["parent_mol"]
    atom_data = record.get("atom_data") or [{"Atom Index": a.GetIdx(), "Atom Symbol": a.GetSymbol()}
                                            for a in parent.GetAtoms()]
    n_atoms = len(atom_data)
    for s in SCHEMES:
        for f in fragments[s]:
            if not f or min(f) < 0 or max(f) >= n_atoms:
                raise ValueError(f"invalid fragment {s} {f} for {n_atoms} atoms")
            if tuple(f) != tuple(sorted(set(f))):
                raise FragmentationError(f"{s}: fragment indices must be sorted and unique: {f}")
    merge_groups(fragments)

    mats = {s: create_atom_fragment_matrix(atom_data, fragments[s], [f"{s}_{k}" for k in range(len(fragments[s]))])
            for s in SCHEMES}
    bx, jx, mx = index_translation_matrices([0], [mats['brics']], [mats['jt']], [mats['murcko']])
    combined = combine_overlap_weights(calculate_overlap_weights(bx[0], jx[0], mx[0]))
    frag_dict = build_frag_dict_from_translation_matrices([mats['brics']], [mats['jt']], [mats['murcko']], bx, jx, mx)[0]
    tagged = merge_node_dictionary(frag_dict)
    for _, (_, tags) in tagged.items():
        schemes = [t.rsplit('_', 1)[0] for t in tags]
        if len(schemes) != len(set(schemes)):
            raise ValueError(f"same-scheme duplicate in merged node: {tags}")
    weight_df = merge_weights(combined, tagged)
    adjacency = change_to_adjacency_matrix_of_combine_overlap_weight(weight_df)
    final_graph = create_final_graph(tagged, weight_df)

    node_keys = tuple(np.sort(list(final_graph.nodes)).tolist())
    if list(node_keys) != list(weight_df.index):
        raise ValueError("node order mismatch between final graph and weight matrix")
    edge_weight_dense = torch.tensor(weight_df.values, dtype=torch.float)
    edge_index, _ = dense_to_sparse(torch.tensor(adjacency.values, dtype=torch.float))
    if edge_index.size(1) > 0:
        src, dst = edge_index[0], edge_index[1]
        edge_attr = edge_weight_dense[src, dst].unsqueeze(-1).float()
    else:
        edge_attr = torch.zeros(0, 1)

    offsets = {'brics': 0, 'jt': len(fragments['brics']), 'murcko': len(fragments['brics']) + len(fragments['jt'])}
    node_members, node_atom_sets, node_scheme_sets = [], [], []
    for key in node_keys:
        tags = tagged[key][1]
        members = tuple((t.rsplit('_', 1)[0], int(t.rsplit('_', 1)[1]) - offsets[t.rsplit('_', 1)[0]]) for t in tags)
        node_members.append(members)
        node_atom_sets.append(tuple(sorted(fragments[members[0][0]][members[0][1]])))
        node_scheme_sets.append(frozenset(s for s, _ in members))

    return GraphTopology(
        source_row_id=record["source_row_id"],
        node_keys=node_keys,
        node_atom_sets=tuple(node_atom_sets),
        node_scheme_sets=tuple(node_scheme_sets),
        node_members=tuple(node_members),
        tagged_dict=tagged,
        weight_df=weight_df,
        edge_index=edge_index.long(),
        edge_attr=edge_attr,
    )
