"""Laplacian positional encoding and in/out degree encoding.

Adapted from GraphGPS: https://github.com/rampasek/GraphGPS
See NOTICE for third-party notices.

Released settings: max_freqs=8, eigvec_norm='L2', max_degree=100.
"""
import numpy as np
import torch
from torch_geometric.utils import get_laplacian, to_scipy_sparse_matrix

PE_TYPES = ('LapPE', 'Degree')
MAX_FREQS = 8
EIGVEC_NORM = 'L2'
MAX_DEGREE = 100


def eigvec_normalizer(EigVecs, EigVals, normalization="L2", eps=1e-12):
    EigVals = EigVals.unsqueeze(0) if EigVals.dim() == 1 else EigVals
    if normalization == "L1":
        denom = EigVecs.norm(p=1, dim=0, keepdim=True)
    elif normalization == "L2":
        denom = EigVecs.norm(p=2, dim=0, keepdim=True)
    elif normalization == "abs-max":
        denom = torch.max(EigVecs.abs(), dim=0, keepdim=True).values
    else:
        raise ValueError(f"Unsupported eigenvector normalization: {normalization}")
    denom[denom < eps] = 1
    return EigVecs / denom


def compute_laplacian_pe(data, max_freqs=MAX_FREQS, eigvec_norm=EIGVEC_NORM):
    num_nodes = data.num_nodes
    edge_index = data.edge_index
    if edge_index.numel() == 0:
        data.pe = torch.zeros(num_nodes, max_freqs)
        data.eigvals_pe = torch.zeros(max_freqs)
        return data
    edge_index_lap, edge_weight = get_laplacian(edge_index, normalization='sym', num_nodes=num_nodes)
    L = to_scipy_sparse_matrix(edge_index_lap, edge_weight, num_nodes)
    EigVals, EigVecs = np.linalg.eigh(L.toarray())          # Propagate eigendecomposition errors to the caller.
    EigVals = torch.from_numpy(EigVals).float()
    EigVecs = torch.from_numpy(EigVecs).float()
    idx = EigVals.argsort()
    EigVals, EigVecs = EigVals[idx], EigVecs[:, idx]
    k = min(max_freqs, num_nodes)
    EigVals, EigVecs = EigVals[:k], EigVecs[:, :k]
    EigVals = EigVals.clamp_min(0)
    EigVecs = eigvec_normalizer(EigVecs, EigVals, normalization=eigvec_norm)
    if k < max_freqs:
        EigVecs = torch.cat([EigVecs, torch.zeros(num_nodes, max_freqs - k)], dim=1)
        EigVals = torch.cat([EigVals, torch.zeros(max_freqs - k)], dim=0)
    data.pe = EigVecs
    data.eigvals_pe = EigVals
    return data


def compute_degree_encoding(data, max_degree=MAX_DEGREE):
    num_nodes = data.num_nodes
    edge_index = data.edge_index
    if edge_index.numel() == 0:
        data.in_degree = torch.zeros(num_nodes, dtype=torch.long)
        data.out_degree = torch.zeros(num_nodes, dtype=torch.long)
        return data
    row, col = edge_index
    in_degree = torch.zeros(num_nodes, dtype=torch.long)
    in_degree.scatter_add_(0, col, torch.ones_like(col, dtype=torch.long))
    out_degree = torch.zeros(num_nodes, dtype=torch.long)
    out_degree.scatter_add_(0, row, torch.ones_like(row, dtype=torch.long))
    data.in_degree = in_degree.clamp(max=max_degree)
    data.out_degree = out_degree.clamp(max=max_degree)
    return data


def compute_posenc_stats(data, pe_types=PE_TYPES, max_freqs=MAX_FREQS, eigvec_norm=EIGVEC_NORM,
                         max_degree=MAX_DEGREE):
    if 'LapPE' in pe_types:
        data = compute_laplacian_pe(data, max_freqs=max_freqs, eigvec_norm=eigvec_norm)
    if 'Degree' in pe_types:
        data = compute_degree_encoding(data, max_degree=max_degree)
    return data
