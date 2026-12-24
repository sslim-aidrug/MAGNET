"""Graph transformer encoder based on GraphGPS (Rampasek et al., 2022).

The encoder combines GATv2 local message passing (Brody et al., 2022) with global self-attention,
Laplacian positional encoding and degree encoding (Ying et al., 2021).

Reference: https://github.com/rampasek/GraphGPS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch


class DegreeEncoder(nn.Module):
    """
    Degree Encoding (Centrality Encoding from Graphormer)
    Embeds in-degree and out-degree as learnable vectors
    """
    def __init__(self, emb_dim, max_degree=100):
        super().__init__()
        self.max_degree = max_degree
        self.in_degree_encoder = nn.Embedding(max_degree + 1, emb_dim)
        self.out_degree_encoder = nn.Embedding(max_degree + 1, emb_dim)

    def forward(self, in_degree, out_degree):
        in_degree = in_degree.clamp(0, self.max_degree)
        out_degree = out_degree.clamp(0, self.max_degree)
        return self.in_degree_encoder(in_degree) + self.out_degree_encoder(out_degree)


class LapPEEncoder(nn.Module):
    """Project Laplacian eigenvectors into the node embedding space.

    FragmentGPS.forward applies random sign flips during training before this projection.
    """
    def __init__(self, pe_dim, emb_dim, num_layers=2):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_dim = pe_dim if i == 0 else emb_dim
            layers.append(nn.Linear(in_dim, emb_dim))
            if i < num_layers - 1:
                layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*layers)

    def forward(self, pe):
        return self.encoder(pe)


class EdgeEncoder(nn.Module):
    """
    Edge Encoder for continuous edge weights
    Projects edge attributes to embedding dimension
    """
    def __init__(self, edge_dim, emb_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(edge_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim)
        )

    def forward(self, edge_attr):
        return self.encoder(edge_attr)


class GPSLayer(nn.Module):
    """One GPS layer: GATv2 local message passing plus global self-attention.

    Rampasek et al., "Recipe for a General, Powerful, Scalable Graph Transformer".
    """
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1,
                 attn_dropout=0.1, local_gnn_type='GATv2', global_model_type='Transformer'):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.local_gnn_type = local_gnn_type
        self.global_model_type = global_model_type

        self.local_model = GATv2Conv(
            hidden_dim, hidden_dim // num_heads,
            heads=num_heads, edge_dim=hidden_dim, concat=True
        )

        if global_model_type == 'Transformer':
            self.self_attn = nn.MultiheadAttention(
                hidden_dim, num_heads,
                dropout=attn_dropout, batch_first=True
            )
        else:
            self.self_attn = None

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        if self.local_model is not None:
            h = self.norm1(x)
            h_local = self.local_model(h, edge_index, edge_attr)
            x = x + self.dropout(h_local)

        if self.self_attn is not None:
            h = self.norm2(x)

            padded, mask = to_dense_batch(h, batch)

            key_padding_mask = ~mask

            h_global, _ = self.self_attn(padded, padded, padded, key_padding_mask=key_padding_mask)

            h_out = h_global[mask]

            x = x + self.dropout(h_out)

        h = self.norm3(x)
        x = x + self.ffn(h)

        return x


class FragmentGPS(nn.Module):
    """GPS encoder over fragment meta-graphs: node/edge/PE encoders, stacked GPS layers, graph pooling."""
    def __init__(
        self,
        node_dim=932,           # 548D RDKit-derived features || 384D ChemBERTa CLS
        hidden_dim=256,
        num_layers=2,
        num_heads=4,
        dropout=0.1,
        attn_dropout=0.1,
        pe_dim=8,               # LapPE dimension
        use_lap_pe=True,
        use_degree=True,
        edge_dim=1,             # overlap weight dim
        output_dim=None,        # None for pretraining (no output head)
        pool='mean',
        local_gnn_type='GATv2',
        global_model_type='Transformer',
        max_degree=100
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_lap_pe = use_lap_pe
        self.use_degree = use_degree
        self.pool = pool

        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        if use_lap_pe:
            self.lap_encoder = LapPEEncoder(pe_dim, hidden_dim)

        if use_degree:
            self.degree_encoder = DegreeEncoder(hidden_dim, max_degree)


        self.edge_encoder = EdgeEncoder(edge_dim, hidden_dim)

        self.layers = nn.ModuleList([
            GPSLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                attn_dropout=attn_dropout,
                local_gnn_type=local_gnn_type,
                global_model_type=global_model_type
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(hidden_dim)

        if output_dim is not None:
            self.output_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim)
            )
        else:
            self.output_head = None

    def forward(self, data):
        """Pooled graph embedding [B, hidden_dim], or [B, output_dim] when an output head is set.

        Use get_node_embeddings() for node-level embeddings.
        """
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr if hasattr(data, 'edge_attr') else None
        batch = data.batch

        h = self.node_encoder(x.float())

        if self.use_lap_pe and hasattr(data, 'pe') and data.pe is not None:
            pe = data.pe.float()
            if self.training:
                sign_flip = torch.randint(0, 2, (pe.size(1),), device=pe.device) * 2 - 1
                pe = pe * sign_flip.unsqueeze(0)
            h = h + self.lap_encoder(pe)

        if self.use_degree:
            if hasattr(data, 'in_degree') and hasattr(data, 'out_degree'):
                h = h + self.degree_encoder(data.in_degree, data.out_degree)


        if edge_attr is not None:
            edge_emb = self.edge_encoder(edge_attr.float())
        else:
            edge_emb = torch.zeros(edge_index.size(1), self.hidden_dim, device=x.device)

        for layer in self.layers:
            h = layer(h, edge_index, edge_emb, batch)

        h = self.final_norm(h)

        if self.pool == 'mean':
            graph_emb = global_mean_pool(h, batch)
        elif self.pool == 'sum':
            graph_emb = global_add_pool(h, batch)
        elif self.pool == 'max':
            graph_emb = global_max_pool(h, batch)
        else:
            raise ValueError(f"Unknown pooling: {self.pool}")

        if self.output_head is not None:
            return self.output_head(graph_emb)

        return graph_emb

    def get_node_embeddings(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr if hasattr(data, 'edge_attr') else None
        batch = data.batch

        h = self.node_encoder(x.float())

        if self.use_lap_pe and hasattr(data, 'pe') and data.pe is not None:
            h = h + self.lap_encoder(data.pe.float())

        if self.use_degree:
            if hasattr(data, 'in_degree') and hasattr(data, 'out_degree'):
                h = h + self.degree_encoder(data.in_degree, data.out_degree)


        if edge_attr is not None:
            edge_emb = self.edge_encoder(edge_attr.float())
        else:
            edge_emb = torch.zeros(edge_index.size(1), self.hidden_dim, device=x.device)

        for layer in self.layers:
            h = layer(h, edge_index, edge_emb, batch)

        h = self.final_norm(h)

        return h


class ProjectionHead(nn.Module):
    """SimCLR-style projection head: Linear - BatchNorm - ReLU - Linear - BatchNorm."""
    def __init__(self, in_dim=256, hidden_dim=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
            nn.BatchNorm1d(out_dim)
        )

    def forward(self, x):
        return self.net(x)
