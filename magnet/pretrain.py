"""MAGNET pre-training on ZINC250K.

Three objectives: graph-graph contrastive learning with node masking, regression on 19 RDKit
descriptors, and SMILES-graph alignment against a frozen ChemBERTa-77M-MTR encoder.
"""

import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader as PyGDataLoader

import pickle
import random
import numpy as np
import sys
from pathlib import Path
from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

import transformers
transformers.logging.set_verbosity_error()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from .conf import get_conf
from .gps_model import FragmentGPS, ProjectionHead


from .conf import CHEMBERTA_MODEL, CHEMBERTA_REVISION, MIN_PRETRAIN_NODES
from .common import numpy_rng_globals


class ChemBERTa2Encoder(nn.Module):
    """ChemBERTa-77M-MTR SMILES encoder with projection head."""

    def __init__(self, model_name=CHEMBERTA_MODEL, revision=CHEMBERTA_REVISION,
                 proj_hidden_dim=256, proj_out_dim=128, freeze_bert=True):
        super().__init__()
        from transformers import AutoTokenizer, AutoModel

        print(f"Loading ChemBERTa-2 model: {model_name}")
        self.revision = revision
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.bert = AutoModel.from_pretrained(model_name, revision=revision)
        self.bert_dim = self.bert.config.hidden_size

        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
            print("ChemBERTa-2 weights frozen")

        self.projection_head = nn.Sequential(
            nn.Linear(self.bert_dim, proj_hidden_dim),
            nn.LayerNorm(proj_hidden_dim),
            nn.ReLU(),
            nn.Linear(proj_hidden_dim, proj_out_dim)
        )
        print(f"ChemBERTa-2 Encoder: {self.bert_dim}D -> {proj_out_dim}D")

    def _cls(self, smiles_list, device):
        inputs = self.tokenizer(smiles_list, return_tensors="pt", padding=True,
                               truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.bert(**inputs)
        return outputs.last_hidden_state[:, 0, :]  # CLS token

    def build_cache(self, smiles_list, device, batch_size=1024):
        """The BERT body is frozen, in eval mode and run under no_grad, so the CLS embedding of a SMILES is
        a constant: computed once (sorted, fixed batches) instead of at every step. The projection head is still
        applied (and trained) at every step."""
        self.bert.eval()
        uniq = sorted(set(smiles_list))
        embs = [self._cls(uniq[i:i + batch_size], device) for i in range(0, len(uniq), batch_size)]
        table = torch.cat(embs, 0)
        if table.shape != (len(uniq), self.bert_dim) or not torch.isfinite(table).all():
            raise ValueError("invalid ChemBERTa CLS cache")
        self.cache_index = {s: i for i, s in enumerate(uniq)}
        self.cache_table = table
        lengths = [len(ids) for ids in self.tokenizer(uniq, add_special_tokens=True)['input_ids']]
        self.n_truncated = sum(n > 512 for n in lengths)
        print(f"ChemBERTa CLS cache: {len(uniq)} SMILES on {table.device} | revision {self.revision} | "
              f"truncated (>512 tokens): {self.n_truncated}")

    def forward(self, smiles_list, device):
        if getattr(self, 'cache_table', None) is not None:
            idx = torch.tensor([self.cache_index[s] for s in smiles_list], device=self.cache_table.device)
            embedding = self.cache_table[idx]
        else:
            embedding = self._cls(smiles_list, device)
        projected = self.projection_head(embedding)
        return projected


class SMILESGraphContrastiveLoss(nn.Module):
    """CLIP-style contrastive loss for SMILES-Graph alignment."""

    def __init__(self, temperature=0.2):
        super().__init__()
        self.temperature = temperature

    def forward(self, smiles_emb, graph_emb):
        smiles_emb = F.normalize(smiles_emb, dim=1)
        graph_emb = F.normalize(graph_emb, dim=1)

        logits = torch.mm(smiles_emb, graph_emb.t()) / self.temperature
        batch_size = smiles_emb.size(0)
        labels = torch.arange(batch_size, device=smiles_emb.device)

        loss_s2g = F.cross_entropy(logits, labels)
        loss_g2s = F.cross_entropy(logits.t(), labels)
        return (loss_s2g + loss_g2s) / 2


def load_pickle(pkl_path):
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)


PROPERTY_NAMES = [
    'MolWt', 'TPSA', 'NumHDonors', 'NumHAcceptors', 'NumRotatableBonds',
    'NumAromaticRings', 'NumAliphaticRings', 'RingCount', 'NumSaturatedRings',
    'HeavyAtomCount', 'NumHeteroatoms', 'FractionCSP3',
    'BertzCT', 'HallKierAlpha',
    'Chi0v', 'Chi1v', 'Kappa1', 'Kappa2',
    'LabuteASA'
]
NUM_PROPERTIES = len(PROPERTY_NAMES)


def compute_rdkit_descriptors(smiles):
    """The 19 raw descriptors of one SMILES as a float32 tensor, in PROPERTY_NAMES order."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    try:
        descriptors = [
            Descriptors.MolWt(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.NumAromaticRings(mol),
            Descriptors.NumAliphaticRings(mol),
            Descriptors.RingCount(mol),
            Descriptors.NumSaturatedRings(mol),
            Descriptors.HeavyAtomCount(mol),
            Descriptors.NumHeteroatoms(mol),
            Descriptors.FractionCSP3(mol),
            Descriptors.BertzCT(mol),
            Descriptors.HallKierAlpha(mol),
            Descriptors.Chi0v(mol),
            Descriptors.Chi1v(mol),
            Descriptors.Kappa1(mol),
            Descriptors.Kappa2(mol),
            Descriptors.LabuteASA(mol),
        ]
        props = torch.tensor(descriptors, dtype=torch.float32)
    except Exception as e:
        raise ValueError(f"RDKit descriptor computation failed for {smiles}: {type(e).__name__}: {e}") from e
    if not torch.isfinite(props).all():
        raise ValueError(f"non-finite RDKit descriptor for {smiles}: {props.tolist()}")
    return props


DESCRIPTOR_CACHE_POLICY = 'rdkit19_raw'


def atomic_torch_save(obj, path):
    """Write to a process-specific temporary file, then atomically replace the destination."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def raw_descriptors(smiles_list, cache_path):
    """Compute and cache raw 19D RDKit molecular descriptors."""
    import rdkit
    key = {'smiles': list(smiles_list), 'n': len(smiles_list),
           'names': list(PROPERTY_NAMES), 'rdkit_version': rdkit.__version__, 'policy': DESCRIPTOR_CACHE_POLICY}
    cache_path = Path(cache_path) if cache_path else None
    if cache_path is not None and cache_path.exists():
        c = torch.load(cache_path, weights_only=True)
        raw = c.get('raw')
        if (c.get('key') == key and isinstance(raw, torch.Tensor)
                and tuple(raw.shape) == (len(smiles_list), NUM_PROPERTIES) and torch.isfinite(raw).all()):
            print(f"RDKit 19D raw descriptors: loaded verified cache {cache_path}")
            return raw
        print(f"RDKit 19D cache {cache_path} invalid (key / shape / non-finite values)")
    if os.environ.get('MAGNET_REQUIRE_DESCRIPTOR_CACHE') == '1':
        raise RuntimeError(f"verified RDKit descriptor cache required (MAGNET_REQUIRE_DESCRIPTOR_CACHE=1): {cache_path}")
    print(f"Computing raw RDKit 19D descriptors for {len(smiles_list)} molecules...")
    import multiprocessing as _mp
    with _mp.get_context('spawn').Pool(int(os.environ.get('MAGNET_DESCRIPTOR_WORKERS', '32'))) as _pool:
        props = _pool.map(compute_rdkit_descriptors, smiles_list, chunksize=1024)
    for i, pr in enumerate(props):
        if pr is None:
            raise ValueError(f"graph {i}: RDKit could not parse {smiles_list[i]}")
    raw = torch.stack(props)
    if raw.shape != (len(smiles_list), NUM_PROPERTIES) or not torch.isfinite(raw).all():
        raise ValueError("invalid raw descriptor table")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_torch_save({'key': key, 'raw': raw}, cache_path)
        print(f"RDKit 19D raw descriptors cached: {cache_path}")
    return raw


class GPSForPretrainingWithProperty(nn.Module):
    """GPS encoder with separate projection heads for graph-graph contrastive learning and SMILES-graph
    alignment, plus a molecular descriptor prediction head."""
    def __init__(
        self,
        node_dim=932,
        hidden_dim=256,
        num_layers=2,
        num_heads=4,
        dropout=0.1,
        attn_dropout=0.1,
        pe_dim=8,
        use_lap_pe=True,
        use_degree=True,
        edge_dim=1,
        local_gnn_type='GATv2',
        proj_hidden_dim=256,
        proj_out_dim=128,
        num_properties=NUM_PROPERTIES
    ):
        super().__init__()

        self.gps = FragmentGPS(
            node_dim=node_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            attn_dropout=attn_dropout,
            pe_dim=pe_dim,
            use_lap_pe=use_lap_pe,
            use_degree=use_degree,
            edge_dim=edge_dim,
            output_dim=None,
            pool='mean',
            local_gnn_type=local_gnn_type,
            global_model_type='Transformer'
        )

        self.projection_head = ProjectionHead(
            in_dim=hidden_dim,
            hidden_dim=proj_hidden_dim,
            out_dim=proj_out_dim
        )

        self.smiles_graph_projection = nn.Sequential(
            nn.Linear(hidden_dim, proj_hidden_dim),
            nn.LayerNorm(proj_hidden_dim),
            nn.ReLU(),
            nn.Linear(proj_hidden_dim, proj_out_dim)
        )

        self.property_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_properties)
        )

        self.hidden_dim = hidden_dim

    def forward(self, data, return_property=False):
        embedding = self.gps(data)
        projected = self.projection_head(embedding)

        if return_property:
            property_pred = self.property_head(embedding)
            return projected, property_pred

        return projected

    def get_embedding(self, data):
        return self.gps(data)

    def get_smiles_graph_projection(self, data):
        embedding = self.gps(data)
        return self.smiles_graph_projection(embedding)

    def predict_property(self, data):
        embedding = self.gps(data)
        return self.property_head(embedding)


class MaskedGraphDataset:
    """Dataset wrapper for contrastive learning with masking augmentation"""
    def __init__(self, dataset, node_mask_ratio=0.2, smiles_list=None, fixed_seed=None):
        self.dataset = dataset
        self.node_mask_ratio = node_mask_ratio
        self.smiles_list = smiles_list  # List of SMILES strings
        self.fixed_seed = fixed_seed

    def __len__(self):
        return len(self.dataset)

    def mask_nodes(self, data, rng=None):
        x = data.x.clone()
        num_nodes = x.size(0)
        p = self.node_mask_ratio
        if not 0 <= p <= 1:
            raise ValueError(f'Invalid node masking ratio: {p}')

        if num_nodes >= 2 and p > 0:
            k = min(num_nodes - 1, max(1, int(p * num_nodes)))
        else:
            k = 0
        if k > 0:
            mask_idx = (rng or random).sample(range(num_nodes), k)
            x[mask_idx] = 0
        data = data.clone()
        data.x = x
        return data

    def __getitem__(self, idx):
        original = self.dataset[idx]
        actual_idx = self.dataset.indices[idx] if hasattr(self.dataset, 'indices') else idx
        rng = random.Random(self.fixed_seed * 1_000_003 + int(actual_idx)) if self.fixed_seed is not None else None
        view1 = self.mask_nodes(original, rng)
        view2 = self.mask_nodes(original, rng)

        smiles = None
        if self.smiles_list is not None:
            smiles = self.smiles_list[actual_idx]

        return original, view1, view2, smiles


def collate_pretrain(batch):
    originals = [item[0] for item in batch]
    view1s = [item[1] for item in batch]
    view2s = [item[2] for item in batch]
    smiles_list = [item[3] for item in batch]
    return (Batch.from_data_list(originals),
            Batch.from_data_list(view1s),
            Batch.from_data_list(view2s),
            smiles_list)


class ContrastiveLoss(nn.Module):
    """InfoNCE contrastive loss (SimCLR-style)"""
    def __init__(self, temperature=0.15):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j):
        batch_size = z_i.size(0)
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        z = torch.cat([z_i, z_j], dim=0)
        sim = torch.mm(z, z.t()) / self.temperature
        labels = torch.cat([torch.arange(batch_size, 2 * batch_size),
                           torch.arange(batch_size)]).to(z.device)
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, float('-inf'))
        return F.cross_entropy(sim, labels)


class PropertyPredictionLoss(nn.Module):
    """MSE loss for property prediction"""
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred, target):
        return self.mse(pred, target)


def train_epoch(model, loader, optimizer, contrastive_loss_fn, property_loss_fn,
                device, epoch, property_weight=0.3,
                smiles_encoder=None, smiles_graph_loss_fn=None, smiles_graph_weight=0.3,
                gg_weight=0.1, clip_params=None):
    """Train for one epoch using graph-graph contrastive learning, descriptor prediction and optional
    SMILES-graph alignment."""
    model.train()
    if smiles_encoder is not None:
        smiles_encoder.train()
        smiles_encoder.bert.eval()   # Keep the frozen ChemBERTa backbone in eval mode while training its projection head.

    total_loss = 0
    total_contrastive = 0
    total_property = 0
    total_smiles_graph = 0
    num_batches = len(loader)

    disable_tqdm = not sys.stdout.isatty()
    pbar = tqdm(loader, desc=f"Epoch {epoch}", disable=disable_tqdm)

    for batch in pbar:
        original, view1, view2, smiles_list = batch
        original = original.to(device)
        view1, view2 = view1.to(device), view2.to(device)

        z1 = model(view1)
        z2 = model(view2)
        contrastive_loss = contrastive_loss_fn(z1, z2)

        property_pred = model.predict_property(original)
        property_target = original.rdkit_props.view(-1, NUM_PROPERTIES).to(device)
        property_loss = property_loss_fn(property_pred, property_target)

        smiles_graph_loss = torch.tensor(0.0, device=device)
        if smiles_encoder is not None and smiles_graph_loss_fn is not None:
            valid_indices = [i for i, s in enumerate(smiles_list) if s is not None]
            if len(valid_indices) > 1:  # Compute the alignment loss only with at least two valid SMILES-graph pairs.
                valid_smiles = [smiles_list[i] for i in valid_indices]

                smiles_emb = smiles_encoder(valid_smiles, device)

                if len(valid_indices) == len(smiles_list):
                    valid_batch = original
                else:
                    valid_graphs = [original[i] for i in valid_indices]
                    valid_batch = Batch.from_data_list(valid_graphs).to(device)
                graph_emb = model.get_smiles_graph_projection(valid_batch)

                smiles_graph_loss = smiles_graph_loss_fn(smiles_emb, graph_emb)

        loss = (gg_weight * contrastive_loss +
                property_weight * property_loss +
                smiles_graph_weight * smiles_graph_loss)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at epoch {epoch}: GG={contrastive_loss.item()} "
                                     f"P={property_loss.item()} SG={smiles_graph_loss.item()}")
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(clip_params if clip_params is not None else model.parameters(),
                                                   max_norm=1.0)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient norm at epoch {epoch}")
        optimizer.step()

        total_loss += loss.item()
        total_contrastive += contrastive_loss.item()
        total_property += property_loss.item()
        total_smiles_graph += smiles_graph_loss.item()

        if not disable_tqdm:
            pbar.set_postfix(loss=f"{loss.item():.4f}",
                           gg=f"{contrastive_loss.item():.4f}",
                           prop=f"{property_loss.item():.4f}",
                           sg=f"{smiles_graph_loss.item():.4f}")

    n = len(loader)
    return total_loss / n, total_contrastive / n, total_property / n, total_smiles_graph / n


@torch.no_grad()
def validate(model, loader, contrastive_loss_fn, property_loss_fn, device, property_weight=0.3,
             smiles_encoder=None, smiles_graph_loss_fn=None, smiles_graph_weight=0.3,
             gg_weight=0.1):
    """Validate with combined loss"""
    model.eval()
    if smiles_encoder is not None:
        smiles_encoder.eval()

    total_loss = 0
    total_contrastive = 0
    total_property = 0
    total_smiles_graph = 0

    for batch in loader:
        original, view1, view2, smiles_list = batch
        original = original.to(device)
        view1, view2 = view1.to(device), view2.to(device)

        z1 = model(view1)
        z2 = model(view2)
        contrastive_loss = contrastive_loss_fn(z1, z2)

        property_pred = model.predict_property(original)
        property_target = original.rdkit_props.view(-1, NUM_PROPERTIES).to(device)
        property_loss = property_loss_fn(property_pred, property_target)

        smiles_graph_loss = torch.tensor(0.0, device=device)
        if smiles_encoder is not None and smiles_graph_loss_fn is not None:
            valid_indices = [i for i, s in enumerate(smiles_list) if s is not None]
            if len(valid_indices) > 1:
                valid_smiles = [smiles_list[i] for i in valid_indices]
                smiles_emb = smiles_encoder(valid_smiles, device)
                if len(valid_indices) == len(smiles_list):
                    valid_batch = original
                else:
                    valid_graphs = [original[i] for i in valid_indices]
                    valid_batch = Batch.from_data_list(valid_graphs).to(device)
                graph_emb = model.get_smiles_graph_projection(valid_batch)
                smiles_graph_loss = smiles_graph_loss_fn(smiles_emb, graph_emb)

        loss = (gg_weight * contrastive_loss +
                property_weight * property_loss +
                smiles_graph_weight * smiles_graph_loss)

        total_loss += loss.item()
        total_contrastive += contrastive_loss.item()
        total_property += property_loss.item()
        total_smiles_graph += smiles_graph_loss.item()

    n = len(loader)
    return total_loss / n, total_contrastive / n, total_property / n, total_smiles_graph / n


def _gps_state(model):
    """Return the graph encoder weights without the pre-training heads."""
    return {k[4:]: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith('gps.')}


def _rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(st):
    random.setstate(st['python']); np.random.set_state(st['numpy']); torch.set_rng_state(st['torch'])
    if st['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st['cuda'])


def pretrain(model, train_loader, valid_loader, optimizer, scheduler,
             contrastive_loss_fn, property_loss_fn, device, epochs, patience,
             save_dir, property_weight=0.3,
             smiles_encoder=None, smiles_graph_loss_fn=None, smiles_graph_weight=0.3,
             gg_weight=0.1, early_stop=False, min_delta=0.0, save_epochs=(25, 50), latest_every=5,
             resume_state=None, train_generator=None, clip_params=None, stop_after=50, run_config=None):
    """Pre-training loop: graph-graph contrastive + descriptor regression + SMILES-graph alignment.

    Writes pretrained_gps.pt (minimum validation loss), pretrained_gps_epoch{E}.pt for E in save_epochs and
    checkpoint_latest.pt for --resume.  The stop_after limit still applies when early_stop=False."""
    import json
    print("=" * 60)
    print("Unified Pretraining: Graph-Graph + Property + SMILES-Graph")
    print(f"Graph-Graph Weight (L_GG): {gg_weight}")
    print(f"Property Weight (L_P)   : {property_weight}")
    print(f"SMILES-Graph Weight (L_SG): {smiles_graph_weight}")
    print(f"Early stopping          : {'on (patience %d)' % patience if early_stop else 'off'} | min_delta {min_delta}")
    print(f"Saved GPS epochs        : {list(save_epochs)} | latest every {latest_every}")
    print("=" * 60)

    best_loss, best_epoch, wait, start = float('inf'), 0, 0, 1
    best_gps_state = None
    history = save_dir / 'pretrain_history.csv'
    header = 'epoch,train,train_gg,train_p,train_sg,valid,valid_gg,valid_p,valid_sg,lr,best\n'
    if resume_state is not None:
        best_loss, best_epoch, wait = resume_state['best_loss'], resume_state['best_epoch'], resume_state['wait']
        start = resume_state['epoch'] + 1
        best_gps_state = resume_state.get('best_gps_state')
        if best_epoch > 0 and best_gps_state is None:
            raise RuntimeError("resume checkpoint has no best_gps_state")
        print(f"Resumed after epoch {resume_state['epoch']} (best {best_loss:.4f} at epoch {best_epoch})")
        if history.exists():
            lines = history.read_text().splitlines(keepends=True)
            kept = [lines[0]] + [l for l in lines[1:] if l.strip() and int(l.split(',')[0]) <= resume_state['epoch']]
            history.write_text(''.join(kept))
        info_path = save_dir / 'best_info.json'
        if info_path.exists():
            info = json.loads(info_path.read_text())
            if info['best_epoch'] > resume_state['epoch'] and (save_dir / 'pretrained_gps.pt').exists():
                aside = save_dir / f"pretrained_gps_lost_best_epoch{info['best_epoch']}.pt"
                os.replace(save_dir / 'pretrained_gps.pt', aside)
                print(f"  best GPS of epoch {info['best_epoch']} (after the resumed epoch) moved to {aside.name}")

        if best_gps_state is not None:
            atomic_torch_save(best_gps_state, save_dir / 'pretrained_gps.pt')
            atomic_write_text(info_path, json.dumps({'best_epoch': best_epoch, 'best_valid_loss': best_loss}))
            back = torch.load(save_dir / 'pretrained_gps.pt', weights_only=True)
            if back.keys() != best_gps_state.keys() or not all(torch.equal(back[k], best_gps_state[k]) for k in back):
                raise RuntimeError("restored pretrained_gps.pt differs from the checkpoint's best_gps_state")
            print(f"  best GPS of epoch {best_epoch} restored from the checkpoint (verified identical)")
    if start == 1:
        history.write_text(header)

    def save_latest(epoch):
        state = {'epoch': epoch, 'run_config': run_config, 'model': model.state_dict(),
                 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(), 'best_loss': best_loss, 'best_epoch': best_epoch,
                 'wait': wait, 'rng': _rng_state(), 'best_gps_state': best_gps_state,
                 'train_generator': train_generator.get_state() if train_generator is not None else None,
                 'smiles_projection_head': (smiles_encoder.projection_head.state_dict()
                                            if smiles_encoder is not None else None)}
        atomic_torch_save(state, save_dir / 'checkpoint_latest.pt')

    epoch = start - 1
    for epoch in range(start, epochs + 1):
        train_loss, train_contr, train_prop, train_sg = train_epoch(
            model, train_loader, optimizer, contrastive_loss_fn, property_loss_fn,
            device, epoch, property_weight,
            smiles_encoder, smiles_graph_loss_fn, smiles_graph_weight,
            gg_weight=gg_weight, clip_params=clip_params
        )
        valid_loss, valid_contr, valid_prop, valid_sg = validate(
            model, valid_loader, contrastive_loss_fn, property_loss_fn,
            device, property_weight,
            smiles_encoder, smiles_graph_loss_fn, smiles_graph_weight,
            gg_weight=gg_weight
        )
        if not all(np.isfinite([train_loss, valid_loss])) or \
                not all(torch.isfinite(p).all() for p in (clip_params if clip_params is not None
                                                          else model.parameters())):
            raise FloatingPointError(f"non-finite loss or parameter after epoch {epoch}")

        scheduler.step()
        lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch:03d} | Train: {train_loss:.4f} (GG:{train_contr:.4f}, P:{train_prop:.4f}, SG:{train_sg:.4f}) | "
              f"Valid: {valid_loss:.4f} (GG:{valid_contr:.4f}, P:{valid_prop:.4f}, SG:{valid_sg:.4f}) | LR: {lr:.2e}")

        improved = valid_loss < best_loss - min_delta
        with open(history, 'a') as f:
            f.write(f"{epoch},{train_loss},{train_contr},{train_prop},{train_sg},{valid_loss},{valid_contr},"
                    f"{valid_prop},{valid_sg},{lr},{int(improved)}\n")
        if improved:
            best_loss, best_epoch, wait = valid_loss, epoch, 0
            best_gps_state = _gps_state(model)
            atomic_torch_save(best_gps_state, save_dir / "pretrained_gps.pt")
            atomic_write_text(save_dir / 'best_info.json',
                              json.dumps({'best_epoch': epoch, 'best_valid_loss': valid_loss}))
            print(f"  -> New best model (valid_loss: {valid_loss:.4f}) saved")
            save_latest(epoch)
        else:
            wait += 1

        if epoch in save_epochs:
            atomic_torch_save(_gps_state(model), save_dir / f"pretrained_gps_epoch{epoch}.pt")
            print(f"  -> Saved intermediate checkpoint: epoch {epoch}")
        if epoch % latest_every == 0:
            save_latest(epoch)
        if early_stop and wait >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
        if stop_after and epoch >= stop_after:
            print(f"Reached --stop-after-epoch {stop_after}; stopping at epoch {epoch}")
            break

    save_latest(epoch)
    print(f"\nPretrained GPS (best SSL validation loss) : {save_dir / 'pretrained_gps.pt'}")
    print(f"Best valid loss: {best_loss:.4f} at epoch {best_epoch} | last epoch {epoch}")
    return model


def main():
    args = get_conf()
    device = torch.device(args.torch_device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    random.seed(args.seeds)
    np.random.seed(args.seeds)
    torch.manual_seed(args.seeds)
    torch.cuda.manual_seed_all(args.seeds)

    property_weight = args.property_weight

    print(f"\nLoading pretraining data from: {args.pre_graph_pkl}")
    pre_data = load_pickle(args.pre_graph_pkl)
    pre_graphs = pre_data["zinc250k_all_graphs"]
    print(f"Total graphs: {len(pre_graphs)}")
    bundle_min_nodes = min(int(g.x.size(0)) for g in pre_graphs)
    if bundle_min_nodes < MIN_PRETRAIN_NODES:
        too_small = [i for i, g in enumerate(pre_graphs) if g.x.size(0) < MIN_PRETRAIN_NODES]
        raise ValueError(f"Found {len(too_small)} pre-training graphs with fewer than "
                         f"{MIN_PRETRAIN_NODES} fragment nodes (first rows {too_small[:5]}); "
                         f"rebuild the bundle with MIN_PRETRAIN_NODES >= {MIN_PRETRAIN_NODES}")
    meta_agg = (pre_data.get('zinc250k_metadata') or {}).get('aggregation')
    print(f"Graph aggregation: {meta_agg}")
    if meta_agg is not None and meta_agg != args.graph_aggregation:
        raise ValueError(f"Graph aggregation mismatch: expected {args.graph_aggregation!r}, "
                         f"got {meta_agg!r}")

    smiles_list = None
    for key in pre_data.keys():
        if 'filtered_data' in key:
            filtered_data = pre_data[key]
            if hasattr(filtered_data, 'columns') and 'smiles' in filtered_data.columns:
                smiles_list = filtered_data['smiles'].tolist()
                print(f"Loaded {len(smiles_list)} SMILES from {key}")
            break

    if smiles_list is None or len(smiles_list) != len(pre_graphs):
        raise ValueError("filtered_data SMILES missing or not aligned with the graphs")
    if args.limit_graphs:
        pre_graphs, smiles_list = pre_graphs[:args.limit_graphs], smiles_list[:args.limit_graphs]
        print(f"--limit-graphs: using the first {len(pre_graphs)} graphs")

    save_dir = Path(args.pretrain_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    raw = raw_descriptors(smiles_list, args.desc_cache or None)
    n_valid = int(0.1 * len(pre_graphs))
    n_train = len(pre_graphs) - n_valid
    pre_train, pre_valid = torch.utils.data.random_split(
        pre_graphs, [n_train, n_valid],
        generator=torch.Generator().manual_seed(args.seeds)
    )
    print(f"Train: {len(pre_train)}, Valid: {len(pre_valid)}")
    train_idx = torch.tensor(pre_train.indices)
    mean = raw[train_idx].mean(dim=0)
    std = raw[train_idx].std(dim=0) + 1e-8
    normed = (raw - mean) / std
    for i, g in enumerate(pre_graphs):
        g.rdkit_props = normed[i]
    atomic_torch_save({'mean': mean, 'std': std, 'fit_on': 'train_split', 'n_train': n_train, 'seed': args.seeds,
                'names': list(PROPERTY_NAMES)}, save_dir / "rdkit_norm_stats.pt")

    train_dataset = MaskedGraphDataset(pre_train, node_mask_ratio=args.node_mask_ratio,
                                       smiles_list=smiles_list)
    valid_dataset = MaskedGraphDataset(pre_valid, node_mask_ratio=args.node_mask_ratio,
                                       smiles_list=smiles_list,
                                       fixed_seed=args.seeds)      # fixed validation views

    n_workers = int(args.loader_workers)
    prefetch = int(os.environ.get('MAGNET_PREFETCH_FACTOR', '4'))
    train_generator = torch.Generator().manual_seed(args.seeds)     # seeded shuffling (restored on resume)
    train_loader = PyGDataLoader(train_dataset, batch_size=args.pre_batch_size,
                                  shuffle=True, collate_fn=collate_pretrain, num_workers=n_workers,
                                  pin_memory=True, persistent_workers=False, prefetch_factor=prefetch,
                                  generator=train_generator)
    valid_loader = PyGDataLoader(valid_dataset, batch_size=args.pre_batch_size,
                                  shuffle=False, collate_fn=collate_pretrain, num_workers=max(n_workers // 4, 2),
                                  pin_memory=True, persistent_workers=False, prefetch_factor=prefetch)

    model = GPSForPretrainingWithProperty(
        node_dim=args.node_dim,
        hidden_dim=args.model_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        attn_dropout=args.attn_dropout,
        pe_dim=args.pe_dim,
        use_lap_pe=args.use_lap_pe,
        use_degree=args.use_degree,
        edge_dim=args.edge_dim,
        local_gnn_type=args.local_gnn_type,
        proj_hidden_dim=args.proj_hidden_dim,
        proj_out_dim=args.proj_out_dim,
        num_properties=NUM_PROPERTIES
    ).to(device)

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Properties: {NUM_PROPERTIES} ({PROPERTY_NAMES})")

    smiles_graph_weight = args.smiles_graph_weight
    smiles_graph_temperature = args.smiles_graph_temperature

    smiles_encoder = None
    smiles_graph_loss_fn = None
    if smiles_list is not None:
        print(f"\nInitializing ChemBERTa-2 encoder for SMILES-Graph contrastive...")
        smiles_encoder = ChemBERTa2Encoder(
            model_name=args.chemberta_model_name,
            revision=args.chemberta_revision,
            proj_hidden_dim=args.proj_hidden_dim,
            proj_out_dim=args.proj_out_dim,
            freeze_bert=True
        ).to(device)
        smiles_graph_loss_fn = SMILESGraphContrastiveLoss(temperature=smiles_graph_temperature)
        print(f"SMILES-Graph Weight: {smiles_graph_weight}, Temperature: {smiles_graph_temperature}")
        smiles_encoder.build_cache(smiles_list, device)
    all_params = list(model.parameters())
    if smiles_encoder is not None:
        all_params += list(smiles_encoder.projection_head.parameters())

    optimizer = optim.AdamW(all_params, lr=args.pre_lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.pre_epochs, eta_min=1e-6)
    contrastive_loss_fn = ContrastiveLoss(temperature=args.temperature)
    property_loss_fn = PropertyPredictionLoss()

    run_config = {   # Check these settings against the checkpoint when resuming training.
        'seed': args.seeds,
        'graphs_smiles': list(smiles_list),
        'n_graphs': len(pre_graphs),
        'train_indices': list(map(int, pre_train.indices)),
        'descriptor_policy': DESCRIPTOR_CACHE_POLICY, 'descriptor_norm': 'train_split',
        'hparams': {k: getattr(args, k) for k in (
            'node_dim', 'model_dim', 'num_layers', 'num_heads', 'dropout', 'attn_dropout', 'pe_dim', 'use_lap_pe',
            'use_degree', 'edge_dim', 'local_gnn_type', 'proj_hidden_dim', 'proj_out_dim', 'pre_lr',
            'pre_batch_size', 'pre_epochs', 'node_mask_ratio', 'temperature', 'smiles_graph_temperature',
            'gg_weight', 'property_weight', 'smiles_graph_weight', 'pre_min_delta', 'early_stop',
            'pre_patience')},
        'chemberta_revision': args.chemberta_revision,
        'graph_aggregation': args.graph_aggregation,
        'node_mask_policy': 'floor_min_one',
        'min_masked_nodes': 1,
        'preserve_unmasked_node': True,
        'min_pretrain_nodes': MIN_PRETRAIN_NODES,
        'graph_bundle_min_pretrain_nodes': bundle_min_nodes,
    }

    resume_state = None
    if args.resume:      # full training state
        with torch.serialization.safe_globals(numpy_rng_globals()):
            resume_state = torch.load(args.resume, map_location='cpu', weights_only=True)
        saved = resume_state.get('run_config')
        if saved is None:
            raise ValueError("The resume checkpoint does not contain the required training "
                             "configuration.")
        bad = [k for k in run_config if saved.get(k) != run_config[k]]
        if bad:
            raise ValueError(f"Resume checkpoint configuration mismatch: {bad}")
        model.load_state_dict(resume_state['model'])
        optimizer.load_state_dict(resume_state['optimizer'])
        scheduler.load_state_dict(resume_state['scheduler'])
        if smiles_encoder is not None:
            smiles_encoder.projection_head.load_state_dict(resume_state['smiles_projection_head'])
        _set_rng_state(resume_state['rng'])
        if resume_state.get('train_generator') is not None:
            train_generator.set_state(resume_state['train_generator'])

    model = pretrain(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        contrastive_loss_fn=contrastive_loss_fn,
        property_loss_fn=property_loss_fn,
        device=device,
        epochs=args.pre_epochs,
        patience=args.pre_patience,
        save_dir=save_dir,
        property_weight=property_weight,
        smiles_encoder=smiles_encoder,
        smiles_graph_loss_fn=smiles_graph_loss_fn,
        smiles_graph_weight=smiles_graph_weight,
        gg_weight=args.gg_weight,
        early_stop=bool(args.early_stop),
        min_delta=args.pre_min_delta,
        save_epochs=tuple(args.save_epochs),
        latest_every=args.latest_every,
        resume_state=resume_state,
        train_generator=train_generator,
        clip_params=all_params,
        stop_after=args.stop_after_epoch,
        run_config=run_config
    )

    sidecar = {k: v for k, v in run_config.items()
               if k not in ('graphs_smiles', 'train_indices')}
    sidecar['_comment'] = ('Configuration of the pre-training run that wrote the checkpoints in this '
                           'directory.')
    written = sorted(int(f.stem.rsplit('epoch', 1)[-1])
                     for f in save_dir.glob('pretrained_gps_epoch*.pt'))
    sidecar['saved_epoch'] = written[-1] if written else None
    sidecar['saved_epochs'] = written
    sidecar['scheduler_t_max'] = int(args.pre_epochs)
    sidecar['smiles_graph_temperature'] = float(args.smiles_graph_temperature)
    (save_dir / 'pretrain_run_config.json').write_text(json.dumps(sidecar, indent=2) + '\n')

    print("\n" + "=" * 60)
    print("Pretraining completed!")
    print(f"Run configuration: {save_dir / 'pretrain_run_config.json'}")
    print(f"Model saved to: {save_dir / 'pretrained_gps.pt'}")
    print("=" * 60)


if __name__ == '__main__':
    main()
