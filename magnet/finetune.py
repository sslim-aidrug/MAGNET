#!/usr/bin/env python
"""Fine-tune MAGNET for downstream molecular property prediction."""
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import _LRScheduler

from . import hp_defaults as HD
from .common import load_and_check_split, load_pretrained_gps_strict, pretrain_aggregation, predict
from .conf import get_conf
from .features import attach_smiles_inputs, load_frame, load_graphs, whole548
from .gps_model import FragmentGPS

PROTOCOL = 'train_only_val_best_epoch'
FUSION = 'residual_smiles_to_graph'
MODES = ('full', 'cb_frozen')
FROZEN = {'full': (), 'cb_frozen': ('chemberta',)}

class NoamLR(_LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, steps_per_epoch,
                 init_lr, max_lr, final_lr):
        assert len(optimizer.param_groups) == len(warmup_epochs) == len(total_epochs) == \
               len(init_lr) == len(max_lr) == len(final_lr)

        self.num_lrs = len(optimizer.param_groups)
        self.optimizer = optimizer
        self.warmup_epochs = np.array(warmup_epochs)
        self.total_epochs = np.array(total_epochs)
        self.steps_per_epoch = steps_per_epoch
        self.init_lr = np.array(init_lr)
        self.max_lr = np.array(max_lr)
        self.final_lr = np.array(final_lr)

        self.current_step = 0
        self.lr = init_lr.copy() if isinstance(init_lr, list) else list(init_lr)
        self.warmup_steps = (self.warmup_epochs * self.steps_per_epoch).astype(int)
        self.total_steps = self.total_epochs * self.steps_per_epoch
        self.linear_increment = (self.max_lr - self.init_lr) / np.maximum(self.warmup_steps, 1)
        self.exponential_gamma = (self.final_lr / self.max_lr) ** (1 / np.maximum(self.total_steps - self.warmup_steps, 1))

        super(NoamLR, self).__init__(optimizer)

    def get_lr(self):
        return list(self.lr)

    def step(self, current_step=None):
        if current_step is not None:
            self.current_step = current_step
        else:
            self.current_step += 1

        for i in range(self.num_lrs):
            if self.current_step <= self.warmup_steps[i]:
                self.lr[i] = self.init_lr[i] + self.current_step * self.linear_increment[i]
            elif self.current_step <= self.total_steps[i]:
                self.lr[i] = self.max_lr[i] * (self.exponential_gamma[i] ** (self.current_step - self.warmup_steps[i]))
            else:
                self.lr[i] = self.final_lr[i]
            self.optimizer.param_groups[i]['lr'] = self.lr[i]


class GPSForFinetuning(nn.Module):
    """MAGNET fine-tuning model: the pre-trained fragment encoder beside a whole-molecule SMILES view.

    Dimensions of the released model:
      fragment node features   932D  = 548D RDKit-derived features || 384D ChemBERTa CLS
      graph embedding          256D  (GPS hidden dim, mean pooling over the fragment nodes)
      whole-molecule vector    932D  = 548D RDKit-derived features || 384D ChemBERTa CLS of the whole SMILES,
                                       optionally projected to smiles_proj_dim
      fusion                          LayerNorm(graph_emb + molecular_update)
      head input               fused graph embedding concatenated with smiles_emb
                               (256D + (smiles_proj_dim or 932D))
    """

    def __init__(self, node_dim=932, hidden_dim=256, smiles_dim=0, num_layers=2,
                 num_heads=4, dropout=0.1, attn_dropout=0.1, pe_dim=8,
                 use_lap_pe=True, use_degree=True, edge_dim=1,
                 local_gnn_type='GATv2', output_dim=1, task_type='classification',
                 smiles_proj_dim=0, chemberta_model=None, whole_mol_dim=548,
                 chemberta_seq_len=128):
        super().__init__()

        self.smiles_dim = smiles_dim
        self.use_smiles = smiles_dim > 0
        self.smiles_proj_dim = smiles_proj_dim

        self.chemberta = chemberta_model
        self.whole_mol_dim = whole_mol_dim
        self.chemberta_seq_len = chemberta_seq_len

        self.gps = FragmentGPS(
            node_dim=node_dim, hidden_dim=hidden_dim, num_layers=num_layers,
            num_heads=num_heads, dropout=dropout, attn_dropout=attn_dropout,
            pe_dim=pe_dim, use_lap_pe=use_lap_pe, use_degree=use_degree,
            edge_dim=edge_dim, output_dim=None,
            pool='mean', local_gnn_type=local_gnn_type, global_model_type='Transformer'
        )

        if self.use_smiles and smiles_proj_dim > 0:
            self.smiles_projection = nn.Sequential(
                nn.Linear(smiles_dim, smiles_proj_dim),
                nn.LayerNorm(smiles_proj_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            smiles_out_dim = smiles_proj_dim
        else:
            self.smiles_projection = None
            smiles_out_dim = smiles_dim

        if self.use_smiles:
            self.fusion_value = nn.Linear(hidden_dim, hidden_dim)
            self.fusion_output = nn.Linear(hidden_dim, hidden_dim)
            self.fusion_dropout = nn.Dropout(dropout)
            self.fusion_num_groups = num_heads
            self.fusion_ln = nn.LayerNorm(hidden_dim)
            if smiles_out_dim != hidden_dim:
                self.smiles_to_hidden = nn.Linear(smiles_out_dim, hidden_dim)
            else:
                self.smiles_to_hidden = None
            combined_dim = hidden_dim + smiles_out_dim
        else:
            self.fusion_value = None
            combined_dim = hidden_dim

        self.hidden_dim = hidden_dim
        self.head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, data):
        graph_emb = self.gps(data)  # [batch_size, hidden_dim]

        if self.use_smiles:
            if self.chemberta is not None:
                input_ids = data.input_ids
                attention_mask = data.attention_mask
                if input_ids.dim() == 1:
                    input_ids = input_ids.view(-1, self.chemberta_seq_len)
                    attention_mask = attention_mask.view(-1, self.chemberta_seq_len)

                chemberta_out = self.chemberta(
                    input_ids=input_ids.long(),
                    attention_mask=attention_mask.long()
                )
                chemberta_emb = chemberta_out.last_hidden_state[:, 0, :]   # [batch, 384]

                whole_mol_emb = data.whole_mol_emb
                if whole_mol_emb.dim() == 1:
                    whole_mol_emb = whole_mol_emb.view(-1, self.whole_mol_dim)

                smiles_emb = torch.cat([whole_mol_emb, chemberta_emb], dim=1)
            else:
                smiles_emb = data.smiles_emb
                if smiles_emb.dim() == 1:
                    smiles_emb = smiles_emb.view(-1, self.smiles_dim)  # [batch_size, smiles_dim]
            if self.smiles_projection is not None:
                smiles_emb = self.smiles_projection(smiles_emb)  # [batch_size, smiles_proj_dim]

            if self.smiles_to_hidden is not None:
                smiles_hidden = self.smiles_to_hidden(smiles_emb)  # [batch_size, hidden_dim]
            else:
                smiles_hidden = smiles_emb

            values = self.fusion_value(smiles_hidden)  # [batch_size, hidden_dim]

            groups = values.reshape(values.size(0), self.fusion_num_groups, -1)
            groups = groups * self.fusion_dropout(torch.ones_like(groups[..., :1]))
            molecular_update = self.fusion_output(groups.reshape_as(values))

            fused = self.fusion_ln(graph_emb + molecular_update)  # [batch_size, hidden_dim]

            combined = torch.cat([fused, smiles_emb], dim=1)
        else:
            combined = graph_emb

        output = self.head(combined)

        return output


def param_groups(model):
    """(gps, chemberta, head) trainable parameters, in the order AdamW receives them."""
    gps = [p for p in model.gps.parameters() if p.requires_grad]
    chem = [p for p in model.chemberta.parameters() if p.requires_grad]
    head = [p for n, p in model.named_parameters()
            if not n.startswith(('gps.', 'chemberta.')) and p.requires_grad]
    assert len({id(p) for p in gps + chem + head}) == sum(p.requires_grad for p in model.parameters())
    return gps, chem, head


def n_params(model):
    tot = sum(p.numel() for p in model.parameters())
    fusion_head = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(('gps.', 'chemberta.')))
    return {'total': tot, 'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'fusion_head_and_projection': fusion_head}


def pos_weight_of(y_fit, device):
    """Compute positive class weights from training labels."""
    pos = np.nansum(y_fit == 1, axis=0)
    neg = np.nansum(y_fit == 0, axis=0)
    w = np.clip((neg / np.maximum(pos, 1.0)), 1.0, 1e3).astype(np.float32)
    return torch.tensor(w, dtype=torch.float32, device=device)


def apply_mode(model, mode):
    """Freeze the modules of `mode` and verify the result. `model.train()` is wrapped so that the frozen
    modules are put back into eval() every epoch (otherwise their Dropout would be active)."""
    if mode not in MODES:
        raise ValueError(f'unknown ft_mode: {mode} (expected one of {MODES})')
    mods = {'gps': model.gps, 'chemberta': model.chemberta}
    for name in FROZEN[mode]:
        for p in mods[name].parameters():
            p.requires_grad = False
    n = {'gps': sum(p.numel() for p in model.gps.parameters()),
         'chemberta': sum(p.numel() for p in model.chemberta.parameters())}
    head_params = [p for nm, p in model.named_parameters() if not nm.startswith(('gps.', 'chemberta.'))]
    n['head'] = sum(p.numel() for p in head_params)
    tr = {'gps': sum(p.numel() for p in model.gps.parameters() if p.requires_grad),
          'chemberta': sum(p.numel() for p in model.chemberta.parameters() if p.requires_grad),
          'head': sum(p.numel() for p in head_params if p.requires_grad)}
    if FROZEN[mode] and not getattr(model, '_mode_train_wrapped', False):
        _orig_train = model.train

        def _train(mode_flag=True, _o=_orig_train, _m=model, _fz=FROZEN[mode]):
            r = _o(mode_flag)
            if mode_flag:
                for nm in _fz:
                    getattr(_m, nm).eval()
            return r
        model.train = _train
        model._mode_train_wrapped = True
    exp_frozen = set(FROZEN[mode])
    chk = {f'{k}_frozen': (tr[k] == 0) for k in ('gps', 'chemberta')}
    chk['train_wrapped'] = (not FROZEN[mode]) or getattr(model, '_mode_train_wrapped', False)
    chk['head_trainable'] = tr['head'] == n['head'] and n['head'] > 0
    ok = all(chk[f'{k}_frozen'] == (k in exp_frozen) for k in ('gps', 'chemberta')) and chk['head_trainable']
    return {'mode': mode, 'frozen_modules': sorted(exp_frozen), 'params_total': n, 'params_trainable': tr,
            'trainable_fraction': round(sum(tr.values()) / max(sum(n.values()), 1), 6),
            'checks': chk, 'mode_applied_correctly': ok}


def freeze_eval(model, mode):
    mods = {'gps': model.gps, 'chemberta': model.chemberta}
    for name in FROZEN[mode]:
        mods[name].eval()

def build_model(hp, pretrained_path, device, run_seed, skip_pretrain=False, weights_replaced=False):
    """Initialize the model with run_seed and load the pre-trained graph encoder unless skip_pretrain is set."""
    from transformers import AutoModel
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed_all(run_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    chem = AutoModel.from_pretrained(hp['chemberta_model'], revision=hp['chemberta_revision'])
    m = hp['model']
    model = GPSForFinetuning(
        node_dim=m['node_dim'], hidden_dim=m['model_dim'], smiles_dim=hp['smiles_dim'],
        num_layers=m['num_layers'], num_heads=m['num_heads'], dropout=hp['dropout'],
        attn_dropout=hp['attn_dropout'], pe_dim=m['pe_dim'], use_lap_pe=m['use_lap_pe'],
        use_degree=m['use_degree'], edge_dim=m['edge_dim'],
        local_gnn_type=m['local_gnn_type'], output_dim=hp['num_tasks'], task_type=hp['task_type'],
        smiles_proj_dim=hp['smiles_proj_dim'], chemberta_model=chem, whole_mol_dim=548,
        chemberta_seq_len=hp['chemberta_max_len']).to(device)
    if skip_pretrain:
        if not weights_replaced:
            raise ValueError('skip_pretrain is only valid together with weights_replaced=True')
        used = None
    else:
        load_pretrained_gps_strict(model.gps, str(pretrained_path), device)
        used = str(pretrained_path)
        agg = pretrain_aggregation(pretrained_path)          # None when no record is kept beside the weights
        if agg is not None and agg != hp['graph_aggregation']:
            raise ValueError(f'pre-training graph aggregation {agg!r} != fine-tuning bundle '
                             f'{hp["graph_aggregation"]!r}')
        assert all(p.requires_grad for p in model.parameters()), 'all parameters must start trainable'
    return model, used


def optimiser(model, dataset, hp, steps_per_epoch, mode):
    """Configure AdamW and NoamLR for trainable parameter groups.

    max_lr = lr * 0.1, init_lr = lr * 0.01, final_lr = lr * 0.001 for Lipo, otherwise lr * 0.01.
    """
    lr = hp['lr']
    max_lr, init_lr = lr * 0.1, lr * 0.01
    final_lr = lr * 0.001 if dataset.lower() == 'lipo' else lr * 0.01
    gr, cr = hp['gps_lr_ratio'], hp['chemberta_lr_ratio']
    gps_p, chem_p, head_p = param_groups(model)
    groups, init, mx, fin, names = [], [], [], [], []
    if gps_p:
        groups.append({'params': gps_p, 'lr': init_lr * gr})
        init.append(init_lr * gr); mx.append(max_lr * gr); fin.append(final_lr * gr); names.append('gps')
    if chem_p:
        if cr is None:
            raise ValueError('chemberta_lr_ratio is required when the ChemBERTa branch is trainable')
        groups.append({'params': chem_p, 'lr': init_lr * cr})
        init.append(init_lr * cr); mx.append(max_lr * cr); fin.append(final_lr * cr); names.append('chemberta')
    groups.append({'params': head_p, 'lr': init_lr})
    init.append(init_lr); mx.append(max_lr); fin.append(final_lr); names.append('head')
    opt = optim.AdamW(groups, weight_decay=hp['weight_decay'])
    k = len(groups)
    sch = NoamLR(opt, warmup_epochs=[hp['warmup_epochs']] * k, total_epochs=[hp['epochs']] * k,
                 steps_per_epoch=steps_per_epoch, init_lr=init, max_lr=mx, final_lr=fin)
    cfg = {'optimizer': 'AdamW', 'scheduler': 'NoamLR', 'mode': mode, 'base_lr': lr, 'max_lr': max_lr,
           'init_lr': init_lr, 'final_lr': final_lr, 'gps_lr_ratio': gr, 'chemberta_lr_ratio': cr,
           'weight_decay': hp['weight_decay'], 'warmup_epochs': hp['warmup_epochs'],
           'total_epochs': hp['epochs'], 'steps_per_epoch': steps_per_epoch, 'grad_clip': hp['grad_clip'],
           'batch_size': hp['batch_size'], 'param_groups': names, 'n_param_groups': k}
    return opt, sch, cfg

def fit_label_scaler(y_train):
    """Fit a StandardScaler using training-set regression targets."""
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit(np.asarray(y_train, dtype=np.float32).reshape(-1, 1))


def label_cols(df):
    return [c for c in df.columns if c not in ('smiles', 'source_row_id')]


def rows_of(df, idx, labels):
    r = pd.DataFrame({'graph_row': np.asarray(idx, dtype=np.int64),
                      'source_row_id': df['source_row_id'].values[idx],
                      'smiles': df['smiles'].values[idx]})
    y = df[labels].values[idx].astype(float)
    return r, y


class MoleculeDatasetBuilder:
    """Prepare molecular graph inputs and labels for downstream training and evaluation."""

    def __init__(self, hp, need_rows, df, graph_pkl, cache_dir, split_frame=None):
        self.hp, self.cache_dir = hp, Path(cache_dir)
        allr = pd.DataFrame({'graph_row': need_rows, 'source_row_id': df['source_row_id'].values[need_rows],
                             'smiles': df['smiles'].values[need_rows]})
        gs, self.smiles_all, self.meta = load_graphs(graph_pkl, hp['dataset_key'], hp['graph_aggregation'],
                                                     {'need': allr}, split_frame)
        self.by_row = {int(g.sample_row): g for g in gs['need']}

    def make(self, rows_, y):
        """y: (n, T) array of (possibly scaled) labels, or None -> NaN."""
        whole = whole548(self.hp['dataset_key'], self.smiles_all, rows_.graph_row.values, self.cache_dir)
        gs = attach_smiles_inputs([self.by_row[int(r)] for r in rows_.graph_row], whole, list(rows_.smiles),
                                  self.hp['chemberta_model'], self.hp['chemberta_revision'],
                                  max_length=self.hp['chemberta_max_len'])
        T = self.hp['num_tasks']
        for i, g in enumerate(gs):
            v = (np.full(T, np.nan, dtype=np.float32) if y is None else np.asarray(y[i], dtype=np.float32))
            g.y = torch.tensor(v.reshape(1, T), dtype=torch.float)
        return gs

def train_epoch(model, loader, opt, crit, device, sch, task, grad_clip=1.0):
    """Compute weighted binary cross-entropy for classification or Huber loss for regression using observed
    labels only.  Clip the gradient norm to grad_clip (default 1.0) and advance the scheduler after each
    optimizer step."""
    model.train()
    tot = 0.0
    for batch in loader:
        batch = batch.to(device)
        labels = batch.y.float()
        opt.zero_grad()
        logits = model(batch)
        if logits.dim() == 2 and labels.dim() == 1:
            labels = labels.view(*logits.shape)
        elif logits.dim() == 1 and labels.dim() == 2:
            logits = logits.unsqueeze(1)
        mask = ~torch.isnan(labels)
        if mask.sum() == 0:
            continue
        if task == 'classification':
            loss = (crit(logits, torch.nan_to_num(labels, nan=0.0)) * mask).sum() / mask.sum()
        else:
            loss = crit(logits[mask], labels[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        opt.step()
        sch.step()
        tot += float(loss)
    return tot / max(1, len(loader))


@torch.no_grad()
def score_part(model, loader, device, task, dataset, scaler, y_true):
    """Evaluate predictions using observed labels.

    Classification: macro ROC-AUC across tasks containing both positive and negative labels.
    Regression: RMSE in the original target units.
    """
    from sklearn.metrics import roc_auc_score
    p, _ = predict(model, loader, device, task)
    y = np.asarray(y_true, dtype=float)
    if task == 'regression' and scaler is not None:
        p = scaler.inverse_transform(p)
    p = np.asarray(p, dtype=float).reshape(y.shape)
    if task == 'classification':
        vals = []
        for t in range(y.shape[1]):
            m = ~np.isnan(y[:, t])
            if m.sum() < 2 or len(np.unique(y[m, t])) < 2:
                continue
            vals.append(roc_auc_score(y[m, t], p[m, t]))
        if not vals:
            raise ValueError(f'{dataset}: no task with both classes in this part')
        return float(np.mean(vals)), len(vals), p, y
    valid = ~np.isnan(y.reshape(-1))
    if not valid.any():
        raise ValueError(f'{dataset}: no labelled molecule in this part')
    e = p.reshape(-1)[valid] - y.reshape(-1)[valid]
    return float(np.sqrt(np.mean(e ** 2))), y.shape[1], p, y


def remap_legacy_fusion(state, model):
    """Map checkpoint parameters to the current fusion format."""
    if 'cross_attn.in_proj_weight' not in state:
        return state
    d = model.hidden_dim
    w, b_ = state['cross_attn.in_proj_weight'], state['cross_attn.in_proj_bias']
    if w.shape[0] != 3 * d:
        raise RuntimeError(f'cross_attn.in_proj_weight is {tuple(w.shape)}, expected ({3 * d}, {d})')
    out = {k: v for k, v in state.items() if not k.startswith(('cross_attn.', 'cross_attn_ln.'))}
    out['fusion_value.weight'] = w[2 * d:3 * d].clone()
    out['fusion_value.bias'] = b_[2 * d:3 * d].clone()
    out['fusion_output.weight'] = state['cross_attn.out_proj.weight'].clone()
    out['fusion_output.bias'] = state['cross_attn.out_proj.bias'].clone()
    out['fusion_ln.weight'] = state['cross_attn_ln.weight'].clone()
    out['fusion_ln.bias'] = state['cross_attn_ln.bias'].clone()
    return out


def load_finetuned_state(model, state, ft_mode=None):
    """Load a fine-tuned MAGNET checkpoint.

    Complete state dictionaries are supported.  For frozen ChemBERTa models, omitted encoder weights
    can be restored from the configured pretrained model.

    Missing or unexpected parameters outside the supported checkpoint formats raise an error.
    """
    expected_chemberta = {k for k in model.state_dict() if k.startswith('chemberta.')}
    state = remap_legacy_fusion(state, model)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = list(missing)
    bad_missing = [k for k in missing if not k.startswith('chemberta.')]
    if bad_missing or unexpected:
        raise RuntimeError(f'checkpoint does not match the model: missing {bad_missing[:5]}, '
                           f'unexpected {list(unexpected)[:5]}')
    missing_chemberta = {k for k in missing if k.startswith('chemberta.')}
    if not missing_chemberta:
        return {'chemberta_in_checkpoint': True, 'n_missing_chemberta': 0,
                'chemberta_source': 'checkpoint'}
    if ft_mode is not None and ft_mode != 'cb_frozen':
        raise RuntimeError(
            f'checkpoint carries no chemberta.* tensors, which is only valid for a frozen-ChemBERTa run, '
            f'but the configuration says ft_mode={ft_mode!r}')
    if missing_chemberta != expected_chemberta:
        raise RuntimeError(
            f'checkpoint is missing {len(missing_chemberta)} of {len(expected_chemberta)} chemberta.* tensors; '
            f'a frozen-ChemBERTa checkpoint must omit all of them or none. '
            f'First missing: {sorted(missing_chemberta)[:3]}')
    return {'chemberta_in_checkpoint': False, 'n_missing_chemberta': len(missing_chemberta),
            'chemberta_source': 'pinned pretrained revision (frozen during training)'}


def hp_from_args(args):
    return {
        'dataset': args.dataset_name, 'dataset_key': args.dataset_name.lower(),
        'lr': args.lr, 'weight_decay': args.weight_decay, 'dropout': args.dropout,
        'attn_dropout': args.attn_dropout, 'smiles_proj_dim': args.smiles_proj_dim,
        'smiles_dim': args.smiles_dim, 'gps_lr_ratio': args.gps_lr_ratio,
        'chemberta_lr_ratio': args.chemberta_lr_ratio, 'ft_mode': args.ft_mode,
        'epochs': args.epochs, 'patience': args.patience, 'batch_size': args.batch_size,
        'warmup_epochs': args.warmup_epochs, 'grad_clip': args.grad_clip,
        'task_type': args.task_type, 'num_tasks': args.num_tasks,
        'normalize_regression': args.normalize_regression, 'graph_aggregation': args.graph_aggregation,
        'chemberta_model': args.chemberta_model_name, 'chemberta_revision': args.chemberta_revision,
        'chemberta_max_len': args.chemberta_max_len,
        'model': {'node_dim': args.node_dim, 'model_dim': args.model_dim, 'num_layers': args.num_layers,
                  'num_heads': args.num_heads, 'pe_dim': args.pe_dim, 'use_lap_pe': args.use_lap_pe,
                  'use_degree': args.use_degree, 'edge_dim': args.edge_dim,
                  'local_gnn_type': args.local_gnn_type},
    }


class RunLog:
    """Write a line-buffered text log for each dataset and split.

    By default, append each run to the existing log.
    """

    def __init__(self, path, mode='a'):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, mode, buffering=1)

    def __call__(self, line='', echo=True):
        self.fh.write(str(line).rstrip('\n') + '\n')
        if echo:
            print(line, flush=True)

    def banner(self, text):
        self('', echo=False)
        self('=' * 100, echo=False)
        self(f'== {text}', echo=False)
        self('=' * 100, echo=False)

    def close(self):
        self.fh.close()


def run(args, provenance, seed):
    """Train a model and select the best checkpoint based on validation performance."""
    from torch_geometric.loader import DataLoader as PyGDL

    t0 = time.time()
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt_dir) / f'{args.dataset_name}_seed{seed}.pt'
    log_path = Path(args.log_path)
    log = RunLog(log_path, mode='a')
    log.banner(f'{args.dataset_name} / {args.split_type} / seed {seed}   '
               f'[{time.strftime("%F %T")}]')
    hp = hp_from_args(args)
    mode = hp['ft_mode']
    device = torch.device(args.torch_device if torch.cuda.is_available() else 'cpu')

    df, bundle_meta = load_frame(args.graph_pkl, hp['dataset_key'], hp['graph_aggregation'],
                                 args.split_frame or None)
    labels = label_cols(df)
    if len(labels) != hp['num_tasks']:
        raise ValueError(f'{args.dataset_name}: {len(labels)} label columns, config says {hp["num_tasks"]}')
    tr_i, va_i, te_i = load_and_check_split(args.split_npz, len(df), getattr(args, 'split_npz_conflict', ''))
    df = df.copy()
    df.loc[te_i, labels] = np.nan
    test_masked = bool(df.loc[te_i, labels].isna().all().all())
    if not test_masked:
        raise RuntimeError('failed to mask the test labels')
    if set(tr_i) & set(va_i) or set(tr_i) & set(te_i) or set(va_i) & set(te_i):
        raise RuntimeError('train / validation / test overlap')

    need = np.sort(np.concatenate([tr_i, va_i]))
    if set(need.tolist()) & set(te_i.tolist()):
        raise RuntimeError('a test row entered the loaded rows')
    D = MoleculeDatasetBuilder(hp, need, df, args.graph_pkl, args.feature_cache_dir, args.split_frame or None)
    tr_rows, y_tr = rows_of(df, tr_i, labels)
    va_rows, y_va = rows_of(df, va_i, labels)
    task = hp['task_type']

    scaler, y_in = None, y_tr
    if task == 'regression' and hp['normalize_regression']:
        scaler = fit_label_scaler(y_tr)                   # Fit the scaler on training targets only.
        y_in = scaler.transform(y_tr.astype(np.float32).reshape(-1, 1)).reshape(y_tr.shape)

    fit_g = D.make(tr_rows, y_in)
    val_g = D.make(va_rows, None)                          # validation labels stay outside the graphs
    model, ckpt_used = build_model(hp, args.pretrained_path, device, seed)
    mode_audit = apply_mode(model, mode)
    if not mode_audit['mode_applied_correctly']:
        raise RuntimeError(f'ft_mode {mode} not applied correctly: {mode_audit}')
    gen = torch.Generator().manual_seed(seed)
    loader = PyGDL(fit_g, batch_size=hp['batch_size'], shuffle=True, generator=gen)
    val_loader = PyGDL(val_g, batch_size=hp['batch_size'], shuffle=False)
    opt, sch, ocfg = optimiser(model, args.dataset_name, hp, max(1, len(loader)), mode)
    crit = (nn.BCEWithLogitsLoss(pos_weight=pos_weight_of(y_tr, device), reduction='none')
            if task == 'classification' else nn.HuberLoss(delta=1.0))

    cfg = {
        'protocol': PROTOCOL, 'dataset': args.dataset_name, 'split': args.split_type, 'run_seed': seed,
        'ft_mode': mode, 'fusion': FUSION, 'task_type': task, 'num_tasks': hp['num_tasks'],
        'hp': {k: v for k, v in hp.items() if k != 'model'}, 'model': hp['model'],
        'hp_provenance': provenance, 'optimizer': ocfg, 'mode_audit': mode_audit,
        'params': n_params(model),
        'pretrained_checkpoint': ckpt_used,
        'graph_bundle': str(args.graph_pkl),
        'graph_aggregation': bundle_meta.get('aggregation'),
        'split_npz': str(args.split_npz), 'split_seed': int(args.split_seed),
        'n_train': int(len(tr_i)), 'n_val': int(len(va_i)), 'n_test': int(len(te_i)),
        'label_scaling': (None if scaler is None else {'mean': float(scaler.mean_[0]),
                                                       'scale': float(scaler.scale_[0]),
                                                       'fit_on': 'training rows'}),
        'test_labels_masked_in_frame': test_masked, 'test_rows_in_training_loaders': False,
        'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': str(device)},
    }
    cr = 'frozen' if hp['chemberta_lr_ratio'] is None else f"{hp['chemberta_lr_ratio']:g}"
    log(f"mode={mode} lr={hp['lr']:g} proj_dim={hp['smiles_proj_dim']} dropout={hp['dropout']:g} "
        f"weight_decay={hp['weight_decay']:g} gps_lr_ratio={hp['gps_lr_ratio']:g} "
        f"chemberta_lr_ratio={cr} tokens={hp['chemberta_max_len']}", echo=False)
    log(f"epochs={hp['epochs']} batch={hp['batch_size']} warmup={hp['warmup_epochs']} "
        f"patience={hp['patience']} grad_clip={hp['grad_clip']} optimizer=AdamW scheduler=NoamLR "
        f"param_groups={'+'.join(ocfg['param_groups'])}", echo=False)
    log(f"encoder={Path(args.pretrained_path).name} | graph={Path(args.graph_pkl).name} | "
        f"aggregation={cfg['graph_aggregation']} | split={Path(args.split_npz).name}", echo=False)
    log(f'[{args.dataset_name}/{args.split_type}/seed{seed}] mode={mode} lr={hp["lr"]:g} '
        f'pd={hp["smiles_proj_dim"]} dropout={hp["dropout"]} wd={hp["weight_decay"]:g} '
        f'train={len(tr_i)} val={len(va_i)} test={len(te_i)}')
    log('--- Training: training loss and validation metrics ---', echo=False)

    better = (lambda x, y: x < y) if task == 'regression' else (lambda x, y: x > y)
    best = (np.inf if task == 'regression' else -np.inf, 0, None)
    n_epochs, wait = 0, 0
    for ep in range(1, int(hp['epochs']) + 1):
        model.train()
        freeze_eval(model, mode)
        loss = train_epoch(model, loader, opt, crit, device, sch, task, hp['grad_clip'])
        if not np.isfinite(loss):
            raise FloatingPointError(f'non-finite training loss at epoch {ep}')
        v, n_t, _, _ = score_part(model, val_loader, device, task, args.dataset_name, scaler, y_va)
        n_epochs = ep
        if better(v, best[0]):
            best = (v, ep, {k: t.cpu().clone() for k, t in model.state_dict().items()})
            wait = 0
        else:
            wait += 1
        log(f'epoch {ep:03d}  train_loss {loss:.6f}  val_{"rmse" if task == "regression" else "auroc"} '
            f'{v:.6f}  val_tasks {n_t}  lr_head {sch.lr[-1]:.3e}  best {best[0]:.6f} @ {best[1]}',
            echo=(ep % 10 == 0 or ep == 1))
        if wait >= int(hp['patience']):
            log(f'early stop at epoch {ep} (validation patience {hp["patience"]})')
            break
    if best[2] is None:
        raise RuntimeError('no best checkpoint')

    model.load_state_dict({k: t.to(device) for k, t in best[2].items()})
    v_restored, n_t2, _, _ = score_part(model, val_loader, device, task, args.dataset_name, scaler, y_va)
    delta = abs(float(v_restored) - float(best[0]))
    if delta >= 1e-3:
        raise RuntimeError(f'restored best checkpoint scores {v_restored} vs recorded {best[0]}')

    torch.save({'model_state_dict': dict(best[2]), 'best_epoch': int(best[1]),
                'best_val_metric': float(best[0]),
                'val_metric_name': 'rmse' if task == 'regression' else 'auroc',
                'dataset': args.dataset_name, 'split': args.split_type, 'run_seed': seed,
                'ft_mode': mode, 'split_seed': int(args.split_seed),
                'split_indices': {'train': tr_i.tolist(), 'val': va_i.tolist(), 'test': te_i.tolist()},
                'hp': hp}, ckpt_path)
    summary = {'epochs_run': n_epochs, 'best_epoch': int(best[1]), 'best_val_metric': float(best[0]),
               'val_metric_name': 'rmse' if task == 'regression' else 'auroc', 'val_n_tasks': int(n_t2),
               'val_best_restore_delta': delta,
               'checkpoint': str(ckpt_path),
               'time_seconds': round(time.time() - t0, 1)}
    log(f"epochs_run={n_epochs} best_epoch={best[1]} "
        f"best_val_{summary['val_metric_name']}={best[0]:.6f} val_tasks={n_t2} "
        f"restore_delta={delta:.2e}", echo=False)
    log(f"checkpoint={ckpt_path.name} seconds={summary['time_seconds']}", echo=False)
    log(f'[{args.dataset_name}/{args.split_type}/seed{seed}] best validation '
        f'{summary["val_metric_name"]} {best[0]:.4f} @ epoch {best[1]} -> {ckpt_path} '
        f'({summary["time_seconds"]:.0f}s)')
    log.close()
    return {**cfg, **summary, 'log': str(log_path)}


def write_seed_summary(args, rows):
    """Append the across-seed mean +/- SD summary to the dataset log."""
    if not rows:
        return None
    log = RunLog(args.log_path, mode='a')
    name = rows[0]['metric_name']
    log.banner(f'{args.dataset_name} / {args.split_type} : {len(rows)}-seed summary   '
               f'[{time.strftime("%F %T")}]')
    log(f'{"seed":>6s} {"best_epoch":>11s} {"val_" + name:>12s} {"test_" + name:>12s}', echo=False)
    for r in rows:
        te = f"{r['test']:.6f}" if r.get('test') is not None else '-'
        log(f"{r['seed']:>6d} {r['best_epoch']:>11d} {r['val']:>12.6f} {te:>12s}", echo=False)
    out = {'dataset': args.dataset_name, 'split': args.split_type,
           'seeds': [r['seed'] for r in rows], 'n_seeds': len(rows), 'metric': name, 'sd': 'ddof=1'}
    for part in ('val', 'test'):
        vals = [r[part] for r in rows if r.get(part) is not None]
        if not vals:
            continue
        a = np.asarray(vals, dtype=float)
        sd = float(a.std(ddof=1)) if len(a) > 1 else None
        out[part] = {'n': len(a), 'mean': float(a.mean()), 'sd_ddof1': sd,
                     'min': float(a.min()), 'max': float(a.max())}
        label = 'validation' if part == 'val' else 'test      '
        log(f'{label} {name}: mean {a.mean():.6f}'
            + (f'  SD(ddof=1) {sd:.6f}' if sd is not None else '  SD n/a (single seed)')
            + f'  n {len(a)}  min {a.min():.6f}  max {a.max():.6f}', echo=False)
    msg = [f'{args.dataset_name}/{args.split_type}: {len(rows)} seeds']
    for part, label in (('val', 'validation'), ('test', 'TEST')):
        if part in out:
            sd = out[part]['sd_ddof1']
            msg.append(f"{label} {name} {out[part]['mean']:.4f}"
                       + (f" +/- {sd:.4f}" if sd is not None else ''))
    log('\n' + ' | '.join(msg) + f'  -> {args.log_path}')
    log.close()
    return out


def main(argv=None):
    args = get_conf(argv)
    provenance = HD.apply(args)
    seeds = ([int(s) for s in args.seed_list.split(',')] if args.seed_list
             else ([args.seed] if args.seed is not None else [42, 43, 44, 45, 46]))
    rows = []
    for seed in seeds:
        rec = run(args, provenance, seed)
        test = None
        if args.eval_after_train:
            from .evaluate import evaluate_checkpoint
            test = evaluate_checkpoint(args, rec['checkpoint'])['primary']
        rows.append({'seed': seed, 'best_epoch': rec['best_epoch'], 'val': rec['best_val_metric'],
                     'test': test, 'metric_name': rec['val_metric_name']})
    write_seed_summary(args, rows)
    return 0


if __name__ == '__main__':
    sys.exit(main())
