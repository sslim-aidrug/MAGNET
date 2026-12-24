#!/usr/bin/env python
"""Evaluate trained MAGNET models on held-out test sets."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import hp_defaults as HD
from .common import load_and_check_split, predict
from .conf import get_conf


def load_checkpoint(ckpt_path):
    """Load a fine-tuned MAGNET checkpoint with weights_only=True."""
    try:
        return torch.load(ckpt_path, map_location='cpu', weights_only=True)
    except Exception as e:
        raise ValueError(
            f'{ckpt_path} could not be read with weights_only=True ({type(e).__name__}), and it is not '
            f'retried unsafely. Save a checkpoint with tensors and plain values only -- which is what '
            f'magnet.finetune writes.') from e


HP_DEST = {'lr': 'lr', 'weight_decay': 'weight_decay', 'dropout': 'dropout',
           'attn_dropout': 'attn_dropout', 'smiles_proj_dim': 'smiles_proj_dim',
           'smiles_dim': 'smiles_dim', 'gps_lr_ratio': 'gps_lr_ratio',
           'chemberta_lr_ratio': 'chemberta_lr_ratio', 'ft_mode': 'ft_mode',
           'epochs': 'epochs', 'patience': 'patience', 'batch_size': 'batch_size',
           'warmup_epochs': 'warmup_epochs', 'grad_clip': 'grad_clip',
           'task_type': 'task_type', 'num_tasks': 'num_tasks',
           'normalize_regression': 'normalize_regression',
           'graph_aggregation': 'graph_aggregation',
           'chemberta_model': 'chemberta_model_name',
           'chemberta_revision': 'chemberta_revision',
           'chemberta_max_len': 'chemberta_max_len'}


def hp_with_checkpoint(args, hp, saved, ckpt_path):
    """Rebuild the model with the hyper-parameters recorded in the checkpoint.

    A command-line value that disagrees with the checkpoint raises.  Returns (hp, source).
    """
    ck = saved.get('hp')
    if not isinstance(ck, dict):
        return hp, 'configuration (this checkpoint records no hp)'
    explicit = set(getattr(args, 'explicit', ()) or ())
    out, conflicts = dict(hp), []
    for key, value in ck.items():
        if key not in out:
            continue
        if key == 'model':
            merged = dict(out['model'])
            for mk, mv in (value or {}).items():
                if mk in merged and str(merged[mk]) != str(mv):
                    if mk in explicit:
                        conflicts.append(f'model.{mk}: checkpoint {mv!r} vs '
                                         f'--{mk.replace("_", "-")} {merged[mk]!r}')
                    merged[mk] = mv
            out['model'] = merged
            continue
        if str(out[key]) != str(value):
            if HP_DEST.get(key) in explicit:
                conflicts.append(f'{key}: checkpoint {value!r} vs command line {out[key]!r}')
            out[key] = value
    if conflicts:
        raise ValueError(f'{Path(ckpt_path).name} was trained with different hyper-parameters: '
                         + '; '.join(conflicts))
    return out, 'checkpoint'


def identify_checkpoint(args, saved, mode):
    """Validate checkpoint identity against the metadata the run recorded in it.

    Return (mismatch, info, seed).  The mismatch list records missing metadata and discrepancies with the
    requested run or data split.
    """
    want_ds, want_sp = args.dataset_name, args.split_type
    aliases = {'run_seed': ('run_seed', 'seed')}
    meta = {k: next((saved[a] for a in aliases.get(k, (k,)) if saved.get(a) not in (None, '')), None)
            for k in ('dataset', 'split', 'run_seed', 'ft_mode')}
    mismatch, by_meta, unverified = [], [], []

    missing = [k for k in ('dataset', 'split', 'run_seed', 'ft_mode') if meta[k] is None]
    if missing:
        mismatch.append(f'checkpoint records no {", ".join(missing)}; a checkpoint must identify itself')
    for key, want in (('dataset', want_ds), ('split', want_sp), ('ft_mode', mode)):
        if meta[key] is None:
            unverified.append(key)
        elif str(meta[key]).lower() != str(want).lower():
            mismatch.append(f'{key}: checkpoint metadata {meta[key]!r} vs requested {want!r}')
        else:
            by_meta.append(key)
    seed = int(meta['run_seed']) if meta['run_seed'] is not None else None
    if seed is not None:
        by_meta.append('run_seed')
    else:
        unverified.append('run_seed')

    if args.seed is not None and seed is not None and int(args.seed) != seed:
        mismatch.append(f'run_seed: --seed {int(args.seed)} but this checkpoint is seed {seed}')

    if saved.get('split_seed') != int(args.split_seed):
        mismatch.append(f'split_seed: checkpoint was trained with {saved.get("split_seed")!r} but '
                        f'--split-seed is {int(args.split_seed)}')
    recorded_split = saved.get('split_indices')
    if recorded_split is None:
        mismatch.append('Checkpoint has no split indices')
    else:
        with np.load(args.split_npz, allow_pickle=False) as split:
            for part in ('train', 'val', 'test'):
                if not np.array_equal(np.asarray(recorded_split[part]), np.asarray(split[part]).reshape(-1)):
                    mismatch.append(f'{part} split differs from {Path(args.split_npz).name}')
        if not mismatch:
            by_meta.extend(['split_seed', 'split_indices'])

    info = {'origin': 'user_trained', 'verified_by_metadata': sorted(set(by_meta)),
            'unverified': sorted(set(unverified))}
    return mismatch, info, seed


def all_metrics(P, Y, task):
    """For classification, compute the macro means of ROC-AUC and average precision (auprc) over tasks with
    both positive and negative labels.  For regression, compute RMSE and MAE over all observed targets."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    P = np.asarray(P, dtype=float)
    Y = np.asarray(Y, dtype=float)
    out = {'task_type': task, 'n_rows': int(Y.shape[0]), 'n_tasks_total': int(Y.shape[1])}
    if task == 'classification':
        au, ap, per_task, skipped = [], [], {}, []
        for t in range(Y.shape[1]):
            m = ~np.isnan(Y[:, t])
            if m.sum() < 2 or len(np.unique(Y[m, t])) < 2:
                skipped.append(t)
                continue
            a_ = float(roc_auc_score(Y[m, t], P[m, t]))
            p_ = float(average_precision_score(Y[m, t], P[m, t]))
            au.append(a_); ap.append(p_)
            per_task[str(t)] = {'auroc': a_, 'auprc': p_, 'n_labelled': int(m.sum()),
                                'n_pos': int(np.nansum(Y[m, t]))}
        if not au:
            raise ValueError(
                f'no evaluable classification task: all {Y.shape[1]} task(s) have fewer than 2 labelled '
                f'test molecules or only one class present')
        out.update({'auroc': (float(np.mean(au)) if au else None),
                    'auprc': (float(np.mean(ap)) if ap else None),
                    'primary': (float(np.mean(au)) if au else None), 'primary_name': 'auroc',
                    'n_tasks_scored': len(au), 'n_tasks_skipped': len(skipped),
                    'skipped_tasks': skipped[:20], 'per_task': per_task,
                    'valid_task_rule': 'labelled >= 2 and both classes present',
                    'missing_label_rule': 'NaN labels dropped per task',
                    'average': 'macro over evaluable tasks'})
    else:
        v = ~np.isnan(Y.reshape(-1))
        if not v.any():
            raise ValueError('no labelled test cell: the regression metric cannot be computed')
        e = P.reshape(-1)[v] - Y.reshape(-1)[v]
        out.update({'rmse': float(np.sqrt(np.mean(e ** 2))), 'mae': float(np.mean(np.abs(e))),
                    'primary': float(np.sqrt(np.mean(e ** 2))), 'primary_name': 'rmse',
                    'n_tasks_scored': int(Y.shape[1]), 'n_labelled_cells': int(v.sum()),
                    'missing_label_rule': 'NaN labels dropped', 'average': 'pooled over labelled cells'})
    return out


def evaluate_checkpoint(args, checkpoint):
    """Evaluate a fine-tuned checkpoint on the test split.

    ROC-AUC is computed for tasks containing both positive and negative labels.  Regression
    predictions are evaluated in the original target units using training-set statistics.
    """
    from torch_geometric.loader import DataLoader as PyGDL
    from .features import load_frame
    from .finetune import (MoleculeDatasetBuilder, RunLog, apply_mode, build_model, fit_label_scaler, hp_from_args,
                           label_cols, load_finetuned_state, rows_of)

    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    hp = hp_from_args(args)
    saved = load_checkpoint(ckpt_path)
    hp, hp_source = hp_with_checkpoint(args, hp, saved, ckpt_path)
    task, mode = hp['task_type'], hp['ft_mode']
    mismatch, identity, seed = identify_checkpoint(args, saved, mode)
    if mismatch:
        raise ValueError(f'{ckpt_path} does not belong to this evaluation: ' + '; '.join(mismatch))
    if seed is None:
        raise ValueError(f'{ckpt_path}: the run seed could not be identified')
    device = torch.device(args.torch_device if torch.cuda.is_available() else 'cpu')
    log = RunLog(args.log_path, mode='a')

    df, _ = load_frame(args.graph_pkl, hp['dataset_key'], hp['graph_aggregation'], args.split_frame or None)
    labels = label_cols(df)
    tr_i, va_i, te_i = load_and_check_split(args.split_npz, len(df), getattr(args, 'split_npz_conflict', ''))
    tr_rows, y_tr = rows_of(df, tr_i, labels)
    te_rows, y_te = rows_of(df, te_i, labels)

    scaler = None
    if task == 'regression' and hp['normalize_regression']:
        scaler = fit_label_scaler(y_tr)                    # training rows only, same as during training

    D = MoleculeDatasetBuilder(hp, np.sort(te_i), df, args.graph_pkl, args.feature_cache_dir, args.split_frame or None)
    test_g = D.make(te_rows, None)                         # labels stay outside the graphs
    model, _ = build_model(hp, args.pretrained_path, device, seed, skip_pretrain=True,
                           # Keep the weights from the configured ChemBERTa revision if the frozen encoder is omitted.
                           weights_replaced=True)
    apply_mode(model, mode)
    load_info = load_finetuned_state(model, {k: v.to(device) for k, v in saved['model_state_dict'].items()},
                                     ft_mode=mode)
    model.eval()

    p, _ = predict(model, PyGDL(test_g, batch_size=hp['batch_size'], shuffle=False), device, task)
    if scaler is not None:
        p = scaler.inverse_transform(p)
    p = np.asarray(p, dtype=float).reshape(len(te_rows), hp['num_tasks'])
    metrics = all_metrics(p, y_te, task)

    rec = {'evaluation': 'final test evaluation (once, after training)',
           'dataset': args.dataset_name, 'split': args.split_type, 'run_seed': seed, 'ft_mode': mode,
           'checkpoint': str(ckpt_path),
           'best_epoch': saved.get('best_epoch'),
           'best_val_metric': saved.get('best_val_metric'),
           'val_metric_name': saved.get('val_metric_name'),
           'selected_by': 'best validation epoch (test never used for selection)',
           'checkpoint_load': load_info, 'checkpoint_identity': identity,
           'hyper_parameters_from': hp_source,
           'n_train': int(len(tr_i)), 'n_val': int(len(va_i)), 'n_test': int(len(te_i)),
           'metrics': metrics, 'primary': metrics['primary'], 'primary_name': metrics['primary_name'],
           'label_scaling': (None if scaler is None else {'mean': float(scaler.mean_[0]),
                                                          'scale': float(scaler.scale_[0]),
                                                          'fit_on': 'training rows'}),
           'split_npz': str(args.split_npz), 'split_seed': int(args.split_seed),
           'graph_bundle': str(args.graph_pkl)}
    if task == 'classification':
        detail = (f"auroc={metrics['auroc']:.6f} auprc={metrics['auprc']:.6f} "
                  f"tasks_scored={metrics['n_tasks_scored']} tasks_skipped={metrics['n_tasks_skipped']}")
    else:
        detail = f"rmse={metrics['rmse']:.6f} mae={metrics['mae']:.6f} cells={metrics['n_labelled_cells']}"
    log(f"test {detail} n_test={len(te_i)} best_epoch={saved.get('best_epoch')} "
        f"selected_by=best_validation_epoch chemberta_in_checkpoint="
        f"{load_info['chemberta_in_checkpoint']}",
        echo=False)
    log(f"checkpoint_identity origin={identity['origin']} "
        f"by_metadata={','.join(identity['verified_by_metadata']) or '-'} "
        f"unverified={','.join(identity['unverified']) or '-'} "
        f"hyper_parameters_from={hp_source}", echo=False)
    if scaler is not None:
        log(f"label_scaling mean={scaler.mean_[0]:.6f} scale={scaler.scale_[0]:.6f} "
            f"fit_on=training_rows", echo=False)
    log(f'[{args.dataset_name}/{args.split_type}/seed{seed}] TEST {metrics["primary_name"]} = '
        f'{metrics["primary"]:.4f} (best validation epoch {saved.get("best_epoch")}) '
        f'-> {args.log_path}')
    log.close()
    return rec


def main(argv=None):
    import argparse
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--checkpoint', default='', help='<DATASET>_seed<N>.pt of a finished run')
    known, rest = pre.parse_known_args(argv if argv is not None else sys.argv[1:])
    args = get_conf(rest)
    HD.apply(args)
    if known.checkpoint:
        evaluate_checkpoint(args, known.checkpoint)
        return 0
    seeds = ([int(s) for s in args.seed_list.split(',')] if args.seed_list
             else ([args.seed] if args.seed is not None else [42, 43, 44, 45, 46]))
    from .finetune import write_seed_summary
    out = [evaluate_checkpoint(args, args.ckpt_dir / f'{args.dataset_name}_seed{s}.pt') for s in seeds]
    write_seed_summary(args, [{'seed': r['run_seed'], 'best_epoch': r['best_epoch'] or 0,
                               'val': r['best_val_metric'] if r.get('best_val_metric') is not None
                               else float('nan'), 'test': r['primary'],
                               'metric_name': r['primary_name']} for r in out])
    return 0


if __name__ == '__main__':
    sys.exit(main())
