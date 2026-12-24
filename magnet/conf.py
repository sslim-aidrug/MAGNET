"""Command-line options and project-relative paths for MAGNET.

Per-dataset fine-tuning hyper-parameters come from configs/downstream_defaults.yaml
via magnet.hp_defaults.
"""
import argparse
import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get('MAGNET_BASE_DIR', Path(__file__).resolve().parents[1]))

CHEMBERTA_MODEL = 'DeepChem/ChemBERTa-77M-MTR'
CHEMBERTA_REVISION = '66b895cab8adebea0cb59a8effa66b2020f204ca'

GRAPH_AGGREGATION = 'max'

MIN_PRETRAIN_NODES = 2


def _add_general(p):
    g = p.add_argument_group('General')
    g.add_argument('--dataset', '--dataset-name', dest='dataset_name', type=str, default='BBBP',
                   help='dataset name (BBBP BACE HIV SIDER ClinTox Tox21 ToxCast ESOL FreeSolv Lipo)')
    g.add_argument('--base-dir', type=str, default=str(REPO_ROOT), help='project root')
    g.add_argument('--gpu', type=int, default=0)
    g.add_argument('--device', type=str, default='', help='e.g. cuda:0 (overrides --gpu)')


def _add_data(p):
    g = p.add_argument_group('Data and splits')
    g.add_argument('--split-type', type=str, default='random', choices=['random', 'scaffold'])
    g.add_argument('--split-seed', type=int, default=42, help='Split seed')
    g.add_argument('--split-size', type=float, nargs=3, default=[0.8, 0.1, 0.1])
    g.add_argument('--no-balanced', action='store_true', default=False)
    g.add_argument('--no-stratify', action='store_true', default=False)
    g.add_argument('--sort', action='store_true', default=True)
    g.add_argument('--task-type', type=str, default=None, choices=['classification', 'regression'])
    g.add_argument('--split-save-dir', type=str, default=None)
    g.add_argument('--split-frame', type=str, default='',
                   help='Optional CSV for validating preprocessed molecular ordering.')


def _add_graph(p):
    g = p.add_argument_group('Graph construction and encodings')
    g.add_argument('--graph-pkl', type=str, default='', help='custom graph bundle path')
    g.add_argument('--pre-graph-pkl', type=str, default='', help='pre-training graph bundle (.pkl)')
    g.add_argument('--feature-cache-dir', type=str, default='', help='whole-molecule 548D / token cache dir')
    g.add_argument('--pe-dim', type=int, default=8, help='Laplacian PE dim')
    g.add_argument('--use-lap-pe', type=int, default=1)
    g.add_argument('--use-degree', type=int, default=1)


def _add_model(p):
    g = p.add_argument_group('Model architecture')
    g.add_argument('--node-dim', type=int, default=932, help='node feature dim (548D RDKit-derived features + 384D ChemBERTa)')
    g.add_argument('--edge-dim', type=int, default=1, help='edge feature dim (overlap weight)')
    g.add_argument('--model-dim', type=int, default=256, help='hidden dim')
    g.add_argument('--num-layers', type=int, default=2, help='number of GPS layers')
    g.add_argument('--num-heads', type=int, default=4, help='attention heads')
    g.add_argument('--dropout', type=float, default=0.1, help='dropout')
    g.add_argument('--attn-dropout', type=float, default=0.1, help='attention dropout')
    g.add_argument('--local-gnn-type', type=str, default='GATv2', choices=['GATv2'])
    g.add_argument('--smiles-feature-type', type=str, default='concat_all', choices=['concat_all'],
                   help='548D whole-molecule RDKit-derived features + 384D live ChemBERTa CLS = 932D')
    g.add_argument('--chemberta-model-name', type=str, default=CHEMBERTA_MODEL)
    g.add_argument('--chemberta-revision', type=str, default=CHEMBERTA_REVISION)
    g.add_argument('--chemberta-max-len', type=int, default=128)


def _add_pretraining(p):
    g = p.add_argument_group('Pre-training')
    g.add_argument('--pre-lr', type=float, default=4e-4, help='Pre-training learning rate')
    g.add_argument('--pre-batch-size', type=int, default=256, help='Pre-training batch size')
    g.add_argument('--pre-epochs', type=int, default=100,
                   help='Cosine annealing scheduler horizon (T_max)')
    g.add_argument('--temperature', type=float, default=0.15, help='graph-graph contrastive temperature')
    g.add_argument('--smiles-graph-temperature', type=float, default=0.2,
                   help='SMILES-graph contrastive temperature')
    g.add_argument('--node-mask-ratio', type=float, default=0.2, help='Node masking ratio')
    g.add_argument('--gg-weight', type=float, default=0.1, help='Graph-graph contrastive loss weight')
    g.add_argument('--property-weight', type=float, default=0.3, help='Descriptor prediction loss weight')
    g.add_argument('--smiles-graph-weight', type=float, default=0.3, help='SMILES-graph contrastive loss weight')
    g.add_argument('--proj-hidden-dim', type=int, default=256)
    g.add_argument('--proj-out-dim', type=int, default=128)
    g.add_argument('--pre-patience', type=int, default=10, help='Early stopping patience')
    g.add_argument('--pre-min-delta', type=float, default=0.0, help='Early stopping minimum improvement')
    g.add_argument('--early-stop', type=int, default=0,
                   help='Enable early stopping')
    g.add_argument('--stop-after-epoch', type=int, default=50, help='Final pre-training epoch')
    g.add_argument('--save-epochs', type=int, nargs='*', default=[25, 50],
                   help='Epochs whose GPS weights are saved')
    g.add_argument('--latest-every', type=int, default=5)
    g.add_argument('--resume', type=str, default='', help='checkpoint_latest.pt to resume from')
    g.add_argument('--desc-cache', type=str, default='', help='raw RDKit 19D descriptor cache (.pt)')
    g.add_argument('--limit-graphs', type=int, default=0,
                   help='pre-train on the first N graphs only (smoke test; 0 = the whole corpus)')
    g.add_argument('--loader-workers', type=int, default=16,
                   help='pre-training DataLoader workers; MAGNET_LOADER_WORKERS overrides it unless you '
                        'pass this option explicitly')


def _add_finetuning(p):
    g = p.add_argument_group('Fine-tuning')
    g.add_argument('--ft-mode', type=str, default=None, choices=['full', 'cb_frozen'],
                   help="'full' = fine-tune GPS + ChemBERTa + head; 'cb_frozen' = ChemBERTa frozen (paper "
                        "'Frozen' mode)")
    g.add_argument('--smiles-proj-dim', type=int, default=None,
                   help='project the 932D molecule vector to this dim before fusion (0 = no projection)')
    g.add_argument('--seed', '--seeds', dest='seed', type=int, default=None, help='one training run seed')
    g.add_argument('--seed-list', type=str, default='', help='comma-separated training seeds')
    g.add_argument('--eval-after-train', type=int, default=1,
                   help='1: run the single final test evaluation right after training finishes')
    g.add_argument('--normalize-regression', type=int, default=1,
                   help='StandardScaler on regression targets, fitted on the training rows only')


def _add_optimisation(p):
    g = p.add_argument_group('Optimisation')
    g.add_argument('--finetuning-batch-size', dest='batch_size', type=int, default=64)
    g.add_argument('--finetuning-epochs', dest='epochs', type=int, default=100)
    g.add_argument('--lr', '--finetuning-lr', dest='lr', type=float, default=None,
                   help='base LR. NoamLR derives max_lr = lr*0.1, init_lr = lr*0.01')
    g.add_argument('--weight-decay', '--finetuning-weight-decay', dest='weight_decay', type=float, default=None)
    g.add_argument('--gps-lr-ratio', type=float, default=None, help='GPS group LR multiplier')
    g.add_argument('--chemberta-lr-ratio', type=float, default=None, help='ChemBERTa group LR multiplier')
    g.add_argument('--warmup-epochs', type=int, default=2)
    g.add_argument('--patience', type=int, default=100, help='validation early-stopping patience')
    g.add_argument('--grad-clip', type=float, default=1.0)


def _add_output(p):
    g = p.add_argument_group('Checkpoints and output')
    g.add_argument('--pretrained-path', type=str, default=None, help='pre-trained GPS .pt')
    g.add_argument('--output-dir', type=str, default='',
                   help='downstream run dir (default outputs/downstream/<split>)')
    g.add_argument('--pretrain-out-dir', type=str, default='',
                   help='pre-training output dir (default outputs/pretrain)')


def build_parser():
    p = argparse.ArgumentParser(description='MAGNET: multi-view fragment meta-graph learning',
                                allow_abbrev=False)
    for add in (_add_general, _add_data, _add_graph, _add_model,
                _add_pretraining, _add_finetuning, _add_optimisation, _add_output):
        add(p)
    return p


def explicit_dests(parser, argv):
    """Destinations that literally appeared in argv (not inferred from values)."""
    opt2dest = {o: a.dest for a in parser._actions for o in a.option_strings}
    seen = set()
    for tok in argv:
        if not tok.startswith('-') or tok == '-' or tok == '--':
            continue
        name = tok.split('=', 1)[0]
        if name in opt2dest:
            seen.add(opt2dest[name])
    return seen


def parse_arguments(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    return parser.parse_args(argv), explicit_dests(parser, argv)


def _normalize_options(args):
    args.base_dir = Path(args.base_dir)
    args.use_lap_pe, args.use_degree = bool(args.use_lap_pe), bool(args.use_degree)
    args.stratify = not args.no_stratify
    args.balanced = not args.no_balanced
    args.split_size = tuple(args.split_size)
    args.normalize_regression = bool(args.normalize_regression)
    args.graph_aggregation = GRAPH_AGGREGATION          # recorded in the bundle, verified on load
    args.seeds = 42 if args.seed is None else args.seed


def _resolve_paths(args):
    args.data_dir = args.base_dir / 'data'
    args.outputs_dir = args.base_dir / 'outputs'
    ds = args.dataset_name.lower()

    args.graph_dir = args.outputs_dir / 'graphs'
    args.pre_graph_pkl = Path(args.pre_graph_pkl) if args.pre_graph_pkl \
        else args.graph_dir / 'zinc250k_graphs.pkl'
    args.finetuning_graph_pkl = Path(args.graph_pkl) if args.graph_pkl \
        else args.graph_dir / f'{ds}_graphs.pkl'
    args.graph_pkl = args.finetuning_graph_pkl

    args.split_save_dir = Path(args.split_save_dir) if args.split_save_dir \
        else args.data_dir / 'splits' / args.split_type
    name = f'{ds}-{args.split_type}-{args.split_seed}.npz'
    flat, nested = args.split_save_dir / name, args.split_save_dir / ds / name
    args.split_npz = nested if (nested.is_file() and not flat.is_file()) else flat
    args.split_npz_conflict = str(nested) if (flat.is_file() and nested.is_file()) else ''


    args.split_frame = Path(args.split_frame) if args.split_frame else ''
    args.feature_cache_dir = Path(args.feature_cache_dir) if args.feature_cache_dir else args.graph_dir

    args.pretrained_path = (args.base_dir / 'checkpoints' / 'pretraining' / 'MAGNET_model.pt'
                            if args.pretrained_path is None else Path(args.pretrained_path))

    args.run_dir = Path(args.output_dir) if args.output_dir \
        else args.outputs_dir / 'downstream' / args.split_type
    args.ckpt_dir = args.run_dir / 'ckpt'
    args.log_path = args.run_dir / f'{args.dataset_name}.log'
    args.pretrain_dir = Path(args.pretrain_out_dir) if args.pretrain_out_dir \
        else args.outputs_dir / 'pretrain'


def _configure_device(args):
    args.torch_device = args.device or f'cuda:{args.gpu}'
    if 'loader_workers' not in getattr(args, 'explicit', ()) and os.environ.get('MAGNET_LOADER_WORKERS'):
        args.loader_workers = int(os.environ['MAGNET_LOADER_WORKERS'])


def get_conf(argv=None):
    args, explicit = parse_arguments(argv)
    args.explicit = explicit
    _normalize_options(args)
    _resolve_paths(args)
    _configure_device(args)
    return args
