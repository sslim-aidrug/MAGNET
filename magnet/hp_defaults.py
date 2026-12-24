"""Per-dataset fine-tuning defaults from configs/downstream_defaults.yaml."""
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(os.environ.get('MAGNET_BASE_DIR', Path(__file__).resolve().parents[1]))
CONFIG_PATH = REPO_ROOT / 'configs' / 'downstream_defaults.yaml'

HP_KEYS = {
    'lr': 'lr',
    'weight_decay': 'weight_decay',
    'dropout': 'dropout',
    'smiles_proj_dim': 'smiles_proj_dim',
    'ft_mode': 'ft_mode',
    'gps_lr_ratio': 'gps_lr_ratio',
    'chemberta_lr_ratio': 'chemberta_lr_ratio',
    'chemberta_max_len': 'chemberta_max_len',
    'task_type': 'task_type',
}
COMMON_KEYS = {
    'epochs': 'epochs',
    'patience': 'patience',
    'batch_size': 'batch_size',
    'warmup_epochs': 'warmup_epochs',
    'grad_clip': 'grad_clip',
    'normalize_regression': 'normalize_regression',
    'graph_aggregation': 'graph_aggregation',
    'node_dim': 'node_dim',
    'attn_dropout': 'attn_dropout',
}
SPLITS = ('random', 'scaffold')
ALIASES = {'bbbp': 'BBBP', 'bace': 'BACE', 'hiv': 'HIV', 'sider': 'SIDER', 'clintox': 'ClinTox',
           'tox21': 'Tox21', 'toxcast': 'ToxCast', 'esol': 'ESOL', 'freesolv': 'FreeSolv',
           'lipo': 'Lipo'}


def config_path(args=None):
    """configs/downstream_defaults.yaml of the selected project root."""
    base = getattr(args, 'base_dir', None) if args is not None else None
    return (Path(base) / 'configs' / 'downstream_defaults.yaml') if base else CONFIG_PATH


def load(path=None):
    path = CONFIG_PATH if path is None else path
    with open(path) as f:
        return yaml.safe_load(f)


def canonical_dataset(name):
    key = str(name).strip().lower()
    if key not in ALIASES:
        raise KeyError(f"Unknown dataset '{name}'. Known: {', '.join(ALIASES.values())}")
    return ALIASES[key]


def table(dataset, split, config=None):
    """(per-dataset dict, common dict) for one dataset and split."""
    config = config or load()
    if split not in SPLITS:
        raise KeyError(f"Unknown split '{split}'. Available: {', '.join(SPLITS)}")
    if split not in config:
        raise KeyError(f"configs/downstream_defaults.yaml has no '{split}' section")
    ds = canonical_dataset(dataset)
    if ds not in config[split]:
        raise KeyError(f"configs/downstream_defaults.yaml[{split}] has no dataset '{ds}'")
    return dict(config[split][ds]), dict(config['common'])


def apply(args, config=None):
    """Apply dataset-specific defaults while preserving explicit CLI arguments."""
    explicit = set(getattr(args, 'explicit', ()) or ())
    path = config_path(args)                      # the selected project root, not the installed package
    if config is None:
        config = load(path)
    hp, common = table(args.dataset_name, args.split_type, config)
    args.dataset_name = canonical_dataset(args.dataset_name)
    applied, overridden = {}, {}

    def put(dest, value):
        if dest in explicit:
            overridden[dest] = getattr(args, dest)
        else:
            setattr(args, dest, value)
            applied[dest] = value

    for dest, key in COMMON_KEYS.items():
        if key in common:
            put(dest, common[key])
    for dest, key in HP_KEYS.items():
        if key in hp:
            put(dest, hp[key])

    args.num_tasks = hp['num_tasks']
    args.smiles_dim = common['smiles_dim']
    args.normalize_regression = bool(args.normalize_regression)
    if args.ft_mode == 'cb_frozen':
        args.chemberta_lr_ratio = None
    elif args.chemberta_lr_ratio is None:
        raise ValueError(f"{args.dataset_name}/{args.split_type}: ft_mode=full needs chemberta_lr_ratio")

    return {
        'hp_config': str(path),
        'dataset': args.dataset_name,
        'split_type': args.split_type,
        'applied_from_config': applied,
        'overridden_on_cli': overridden,
        'num_tasks': args.num_tasks,
    }

