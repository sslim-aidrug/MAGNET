from ..conf import get_conf
import pickle
import numpy as np
import pandas as pd
import torch
import os
from typing import Sequence, Tuple, Optional
from sklearn.model_selection import train_test_split

def target_columns(dataset_name, df):
    """Return the label columns specified by configs/datasets.yaml.

    Return an empty list if the dataset is not configured.
    """
    from ..data.datasets import load_config, dataset_spec, label_columns
    try:
        spec = dataset_spec(dataset_name.lower(), load_config())
    except KeyError:
        return []
    return list(label_columns(df, spec))

def random_split_df(
    df: pd.DataFrame,
    sizes: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 1,
    stratify: bool = False,
    target_list: Optional[Sequence[str]] = None,
    task_type: Optional[str] = None,
    regression_bins: int = 10,
    stratify_reduce: str = "any"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomly split row indices into (train, val, test) int64 arrays; sizes must sum to 1.

    With stratify=True, use class labels for single-task classification and reduce multi-task labels with
    stratify_reduce (default "any").  For regression, use quantile bins of the first target.
    """

    assert len(sizes) == 3, "sizes must be a 3-tuple (train, val, test)."
    s = float(sizes[0]) + float(sizes[1]) + float(sizes[2])
    if not np.isclose(s, 1.0):
        raise ValueError(f"sizes do not sum to 1: {sizes} (sum={s})")

    n = len(df)
    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    all_idx = np.asarray(df.index.values, dtype=np.int64)

    strat_labels_all = None
    if stratify:
        if target_list is None or len(target_list) == 0:
            raise ValueError("target_list must be given when stratify=True.")

        if task_type == "classification":
            Y = df[target_list].values
            if Y.ndim == 1 or Y.shape[1] == 1:
                strat_labels_all = Y.reshape(-1)
            else:
                if stratify_reduce == "any":
                    strat_labels_all = (Y == 1).any(axis=1).astype(int)
                elif stratify_reduce == "all":
                    strat_labels_all = (Y == 1).all(axis=1).astype(int)
                elif stratify_reduce == "sum":
                    strat_labels_all = (Y == 1).sum(axis=1).astype(int)
                else:
                    raise ValueError("stratify_reduce must be one of 'any' | 'all' | 'sum'.")

        elif task_type == "regression":
            tcol = target_list[0]
            y = df[tcol].values.astype(float)
            strat_labels_all = pd.qcut(y, q=min(regression_bins, max(1, len(np.unique(y)))),
                                       labels=False, duplicates='drop')
        else:
            strat_labels_all = None

    test_size = sizes[1] + sizes[2]
    train_idx, temp_idx = train_test_split(
        all_idx,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
        stratify=(strat_labels_all if strat_labels_all is not None else None))

    if test_size == 0:
        val_idx = np.array([], dtype=np.int64)
        test_idx = np.array([], dtype=np.int64)
        return train_idx, val_idx, test_idx

    val_ratio_in_temp = sizes[1] / (sizes[1] + sizes[2])

    strat_labels_temp = None
    if strat_labels_all is not None:
        pos = {ix: i for i, ix in enumerate(all_idx)}
        temp_pos = np.array([pos[ix] for ix in temp_idx], dtype=np.int64)
        strat_labels_temp = np.asarray(strat_labels_all)[temp_pos]

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1.0 - val_ratio_in_temp),
        random_state=seed,
        shuffle=True,
        stratify=(strat_labels_temp if strat_labels_temp is not None else None))

    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    return train_idx, val_idx, test_idx

def print_split_info(name, df, train, val, test, target_list=None, task_type="classification"):
    """
    Print the split sizes and the label distribution per dataset.
    classification -> label distribution per split
    regression     -> number of (X, y) rows per split
    """
    print(f"\n{name} : {len(df)} rows | train {len(train)}, val {len(val)}, test {len(test)}")

    if task_type == "regression":
        print(f"  train: {len(train)} samples")
        print(f"  valid: {len(val)} samples")
        print(f"  test : {len(test)} samples")
        return

    label_cols = [c for c in target_list if c in df.columns] if target_list else []

    def _to_df(x):
        return x if isinstance(x, pd.DataFrame) else df.loc[x]

    train_df, val_df, test_df = _to_df(train), _to_df(val), _to_df(test)

    for split_name, split_df in zip(["train", "valid", "test"], [train_df, val_df, test_df]):
        if len(label_cols) == 1:
            col = label_cols[0]
            counts = split_df[col].value_counts(normalize=True) * 100
            p0 = counts.get(0, 0)
            p1 = counts.get(1, 0)
            print(f"  {split_name} 0: {p0:.2f}% | 1: {p1:.2f}%")
        elif len(label_cols) > 1:
            print(f"  {split_name} multi-label ({len(label_cols)} tasks):")
            for col in label_cols:
                counts = split_df[col].value_counts(normalize=True) * 100
                p0 = counts.get(0, 0)
                p1 = counts.get(1, 0)
                print(f"    {col} → 0: {p0:.2f}% | 1: {p1:.2f}%")
        else:
            print(f"  {split_name} : no labels")


def check_disjoint(train_idx, val_idx, test_idx, n_total, name="dataset"):
    """Check that the train / val / test indices do not overlap."""
    s_tr, s_va, s_te = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
    assert s_tr.isdisjoint(s_va), f"[{name}] train and val overlap"
    assert s_tr.isdisjoint(s_te), f"[{name}] train and test overlap"
    assert s_va.isdisjoint(s_te), f"[{name}] val and test overlap"
    assert len(s_tr | s_va | s_te) == len(s_tr) + len(s_va) + len(s_te), f"[{name}] duplicate index"
    assert len(train_idx) + len(val_idx) + len(test_idx) == n_total, f"[{name}] sizes do not add up to the total"
    print(f"[{name}] verified: no train/val/test overlap ({len(train_idx)}, {len(val_idx)}, {len(test_idx)})")


def save_split_indices(name, train_idx, val_idx, test_idx, seed, split_type, dir):
    save_dir = os.path.join(dir, name)
    os.makedirs(save_dir, exist_ok=True)

    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx   = np.asarray(val_idx, dtype=np.int64)
    test_idx  = np.asarray(test_idx, dtype=np.int64)

    save_path = os.path.join(save_dir, f"{name}-{split_type}-{seed}.npz")
    np.savez_compressed(save_path, train=train_idx, val=val_idx, test=test_idx)

    print(f"[{name}] saved → {save_path} "
          f"(train={train_idx.size}, val={val_idx.size}, test={test_idx.size})")

def load_all_in_one_pickle(pickle_path):
    """Load the graph bundle from pickle_path."""
    if not os.path.exists(pickle_path):
        raise FileNotFoundError(
            f"graph bundle not found: {pickle_path}. Run scripts/step1_build_metagraphs.sh first.")

    try:
        with open(pickle_path, "rb") as f:
            all_data = pickle.load(f)

        return all_data

    except Exception as e:
        raise ValueError(f'could not read the graph bundle {pickle_path}: {type(e).__name__}: {e}') from e

if __name__ == '__main__':

    args = get_conf()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Dataset: {args.dataset_name}, Seed: {args.seeds}, Device: {device}")

    all_data = load_all_in_one_pickle(args.graph_pkl)

    dataset_prefix = args.dataset_name.lower()
    data_df_name = f"{dataset_prefix}_filtered_data"
    filtered_data = all_data[data_df_name]

    current_target_list = target_columns(args.dataset_name, filtered_data)

    if not current_target_list:
        print(f"{args.dataset_name} has no labels in configs/datasets.yaml; skipping the split")
    else:
        train_idx, val_idx, test_idx = random_split_df(
            df=filtered_data,
            sizes=args.split_size,
            seed=args.seeds,
            stratify=args.stratify,
            target_list=current_target_list,
            task_type=args.task_type)

        print_split_info(
            args.dataset_name,
            filtered_data,
            train_idx,
            val_idx,
            test_idx,
            target_list=current_target_list,
            task_type=args.task_type)

        check_disjoint(train_idx, val_idx, test_idx, len(filtered_data), args.dataset_name)

        save_split_indices(
            args.dataset_name.lower(),
            train_idx,
            val_idx,
            test_idx,
            args.seeds,
            args.split_type,
            dir=args.split_save_dir
        )