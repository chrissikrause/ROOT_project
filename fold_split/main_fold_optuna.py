import argparse
import copy
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from optuna.pruners import MedianPruner
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models.temporal_cnn import TemporalCNN
from utils.early_stopping import EarlyStopping
from config.paths import TRAINING_WIDE_INTERPOLATED_6M, FOLD_SPLIT_OUTPUT_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Robust validation: Group-CV + out-of-region holdout."
    )
    parser.add_argument(
        "--data-csv",
        default=TRAINING_WIDE_INTERPOLATED_6M,
        help="Training CSV in wide format.",
    )
    parser.add_argument(
        "--output-dir",
        default=FOLD_SPLIT_OUTPUT_DIR,
        help="Directory for fold metrics and summaries.",
    )
    parser.add_argument("--group-col", default="polygon_id", help="Group column for leakage-safe splitting.")
    parser.add_argument("--class-col", default="class", help="Class label column (expected values 1,2,3).")
    parser.add_argument("--time-prefix", default="di_t", help="Prefix of DI time-series columns.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of Group-CV folds.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-filters", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--use-optuna", action="store_true", help="Enable Optuna tuning per split.")
    parser.add_argument("--n-trials", type=int, default=25, help="Optuna trials per split.")
    parser.add_argument("--optuna-timeout", type=int, default=None, help="Timeout in seconds per split.")
    parser.add_argument(
        "--holdout-col",
        default=None,
        help="Column for out-of-region holdout (e.g. region/tile).",
    )
    parser.add_argument(
        "--holdout-values",
        default=None,
        help="Comma-separated values in holdout-col used as out-of-region test set.",
    )
    return parser.parse_args()


def parse_time_offset(col_name: str, prefix: str) -> int:
    m = re.match(rf"^{re.escape(prefix)}([+-]?\d+)$", str(col_name))
    if not m:
        raise ValueError(f"Could not parse timestep from column '{col_name}'")
    return int(m.group(1))


def load_and_clean_dataframe(args: argparse.Namespace) -> Tuple[pd.DataFrame, List[str]]:
    df = pd.read_csv(args.data_csv)
    if args.group_col not in df.columns:
        raise ValueError(f"Missing required group column '{args.group_col}' in CSV.")
    if args.class_col not in df.columns:
        raise ValueError(f"Missing required class column '{args.class_col}' in CSV.")

    df = df.copy()
    df.replace(-2147483648.0, np.nan, inplace=True)
    df = df[df[args.class_col].isin([1, 2, 3])]

    time_cols = [c for c in df.columns if str(c).startswith(args.time_prefix)]
    if not time_cols:
        raise ValueError(f"No time-series columns with prefix '{args.time_prefix}' found.")
    time_cols = sorted(time_cols, key=lambda c: parse_time_offset(c, args.time_prefix))

    df[time_cols] = df[time_cols].interpolate(axis=1).ffill(axis=1).bfill(axis=1)
    rows_with_nan = int(df[time_cols].isnull().any(axis=1).sum())
    print(f"Rows with NaN after interpolation: {rows_with_nan}")
    df = df.dropna(subset=time_cols).reset_index(drop=True)
    print(f"Rows remaining after NaN-drop: {len(df)}")
    return df, time_cols


def make_tensors(
    X_train: np.ndarray,
    y_train: np.ndarray,
    id_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    id_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    id_test: np.ndarray,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    def to_x(x: np.ndarray) -> torch.Tensor:
        return torch.tensor(x, dtype=torch.float32).unsqueeze(1)

    def to_y(y: np.ndarray) -> torch.Tensor:
        return torch.tensor(y, dtype=torch.long)

    def to_id(ids: np.ndarray) -> torch.Tensor:
        arr = np.asarray(ids)
        if np.issubdtype(arr.dtype, np.number):
            enc = arr.astype(np.int64)
        else:
            enc, _ = pd.factorize(arr.astype(str), sort=True)
            enc = enc.astype(np.int64)
        return torch.tensor(enc, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(to_x(X_train), to_y(y_train), to_id(id_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(to_x(X_val), to_y(y_val), to_id(id_val)),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(to_x(X_test), to_y(y_test), to_id(id_test)),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader


def split_train_val(
    trainval_idx: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
        tr_rel, val_rel = next(
            inner.split(trainval_idx, y[trainval_idx], groups[trainval_idx])
        )
        return trainval_idx[tr_rel], trainval_idx[val_rel]
    except ValueError as e:
        print(f"Warning: inner StratifiedGroupKFold failed ({e}). Falling back to GroupShuffleSplit.")
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
        tr_rel, val_rel = next(
            gss.split(trainval_idx, y[trainval_idx], groups[trainval_idx])
        )
        return trainval_idx[tr_rel], trainval_idx[val_rel]


def run_training_like_main_optuna(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    patience: int,
    device: torch.device,
    output_dir: str,
    trial: Optional[optuna.trial.Trial] = None,
    trial_tag: str = "final",
    verbose: bool = True,
) -> Tuple[nn.Module, float]:
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_path = os.path.join(output_dir, f"{trial_tag}.pth")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    early_stopping = EarlyStopping(
        patience=patience,
        path=checkpoint_path,
        monitor="val_loss",
    )

    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb, _ in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()
        train_loss /= max(len(train_loader), 1)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb, _ in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += criterion(logits, yb).item()
        val_loss /= max(len(val_loader), 1)

        if val_loss < best_val_loss:
            best_val_loss = val_loss

        if trial is not None:
            trial.report(val_loss, step=epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        early_stopping(val_loss, model)

        if verbose:
            print(
                f"Epoch {epoch + 1:03d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
            )

        if early_stopping.early_stop:
            if verbose:
                print(f"Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model, best_val_loss


def train_one_model(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    patience: int,
    device: torch.device,
    output_dir: str,
    trial_tag: str = "final",
    verbose: bool = True,
) -> nn.Module:
    model, _ = run_training_like_main_optuna(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        patience=patience,
        device=device,
        output_dir=output_dir,
        trial=None,
        trial_tag=trial_tag,
        verbose=verbose,
    )
    return model


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_preds: List[int] = []
    all_true: List[int] = []
    with torch.no_grad():
        for xb, yb, _ in loader:
            xb = xb.to(device)
            logits = model(xb)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_true.extend(yb.numpy().tolist())

    y_true = np.asarray(all_true)
    y_pred = np.asarray(all_preds)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    class_rep = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        output_dict=True,
        zero_division=0,
    )
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "class_report": class_rep,
    }


def prepare_fold_data(
    df: pd.DataFrame,
    time_cols: List[str],
    class_col: str,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor, StandardScaler]:
    y = df[class_col].values.astype(int) - 1
    ids = df["pixel_id_num"].values if "pixel_id_num" in df.columns else np.arange(len(df))
    X = df[time_cols].values

    X_train = X[idx_train]
    X_val = X[idx_val]
    X_test = X[idx_test]
    y_train = y[idx_train]
    y_val = y[idx_val]
    y_test = y[idx_test]
    id_train = ids[idx_train]
    id_val = ids[idx_val]
    id_test = ids[idx_test]

    scaler = StandardScaler(with_mean=True, with_std=True)
    scaler.fit(X_train.reshape(-1, 1))
    X_train = scaler.transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, 1)).reshape(X_val.shape)
    X_test = scaler.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)

    unique, counts = np.unique(y_train, return_counts=True)
    total = counts.sum()
    class_weights = np.zeros(3, dtype=np.float32)
    for cls, cnt in zip(unique, counts):
        class_weights[int(cls)] = total / (len(unique) * cnt)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    return (*make_tensors(
        X_train, y_train, id_train,
        X_val, y_val, id_val,
        X_test, y_test, id_test,
        batch_size=batch_size,
    ), class_weights, scaler)


def save_json(path: str, payload: Dict) -> None:
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def build_optimizer(
    optimizer_name: str,
    model: nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    if optimizer_name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_name == "SGD":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    if optimizer_name == "RMSprop":
        return torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'")


def tune_params_with_optuna(
    args: argparse.Namespace,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    split_dir: str,
) -> Dict[str, float]:
    if not args.use_optuna:
        return {
            "lr": args.lr,
            "num_filters": args.num_filters,
            "dropout": args.dropout,
            "optimizer": "Adam",
        }

    def objective(trial: optuna.trial.Trial) -> float:
        params = {
            "lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
            "num_filters": trial.suggest_categorical("num_filters", [16, 32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.5),
            "optimizer": trial.suggest_categorical("optimizer", ["Adam", "SGD", "RMSprop"]),
        }
        model = TemporalCNN(
            input_channels=1,
            num_classes=3,
            kernel_size=args.kernel_size,
            dropout=params["dropout"],
            num_filters=params["num_filters"],
        ).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        optimizer = build_optimizer(
            optimizer_name=params["optimizer"],
            model=model,
            lr=params["lr"],
            weight_decay=args.weight_decay,
        )
        trial_dir = os.path.join(split_dir, "optuna_trials")
        _, best_val_loss = run_training_like_main_optuna(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            patience=args.patience,
            device=device,
            output_dir=trial_dir,
            trial=trial,
            trial_tag=f"trial_{trial.number}",
            verbose=False,
        )
        return best_val_loss

    study = optuna.create_study(
        direction="minimize",
        pruner=MedianPruner(n_warmup_steps=5, n_startup_trials=3),
    )
    study.optimize(objective, n_trials=args.n_trials, timeout=args.optuna_timeout)

    trials_df = study.trials_dataframe()
    trials_df.to_csv(os.path.join(split_dir, "optuna_trials.csv"), index=False)
    best_params = dict(study.best_trial.params)
    save_json(os.path.join(split_dir, "optuna_best_params.json"), best_params)
    return best_params


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, time_cols = load_and_clean_dataframe(args)
    y = df[args.class_col].values.astype(int) - 1
    groups = df[args.group_col].astype(str).values
    idx = np.arange(len(df))

    # ------------------------------
    # 1) Group-CV
    # ------------------------------
    cv_dir = os.path.join(args.output_dir, "group_cv")
    os.makedirs(cv_dir, exist_ok=True)

    cv_rows = []
    outer = StratifiedGroupKFold(
        n_splits=args.n_splits, shuffle=True, random_state=args.random_state
    )

    for fold, (trainval_idx, test_idx) in enumerate(outer.split(idx, y, groups), start=1):
        print(f"\n=== Fold {fold}/{args.n_splits} ===")
        train_idx, val_idx = split_train_val(
            trainval_idx=trainval_idx,
            y=y,
            groups=groups,
            random_state=args.random_state + fold,
        )

        fold_dir = os.path.join(cv_dir, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        train_loader, val_loader, test_loader, class_weights, scaler = prepare_fold_data(
            df=df,
            time_cols=time_cols,
            class_col=args.class_col,
            idx_train=train_idx,
            idx_val=val_idx,
            idx_test=test_idx,
            batch_size=args.batch_size,
        )
        np.save(os.path.join(fold_dir, "scaler.npy"), scaler)

        best_params = tune_params_with_optuna(
            args=args,
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            device=device,
            split_dir=fold_dir,
        )

        model = TemporalCNN(
            input_channels=1,
            num_classes=3,
            kernel_size=args.kernel_size,
            dropout=float(best_params.get("dropout", args.dropout)),
            num_filters=int(best_params.get("num_filters", args.num_filters)),
        ).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        optimizer = build_optimizer(
            optimizer_name=str(best_params.get("optimizer", "Adam")),
            model=model,
            lr=float(best_params.get("lr", args.lr)),
            weight_decay=args.weight_decay,
        )

        model = train_one_model(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            patience=args.patience,
            device=device,
            output_dir=fold_dir,
            trial_tag="final",
        )
        metrics = evaluate_model(model, test_loader, device=device)
        metrics["fold"] = fold
        metrics["used_params"] = best_params
        cv_rows.append(metrics)
        save_json(os.path.join(fold_dir, "metrics.json"), metrics)
        torch.save(model.state_dict(), os.path.join(fold_dir, "model.pth"))
        print(f"Fold {fold} metrics: {metrics}")

    cv_df = pd.DataFrame(cv_rows).sort_values("fold")
    cv_df.to_csv(os.path.join(cv_dir, "fold_metrics.csv"), index=False)

    metric_cols = [
        c for c in cv_df.columns
        if c not in {"fold", "used_params"} and pd.api.types.is_numeric_dtype(cv_df[c])
    ]
    summary = {}
    for c in metric_cols:
        summary[c] = {
            "mean": float(cv_df[c].mean()),
            "std": float(cv_df[c].std(ddof=1)) if len(cv_df) > 1 else 0.0,
        }
    save_json(os.path.join(cv_dir, "summary_mean_std.json"), summary)
    print("\nGroup-CV summary:")
    for c in ["accuracy", "f1_macro", "f1_weighted", "precision_weighted", "recall_weighted"]:
        if c in summary:
            print(f"{c}: {summary[c]['mean']:.4f} ± {summary[c]['std']:.4f}")

    # ------------------------------
    # 2) Out-of-region holdout
    # ------------------------------
    if args.holdout_col and args.holdout_values:
        if args.holdout_col not in df.columns:
            raise ValueError(f"Holdout column '{args.holdout_col}' not found in data.")

        holdout_values = {v.strip() for v in args.holdout_values.split(",") if v.strip()}
        if not holdout_values:
            raise ValueError("No valid holdout values parsed from --holdout-values.")

        holdout_mask = df[args.holdout_col].astype(str).isin(holdout_values).values
        test_idx = np.where(holdout_mask)[0]
        trainval_idx = np.where(~holdout_mask)[0]

        if len(test_idx) == 0:
            raise ValueError("Out-of-region holdout selected 0 samples. Check holdout values.")
        if len(trainval_idx) == 0:
            raise ValueError("Out-of-region holdout consumed all samples. Check holdout values.")

        train_idx, val_idx = split_train_val(
            trainval_idx=trainval_idx,
            y=y,
            groups=groups,
            random_state=args.random_state + 999,
        )

        holdout_dir = os.path.join(args.output_dir, "out_of_region_holdout")
        os.makedirs(holdout_dir, exist_ok=True)

        train_loader, val_loader, test_loader, class_weights, scaler = prepare_fold_data(
            df=df,
            time_cols=time_cols,
            class_col=args.class_col,
            idx_train=train_idx,
            idx_val=val_idx,
            idx_test=test_idx,
            batch_size=args.batch_size,
        )
        np.save(os.path.join(holdout_dir, "scaler.npy"), scaler)

        best_params = tune_params_with_optuna(
            args=args,
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            device=device,
            split_dir=holdout_dir,
        )

        model = TemporalCNN(
            input_channels=1,
            num_classes=3,
            kernel_size=args.kernel_size,
            dropout=float(best_params.get("dropout", args.dropout)),
            num_filters=int(best_params.get("num_filters", args.num_filters)),
        ).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        optimizer = build_optimizer(
            optimizer_name=str(best_params.get("optimizer", "Adam")),
            model=model,
            lr=float(best_params.get("lr", args.lr)),
            weight_decay=args.weight_decay,
        )

        model = train_one_model(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            patience=args.patience,
            device=device,
            output_dir=holdout_dir,
            trial_tag="final",
        )

        holdout_metrics = evaluate_model(model, test_loader, device=device)
        holdout_payload = {
            "holdout_col": args.holdout_col,
            "holdout_values": sorted(list(holdout_values)),
            "used_params": best_params,
            "metrics": holdout_metrics,
        }
        save_json(os.path.join(holdout_dir, "metrics.json"), holdout_payload)
        torch.save(model.state_dict(), os.path.join(holdout_dir, "model.pth"))
        print("\nOut-of-region holdout metrics:")
        print(holdout_payload)
    else:
        print(
            "\nOut-of-region holdout skipped. Provide both --holdout-col and --holdout-values to run it."
        )

'''
Aufruf
python fold_split/main_fold_optuna.py \
  --data-csv <path/to/all_polygons_time_series_wide_interpolated_6months.csv> \
  --output-dir <path/to/output_18022026> \
  --group-col polygon_id \
  --class-col class \
  --n-splits 5 \
  --use-optuna --n-trials 50 \
  --epochs 50 \
  --batch-size 32 \
  --patience 5 \
  --holdout-col polygon_unique_id \
  --holdout-values 2,11,50,30,44,57,20,70
 ''' 
