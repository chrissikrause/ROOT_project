import argparse
import ast
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
from rasterio.transform import from_origin
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.temporal_cnn import TemporalCNN
from main_fold_optuna import (
    build_optimizer,
    parse_time_offset,
    run_training_like_main_optuna,
)
from config.paths import (
    FOLD_INFERENCE_TILE_DIR,
    FOLD_INFERENCE_PREDICTIONS_DIR,
    TRAINING_WIDE_INTERPOLATED_6M,
    FOLD_SPLIT_OUTPUT_DIR,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inference pipeline based on robust_validation artifacts."
    )
    parser.add_argument(
        "--tile-dir",
        default=FOLD_INFERENCE_TILE_DIR,
        help="Directory with inference input feather tiles.",
    )
    parser.add_argument(
        "--out-dir",
        default=FOLD_INFERENCE_PREDICTIONS_DIR,
        help="Directory for output GeoTIFF tiles.",
    )

    parser.add_argument(
        "--training-csv",
        default=TRAINING_WIDE_INTERPOLATED_6M,
        help="Training CSV (wide format). Required if model/scaler need to be trained from robust outputs.",
    )
    parser.add_argument(
        "--robust-output-dir",
        default=FOLD_SPLIT_OUTPUT_DIR,
        help="Output directory of robust_validation.py run (contains group_cv/fold_*/metrics.json).",
    )
    parser.add_argument(
        "--group-col",
        default="polygon_id",
        help="Group column in training CSV for the train/val split when training final model.",
    )
    parser.add_argument("--class-col", default="class", help="Class column in training CSV.")
    parser.add_argument("--time-prefix", default="di_t", help="Time-series prefix for both train and inference.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--selection-metric",
        default="f1_macro",
        choices=["f1_macro", "f1_weighted", "accuracy"],
        help="Metric used to pick best fold params from robust output.",
    )

    parser.add_argument("--model-path", default=None, help="Optional existing model path (.pth).")
    parser.add_argument("--scaler-path", default=None, help="Optional existing scaler path (.npy).")
    parser.add_argument("--params-path", default=None, help="Optional JSON with model params.")
    return parser.parse_args()


def sorted_time_cols(columns: List[str], prefix: str) -> List[str]:
    cols = [c for c in columns if str(c).startswith(prefix)]
    if not cols:
        return []
    return sorted(cols, key=lambda c: parse_time_offset(c, prefix))


def load_best_params_from_robust(robust_output_dir: str, metric: str) -> Dict:
    cv_dir = os.path.join(robust_output_dir, "group_cv")
    if not os.path.isdir(cv_dir):
        raise FileNotFoundError(f"Missing group_cv directory in '{robust_output_dir}'")

    best_params = None
    best_metric = -float("inf")
    best_fold = None

    for name in sorted(os.listdir(cv_dir)):
        fold_dir = os.path.join(cv_dir, name)
        metrics_path = os.path.join(fold_dir, "metrics.json")
        if not (name.startswith("fold_") and os.path.isfile(metrics_path)):
            continue
        with open(metrics_path, "r") as f:
            payload = json.load(f)

        cur = float(payload.get(metric, float("nan")))
        if np.isnan(cur):
            continue

        used_params = payload.get("used_params", {})
        if isinstance(used_params, str):
            used_params = ast.literal_eval(used_params)

        if cur > best_metric:
            best_metric = cur
            best_params = used_params
            best_fold = payload.get("fold", name)

    if not best_params:
        raise RuntimeError(f"No usable fold metrics with params found in '{cv_dir}'")

    print(f"Selected params from fold={best_fold} by {metric}={best_metric:.4f}: {best_params}")
    return best_params


def train_final_model_from_robust(
    args: argparse.Namespace,
    model_out_path: str,
    scaler_out_path: str,
    params_out_path: str,
) -> Tuple[str, str, Dict]:
    if not args.training_csv:
        raise ValueError("--training-csv is required when model/scaler are not provided.")
    if not args.robust_output_dir:
        raise ValueError("--robust-output-dir is required when model/scaler are not provided.")

    best_params = load_best_params_from_robust(args.robust_output_dir, args.selection_metric)

    df = pd.read_csv(args.training_csv)
    if args.group_col not in df.columns:
        raise ValueError(f"Missing group column '{args.group_col}' in training CSV.")
    if args.class_col not in df.columns:
        raise ValueError(f"Missing class column '{args.class_col}' in training CSV.")

    df = df.copy()
    df.replace(-2147483648.0, np.nan, inplace=True)
    df = df[df[args.class_col].isin([1, 2, 3])]

    time_cols = sorted_time_cols(df.columns.tolist(), args.time_prefix)
    if not time_cols:
        raise ValueError(f"No time-series columns found with prefix '{args.time_prefix}'.")

    df[time_cols] = df[time_cols].interpolate(axis=1).ffill(axis=1).bfill(axis=1)
    df = df.dropna(subset=time_cols).reset_index(drop=True)

    X = df[time_cols].values
    y = df[args.class_col].values.astype(int) - 1
    groups = df[args.group_col].astype(str).values
    ids = (
        df["pixel_id_num"].values
        if "pixel_id_num" in df.columns
        else np.arange(len(df), dtype=np.int64)
    )

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.random_state)
    train_idx, val_idx = next(gss.split(np.arange(len(df)), y, groups))

    X_train = X[train_idx]
    X_val = X[val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]
    id_train = ids[train_idx]
    id_val = ids[val_idx]

    scaler = StandardScaler(with_mean=True, with_std=True)
    scaler.fit(X_train.reshape(-1, 1))
    X_train = scaler.transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, 1)).reshape(X_val.shape)

    unique, counts = np.unique(y_train, return_counts=True)
    total = counts.sum()
    class_weights = np.zeros(3, dtype=np.float32)
    for cls, cnt in zip(unique, counts):
        class_weights[int(cls)] = total / (len(unique) * cnt)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    def to_x(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(arr, dtype=torch.float32).unsqueeze(1)

    def to_y(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(arr, dtype=torch.long)

    def to_id(arr: np.ndarray) -> torch.Tensor:
        vals = np.asarray(arr)
        if np.issubdtype(vals.dtype, np.number):
            return torch.tensor(vals.astype(np.int64), dtype=torch.long)
        enc, _ = pd.factorize(vals.astype(str), sort=True)
        return torch.tensor(enc.astype(np.int64), dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(to_x(X_train), to_y(y_train), to_id(id_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(to_x(X_val), to_y(y_val), to_id(id_val)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalCNN(
        input_channels=1,
        num_classes=3,
        kernel_size=args.kernel_size,
        dropout=float(best_params.get("dropout", 0.2)),
        num_filters=int(best_params.get("num_filters", 64)),
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = build_optimizer(
        optimizer_name=str(best_params.get("optimizer", "Adam")),
        model=model,
        lr=float(best_params.get("lr", 1e-3)),
        weight_decay=args.weight_decay,
    )

    train_dir = os.path.dirname(model_out_path)
    os.makedirs(train_dir, exist_ok=True)
    model, _ = run_training_like_main_optuna(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        patience=args.patience,
        device=device,
        output_dir=train_dir,
        trial=None,
        trial_tag="final_inference_model",
        verbose=True,
    )

    torch.save(model.state_dict(), model_out_path)
    np.save(scaler_out_path, scaler)
    with open(params_out_path, "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"Saved final model: {model_out_path}")
    print(f"Saved scaler: {scaler_out_path}")
    print(f"Saved params: {params_out_path}")
    return model_out_path, scaler_out_path, best_params


def split_xy_from_pixel_ids(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    if "pixel_id_num" not in df.columns:
        raise ValueError("Missing 'pixel_id_num' column for coordinate reconstruction.")

    if not pd.api.types.is_string_dtype(df["pixel_id_num"]):
        df["pixel_id_num"] = df["pixel_id_num"].astype(str)

    parts = df["pixel_id_num"].str.split("_", expand=True)
    if parts.shape[1] < 2:
        raise ValueError("pixel_id_num format must be '<x>_<y>' for raster export.")
    xs = parts[0].astype(np.int64).values
    ys = parts[1].astype(np.int64).values
    return xs, ys


def run_inference(
    tile_dir: str,
    out_dir: str,
    model: nn.Module,
    scaler: StandardScaler,
    time_prefix: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    for tile_file in tqdm(sorted(os.listdir(tile_dir)), desc="Tiles"):
        if not tile_file.endswith(".feather"):
            continue

        tile_path = os.path.join(tile_dir, tile_file)
        tile_name = os.path.splitext(tile_file)[0]
        df = pd.read_feather(tile_path)
        df.replace(-2147483648.0, np.nan, inplace=True)

        time_cols = sorted_time_cols(df.columns.tolist(), time_prefix)
        if not time_cols:
            print(f"Skip {tile_file}: no '{time_prefix}*' columns found.")
            continue

        df[time_cols] = df[time_cols].interpolate(axis=1).ffill(axis=1).bfill(axis=1)
        before = len(df)
        df = df.dropna(subset=time_cols).copy()
        if df.empty:
            print(f"Skip {tile_file}: empty after NaN-drop (before={before}).")
            continue

        if "pixel_id_num" not in df.columns:
            raise ValueError(f"Missing 'pixel_id_num' in {tile_file}")
        if "FCC_time" not in df.columns:
            raise ValueError(f"Missing 'FCC_time' in {tile_file}")

        X = df[time_cols].values
        X_scaled = scaler.transform(X.reshape(-1, 1)).reshape(X.shape)
        x_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1).to(device)

        with torch.no_grad():
            logits = model(x_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()

        out_df = pd.DataFrame(
            {
                "pixel_id_num": df["pixel_id_num"].astype(str).values,
                "pred_class": preds + 1,
                "prob_class_1": probs[:, 0],
                "prob_class_2": probs[:, 1],
                "prob_class_3": probs[:, 2],
                "FCC_time": pd.to_datetime(df["FCC_time"], errors="coerce"),
            }
        )
        out_df["FCC_time_num"] = out_df["FCC_time"].dt.strftime("%Y%m%d")
        out_df["FCC_time_num"] = pd.to_numeric(out_df["FCC_time_num"], errors="coerce").fillna(0).astype(np.int32)

        xs, ys = split_xy_from_pixel_ids(out_df)
        res = 10
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        width = int((x_max - x_min) / res) + 1
        height = int((y_max - y_min) / res) + 1

        pred = np.zeros((height, width), dtype=np.uint8)
        p1 = np.zeros((height, width), dtype=np.float32)
        p2 = np.zeros((height, width), dtype=np.float32)
        p3 = np.zeros((height, width), dtype=np.float32)
        p4 = np.zeros((height, width), dtype=np.int32)

        xs_idx = ((xs - x_min) / res).astype(int)
        ys_idx = ((y_max - ys) / res).astype(int)

        pred[ys_idx, xs_idx] = out_df["pred_class"].values
        p1[ys_idx, xs_idx] = out_df["prob_class_1"].values
        p2[ys_idx, xs_idx] = out_df["prob_class_2"].values
        p3[ys_idx, xs_idx] = out_df["prob_class_3"].values
        p4[ys_idx, xs_idx] = out_df["FCC_time_num"].values

        transform = from_origin(x_min, y_max, res, res)
        out_tif = os.path.join(out_dir, f"tile_{tile_name}.tif")
        with rasterio.open(
            out_tif,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=5,
            dtype="float32",
            crs="EPSG:3035",
            transform=transform,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="LZW",
        ) as dst:
            dst.write(pred.astype("float32"), 1)
            dst.write(p1, 2)
            dst.write(p2, 3)
            dst.write(p3, 4)
            dst.write(p4.astype("float32"), 5)

        print(f"Wrote {out_tif}")


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Artifact targets for the auto-train path
    final_artifact_dir = os.path.join(args.out_dir, "final_model_artifacts")
    default_model_path = os.path.join(final_artifact_dir, "final_inference_model.pth")
    default_scaler_path = os.path.join(final_artifact_dir, "scaler.npy")
    default_params_path = os.path.join(final_artifact_dir, "selected_params.json")

    model_path = args.model_path or default_model_path
    scaler_path = args.scaler_path or default_scaler_path
    params_path = args.params_path or default_params_path

    if not (os.path.isfile(model_path) and os.path.isfile(scaler_path) and os.path.isfile(params_path)):
        print("Model/scaler/params not fully provided or missing on disk. Training final inference model from robust outputs.")
        model_path, scaler_path, params = train_final_model_from_robust(
            args=args,
            model_out_path=model_path,
            scaler_out_path=scaler_path,
            params_out_path=params_path,
        )
    else:
        with open(params_path, "r") as f:
            params = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalCNN(
        input_channels=1,
        num_classes=3,
        kernel_size=args.kernel_size,
        dropout=float(params.get("dropout", 0.2)),
        num_filters=int(params.get("num_filters", 64)),
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    scaler = np.load(scaler_path, allow_pickle=True).item()
    run_inference(
        tile_dir=args.tile_dir,
        out_dir=args.out_dir,
        model=model,
        scaler=scaler,
        time_prefix=args.time_prefix,
    )
    print("Inference finished for all tiles.")

'''
Run:
python fold_split/inference/inference_optuna_fold.py \
  --tile-dir <path/to/input_tiles> \
  --out-dir <path/to/output_tiles> \
  --training-csv <path/to/training_wide_interpolated_6months.csv> \
  --robust-output-dir <path/to/fold_output> \
  --group-col polygon_id \
  --class-col class \
  --selection-metric f1_macro \
  --epochs 50 \
  --patience 5 \
  --batch-size 32 \
  --model-path  ... path \
  --scaler-path  ... path \
  --params-path  ... path
'''
