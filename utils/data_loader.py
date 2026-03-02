import pandas as pd
import numpy as np
import os
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.utils.data import DataLoader, TensorDataset


def load_and_preprocess_data(
        path,
        batch_size=32,
        split_path=None,
        scaler_path="scaler.npy",
        mode="train"   # "train" oder "inference"
    ):

    # -------------------------------------------------------------------------
    # 1) DATEN LADEN: abhängig vom Modus
    # -------------------------------------------------------------------------
    if mode == "train":
        print("==> TRAINING MODE: CSV wird geladen")
        df = pd.read_csv(path)

        # Fehlercodes ersetzen
        df.replace(-2147483648.0, np.nan, inplace=True)

        # gültige Klassen behalten
        df = df[df['class'].isin([1, 2, 3])]

    elif mode == "inference":
        print("==> INFERENCE MODE: Feather wird geladen")
        df = pd.read_feather(path)
        df.replace(-2147483648.0, np.nan, inplace=True)

    else:
        raise ValueError("mode muss 'train' oder 'inference' sein")

    # -------------------------------------------------------------------------
    # 2) ZEITSPALTEN erkennen
    # -------------------------------------------------------------------------
    time_cols = [c for c in df.columns if c.startswith("di_t")]
    time_cols = sorted(time_cols, key=lambda x: int(re.findall(r'\d+', x)[0]))

    # -------------------------------------------------------------------------
    # 3) Interpolation
    # -------------------------------------------------------------------------
    df[time_cols] = df[time_cols].interpolate(axis=1).ffill(axis=1).bfill(axis=1)

    # -------------------------------------------------------------------------
    # 4) Zeilen mit NaN verwerfen (nur Training: class vorhanden)
    # -------------------------------------------------------------------------
    if mode == "train":
        before = df.copy()
        num_rows_with_nan = before[time_cols].isnull().any(axis=1).sum()
        print(f"Zeilen mit mind. einem NaN nach Interpolation: {num_rows_with_nan}")

        df = df.dropna(subset=time_cols)

        after = df.groupby("class").size()
        before_counts = before.groupby("class").size()
        print("Rows dropped per class:\n", before_counts - after)
    else:
        # Inference: nur NaN in Zeitspalten entfernen
        before = len(df)

        df = df.dropna(subset=time_cols)

        after = len(df)
        dropped = before - after
        dropped_pct = dropped / before * 100 if before > 0 else 0

        print(
            f"Inference NaN-Drop: {dropped:,} / {before:,} rows "
            f"({dropped_pct:.2f} % entfernt)"
        )

    # Pixel-ID behalten
    point_ids = df["pixel_id"].values

    # Zeitserien als Array
    X = df[time_cols].values

    # -------------------------------------------------------------------------
    # 4) INFERENCE-MODE → direkt skalieren und zurückgeben
    # -------------------------------------------------------------------------
    if mode == "inference":
        if scaler_path is None:
            raise ValueError("scaler_path muss im Inference-Mode gesetzt sein")

        # Scaler laden
        scaler = np.load(scaler_path, allow_pickle=True).item()  # .item() nötig bei pickled obj

        time_cols = [c for c in df.columns if c.startswith("di_t")]
        print("Gefundene Zeitspalten:", time_cols)
        if len(time_cols) == 0:
            raise ValueError(f"Keine Zeitspalten in {path} gefunden!")

        # Zeitreihen skalieren
        X_scaled = scaler.transform(X.reshape(-1,1)).reshape(X.shape)

        # In Tensor + Channel-Dimension packen
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)
        
        id_tensor = point_ids

        # FCC-Date aus dem originalen DataFrame
        if "FCC_time" in df.columns:
            fcc_date = df["FCC_time"].values.astype(np.float32)
        else:
            raise ValueError("Spalte 'FCC_time' nicht im DataFrame vorhanden!")

        return X_tensor, id_tensor, len(time_cols), scaler, fcc_date

        return X_tensor, id_tensor, len(time_cols), scaler


    # -------------------------------------------------------------------------
    # 5) TRAINING MODE
    # -------------------------------------------------------------------------
    print("==> TRAINING MODE: Split, Scaling, Loaders")

    y = df["class"].values - 1  # Klassen: 0,1,2
    idx = np.arange(len(X))

    # -------------------------------------------------------------------------
    # Daten-Splits
    # -------------------------------------------------------------------------
    if split_path and os.path.exists(split_path):
        print(f"Lade Splits aus {split_path}")
        splits = np.load(split_path, allow_pickle=True).item()
        idx_train = splits["train"]
        idx_val   = splits["val"]
        idx_test  = splits["test"]
    else:
        print("Erzeuge neue Daten-Splits")
        idx_trainval, idx_test = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
        idx_train, idx_val = train_test_split(
            idx_trainval, test_size=0.25,
            stratify=y[idx_trainval], random_state=42
        )
        if split_path:
            np.save(split_path, {"train": idx_train, "val": idx_val, "test": idx_test})
            print(f"Splits gespeichert unter {split_path}")

    # ---------------- Split arrays ----------------
    X_train, y_train, id_train = X[idx_train], y[idx_train], point_ids[idx_train]
    X_val,   y_val,   id_val   = X[idx_val],   y[idx_val],   point_ids[idx_val]
    X_test,  y_test,  id_test  = X[idx_test],  y[idx_test],  point_ids[idx_test]

    # -------------------------------------------------------------------------
    # SCALING NUR AUF TRAINING
    # -------------------------------------------------------------------------
    # --- GLOBAL SCALING ---
    scaler = StandardScaler(with_mean=True, with_std=True)

    # Fit auf globaler Verteilung aller Trainingswerte
    scaler.fit(X_train.reshape(-1, 1))

    # Transform ebenfalls global
    X_train = scaler.transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
    X_val   = scaler.transform(X_val.reshape(-1, 1)).reshape(X_val.shape)
    X_test  = scaler.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)

    # Scaler speichern
    scaler_path = os.path.abspath(scaler_path)
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)

    np.save(scaler_path, scaler)
    

    print("Scaler gespeichert unter:", scaler_path)

    # -------------------------------------------------------------------------
    # 6) Tensor + DataLoader
    # -------------------------------------------------------------------------
    def to_tensor(x): return torch.tensor(x, dtype=torch.float32).unsqueeze(1)
    def to_label(y): return torch.tensor(y, dtype=torch.long)
    def to_id(x): return torch.tensor(np.array(x), dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(to_tensor(X_train), to_label(y_train), to_id(id_train)),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(to_tensor(X_val), to_label(y_val), to_id(id_val)),
        batch_size=batch_size
    )
    test_loader = DataLoader(
        TensorDataset(to_tensor(X_test), to_label(y_test), to_id(id_test)),
        batch_size=batch_size
    )

    # -------------------------------------------------------------------------
    # 7) class weights
    # -------------------------------------------------------------------------
    unique, counts = np.unique(y_train, return_counts=True)
    total = counts.sum()
    class_weights = torch.tensor(
        [total / (len(unique) * c) for c in counts],
        dtype=torch.float32
    )

    return train_loader, val_loader, test_loader, len(time_cols), class_weights, (idx_train, idx_val, idx_test)
