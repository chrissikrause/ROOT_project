import torch
import os
import pandas as pd
import numpy as np
import json
import sys
import rasterio
from rasterio.transform import from_origin

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.temporal_cnn import TemporalCNN
from utils.data_loader import load_and_preprocess_data
from config.paths import (
    RANDOM_INFERENCE_TILE_DIR,
    RANDOM_SPLIT_SCALER_NPY,
    RANDOM_SPLIT_BEST_TRIAL_MODEL,
    RANDOM_SPLIT_BEST_PARAMS_JSON,
    RANDOM_INFERENCE_OUT_DIR,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tile_dir = RANDOM_INFERENCE_TILE_DIR
scaler_path = RANDOM_SPLIT_SCALER_NPY
model_path = RANDOM_SPLIT_BEST_TRIAL_MODEL
best_params_path = RANDOM_SPLIT_BEST_PARAMS_JSON
out_dir = RANDOM_INFERENCE_OUT_DIR
os.makedirs(out_dir, exist_ok=True)
from tqdm import tqdm
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger()

# Load Hyperparameter
with open(best_params_path, "r") as f:
    best_params = json.load(f)

model = TemporalCNN(
    input_channels=1,
    num_classes=3,
    num_filters=best_params["num_filters"],
    dropout=best_params["dropout"]
).to(device)

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ============================================================
# 🔁 Alle Tiles durchlaufen
# ============================================================
for tile_file in tqdm(sorted(os.listdir(tile_dir))):

    if not tile_file.endswith(".feather"):
        continue

    tile_path = os.path.join(tile_dir, tile_file)
    filename  = os.path.splitext(tile_file)[0]
    logger.info(f"Starting predictions for tile {filename}")

    logger.info("Vor load_and_preprocess_data")
    X_tensor, id_tensor, input_length, scaler_data, fcc_date = load_and_preprocess_data(
        path=tile_path,
        scaler_path=scaler_path,
        mode="inference"
    )

    logger.info("Nach load_and_preprocess_data")
    X_tensor = X_tensor.to(device)

    with torch.no_grad():
        outputs = model(X_tensor)
        probs   = torch.softmax(outputs, dim=1)
        preds   = torch.argmax(probs, dim=1)

    preds = preds.cpu().numpy()
    probs = probs.cpu().numpy()

    # ================== DataFrame ==================
    df_out = pd.DataFrame({
        "pixel_id": id_tensor,
        "pred_class": preds + 1,
        "prob_class_1": probs[:, 0],
        "prob_class_2": probs[:, 1],
        "prob_class_3": probs[:, 2],
        "FCC_time": fcc_date
    })

    # pixel_id -> x,y
    df_out[["x", "y"]] = df_out["pixel_id"].str.split("_", expand=True)
    xs = df_out["x"].values.astype(np.int32)
    ys = df_out["y"].values.astype(np.int32)

    df_out["FCC_time"] = pd.to_datetime(df_out["FCC_time"], errors='coerce')
    df_out["FCC_time_num"] = df_out["FCC_time"].dt.strftime("%Y%m%d").astype(np.int32)

    res = 10  # Zielauflösung in Meter

    x_min_tile, x_max_tile = xs.min(), xs.max()
    y_min_tile, y_max_tile = ys.min(), ys.max()
    W = int((x_max_tile - x_min_tile)/res) + 1
    H = int((y_max_tile - y_min_tile)/res) + 1

    # Arrays initialisieren
    pred = np.zeros((H, W), dtype=np.uint8)
    p1 = np.zeros((H, W), dtype=np.float32)
    p2 = np.zeros((H, W), dtype=np.float32)
    p3 = np.zeros((H, W), dtype=np.float32)
    p4 = np.zeros((H, W), dtype=np.int32)

    # Pixel in Raster einfügen
    # Umwandeln von Meter → Raster-Index
    xs_idx = ((xs - xs.min()) / res).astype(int)
    ys_idx = ((ys.max() - ys) / res).astype(int)  # y-Achse invertiert für Rasterio

    pred[ys_idx, xs_idx] = df_out["pred_class"]
    p1[ys_idx, xs_idx] = df_out["prob_class_1"]
    p2[ys_idx, xs_idx] = df_out["prob_class_2"]
    p3[ys_idx, xs_idx] = df_out["prob_class_3"]
    p4[ys_idx, xs_idx] = df_out["FCC_time_num"]

    # Transform aus echten Koordinaten
    transform = from_origin(xs.min(), ys.max(), res, res)

    # GeoTIFF schreiben
    out_path = os.path.join(out_dir, f"tile_{filename}.tif")
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=H,
        width=W,
        count=5,
        dtype="float32",
        crs="EPSG:3035",
        transform=transform,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="LZW"
    ) as dst:
        dst.write(pred.astype("float32"), 1)
        dst.write(p1, 2)
        dst.write(p2, 3)
        dst.write(p3, 4)
        dst.write(p4, 5)

    logger.info(f"Tile {filename} GeoTIFF ready.")

logger.info("Alle Tiles fertig.")
