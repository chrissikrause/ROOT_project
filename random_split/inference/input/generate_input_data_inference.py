#!/usr/bin/env python3
"""
Extracts DI time series for all pixels in a tile,
only for those pixels that have an FCC disturbance timestep.
Each pixel gets ±WINDOW_SIZE timesteps around its disturbance time,
with one row per time step and constant pixel_id_num + timestep.
"""

import argparse
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray
from dask.distributed import Client, LocalCluster
import os
from shapely.geometry import box
import warnings
import logging
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.paths import (
    CODIERUNG_XLSX,
    SCALING_INPUT_FEATHER_DIR,
    ROOT_TS_DIR,
    FCC_TIF,
)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger()

os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

warnings.filterwarnings("ignore")


WINDOW_SIZE = 12

def extract_all_ts_tile_fast(tilenr):

    logger.info(f"\n🚀 FAST extraction for tile {tilenr}")

    WINDOW = WINDOW_SIZE

    # --- FCC lookup table ---
    fcc_xls_path = CODIERUNG_XLSX
    fcc_df = pd.read_excel(fcc_xls_path)
    fcc_df["FCC_Code"] = fcc_df["FCC_Code"].astype(int)
    fcc_df["time"] = pd.to_datetime(fcc_df["Date"])
    fcc_lookup = dict(zip(fcc_df["FCC_Code"] - 1, fcc_df["time"]))  # zero based

    out_dir = SCALING_INPUT_FEATHER_DIR
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"di_ts_{WINDOW}steps_{tilenr}.feather")
    if os.path.exists(out_file):
        logger.info("⚠️ exists → skip")
        return

    # --- Dask ---
    cluster = LocalCluster(n_workers=8, threads_per_worker=1, memory_limit="12GB")
    client = Client(cluster)

    # --- Load DI ---
    di_ts_path = ROOT_TS_DIR
    di_ts = xr.open_dataset(
        os.path.join(di_ts_path, f"di_diff_biweek_{tilenr}_35k.nc"),
        chunks={'x': 1024, 'y': 1024, 'time': -1}
    ).di.where(lambda x: x > -99999)

    # --- FCC ---
    fccl = rioxarray.open_rasterio(
        FCC_TIF,
        chunks={'x': 1024, 'y': 1024}
    ).squeeze()

    bbox = box(float(di_ts.x.min()), float(di_ts.y.min()),
               float(di_ts.x.max()), float(di_ts.y.max()))
    fccl = fccl.rio.clip([bbox], di_ts.rio.crs)

    # --- collect all disturbed pixels ---
    fcc_vals = np.asarray(fccl.values, dtype=np.int16)
    ys, xs = np.where(fcc_vals > 0)
    fcc_ts = fcc_vals[ys, xs] - 1

    valid = (fcc_ts > WINDOW) & (fcc_ts < len(di_ts.time) - WINDOW)
    ys, xs, fcc_ts = ys[valid], xs[valid], fcc_ts[valid]
    N = len(fcc_ts)
    logger.info(f"✔ {N:,} disturbed pixels")

    # --- build window indices ---
    offsets = np.arange(-WINDOW, WINDOW + 1)
    T = len(offsets)
    time_idx = fcc_ts[:, None] + offsets[None, :]

    # --- massive vectorized read ---
    da = di_ts.isel(
        y=xr.DataArray(ys, dims="pixel"),
        x=xr.DataArray(xs, dims="pixel"),
        time=xr.DataArray(time_idx, dims=("pixel", "window"))
    )

    # --- one single compute ---
    df = da.compute().to_dataframe("di").reset_index()

    # --- vectorized meta ---
    px = di_ts.x.values[xs].astype(int)
    py = di_ts.y.values[ys].astype(int)
    df["pixel_id_num"] = np.repeat(px.astype(str) + "_" + py.astype(str), T)
    df["timestep"] = np.repeat(fcc_ts + 1, T)
    df["FCC_time"] = np.repeat([fcc_lookup[i] for i in fcc_ts], T)
    df["relative_time"] = np.tile(
        [f"di_t{i:+d}".replace("+0", "0") for i in offsets],
        N
    )

    df = df[["pixel_id_num","timestep","FCC_time","time","relative_time","di"]]

    df.to_feather(out_file)
    client.close()
    cluster.close()
    logger.info("✅ done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilenr", type=int, default=None, help="Tile number")
    args = parser.parse_args()

    if args.tilenr is not None:
        extract_all_ts_tile_fast(args.tilenr)
    else:
        di_ts_path = ROOT_TS_DIR
        nc_files = sorted([f for f in os.listdir(di_ts_path) if f.endswith('.nc')])
        logger.info(f"Gefundene Dateien: {len(nc_files)}")
        for f in nc_files:
            try:
                tilenr = int(f.split('_')[3])
            except Exception:
                logger.info(f"Could not extract tile number from {f}, skipping.")
                continue
            extract_all_ts_tile_fast(tilenr)
