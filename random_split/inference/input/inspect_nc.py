# Look at nc data structure, fcc timsteps and pixel per fcc timestep in DI nc

import xarray as xr
import rioxarray
import numpy as np
from shapely.geometry import box
import os
from config.paths import ROOT_TS_DIR, FCC_TIF
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# --- 1️⃣ DI Tile laden ---
ds_path = os.path.join(ROOT_TS_DIR, "di_diff_biweek_83_35k.nc")
ds = xr.open_dataset(ds_path)
print(ds)  # zeigt Shape, Dimensionen, Variablen

# --- 2️⃣ FCC-Layer laden ---
mask_path = FCC_TIF
fccl = rioxarray.open_rasterio(mask_path, chunks={"x": 1024, "y": 1024}).squeeze()

# --- 3️⃣ Clip auf DI Tile (optional, spart RAM) ---
bbox = box(float(ds.x.min()), float(ds.y.min()),
           float(ds.x.max()), float(ds.y.max()))
fccl = fccl.rio.clip([bbox], ds.rio.crs)

# --- 4️⃣ Pixel > 0 zählen ---
fcc_vals = np.asarray(fccl.values)  # falls Dask Array: fccl.data.compute()
n_disturbed_pixels = np.sum(fcc_vals > 0)
print(f"Anzahl gestörter Pixel in diesem Tile: {n_disturbed_pixels}")

# --- 5️⃣ Optional: Pixel pro FCC-Timestep ---
unique_ts, counts = np.unique(fcc_vals[fcc_vals>0], return_counts=True)
print("\nPixel pro FCC-Timestep:")
for ts, c in zip(unique_ts, counts):
    print(f"Timestep {ts}: {c} Pixel")

print(counts.sum())
