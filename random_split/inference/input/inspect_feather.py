import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.paths import SCALING_INPUT_FEATHER_DIR, SCALING_DIR



df_path = os.path.join(SCALING_INPUT_FEATHER_DIR, "di_ts_12steps_1.feather")

df = pd.read_feather(df_path)
print(df.head())
print(f"Shape: {df.shape}")

# Eindeutige Pixel IDs
unique_pixels = df["pixel_id_num"].unique()
unique_pixels_count = df["pixel_id_num"].nunique()
print(f"\nAnzahl eindeutiger Pixel: {unique_pixels_count}")

unique_time = df["time"].nunique()
print(f"\nAnzahl eindeutiger Zeitschritte DI: {unique_time}")
print(f"\nEindeutigeZeitschritte DI: {df['time'].unique()}")


unique_timestep = df["FCC_time"].nunique()
print(f"\nAnzahl eindeutiger Zeitschritte FCC: {unique_timestep}")


# Erstes Pixel auswählen
first_pixel_id = unique_pixels[5]
print(f"\nErstes Pixel ID: {first_pixel_id}")

# Zeitreihe für dieses Pixel extrahieren
pixel_ts = df[df["pixel_id_num"] == first_pixel_id].sort_values("time")
print(f"\nZeitreihe für Pixel {first_pixel_id}:")
print(pixel_ts[["time", "FCC_time"]])

# ---- alle di_t-Spalten holen ----
di_cols = [c for c in pixel_ts.columns if c.startswith("di_t")]

# Offset extrahieren (z.B. di_t-12 -> -12, di_t+3 -> 3)
def get_offset(col):
    s = col.replace("di_t", "")
    if s.startswith("+"):
        return int(s[1:])
    return int(s)

# sortieren nach zeitlicher Reihenfolge
di_cols = sorted(di_cols, key=get_offset)

# wir nehmen die erste Zeile dieses Pixels
row = pixel_ts.iloc[0]

x = [get_offset(c) for c in di_cols]
y = [row[c] for c in di_cols]

# ---- Plot ----
plt.figure(figsize=(12, 6))
plt.plot(x, y, marker='o')
plt.xlabel("Relativer Zeitschritt (t)")
plt.ylabel("DI")
plt.title(f"DI-Zeitfenster für Pixel {first_pixel_id}")
plt.grid(True)
plt.tight_layout()

plt.savefig(os.path.join(SCALING_DIR, f"pixel_{first_pixel_id}_timeseries1.png"))
print(f"\nPlot gespeichert als: pixel_{first_pixel_id}_timeseries1.png")
