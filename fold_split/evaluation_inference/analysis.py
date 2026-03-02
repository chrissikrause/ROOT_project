import rasterio
import numpy as np
from config.paths import SCALING_BAYERN_PREDICTIONS_TIF

# --- Parameter ---
vrt_file = SCALING_BAYERN_PREDICTIONS_TIF
band_index = 1
pixel_size_m2 = 100  # 10x10 m

total_class_counts = {}

with rasterio.open(vrt_file) as src:
    print(f"Rastergröße: {src.width} x {src.height}")
    print(f"Blockstruktur: {src.block_shapes}")

    # GDAL-native Blockiteration (optimal für VRT!)
    for _, window in src.block_windows(band_index):

        data = src.read(
            band_index,
            window=window,
            masked=False
        )

        # nur valide Klassen
        mask = data > 0
        if not mask.any():
            continue

        values, counts = np.unique(data[mask], return_counts=True)

        # globale Statistik updaten
        for v, c in zip(values, counts):
            total_class_counts[int(v)] = total_class_counts.get(int(v), 0) + int(c)

# --- Ausgabe ---
print("\n=== Pixelstatistik pro Klasse ===")
for cls in sorted(total_class_counts):
    cnt = total_class_counts[cls]
    area_km2 = cnt * pixel_size_m2 / 1e6
    print(f"Class {cls}: {cnt:,} pixels, {area_km2:.2f} km²")
