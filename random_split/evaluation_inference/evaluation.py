import rasterio
import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import geopandas as gpd
from rasterio.features import geometry_mask
from config.paths import (
    RANDOM_EVAL_BAYERWALD_PRED_TIF,
    RANDOM_EVAL_BAYERWALD_SHP,
    RANDOM_EVAL_BAYERWALD_PLOT_PNG,
)


# Pfad zum TIFF
tif_path = RANDOM_EVAL_BAYERWALD_PRED_TIF
shp = gpd.read_file(RANDOM_EVAL_BAYERWALD_SHP)


with rasterio.open(tif_path) as src:
    band1 = src.read(1)  # Klassen
    band5 = src.read(5)  # FCC-Daten (YYYYMMDD)
    profile = src.profile

    out_shape = (src.height, src.width)
    transform = src.transform
    extent = [transform[2], transform[2] + transform[0]*band1.shape[1],  # xmin, xmax
          transform[5] + transform[4]*band1.shape[0], transform[5]]   # ymin, ymax
    mask = geometry_mask([geom for geom in shp.geometry],
                         transform=transform,
                         invert=True,  # invert=True → True innen, False außen
                         out_shape=out_shape)
    
    # 4️⃣ Anzahl Pixel innerhalb
    pixel_count = np.count_nonzero(mask)
    print(f"Pixel, die das Shapefile abdecken: {pixel_count}")

print("Min:", np.min(band1))
print("Max:", np.max(band1))
print("Unique non-zero values:", np.unique(band1[band1 != 0])[:10])

years = np.floor(band5 / 10000).astype(int)  # z.B. 20180523 → 2018

# Pixel mit FCC-Jahr ≠ 0
count_years = np.count_nonzero(years >= 2017)
print(f"Anzahl Pixel mit FCC-Jahr ≠ 0: {count_years}")

# Pixel mit Klassen 1,2,3 (maskiere NoData = -9999)
valid_classes = (band1 == 1) | (band1 == 2) | (band1 == 3)
count_classes = np.count_nonzero(valid_classes)
print(f"Anzahl Pixel mit Klassen 1,2,3: {count_classes}")

print(np.count_nonzero(band1==1))

valid_mask = (band1 == 1) & (years >= 2017)

count_class1_post2017 = np.count_nonzero(valid_mask)
print(f"Anzahl Pixel mit Klasse 1 und FCC-Jahr ≥ 2017: {count_class1_post2017}")

import matplotlib.colors as mcolors

# Farbmap: dunkelgrün = kein Disturbance, dann Gelb→Rot
cmap_colors = [
    "#006400",  # dunkelgrün = kein Disturbance
    "#ffff00",  # 2017 = gelb
    "#ff8000",  # 2018 = orange
    "#ff4000",  # 2019 = rötlich-orange
    "#ff0000",  # 2020 = rot
    "#800000",  # 2021 = dunkelrot
    "#660066",  # 2022 = lila
    "#800080",  # 2023 = magenta
    "#ff00ff",  # 2024 = pink
]

# Normierung: von 0 (kein Disturbance) bis 2024
cmap = mcolors.ListedColormap(cmap_colors)
bounds = [0, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
norm = mcolors.BoundaryNorm(bounds, cmap.N)

fig, ax = plt.subplots(1, 2, figsize=(16, 8))

masked_band = np.ma.masked_where(band1 <= 0, band1)

# Band 1 = Klassen
class_cmap = ListedColormap(["red", "yellow", "lightgreen"])
class_cmap.set_bad("lightgrey", alpha=0.1) 
class_bounds = [0.5, 1.5, 2.5, 3.5]
class_norm = BoundaryNorm(class_bounds, class_cmap.N)

im1 = ax[0].imshow(masked_band, cmap=class_cmap, norm=class_norm, extent=extent)
ax[0].set_title("Predicted Classes")

cbar1 = plt.colorbar(
    im1, ax=ax[0],
    ticks=[1, 2, 3],
    fraction=0.046, pad=0.04
)
cbar1.set_ticklabels(["Ausgeräumte Waldfläche", "Stehendes Totholz", "Gesunder Wald"])

# Band 5 = FCC-Jahr
masked_years = np.ma.masked_less(years, 2017)

im2 = ax[1].imshow(masked_years, cmap=cmap, norm=norm, extent=extent)
ax[1].set_title("FCC - Erstes Störjahr")
plt.colorbar(im2, ax=ax[1], fraction=0.046, pad=0.04, ticks=[0, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024],
             label="Jahr")

shp = shp.to_crs(src.crs)

shp.boundary.plot(ax=ax[0], edgecolor='grey', linewidth=1)
shp.boundary.plot(ax=ax[1], edgecolor='grey', linewidth=1)

plt.tight_layout()
plt.savefig(RANDOM_EVAL_BAYERWALD_PLOT_PNG, dpi=200)
plt.close()


'''
# Raster mit Shape ausschneiden
gdalwarp -cutline <path/to/nlp_bayerischerWald_3035.shp> -crop_to_cutline -dstnodata -9999 <path/to/bayern_mosaic_fold_optuna.tif> <path/to/pred_bayerWald.tif>
'''
