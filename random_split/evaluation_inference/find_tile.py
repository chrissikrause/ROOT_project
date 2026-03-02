import rasterio
from pathlib import Path
import geopandas as gpd
from shapely.geometry import box
from config.paths import RANDOM_EVAL_BERCHTESGADEN_SHP, RANDOM_INFERENCE_OUT_DIR

# Get shapefile bounds of test area and define tif paths
shp_path = RANDOM_EVAL_BERCHTESGADEN_SHP
shp = gpd.read_file(shp_path)
shp_bounds = shp.total_bounds  # minx, miny, maxx, maxy
shp_union = shp.geometry.union_all()
print("Shapefile bounds:", shp_bounds)

tiles_folder = Path(RANDOM_INFERENCE_OUT_DIR)
tile_paths = list(tiles_folder.glob("tile_di_ts_12steps_*.tif")) 

# Function to find overlapping tif tiles for shapefile
def overlaps_partial(tile_bounds, shp_bounds):
    minx_s, miny_s, maxx_s, maxy_s = shp_bounds
    left, bottom, right, top = tile_bounds
    return not (right < minx_s or left > maxx_s or top < miny_s or bottom > maxy_s)

# Apply function
selected_tiles = []
for tile in tile_paths:
    with rasterio.open(tile) as src:
        tile_geom = box(*src.bounds)
        if tile_geom.intersects(shp_union):
            selected_tiles.append(tile)

if selected_tiles:
    print("Tiles that cover shapfile:")
    for t in selected_tiles:
        print(t.name)
else:
    print("No overlapping of tifs and shapefile.")

