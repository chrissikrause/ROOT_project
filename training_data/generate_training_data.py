'''
This script extracts Disturbance Index time series 
for specified polygons with different forest classes (Cleared ares, Standing deadwood, Healthy forest)
around a observable baseline date (dt_0) where the status of the forest can be assessed by the user.

The time window of the extracted time series, crs and file paths can be specified by the user.
'''

# Import libraries
import geopandas as gpd
import pandas as pd
import numpy as np
import xarray as xr
import rioxarray
import os
import dask
from shapely.geometry import Point


# Get parameters to call function
from config.paths import nc_path, polygon_folder, output_folder
from config.parameters import crs_epsg, time_window_months


# Function to extract the time series from the polygons
def extract_time_series_from_polygons(nc_path, filepath, crs_epsg=3035, time_window_months=6):
    polygons_gdf = gpd.read_file(filepath).to_crs(epsg=crs_epsg)
    print("read polygons")

    # Rename col if qgis cut the name
    if "Flight_Dat" in polygons_gdf.columns and "Flight_Date" not in polygons_gdf.columns:
        polygons_gdf = polygons_gdf.rename(columns={"Flight_Dat": "Flight_Date"})

    ds = xr.open_dataset(nc_path, chunks={})
    ds = ds.rio.write_crs(f"EPSG:{crs_epsg}")

    all_time_series = []

    for idx, row in polygons_gdf.iterrows():
        polygon = row.geometry
        polygon_id = row['polygon_id']
        class_label = row.get('class', np.nan)
        flight_date = pd.to_datetime(row.get('Flight_Date', pd.NaT), errors='coerce')

        # tz-naive → UTC tz-aware
        if flight_date.tzinfo is None:
            flight_date = flight_date.tz_localize('UTC')

        # Training data can only be extracted for polygons with a valid flight date (later dt_0)
        if pd.isna(flight_date):
            print(f"Kein gültiges Flight_Date für Polygon {polygon_id}. Übersprungen.")
            continue

        # Clip DI-time series data to polygon extent
        try:
            clipped = ds.rio.clip([polygon], crs=f"EPSG:{crs_epsg}", drop=True, invert=False)
        except Exception as e:
            print(f"Fehler beim Clippen für Polygon {polygon_id}: {e}")
            continue

        try:
            di_data = clipped['di']
            ts_df = di_data.to_series().reset_index(name='di')
            print("Turned df to series")

            # Filter: Extract ±6 months of DI-time series around Flight_Date (dt_0)
            start_date = (flight_date - pd.DateOffset(months=time_window_months))
            end_date   = (flight_date + pd.DateOffset(months=time_window_months))

            if ts_df['time'].dt.tz is None:
                ts_df['time'] = ts_df['time'].dt.tz_localize('UTC')
            ts_df = ts_df[(ts_df['time'] >= start_date) & (ts_df['time'] <= end_date)]
            print (f"Start: {start_date}, End: {end_date}")

            if ts_df.empty:
                print(f"Keine Daten im defininerten Zeitraum Monate für Polygon {polygon_id}")
                continue

            ts_df['polygon_id'] = polygon_id
            ts_df['class'] = class_label
            ts_df['Flight_Date'] = flight_date

            ts_df['rel_week'] = ((ts_df['time'] - flight_date).dt.days // 7)
            ts_df['time_str'] = ts_df['rel_week'].apply(lambda x: f"di_t{int(x):+}")

            # Create point geomtries from pixel ccordinates
            ts_df['point'] = ts_df.apply(lambda row: Point(row['x'], row['y']), axis=1)

            # Filter only points that lie inside the polygon to avoid edge noise in the training data
            ts_df = ts_df[ts_df['point'].apply(lambda p: polygon.contains(p))]
            all_time_series.append(ts_df)
            print(f"appended timeseries for polygon {polygon_id}")

        except Exception as e:
            print(f"Fehler beim Extrahieren für Polygon {polygon_id}: {e}")
            continue

    return all_time_series

# Function to iterate over all polygons in a folder and extract the respective time series
def extract_time_series_from_polygon_folder(nc_path, polygon_folder, output_folder, crs_epsg=3035, time_window_months=6):

    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    time_tag = f"{time_window_months}months"
    all_time_series = []

    for filename in os.listdir(polygon_folder):
        if filename.endswith((".gpkg", ".shp", ".geojson")):
            filepath = os.path.join(polygon_folder, filename)
            print(f"\nVerarbeite: {filename}")
            ts_list = extract_time_series_from_polygons(
                nc_path=nc_path,
                filepath=filepath,
                crs_epsg=crs_epsg,
                time_window_months=time_window_months
            )
            all_time_series.extend(ts_list)

    if not all_time_series:
        print("Keine gültigen Zeitreihen aus allen Dateien gefunden.")
        return

    # Long Format speichern
    final_df = pd.concat(all_time_series, ignore_index=True)
    final_df['pixel_id'] = (
        final_df['x'].astype(int).astype(str) + "_" +
        final_df['y'].astype(int).astype(str)
    )

    final_df.reset_index(drop=True, inplace=True)

    print(f"Gesamtanzahl Zeilen: {len(final_df)}")

    long_csv = os.path.join(output_folder, f"all_polygons_time_series_long_{time_tag}.csv")
    final_df.to_csv(long_csv, index=False)

    # Wide Format erstellen
    wide_df = final_df.pivot_table(
        index=['polygon_id', 'pixel_id', 'x', 'y', 'class'],
        columns='time_str',
        values='di'
    ).reset_index()
    print(f"Successfully created wide format with {len(wide_df)} rows")

    # Flight_Date hinzufügen
    date_info = final_df[['polygon_id', 'Flight_Date']].drop_duplicates()
    wide_df = wide_df.merge(date_info, on='polygon_id', how='left')

    # Speichern der "rohen" Wide-Tabelle (mit NaNs)
    raw_wide_csv = os.path.join(output_folder, f"all_polygons_time_series_wide_raw_{time_tag}.csv")
    wide_df.to_csv(raw_wide_csv, index=False)
    print("Raw Wide-Tabelle gespeichert")
    

# Call function
extract_time_series_from_polygon_folder(
    nc_path= nc_path,
    polygon_folder= polygon_folder,
    output_folder= output_folder,
    crs_epsg=crs_epsg,
    time_window_months=time_window_months
)

