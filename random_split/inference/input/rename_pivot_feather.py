import pandas as pd
import os
import re
from config.paths import SCALING_INPUTDATA_TEST_DIR

folder_path = SCALING_INPUTDATA_TEST_DIR

for file in os.listdir(folder_path):
    if file.endswith(".feather"):
        file_path = os.path.join(folder_path, file)
        df = pd.read_feather(file_path)

        # Spalte umbenennen, falls nötig
        if "pixel_id" in df.columns:
            df = df.rename(columns={"pixel_id": "pixel_id_num"})
            print(f"Spalte umbenannt: {file}")

        # Prüfen, ob schon Wide-Format existiert
        time_cols = [c for c in df.columns if str(c).startswith("di_t")]
        if len(time_cols) == 0:
            # Pivot auf Wide, aber time + FCC_time beibehalten
            df_wide = df.pivot(index="pixel_id_num", columns="relative_time", values="di")

            # Zeitspalten sortieren
            time_cols_sorted = sorted(df_wide.columns, key=lambda x: int(re.findall(r'-?\d+', x)[0]))
            df_wide = df_wide[time_cols_sorted]

            # Pixel-IDs wieder als Spalte
            df_wide["pixel_id_num"] = df["pixel_id_num"].unique()

            # --- Jetzt time + FCC_time hinzufügen ---
            # Wir nehmen die erste Zeit/FCC_time pro Pixel_id
            time_map = df.groupby("pixel_id_num")["time"].first()
            fcc_map = df.groupby("pixel_id_num")["FCC_time"].first()

            df_wide["FCC_time"] = df_wide["pixel_id_num"].map(fcc_map)

            # Index zurücksetzen und speichern
            df_wide.reset_index(drop=True, inplace=True)
            df_wide.to_feather(file_path)
            print(f"Pivotiert und gespeichert: {file}")
        else:
            print(f"Schon Wide-Format: {file}")
 
