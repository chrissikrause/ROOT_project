import random
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from config.paths import (
    TRAINING_WIDE_INTERPOLATED_6M,
    FCC_TIF,
    CODIERUNG_XLSX,
    TRAINING_CHECK_PLOT_PREFIX,
    TRAINING_CHECK_WITHIN_CSV,
    TRAINING_CHECK_OUTSIDE_CSV,
)

# -----------------------------
# INPUTS
# -----------------------------
TS_CSV = TRAINING_WIDE_INTERPOLATED_6M

# -----------------------------
# OUTPUTS
# -----------------------------
OUT_PLOT = f"{TRAINING_CHECK_PLOT_PREFIX}.png"
OUT_WITHIN = TRAINING_CHECK_WITHIN_CSV
OUT_OUTSIDE = TRAINING_CHECK_OUTSIDE_CSV

# -----------------------------
# Jeder Zeitschritt = 1 Woche
# -----------------------------
STEP_WEEKS = 1

# -----------------------------
# Klassen-Layout
# (falls deine Klassenwerte anders sind, hier anpassen)
# -----------------------------
CLASS_META = {
    1: {"title": "Ausgeräumter Wald", "color": "red"},
    2: {"title": "Stehendes Totholz", "color": "#b59b4c"},
    3: {"title": "Gesunder Wald", "color": "green"},
}

def parse_t_offset(colname: str):
    m = re.match(r"^di_t([+-]\d+)$", colname.strip())
    if not m:
        return None
    return int(m.group(1))

def build_timeseries_for_row(row: pd.Series, di_cols: list[str]) -> pd.DataFrame:
    flight_date = pd.to_datetime(row["Flight_Date"])
    steps, values, dates, labels = [], [], [], []

    for c in di_cols:
        off = parse_t_offset(c)
        if off is None:
            continue
        v = row[c]

        # 2-Wochen-Schritte:
        d = flight_date + pd.DateOffset(weeks=STEP_WEEKS * off)

        steps.append(off)
        values.append(np.nan if pd.isna(v) else float(v))
        dates.append(d)
        labels.append(f"d{off:+d}")

    ts = pd.DataFrame({"step": steps, "date": dates, "value": values, "step_label": labels})
    ts = ts.sort_values("step").reset_index(drop=True)
    return ts

def load_code_to_date_mapping(xlsx_path: str) -> dict:
    df = pd.read_excel(xlsx_path)
    if df.shape[1] < 2:
        raise ValueError("schadezitpunkte.xlsx muss mind. 2 Spalten haben: FCC_Code und Date")

    code_col = df.columns[0]
    date_col = df.columns[1]

    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")

    mapping = {}
    for _, r in df.iterrows():
        code = r[code_col]
        date = r[date_col]
        if pd.isna(code) or int(code) == 0 or pd.isna(date):
            continue
        mapping[int(code)] = pd.Timestamp(date).normalize()
    return mapping

def sample_fcc_code_at_xy(fcc_tif: str, x: float, y: float):
    with rasterio.open(fcc_tif) as src:
        val = next(src.sample([(x, y)]))[0]
        if val is None or np.isnan(val):
            return None
        try:
            code = int(val)
        except Exception:
            return None
        if code == 0:
            return None
        return code

def plot_one(ax, ts: pd.DataFrame, title: str, color: str, fcc_date: pd.Timestamp | None):
    ax.plot(ts["date"], ts["value"], color=color, linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("T-Schritte")
    ax.grid(True, alpha=0.5)

    tick_idx = np.arange(0, len(ts), 5)
    ax.set_xticks(ts["date"].iloc[tick_idx])
    ax.set_xticklabels(ts["step_label"].iloc[tick_idx], rotation=45, ha="right")

    if fcc_date is not None and pd.notna(fcc_date):
        ax.axvline(fcc_date, linestyle="--", linewidth=1, color="black", alpha=0.7)
        ymax = np.nanmax(ts["value"].values) if np.isfinite(np.nanmax(ts["value"].values)) else 1.0
        ax.text(fcc_date, ymax, "FCC", rotation=90, va="bottom", ha="left", fontsize=9, alpha=0.8)

def main():
    random.seed()

    df = pd.read_csv(TS_CSV)
    
    for col in ["x", "y", "class", "Flight_Date"]:
        if col not in df.columns:
            raise ValueError(f"Spalte fehlt in {TS_CSV}: {col}")

    df["Flight_Date"] = pd.to_datetime(df["Flight_Date"], errors="coerce")

    di_cols = [c for c in df.columns if c.startswith("di_t")]
    if not di_cols:
        raise ValueError("Keine di_t*-Spalten gefunden (z.B. di_t+0, di_t-1, ...).")

    code2date = load_code_to_date_mapping(CODIERUNG_XLSX)

    fcc_codes, fcc_dates, ts_starts, ts_ends, in_ranges = [], [], [], [], []
   
    print("Sampling FCC raster und prüfe Range...")
    for idx, row in df.iterrows():
        x = float(row["x"])
        y = float(row["y"])

        code = sample_fcc_code_at_xy(FCC_TIF, x, y)
        fcc_codes.append(code)

        fcc_date = code2date.get(code) if code is not None else pd.NaT
        fcc_dates.append(fcc_date)

        ts = build_timeseries_for_row(row, di_cols)
        ts_valid = ts.dropna(subset=["value"]).copy()

        if ts_valid.empty or pd.isna(row["Flight_Date"]):
            ts_start, ts_end, in_range = pd.NaT, pd.NaT, False
        else:
            ts_start = ts_valid["date"].min()
            ts_end = ts_valid["date"].max()
            in_range = pd.notna(fcc_date) and (ts_start <= fcc_date <= ts_end)

        ts_starts.append(ts_start)
        ts_ends.append(ts_end)
        in_ranges.append(in_range)

        if (idx + 1) % 500 == 0:
            print(f"  ...{idx+1}/{len(df)}")

    df_out = df.copy()
    df_out["fcc_code"] = fcc_codes
    df_out["fcc_date"] = pd.to_datetime(fcc_dates, errors="coerce")
    df_out["ts_start"] = pd.to_datetime(ts_starts, errors="coerce")
    df_out["ts_end"] = pd.to_datetime(ts_ends, errors="coerce")
    df_out["fcc_in_range"] = in_ranges

    within = df_out[df_out["fcc_in_range"] == True].copy()
    outside = df_out[df_out["fcc_in_range"] == False].copy()

    within.to_csv(OUT_WITHIN, index=False)
    outside.to_csv(OUT_OUTSIDE, index=False)
    print(f"Wrote: {OUT_WITHIN} ({len(within)} rows)")
    print(f"Wrote: {OUT_OUTSIDE} ({len(outside)} rows)")


    # -----------------------------
    # Wie viele Random-Plots?
    # -----------------------------
    N_RANDOM_PLOTS = 10

    plt.style.use("ggplot")

    for i in range(N_RANDOM_PLOTS):
        print(f"\nErzeuge Random-Plot {i+1}/{N_RANDOM_PLOTS}")

        # Random pick je Klasse (neu pro Plot)
        picks = {}
        for cls in CLASS_META:
            sub = df_out[df_out["class"] == cls]
            picks[cls] = None if sub.empty else sub.sample(
                n=1,
                random_state=random.randint(0, 10**9)
            ).iloc[0]

        fig, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
        axes[0].set_ylabel("DT-Wert")

        for ax, (cls, meta) in zip(axes, CLASS_META.items()):
            row = picks.get(cls)

            if row is None:
                ax.set_title(meta["title"])
                ax.text(0.5, 0.5, "Keine Daten", ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue

            ts = build_timeseries_for_row(row, di_cols)
            fcc_date = row["fcc_date"] if pd.notna(row["fcc_date"]) else None

            plot_one(ax, ts, meta["title"], meta["color"], fcc_date)

        fig.tight_layout()

        out_path = OUT_PLOT.replace(".png", f"_{i+1:02d}.png")
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        print(f"Wrote plot: {out_path}")


if __name__ == "__main__":
    main()
