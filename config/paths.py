"""Centralized project paths.

Defaults are local to the checked-out repository and can be overridden via
environment variables if needed on HPC systems.
"""

import os


ROOT_PROJECT_DIR = os.environ.get(
    "ROOT_PROJECT_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
)

# -----------------------------
# Core data paths
# -----------------------------
DATA_DIR = os.path.join(ROOT_PROJECT_DIR, "data")
TRAINING_DATA_DIR = os.path.join(ROOT_PROJECT_DIR, "training_data")
TRAINING_POLYGONS_DIR = os.path.join(DATA_DIR, "training_polygons")
EXTRACTED_DI_POLYGONS_DIR = os.path.join(TRAINING_DATA_DIR, "extracted_DI_polygons")

DI_REFERENCE_NC = os.path.join(DATA_DIR, "di_diff_biweek_42_35k.nc")
FCC_TIF = os.path.join(DATA_DIR, "fcc_15122024_bav.tiff")
CODIERUNG_XLSX = os.path.join(DATA_DIR, "Codierung_Schadzeitpunkte.xlsx")
MERGED_POLYGONS_GPKG = os.path.join(TRAINING_POLYGONS_DIR, "merged.gpkg")

# Optional external DI tile source directory (override on HPC)
ROOT_TS_DIR = os.environ.get("ROOT_TS_DIR", os.path.join(DATA_DIR, "ROOT_ts"))

# -----------------------------
# Generated training CSVs
# -----------------------------
TRAINING_WIDE_RAW_6M = os.path.join(
    EXTRACTED_DI_POLYGONS_DIR, "all_polygons_time_series_wide_raw_6months.csv"
)
TRAINING_WIDE_INTERPOLATED_6M = os.path.join(
    EXTRACTED_DI_POLYGONS_DIR, "all_polygons_time_series_wide_interpolated_6months.csv"
)

# -----------------------------
# Output roots
# -----------------------------
RANDOM_SPLIT_DIR = os.path.join(ROOT_PROJECT_DIR, "random_split")
FOLD_SPLIT_DIR = os.path.join(ROOT_PROJECT_DIR, "fold_split")

RANDOM_SPLIT_OUTPUT_DIR = os.path.join(RANDOM_SPLIT_DIR, "output_15122025")
RANDOM_SPLIT_WEIGHTS_6M_DIR = os.path.join(RANDOM_SPLIT_OUTPUT_DIR, "weights_6months")
RANDOM_SPLIT_TRIALS_DIR = os.path.join(RANDOM_SPLIT_WEIGHTS_6M_DIR, "trials")
RANDOM_SPLIT_BEST_TRIAL_MODEL = os.path.join(
    RANDOM_SPLIT_TRIALS_DIR, "trial_30", "trial_30.pth"
)
RANDOM_SPLIT_BEST_PARAMS_JSON = os.path.join(RANDOM_SPLIT_WEIGHTS_6M_DIR, "best_params.json")
RANDOM_SPLIT_SCALER_NPY = os.path.join(RANDOM_SPLIT_WEIGHTS_6M_DIR, "scaler.npy")

FOLD_SPLIT_OUTPUT_DIR = os.path.join(FOLD_SPLIT_DIR, "output_18022026")
FOLD_SPLIT_GROUP_CV_DIR = os.path.join(FOLD_SPLIT_OUTPUT_DIR, "group_cv")
FOLD_SPLIT_HOLDOUT_DIR = os.path.join(FOLD_SPLIT_OUTPUT_DIR, "out_of_region_holdout")

# -----------------------------
# Inference paths
# -----------------------------
RANDOM_INFERENCE_DIR = os.path.join(RANDOM_SPLIT_DIR, "inference")
RANDOM_INFERENCE_INPUT_DIR = os.path.join(RANDOM_INFERENCE_DIR, "input")
RANDOM_INFERENCE_OUTPUT_BAYERN_DIR = os.path.join(RANDOM_INFERENCE_DIR, "output_bayern")
RANDOM_INFERENCE_TILE_DIR = os.environ.get(
    "RANDOM_INFERENCE_TILE_DIR",
    os.path.join(ROOT_PROJECT_DIR, "inference", "input_data_pivot"),
)
RANDOM_INFERENCE_OUT_DIR = os.environ.get(
    "RANDOM_INFERENCE_OUT_DIR",
    os.path.join(ROOT_PROJECT_DIR, "inference", "predictions"),
)

SCALING_DIR = os.path.join(ROOT_PROJECT_DIR, "inference")
SCALING_INPUTDATA_TEST_DIR = os.path.join(SCALING_DIR, "inputdata_test")
SCALING_INPUT_FEATHER_DIR = "/dss/dsstbyfs02/pn49ci/pn49ci-dss-0000/ROOT_input_inference"

SCALING_BAYERN_PREDICTIONS_TIF = os.path.join(
    SCALING_DIR, "bayern_predictions", "bayern_mosaic.tif"
)

FOLD_INFERENCE_DIR = os.path.join(FOLD_SPLIT_DIR, "inference")
FOLD_INFERENCE_PREDICTIONS_DIR = os.path.join(FOLD_INFERENCE_DIR, "predictions_fold_optuna")
FOLD_INFERENCE_TILE_DIR = os.environ.get(
    "FOLD_INFERENCE_TILE_DIR",
    os.path.join(ROOT_PROJECT_DIR, "scaling", "input_data_pivot"),
)
FOLD_INFERENCE_BAYERN_MOSAIC = os.path.join(
    FOLD_INFERENCE_DIR, "bayern", "bayern_mosaic_fold_optuna.tif"
)

# -----------------------------
# Evaluation paths
# -----------------------------
FOLD_EVAL_DIR = os.path.join(FOLD_SPLIT_DIR, "evaluation_inference")
RANDOM_EVAL_DIR = os.path.join(RANDOM_SPLIT_DIR, "evaluation_inference")
EVAL_BERCHTESGADEN_SHP = os.path.join(
    FOLD_EVAL_DIR, "berchtesgarden", "nlp_berchtesgarden_3035.shp"
)
EVAL_BAYERWALD_SHP = os.path.join(
    FOLD_EVAL_DIR, "bayerWald", "nlp_bayerischerWald_3035.shp"
)
EVAL_BAYERWALD_PRED_TIF = os.path.join(FOLD_EVAL_DIR, "bayerWald", "pred_bayerWald.tif")
EVAL_BAYERWALD_PLOT_PNG = os.path.join(FOLD_EVAL_DIR, "bayerWald", "predClass_bayerWald.png")
RANDOM_EVAL_BERCHTESGADEN_SHP = os.path.join(
    RANDOM_EVAL_DIR, "berchtesgarden", "nlp_berchtesgarden_3035.shp"
)
RANDOM_EVAL_BAYERWALD_SHP = os.path.join(
    RANDOM_EVAL_DIR, "bayerWald", "nlp_bayerischerWald_3035.shp"
)
RANDOM_EVAL_BAYERWALD_PRED_TIF = os.path.join(RANDOM_EVAL_DIR, "bayerWald", "pred_bayerWald.tif")
RANDOM_EVAL_BAYERWALD_PLOT_PNG = os.path.join(RANDOM_EVAL_DIR, "bayerWald", "predClass_bayerWald.png")

# -----------------------------
# Misc helper outputs
# -----------------------------
TRAINING_CHECK_DIR = os.path.join(TRAINING_DATA_DIR, "check_training_data")
TRAINING_CHECK_PLOT_PREFIX = os.path.join(
    TRAINING_CHECK_DIR, "random_3classes_timeseries_with_fcc"
)
TRAINING_CHECK_WITHIN_CSV = os.path.join(TRAINING_CHECK_DIR, "fcc_within_range.csv")
TRAINING_CHECK_OUTSIDE_CSV = os.path.join(TRAINING_CHECK_DIR, "fcc_outside_range.csv")


# -----------------------------
# Backward-compatible aliases
# -----------------------------
nc_path = DI_REFERENCE_NC
polygon_folder = TRAINING_POLYGONS_DIR
output_folder = EXTRACTED_DI_POLYGONS_DIR
