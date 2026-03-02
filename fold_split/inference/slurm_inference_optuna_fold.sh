#!/bin/bash

#SBATCH -J input_data_scaling
#SBATCH -D /dss/dsshome1/01/di97rov/ROOT_project/inference
#SBATCH -o /dss/dsshome1/01/di97rov/ROOT_project/logs/inference_optuna_fold.out
#SBATCH -e /dss/dsshome1/01/di97rov/ROOT_project/logs/inference_optuna_fold.err
#SBATCH --mail-user="christina.krause@stud-mail.uni-wuerzburg.de"
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --cluster=hpda2
#SBATCH --partition="hpda2_compute"
#SBATCH --ntasks=1
#SBATCH --mem=256gb
#SBATCH --cpus-per-task=8
#SBATCH --export=NONE
#SBATCH --get-user-env
#SBATCH --time=50:00:00

module load slurm_setup

PYTHON_BIN="/dss/dsshome1/01/di97rov/.local/share/mamba/envs/root/bin/python"
SCRIPT="/dss/dsshome1/01/di97rov/ROOT_project/inference/inference_optuna_fold.py"

TILE_DIR="/dss/dsstbyfs02/pn49ci/pn49ci-dss-0000/ROOT_input_inference"
OUT_DIR="/dss/dsshome1/01/di97rov/ROOT_project/inference/predictions_fold_optuna"
TRAINING_CSV="/dss/dsshome1/01/di97rov/ROOT_project/training_data/extracted_DI_polygons/all_polygons_time_series_wide_interpolated_6months.csv"
ROBUST_OUTPUT_DIR="/dss/dsshome1/01/di97rov/ROOT_project/output_180226/robust_validation"

"${PYTHON_BIN}" "${SCRIPT}" \
  --tile-dir "${TILE_DIR}" \
  --out-dir "${OUT_DIR}" \
  --training-csv "${TRAINING_CSV}" \
  --robust-output-dir "${ROBUST_OUTPUT_DIR}" \
  --group-col polygon_id \
  --class-col class \
  --selection-metric f1_macro
