# ROOT Project

Pipeline zur Klassifikation von Waldzuständen auf Basis von Disturbance-Index-(DI)-Zeitreihen.

## Zielklassen
- `1`: ausgeräumte Waldflächen
- `2`: stehendes Totholz
- `3`: gesunder Wald

## Projektstruktur
```text
ROOT_project/
├── config/
│   ├── paths.py
│   └── parameters.py
├── data/
├── training_data/
├── models/
├── utils/
├── random_split/
├── fold_split/
├── logs/
├── environment.yml
└── Readme.md
```

## Environment aufsetzen
```bash
conda env create -f environment.yml
conda activate root-project
```

## Verwendete Libraries
- `numpy`
- `pandas`
- `scipy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `torch` / `pytorch`
- `torchvision`
- `tensorboard`
- `optuna`
- `xarray`
- `rioxarray`
- `rasterio`
- `geopandas`
- `shapely`
- `dask`
- `distributed` (`dask.distributed`)
- `tqdm`
- `openpyxl`
- `pyarrow`

## Zentrale Konfiguration
Alle Projektpfade sind in `config/paths.py` zentralisiert.

Wichtige Punkte:
- Default ist immer der lokale Repo-Pfad (über `ROOT_PROJECT_DIR`).
- Externe Speicherorte können per Umgebungsvariablen überschrieben werden (config.py):
  - `ROOT_PROJECT_DIR`
  - `ROOT_TS_DIR`
  - `RANDOM_INFERENCE_TILE_DIR`
  - `RANDOM_INFERENCE_OUT_DIR`
  - `SCALING_INPUT_FEATHER_DIR`
  - `FOLD_INFERENCE_TILE_DIR`


## Reproduzierbarer Ablauf
### 1) Trainingdaten erzeugen
```bash
python -m training_data.generate_training_data
```

### 2) Fold-basierte robuste Validierung (Group-CV + optional Holdout)
```bash
python fold_split/main_fold_optuna.py
```

Hinweis: Defaults (`--data-csv`, `--output-dir`) kommen aus `config/paths.py`.

### 3) Fold-Inference
```bash
python fold_split/inference/inference_optuna_fold.py
```

Hinweis: Defaults (`--tile-dir`, `--out-dir`, `--training-csv`, `--robust-output-dir`) kommen aus `config/paths.py`.

### 4) Random-Split Optuna-Workflow (Legacy)
```bash
python random_split/main_optuna.py
```

## Wichtige Skripte
- `training_data/generate_training_data.py`: Extraktion von DI-Zeitreihen aus Polygonen.
- `fold_split/main_fold_optuna.py`: robuster Trainings-/Validierungsworkflow inkl. Stratified Grouped K Fold und Holdout Regions zum Testen
- `fold_split/inference/inference_optuna_fold.py`: Inference inkl. optionalem finalem Refit.
- `random_split/main_optuna.py`: älterer Random-Split Workflow ohne Stratified Grouped K Fold.
- `random_split/inference/inference.py`: Inference für Random-Split-Artefakte.
