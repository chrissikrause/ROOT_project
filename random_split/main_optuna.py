'''
This script uses the Optuna framework for hyperparameter optimization of a Temporal CNN
to classify DI-time series
'''

import optuna
import torch
import torch.nn as nn
import os
from optuna.pruners import MedianPruner
import sys
import json
from sklearn.metrics import precision_score, recall_score, f1_score

RANDOM_SPLIT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(RANDOM_SPLIT_DIR, ".."))
if RANDOM_SPLIT_DIR not in sys.path:
    sys.path.insert(0, RANDOM_SPLIT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.temporal_cnn import TemporalCNN
from utils.data_loader import load_and_preprocess_data
from train.train_model import train_model
from test.evaluate_model import evaluate_model
from config.paths import (
    TRAINING_WIDE_RAW_6M,
    RANDOM_SPLIT_WEIGHTS_6M_DIR,
)


def objective(trial, train_loader, val_loader, input_length, weights, output_dir, time_tag):
    # Define hyperparameter search
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    num_filters = trial.suggest_categorical("num_filters", [16, 32, 64, 128])
    dropout = trial.suggest_float("dropout", 0.1, 0.5)

    # Compute on GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = weights.to(device)

    # Build model
    model = TemporalCNN(input_channels=1, num_classes=3, num_filters=num_filters, dropout=dropout).to(device)

    # Weighted Cross Entropy Loss
    criterion = nn.CrossEntropyLoss(weight=weights) # None

    # Test different Optimizer
    optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "SGD", "RMSprop"])
    if optimizer_name == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_name == "RMSprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=lr)


    num_epochs = 50
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Train model
    trained_model = train_model(
        model,
        criterion,
        optimizer,
        train_loader,
        val_loader,
        input_length,
        num_epochs=num_epochs,
        output_dir=trial_output_dir,
        log_dir=os.path.join(trial_output_dir, "tensorboard"),
        trial=trial,
        scheduler=scheduler,
        
    )

    # Get vall acc and loss
    model.eval()
    val_loss = 0.0
    val_total = 0
    val_correct = 0
    all_preds_list = []
    all_labels_list = []

    with torch.no_grad():
        for X_batch, y_batch, _ in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)

            val_total += y_batch.size(0)
            val_correct += (predicted == y_batch).sum().item()

            all_preds_list.extend(predicted.cpu().numpy())  # zurück auf CPU fürs Logging
            all_labels_list.extend(y_batch.cpu().numpy())

    avg_val_loss = val_loss / len(val_loader)
    val_acc = val_correct / val_total


    # Calculate Precision, Recall, F1
    precision = precision_score(all_labels_list, all_preds_list, average="weighted", zero_division=0)
    recall = recall_score(all_labels_list, all_preds_list, average="weighted", zero_division=0)
    f1 = f1_score(all_labels_list, all_preds_list, average="weighted", zero_division=0)

    # Write to json summary
    summary = {
        "trial_number": trial.number,
        "value": avg_val_loss,
        "accuracy": val_acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "params": trial.params,
    }
    
    trial_subdir = os.path.join(trial_output_dir, f"trial_{trial.number}")
    os.makedirs(trial_subdir, exist_ok=True)

    summary_path = os.path.join(trial_subdir, f"trial_{trial.number}_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return avg_val_loss  # or: return 1.0 - val_acc




if __name__ == "__main__":
    
    # Parameter definition
    time_tag = "6months"

    base_output_dir = f"/dss/dsshome1/01/di97rov/ROOT_project/output_random_split/weights/{time_tag}/"
    os.makedirs(base_output_dir, exist_ok=True)
    trial_output_dir = os.path.join(base_output_dir, "trials")
    os.makedirs(trial_output_dir, exist_ok=True)
    input_csv_path = f"/dss/dsshome1/01/di97rov/ROOT_project/training_data/extracted_DI_polygons/all_polygons_time_series_wide_raw_{time_tag}.csv"

    # Data loading and preprocessing
    scaler_path = os.path.join(base_output_dir, "scaler.npy")
    split_path = os.path.join(base_output_dir, "splits.npy")


    train_loader, val_loader, test_loader, input_length, weights, splits = \
        load_and_preprocess_data(
            input_csv_path,
            scaler_path=scaler_path,
            split_path=split_path,
            mode="train"
        )


    study = optuna.create_study(
        direction="minimize",
        pruner=MedianPruner(n_warmup_steps=5, n_startup_trials=3)
    )
    
    study.optimize(
    lambda trial: objective(
        trial,
        train_loader=train_loader,
        val_loader=val_loader,
        input_length=input_length,
        weights=weights,
        output_dir=base_output_dir,
        time_tag=time_tag
    ),
    n_trials=50
)

    best_trial = study.best_trial
    best_trial_number = best_trial.number
    best_params = best_trial.params


    with open(os.path.join(base_output_dir, "best_params.json"), "w") as f:
        json.dump(best_params, f, indent=2)

    with open(os.path.join(base_output_dir, "best_trial_number.txt"), "w") as f:
        f.write(str(best_trial_number))

    df = study.trials_dataframe()
    df.to_csv(os.path.join(base_output_dir, f"optuna_results_{time_tag}.csv"), index=False)
    

    # Reconstruct best model
    with open(os.path.join(base_output_dir, "best_params.json"), "r") as f:
        best_params = json.load(f)
    model = TemporalCNN(
        input_channels=1,
        num_classes=3,
        num_filters=best_params["num_filters"],
        dropout=best_params["dropout"]
    )

    best_model_path = os.path.join(trial_output_dir, f"trial_{best_trial_number}", f"trial_{best_trial_number}.pth")
    model.load_state_dict(torch.load(best_model_path, map_location="cpu"))

    evaluate_model(model, test_loader, trial_number=best_trial_number, base_output_dir=base_output_dir, trial_output_dir=trial_output_dir)