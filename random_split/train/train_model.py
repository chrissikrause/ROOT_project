import argparse
import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import optuna

from utils.early_stopping import EarlyStopping
from utils.data_loader import load_and_preprocess_data
from models.temporal_cnn import TemporalCNN


# -------------------------------------------------------
# TRAINING
# -------------------------------------------------------
def train_model(
        model,
        criterion,
        optimizer,
        train_loader,
        val_loader,
        input_length,
        num_epochs,
        output_dir,
        log_dir="runs",
        trial=None,
        scheduler=None):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    trial_number = trial.number if trial is not None else "manual"
    os.makedirs(os.path.join(output_dir, f"trial_{trial_number}"), exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(output_dir, f"trial_{trial_number}", "tensorboard"))
    dummy_input = torch.randn(1, 1, input_length).to(device)
    writer.add_graph(model, dummy_input)

    early_stopping = EarlyStopping(
        patience=5,
        path=os.path.join(output_dir, f"trial_{trial_number}", f"trial_{trial_number}.pth"),
        monitor='val_loss'
    )

    train_losses, val_losses = [], []

    for epoch in range(num_epochs):

        # ---- TRAIN ----
        model.train()
        train_loss = 0
        for X_batch, y_batch, idxs in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        if scheduler:
            scheduler.step()

        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        writer.add_scalar("Loss/train", avg_train_loss, epoch)

        # ---- VALIDATION ----
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for X_batch, y_batch, idxs in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += y_batch.size(0)
                val_correct += (predicted == y_batch).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        val_accuracy = 100 * val_correct / val_total

        # ---- EARLY STOPPING ----
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch}")
            break

        # ---- OPTUNA ----
        if trial is not None:
            trial.report(avg_val_loss, step=epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        writer.add_scalar("Loss/val", avg_val_loss, epoch)
        writer.add_scalar("Accuracy/val", val_accuracy, epoch)
        print(f"Epoch [{epoch+1}/{num_epochs}] | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.2f}%")

    writer.close()

    # SPEICHERN DER LOSSES
    np.save(os.path.join(output_dir, f"trial_{trial_number}", "train_losses.npy"), train_losses)
    np.save(os.path.join(output_dir, f"trial_{trial_number}", "val_losses.npy"), val_losses)

    # PLOT
    plt.figure(figsize=(8,6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"trial_{trial_number}", "loss_epochs_val_test.png"))
    plt.close()

    return model


# -------------------------------------------------------
# INFERENCE MODE
# -------------------------------------------------------
def inference(
    model_path,
    data_path,
    scaler_path,
    out_path,
    best_params_path=None,
    num_filters=64,
    dropout=0.2
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading data for inference...")
    X, pixel_ids, input_length, _, _ = load_and_preprocess_data(
        data_path,
        mode="inference",
        scaler_path=scaler_path
    )

    if best_params_path is not None:
        with open(best_params_path, "r") as f:
            best_params = json.load(f)
        num_filters = best_params.get("num_filters", num_filters)
        dropout = best_params.get("dropout", dropout)

    model = TemporalCNN(
        input_channels=1,
        num_classes=3,
        num_filters=num_filters,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    preds = []
    batch_size = 4096

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = X[i:i+batch_size].to(device)
            pred = model(xb)
            preds.append(torch.argmax(pred, dim=1).cpu().numpy())

    preds = np.concatenate(preds)

    df_out = pd.DataFrame({
        "pixel_id_num": pixel_ids,
        "predicted_class": preds
    })

    df_out.to_feather(out_path)
    print("Inference complete:", out_path)


# -------------------------------------------------------
# MAIN: Training + Inference
# -------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "infer"], required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model_out", default="model.pth")
    parser.add_argument("--model_in", default=None)
    parser.add_argument("--scaler", default="scaler.npy")
    parser.add_argument("--output", default="predictions.feather")
    parser.add_argument("--best_params", default=None)
    parser.add_argument("--num_filters", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    args = parser.parse_args()

    if args.mode == "train":
        train_loader, val_loader, _, input_len, weights, _ = load_and_preprocess_data(args.data)
        model = TemporalCNN(1, 3)
        criterion = torch.nn.CrossEntropyLoss(weight=weights.cuda())
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        trained = train_model(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            input_length=input_len,
            num_epochs=50,
            output_dir="training_output"
        )

        torch.save(trained.state_dict(), args.model_out)
        print("Training finished → model saved to:", args.model_out)

    elif args.mode == "infer":
        inference(
            args.model_in,
            args.data,
            args.scaler,
            args.output,
            best_params_path=args.best_params,
            num_filters=args.num_filters,
            dropout=args.dropout
        )
