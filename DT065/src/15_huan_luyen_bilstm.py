
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import time
import random

from importlib import import_module
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BiLSTM = import_module("13_mo_hinh_bilstm").BiLSTM

# 1. Cau hinh thuc nghiem
SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
LR = 0.001
PATIENCE = 5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

device = torch.device("cpu")

# 2. Doc tu dien
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

# 3. Doc du lieu
def load_dataset(path):
    with np.load(path) as data:
        X = torch.tensor(
            data["X"], dtype=torch.long
        )

        y = torch.tensor(
            data["y"], dtype=torch.float32
        ).reshape(-1)

    return TensorDataset(X, y)


train_data = load_dataset(
    "owasp_train_encoded.npz"
)

val_data = load_dataset(
    "owasp_val_encoded.npz"
)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# 4. Khoi tao mo hinh
model_config = {
    "vocab_size": len(vocab),
    "embedding_dim": 128,
    "hidden_dim": 64,
    "dropout": 0.3,
    "pad_idx": vocab["<PAD>"]
}

model = BiLSTM(**model_config).to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)

# 5. Tinh cac chi so danh gia
def calculate_metrics(labels, predictions):

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(
            labels, predictions
        ),
        "precision": precision_score(
            labels, predictions,
            zero_division=0
        ),
        "recall": recall_score(
            labels, predictions,
            zero_division=0
        ),
        "f1": f1_score(
            labels, predictions,
            zero_division=0
        ),
        "fpr": fp / (fp + tn) if fp + tn else 0,
        "fnr": fn / (fn + tp) if fn + tp else 0
    }


# 6. Huan luyen hoac danh gia mot epoch
def run_epoch(loader, training=False):

    model.train(training)

    total_loss = 0
    all_labels = []
    all_predictions = []

    with torch.set_grad_enabled(training):

        for batch_idx, (X, y) in enumerate(loader):

            X = X.to(device)
            y = y.to(device)

            if training:
                optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

            total_loss += loss.item() * len(y)

            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities >= 0.5
            ).long()

            all_labels.extend(
                y.detach().cpu().long().tolist()
            )

            all_predictions.extend(
                predictions.detach().cpu().tolist()
            )

            if training and (batch_idx + 1) % 10 == 0:
                print(
                    f"  Batch {batch_idx + 1}/{len(loader)}"
                    f" - Loss: {loss.item():.4f}",
                    flush=True
                )

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = (
        total_loss / len(loader.dataset)
    )

    return metrics


# 7. Bat dau huan luyen
history = []
best_f1 = -1
best_epoch = 0
wait = 0

start_time = time.time()

print("Thiet bi:", device)
print("So mau Train:", len(train_data))
print("So mau Validation:", len(val_data))
print("So batch Train:", len(train_loader))

print("\nBAT DAU HUAN LUYEN BILSTM")

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.time()

    print(f"\nEpoch {epoch}/{EPOCHS}")

    train_metrics = run_epoch(
        train_loader,
        training=True
    )

    val_metrics = run_epoch(
        val_loader,
        training=False
    )

    elapsed = time.time() - epoch_start

    row = {
        "epoch": epoch,
        "time_seconds": elapsed
    }

    for key, value in train_metrics.items():
        row["train_" + key] = value

    for key, value in val_metrics.items():
        row["val_" + key] = value

    history.append(row)

    print(
        f"Train Loss: {train_metrics['loss']:.4f}"
        f" | Train F1: {train_metrics['f1']:.4f}"
    )

    print(
        f"Val Loss: {val_metrics['loss']:.4f}"
        f" | Val F1: {val_metrics['f1']:.4f}"
    )

    print(
        f"Val Precision: {val_metrics['precision']:.4f}"
        f" | Val Recall: {val_metrics['recall']:.4f}"
    )

    print(
        f"Val FPR: {val_metrics['fpr']:.4f}"
        f" | Val FNR: {val_metrics['fnr']:.4f}"
    )

    print(f"Thoi gian epoch: {elapsed:.2f} giay")

    # Luu checkpoint tot nhat theo Validation F1
    if val_metrics["f1"] > best_f1:

        best_f1 = val_metrics["f1"]
        best_epoch = epoch
        wait = 0

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "vocab": vocab,
            "max_len": 1024,
            "threshold": 0.5,
            "val_metrics": val_metrics,
            "seed": SEED
        }, "bilstm_best.pt")

        print("Da luu checkpoint tot nhat")

    else:
        wait += 1

    # Luu lich su sau moi epoch
    pd.DataFrame(history).to_csv(
        "bilstm_training_history.csv",
        index=False
    )

    if wait >= PATIENCE:
        print("\nEarly stopping")
        break


# 8. Tong ket huan luyen
total_time = time.time() - start_time

print("\nKET THUC HUAN LUYEN")
print("Epoch tot nhat:", best_epoch)
print("Validation F1 tot nhat:", best_f1)
print("Tong thoi gian:", round(total_time, 2), "giay")

# 9. Ve bieu do Loss
df = pd.DataFrame(history)

plt.figure(figsize=(9, 5))

plt.plot(
    df["epoch"],
    df["train_loss"],
    marker="o",
    label="Train Loss"
)

plt.plot(
    df["epoch"],
    df["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Qua trinh huan luyen BiLSTM")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("06_bilstm_loss.png", dpi=300)
plt.close()

# 10. Ve bieu do F1
plt.figure(figsize=(9, 5))

plt.plot(
    df["epoch"],
    df["train_f1"],
    marker="o",
    label="Train F1"
)

plt.plot(
    df["epoch"],
    df["val_f1"],
    marker="o",
    label="Validation F1"
)

plt.axvline(
    best_epoch,
    linestyle="--",
    label="Best checkpoint"
)

plt.xlabel("Epoch")
plt.ylabel("F1-score")
plt.title("F1-score cua mo hinh BiLSTM")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("07_bilstm_f1.png", dpi=300)
plt.close()

print("\nDa luu checkpoint, lich su va bieu do")
