
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import time
import random

from pathlib import Path
from importlib import import_module
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

CNN = import_module("20_mo_hinh_cnn").CNN

# 1. Cau hinh thuc nghiem
SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 30
EPOCHS_PER_RUN = 5
PATIENCE = 5
LR = 0.001
THRESHOLD = 0.5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

BEST = Path("cnn_best.pt")
LATEST = Path("cnn_latest.pt")

# 2. Doc tu dien
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

# 3. Doc du lieu
def load_dataset(path):

    with np.load(path) as data:

        X = torch.tensor(
            data["X"],
            dtype=torch.long
        )

        y = torch.tensor(
            data["y"],
            dtype=torch.float32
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

# 4. Khoi tao CNN
model_config = {
    "vocab_size": len(vocab),
    "embedding_dim": 128,
    "num_filters": 64,
    "kernel_sizes": (3, 5, 7),
    "dropout": 0.3,
    "pad_idx": vocab["<PAD>"]
}

model = CNN(**model_config)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)

start_epoch = 1
best_epoch = 0
best_f1 = -1
wait = 0
history = []

# 5. Khoi phuc neu da huan luyen truoc do
if LATEST.exists():

    checkpoint = torch.load(
        LATEST,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["vocab"] == vocab
    assert checkpoint["model_config"] == model_config
    assert checkpoint["threshold"] == THRESHOLD

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1
    best_epoch = checkpoint["best_epoch"]
    best_f1 = checkpoint["best_f1"]
    wait = checkpoint["wait"]
    history = checkpoint["history"]

    print("Da khoi phuc checkpoint CNN")

# 6. Tinh cac chi so
def calculate_metrics(labels, predictions):

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "fpr": float(
            fp / (fp + tn) if fp + tn else 0
        ),

        "fnr": float(
            fn / (fn + tp) if fn + tp else 0
        )
    }


# 7. Huan luyen va danh gia
def run_epoch(loader, training=False):

    model.train(training)

    total_loss = 0
    labels = []
    predictions = []

    with torch.set_grad_enabled(training):

        for i, (X, y) in enumerate(loader):

            if training:
                optimizer.zero_grad(
                    set_to_none=True
                )

            logits = model(X)

            loss = criterion(logits, y)

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                optimizer.step()

            total_loss += loss.item() * len(y)

            probabilities = torch.sigmoid(
                logits.detach()
            )

            pred = (
                probabilities >= THRESHOLD
            ).long()

            labels.extend(
                y.long().tolist()
            )

            predictions.extend(
                pred.tolist()
            )

            if training and (i + 1) % 10 == 0:

                print(
                    f"  Batch {i+1}/{len(loader)}"
                    f" - Loss: {loss.item():.4f}",
                    flush=True
                )

    metrics = calculate_metrics(
        labels,
        predictions
    )

    metrics["loss"] = (
        total_loss / len(loader.dataset)
    )

    return metrics


# 8. Luu checkpoint
def save_checkpoint(state, path):

    temp = Path(str(path) + ".tmp")

    torch.save(state, temp)

    temp.replace(path)


# 9. Bat dau huan luyen
end_epoch = min(
    MAX_EPOCHS,
    start_epoch + EPOCHS_PER_RUN - 1
)

print("HUAN LUYEN MO HINH CNN")
print("Thiet bi: CPU")
print("So mau Train:", len(train_data))
print("So mau Validation:", len(val_data))
print("So batch Train:", len(train_loader))
print("Bat dau tu Epoch:", start_epoch)
print("Ket thuc dot nay:", end_epoch)

print(
    "Tong tham so:",
    sum(p.numel() for p in model.parameters())
)

try:

    for epoch in range(
        start_epoch,
        end_epoch + 1
    ):

        if wait >= PATIENCE:

            print("Early stopping")

            break

        torch.manual_seed(SEED + epoch)

        start = time.perf_counter()

        print(f"\nEpoch {epoch}/{MAX_EPOCHS}")

        train = run_epoch(
            train_loader,
            training=True
        )

        val = run_epoch(
            val_loader,
            training=False
        )

        elapsed = time.perf_counter() - start

        row = {
            "epoch": epoch,
            "time_seconds": elapsed
        }

        row.update({
            "train_" + k: v
            for k, v in train.items()
        })

        row.update({
            "val_" + k: v
            for k, v in val.items()
        })

        history.append(row)

        print(
            f"Train Loss: {train['loss']:.4f}"
            f" | Train F1: {train['f1']:.4f}"
        )

        print(
            f"Val Loss: {val['loss']:.4f}"
            f" | Val F1: {val['f1']:.4f}"
        )

        print(
            f"Val Accuracy: {val['accuracy']:.4f}"
        )

        print(
            f"Val Precision: {val['precision']:.4f}"
            f" | Val Recall: {val['recall']:.4f}"
        )

        print(
            f"Val FPR: {val['fpr']:.4f}"
            f" | Val FNR: {val['fnr']:.4f}"
        )

        print(
            f"Thoi gian: {elapsed:.2f} giay"
        )

        improved = val["f1"] > best_f1

        if improved:

            best_f1 = val["f1"]
            best_epoch = epoch
            wait = 0

        else:

            wait += 1

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "vocab": vocab,
            "max_len": 1024,
            "threshold": THRESHOLD,
            "val_metrics": val,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "wait": wait,
            "history": history,
            "seed": SEED
        }

        if improved:

            save_checkpoint(state, BEST)

            print("Da luu checkpoint tot nhat")

        save_checkpoint(state, LATEST)

        pd.DataFrame(history).to_csv(
            "cnn_training_history.csv",
            index=False
        )

        print("Da luu trang thai Epoch", epoch)

        print(
            "So epoch khong cai thien:",
            wait
        )

        if wait >= PATIENCE:

            print("Early stopping")

            break

except KeyboardInterrupt:

    print("\nDa dung huan luyen.")

    print(
        "Co the tiep tuc tu epoch "
        "da luu gan nhat."
    )

print("\nTONG KET CNN")
print("Best Epoch:", best_epoch)
print("Best Validation F1:", best_f1)
print("So epoch khong cai thien:", wait)
