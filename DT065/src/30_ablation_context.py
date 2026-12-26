
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import random
import time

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

module = import_module("26_mo_hinh_context_bilstm")

ContextBiLSTM = module.ContextBiLSTM
load_context_dataset = module.load_context_dataset

# 1. Cau hinh huan luyen
SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 30
EPOCHS_PER_RUN = 30
PATIENCE = 5
LR = 0.001
THRESHOLD = 0.5

torch.set_num_threads(4)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BEST = Path("ablation_ctx_best.pt")
LATEST = Path("ablation_ctx_latest.pt")

# 2. Doc cau hinh du lieu
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

with open("context_config.json", encoding="utf-8") as f:
    context_config = json.load(f)

with open("input_config.json", encoding="utf-8") as f:
    input_config = json.load(f)

# 3. Doc Train va Validation
X_train, C_train, y_train = load_context_dataset(
    "owasp_train_encoded.npz",
    "context_train.npz"
)

X_val, C_val, y_val = load_context_dataset(
    "owasp_val_encoded.npz",
    "context_val.npz"
)

# Ablation Study - Context only
X_train = torch.full_like(
    X_train, vocab["<PAD>"]
)

X_val = torch.full_like(
    X_val, vocab["<PAD>"]
)

print("ABLATION STUDY - CONTEXT ONLY")

print(
    "Train sequence non-PAD:",
    (X_train != vocab["<PAD>"]).sum().item()
)

print(
    "Validation sequence non-PAD:",
    (X_val != vocab["<PAD>"]).sum().item()
)

train_data = TensorDataset(
    X_train, C_train, y_train
)

val_data = TensorDataset(
    X_val, C_val, y_val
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
    "context_dim": len(context_config["feature_names"]),
    "embedding_dim": 128,
    "hidden_dim": 64,
    "context_hidden": 32,
    "dropout": 0.3,
    "pad_idx": vocab["<PAD>"]
}

model = ContextBiLSTM(**model_config)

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

# 5. Khoi phuc checkpoint neu co
if LATEST.exists():

    checkpoint = torch.load(
        LATEST,
        map_location="cpu",
        weights_only=True
    )
    assert checkpoint.get("ablation_mode") == "zero_sequence"
    assert checkpoint["vocab"] == vocab
    assert checkpoint["model_config"] == model_config
    assert checkpoint["context_config"] == context_config
    assert checkpoint["input_config"] == input_config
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

    print("Da khoi phuc Context-Aware BiLSTM")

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
                labels, predictions, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                labels, predictions, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                labels, predictions, zero_division=0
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

        for i, (X, C, y) in enumerate(loader):

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(X, C)
            loss = criterion(logits, y)

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

            total_loss += loss.item() * len(y)

            probabilities = torch.sigmoid(
                logits.detach()
            )

            pred = (
                probabilities >= THRESHOLD
            ).long()

            labels.extend(y.long().tolist())
            predictions.extend(pred.tolist())

            if training and (i + 1) % 10 == 0:

                print(
                    f"  Batch {i+1}/{len(loader)}"
                    f" - Loss: {loss.item():.4f}",
                    flush=True
                )

    metrics = calculate_metrics(
        labels, predictions
    )

    metrics["loss"] = (
        total_loss / len(loader.dataset)
    )

    return metrics


# 8. Luu checkpoint an toan
def save_checkpoint(state, path):

    temp = Path(str(path) + ".tmp")

    torch.save(state, temp)

    temp.replace(path)


# 9. Huan luyen
end_epoch = min(
    MAX_EPOCHS,
    start_epoch + EPOCHS_PER_RUN - 1
)

print("HUAN LUYEN CONTEXT-AWARE BILSTM")
print("Thiet bi: CPU")
print("So mau Train:", len(train_data))
print("So mau Validation:", len(val_data))
print("So batch Train:", len(train_loader))
print("So dac trung:", C_train.shape[1])
print("Bat dau tu Epoch:", start_epoch)
print("Ket thuc dot nay:", end_epoch)

print(
    "Tong tham so:",
    sum(p.numel() for p in model.parameters())
)

try:

    for epoch in range(start_epoch, end_epoch + 1):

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

        print(f"Thoi gian: {elapsed:.2f} giay")

        improved = val["f1"] > best_f1

        if improved:

            best_f1 = val["f1"]
            best_epoch = epoch
            wait = 0

        else:

            wait += 1

        state = {
            "ablation_mode": "zero_sequence",
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "context_config": context_config,
            "input_config": input_config,
            "vocab": vocab,
            "max_len": input_config["max_length"],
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
            "ablation_ctx_training_history.csv",
            index=False
        )

        print("Da luu trang thai Epoch", epoch)
        print("So epoch khong cai thien:", wait)

        if wait >= PATIENCE:

            print("Early stopping")

            break

except KeyboardInterrupt:

    print("\nDa dung huan luyen.")

    print(
        "Co the khoi phuc tu epoch da luu gan nhat."
    )

print("\nTONG KET CONTEXT-AWARE BILSTM")
print("Best Epoch:", best_epoch)
print("Best Validation F1:", best_f1)
print("So epoch khong cai thien:", wait)
