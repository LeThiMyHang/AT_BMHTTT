
import torch
import numpy as np
import pandas as pd
import time
import random
import shutil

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

BiLSTM = import_module("13_mo_hinh_bilstm").BiLSTM

# 1. Cau hinh
torch.set_num_threads(4)

BATCH_SIZE = 32
MAX_EPOCHS = 30
EPOCHS_PER_RUN = 5
PATIENCE = 5
SEED = 42

OLD = Path("bilstm_best.pt")
BEST = Path("bilstm_fast_best.pt")
LATEST = Path("bilstm_fast_latest.pt")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# 2. Mo hinh toi uu
class FastBiLSTM(BiLSTM):

    def forward(self, x):

        lengths = (x != self.pad_idx).sum(dim=1)
        lengths = lengths.clamp(min=1)

        max_len = int(lengths.max().item())
        x = x[:, :max_len]

        rows = torch.arange(x.size(0), device=x.device)

        steps = torch.arange(
            max_len, device=x.device
        ).unsqueeze(0)

        # LSTM thuan
        embedded_right = self.embedding(x)
        output_right, _ = self.lstm(embedded_right)

        hidden_size = self.lstm.hidden_size

        forward_hidden = output_right[
            rows, lengths - 1, :hidden_size
        ]

        # LSTM nghich
        shifts = max_len - lengths.unsqueeze(1)
        indices = (steps - shifts) % max_len

        x_left = x.gather(1, indices)
        embedded_left = self.embedding(x_left)

        output_left, _ = self.lstm(embedded_left)

        backward_hidden = output_left[
            rows,
            max_len - lengths,
            hidden_size:
        ]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        return self.fc(combined).squeeze(-1)


# 3. Khoi phuc checkpoint
source = LATEST if LATEST.exists() else OLD

checkpoint = torch.load(
    source,
    map_location="cpu",
    weights_only=False
)

model = FastBiLSTM(**checkpoint["model_config"])

model.load_state_dict(
    checkpoint["model_state_dict"]
)

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

optimizer.load_state_dict(
    checkpoint["optimizer_state_dict"]
)

criterion = torch.nn.BCEWithLogitsLoss()

start_epoch = checkpoint["epoch"] + 1

best_f1 = checkpoint.get(
    "best_f1",
    checkpoint["val_metrics"]["f1"]
)

best_epoch = checkpoint.get(
    "best_epoch",
    checkpoint["epoch"]
)

wait = checkpoint.get("wait", 0)
history = checkpoint.get("history", [])

threshold = checkpoint["threshold"]

if not BEST.exists():
    shutil.copy2(OLD, BEST)


# 4. Doc du lieu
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


# 5. Huan luyen va danh gia
def run_epoch(loader, training=False):

    model.train(training)

    total_loss = 0
    labels = []
    predictions = []

    with torch.set_grad_enabled(training):

        for i, (X, y) in enumerate(loader):

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(X)
            loss = criterion(logits, y)

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

            total_loss += loss.item() * len(y)

            pred = (
                torch.sigmoid(logits) >= threshold
            ).long()

            labels.extend(y.long().tolist())
            predictions.extend(pred.tolist())

            if training and (i + 1) % 10 == 0:

                print(
                    f"  Batch {i+1}/{len(loader)}"
                    f" - Loss: {loss.item():.4f}",
                    flush=True
                )

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    return {
        "loss": total_loss / len(loader.dataset),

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


# 6. Luu checkpoint an toan
def save_checkpoint(state, path):

    temp = str(path) + ".tmp"

    torch.save(state, temp)

    Path(temp).replace(path)


# 7. Tiep tuc huan luyen
end_epoch = min(
    MAX_EPOCHS,
    start_epoch + EPOCHS_PER_RUN - 1
)

print("TIEP TUC HUAN LUYEN BILSTM")
print("Checkpoint:", source)
print("Bat dau tu Epoch:", start_epoch)
print("Ket thuc dot nay:", end_epoch)
print("Best F1 truoc do:", best_f1)
print("CPU threads:", torch.get_num_threads())

try:

    for epoch in range(start_epoch, end_epoch + 1):

        if wait >= PATIENCE:
            print("Early stopping")
            break

        torch.manual_seed(SEED + epoch)

        start = time.perf_counter()

        print(f"\nEpoch {epoch}/{MAX_EPOCHS}")

        train = run_epoch(
            train_loader, training=True
        )

        val = run_epoch(
            val_loader, training=False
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
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": checkpoint["model_config"],
            "vocab": checkpoint["vocab"],
            "max_len": checkpoint["max_len"],
            "threshold": threshold,
            "val_metrics": val,
            "seed": SEED,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "wait": wait,
            "history": history
        }

        save_checkpoint(state, LATEST)

        if improved:

            save_checkpoint(state, BEST)
            print("Da luu checkpoint tot nhat")

        pd.DataFrame(history).to_csv(
            "bilstm_fast_history.csv",
            index=False
        )

        print("Da luu trang thai Epoch", epoch)

except KeyboardInterrupt:

    print("\nDa dung huan luyen theo yeu cau.")

    print(
        "Co the tiep tuc tu checkpoint "
        "cua epoch da luu gan nhat."
    )

print("\nTONG KET")
print("Best Epoch:", best_epoch)
print("Best Validation F1:", best_f1)
