import torch
import numpy as np
import json

from importlib import import_module
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BiLSTM = import_module("13_mo_hinh_bilstm").BiLSTM

torch.set_num_threads(4)

# 1. Doc checkpoint tot nhat
checkpoint = torch.load(
    "bilstm_fast_best.pt",
    map_location="cpu",
    weights_only=False
)

# 2. Kiem tra trang thai huan luyen cuoi
latest = torch.load(
    "bilstm_fast_latest.pt",
    map_location="cpu",
    weights_only=False
)

print("KIEM TRA CHECKPOINT BILSTM")
print("Best Epoch:", checkpoint["epoch"])
print("Latest Epoch:", latest["epoch"])
print("So epoch khong cai thien:", latest["wait"])

# 3. Kiem tra tu dien
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

assert vocab == checkpoint["vocab"]

print("Tu dien trung khop: True")

# 4. Khoi phuc mo hinh
model = BiLSTM(**checkpoint["model_config"])

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Khoi phuc mo hinh thanh cong")

# 5. Doc tap Validation
with np.load("owasp_val_encoded.npz") as data:
    X = torch.tensor(
        data["X"], dtype=torch.long
    )
    y = data["y"].reshape(-1)

threshold = checkpoint["threshold"]

assert X.shape[1] == checkpoint["max_len"]

predictions = []

# 6. Du doan, khong huan luyen
with torch.inference_mode():

    for i in range(0, len(X), 32):

        logits = model(X[i:i+32])

        probabilities = torch.sigmoid(logits)

        pred = (
            probabilities >= threshold
        ).long()

        predictions.extend(pred.tolist())

# 7. Tinh chi so
tn, fp, fn, tp = confusion_matrix(
    y, predictions, labels=[0, 1]
).ravel()

accuracy = accuracy_score(y, predictions)

precision = precision_score(
    y, predictions, zero_division=0
)

recall = recall_score(
    y, predictions, zero_division=0
)

f1 = f1_score(
    y, predictions, zero_division=0
)

fpr = fp / (fp + tn)
fnr = fn / (fn + tp)

print("\nKET QUA VALIDATION")

print("So mau:", len(y))
print("Threshold:", threshold)

print(f"Accuracy:  {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall:    {recall:.6f}")
print(f"F1-score:  {f1:.6f}")
print(f"FPR:       {fpr:.6f}")
print(f"FNR:       {fnr:.6f}")

print("\nCONFUSION MATRIX")

print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

# 8. Doi chieu voi checkpoint
saved_f1 = checkpoint["val_metrics"]["f1"]

difference = abs(saved_f1 - f1)

print("\nF1 da luu:", saved_f1)
print("F1 tinh lai:", f1)
print("Sai lech:", difference)

if difference < 1e-6:
    print("TAI LAI CHECKPOINT THANH CONG")
else:
    print("CAN KIEM TRA LAI CHECKPOINT")