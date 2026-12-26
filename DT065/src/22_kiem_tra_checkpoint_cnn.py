import torch
import numpy as np
import pandas as pd
import json
import hashlib

from importlib import import_module
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

CNN = import_module("20_mo_hinh_cnn").CNN

torch.set_num_threads(4)

# 1. Doc checkpoint
checkpoint = torch.load(
    "cnn_best.pt",
    map_location="cpu",
    weights_only=True
)

latest = torch.load(
    "cnn_latest.pt",
    map_location="cpu",
    weights_only=True
)

print("KIEM TRA CHECKPOINT CNN")
print("Best Epoch:", checkpoint["epoch"])
print("Latest Epoch:", latest["epoch"])
print("Patience:", latest["wait"])

# 2. Kiem tra tu dien
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

assert vocab == checkpoint["vocab"]

print("Tu dien trung khop: True")

# 3. Khoi phuc mo hinh
model = CNN(**checkpoint["model_config"])

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Khoi phuc CNN thanh cong")

# 4. Doc du lieu
with np.load("owasp_train_encoded.npz") as data:
    X_train = data["X"]
    y_train = data["y"].reshape(-1)
    group_train = data["group_id"]

with np.load("owasp_val_encoded.npz") as data:
    X_val = data["X"]
    y_val = data["y"].reshape(-1)
    group_val = data["group_id"]
    test_names = data["test_name"]
    cwe = data["cwe"]

assert X_val.shape[1] == checkpoint["max_len"]

# 5. Kiem tra trung nhom
overlap_groups = (
    set(group_train) & set(group_val)
)

print("\nKIEM TRA DU LIEU")
print("So mau Train:", len(X_train))
print("So mau Validation:", len(X_val))
print("So group_id trung:", len(overlap_groups))

# 6. Kiem tra chuoi token trung lap
def hash_row(row):
    return hashlib.sha256(row.tobytes()).hexdigest()

train_hashes = {}

for row, label in zip(X_train, y_train):

    h = hash_row(row)

    train_hashes.setdefault(
        h, set()
    ).add(int(label))

duplicate_count = 0
conflict_count = 0

for row, label in zip(X_val, y_val):

    h = hash_row(row)

    if h in train_hashes:

        duplicate_count += 1

        if any(
            train_label != int(label)
            for train_label in train_hashes[h]
        ):
            conflict_count += 1

print(
    "So mau Validation trung token voi Train:",
    duplicate_count
)

print(
    "So mau trung token nhung khac nhan:",
    conflict_count
)

# 7. Du doan Validation
X = torch.tensor(
    X_val, dtype=torch.long
)

threshold = checkpoint["threshold"]

probabilities = []

with torch.inference_mode():

    for i in range(0, len(X), 32):

        logits = model(X[i:i+32])

        prob = torch.sigmoid(logits)

        probabilities.extend(prob.tolist())

probabilities = np.array(probabilities)

predictions = (
    probabilities >= threshold
).astype(int)

# 8. Tinh chi so
tn, fp, fn, tp = confusion_matrix(
    y_val,
    predictions,
    labels=[0, 1]
).ravel()

metrics = {
    "accuracy": accuracy_score(
        y_val, predictions
    ),
    "precision": precision_score(
        y_val, predictions, zero_division=0
    ),
    "recall": recall_score(
        y_val, predictions, zero_division=0
    ),
    "f1": f1_score(
        y_val, predictions, zero_division=0
    ),
    "fpr": fp / (fp + tn),
    "fnr": fn / (fn + tp)
}

print("\nKET QUA VALIDATION")
print("Threshold:", threshold)

for key, value in metrics.items():
    print(f"{key}: {value:.6f}")

print("\nCONFUSION MATRIX")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

# 9. Doi chieu voi checkpoint
print("\nDOI CHIEU CHECKPOINT")

matched = all(
    np.isclose(
        value,
        checkpoint["val_metrics"][key],
        atol=1e-6,
        rtol=0
    )
    for key, value in metrics.items()
)

print("Ket qua trung khop:", matched)

if matched:
    print("KHOI PHUC CHECKPOINT THANH CONG")
else:
    print("CAN KIEM TRA LAI CHECKPOINT")

# 10. Luu ket qua tung mau
results = pd.DataFrame({
    "test_name": test_names,
    "cwe": cwe,
    "group_id": group_val,
    "actual": y_val,
    "predicted": predictions,
    "probability": probabilities
})

results["correct"] = (
    results["actual"] == results["predicted"]
)

results.to_csv(
    "cnn_validation_predictions.csv",
    index=False
)

# 11. In cac mau du doan sai
errors = results[~results["correct"]]

print("\nCAC MAU DU DOAN SAI")
print(errors.to_string(index=False))

print("\nTong so mau sai:", len(errors))
print("Da luu cnn_validation_predictions.csv")