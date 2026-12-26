
import torch
import numpy as np
import pandas as pd
import re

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

vocab = checkpoint["vocab"]
threshold = checkpoint["threshold"]

model = CNN(**checkpoint["model_config"])

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

# 2. Doc Validation
with np.load("owasp_val_encoded.npz") as data:

    X = data["X"].copy()
    y = data["y"].reshape(-1)
    names = data["test_name"]
    cwe = data["cwe"]

# 3. Tim token mang dau hieu benchmark
markers = {
    token: token_id
    for token, token_id in vocab.items()
    if re.search(
        r"benchmark|owasp",
        token,
        flags=re.IGNORECASE
    )
}

marker_ids = list(markers.values())

print("KIEM TRA DAC TRUNG BENCHMARK")
print("Checkpoint Epoch:", checkpoint["epoch"])
print("So token nghi ngo:", len(markers))

print("\nDANH SACH TOKEN")

for token, token_id in markers.items():

    count = int((X == token_id).sum())

    if count > 0:
        print(
            repr(token),
            "| ID:", token_id,
            "| So lan xuat hien:", count
        )

# 4. Tao du lieu che token
X_masked = X.copy()

mask = np.isin(X_masked, marker_ids)

X_masked[mask] = vocab["<UNK>"]

print("\nSo vi tri token bi che:", mask.sum())

print(
    "So mau bi tac dong:",
    mask.any(axis=1).sum()
)

# 5. Ham du doan
def predict(X_input):

    probabilities = []

    X_tensor = torch.tensor(
        X_input,
        dtype=torch.long
    )

    with torch.inference_mode():

        for i in range(0, len(X_tensor), 32):

            logits = model(
                X_tensor[i:i+32]
            )

            prob = torch.sigmoid(logits)

            probabilities.extend(
                prob.tolist()
            )

    probabilities = np.array(probabilities)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return probabilities, predictions


# 6. Ham danh gia
def evaluate(predictions):

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(y, predictions),

        "Precision": precision_score(
            y, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y, predictions, zero_division=0
        ),

        "F1": f1_score(
            y, predictions, zero_division=0
        ),

        "FPR": fp / (fp + tn),

        "FNR": fn / (fn + tp)
    }


# 7. Thuc nghiem
prob_original, pred_original = predict(X)

prob_masked, pred_masked = predict(X_masked)

original_metrics = evaluate(pred_original)

masked_metrics = evaluate(pred_masked)

# 8. So sanh ket qua
comparison = pd.DataFrame({
    "Original": original_metrics,
    "Masked": masked_metrics
})

comparison["Difference"] = (
    comparison["Masked"]
    - comparison["Original"]
)

print("\nKET QUA SO SANH")

print(
    comparison.to_string(
        float_format=lambda x: f"{x:.6f}"
    )
)

changed = pred_original != pred_masked

print(
    "\nSo mau thay doi nhan du doan:",
    changed.sum()
)

print(
    "Thay doi diem du doan trung binh:",
    np.abs(
        prob_original - prob_masked
    ).mean()
)

# 9. Luu ket qua
comparison.to_csv(
    "cnn_benchmark_masking_metrics.csv"
)

results = pd.DataFrame({
    "test_name": names,
    "cwe": cwe,
    "actual": y,
    "original_prediction": pred_original,
    "masked_prediction": pred_masked,
    "original_probability": prob_original,
    "masked_probability": prob_masked,
    "changed": changed
})

results.to_csv(
    "cnn_benchmark_masking_predictions.csv",
    index=False
)

print("\nCAC MAU THAY DOI DU DOAN")

print(
    results[results["changed"]]
    .head(20)
    .to_string(index=False)
)

print("\nHOAN THANH KIEM TRA BENCHMARK")
