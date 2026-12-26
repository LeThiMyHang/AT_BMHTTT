import torch
import numpy as np
import pandas as pd
import json

from importlib import import_module
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

module = import_module(
    "26_mo_hinh_context_bilstm"
)

ContextBiLSTM = module.ContextBiLSTM
load_context_dataset = module.load_context_dataset

torch.set_num_threads(4)

# 1. Doc checkpoint
checkpoint = torch.load(
    "context_bilstm_best.pt",
    map_location="cpu",
    weights_only=True
)

latest = torch.load(
    "context_bilstm_latest.pt",
    map_location="cpu",
    weights_only=True
)

print("KIEM TRA CONTEXT-AWARE BILSTM")
print("Best Epoch:", checkpoint["epoch"])
print("Latest Epoch:", latest["epoch"])
print("Patience:", latest["wait"])

# 2. Kiem tra cau hinh
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

with open("context_config.json", encoding="utf-8") as f:
    context_config = json.load(f)

with open("input_config.json", encoding="utf-8") as f:
    input_config = json.load(f)

assert vocab == checkpoint["vocab"]

assert context_config == checkpoint["context_config"]

assert input_config == checkpoint["input_config"]

print("Tu dien trung khop: True")
print("Cau hinh ngu canh trung khop: True")
print("Cau hinh dau vao trung khop: True")

# 3. Khoi phuc mo hinh
model = ContextBiLSTM(
    **checkpoint["model_config"]
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Khoi phuc mo hinh thanh cong")

# 4. Doc tap Validation
X, C, y = load_context_dataset(
    "owasp_val_encoded.npz",
    "context_val.npz"
)

assert X.shape[1] == checkpoint["max_len"]

assert C.shape[1] == len(
    context_config["feature_names"]
)

# Kiem tra lai qua trinh tao dac trung
extractor = import_module(
    "25_trich_xuat_dac_trung"
)

raw_context = extractor.extract_context(
    X.numpy(), vocab
)

recomputed_context = extractor.transform_context(
    raw_context, context_config
)

assert np.allclose(
    recomputed_context,
    C.numpy(),
    atol=1e-6,
    rtol=0
)

print("Dac trung ngu canh tai tao trung khop: True")

with np.load("owasp_val_encoded.npz") as data:
    names = data["test_name"]
    cwe = data["cwe"]
    groups = data["group_id"]

threshold = checkpoint["threshold"]

# 5. Du doan
probabilities = []

with torch.inference_mode():

    for i in range(0, len(X), 32):

        logits = model(
            X[i:i+32],
            C[i:i+32]
        )

        prob = torch.sigmoid(logits)

        probabilities.extend(
            prob.tolist()
        )

probabilities = np.array(probabilities)

predictions = (
    probabilities >= threshold
).astype(int)

labels = y.numpy().astype(int)

# 6. Tinh cac chi so
tn, fp, fn, tp = confusion_matrix(
    labels,
    predictions,
    labels=[0, 1]
).ravel()

metrics = {
    "accuracy": accuracy_score(
        labels, predictions
    ),

    "precision": precision_score(
        labels, predictions, zero_division=0
    ),

    "recall": recall_score(
        labels, predictions, zero_division=0
    ),

    "f1": f1_score(
        labels, predictions, zero_division=0
    ),

    "fpr": fp / (fp + tn),

    "fnr": fn / (fn + tp)
}

print("\nKET QUA VALIDATION")

print("So mau:", len(labels))
print("Threshold:", threshold)

for key, value in metrics.items():
    print(f"{key}: {value:.6f}")

print("\nCONFUSION MATRIX")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

# 7. Doi chieu checkpoint
matched = all(
    np.isclose(
        value,
        checkpoint["val_metrics"][key],
        atol=1e-6,
        rtol=0
    )
    for key, value in metrics.items()
)

print("\nDOI CHIEU CHECKPOINT")
print("Ket qua trung khop:", matched)

if matched:
    print("KHOI PHUC CHECKPOINT THANH CONG")
else:
    raise RuntimeError(
        "Ket qua khong khop checkpoint"
    )

# 8. Luu ket qua tung mau
results = pd.DataFrame({
    "test_name": names,
    "cwe": cwe,
    "group_id": groups,
    "actual": labels,
    "predicted": predictions,
    "probability": probabilities
})

results["correct"] = (
    results["actual"] == results["predicted"]
)

results.to_csv(
    "context_bilstm_validation_predictions.csv",
    index=False
)

pd.DataFrame([metrics]).to_csv(
    "context_bilstm_validation_metrics.csv",
    index=False
)

# 9. Thong ke cac mau sai
errors = results[~results["correct"]]

print("\nCAC MAU DU DOAN SAI")
print(errors.to_string(index=False))

print("\nTong so mau sai:", len(errors))

print("\nHOAN THANH KIEM TRA CONTEXT-BILSTM")