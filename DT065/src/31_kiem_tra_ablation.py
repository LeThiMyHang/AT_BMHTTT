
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

module = import_module("26_mo_hinh_context_bilstm")

ContextBiLSTM = module.ContextBiLSTM
load_context_dataset = module.load_context_dataset

torch.set_num_threads(4)

# 1. Doc cau hinh
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

with open("context_config.json", encoding="utf-8") as f:
    context_config = json.load(f)

with open("input_config.json", encoding="utf-8") as f:
    input_config = json.load(f)

# 2. Doc Validation
X, C, y = load_context_dataset(
    "owasp_val_encoded.npz",
    "context_val.npz"
)

labels = y.numpy().astype(int)

# 3. Danh sach thuc nghiem
experiments = [

    (
        "Sequence-only",
        "ablation_seq_best.pt",
        "ablation_seq_latest.pt",
        "zero_context"
    ),

    (
        "Context-only",
        "ablation_ctx_best.pt",
        "ablation_ctx_latest.pt",
        "zero_sequence"
    ),

    (
        "Context-Aware BiLSTM",
        "context_bilstm_best.pt",
        "context_bilstm_latest.pt",
        None
    )
]

summary = []

print("KIEM TRA ABLATION STUDY")
print("So mau Validation:", len(labels))

# 4. Kiem tra tung checkpoint
for name, best_path, latest_path, mode in experiments:

    checkpoint = torch.load(
        best_path,
        map_location="cpu",
        weights_only=True
    )

    latest = torch.load(
        latest_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint.get("ablation_mode") == mode
    assert latest.get("ablation_mode") == mode

    assert checkpoint["vocab"] == vocab
    assert checkpoint["context_config"] == context_config
    assert checkpoint["input_config"] == input_config
    assert checkpoint["max_len"] == X.shape[1]
    assert checkpoint["threshold"] == 0.5
    assert checkpoint["seed"] == 42
    assert latest["best_epoch"] == checkpoint["epoch"]

    # Khoi phuc mo hinh
    model = ContextBiLSTM(
        **checkpoint["model_config"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    X_input = X
    C_input = C

    # Ap dung dung che do Ablation
    if mode == "zero_context":

        C_input = torch.zeros_like(C)

    elif mode == "zero_sequence":

        X_input = torch.full_like(
            X, vocab["<PAD>"]
        )

    # 5. Du doan
    probabilities = []

    with torch.inference_mode():

        for i in range(0, len(X), 32):

            logits = model(
                X_input[i:i+32],
                C_input[i:i+32]
            )

            probabilities.extend(
                torch.sigmoid(logits).tolist()
            )

    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= checkpoint["threshold"]
    ).astype(int)

    # 6. Tinh chi so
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

    print("\n" + "=" * 45)
    print(name)
    print("Best Epoch:", checkpoint["epoch"])
    print("Latest Epoch:", latest["epoch"])
    print("Patience:", latest["wait"])

    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")

    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("Ket qua trung khop:", matched)

    assert matched, f"Checkpoint khong khop: {name}"

    summary.append({
        "model": name,
        "best_epoch": checkpoint["epoch"],
        "latest_epoch": latest["epoch"],
        **metrics,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "checkpoint_verified": matched
    })

# 8. Luu bang tong hop
results = pd.DataFrame(summary)

results.to_csv(
    "ablation_validation_results.csv",
    index=False
)

print("\nBANG TONG HOP ABLATION")

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nDa luu ablation_validation_results.csv")

print("HOAN THANH KIEM TRA ABLATION STUDY")
