import torch
import numpy as np
import pandas as pd
import json
import joblib
import hashlib
import time

from importlib import import_module
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

torch.set_num_threads(4)

BiLSTM = import_module("13_mo_hinh_bilstm").BiLSTM
CNN = import_module("20_mo_hinh_cnn").CNN

context_module = import_module(
    "26_mo_hinh_context_bilstm"
)

ContextBiLSTM = context_module.ContextBiLSTM

extractor = import_module(
    "25_trich_xuat_dac_trung"
)

# 1. Doc cau hinh da luu
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

with open("input_config.json", encoding="utf-8") as f:
    input_config = json.load(f)

with open("context_config.json", encoding="utf-8") as f:
    context_config = json.load(f)

PAD = vocab["<PAD>"]

# 2. Doc dataset
def load_data(path):

    with np.load(path, allow_pickle=False) as data:

        result = {
            key: data[key]
            for key in data.files
        }

    assert result["X"].shape[1] == input_config["max_length"]
    assert len(result["X"]) == len(result["y"])
    assert set(np.unique(result["y"])) == {0, 1}

    return result


train = load_data("owasp_train_encoded.npz")
val = load_data("owasp_val_encoded.npz")

# 3. Tai tao dac trung ngu canh
def make_context(data):

    raw = extractor.extract_context(
        data["X"], vocab
    )

    features = extractor.transform_context(
        raw, context_config
    )

    assert np.isfinite(features).all()

    return features


C_val = make_context(val)

# 4. Danh sach mo hinh
experiments = [
    (
        "TF-IDF + LR",
        "tfidf_lr_model.joblib",
        "lr"
    ),
    (
        "BiLSTM",
        "bilstm_fast_best.pt",
        "bilstm"
    ),
    (
        "CNN",
        "cnn_best.pt",
        "cnn"
    ),
    (
        "Context-Aware BiLSTM",
        "context_bilstm_best.pt",
        "full"
    ),
    (
        "Sequence-only",
        "ablation_seq_best.pt",
        "zero_context"
    ),
    (
        "Context-only",
        "ablation_ctx_best.pt",
        "zero_sequence"
    )
]

# 5. Khoi phuc checkpoint
def restore_model(path, mode):

    if mode == "lr":

        checkpoint = joblib.load(path)

        model = checkpoint["pipeline"]

    else:

        # Chi tai checkpoint do chinh minh tao.
        # BiLSTM cu co the chua numpy scalar.
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=(mode != "bilstm")
        )

        if mode == "cnn":

            model = CNN(
                **checkpoint["model_config"]
            )

        elif mode == "bilstm":

            model = BiLSTM(
                vocab_size=len(vocab),
                embedding_dim=128,
                hidden_dim=64,
                dropout=0.3,
                pad_idx=PAD
            )

        else:

            model = ContextBiLSTM(
                **checkpoint["model_config"]
            )

            assert checkpoint["context_config"] == context_config

            expected_mode = (
                None if mode == "full" else mode
            )

            assert checkpoint.get(
                "ablation_mode"
            ) == expected_mode

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.eval()

        assert checkpoint["max_len"] == input_config["max_length"]

    assert checkpoint["vocab"] == vocab
    assert checkpoint["threshold"] == 0.5

    if "input_config" in checkpoint:
        assert checkpoint["input_config"] == input_config

    return model, checkpoint


# 6. Du doan
def predict(model, mode, data, context):

    X = data["X"]

    if mode == "lr":

        documents = [
            " ".join(
                str(int(token))
                for token in row
                if token != PAD
            )
            for row in X
        ]

        positive_index = list(
            model.classes_
        ).index(1)

        return model.predict_proba(
            documents
        )[:, positive_index]

    X = torch.tensor(X, dtype=torch.long)

    C = torch.tensor(
        context, dtype=torch.float32
    )

    if mode == "zero_context":
        C = torch.zeros_like(C)

    if mode == "zero_sequence":
        X = torch.full_like(X, PAD)

    probabilities = []

    with torch.inference_mode():

        for i in range(0, len(X), 32):

            xb = X[i:i+32]
            cb = C[i:i+32]

            if mode == "cnn":

                logits = model(xb)

            elif mode == "bilstm":

                # Su dung Dense LSTM da kiem chung
                hidden = ContextBiLSTM.encode_sequence(
                    model, xb
                )

                logits = model.fc(
                    model.dropout(hidden)
                ).squeeze(-1)

            else:

                logits = model(xb, cb)

            probabilities.extend(
                torch.sigmoid(logits).tolist()
            )

    return np.asarray(probabilities)


# 7. Tinh chi so
def evaluate(labels, probabilities):

    labels = np.asarray(labels).reshape(-1)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(
                labels, predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                labels, predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                labels, predictions,
                zero_division=0
            )
        ),
        "fpr": float(fp / (fp + tn)),
        "fnr": float(fn / (fn + tp)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    return metrics, predictions


# 8. Xac nhan checkpoint tren Validation
print("XAC NHAN CAC CHECKPOINT")

restored = []

for name, path, mode in experiments:

    model, checkpoint = restore_model(
        path, mode
    )

    probabilities = predict(
        model, mode, val, C_val
    )

    metrics, _ = evaluate(
        val["y"], probabilities
    )

    matched = all(
        np.isclose(
            metrics[key],
            checkpoint["val_metrics"][key],
            atol=1e-6,
            rtol=0
        )
        for key in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "fpr",
            "fnr"
        ]
    )

    print(
        name,
        "| Validation F1:",
        round(metrics["f1"], 6),
        "| Khop checkpoint:", matched
    )

    assert matched, (
        f"Checkpoint khong khop: {name}"
    )

    restored.append(
        (name, mode, model, checkpoint)
    )

# 9. Doc Test
test = load_data(
    "owasp_test_encoded.npz"
)

assert len(test["y"]) == 407

print("\nKIEM TRA TAP TEST")
print("So mau:", len(test["y"]))
print("Co lo hong:", int(test["y"].sum()))
print("Khong lo hong:", int((test["y"] == 0).sum()))

# Kiem tra trung group
seen_groups = (
    set(train["group_id"])
    | set(val["group_id"])
)

overlap_groups = (
    seen_groups & set(test["group_id"])
)

print("Group ID trung:", len(overlap_groups))

assert not overlap_groups

# Kiem tra trung chuoi token
def hash_row(row):

    row = np.asarray(
        row, dtype=np.int64
    )

    return hashlib.sha256(
        row.tobytes()
    ).hexdigest()


seen_hashes = {
    hash_row(row)
    for data in [train, val]
    for row in data["X"]
}

duplicate_count = sum(
    hash_row(row) in seen_hashes
    for row in test["X"]
)

print(
    "So mau Test trung token voi Train/Val:",
    duplicate_count
)

assert duplicate_count == 0, (
    "Can kiem tra trung lap truoc khi danh gia"
)

# 10. Tao dac trung ngu canh Test
C_test = make_context(test)

print("Test sequence:", test["X"].shape)
print("Test context:", C_test.shape)

# 11. Danh gia chinh thuc
summary = []
all_predictions = []

print("\nBAT DAU DANH GIA OWASP TEST")

for name, mode, model, checkpoint in restored:

    start = time.perf_counter()

    probabilities = predict(
        model, mode, test, C_test
    )

    elapsed = time.perf_counter() - start

    metrics, predictions = evaluate(
        test["y"], probabilities
    )

    print("\n" + "=" * 45)
    print(name)

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print(
        f"Thoi gian du doan: {elapsed:.2f} giay"
    )

    summary.append({
        "model": name,
        "dataset": "OWASP Test",
        "samples": len(test["y"]),
        "best_epoch": checkpoint.get("epoch"),
        "threshold": checkpoint["threshold"],
        **metrics,
        "inference_seconds": elapsed
    })

    results = pd.DataFrame({
        "model": name,
        "test_name": test["test_name"],
        "cwe": test["cwe"],
        "group_id": test["group_id"],
        "actual": test["y"].reshape(-1),
        "predicted": predictions,
        "probability": probabilities
    })

    results["correct"] = (
        results["actual"] == results["predicted"]
    )

    all_predictions.append(results)

# 12. Luu ket qua
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    "owasp_test_results.csv",
    index=False
)

pd.concat(
    all_predictions,
    ignore_index=True
).to_csv(
    "owasp_test_predictions.csv",
    index=False
)

print("\nBANG TONG HOP OWASP TEST")

print(
    summary_df[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "fpr",
            "fnr"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nDa luu owasp_test_results.csv")
print("Da luu owasp_test_predictions.csv")

print("\nHOAN THANH DANH GIA OWASP TEST")