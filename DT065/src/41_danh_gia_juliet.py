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

# 8. Doc dataset Juliet
juliet = load_data(
    "external_datasets/juliet_eval_encoded.npz"
)

meta = pd.read_csv(
    "external_datasets/juliet_eval_samples.csv"
)

assert len(juliet["y"]) == 276

assert np.array_equal(
    meta["sample_id"].astype(str).to_numpy(),
    juliet["sample_id"].astype(str)
)

assert np.array_equal(
    meta["label"].to_numpy(),
    juliet["y"]
)

assert meta["sample_id"].is_unique
assert meta["case_id"].nunique() == 102

# 9. Tao dac trung ngu canh
C_juliet = make_context(juliet)

assert C_juliet.shape == (276, 15)
assert np.isfinite(C_juliet).all()

print("KIEM THU DATASET JULIET JAVA")
print("Sequence:", juliet["X"].shape)
print("Context:", C_juliet.shape)
print("So mau:", len(juliet["y"]))
print("So test case:", meta["case_id"].nunique())
print("Khong huan luyen lai mo hinh")

# 10. Danh gia cac mo hinh
summary = []
all_predictions = []
case_summary = []

for name, path, mode in experiments:

    print("\n" + "=" * 50)
    print("MO HINH:", name)

    model, checkpoint = restore_model(
        path, mode
    )

    threshold = float(checkpoint["threshold"])

    assert np.isclose(threshold, 0.5)

    # Xac nhan checkpoint tren Validation
    val_prob = predict(
        model, mode, val, C_val
    )

    val_metrics, _ = evaluate(
        val["y"], val_prob
    )

    for key in [
        "accuracy", "precision", "recall",
        "f1", "fpr", "fnr"
    ]:

        assert np.isclose(
            val_metrics[key],
            checkpoint["val_metrics"][key],
            atol=1e-6,
            rtol=0
        ), f"Checkpoint khong khop: {name}"

    print("Checkpoint verified: True")

    # Du doan Juliet
    start = time.perf_counter()

    probabilities = predict(
        model, mode, juliet, C_juliet
    )

    elapsed = time.perf_counter() - start

    probabilities = np.asarray(
        probabilities
    ).reshape(-1)

    assert len(probabilities) == len(meta)
    assert np.isfinite(probabilities).all()

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = pd.DataFrame({
        "model": name,
        "sample_id": meta["sample_id"],
        "case_id": meta["case_id"],
        "cwe": meta["cwe_id"],
        "code_key": meta["code_key"],
        "actual": juliet["y"],
        "predicted": predictions,
        "probability": probabilities
    })

    results["correct"] = (
        results["actual"] == results["predicted"]
    )

    all_predictions.append(results)

    # 11. Danh gia toan bo va mau duy nhat
    versions = [
        ("all_samples", results),

        (
            "unique_samples",
            results.drop_duplicates(
                subset=["code_key", "actual"]
            )
        )
    ]

    for version, subset in versions:

        assert set(subset["actual"]) == {0, 1}

        metrics, _ = evaluate(
            subset["actual"].to_numpy(),
            subset["probability"].to_numpy()
        )

        summary.append({
            "model": name,
            "dataset": "Juliet Java 1.3",
            "version": version,
            "samples": len(subset),
            "positive": int(
                subset["actual"].sum()
            ),
            "negative": int(
                (subset["actual"] == 0).sum()
            ),
            **metrics
        })

        print("\nLoai du lieu:", version)
        print("So mau:", len(subset))

        for key, value in metrics.items():

            if isinstance(value, (float, np.floating)):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

    # 12. Danh gia theo test case
    # Moi test case co mot bad va
    # mot hoac nhieu good methods
    case_correct = []
    case_ranking = []
    case_ties = []

    for case_id, group in results.groupby("case_id"):

        bad = group[group["actual"] == 1]
        good = group[group["actual"] == 0]

        assert len(bad) == 1
        assert len(good) >= 1

        bad_prob = bad["probability"].iloc[0]

        max_good_prob = good["probability"].max()

        case_correct.append(
            bool(group["correct"].all())
        )

        case_ranking.append(
            bool(bad_prob > max_good_prob)
        )

        case_ties.append(
            bool(bad_prob == max_good_prob)
        )

    case_summary.append({
        "model": name,
        "cases": len(case_correct),

        "all_methods_correct_rate": float(
            np.mean(case_correct)
        ),

        "ranking_correct_rate": float(
            np.mean(case_ranking)
        ),

        "tie_rate": float(
            np.mean(case_ties)
        )
    })

    print("\nDANH GIA THEO TEST CASE")

    print(
        "Ty le dung toan bo phuong thuc:",
        np.mean(case_correct)
    )

    print(
        "Ty le bad co diem cao hon moi good:",
        np.mean(case_ranking)
    )

    print(
        "Ty le bang diem:",
        np.mean(case_ties)
    )

    print(
        f"Thoi gian du doan: {elapsed:.2f} giay"
    )

# 13. Luu ket qua
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    "external_datasets/juliet_test_results.csv",
    index=False
)

pd.concat(
    all_predictions,
    ignore_index=True
).to_csv(
    "external_datasets/juliet_test_predictions.csv",
    index=False
)

case_df = pd.DataFrame(case_summary)

case_df.to_csv(
    "external_datasets/juliet_case_results.csv",
    index=False
)

# 14. Bang tong hop ket qua
columns = [
    "model",
    "samples",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "fnr"
]

print("\nKET QUA JULIET - TOAN BO MAU")

print(
    summary_df.loc[
        summary_df["version"] == "all_samples",
        columns
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nKET QUA JULIET - MAU DUY NHAT")

print(
    summary_df.loc[
        summary_df["version"] == "unique_samples",
        columns
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nKET QUA PHAN BIET GOOD VA BAD")

print(
    case_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nDa luu juliet_test_results.csv")
print("Da luu juliet_test_predictions.csv")
print("Da luu juliet_case_results.csv")

print("\nHOAN THANH KIEM THU JULIET JAVA")
