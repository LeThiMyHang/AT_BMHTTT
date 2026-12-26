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
# 8. Doc dataset CrossVul
crossvul = load_data(
    "external_datasets/crossvul_eval_encoded.npz"
)

meta = pd.read_csv(
    "external_datasets/crossvul_eval_samples.csv"
)

assert len(crossvul["y"]) == 376

assert np.array_equal(
    meta["sample_id"].astype(str).to_numpy(),
    crossvul["sample_id"].astype(str)
)

assert np.array_equal(
    meta["label"].to_numpy(),
    crossvul["y"]
)

# 9. Tao dac trung ngu canh
C_crossvul = make_context(crossvul)

assert C_crossvul.shape == (376, 15)
assert np.isfinite(C_crossvul).all()

print("KIEM THU DATASET CrossVul")
print("Sequence:", crossvul["X"].shape)
print("Context:", C_crossvul.shape)
print("So mau:", len(crossvul["y"]))
print("So mau cung CWE:", crossvul["in_scope"].sum())
print("Khong huan luyen lai mo hinh")

# 10. Danh gia cac mo hinh
summary = []
all_predictions = []
pair_summary = []

for name, path, mode in experiments:

    print("\n" + "=" * 50)
    print("MO HINH:", name)

    model, checkpoint = restore_model(
        path, mode
    )

    # Xac nhan lai checkpoint tren Validation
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

    # Du doan tren dataset ben ngoai
    start = time.perf_counter()

    probabilities = predict(
        model, mode, crossvul, C_crossvul
    )

    elapsed = time.perf_counter() - start

    probabilities = np.asarray(
        probabilities
    ).reshape(-1)

    assert len(probabilities) == len(crossvul["y"])
    assert np.isfinite(probabilities).all()

    predictions = (
        probabilities >= checkpoint["threshold"]
    ).astype(int)

    results = pd.DataFrame({
        "model": name,
        "sample_id": crossvul["sample_id"],
        "pair_id": crossvul["pair_id"],
        "cwe": crossvul["cwe"],
        "code_key": crossvul["code_key"],
        "in_scope": crossvul["in_scope"],
        "scope": meta["scope"].to_numpy(),
        "actual": crossvul["y"],
        "predicted": predictions,
        "probability": probabilities
    })

    results["correct"] = (
        results["actual"] == results["predicted"]
    )

    all_predictions.append(results)

    # 11. Chia pham vi danh gia
    scopes = [
        ("All CWE", results),

        (
            "In-scope CWE",
            results[
                results["scope"] == "In-scope CWE"
            ]
        ),

        (
            "Out-of-scope CWE",
            results[
                results["scope"] == "Out-of-scope CWE"
            ]
        ),

        (
            "Unknown CWE",
            results[
                results["scope"] == "Unknown CWE"
            ]
        )
    ]

    # Kiem tra so luong mau tung pham vi
    assert [len(part) for _, part in scopes] == [
        376, 68, 294, 14
    ]

    for scope, part in scopes:

        # Danh gia ca mau theo cap va mau duy nhat
        versions = [
            ("paired_samples", part),

            (
                "unique_samples",
                part.drop_duplicates(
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
                "dataset": "CrossVul",
                "scope": scope,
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

            print("\nPham vi:", scope)
            print("Loai du lieu:", version)
            print("So mau:", len(subset))

            for key, value in metrics.items():

                if isinstance(value, float):
                    print(f"{key}: {value:.6f}")
                else:
                    print(f"{key}: {value}")

        # 12. Danh gia tung cap truoc/sau ban va
        paired = part.pivot(
            index="pair_id",
            columns="actual",
            values="probability"
        )

        assert not paired.isna().any().any()

        p_before = paired[1]
        p_after = paired[0]

        both_correct = (
            (p_before >= 0.5)
            & (p_after < 0.5)
        )

        ranking_correct = (
            p_before > p_after
        )

        tied = p_before == p_after

        pair_summary.append({
            "model": name,
            "scope": scope,
            "pairs": len(paired),
            "both_correct_rate": float(
                both_correct.mean()
            ),
            "ranking_correct_rate": float(
                ranking_correct.mean()
            ),
            "tie_rate": float(tied.mean())
        })

    print(
        f"\nThoi gian du doan toan bo: "
        f"{elapsed:.2f} giay"
    )

# 13. Luu ket qua
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    "external_datasets/crossvul_test_results.csv",
    index=False
)

pd.concat(
    all_predictions,
    ignore_index=True
).to_csv(
    "external_datasets/crossvul_test_predictions.csv",
    index=False
)

pair_df = pd.DataFrame(pair_summary)

pair_df.to_csv(
    "external_datasets/crossvul_pair_results.csv",
    index=False
)

# 14. Bang tong hop ket qua
print("\nKET QUA CUNG PHAM VI CWE - MAU DUY NHAT")

main = summary_df[
    (summary_df["scope"] == "In-scope CWE")
    &
    (summary_df["version"] == "unique_samples")
]

columns = [
    "model", "samples", "accuracy",
    "precision", "recall", "f1",
    "fpr", "fnr"
]

print(
    main[columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nKET QUA TOAN BO CWE - MAU DUY NHAT")

full = summary_df[
    (summary_df["scope"] == "All CWE")
    &
    (summary_df["version"] == "unique_samples")
]

print(
    full[columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nKET QUA PHAN BIET TRUOC/SAU BAN VA")

print(
    pair_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nDa luu crossvul_test_results.csv")
print("Da luu crossvul_test_predictions.csv")
print("Da luu crossvul_pair_results.csv")

print("\nHOAN THANH KIEM THU CrossVul")