
import numpy as np
import pandas as pd
import json
import joblib
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

SEED = 42
THRESHOLD = 0.5

# 1. Doc tu dien va cau hinh
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

with open("input_config.json", encoding="utf-8") as f:
    input_config = json.load(f)

PAD_ID = vocab["<PAD>"]

# 2. Doc du lieu
def load_dataset(path):

    with np.load(path) as data:

        X = data["X"]
        y = data["y"].reshape(-1)
        names = data["test_name"]
        cwe = data["cwe"]
        groups = data["group_id"]

    # Chuyen token ID thanh chuoi
    # Loai bo padding
    documents = [
        " ".join(
            str(int(token))
            for token in row
            if token != PAD_ID
        )
        for row in X
    ]

    return documents, y, names, cwe, groups


X_train, y_train, _, _, group_train = load_dataset(
    "owasp_train_encoded.npz"
)

X_val, y_val, names, cwe, group_val = load_dataset(
    "owasp_val_encoded.npz"
)

assert not (
    set(group_train) & set(group_val)
)

print("HUAN LUYEN TF-IDF + LOGISTIC REGRESSION")

print("So mau Train:", len(X_train))
print("So mau Validation:", len(X_val))

# 3. Xay dung Pipeline
pipeline = Pipeline([

    ("tfidf", TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 3),
        min_df=2,
        max_features=30000,
        sublinear_tf=True
    )),

    ("classifier", LogisticRegression(
        C=1.0,
        solver="liblinear",
        max_iter=1000,
        random_state=SEED
    ))

])

# 4. Huan luyen
start = time.perf_counter()

pipeline.fit(X_train, y_train)

training_time = time.perf_counter() - start

print("\nHUAN LUYEN THANH CONG")

print(
    "So dac trung TF-IDF:",
    len(pipeline.named_steps["tfidf"].vocabulary_)
)

print(
    f"Thoi gian huan luyen: {training_time:.2f} giay"
)

# 5. Danh gia
def evaluate(documents, labels):

    positive_index = list(
        pipeline.classes_
    ).index(1)

    probabilities = pipeline.predict_proba(
        documents
    )[:, positive_index]

    predictions = (
        probabilities >= THRESHOLD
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
        "fnr": float(fn / (fn + tp))
    }

    return metrics, probabilities, predictions


train_metrics, _, _ = evaluate(
    X_train, y_train
)

val_metrics, probabilities, predictions = evaluate(
    X_val, y_val
)

# 6. In ket qua
print("\nKET QUA TRAIN")

for key, value in train_metrics.items():
    print(f"{key}: {value:.6f}")

print("\nKET QUA VALIDATION")

for key, value in val_metrics.items():
    print(f"{key}: {value:.6f}")

tn, fp, fn, tp = confusion_matrix(
    y_val,
    predictions,
    labels=[0, 1]
).ravel()

print("\nCONFUSION MATRIX")

print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

# 7. Luu mo hinh
checkpoint = {
    "pipeline": pipeline,
    "vocab": vocab,
    "input_config": input_config,
    "threshold": THRESHOLD,
    "seed": SEED,
    "train_metrics": train_metrics,
    "val_metrics": val_metrics,
    "training_time": training_time
}

joblib.dump(
    checkpoint,
    "tfidf_lr_model.joblib"
)

# 8. Luu ket qua danh gia
comparison = pd.DataFrame({
    "Train": train_metrics,
    "Validation": val_metrics
})

comparison.to_csv(
    "tfidf_lr_metrics.csv"
)

results = pd.DataFrame({
    "test_name": names,
    "cwe": cwe,
    "group_id": group_val,
    "actual": y_val,
    "predicted": predictions,
    "probability": probabilities
})

results["correct"] = (
    results["actual"]
    == results["predicted"]
)

results.to_csv(
    "tfidf_lr_validation_predictions.csv",
    index=False
)

print("\nDa luu mo hinh va ket qua")

print("HOAN THANH TF-IDF + LR")
