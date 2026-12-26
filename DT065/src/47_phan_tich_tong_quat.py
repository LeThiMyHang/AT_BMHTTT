import pandas as pd
import numpy as np
from pathlib import Path

folder = Path("ket_qua_tong_hop")

df = pd.read_csv(
    folder / "01_ket_qua_cung_CWE.csv"
)

# So mau duong tinh va am tinh
counts = {
    "OWASP": (217, 190),
    "Guo & Khan": (445, 362),
    "Juliet": (102, 79),
    "CrossVul": (26, 34)
}

for dataset, (pos, neg) in counts.items():

    mask = df["dataset"] == dataset

    assert (df.loc[mask, "samples"] == pos + neg).all()

    expected_accuracy = (
        df.loc[mask, "recall"] * pos
        + (1 - df.loc[mask, "fpr"]) * neg
    ) / (pos + neg)

    assert np.allclose(
        expected_accuracy,
        df.loc[mask, "accuracy"],
        atol=1e-5
    )

    df.loc[mask, "positive"] = pos
    df.loc[mask, "negative"] = neg

    df.loc[mask, "baseline_f1"] = (
        2 * pos / (2 * pos + neg)
    )

df["specificity"] = 1 - df["fpr"]

df["balanced_accuracy"] = (
    df["recall"] + df["specificity"]
) / 2

df["f1_gain_over_baseline"] = (
    df["f1"] - df["baseline_f1"]
)

df.to_csv(
    folder / "08_phan_tich_tong_quat.csv",
    index=False,
    encoding="utf-8-sig"
)

print("PHAN TICH KHA NANG TONG QUAT HOA")

print(
    df[[
        "dataset",
        "model",
        "f1",
        "baseline_f1",
        "balanced_accuracy",
        "f1_gain_over_baseline"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nHOAN THANH PHAN TICH")