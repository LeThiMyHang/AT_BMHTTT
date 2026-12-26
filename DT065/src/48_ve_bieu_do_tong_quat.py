import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path("ket_qua_tong_hop")

df = pd.read_csv(
    folder / "08_phan_tich_tong_quat.csv"
)

models = [
    "TF-IDF + LR",
    "BiLSTM",
    "CNN",
    "Context-Aware BiLSTM"
]

datasets = [
    "OWASP",
    "Guo & Khan",
    "Juliet",
    "CrossVul"
]

table = df.pivot(
    index="dataset",
    columns="model",
    values="balanced_accuracy"
).reindex(
    index=datasets,
    columns=models
) * 100

ax = table.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8,
    color=[
        "#8890AB",
        "#B45E21",
        "#E89B91",
        "#8EC69E"
    ]
)

plt.axhline(
    y=50,
    color="gray",
    linestyle="--",
    label="Baseline 50%"
)

for bars in ax.containers:
    ax.bar_label(
        bars,
        fmt="%.1f",
        fontsize=8,
        padding=3
    )

plt.title("Cross-dataset Balanced Accuracy")
plt.ylabel("Balanced Accuracy (%)")
plt.xlabel("Dataset")
plt.ylim(0, 110)
plt.xticks(rotation=0)
plt.legend()
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    folder / "09_balanced_accuracy.png",
    dpi=300
)

plt.close()

print("DA LUU 09_balanced_accuracy.png")
print("HOAN THANH")