
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

folder = Path("external_datasets")
output = Path("ket_qua_tong_hop")
output.mkdir(exist_ok=True)

# 1. Danh sach mo hinh
models = [
    "TF-IDF + LR",
    "BiLSTM",
    "CNN",
    "Context-Aware BiLSTM",
    "Sequence-only",
    "Context-only"
]

main_models = models[:4]

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "fnr"
]

datasets = [
    "OWASP",
    "Guo & Khan",
    "Juliet",
    "CrossVul"
]

# 2. Doc ket qua thuc nghiem
owasp = pd.read_csv("owasp_test_results.csv")

guo = pd.read_csv(
    folder / "guo_test_results.csv"
)

juliet = pd.read_csv(
    folder / "juliet_test_results.csv"
)

crossvul = pd.read_csv(
    folder / "crossvul_test_results.csv"
)

ablation = pd.read_csv(
    "ablation_validation_results.csv"
)

# 3. Chon dung pham vi danh gia
def select_results(df, dataset, n, scope=None):

    part = df.copy()

    if "samples" in part.columns:
        part = part[part["samples"] == n]

    if scope is not None:
        if "scope" in part.columns:
            part = part[part["scope"] == scope]

    if "version" in part.columns:
        part = part[
            part["version"] == "unique_samples"
        ]

    part = part.copy()

    assert len(part) == 6, (
        f"Kiem tra lai {dataset}: "
        f"tim thay {len(part)} dong"
    )

    assert set(part["model"]) == set(models)
    assert part["model"].is_unique

    assert np.isfinite(
        part[metrics].to_numpy(dtype=float)
    ).all()

    assert (
        part[metrics].ge(0)
        & part[metrics].le(1)
    ).all().all()

    part["dataset"] = dataset
    part["samples"] = n

    return part[
        ["dataset", "model", "samples"] + metrics
    ]


owasp_main = select_results(
    owasp, "OWASP", 407
)

guo_main = select_results(
    guo, "Guo & Khan", 807, "In-scope CWE"
)

juliet_main = select_results(
    juliet, "Juliet", 181
)

crossvul_main = select_results(
    crossvul, "CrossVul", 60, "In-scope CWE"
)

# 4. Bang ket qua chinh
main = pd.concat([
    owasp_main,
    guo_main,
    juliet_main,
    crossvul_main
], ignore_index=True)

# 5. Bang ket qua mo rong
full = pd.concat([
    owasp_main,

    select_results(
        guo, "Guo & Khan", 3808, "All CWE"
    ),

    juliet_main,

    select_results(
        crossvul, "CrossVul", 338, "All CWE"
    )

], ignore_index=True)

main.to_csv(
    output / "01_ket_qua_cung_CWE.csv",
    index=False,
    encoding="utf-8-sig"
)

full.to_csv(
    output / "02_ket_qua_toan_bo_CWE.csv",
    index=False,
    encoding="utf-8-sig"
)

# 6. Ham ve bieu do so sanh
plt.rcParams["font.family"] = "DejaVu Sans"

colors = [
    "#8890AB",
    "#E89B91",
    "#8EC69E",
    "#B45E21"
]

def plot_comparison(data, metric, title, filename):

    table = data.pivot(
        index="dataset",
        columns="model",
        values=metric
    )

    table = table.reindex(
        index=datasets,
        columns=main_models
    )

    assert not table.isna().any().any()

    x = np.arange(len(datasets))
    width = 0.19

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for i, model in enumerate(main_models):

        values = table[model].to_numpy() * 100

        bars = ax.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=model,
            color=colors[i]
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8
        )

    ax.set_title(title, fontsize=14, pad=15)
    ax.set_ylabel("Tỷ lệ (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylim(0, 115)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=2,
        frameon=False
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        output / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# 7. Ve cac bieu do chinh
plot_comparison(
    main,
    "f1",
    "So sánh F1-score trên các dataset cùng phạm vi CWE",
    "03_so_sanh_F1.png"
)

plot_comparison(
    main,
    "recall",
    "So sánh khả năng phát hiện lỗ hổng",
    "04_so_sanh_Recall.png"
)

plot_comparison(
    main,
    "fpr",
    "So sánh tỷ lệ cảnh báo sai (FPR)",
    "05_so_sanh_FPR.png"
)

plot_comparison(
    full,
    "f1",
    "F1-score trên toàn bộ phạm vi CWE",
    "06_F1_toan_bo_CWE.png"
)

# 8. Truc quan hoa Ablation Study
ablation_models = [
    "Sequence-only",
    "Context-only",
    "Context-Aware BiLSTM"
]

val_f1 = ablation.set_index("model")["f1"]

test_f1 = owasp_main.set_index("model")["f1"]

x = np.arange(len(ablation_models))

fig, ax = plt.subplots(figsize=(10, 5))

bars1 = ax.bar(
    x - 0.18,
    val_f1.reindex(ablation_models) * 100,
    0.36,
    label="Validation",
    color="#8890AB"
)

bars2 = ax.bar(
    x + 0.18,
    test_f1.reindex(ablation_models) * 100,
    0.36,
    label="Test",
    color="#8EC69E"
)

ax.bar_label(bars1, fmt="%.2f", padding=3)
ax.bar_label(bars2, fmt="%.2f", padding=3)

ax.set_title("Đánh giá đóng góp của đặc trưng ngữ cảnh")
ax.set_ylabel("F1-score (%)")
ax.set_xticks(x)
ax.set_xticklabels(ablation_models)
ax.set_ylim(0, 110)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    output / "07_ablation_study.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# 9. In bang tong hop
print("TONG HOP KET QUA THUC NGHIEM")

print("\nKET QUA CUNG PHAM VI CWE")

print(
    main.pivot(
        index="model",
        columns="dataset",
        values="f1"
    ).reindex(
        index=models,
        columns=datasets
    ).to_string(
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nKET QUA TOAN BO CWE")

print(
    full.pivot(
        index="model",
        columns="dataset",
        values="f1"
    ).reindex(
        index=models,
        columns=datasets
    ).to_string(
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nDANH SACH FILE DA TAO")

for path in sorted(output.iterdir()):
    print(path.name)

print("\nHOAN THANH TONG HOP KET QUA")
