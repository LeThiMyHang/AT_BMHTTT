
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

# Doc dataset da gom nhom
df = pd.read_csv("owasp_dataset_grouped.csv")

# Chuyen nhan ve 0 va 1
df["label"] = df["label"].map(
    {True: 1, False: 0, "True": 1, "False": 0}
)

assert df["label"].notna().all()
df["label"] = df["label"].astype(int)

# Thong tin dataset
n = len(df)
all_cwe = sorted(df["cwe"].unique())
groups = df["group_id"].to_numpy()
labels = df["label"].to_numpy()

target = [0.70, 0.15, 0.15]
positive_ratio = labels.mean()

# Ma hoa cap CWE va nhan
cwe_map = {
    cwe: i for i, cwe in enumerate(all_cwe)
}

pair_ids = np.array([
    cwe_map[cwe] * 2 + label
    for cwe, label in zip(df["cwe"], labels)
])

total_counts = np.bincount(
    pair_ids,
    minlength=len(all_cwe) * 2
)

best_score = float("inf")
best_seed = None
best_split = None
best_missing = None

# Thu nhieu cach chia theo nhom
for seed in range(2000):

    split1 = GroupShuffleSplit(
        n_splits=1,
        train_size=0.7,
        random_state=seed
    )

    train_idx, temp_idx = next(
        split1.split(df, groups=groups)
    )

    split2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.5,
        random_state=seed
    )

    val_local, test_local = next(
        split2.split(
            temp_idx,
            groups=groups[temp_idx]
        )
    )

    val_idx = temp_idx[val_local]
    test_idx = temp_idx[test_local]

    parts = [train_idx, val_idx, test_idx]

    score = 0
    missing = 0

    for idx, ratio in zip(parts, target):

        # Sai lech ty le so mau
        score += 3 * abs(len(idx) / n - ratio)

        # Sai lech ty le nhan
        score += abs(
            labels[idx].mean() - positive_ratio
        )

        # Phan bo theo CWE va nhan
        counts = np.bincount(
            pair_ids[idx],
            minlength=len(all_cwe) * 2
        )

        # Dem cac cap CWE-nhan bi thieu
        missing += np.sum(
            (counts == 0) & (total_counts > 0)
        )

        # Sai lech phan bo tung CWE va nhan
        expected = total_counts * ratio

        score += np.mean(
            abs(counts - expected)
            / np.maximum(expected, 1)
        )

    # Uu tien do bao phu CWE va nhan
    score += missing * 10

    if score < best_score:
        best_score = score
        best_seed = seed
        best_split = parts
        best_missing = missing

    if (seed + 1) % 500 == 0:
        print("Da thu:", seed + 1, "seed")

# Lay ket qua tot nhat
train = df.iloc[best_split[0]].copy()
val = df.iloc[best_split[1]].copy()
test = df.iloc[best_split[2]].copy()

print("\nSeed tot nhat:", best_seed)
print("Diem sai lech:", round(best_score, 6))
print("So cap CWE-nhan bi thieu:", best_missing)

# Thong ke tung tap
for name, data in [
    ("Train", train),
    ("Validation", val),
    ("Test", test)
]:
    print("\nTap:", name)
    print("So mau:", len(data))
    print("Ty le:", round(len(data) / n * 100, 2), "%")
    print("So nhom:", data["group_id"].nunique())
    print("So CWE:", data["cwe"].nunique())
    print("Phan bo nhan:")
    print(data["label"].value_counts())

    print("\nPhan bo CWE va nhan:")
    print(
        pd.crosstab(
            data["cwe"],
            data["label"]
        ).reindex(
            index=all_cwe,
            columns=[0, 1],
            fill_value=0
        )
    )

# Kiem tra trung nhom
g1 = set(train["group_id"])
g2 = set(val["group_id"])
g3 = set(test["group_id"])

print("\nTrung nhom Train - Val:", len(g1 & g2))
print("Trung nhom Train - Test:", len(g1 & g3))
print("Trung nhom Val - Test:", len(g2 & g3))

assert not g1 & g2
assert not g1 & g3
assert not g2 & g3

assert len(train) + len(val) + len(test) == n

# Luu ket qua, khong ghi de file cu
train.to_csv("owasp_train_v3.csv", index=False)
val.to_csv("owasp_val_v3.csv", index=False)
test.to_csv("owasp_test_v3.csv", index=False)

print("\nDa luu 3 tap du lieu v3")
