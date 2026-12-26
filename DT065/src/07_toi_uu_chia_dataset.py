
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("owasp_dataset_grouped.csv")

# Ty le chia mong muon
target = np.array([0.70, 0.15, 0.15])

# Ty le mau co lo hong cua toan dataset
positive_rate = df["label"].mean()

best_score = float("inf")
best_split = None
best_seed = None

# Thu 100 cach chia du lieu
for seed in range(100):

    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=0.7,
        random_state=seed
    )

    train_idx, temp_idx = next(
        splitter.split(df, groups=df["group_id"])
    )

    train = df.iloc[train_idx]
    temp = df.iloc[temp_idx]

    splitter2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.5,
        random_state=seed
    )

    val_idx, test_idx = next(
        splitter2.split(
            temp,
            groups=temp["group_id"]
        )
    )

    val = temp.iloc[val_idx]
    test = temp.iloc[test_idx]

    datasets = [train, val, test]

    # Moi tap phai co du hai nhan
    if any(d["label"].nunique() != 2 for d in datasets):
        continue

    # Tinh sai lech ty le so mau
    ratios = np.array([
        len(d) / len(df) for d in datasets
    ])

    size_error = np.abs(ratios - target).sum()

    # Tinh sai lech phan bo nhan
    label_error = sum(
        abs(d["label"].mean() - positive_rate)
        for d in datasets
    )

    # Tong sai lech
    score = size_error + label_error

    if score < best_score:
        best_score = score
        best_split = (train.copy(), val.copy(), test.copy())
        best_seed = seed

# Lay cach chia tot nhat trong 100 lan thu
assert best_split is not None

train, val, test = best_split

print("Seed duoc chon:", best_seed)
print("Tong sai lech:", round(best_score, 6))

for name, data in [
    ("Train", train),
    ("Validation", val),
    ("Test", test)
]:
    print("\nTap:", name)
    print("So mau:", len(data))
    print("Ty le:", round(len(data)/len(df)*100, 2), "%")
    print("So nhom:", data["group_id"].nunique())
    print("So loai CWE:", data["cwe"].nunique())
    print("Phan bo nhan:")
    print(data["label"].value_counts())

# Kiem tra trung nhom
g1 = set(train["group_id"])
g2 = set(val["group_id"])
g3 = set(test["group_id"])

assert not g1 & g2
assert not g1 & g3
assert not g2 & g3

assert len(train) + len(val) + len(test) == len(df)

print("\nSo nhom trung Train - Val:", len(g1 & g2))
print("So nhom trung Train - Test:", len(g1 & g3))
print("So nhom trung Val - Test:", len(g2 & g3))

# Luu rieng, khong ghi de ket qua cu
train.to_csv("owasp_train_v2.csv", index=False)
val.to_csv("owasp_val_v2.csv", index=False)
test.to_csv("owasp_test_v2.csv", index=False)

print("\nDa luu 3 tap du lieu v2")
# Kiem tra do bao phu CWE
all_cwe = set(df["cwe"])

for name, data in [
    ("Train", train),
    ("Validation", val),
    ("Test", test)
]:
    missing = all_cwe - set(data["cwe"])

    print("\nTap:", name)
    print("CWE bi thieu:", sorted(missing))

# Bang phan bo CWE cua 3 tap
cwe_distribution = pd.concat(
    [
        train["cwe"].value_counts().rename("Train"),
        val["cwe"].value_counts().rename("Validation"),
        test["cwe"].value_counts().rename("Test")
    ],
    axis=1
).fillna(0).astype(int).sort_index()

print("\nPhan bo CWE cua 3 tap:")
print(cwe_distribution)

cwe_distribution.to_csv("phan_bo_CWE_3_tap.csv")