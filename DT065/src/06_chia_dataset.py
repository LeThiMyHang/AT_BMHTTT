
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Doc dataset da gom nhom
df = pd.read_csv("owasp_dataset_grouped.csv")

# Chia Train va tap du lieu con lai
splitter = GroupShuffleSplit(
    n_splits=1,
    train_size=0.7,
    random_state=42
)

train_idx, temp_idx = next(
    splitter.split(df, groups=df["group_id"])
)

train = df.iloc[train_idx].copy()
temp = df.iloc[temp_idx].copy()

# Chia phan con lai thanh Validation va Test
splitter2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.5,
    random_state=42
)

val_idx, test_idx = next(
    splitter2.split(temp, groups=temp["group_id"])
)

val = temp.iloc[val_idx].copy()
test = temp.iloc[test_idx].copy()

# Thong ke tung tap
for name, data in [
    ("Train", train),
    ("Validation", val),
    ("Test", test)
]:
    print("\nTap:", name)
    print("So mau:", len(data))
    print("Ty le:", round(len(data) / len(df) * 100, 2), "%")
    print("So nhom:", data["group_id"].nunique())
    print("Phan bo nhan:")
    print(data["label"].value_counts())

# Kiem tra trung nhom giua cac tap
train_groups = set(train["group_id"])
val_groups = set(val["group_id"])
test_groups = set(test["group_id"])

print("\nKiem tra trung nhom:")

print("Train - Validation:",
      len(train_groups & val_groups))

print("Train - Test:",
      len(train_groups & test_groups))

print("Validation - Test:",
      len(val_groups & test_groups))

# Kiem tra tinh toan ven
assert not train_groups & val_groups
assert not train_groups & test_groups
assert not val_groups & test_groups

assert len(train) + len(val) + len(test) == len(df)

# Luu cac tap du lieu
train.to_csv("owasp_train.csv", index=False)
val.to_csv("owasp_val.csv", index=False)
test.to_csv("owasp_test.csv", index=False)

print("\nDa luu 3 tap du lieu")
