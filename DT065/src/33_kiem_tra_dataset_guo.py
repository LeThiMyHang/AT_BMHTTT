
import pandas as pd
import hashlib
from pathlib import Path

path = Path("external_datasets/data_Java.csv")

# Kiem tra file tai ve
assert path.exists(), "Chua tim thay dataset"

checksum = hashlib.md5(path.read_bytes()).hexdigest()

print("KIEM TRA DATASET GUO & KHAN")
print("MD5:", checksum)

print(
    "Trung khop file goc:",
    checksum == "c43a699ab79534efbfa9b0520fa8c608"
)

# Doc dataset
df = pd.read_csv(path, low_memory=False)

print("\nKich thuoc dataset:", df.shape)

print("\nDANH SACH COT")
print(df.columns.tolist())

print("\nSO GIA TRI THIEU")
print(df.isna().sum())

if "is_vulnerable" in df.columns:

    print("\nPHAN BO NHAN")
    print(df["is_vulnerable"].value_counts(dropna=False))

if "programming_language" in df.columns:

    print("\nNGON NGU LAP TRINH")
    print(df["programming_language"].value_counts())

if "cwe_id" in df.columns:

    print("\nPHAN BO CWE")
    print(df["cwe_id"].value_counts(dropna=False))

if "code" in df.columns:

    print("\nSo mau code trung lap:",
          df["code"].duplicated().sum())

    print("\nDo dai ma nguon:")
    print(df["code"].dropna().str.len().describe())

print("\nHOAN THANH KIEM TRA DATASET")
