
import pandas as pd
from pathlib import Path

# 1. Doc dataset goc
df = pd.read_csv(
    "external_datasets/data_Java.csv",
    low_memory=False
)

print("LOC DATASET GUO & KHAN")
print("So cap ban dau:", len(df))

# 2. Kiem tra phan mo rong file
df["extension"] = df["file_name"].apply(
    lambda x: Path(str(x)).suffix.lower()
)

print("\nPHAN BO PHAN MO RONG")
print(df["extension"].value_counts(dropna=False))

# 3. Loc file Java
java = df[
    df["extension"] == ".java"
].copy()

non_java = df[
    df["extension"] != ".java"
].copy()

print("\nSo cap file .java:", len(java))
print("So cap khong phai file .java:", len(non_java))

print("\nVI DU FILE KHONG PHAI JAVA")
print(
    non_java[
        ["file_name", "method_name", "cwe_id"]
    ].head(10).to_string(index=False)
)

# 4. Kiem tra dau hieu C/C++ trong file Java
pattern = (
    r"\bstruct\s+\w+\s*\*"
    r"|\b__u(?:8|16|32|64)\b"
    r"|(?m:^\s*#\s*include\b)"
)

suspect = (
    java["vul_code"].str.contains(
        pattern, regex=True, na=False
    )
    |
    java["patch"].str.contains(
        pattern, regex=True, na=False
    )
)

print(
    "\nSo cap Java co dau hieu C/C++:",
    int(suspect.sum())
)

java[suspect].to_csv(
    "external_datasets/guo_suspect_review.csv",
    index=False
)

java = java[~suspect].copy()

# 5. Loai bo cap trung lap hoan toan
before = len(java)

java = java.drop_duplicates(
    subset=["vul_code", "patch"]
).copy()

print(
    "\nSo cap trung lap da loai:",
    before - len(java)
)

# 6. Kiem tra ma nguon xuat hien o ca hai nhan
vulnerable_codes = set(
    java["vul_code"].str.strip()
)

patched_codes = set(
    java["patch"].str.strip()
)

conflicts = (
    vulnerable_codes & patched_codes
)

print(
    "So ma nguon xuat hien o ca hai nhan:",
    len(conflicts)
)

conflict_mask = (
    java["vul_code"].str.strip().isin(conflicts)
    |
    java["patch"].str.strip().isin(conflicts)
)

print(
    "So cap bi anh huong boi mau thuan:",
    int(conflict_mask.sum())
)

java = java[~conflict_mask].copy()

# 7. Xac dinh pham vi CWE
owasp_cwes = [
    "CWE-22",
    "CWE-78",
    "CWE-79",
    "CWE-89",
    "CWE-90",
    "CWE-327",
    "CWE-328",
    "CWE-330",
    "CWE-501",
    "CWE-614",
    "CWE-643"
]

java["in_scope"] = java["cwe_id"].isin(
    owasp_cwes
)

# 8. Luu danh sach cap du lieu
java = java.reset_index(drop=True)

java["pair_id"] = [
    f"GUO_{i:05d}"
    for i in range(len(java))
]

java.to_csv(
    "external_datasets/guo_java_pairs.csv",
    index=False
)

non_java.to_csv(
    "external_datasets/guo_excluded_non_java.csv",
    index=False
)

# 9. Thong ke ket qua
print("\nKET QUA SAU KHI LOC")
print("Tong cap con lai:", len(java))

print(
    "So cap cung pham vi CWE:",
    int(java["in_scope"].sum())
)

print(
    "So cap ngoai pham vi CWE:",
    int((~java["in_scope"]).sum())
)

print("\nPHAN BO CWE CUNG PHAM VI")
print(
    java.loc[java["in_scope"], "cwe_id"]
    .value_counts()
    .reindex(owasp_cwes, fill_value=0)
)

print(
    "\nSo vulnerable code duy nhat:",
    java["vul_code"].nunique()
)

print(
    "So patched code duy nhat:",
    java["patch"].nunique()
)

print("\nDa luu guo_java_pairs.csv")
print("HOAN THANH LOC DATASET GUO")
