import pandas as pd

df = pd.read_csv(
    "external_datasets/data_Java.csv",
    low_memory=False
)

print("KIEM TRA MA NGUON VA BAN VA")

# 1. Kiem tra kieu du lieu
print("\nKIEU DU LIEU")
print(df[["vul_code", "patch"]].dtypes)

# 2. Kiem tra ma nguon trung lap
print("\nTRUNG LAP")

print(
    "Vulnerable code trung lap:",
    df["vul_code"].duplicated().sum()
)

print(
    "Patch trung lap:",
    df["patch"].duplicated().sum()
)

# 3. Kiem tra do dai
print("\nDO DAI VULNERABLE CODE")
print(df["vul_code"].str.len().describe())

print("\nDO DAI PATCH")
print(df["patch"].str.len().describe())

# 4. Kiem tra noi dung rong
vul = df["vul_code"].fillna("").str.strip()
patch = df["patch"].fillna("").str.strip()

print("\nSo vulnerable code rong:",
      (vul == "").sum())

print("So patch rong:",
      (patch == "").sum())

print("So cap code va patch giong nhau:",
      (vul == patch).sum())

# 5. Kiem tra dinh dang patch
print("\nSO PATCH CO DAU HIEU DIFF")

diff_mask = patch.str.contains(
    r"(?m)^(diff --git|@@ |--- |\+\+\+ )",
    regex=True
)

print(diff_mask.sum())

# 6. Kiem tra CWE trung voi OWASP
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

matched = df[
    df["cwe_id"].isin(owasp_cwes)
]

print("\nCWE TRUNG PHAM VI OWASP")
print(
    matched["cwe_id"]
    .value_counts()
    .reindex(owasp_cwes, fill_value=0)
)

print("\nTong mau cung CWE:", len(matched))
print("Tong mau ngoai CWE:", len(df) - len(matched))

# 7. Xem thu 3 cap ma nguon
for i in range(3):

    row = df.iloc[i]

    print("\n" + "=" * 60)

    print("Mau:", i + 1)
    print("CWE:", row["cwe_id"])
    print("CVE:", row["cve_id"])
    print("Method:", row["method_name"])

    print("\nVULNERABLE CODE:")
    print(str(row["vul_code"])[:1500])

    print("\nPATCH:")
    print(str(row["patch"])[:1500])

print("\nHOAN THANH KIEM TRA BAN VA")