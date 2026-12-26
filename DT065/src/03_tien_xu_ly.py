import pandas as pd
import re

# Doc dataset da ghep
df = pd.read_csv("owasp_dataset_raw.csv")

print("So mau ban dau:", len(df))

# Nhan dien chuoi ky tu, chu thich va khoang trang
pattern = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
    r'|/\*[\s\S]*?\*/'
    r'|//[^\r\n]*'
    r'|\s+'
)

# Ham tien xu ly ma nguon
def clean_code(code):

    def replace_match(match):
        text = match.group()

        if text.startswith(("/*", "//")):
            return " "

        if text.isspace():
            return " "

        return text

    # Loai bo chu thich va chuan hoa khoang trang
    code = pattern.sub(replace_match, code)

    # Chuan hoa ten mau Benchmark
    code = re.sub(
        r"BenchmarkTest\d+",
        "BenchmarkTest",
        code
    )

    return code.strip()

# Ap dung cho toan bo dataset
df["clean_code"] = df["source_code"].apply(clean_code)

# So sanh truoc va sau khi xu ly
print("\nMa nguon truoc khi xu ly:")
print(df["source_code"].iloc[0][:500])

print("\nMa nguon sau khi xu ly:")
print(df["clean_code"].iloc[0][:500])

# Kiem tra du lieu sau tien xu ly
print("\nSo mau sau khi xu ly:", len(df))

print("So ma nguon rong:",
      df["clean_code"].eq("").sum())

print("So ma nguon trung sau khi xu ly:",
      df["clean_code"].duplicated().sum())

# Luu dataset
df.to_csv(
    "owasp_dataset_clean.csv",
    index=False,
    encoding="utf-8"
)

print("\nDa luu owasp_dataset_clean.csv")
# Kiem tra cac mau trung lap
duplicates = df[
    df["clean_code"].duplicated(keep=False)
].sort_values("clean_code")

print("\nDanh sach cac mau trung lap:")
print(duplicates[["test_name", "category", "label", "cwe"]])

# Kiem tra cac nhom trung co nhan mau thuan
conflicts = duplicates.groupby("clean_code")["label"].nunique()

print("\nSo nhom trung co nhan mau thuan:")
print((conflicts > 1).sum())
# Loai bo ma nguon trung lap
df = df.drop_duplicates(
    subset=["clean_code"],
    keep="first"
).reset_index(drop=True)

# Kiem tra lai du lieu
print("\nTong so mau sau khi loai trung:", len(df))

print("\nSo mau trung con lai:",
      df["clean_code"].duplicated().sum())

print("\nPhan bo nhan sau khi loai trung:")
print(df["label"].value_counts())

# Luu dataset da loai trung
df.to_csv(
    "owasp_dataset_final.csv",
    index=False,
    encoding="utf-8"
)

print("\nDa luu owasp_dataset_final.csv")