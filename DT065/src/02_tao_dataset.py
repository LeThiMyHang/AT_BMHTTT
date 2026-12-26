import pandas as pd
from pathlib import Path

# Duong dan bang nhan
csv_path = Path("BenchmarkJava/expectedresults-1.2.csv")

# Thu muc chua ma nguon Java
java_dir = Path(
    "BenchmarkJava/src/main/java/org/owasp/benchmark/testcode"
)

# Doc va lam sach bang nhan
df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

df = df[["# test name", "category",
         "real vulnerability", "cwe"]]

df.columns = ["test_name", "category", "label", "cwe"]

# Kiem tra thu muc ma nguon
print("Thu muc Java ton tai:", java_dir.is_dir())

# Dem so file Java
java_files = list(java_dir.glob("*.java"))

print("So file Java:", len(java_files))
print("So mau trong bang nhan:", len(df))

# Kiem tra file ma nguon tuong ung voi tung nhan
missing_files = []

for name in df["test_name"]:
    file_path = java_dir / (name + ".java")

    if not file_path.is_file():
        missing_files.append(name)

print("So file ma nguon bi thieu:", len(missing_files))
print("Danh sach file thieu:", missing_files[:10])
# Kiem tra truoc khi ghep du lieu
if missing_files:
    raise ValueError("Con file ma nguon bi thieu")

# Doc noi dung tung file Java
source_codes = []

for name in df["test_name"]:
    file_path = java_dir / (name + ".java")

    code = file_path.read_text(encoding="utf-8")
    source_codes.append(code)

# Them noi dung ma nguon vao bang du lieu
df["source_code"] = source_codes

# Kiem tra ket qua sau khi ghep
print("\nKich thuoc dataset:", df.shape)

print("\nCac cot trong dataset:")
print(df.columns.tolist())

print("\nMa nguon cua mau dau tien:")
print(df["source_code"].iloc[0][:500])

# Kiem tra ma nguon rong
print("\nSo mau ma nguon rong:",
      df["source_code"].str.strip().eq("").sum())

# Kiem tra noi dung ma nguon trung lap
print("So ma nguon trung lap:",
      df["source_code"].duplicated().sum())
# Luu dataset sau khi ghep
df.to_csv(
    "owasp_dataset_raw.csv",
    index=False,
    encoding="utf-8"
)

print("\nDa luu file owasp_dataset_raw.csv")