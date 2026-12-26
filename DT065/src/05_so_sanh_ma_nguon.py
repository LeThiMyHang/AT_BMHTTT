import pandas as pd
import difflib

df = pd.read_csv("owasp_dataset_final.csv")

# Lay hai mau co do tuong dong cao
a = df.loc[
    df["test_name"] == "BenchmarkTest01501"
].iloc[0]

b = df.loc[
    df["test_name"] == "BenchmarkTest02384"
].iloc[0]

print("Mau 1:", a["test_name"])
print("Nhan:", a["label"])
print("CWE:", a["cwe"])

print("\nMau 2:", b["test_name"])
print("Nhan:", b["label"])
print("CWE:", b["cwe"])

# So sanh ma nguon goc theo tung dong
diff = difflib.unified_diff(
    a["source_code"].splitlines(),
    b["source_code"].splitlines(),
    fromfile=a["test_name"],
    tofile=b["test_name"],
    lineterm=""
)

print("\nSu khac biet giua hai ma nguon:")

for line in diff:
    print(line)