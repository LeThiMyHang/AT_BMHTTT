
import pandas as pd
from pathlib import Path

# Xac dinh duong dan file du lieu
dataset = Path("BenchmarkJava/expectedresults-1.2.csv")

# Doc file CSV
df = pd.read_csv(dataset)

# Hien thi 5 dong dau tien
print("5 dong dau tien:")
print(df.head())

# Kiem tra so luong mau
print("\nTong so mau:", len(df))

# Kiem tra ten cac cot
print("\nTen cac cot:")
print(df.columns.tolist())
# Loai bo khoang trang thua trong ten cot
df.columns = df.columns.str.strip()

# Chi giu lai 4 cot can thiet
df = df[["# test name", "category", "real vulnerability", "cwe"]]

# Doi ten cot cho de su dung
df.columns = ["test_name", "category", "label", "cwe"]

# Hien thi du lieu sau khi lam sach
print("\nDu lieu sau khi lam sach:")
print(df.head())

# Kiem tra du lieu bi thieu
print("\nSo gia tri bi thieu:")
print(df.isnull().sum())
# Thong ke so luong mau theo nhan
print("\nPhan bo nhan:")
print(df["label"].value_counts())

# Tinh ty le phan tram
print("\nTy le phan tram:")
print(df["label"].value_counts(normalize=True) * 100)

# Dem so loai CWE
print("\nSo loai CWE:", df["cwe"].nunique())

# Kiem tra ten mau bi trung
print("\nSo ten mau bi trung:", df["test_name"].duplicated().sum())
# Ve bieu do phan bo nhan
import matplotlib.pyplot as plt

counts = df["label"].value_counts().reindex([True, False])

plt.figure(figsize=(8, 6))

plt.pie(
    counts.values,
    labels=["Có lỗ hổng", "Không có lỗ hổng"],
    autopct="%1.2f%%",
    colors=["#e57373", "#81c784"],
    startangle=90
)

plt.title("Phân bố nhãn OWASP BenchmarkJava")

plt.tight_layout()

# Luu bieu do thanh file anh
plt.savefig("03_phan_bo_nhan.png", dpi=300)

plt.show()
# Thong ke so luong mau theo tung CWE
cwe_counts = df.groupby(["cwe", "label"]).size().unstack(fill_value=0)
cwe_counts = cwe_counts.reindex(columns=[True, False], fill_value=0)

print("\nPhan bo du lieu theo CWE:")
print(cwe_counts)

# Doi ten cot
cwe_counts.columns = ["Có lỗ hổng", "Không có lỗ hổng"]

# Dat ten cho tung CWE
cwe_counts.index = ["CWE-" + str(i) for i in cwe_counts.index]

# Ve bieu do cot
ax = cwe_counts.plot(
    kind="bar",
    figsize=(12, 6),
    color=["#e57373", "#81c784"]
)

plt.title("Phân bố dữ liệu theo từng loại CWE")
plt.xlabel("Loại CWE")
plt.ylabel("Số lượng mẫu")
plt.xticks(rotation=45)
plt.legend()

# Hien thi so luong tren moi cot
for container in ax.containers:
    ax.bar_label(container, fontsize=8)

plt.tight_layout()
plt.savefig("04_phan_bo_CWE.png", dpi=300)
plt.show()