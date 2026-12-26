import pandas as pd

df = pd.read_csv("owasp_dataset_grouped.csv")

# Thong ke so mau va so nhom theo CWE
summary = df.groupby("cwe").agg(
    so_mau=("test_name", "count"),
    so_nhom=("group_id", "nunique")
)

print("Thong ke so nhom theo CWE:")
print(summary)

# Thong ke so nhom theo tung nhan
group_label = df.groupby(
    ["cwe", "label"]
)["group_id"].nunique().unstack(fill_value=0)

print("\nSo nhom theo CWE va nhan:")
print(group_label)

# Kiem tra rieng cac CWE dang gap van de
for cwe in [90, 614, 643]:
    data = df[df["cwe"] == cwe]

    print("\nChi tiet CWE-", cwe, sep="")

    print(
        pd.crosstab(
            data["group_id"],
            data["label"]
        )
    )

summary.to_csv("thong_ke_nhom_CWE.csv")