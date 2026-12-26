import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Doc dataset da loai trung
df = pd.read_csv("owasp_dataset_final.csv")

# Bieu dien ma nguon thanh vector
vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    lowercase=False
)

X = vectorizer.fit_transform(df["clean_code"])

# Tinh do tuong dong giua cac mau
similarity = cosine_similarity(X)

# Chi lay cac cap mau khac nhau
rows, cols = np.triu_indices(len(df), k=1)
scores = similarity[rows, cols]

# Thong ke cac cap co do tuong dong cao
print("Tong so mau:", len(df))

for threshold in [0.90, 0.95, 0.99]:
    print(
        f"So cap tuong dong >= {threshold}:",
        (scores >= threshold).sum()
    )

# Lay 10 cap giong nhau nhat
top = np.argsort(scores)[-10:][::-1]

print("\n10 cap ma nguon giong nhau nhat:")

for i in top:
    a = rows[i]
    b = cols[i]

    print(
        df.iloc[a]["test_name"],
        df.iloc[b]["test_name"],
        "Do tuong dong:", round(scores[i], 4),
        "Nhan:", df.iloc[a]["label"],
        df.iloc[b]["label"]
    )
    # Gom nhom cac mau co do tuong dong cao
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

threshold = 0.95

mask = scores >= threshold

group_rows = rows[mask]
group_cols = cols[mask]

graph = coo_matrix(
    (
        [1] * len(group_rows),
        (group_rows, group_cols)
    ),
    shape=(len(df), len(df))
).tocsr()

n_groups, group_ids = connected_components(
    graph,
    directed=False
)

df["group_id"] = group_ids

print("\nTong so nhom:", n_groups)

print("\n10 nhom co nhieu mau nhat:")
print(df["group_id"].value_counts().head(10))

print("\nSo nhom co ca hai nhan:")
print(
    (df.groupby("group_id")["label"].nunique() > 1).sum()
)

df.to_csv(
    "owasp_dataset_grouped.csv",
    index=False,
    encoding="utf-8"
)

print("\nDa luu owasp_dataset_grouped.csv")