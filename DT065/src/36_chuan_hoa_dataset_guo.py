
import pandas as pd
import numpy as np
import json
import re
import hashlib

# 1. Doc cau hinh da huan luyen
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

with open("input_config.json", encoding="utf-8") as f:
    config = json.load(f)

MAX_LEN = config["max_length"]
PAD = vocab["<PAD>"]
UNK = vocab["<UNK>"]

print("CHUAN HOA DATASET GUO & KHAN")
print("Kich thuoc tu dien:", len(vocab))
print("Max length:", MAX_LEN)

# 2. Lam sach ma nguon
def clean_code(code):

    pattern = (
        r'("(?:\\.|[^"\\])*"'
        r"|'(?:\\.|[^'\\])*')"
        r"|(/\*[\s\S]*?\*/|//[^\r\n]*|\s+)"
    )

    code = re.sub(
        pattern,
        lambda m: (
            m.group(1)
            if m.group(1) is not None
            else " "
        ),
        str(code)
    )

    code = re.sub(
        r"BenchmarkTest\d+",
        "BenchmarkTest",
        code
    )

    return code.strip()


# 3. Token hoa
def tokenize(code):

    pattern = (
        r'"(?:\\.|[^"\\])*"'
        r"|'(?:\\.|[^'\\])*'"
        r"|[A-Za-z_$][A-Za-z0-9_$]*"
        r"|\d+(?:\.\d+)?"
        r"|==|!=|<=|>=|&&|\|\||\+\+|--"
        r"|[^\s]"
    )

    return re.findall(pattern, str(code))


# 4. Ma hoa bang tu dien cu
def encode(tokens):

    ids = [
        vocab.get(token, UNK)
        for token in tokens[:MAX_LEN]
    ]

    length = len(ids)

    ids += [PAD] * (MAX_LEN - length)

    return np.asarray(
        ids, dtype=np.int64
    ), length


# 5. Tao ma hash
def token_hash(tokens):

    content = json.dumps(
        tokens, ensure_ascii=False
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def encoded_hash(row):

    return hashlib.sha256(
        np.asarray(
            row, dtype="<i8"
        ).tobytes()
    ).hexdigest()


# 6. Xac nhan lai pipeline OWASP
train = pd.read_csv(
    "owasp_train_v3.csv"
)

with np.load(
    "owasp_train_encoded.npz",
    allow_pickle=False
) as data:

    old_X = data["X"]
    old_lengths = data["lengths"]
    old_names = data["test_name"]

assert np.array_equal(
    train["test_name"].astype(str).to_numpy(),
    old_names.astype(str)
)

mismatches = 0

for i, row in train.iterrows():

    tokens = tokenize(
        clean_code(row["source_code"])
    )

    expected_tokens = tokenize(
        row["clean_code"]
    )

    encoded, length = encode(tokens)

    if (
        tokens != expected_tokens
        or not np.array_equal(encoded, old_X[i])
        or length != old_lengths[i]
    ):

        mismatches += 1

print("\nKIEM TRA PIPELINE OWASP")
print("So mau doi chieu:", len(train))
print("So mau khong khop:", mismatches)

assert mismatches == 0, (
    "Can doi chieu lai ham tien xu ly goc"
)

print("Pipeline trung khop: True")

# 7. Thu thap hash cua du lieu OWASP
seen_code = set()
seen_encoded = set()

for split in ["train", "val", "test"]:

    data = pd.read_csv(
        f"owasp_{split}_v3.csv"
    )

    for code in data["clean_code"]:

        seen_code.add(
            token_hash(tokenize(code))
        )

    with np.load(
        f"owasp_{split}_encoded.npz",
        allow_pickle=False
    ) as encoded_data:

        for row in encoded_data["X"]:

            seen_encoded.add(
                encoded_hash(row)
            )

# 8. Tao mau truoc va sau ban va
pairs = pd.read_csv(
    "external_datasets/guo_java_pairs.csv"
)

owasp_cwes = {
    "CWE-22", "CWE-78", "CWE-79",
    "CWE-89", "CWE-90", "CWE-327",
    "CWE-328", "CWE-330", "CWE-501",
    "CWE-614", "CWE-643"
}

records = []
sequences = []

for _, row in pairs.iterrows():

    for column, label in [
        ("vul_code", 1),
        ("patch", 0)
    ]:

        code = clean_code(row[column])
        tokens = tokenize(code)

        encoded, length = encode(tokens)

        key = token_hash(tokens)
        enc_key = encoded_hash(encoded)

        records.append({
            "sample_id": f"{row['pair_id']}_{label}",
            "pair_id": row["pair_id"],
            "cwe_id": row["cwe_id"],
            "cve_id": row["cve_id"],
            "repo_url": row["repo_url"],
            "file_name": row["file_name"],
            "method_name": row["method_name"],
            "label": label,
            "clean_code": code,
            "code_key": key,
            "encoded_key": enc_key,
            "in_scope": row["cwe_id"] in owasp_cwes,
            "token_count": len(tokens),
            "length": length,
            "unk_count": int((encoded == UNK).sum()),
            "truncated": len(tokens) > MAX_LEN,
            "overlap_owasp": (
                key in seen_code
                or enc_key in seen_encoded
            )
        })

        sequences.append(encoded)

samples = pd.DataFrame(records)

X = np.stack(sequences)

print("\nDU LIEU TRUOC KHI KIEM TRA")
print("So cap:", len(pairs))
print("So mau:", len(samples))

# 9. Kiem tra mau thuan sau token hoa
label_counts = (
    samples.groupby("code_key")["label"]
    .nunique()
)

conflicts = set(
    label_counts[label_counts > 1].index
)

print(
    "So ma token co hai nhan:",
    len(conflicts)
)

conflict_mask = samples["code_key"].isin(
    conflicts
)

overlap_mask = samples["overlap_owasp"]

empty_mask = samples["length"] == 0

bad_pairs = set(
    samples.loc[
        conflict_mask | overlap_mask | empty_mask,
        "pair_id"
    ]
)

print(
    "So mau trung OWASP:",
    int(overlap_mask.sum())
)

print("So cap can loai:", len(bad_pairs))

# Loai ca cap de giu quan he truoc/sau
keep = ~samples["pair_id"].isin(bad_pairs)

samples.loc[~keep].to_csv(
    "external_datasets/guo_excluded_encoded.csv",
    index=False
)

X = X[keep.to_numpy()]

samples = (
    samples.loc[keep]
    .reset_index(drop=True)
)

# 10. Kiem tra trung lap trong bieu dien
encoded_conflicts = (
    samples.groupby("encoded_key")["label"]
    .nunique()
)

collision_count = int(
    (encoded_conflicts > 1).sum()
)

print(
    "\nSo bieu dien encoded co hai nhan:",
    collision_count
)

# Giu lai cac collision chi xuat hien
# sau ma hoa UNK/truncation.
# Day co the la gioi han cua mo hinh.

# 11. Thong ke
print("\nKET QUA SAU CHUAN HOA")

print("So cap:", samples["pair_id"].nunique())
print("So mau:", len(samples))
print("Kich thuoc X:", X.shape)

print("\nPHAN BO NHAN")
print(samples["label"].value_counts())

print("\nPHAN BO CWE CUNG PHAM VI")
print(
    samples.loc[samples["in_scope"]]
    .groupby("cwe_id")["pair_id"]
    .nunique()
)

for name, part in [
    ("Toan bo", samples),
    ("Cung CWE", samples[samples["in_scope"]]),
    ("Ngoai CWE", samples[~samples["in_scope"]])
]:

    print("\nPHAM VI:", name)

    print("So mau theo cap:", len(part))

    print(
        "So mau duy nhat:",
        len(part.drop_duplicates(
            subset=["code_key", "label"]
        ))
    )

    print(
        "So mau bi cat:",
        int(part["truncated"].sum())
    )

    total_tokens = part["length"].sum()

    unk_rate = (
        part["unk_count"].sum()
        / max(total_tokens, 1)
        * 100
    )

    print(f"Ty le UNK: {unk_rate:.2f}%")

# 12. Luu du lieu kiem thu
samples.to_csv(
    "external_datasets/guo_eval_samples.csv",
    index=False
)

np.savez_compressed(
    "external_datasets/guo_eval_encoded.npz",
    X=X,
    y=samples["label"].to_numpy(dtype=np.int64),
    lengths=samples["length"].to_numpy(dtype=np.int64),
    sample_id=samples["sample_id"].to_numpy(dtype=str),
    pair_id=samples["pair_id"].to_numpy(dtype=str),
    cwe=samples["cwe_id"].to_numpy(dtype=str),
    in_scope=samples["in_scope"].to_numpy(dtype=bool),
    code_key=samples["code_key"].to_numpy(dtype=str)
)

print("\nDa luu guo_eval_samples.csv")
print("Da luu guo_eval_encoded.npz")

print("HOAN THANH CHUAN HOA DATASET GUO")
