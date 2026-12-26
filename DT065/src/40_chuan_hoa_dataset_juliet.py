
import pandas as pd
import numpy as np
import json
import re
import hashlib

from pathlib import Path

folder = Path("external_datasets")

# 1. Doc cau hinh OWASP
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

with open("input_config.json", encoding="utf-8") as f:
    config = json.load(f)

MAX_LEN = config["max_length"]
PAD = vocab["<PAD>"]
UNK = vocab["<UNK>"]

print("CHUAN HOA DATASET JULIET")
print("Kich thuoc tu dien:", len(vocab))
print("Max length:", MAX_LEN)


# 2. Tien xu ly giong OWASP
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


# 3. Token hoa giong OWASP
TOKEN_PATTERN = (
    r'"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
    r"|[A-Za-z_$][A-Za-z0-9_$]*"
    r"|\d+(?:\.\d+)?"
    r"|==|!=|<=|>=|&&|\|\||\+\+|--"
    r"|[^\s]"
)


def tokenize(code):

    return re.findall(TOKEN_PATTERN, str(code))


# 4. Loai dau hieu nhan rieng cua Juliet
def normalize_juliet(code):

    code = clean_code(code)

    # Bo public/private/protected o khai bao method
    code = re.sub(
        r"^(public|private|protected)\s+",
        "",
        code
    )

    # Trung hoa ten dinh danh good/bad
    mapping = {}

    def replace_identifier(match):

        token = match.group()

        if re.fullmatch(
            r"(?:good|bad|Good|Bad)"
            r"(?:[A-Z0-9_][A-Za-z0-9_$]*)?",
            token
        ):

            if token not in mapping:

                mapping[token] = (
                    f"neutralId{len(mapping) + 1}"
                )

            return mapping[token]

        return token

    code = re.sub(
        TOKEN_PATTERN,
        replace_identifier,
        code
    )

    return code


# 5. Ma hoa bang tu dien cu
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


# 6. Xac nhan pipeline OWASP
train = pd.read_csv("owasp_train_v3.csv")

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

    encoded, length = encode(tokens)

    if (
        tokens != tokenize(row["clean_code"])
        or not np.array_equal(encoded, old_X[i])
        or length != old_lengths[i]
    ):
        mismatches += 1

print("\nKIEM TRA PIPELINE OWASP")
print("So mau doi chieu:", len(train))
print("So mau khong khop:", mismatches)

assert mismatches == 0

print("Pipeline trung khop: True")


# 7. Thu thap hash cua OWASP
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
    ) as data:

        for row in data["X"]:

            seen_encoded.add(
                encoded_hash(row)
            )


# 8. Doc dataset Juliet
df = pd.read_csv(
    folder / "juliet_methods_raw.csv"
)

print("\nSo mau ban dau:", len(df))

assert df["sample_id"].is_unique
assert df["source_code"].notna().all()
assert set(df["label"]) == {0, 1}

records = []
sequences = []

for _, row in df.iterrows():

    code = normalize_juliet(
        row["source_code"]
    )

    tokens = tokenize(code)

    encoded, length = encode(tokens)

    key = token_hash(tokens)
    enc_key = encoded_hash(encoded)

    records.append({
        "sample_id": row["sample_id"],
        "case_id": row["case_id"],
        "file_name": row["file_name"],
        "original_method": row["original_method"],
        "cwe_id": row["cwe_id"],
        "label": int(row["label"]),
        "clean_code": code,
        "code_key": key,
        "encoded_key": enc_key,
        "in_scope": True,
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


# 9. Kiem tra mau thuan nhan
label_counts = (
    samples.groupby("code_key")["label"]
    .nunique()
)

conflicts = set(
    label_counts[label_counts > 1].index
)

conflict_mask = samples["code_key"].isin(
    conflicts
)

overlap_mask = samples["overlap_owasp"]

empty_mask = samples["length"] == 0

print("\nKIEM TRA CHAT LUONG DU LIEU")

print(
    "So ma token co hai nhan:",
    len(conflicts)
)

print(
    "So mau bi anh huong boi mau thuan:",
    int(conflict_mask.sum())
)

print(
    "So mau trung OWASP:",
    int(overlap_mask.sum())
)

print(
    "So mau rong:",
    int(empty_mask.sum())
)

keep = ~(
    conflict_mask
    | overlap_mask
    | empty_mask
)

samples.loc[~keep].to_csv(
    folder / "juliet_excluded_encoded.csv",
    index=False
)

X = X[keep.to_numpy()]

samples = (
    samples.loc[keep]
    .reset_index(drop=True)
)

assert len(samples) > 0
assert set(samples["label"]) == {0, 1}


# 10. Kiem tra trung lap va collision
unique = samples.drop_duplicates(
    subset=["code_key", "label"]
)

encoded_conflicts = (
    samples.groupby("encoded_key")["label"]
    .nunique()
)

print(
    "\nSo bieu dien encoded co hai nhan:",
    int((encoded_conflicts > 1).sum())
)

print(
    "So mau trung lap cung nhan:",
    len(samples) - len(unique)
)

# Giu cac mau encoded collision
# de danh gia gioi han cua mo hinh


# 11. Thong ke
print("\nKET QUA SAU CHUAN HOA")

print("So mau con lai:", len(samples))
print("So mau duy nhat:", len(unique))

print(
    "So test case con lai:",
    samples["case_id"].nunique()
)

print("Kich thuoc X:", X.shape)

print("\nPHAN BO NHAN - TOAN BO")
print(samples["label"].value_counts())

print("\nPHAN BO NHAN - MAU DUY NHAT")
print(unique["label"].value_counts())

print("\nPHAN BO CWE VA NHAN")
print(pd.crosstab(
    samples["cwe_id"], samples["label"]
))

print(
    "\nSo mau bi cat:",
    int(samples["truncated"].sum())
)

unk_rate = (
    samples["unk_count"].sum()
    / max(samples["length"].sum(), 1)
    * 100
)

print(f"Ty le UNK: {unk_rate:.2f}%")


# 12. Luu dataset kiem thu
samples.to_csv(
    folder / "juliet_eval_samples.csv",
    index=False
)

np.savez_compressed(
    folder / "juliet_eval_encoded.npz",

    X=X,

    y=samples["label"].to_numpy(
        dtype=np.int64
    ),

    lengths=samples["length"].to_numpy(
        dtype=np.int64
    ),

    sample_id=samples["sample_id"].to_numpy(
        dtype=str
    ),

    case_id=samples["case_id"].to_numpy(
        dtype=str
    ),

    cwe=samples["cwe_id"].to_numpy(
        dtype=str
    ),

    in_scope=samples["in_scope"].to_numpy(
        dtype=bool
    ),

    code_key=samples["code_key"].to_numpy(
        dtype=str
    )
)

print("\nDa luu juliet_eval_samples.csv")
print("Da luu juliet_eval_encoded.npz")

print("HOAN THANH CHUAN HOA JULIET")
