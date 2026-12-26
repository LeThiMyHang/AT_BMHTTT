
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



# 8. Doc dataset CrossVul
df = pd.read_csv(
    folder / "crossvul_java_pairs.csv",
    keep_default_na=False
)

OWASP_CWES = {
    22, 78, 79, 89, 90, 327,
    328, 330, 501, 614, 643
}

print("\nCHUAN HOA DATASET CROSSVUL")
print("So cap ban dau:", len(df))

assert df["pair_id"].is_unique

# Chi su dung CVE khong trung Guo
known = (
    df["known_cve"].astype(str).str.lower()
    == "true"
)

overlap = (
    df["overlap_guo_cve"].astype(str).str.lower()
    == "true"
)

eligible = df.loc[
    known & ~overlap
].copy()

print("So cap khong trung CVE:", len(eligible))

assert len(eligible) == 222


# 9. Thu thap hash cua cac dataset ben ngoai
external_code = set()
external_encoded = set()

for dataset in ["guo", "juliet"]:

    previous = pd.read_csv(
        folder / f"{dataset}_eval_samples.csv",
        keep_default_na=False
    )

    assert "clean_code" in previous.columns

    for code in previous["clean_code"]:

        external_code.add(
            token_hash(tokenize(code))
        )

    with np.load(
        folder / f"{dataset}_eval_encoded.npz",
        allow_pickle=False
    ) as data:

        for row in data["X"]:

            external_encoded.add(
                encoded_hash(row)
            )

print("\nKIEM TRA TRUNG LAP LIEN DATASET")
print("So hash ma nguon ben ngoai:", len(external_code))
print("So hash encoded ben ngoai:", len(external_encoded))


# 10. Tien xu ly va ma hoa
records = []
sequences = []

for _, row in eligible.iterrows():

    cwe_id = str(row["cwe_id"])

    match = re.fullmatch(
        r"CWE-(\d+)",
        cwe_id
    )

    cwe = int(match.group(1)) if match else None

    if cwe is None:
        scope = "Unknown CWE"

    elif cwe in OWASP_CWES:
        scope = "In-scope CWE"

    else:
        scope = "Out-of-scope CWE"

    for label, column in [
        (1, "vul_code"),
        (0, "patch")
    ]:

        # Giu pipeline OWASP
        # Khong dung normalize_juliet
        code = clean_code(row[column])

        tokens = tokenize(code)

        encoded, length = encode(tokens)

        key = token_hash(tokens)

        enc_key = encoded_hash(encoded)

        records.append({
            "sample_id": f"CROSSVUL_{len(records):06d}",
            "pair_id": row["pair_id"],
            "file_name": row["file_name"],
            "cve_id": row["cve_id"],
            "commit_url": row["commit_url"],
            "cwe_id": cwe_id,
            "label": label,
            "clean_code": code,
            "code_key": key,
            "encoded_key": enc_key,
            "scope": scope,
            "in_scope": cwe in OWASP_CWES,
            "token_count": len(tokens),
            "length": length,
            "unk_count": int(
                (encoded == UNK).sum()
            ),
            "truncated": len(tokens) > MAX_LEN,

            "overlap_owasp": (
                key in seen_code
                or enc_key in seen_encoded
            ),

            "overlap_external": (
                key in external_code
                or enc_key in external_encoded
            )
        })

        sequences.append(encoded)

samples = pd.DataFrame(records)

X = np.stack(sequences)

print("\nDU LIEU TRUOC KHI LOC")
print("So cap:", samples["pair_id"].nunique())
print("So mau:", len(samples))


# 11. Kiem tra mau thuan nhan
label_counts = (
    samples.groupby("code_key")["label"]
    .nunique()
)

conflicts = set(
    label_counts[label_counts > 1].index
)

samples["label_conflict"] = (
    samples["code_key"].isin(conflicts)
)

samples["empty_code"] = (
    samples["length"] == 0
)

print("\nKIEM TRA CHAT LUONG")

print(
    "So ma token co hai nhan:",
    len(conflicts)
)

print(
    "So mau trung OWASP:",
    int(samples["overlap_owasp"].sum())
)

print(
    "So mau trung Guo hoac Juliet:",
    int(samples["overlap_external"].sum())
)

print(
    "So mau rong:",
    int(samples["empty_code"].sum())
)

# Loai ca cap neu mot mau khong hop le
bad_mask = (
    samples["label_conflict"]
    | samples["overlap_owasp"]
    | samples["overlap_external"]
    | samples["empty_code"]
)

excluded_pairs = set(
    samples.loc[bad_mask, "pair_id"]
)

keep = ~samples["pair_id"].isin(
    excluded_pairs
)

print(
    "So cap can loai:",
    len(excluded_pairs)
)

samples.loc[~keep].to_csv(
    folder / "crossvul_excluded_encoded.csv",
    index=False
)

X = X[keep.to_numpy()]

samples = (
    samples.loc[keep]
    .reset_index(drop=True)
)

assert len(samples) > 0

# Moi cap phai co ca hai nhan
assert (
    samples.groupby("pair_id")["label"]
    .agg(["size", "nunique"])
    .eq(2)
    .all()
    .all()
)


# 12. Kiem tra gioi han ma hoa
encoded_conflicts = (
    samples.groupby("encoded_key")["label"]
    .nunique()
)

same_encoded_pairs = (
    samples.groupby("pair_id")["encoded_key"]
    .nunique()
    .eq(1)
)

print(
    "\nSo encoded co hai nhan:",
    int((encoded_conflicts > 1).sum())
)

print(
    "So cap truoc/sau co encoded giong nhau:",
    int(same_encoded_pairs.sum())
)

print(
    "So cap co encoded khac nhau:",
    int((~same_encoded_pairs).sum())
)

# Khong loai collision encoded
# Day la gioi han can duoc danh gia


# 13. Thong ke du lieu
unique = samples.drop_duplicates(
    subset=["code_key", "label"]
)

print("\nKET QUA SAU CHUAN HOA")

print("So cap:", samples["pair_id"].nunique())
print("So mau:", len(samples))
print("So mau duy nhat:", len(unique))
print("Kich thuoc X:", X.shape)

print("\nPHAN BO NHAN")
print(samples["label"].value_counts())

print("\nPHAN BO CWE VA NHAN")

print(
    pd.crosstab(
        samples["cwe_id"],
        samples["label"]
    )
)

print("\nDO DAI TOKEN")
print(samples["token_count"].describe())

# Thong ke theo pham vi CWE
versions = [
    ("All CWE", samples),

    (
        "In-scope CWE",
        samples[samples["scope"] == "In-scope CWE"]
    ),

    (
        "Out-of-scope CWE",
        samples[samples["scope"] == "Out-of-scope CWE"]
    ),

    (
        "Unknown CWE",
        samples[samples["scope"] == "Unknown CWE"]
    )
]

for name, subset in versions:

    print("\nPHAM VI:", name)

    print(
        "So cap:",
        subset["pair_id"].nunique()
    )

    print("So mau:", len(subset))

    print(
        "So mau duy nhat:",
        len(subset.drop_duplicates(
            subset=["code_key", "label"]
        ))
    )

    print(
        "So mau bi cat:",
        int(subset["truncated"].sum())
    )

    unk_rate = (
        subset["unk_count"].sum()
        / max(subset["length"].sum(), 1)
        * 100
    )

    print(f"Ty le UNK: {unk_rate:.2f}%")


# 14. Luu dataset kiem thu
samples.to_csv(
    folder / "crossvul_eval_samples.csv",
    index=False
)

np.savez_compressed(
    folder / "crossvul_eval_encoded.npz",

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

    pair_id=samples["pair_id"].to_numpy(
        dtype=str
    ),

    cwe=samples["cwe_id"].to_numpy(
        dtype=str
    ),

    scope=samples["scope"].to_numpy(
        dtype=str
    ),

    in_scope=samples["in_scope"].to_numpy(
        dtype=bool
    ),

    code_key=samples["code_key"].to_numpy(
        dtype=str
    )
)

print("\nDa luu crossvul_eval_samples.csv")
print("Da luu crossvul_eval_encoded.npz")

print("HOAN THANH CHUAN HOA CROSSVUL")
