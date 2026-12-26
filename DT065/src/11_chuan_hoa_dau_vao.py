
import pandas as pd
import numpy as np
import re
import json
import matplotlib.pyplot as plt

MAX_LENGTH = 1024

# Doc tu dien da tao tu Train
with open("vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

# Doc 3 tap du lieu
train = pd.read_csv("owasp_train_v3.csv")
val = pd.read_csv("owasp_val_v3.csv")
test = pd.read_csv("owasp_test_v3.csv")

# Giu nguyen tokenizer cua buoc 10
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

# Chuyen token thanh ID
def encode(tokens):
    return [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens
    ]

# Chuan hoa do dai
def prepare_dataset(df, name):
    X = []
    lengths = []
    original_lengths = []
    truncated = 0

    for code in df["clean_code"]:
        tokens = tokenize(code)
        ids = encode(tokens)

        original_lengths.append(len(ids))

        # Cat chuoi neu qua dai
        if len(ids) > MAX_LENGTH:
            truncated += 1
            ids = ids[:MAX_LENGTH]

        lengths.append(len(ids))

        # Bo sung PAD neu chuoi ngan
        ids += [vocab["<PAD>"]] * (
            MAX_LENGTH - len(ids)
        )

        X.append(ids)

    X = np.array(X, dtype=np.int64)
    y = df["label"].astype(int).to_numpy()
    lengths = np.array(lengths, dtype=np.int64)

    # Kiem tra du lieu
    assert X.shape == (len(df), MAX_LENGTH)
    assert set(np.unique(y)).issubset({0, 1})
    assert lengths.min() > 0
    assert X.min() >= 0
    assert X.max() < len(vocab)

    print("\nTap:", name)
    print("Kich thuoc X:", X.shape)
    print("Kich thuoc y:", y.shape)
    print("So mau bi cat:", truncated)
    print(
        "Ty le mau bi cat:",
        round(truncated / len(df) * 100, 2),
        "%"
    )
    print(
        "Ty le PAD:",
        round(np.mean(X == 0) * 100, 2),
        "%"
    )

    # Luu du lieu de huan luyen
    np.savez_compressed(
        f"owasp_{name}_encoded.npz",
        X=X,
        y=y,
        lengths=lengths,
        test_name=df["test_name"].astype(str).to_numpy(dtype=str),
        cwe=df["cwe"].to_numpy(dtype=np.int64),
        group_id=df["group_id"].to_numpy(dtype=np.int64)
    )

    return original_lengths

train_lengths = prepare_dataset(train, "train")
val_lengths = prepare_dataset(val, "val")
test_lengths = prepare_dataset(test, "test")

# Luu cau hinh dau vao
config = {
    "max_length": MAX_LENGTH,
    "vocab_size": len(vocab),
    "pad_id": vocab["<PAD>"],
    "unk_id": vocab["<UNK>"],
    "padding": "post",
    "truncation": "post"
}

with open("input_config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)

# Ve bieu do do dai token cua Train
plt.figure(figsize=(10, 6))

plt.hist(
    train_lengths,
    bins=30,
    edgecolor="black"
)

plt.axvline(
    MAX_LENGTH,
    color="red",
    linestyle="--",
    label="Max length = 1024"
)

plt.title("Phan bo do dai token - Train")
plt.xlabel("So token")
plt.ylabel("So mau")
plt.legend()
plt.tight_layout()

plt.savefig(
    "05_phan_bo_do_dai_token.png",
    dpi=300
)

plt.close()

print("\nDa luu du lieu va cau hinh dau vao")
