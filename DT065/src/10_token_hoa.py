
import pandas as pd
import numpy as np
import re
import json
from collections import Counter

# Doc 3 tap du lieu chinh thuc
train = pd.read_csv("owasp_train_v3.csv")
val = pd.read_csv("owasp_val_v3.csv")
test = pd.read_csv("owasp_test_v3.csv")

# Ham tach token ma nguon Java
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

# Token hoa tung tap
train_tokens = train["clean_code"].apply(tokenize)
val_tokens = val["clean_code"].apply(tokenize)
test_tokens = test["clean_code"].apply(tokenize)

# Xem thu ket qua
print("50 token dau tien:")
print(train_tokens.iloc[0][:50])

# Chi thong ke token tu tap Train
counter = Counter()

for tokens in train_tokens:
    counter.update(tokens)

print("\nTong token trong Train:", sum(counter.values()))
print("So token khac nhau:", len(counter))

# Tao tu dien token
vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

for token, count in counter.most_common():
    if count >= 2:
        vocab[token] = len(vocab)

print("Kich thuoc tu dien:", len(vocab))

print("\n20 token pho bien nhat:")
for token, count in counter.most_common(20):
    print(token, count)

# Thong ke do dai chuoi
for name, data in [
    ("Train", train_tokens),
    ("Validation", val_tokens),
    ("Test", test_tokens)
]:
    lengths = data.apply(len)

    print("\nTap:", name)
    print("Do dai nho nhat:", lengths.min())
    print("Do dai lon nhat:", lengths.max())
    print("Do dai trung binh:", round(lengths.mean(), 2))
    print("Trung vi:", lengths.median())
    print("P90:", np.percentile(lengths, 90))
    print("P95:", np.percentile(lengths, 95))
    print("P99:", np.percentile(lengths, 99))

    total = sum(len(tokens) for tokens in data)

    unknown = sum(
        token not in vocab
        for tokens in data
        for token in tokens
    )

    print("Ty le UNK:", round(unknown / total * 100, 2), "%")

# Chuyen token thanh ID
def encode(tokens):
    return [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens
    ]

print("\n50 ID dau tien:")
print(encode(train_tokens.iloc[0])[:50])

# Luu tu dien de su dung lai
with open("vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)

print("\nDa luu vocab.json")
