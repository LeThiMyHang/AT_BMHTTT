
import torch
import numpy as np
import json

from importlib import import_module

BiLSTM = import_module(
    "13_mo_hinh_bilstm"
).BiLSTM

torch.manual_seed(42)
torch.set_num_threads(4)

# Doc tu dien
with open("vocab.json", encoding="utf-8") as f:
    vocab = json.load(f)

vocab_size = len(vocab)
pad_idx = vocab["<PAD>"]

# Doc du lieu Train
data = np.load("owasp_train_encoded.npz")

print("Cac thanh phan trong file:", data.files)

X = data["X"]
y = data["y"]

print("Kich thuoc X:", X.shape)
print("Kich thuoc y:", y.shape)
print("Kich thuoc tu dien:", vocab_size)
print("PAD ID:", pad_idx)

# Kiem tra token ID
assert X.min() >= 0
assert X.max() < vocab_size

# Khoi tao mo hinh
model = BiLSTM(
    vocab_size=vocab_size,
    embedding_dim=128,
    hidden_dim=64,
    dropout=0.3,
    pad_idx=pad_idx
)

print("\nKien truc mo hinh:")
print(model)

# Dem tham so
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nTong tham so:", total_params)
print("Tham so huan luyen:", trainable_params)

# Lay 8 mau that trong Train
x_batch = torch.tensor(
    X[:8],
    dtype=torch.long
)

y_batch = torch.tensor(
    y[:8],
    dtype=torch.float32
).reshape(-1)

# Kiem tra padding nam o cuoi chuoi
mask = x_batch != pad_idx
assert not ((~mask[:, :-1]) & mask[:, 1:]).any()

# Kiem tra dau ra
model.eval()

with torch.no_grad():

    logits = model(x_batch)
    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities >= 0.5
    ).long()

print("\nKich thuoc dau vao:", x_batch.shape)
print("Kich thuoc dau ra:", logits.shape)

print("\nXac suat du doan:")
print(probabilities)

print("\nNhan du doan:")
print(predictions)

print("\nNhan thuc te:")
print(y_batch.long())

# Kiem tra ham loss
criterion = torch.nn.BCEWithLogitsLoss()

loss = criterion(logits, y_batch)

print("\nLoss ban dau:", loss.item())

print("\nKiem tra BiLSTM thanh cong")
