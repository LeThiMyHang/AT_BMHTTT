import torch
import numpy as np
import time

from importlib import import_module

BiLSTM = import_module("13_mo_hinh_bilstm").BiLSTM

torch.set_num_threads(4)

# Doc checkpoint
checkpoint = torch.load(
    "bilstm_best.pt",
    map_location="cpu",
    weights_only=False
)

model = BiLSTM(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])

# Lay 32 mau Train
with np.load("owasp_train_encoded.npz") as data:
    rng = np.random.default_rng(42)
    indices = rng.choice(
        len(data["X"]), size=32, replace=False
    )

    X = torch.tensor(
        data["X"][indices], dtype=torch.long
    )

    y = torch.tensor(
        data["y"][indices], dtype=torch.float32
    ).reshape(-1)

criterion = torch.nn.BCEWithLogitsLoss()


# Cach xu ly moi
def forward_fast(model, x):

    lengths = (x != model.pad_idx).sum(dim=1)
    lengths = lengths.clamp(min=1)

    max_len = int(lengths.max().item())
    x = x[:, :max_len]

    batch_size = x.size(0)
    rows = torch.arange(batch_size)
    steps = torch.arange(max_len).unsqueeze(0)

    # Padding ben phai: lay trang thai LSTM thuan
    embedded_right = model.embedding(x)

    output_right, _ = model.lstm(
        embedded_right
    )

    hidden_size = model.lstm.hidden_size

    forward_hidden = output_right[
        rows, lengths - 1, :hidden_size
    ]

    # Padding ben trai: lay trang thai LSTM nghich
    shifts = max_len - lengths.unsqueeze(1)

    indices = (steps - shifts) % max_len

    x_left = x.gather(1, indices)

    embedded_left = model.embedding(x_left)

    output_left, _ = model.lstm(
        embedded_left
    )

    backward_hidden = output_left[
        rows, max_len - lengths, hidden_size:
    ]

    combined = torch.cat(
        (forward_hidden, backward_hidden),
        dim=1
    )

    combined = model.dropout(combined)

    return model.fc(combined).squeeze(-1)


# Kiem tra toc do va tinh tuong duong
def benchmark(name, forward_fn):

    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(42)

    print(f"\nDang kiem tra: {name}", flush=True)

    start = time.perf_counter()

    logits = forward_fn(X)
    loss = criterion(logits, y)
    loss.backward()

    elapsed = time.perf_counter() - start

    gradients = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    print("Loss:", loss.item())
    print(f"Thoi gian: {elapsed:.2f} giay")

    return logits.detach(), gradients, elapsed


print("KIEM TRA TOI UU BILSTM")
print("CPU threads:", torch.get_num_threads())
print("MKLDNN:", torch.backends.mkldnn.enabled)
print("Batch size:", len(X))

old_output, old_grads, old_time = benchmark(
    "Cach cu - Packed LSTM",
    model
)

new_output, new_grads, new_time = benchmark(
    "Cach moi - Dense LSTM",
    lambda x: forward_fast(model, x)
)

output_diff = (
    old_output - new_output
).abs().max().item()

grad_diff = max(
    (old_grads[k] - new_grads[k]).abs().max().item()
    for k in old_grads
)

output_equal = torch.allclose(
    old_output, new_output,
    atol=1e-5, rtol=1e-4
)

grad_equal = all(
    torch.allclose(
        old_grads[k], new_grads[k],
        atol=1e-5, rtol=1e-3
    )
    for k in old_grads
)

print("\nKET QUA SO SANH")
print(f"Cach cu: {old_time:.2f} giay")
print(f"Cach moi: {new_time:.2f} giay")

print("Sai lech dau ra:", output_diff)
print("Sai lech gradient:", grad_diff)
print("Dau ra tuong duong:", output_equal)
print("Gradient tuong duong:", grad_equal)

print(f"Toc do tang: {old_time / new_time:.2f} lan")

if output_equal and grad_equal:
    print("KIEM TRA TUONG DUONG THANH CONG")
else:
    print("CAN KIEM TRA LAI PHUONG PHAP")