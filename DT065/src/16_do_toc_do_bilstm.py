
import torch
import numpy as np
import time

from importlib import import_module

BiLSTM = import_module("13_mo_hinh_bilstm").BiLSTM

# Doc checkpoint cu
checkpoint = torch.load(
    "bilstm_best.pt",
    map_location="cpu",
    weights_only=False
)

model = BiLSTM(**checkpoint["model_config"])

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.train()

criterion = torch.nn.BCEWithLogitsLoss()

# Lay cung 32 mau Train de so sanh
with np.load("owasp_train_encoded.npz") as data:

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(data["X"]),
        size=32,
        replace=False
    )

    X = torch.tensor(
        data["X"][indices],
        dtype=torch.long
    )

    y = torch.tensor(
        data["y"][indices],
        dtype=torch.float32
    ).reshape(-1)

print("KIEM TRA TOC DO CPU")
print("Batch size:", len(y))

results = {}

for threads in [1, 2, 4]:

    torch.set_num_threads(threads)

    times = []

    print(f"\nDang thu {threads} luong CPU...", flush=True)

    for repeat in range(2):

        torch.manual_seed(42)

        model.zero_grad(set_to_none=True)

        start = time.perf_counter()

        logits = model(X)

        loss = criterion(logits, y)

        loss.backward()

        elapsed = time.perf_counter() - start

        times.append(elapsed)

        print(
            f"Lan {repeat + 1}: {elapsed:.2f} giay",
            flush=True
        )

    average = sum(times) / len(times)

    results[threads] = average

    print(f"Trung binh: {average:.2f} giay/batch")

print("\nKET QUA SO SANH")

for threads, elapsed in results.items():

    print(f"{threads} luong: {elapsed:.2f} giay/batch")

best = min(results, key=results.get)

print("\nSo luong CPU threads nhanh nhat:", best)

print("Hoan thanh kiem tra toc do")
