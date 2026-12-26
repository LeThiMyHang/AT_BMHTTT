
import torch
import torch.nn as nn
import numpy as np
import json


class CNN(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        num_filters=64,
        kernel_sizes=(3, 5, 7),
        dropout=0.3,
        pad_idx=0
    ):
        super().__init__()

        self.pad_idx = pad_idx
        self.kernel_sizes = kernel_sizes

        # 1. Embedding
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )

        # 2. Cac lop tich chap Conv1D
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=k
            )
            for k in kernel_sizes
        ])

        # 3. Dropout
        self.dropout = nn.Dropout(dropout)

        # 4. Lop phan loai
        self.fc = nn.Linear(
            num_filters * len(kernel_sizes),
            1
        )

    def forward(self, x):

        # Do dai that cua moi mau
        lengths = (
            x != self.pad_idx
        ).sum(dim=1)

        # Cat phan PAD du thua trong batch
        max_len = max(
            max(self.kernel_sizes),
            int(lengths.max().item())
        )

        x = x[:, :max_len]

        # Embedding
        embedded = self.embedding(x)

        # Doi chieu de dua vao Conv1D
        embedded = embedded.transpose(1, 2)

        pooled_features = []

        # Trich xuat dac trung
        for conv, k in zip(
            self.convs,
            self.kernel_sizes
        ):

            features = torch.relu(
                conv(embedded)
            )

            # Chi giu cua so chua token that
            positions = torch.arange(
                features.size(2),
                device=x.device
            )

            valid = (
                positions.unsqueeze(0) + k
                <= lengths.unsqueeze(1)
            )

            # Loai anh huong cua PAD
            features = features.masked_fill(
                ~valid.unsqueeze(1),
                0.0
            )

            # Global Max Pooling
            pooled = features.amax(dim=2)

            pooled_features.append(pooled)

        # Ghep dac trung
        combined = torch.cat(
            pooled_features,
            dim=1
        )

        combined = self.dropout(combined)

        logits = self.fc(combined)

        return logits.squeeze(-1)


# KIEM TRA MO HINH
if __name__ == "__main__":

    torch.manual_seed(42)
    torch.set_num_threads(4)

    # Doc tu dien da tao
    with open(
        "vocab.json",
        encoding="utf-8"
    ) as f:
        vocab = json.load(f)

    # Doc du lieu Train
    with np.load(
        "owasp_train_encoded.npz"
    ) as data:

        X = torch.tensor(
            data["X"][:8],
            dtype=torch.long
        )

        y = torch.tensor(
            data["y"][:8],
            dtype=torch.float32
        ).reshape(-1)

    # Khoi tao CNN
    model = CNN(
        vocab_size=len(vocab),
        embedding_dim=128,
        num_filters=64,
        kernel_sizes=(3, 5, 7),
        dropout=0.3,
        pad_idx=vocab["<PAD>"]
    )

    print("KIEM TRA MO HINH CNN")

    print("\nKien truc:")
    print(model)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTong tham so:", total_params)
    print("Tham so huan luyen:", trainable_params)

    print("\nKich thuoc dau vao:", X.shape)

    model.eval()

    # Kiem tra forward
    logits = model(X)

    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities >= 0.5
    ).long()

    print("Kich thuoc dau ra:", logits.shape)

    print("\nXac suat du doan:")
    print(probabilities.detach())

    print("\nNhan du doan:")
    print(predictions)

    print("\nNhan thuc te:")
    print(y.long())

    # Kiem tra loss va backward
    criterion = nn.BCEWithLogitsLoss()

    loss = criterion(logits, y)

    loss.backward()

    gradients_ok = all(
        p.grad is not None
        and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nLoss ban dau:", loss.item())

    print("Gradient hop le:", gradients_ok)

    assert gradients_ok

    print("\nKIEM TRA CNN THANH CONG")
