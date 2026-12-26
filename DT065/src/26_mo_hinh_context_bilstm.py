
import torch
import torch.nn as nn
import numpy as np
import json

from importlib import import_module

BiLSTM = import_module("13_mo_hinh_bilstm").BiLSTM


class ContextBiLSTM(BiLSTM):

    def __init__(
        self,
        vocab_size,
        context_dim=15,
        embedding_dim=128,
        hidden_dim=64,
        context_hidden=32,
        dropout=0.3,
        pad_idx=0
    ):

        super().__init__(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            pad_idx=pad_idx
        )

        # Nhanh dac trung ngu canh
        self.context_branch = nn.Sequential(

            nn.Linear(
                context_dim,
                context_hidden
            ),

            nn.ReLU()
        )

        # Lop phan loai sau khi ket hop
        self.fc = nn.Linear(
            hidden_dim * 2 + context_hidden,
            1
        )

    def encode_sequence(self, x):

        # Do dai that cua chuoi
        lengths = (
            x != self.pad_idx
        ).sum(dim=1).clamp(min=1)

        max_len = int(
            lengths.max().item()
        )

        x = x[:, :max_len]

        rows = torch.arange(
            x.size(0), device=x.device
        )

        steps = torch.arange(
            max_len, device=x.device
        ).unsqueeze(0)

        hidden_size = self.lstm.hidden_size

        # LSTM thuan
        embedded_right = self.embedding(x)

        output_right, _ = self.lstm(
            embedded_right
        )

        forward_hidden = output_right[
            rows,
            lengths - 1,
            :hidden_size
        ]

        # LSTM nghich
        shifts = (
            max_len - lengths.unsqueeze(1)
        )

        indices = (
            steps - shifts
        ) % max_len

        x_left = x.gather(
            1, indices
        )

        embedded_left = self.embedding(
            x_left
        )

        output_left, _ = self.lstm(
            embedded_left
        )

        backward_hidden = output_left[
            rows,
            max_len - lengths,
            hidden_size:
        ]

        return torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

    def forward(self, x, context):

        # Nhanh 1: dac trung chuoi
        sequence_features = (
            self.encode_sequence(x)
        )

        # Nhanh 2: dac trung ngu canh
        context_features = (
            self.context_branch(context)
        )

        # Ket hop hai nhanh
        combined = torch.cat(
            (
                sequence_features,
                context_features
            ),
            dim=1
        )

        combined = self.dropout(
            combined
        )

        return self.fc(
            combined
        ).squeeze(-1)


# Doc va kiem tra du lieu cua hai nhanh
def load_context_dataset(
    sequence_path,
    context_path
):

    with np.load(sequence_path) as seq:
        with np.load(context_path) as ctx:

            # Dam bao hai nhanh dung cung mau
            for key in [
                "test_name",
                "y",
                "group_id",
                "cwe"
            ]:

                assert np.array_equal(
                    seq[key], ctx[key]
                ), f"Du lieu khong khop: {key}"

            X = torch.tensor(
                seq["X"],
                dtype=torch.long
            )

            C = torch.tensor(
                ctx["features"],
                dtype=torch.float32
            )

            y = torch.tensor(
                seq["y"],
                dtype=torch.float32
            ).reshape(-1)

    assert len(X) == len(C) == len(y)
    assert torch.isfinite(C).all()

    return X, C, y


# KIEM TRA MO HINH
if __name__ == "__main__":

    torch.manual_seed(42)
    torch.set_num_threads(4)

    with open(
        "vocab.json",
        encoding="utf-8"
    ) as f:

        vocab = json.load(f)

    with open(
        "context_config.json",
        encoding="utf-8"
    ) as f:

        context_config = json.load(f)

    context_dim = len(
        context_config["feature_names"]
    )

    X, C, y = load_context_dataset(

        "owasp_train_encoded.npz",

        "context_train.npz"
    )

    X_val, C_val, y_val = load_context_dataset(

        "owasp_val_encoded.npz",

        "context_val.npz"
    )

    assert C.shape[1] == context_dim
    assert C_val.shape[1] == context_dim

    print("KIEM TRA CONTEXT-AWARE BILSTM")

    print("\nDu lieu hai nhanh trung khop: True")

    print("Train sequence:", X.shape)
    print("Train context:", C.shape)

    print("Validation sequence:", X_val.shape)
    print("Validation context:", C_val.shape)

    model = ContextBiLSTM(
        vocab_size=len(vocab),
        context_dim=context_dim,
        embedding_dim=128,
        hidden_dim=64,
        context_hidden=32,
        dropout=0.3,
        pad_idx=vocab["<PAD>"]
    )

    print("\nKien truc mo hinh:")
    print(model)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nTong tham so:", total_params)

    # Lay 8 mau Train
    X_batch = X[:8]
    C_batch = C[:8]
    y_batch = y[:8]

    model.eval()

    logits = model(
        X_batch,
        C_batch
    )

    probabilities = torch.sigmoid(
        logits
    )

    predictions = (
        probabilities >= 0.5
    ).long()

    print("\nSequence input:", X_batch.shape)
    print("Context input:", C_batch.shape)
    print("Output:", logits.shape)

    print("\nXac suat du doan:")
    print(probabilities.detach())

    print("\nNhan du doan:")
    print(predictions)

    print("\nNhan thuc te:")
    print(y_batch.long())

    criterion = nn.BCEWithLogitsLoss()

    loss = criterion(
        logits,
        y_batch
    )

    loss.backward()

    gradients_ok = all(
        p.grad is not None
        and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.requires_grad
    )

    context_gradient = (
        model.context_branch[0]
        .weight.grad.norm().item()
    )

    print("\nLoss ban dau:", loss.item())

    print("Gradient hop le:", gradients_ok)

    print(
        "Context gradient norm:",
        context_gradient
    )

    assert gradients_ok

    print(
        "\nKIEM TRA CONTEXT-AWARE BILSTM THANH CONG"
    )
