
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class BiLSTM(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=64,
        dropout=0.3,
        pad_idx=0
    ):
        super().__init__()

        self.pad_idx = pad_idx

        # Chuyen token ID thanh vector
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )

        # Doc chuoi ma nguon theo hai chieu
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)

        # Phan loai nhi phan
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):

        # Tinh do dai that, khong tinh PAD
        lengths = (x != self.pad_idx).sum(dim=1)
        lengths = lengths.clamp(min=1)

        embedded = self.embedding(x)

        # Bo qua phan padding khi xu ly
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, cell) = self.lstm(packed)

        # Ghep trang thai cua hai chieu LSTM
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        logits = self.fc(combined)

        return logits.squeeze(-1)
