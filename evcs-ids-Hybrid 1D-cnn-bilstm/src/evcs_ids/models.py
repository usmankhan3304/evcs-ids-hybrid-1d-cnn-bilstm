"""Neural network architectures.

All models except the `Plain*` baselines take input of shape (batch, features, time),
i.e. features are Conv1d channels (see `training.WindowDataset`).
"""

import torch.nn as nn


def _conv_stack(in_features, conv_filters, kernel_size):
    layers, c_in = [], in_features
    for c_out in conv_filters:
        layers += [nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                   nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]
        c_in = c_out
    return nn.Sequential(*layers)


class CNNBiLSTM(nn.Module):
    """Proposed hybrid model.

    Conv1d(64) -> Conv1d(128) (each with BatchNorm + ReLU) -> MaxPool(2)
    -> BiLSTM(128) -> last time step -> Dropout -> Linear.
    """

    def __init__(self, in_features, num_classes, conv_filters=(64, 128), kernel_size=3,
                 lstm_hidden=128, lstm_layers=1, dropout=0.3):
        super().__init__()
        self.cnn = _conv_stack(in_features, conv_filters, kernel_size)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(conv_filters[-1], lstm_hidden, num_layers=lstm_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if lstm_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x):
        z = self.pool(self.cnn(x)).permute(0, 2, 1)
        z, _ = self.lstm(z)
        return self.head(self.dropout(z[:, -1, :]))


class CNNOnly(nn.Module):
    """Ablation: the CNNBiLSTM convolutional block followed by global average pooling."""

    def __init__(self, in_features, num_classes, conv_filters=(64, 128), kernel_size=3, dropout=0.3):
        super().__init__()
        self.cnn = _conv_stack(in_features, conv_filters, kernel_size)
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(conv_filters[-1], num_classes)

    def forward(self, x):
        z = self.pool(self.cnn(x)).mean(dim=-1)
        return self.head(self.dropout(z))


class BiLSTMOnly(nn.Module):
    """Ablation: a single BiLSTM layer on the raw window."""

    def __init__(self, in_features, num_classes, lstm_hidden=128, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(in_features, lstm_hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x):
        z, _ = self.lstm(x.permute(0, 2, 1))
        return self.head(self.dropout(z[:, -1, :]))


# --------------------------------------------------------------------------- #
# Plain baselines used for the binary mode B-D architecture comparison.
# Input shape: (batch, time, features).
# --------------------------------------------------------------------------- #

class PlainCNN(nn.Module):
    """Two Conv1d layers (no BatchNorm) -> MaxPool -> flatten -> Linear."""

    def __init__(self, n_features, window_size=20, num_classes=2, conv_filters=(64, 128), dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, conv_filters[0], kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(conv_filters[0], conv_filters[1], kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(conv_filters[1] * (window_size // 2), num_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


class PlainBiLSTM(nn.Module):
    """Single BiLSTM layer -> last time step -> Dropout -> Linear."""

    def __init__(self, n_features, num_classes=2, hidden=128, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :]))


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())
