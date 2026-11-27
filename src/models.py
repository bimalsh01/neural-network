"""The three architectures compared in this project.

All models take a batch of shape (B, 9, 128) -- 9 inertial channels by 128 time
steps -- and return (B, 6) class logits. Each model also exposes ``embed()``,
which returns the penultimate feature vector used for t-SNE visualisation.

1. CNN1D    - stacked 1-D convolution blocks learn local motion patterns
              (e.g. the shape of one step); global average pooling summarises
              them over the whole window.
2. LSTMNet  - a stacked LSTM reads the window one time step at a time and keeps
              a memory of the temporal order of the motion.
3. CNNLSTM  - hybrid: convolution blocks first extract local features and
              shorten the sequence (128 -> 32 steps); an LSTM then models how
              these features evolve; attention pooling weights the most
              informative time steps.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import N_CHANNELS, N_CLASSES


class ConvBlock(nn.Module):
    """Conv -> BN -> ReLU -> Conv -> BN -> ReLU, then MaxPool(2) and Dropout.

    * Two stacked convolutions widen the receptive field before downsampling.
    * Batch normalisation stabilises and speeds up training.
    * Max pooling halves the time axis (128 -> 64 -> ...), keeping the strongest
      response in each pair of steps.
    * Dropout regularises the block.
    """

    def __init__(self, c_in: int, c_out: int, kernel: int, dropout: float):
        super().__init__()
        pad = kernel // 2  # 'same' padding for odd kernels
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, padding=pad, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv1d(c_out, c_out, kernel, padding=pad, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
        )
        self.down = nn.Sequential(nn.MaxPool1d(2), nn.Dropout(dropout))

    def forward(self, x):
        return self.down(self.body(x))


def _conv_stack(channels, kernels, dropout, c_in=N_CHANNELS):
    blocks, prev = [], c_in
    for c, k in zip(channels, kernels):
        blocks.append(ConvBlock(prev, c, k, dropout))
        prev = c
    return nn.Sequential(*blocks), prev


class CNN1D(nn.Module):
    """Pure convolutional classifier."""

    def __init__(self, channels=(64, 128, 128), kernels=(7, 5, 3), dropout=0.3,
                 in_channels=N_CHANNELS, n_classes=N_CLASSES):
        super().__init__()
        self.features, c_last = _conv_stack(channels, kernels, dropout, in_channels)
        self.pool = nn.AdaptiveAvgPool1d(1)        # global average pooling over time
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_last, n_classes))

    @property
    def cam_layer(self):
        """Last convolutional feature map, used for Grad-CAM."""
        return self.features[-1].body

    def embed(self, x):
        return self.pool(self.features(x)).squeeze(-1)

    def forward(self, x):
        return self.head(self.embed(x))


class LSTMNet(nn.Module):
    """Stacked (optionally bidirectional) LSTM classifier on the raw sequence."""

    def __init__(self, hidden=128, layers=2, bidirectional=False, dropout=0.3,
                 in_channels=N_CHANNELS, n_classes=N_CLASSES):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0,
                            bidirectional=bidirectional)
        out = hidden * (2 if bidirectional else 1)
        self.bidirectional = bidirectional
        self.norm = nn.LayerNorm(out)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out, n_classes))

    def embed(self, x):
        seq = x.transpose(1, 2)                    # (B, T, C): LSTM expects time first
        _, (h, _) = self.lstm(seq)                 # h: (layers*dirs, B, hidden)
        # Final hidden state of the top layer summarises the whole window.
        feat = torch.cat([h[-2], h[-1]], dim=1) if self.bidirectional else h[-1]
        return self.norm(feat)

    def forward(self, x):
        return self.head(self.embed(x))


class AttentionPool(nn.Module):
    """Additive attention over time: a learned weight for every time step."""

    def __init__(self, dim: int, att_dim: int = 64):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, att_dim), nn.Tanh(),
                                   nn.Linear(att_dim, 1))

    def forward(self, seq):                        # seq: (B, T, D)
        weights = torch.softmax(self.score(seq).squeeze(-1), dim=1)   # (B, T)
        pooled = (weights.unsqueeze(-1) * seq).sum(dim=1)            # (B, D)
        return pooled, weights


class CNNLSTM(nn.Module):
    """Hybrid: convolutional feature extractor -> LSTM -> attention pooling."""

    def __init__(self, channels=(64, 128), kernels=(5, 5), hidden=128, layers=1,
                 bidirectional=False, dropout=0.3, pooling="attention",
                 in_channels=N_CHANNELS, n_classes=N_CLASSES):
        super().__init__()
        assert pooling in ("attention", "last"), "pooling must be 'attention' or 'last'"
        self.features, c_last = _conv_stack(channels, kernels, dropout, in_channels)
        self.lstm = nn.LSTM(c_last, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0,
                            bidirectional=bidirectional)
        out = hidden * (2 if bidirectional else 1)
        self.bidirectional = bidirectional
        self.pooling = pooling
        self.attention = AttentionPool(out) if pooling == "attention" else None
        self.norm = nn.LayerNorm(out)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out, n_classes))

    @property
    def cam_layer(self):
        return self.features[-1].body

    def embed(self, x, return_attention: bool = False):
        f = self.features(x).transpose(1, 2)       # (B, T', C'): T' = 128 / 2^blocks
        seq, (h, _) = self.lstm(f)                 # seq: (B, T', D)
        weights = None
        if self.attention is not None:
            feat, weights = self.attention(seq)
        else:
            feat = torch.cat([h[-2], h[-1]], dim=1) if self.bidirectional else h[-1]
        feat = self.norm(feat)
        return (feat, weights) if return_attention else feat

    def forward(self, x):
        return self.head(self.embed(x))


class FusionCNN(nn.Module):
    """1D-CNN whose learned features are fused with window-level orientation features.

    The input carries the 9 raw channels followed by ``n_aux`` constant channels
    holding the summary features; the network reads the latter at time step 0,
    passes them through a small dense layer and concatenates them with the CNN
    embedding before the classifier (late fusion).
    """

    def __init__(self, n_raw=N_CHANNELS, n_aux=5, aux_dim=16, n_classes=N_CLASSES, **cnn_params):
        super().__init__()
        self.n_raw = n_raw
        self.cnn = CNN1D(in_channels=n_raw, n_classes=n_classes, **cnn_params)
        c_last = self.cnn.head[-1].in_features
        self.aux = nn.Sequential(nn.Linear(n_aux, aux_dim), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(cnn_params.get("dropout", 0.3)),
                                  nn.Linear(c_last + aux_dim, n_classes))

    @property
    def cam_layer(self):
        return self.cnn.cam_layer

    def embed(self, x):
        return torch.cat([self.cnn.embed(x[:, :self.n_raw]), self.aux(x[:, self.n_raw:, 0])], dim=1)

    def forward(self, x):
        return self.head(self.embed(x))


def build_model(name: str, **params) -> nn.Module:
    """Factory used by every script: ``build_model('cnn', **params)``."""
    params = {k: tuple(v) if isinstance(v, list) else v for k, v in params.items()}
    if name == "cnn":
        return CNN1D(**params)
    if name == "lstm":
        return LSTMNet(**params)
    if name == "cnn_lstm":
        return CNNLSTM(**params)
    if name == "cnn_fusion":
        return FusionCNN(**params)
    raise ValueError(f"Unknown model '{name}'")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def layer_summary(model: nn.Module, input_shape=(1, N_CHANNELS, 128)) -> str:
    """Layer-by-layer output shapes and parameter counts (for the report)."""
    rows, hooks = [], []

    def hook(module, _inp, out, name):
        if isinstance(out, tuple):
            out = out[0]
        n_par = sum(p.numel() for p in module.parameters(recurse=False))
        rows.append((name, module.__class__.__name__, tuple(out.shape), n_par))

    for name, module in model.named_modules():
        if name and not list(module.children()):           # leaf modules (incl. LSTM)
            hooks.append(module.register_forward_hook(
                lambda m, i, o, n=name: hook(m, i, o, n)))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(*input_shape))
    for h in hooks:
        h.remove()
    width = max(len(r[0]) for r in rows) + 2
    lines = [f"{'layer':{width}s}{'type':16s}{'output shape':20s}params"]
    lines += [f"{n:{width}s}{t:16s}{str(s):20s}{p:,}" for n, t, s, p in rows]
    lines.append(f"Total trainable parameters: {count_parameters(model):,}")
    return "\n".join(lines)
