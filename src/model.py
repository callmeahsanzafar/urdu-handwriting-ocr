"""CRNN model definition for Urdu line/word recognition (PyTorch, optional).

Architecture (classic CRNN + CTC, Shi et al. 2015):
  CNN feature extractor -> sequence of feature columns ->
  2-layer bidirectional LSTM -> linear layer over charset + CTC blank.

PyTorch is an OPTIONAL dependency.  Importing this module never fails
without it; constructing the model does, with install instructions.
No trained weights are shipped and no accuracy is claimed: the model
must be trained on a real Urdu handwriting dataset first (see
data/README.md).
"""
from __future__ import annotations

# Urdu character set (basic letters + common marks/digits).  Extend it
# to match whichever training dataset is used; index 0 is CTC blank.
URDU_CHARSET = (
    "اآبپتٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنوہھےیئ"
    "ءؤإأ"
    "۰۱۲۳۴۵۶۷۸۹"
    " ۔،؟"
)
BLANK_INDEX = 0


def charset_size(charset: str = URDU_CHARSET) -> int:
    return len(charset) + 1  # + CTC blank


def greedy_ctc_decode(indices: list[int], charset: str = URDU_CHARSET) -> str:
    """Collapse repeats and remove blanks. Pure Python, always available."""
    out, prev = [], BLANK_INDEX
    for idx in indices:
        if idx != prev and idx != BLANK_INDEX and 1 <= idx <= len(charset):
            out.append(charset[idx - 1])
        prev = idx
    return "".join(out)


def encode_text(text: str, charset: str = URDU_CHARSET) -> list[int]:
    """Map a label string to class indices (unknown chars are skipped)."""
    table = {ch: i + 1 for i, ch in enumerate(charset)}
    return [table[ch] for ch in text if ch in table]


try:
    import torch
    from torch import nn

    TORCH_AVAILABLE = True

    class CRNN(nn.Module):
        """CNN + BiLSTM + CTC head. Input: (B, 1, 64, W) grayscale in [0,1]."""

        def __init__(self, num_classes: int, hidden_size: int = 256):
            super().__init__()
            def block(cin: int, cout: int, pool: tuple[int, int]) -> nn.Sequential:
                return nn.Sequential(
                    nn.Conv2d(cin, cout, kernel_size=3, padding=1),
                    nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                    nn.MaxPool2d(pool),
                )

            self.cnn = nn.Sequential(
                block(1, 64, (2, 2)),     # H/2,  W/2
                block(64, 128, (2, 2)),   # H/4,  W/4
                block(128, 256, (2, 1)),  # H/8,  W/4
                block(256, 256, (2, 1)),  # H/16, W/4
                nn.Conv2d(256, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512), nn.ReLU(inplace=True),
                nn.MaxPool2d((2, 1)),     # H/32 -> 2 for H=64
                nn.Conv2d(512, 512, kernel_size=2, padding=0),
                nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            )
            # For input height 64 the CNN output height is 1, so each
            # column is a 512-d feature vector forming the sequence.
            self.rnn = nn.LSTM(512, hidden_size, num_layers=2,
                               bidirectional=True, batch_first=True,
                               dropout=0.2)
            self.fc = nn.Linear(hidden_size * 2, num_classes)

        def forward(self, x):  # x: (B, 1, 64, W)
            feats = self.cnn(x)               # (B, 512, 1, W')
            feats = feats.squeeze(2)          # (B, 512, W')
            feats = feats.permute(0, 2, 1)    # (B, W', 512) sequence
            seq, _ = self.rnn(feats)          # (B, W', 2*hidden)
            logits = self.fc(seq)             # (B, W', num_classes)
            return logits.permute(1, 0, 2)    # CTC wants (T, B, C)

    def build_model(charset: str = URDU_CHARSET, hidden_size: int = 256) -> "CRNN":
        return CRNN(num_classes=charset_size(charset), hidden_size=hidden_size)

except ImportError:  # PyTorch not installed: keep module importable.
    TORCH_AVAILABLE = False
    torch = None  # type: ignore[assignment]

    class CRNN:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch is not installed, so the CRNN cannot be built. "
                "Install it with: pip install torch  (CPU build is enough "
                "for training small models; a GPU is recommended for a "
                "full dataset). The preprocessing demo runs without it."
            )

    def build_model(*args, **kwargs):  # type: ignore[no-redef]
        return CRNN()
