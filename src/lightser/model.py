"""LightCNN / LightSER architecture, reconstructed from models/lightcnn_model.pt.

Reconstruction was verified against the checkpoint by a strict (non-fuzzy)
state_dict load: zero missing keys, zero unexpected keys, exact shape match
across all 72 tensors. See docs/INFERENCE_NOTES.md for the audit trail.
"""

from pathlib import Path

import torch
import torch.nn as nn

EXPECTED_PARAM_COUNT = 2_080_110  # total state_dict tensor elements (weights + BN buffers)
EXPECTED_LABELS = ["angry", "happy", "sad", "fear", "neutral"]

DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parents[2] / "models" / "lightcnn_model.pt"


class LightCNN(nn.Module):
    """4x ConvBlock(32->64->128->256) -> BiGRU(128) -> attention pooling -> Linear(256, n_classes)."""

    def __init__(self, n_classes: int = 5):
        super().__init__()

        def conv_block(c_in: int, c_out: int) -> list[nn.Module]:
            return [
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            ]

        layers: list[nn.Module] = []
        for c_in, c_out in [(1, 32), (32, 64), (64, 128), (128, 256)]:
            layers += conv_block(c_in, c_out)
            layers += [nn.MaxPool2d(2), nn.Dropout(0.1)]
        self.cnn = nn.Sequential(*layers)

        self.gru = nn.GRU(
            input_size=1024,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.attn = nn.Sequential(
            nn.Linear(256, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, n_mels, T) log-mel spectrogram -> (B, n_classes) logits."""
        z = self.cnn(x)  # (B, 256, n_mels/16, T/16)
        b, c, f, t = z.shape
        z = z.permute(0, 3, 1, 2).reshape(b, t, c * f)  # (B, T', 1024)
        seq, _ = self.gru(z)  # (B, T', 256)
        weights = torch.softmax(self.attn(seq), dim=1)  # (B, T', 1)
        pooled = (seq * weights).sum(dim=1)  # (B, 256)
        return self.head(pooled)


def load_lightser(checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH) -> tuple[LightCNN, list[str]]:
    """Load the LightSER checkpoint, verify it strictly, and return (model, labels).

    Raises AssertionError if the checkpoint no longer matches the verified
    architecture, label set, or parameter count -- this is a safety check,
    not a fallback path.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    labels = checkpoint["emotions"]
    assert labels == EXPECTED_LABELS, f"Unexpected label order: {labels}"

    model = LightCNN(n_classes=len(labels))

    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=True)
    assert not missing and not unexpected, (
        f"strict state_dict load failed: missing={missing} unexpected={unexpected}"
    )

    # NOTE: EXPECTED_PARAM_COUNT (2,080,110, matching the slides' "2.08M params")
    # counts every tensor in state_dict, including BatchNorm running buffers --
    # not just trainable weights. model.parameters() alone (trainable only)
    # comes out ~1,928 lower (the running_mean/running_var/num_batches_tracked
    # buffers), so we check against the full state_dict tensor count instead.
    checkpoint_tensor_count = sum(v.numel() for v in checkpoint["state_dict"].values())
    assert checkpoint_tensor_count == EXPECTED_PARAM_COUNT, (
        f"Checkpoint tensor count mismatch: got {checkpoint_tensor_count}, expected {EXPECTED_PARAM_COUNT}"
    )

    model.eval()
    return model, labels
