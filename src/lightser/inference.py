"""Simple inference interface for LightSER."""

from pathlib import Path
from typing import TypedDict

import torch

from .model import DEFAULT_CHECKPOINT_PATH, load_lightser
from .preprocess import preprocess


class PredictionResult(TypedDict):
    emotion: str
    confidence: float
    probabilities: dict[str, float]


class LightSERPredictor:
    """Loads the LightSER model once and reuses it across predictions."""

    def __init__(self, checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH):
        self.model, self.labels = load_lightser(checkpoint_path)

    def predict(self, audio_path: Path | str) -> PredictionResult:
        x = preprocess(audio_path)

        with torch.inference_mode():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1).squeeze(0)  # (n_classes,)

        probabilities = {label: probs[i].item() for i, label in enumerate(self.labels)}
        top_idx = int(torch.argmax(probs))

        return {
            "emotion": self.labels[top_idx],
            "confidence": probs[top_idx].item(),
            "probabilities": probabilities,
        }


_default_predictor: LightSERPredictor | None = None


def predict(audio_path: Path | str) -> PredictionResult:
    """Convenience function using a lazily-initialized default predictor."""
    global _default_predictor
    if _default_predictor is None:
        _default_predictor = LightSERPredictor()
    return _default_predictor.predict(audio_path)
