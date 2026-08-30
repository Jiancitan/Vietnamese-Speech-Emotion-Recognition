"""Minimal verification tests for the LightSER inference pipeline.

Run directly with: python tests/test_lightser.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lightser.model import EXPECTED_LABELS, EXPECTED_PARAM_COUNT, load_lightser
from lightser.preprocess import MAX_SAMPLES, N_MELS, SAMPLE_RATE, preprocess
from lightser.inference import LightSERPredictor

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_checkpoint_and_model():
    print("[1/3] Loading checkpoint and constructing model...")
    model, labels = load_lightser()

    # EXPECTED_PARAM_COUNT counts all state_dict tensor elements, including
    # BatchNorm running buffers, matching how the checkpoint audit computed it.
    trainable_count = sum(p.numel() for p in model.parameters())
    full_state_dict_count = sum(p.numel() for p in model.state_dict().values())
    assert full_state_dict_count == EXPECTED_PARAM_COUNT, full_state_dict_count
    print(f"    trainable parameters = {trainable_count:,}")
    print(f"    full state_dict tensor count = {full_state_dict_count:,} (expected {EXPECTED_PARAM_COUNT:,})  OK")

    assert labels == EXPECTED_LABELS, labels
    print(f"    labels = {labels}  OK")

    print("    strict state_dict load already enforced inside load_lightser()  OK")
    return model, labels


def test_synthetic_forward_pass(model):
    print("[2/3] Running forward pass on a synthetic waveform...")

    import torchaudio

    synthetic_audio_path = REPO_ROOT / "tests" / "_synthetic_test_tone.wav"
    if not synthetic_audio_path.exists():
        t = torch.linspace(0, 3.0, int(3.0 * SAMPLE_RATE))
        tone = 0.1 * torch.sin(2 * torch.pi * 220.0 * t)
        noise = 0.01 * torch.randn_like(tone)
        waveform = (tone + noise).unsqueeze(0)
        torchaudio.save(str(synthetic_audio_path), waveform, SAMPLE_RATE)

    x = preprocess(synthetic_audio_path)
    expected_frames = MAX_SAMPLES // 160 + 1  # HOP_LENGTH=160
    assert x.shape == (1, 1, N_MELS, expected_frames), x.shape
    print(f"    preprocessed tensor shape = {tuple(x.shape)}  OK")

    with torch.inference_mode():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)

    assert logits.shape == (1, 5), logits.shape
    print(f"    output logits shape = {tuple(logits.shape)}  OK")

    total = probs.sum().item()
    assert abs(total - 1.0) < 1e-4, total
    print(f"    probabilities sum = {total:.6f} (~1.0)  OK")

    synthetic_audio_path.unlink(missing_ok=True)
    return probs


def test_real_audio_if_available():
    print("[3/3] Looking for real audio files to test against...")
    candidate_dirs = [REPO_ROOT, REPO_ROOT / "data", REPO_ROOT / "samples", REPO_ROOT / "tests"]
    audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

    found = []
    for d in candidate_dirs:
        if d.exists():
            for f in d.rglob("*"):
                if f.suffix.lower() in audio_exts and "_synthetic_test_tone" not in f.name:
                    found.append(f)

    if not found:
        print("    no real audio files found in repo -- skipping real-audio test (this is expected).")
        return None

    predictor = LightSERPredictor()
    audio_path = found[0]
    result = predictor.predict(audio_path)
    print(f"    ran inference on real file: {audio_path}")
    print(f"    result: {result}")
    return result


if __name__ == "__main__":
    model, labels = test_checkpoint_and_model()
    probs = test_synthetic_forward_pass(model)
    real_result = test_real_audio_if_available()

    print("\nAll checks passed.")
    print(f"Synthetic-tone prediction (not meaningful, just a smoke test): "
          f"{labels[int(torch.argmax(probs))]} ({probs.max().item():.3f})")
