"""Audio preprocessing for LightSER inference.

INFERENCE ASSUMPTION -- training preprocessing configuration was not
preserved in the checkpoint. The checkpoint (models/lightcnn_model.pt)
stores model weights and training args (epochs, batch size, 6-second crop
length, etc.) but no mel-spectrogram extraction parameters, since those
are not learned parameters and are never serialized by torch.save.

The values below (16 kHz, 64 mel bins, 25 ms window / 10 ms hop, standard
log-mel) are a documented best-guess based on:
  - GRU input_size=1024 = 256 channels x 4 frequency bins after 4x 2x2
    max-pooling, which implies n_mels=64 (4 * 16 = 64).
  - 16 kHz / mono is the sampling rate stated for the pipeline's upstream
    foundation models in the Capstone slides.
  - 25 ms/10 ms is the standard log-mel convention for speech.

None of this was recovered from the checkpoint itself. If the original
training script is ever located, replace the constants and the
`extract_log_mel` implementation below -- nothing outside this module
should need to change.
"""

from pathlib import Path

import torch
import torchaudio

SAMPLE_RATE = 16_000
N_MELS = 64
N_FFT = 400  # 25 ms at 16 kHz
HOP_LENGTH = 160  # 10 ms at 16 kHz
WIN_LENGTH = 400
MAX_SECONDS = 6.0  # matches the checkpoint's training-time `max_sec` arg
MAX_SAMPLES = int(MAX_SECONDS * SAMPLE_RATE)

_mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    win_length=WIN_LENGTH,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
)
_amplitude_to_db = torchaudio.transforms.AmplitudeToDB(stype="power")


def load_audio(audio_path: Path | str) -> torch.Tensor:
    """Load an audio file and return a mono waveform at SAMPLE_RATE Hz, shape (num_samples,)."""
    waveform, sr = torchaudio.load(str(audio_path))  # (channels, num_samples)

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)  # downmix to mono

    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

    return waveform.squeeze(0)  # (num_samples,)


def fix_length(waveform: torch.Tensor) -> torch.Tensor:
    """Deterministically pad (with zeros, at the end) or truncate (from the start) to MAX_SAMPLES."""
    n = waveform.shape[0]
    if n < MAX_SAMPLES:
        return torch.nn.functional.pad(waveform, (0, MAX_SAMPLES - n))
    if n > MAX_SAMPLES:
        return waveform[:MAX_SAMPLES]
    return waveform


def extract_log_mel(waveform: torch.Tensor) -> torch.Tensor:
    """waveform: (num_samples,) -> log-mel spectrogram (n_mels, num_frames)."""
    mel = _mel_transform(waveform)  # (n_mels, num_frames), power scale
    return _amplitude_to_db(mel)


def preprocess(audio_path: Path | str) -> torch.Tensor:
    """Full deterministic preprocessing pipeline: audio file -> model input tensor.

    Returns a tensor of shape (1, 1, N_MELS, num_frames), matching LightCNN.forward's
    expected (B, 1, n_mels, T) input. No random augmentation (SpecAugment, random
    crop, random gain) is applied -- those are training-only.
    """
    waveform = load_audio(audio_path)
    waveform = fix_length(waveform)
    log_mel = extract_log_mel(waveform)  # (n_mels, T)
    return log_mel.unsqueeze(0).unsqueeze(0)  # (1, 1, n_mels, T)
