# LightSER — Vietnamese Speech Emotion Recognition

A lightweight, CPU-friendly speech emotion recognition demo built on **LightCNN**
(CNN + BiGRU + attention pooling, 2.08M parameters), one of three classifiers
trained to validate a Vietnamese speech-emotion dataset built during an FPT
University AI Engineering Capstone project. This repo packages that trained
checkpoint into a clean inference module and a local web demo.

> This is a portfolio / research demo, not a production emotion-recognition
> system. See [Limitations](#limitations) below before drawing conclusions
> from its predictions.

## Demo

*(Screenshot placeholder — add a screenshot of the running app here, e.g.
`docs/screenshot.png`, showing an uploaded clip with its predicted emotion
and probability breakdown.)*

## Features

- Upload an audio file (WAV recommended; FLAC/OGG/MP3/M4A also accepted)
- Runs the verified LightCNN model on CPU in single-digit milliseconds
- Shows predicted emotion, confidence, and full probability distribution
- Model loaded once and cached across requests (Streamlit `cache_resource`)
- Friendly error handling for missing, corrupted, or unsupported audio

## Architecture

```
Audio file
  -> mono, resampled to 16 kHz
  -> fixed-length 6s window (zero-padded or truncated)
  -> log-mel spectrogram (64 mel bins)
  -> LightCNN:
       4x [Conv2d -> BatchNorm -> ReLU] x2 -> MaxPool -> Dropout   (1->32->64->128->256 channels)
       -> BiGRU(128)
       -> attention pooling
       -> LayerNorm -> ReLU -> Linear(256, 5)
  -> softmax -> emotion + confidence + per-class probabilities
```

Full architecture verification details — including a strict `state_dict`
load against the checkpoint with zero missing/unexpected keys — are in
[`docs/INFERENCE_NOTES.md`](docs/INFERENCE_NOTES.md).

## Installation

Requires Python 3.11+.

```bash
pip install -r requirements.txt
```

## Running locally

```bash
streamlit run app.py
```

This opens the demo in your browser (default: `http://localhost:8501`).

## Running the tests

```bash
python tests/test_lightser.py
```

Verifies checkpoint loading, strict architecture matching, preprocessing
output shape, and forward-pass correctness (probabilities sum to ~1).

## Model information

| | |
|---|---|
| Model | LightSER / LightCNN |
| Parameters | 2.08M (2,080,110 state_dict tensor elements) |
| Input | Log-mel spectrogram, 64 mel bins, 16 kHz, up to 6s |
| Output | 5-class softmax: angry, happy, sad, fear, neutral |
| Training | End-to-end from scratch (no pretrained backbone) |
| Design intent | The Capstone's own deployment choice — the only one of three validation classifiers small enough for on-device inference |

## Results

Held-out test set results from the **original Capstone evaluation**
(`references/lightcnn_report.json`, n=965, recording-disjoint from training)
— **not** live demo accuracy, which will vary per audio clip:

| Metric | Value |
|---|---|
| Accuracy | 0.5927 |
| Macro F1 | 0.5841 |
| UA (unweighted accuracy) | 0.588 |

Per-class F1:

| Class | F1 |
|---|---|
| Angry | 0.775 |
| Happy | 0.747 |
| Sad | 0.472 |
| Fear | 0.425 |
| Neutral | 0.501 |

The model is reliable on angry/happy and noticeably weaker on sad/fear/neutral,
which are frequently confused with each other. This is **not** a
state-of-the-art result and is not presented as one — it is one of three
classifiers the Capstone trained to sanity-check its dataset.

## Limitations

- **Dataset labels are model-generated pseudo-labels**, produced by a
  dual-branch (text + audio) teacher pipeline with rule-based filtering —
  only a subset was manually verified. Reported metrics measure agreement
  with this pipeline's own labels, not independently verified human
  ground truth.
- **Fear is the least reliable class.** The audio branch of the original
  labeling pipeline offered fear little support, and most fear-label
  additions came from the confusable "sad" class during filtering.
- **No speaker diarization** — roughly 16% of source utterances contain
  multiple speaking turns.
- **Class balance (20% each, ~17% fear) is an artificial design choice**,
  capped during dataset construction — it does not reflect real-world
  emotion prevalence and should not be used to estimate priors.
- **No inter-annotator agreement was measured**; a single annotator
  reviewed the manually verified evaluation subset.
- **Preprocessing is a documented assumption, not a verified reconstruction.**
  The checkpoint stores weights and training args (e.g. the 6-second max
  duration) but not mel-spectrogram extraction parameters. n_mels=64 is
  derived from the model's GRU input size; sample rate, hop/window length,
  and pooling symmetry are standard-convention best guesses. Details and
  what remains unverified are documented in
  [`docs/INFERENCE_NOTES.md`](docs/INFERENCE_NOTES.md).
- This demo only wraps **LightSER**. Two other validation classifiers were
  trained alongside it (SpeechFormer++, WavLM-Large) but are intentionally
  out of scope here — SpeechFormer++'s headline score was found by the
  Capstone itself to be inflated by representation leakage with the
  labeling pipeline, and WavLM-Large's 315M-parameter transformer is not
  practical for this lightweight, CPU-only demo.

## Capstone attribution

This project packages a trained checkpoint from the FPT University AI
Engineering Capstone project *"Building a Vietnamese Speech Emotion
Recognition Dataset via Dual-Branch Pseudo-Labeling and Specialized Model
Fine-Tuning."*

- **Huynh Quoc Cuong**
- **Nguyen Bao Han**
- **Le Quang Tien**
- **Nguyen Xuan Hoang**
- **Supervisor:** Nguyen Quoc Trung
- **Institution:** FPT University

This demo repository is a NAB WeCamp 2026 portfolio rebuild: inference
packaging and productization of an already-trained model, not new research.
