# LightSER Inference — Implementation Notes

Covers `src/lightser/` — the inference-only wrapper around `models/lightcnn_model.pt`.
This is a packaging layer over an already-trained checkpoint. No retraining, no
new labels, no dataset work happens here.

## Verified architecture

`LightCNN` (`src/lightser/model.py`), reconstructed from the checkpoint's
`state_dict` and confirmed with a **strict** `load_state_dict` call (zero
missing keys, zero unexpected keys, exact shape match across all 72 tensors):

```
Input (B, 1, n_mels, T)
  -> 4x [Conv2d(k=3) -> BatchNorm2d -> ReLU] x2 -> MaxPool2d(2) -> Dropout(0.1)
       channels: 1->32->32, 32->64->64, 64->128->128, 128->256->256
  -> reshape (B, T', 256 * n_mels/16) = (B, T', 1024)
  -> BiGRU(input=1024, hidden=128)                -> (B, T', 256)
  -> attention pooling: Linear(256,64)->Tanh->Linear(64,1)->softmax over T'
  -> weighted sum over T'                          -> (B, 256)
  -> LayerNorm(256) -> ReLU -> Linear(256, 5)      -> (B, 5) logits
```

- **Parameters:** checkpoint's `state_dict` totals 2,080,110 tensor elements
  (matches the Capstone slides' "2.08M"). Note this figure includes BatchNorm
  running buffers (`running_mean`, `running_var`, `num_batches_tracked`);
  `model.parameters()` (trainable weights only) is 2,078,182 — 1,928 lower,
  exactly the buffer count across the 8 BatchNorm2d layers. Both are reported
  by the test script; the checkpoint-wide figure is what's checked against
  the audited value.
- **`head.0`** is `LayerNorm`, not `BatchNorm` (no running stats in the
  checkpoint) — this pattern is consistent across all three Capstone
  checkpoints (LightCNN, SpeechFormer++, WavLM-Large), suggesting a shared
  head template.

## Verified label mapping

`checkpoint["emotions"] == ["angry", "happy", "sad", "fear", "neutral"]`,
read directly from the checkpoint, not assumed. This is also the output
index order (`labels[argmax(probs)]`), and matches `cm_labels` in
`references/lightcnn_report.json`.

## Checkpoint loading

`src/lightser/model.py::load_lightser()`:
1. `torch.load(path, map_location="cpu", weights_only=True)` — safe load,
   no arbitrary code execution.
2. Reads `checkpoint["emotions"]` and asserts it equals the expected list.
3. Constructs `LightCNN` and calls `load_state_dict(strict=True)` — raises
   immediately on any shape/key mismatch.
4. Asserts the full state_dict tensor count equals 2,080,110.
5. Returns `(model.eval(), labels)`.

These are safety checks against silent drift (e.g. someone swapping in a
different checkpoint file with the same name), not defensive programming
against inputs that can't occur.

## Preprocessing assumptions

**`INFERENCE ASSUMPTION` — the checkpoint stores model weights and training
`args` (epochs, batch size, `max_sec: 6.0`, learning rate, etc.) but *not*
mel-spectrogram extraction parameters, because those aren't learned weights
and `torch.save` never captured them.** The following values are a
documented best guess, isolated entirely in `src/lightser/preprocess.py` so
they can be swapped without touching `model.py` or `inference.py` if the
original training script is ever found:

| Parameter | Value | Basis |
|---|---|---|
| Sample rate | 16,000 Hz | Stated for the pipeline's upstream foundation models in the Capstone slides; not confirmed specifically for this classifier's feature extractor. |
| Channels | mono | Same as above. |
| n_mels | 64 | **Derived, not guessed:** GRU `input_size=1024` = 256 channels x F frequency bins after 4x `MaxPool2d(2)` (16x reduction) => F=4 => n_mels = 4 x 16 = 64. |
| n_fft / win_length | 400 (25 ms) | Standard log-mel convention for 16 kHz speech. Unverifiable from the checkpoint (pooling/window layers carry no weights). |
| hop_length | 160 (10 ms) | Same as above. |
| Max duration | 6.0 s | Matches `checkpoint["args"]["max_sec"] == 6.0`, which **is** confirmed from the checkpoint. |
| Log compression | `AmplitudeToDB` (power) | Standard log-mel; not verifiable from weights. |

**Not resolved by this implementation** (flagged for the record, not silently
assumed away):
- Whether the real training pipeline pooled the time axis symmetrically with
  frequency (as implemented here) or only pooled frequency to preserve time
  resolution for the GRU. Both are architecturally compatible with the
  checkpoint's tensor shapes, since pooling layers have no learned
  parameters — this cannot be distinguished by inspecting the checkpoint.
- Whether the CNN output was flattened channel-major (`C*F`, as implemented
  here) or frequency-major before feeding the GRU.
- The 6-second training crop vs. the slides' separately-quoted 3-second
  latency benchmark vs. its 2-second streaming-window design are three
  different window lengths that the Capstone slides never reconcile. This
  implementation uses 6 seconds (max training duration) as the default
  fixed-length input.

If real audio with a known correct label ever becomes available, the fastest
way to falsify or confirm these assumptions is to run it through `predict()`
and sanity-check the result — not to keep guessing.

## Tensor shapes

- Preprocessed input: `(1, 1, 64, 601)` for a 6-second clip at 16 kHz
  (601 = 96,000 samples / 160 hop + 1 frame).
- Model output logits: `(1, 5)`.
- Softmax probabilities: `(1, 5)`, one entry per label in
  `["angry", "happy", "sad", "fear", "neutral"]`.

## Inference output format

`lightser.predict(audio_path)` / `LightSERPredictor.predict(audio_path)`:

```python
{
    "emotion": "angry",
    "confidence": 0.42,
    "probabilities": {
        "angry": 0.42,
        "happy": 0.10,
        "sad": 0.15,
        "fear": 0.18,
        "neutral": 0.15,
    },
}
```

Inference runs under `model.eval()` + `torch.inference_mode()`. No random
augmentation (SpecAugment, random crop, random gain) is applied — those are
training-only and would make inference non-deterministic.

## Known limitations

- **Preprocessing is a documented assumption, not a verified reconstruction**
  (see above). If predictions look off on real Vietnamese speech, this is
  the first thing to revisit.
- **Model accuracy is modest and uneven** (from `references/lightcnn_report.json`,
  test set, n=965): macro F1 0.584, accuracy 0.593. Per-class F1: angry 0.775,
  happy 0.747, sad 0.472, fear 0.425, neutral 0.501. The model is reliable on
  angry/happy and weak on sad/fear/neutral, which are frequently confused
  with each other in the confusion matrix. Any public-facing demo copy must
  disclose this rather than presenting the model as uniformly accurate.
- **Labels are pseudo-labels**, not ground truth verified by multiple human
  annotators (see the Capstone dataset caveats) — the reported metrics
  measure agreement with the dataset's own labeling pipeline, not
  independently verified emotional ground truth.
- No real audio file was available in this repository to run an end-to-end
  sanity check against; only a synthetic sine-wave-plus-noise smoke test was
  run, which only proves the pipeline executes without shape/type errors —
  it says nothing about prediction correctness.
