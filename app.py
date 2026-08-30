"""LightSER — Vietnamese Speech Emotion Recognition demo.

Run with: streamlit run app.py
"""

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lightser.inference import LightSERPredictor  # noqa: E402
from lightser.preprocess import MAX_SECONDS, N_MELS, SAMPLE_RATE  # noqa: E402

EMOJI = {"angry": "😠", "happy": "😄", "sad": "😢", "fear": "😨", "neutral": "😐"}
LABEL_ORDER = ["angry", "happy", "sad", "fear", "neutral"]
MIN_DURATION_SECONDS = 0.3

st.set_page_config(page_title="LightSER", page_icon="🎙️", layout="centered")


@st.cache_resource(show_spinner="Loading LightSER model...")
def get_predictor() -> LightSERPredictor | None:
    try:
        return LightSERPredictor()
    except Exception as e:
        st.session_state["model_load_error"] = str(e)
        return None


def render_probability_chart(probabilities: dict[str, float], predicted: str) -> None:
    labels = [lbl.capitalize() for lbl in LABEL_ORDER]
    values = [probabilities[lbl] for lbl in LABEL_ORDER]
    colors = ["#4C6EF5" if lbl != predicted else "#F03E3E" for lbl in LABEL_ORDER]

    fig, ax = plt.subplots(figsize=(6, 2.8))
    y_pos = range(len(labels))
    ax.barh(y_pos, values, color=colors)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    for i, v in enumerate(values):
        ax.text(min(v + 0.02, 0.9), i, f"{v:.2f}", va="center", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.title("LightSER — Vietnamese Speech Emotion Recognition")
    st.caption("Lightweight speech emotion recognition using a 2.08M-parameter CNN-BiGRU model.")

    predictor = get_predictor()
    if predictor is None:
        st.error(
            "Model failed to load. The LightSER checkpoint could not be read — "
            "check that `models/lightcnn_model.pt` exists and is not corrupted."
        )
        with st.expander("Technical details"):
            st.code(st.session_state.get("model_load_error", "unknown error"))
        st.stop()

    st.divider()
    st.subheader("Audio Input")
    uploaded_file = st.file_uploader(
        "Upload an audio file (WAV recommended; FLAC/OGG also supported)",
        type=["wav", "flac", "ogg", "mp3", "m4a"],
    )

    if uploaded_file is None:
        st.info("Upload an audio clip above to run emotion prediction.")
        st.stop()

    st.audio(uploaded_file)

    suffix = Path(uploaded_file.name).suffix or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = Path(tmp.name)

        try:
            import torchaudio

            info = torchaudio.info(str(tmp_path))
            duration = info.num_frames / info.sample_rate
        except Exception:
            duration = None

        if duration is not None and duration < MIN_DURATION_SECONDS:
            st.warning(
                f"This clip is very short ({duration:.2f}s). The model was trained on "
                f"clips up to {MAX_SECONDS:.0f}s; very short audio is zero-padded and may "
                "produce a less reliable prediction."
            )

        with st.spinner("Running inference..."):
            try:
                result = predictor.predict(tmp_path)
            except Exception as e:
                st.error(
                    "Could not process this audio file. It may be corrupted, empty, or in "
                    "an unsupported format. Please try a different file (WAV works best)."
                )
                with st.expander("Technical details"):
                    st.code(str(e))
                st.stop()

    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    st.divider()
    st.subheader("Prediction")

    emotion = result["emotion"]
    confidence = result["confidence"]
    emoji = EMOJI.get(emotion, "")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.metric("Predicted Emotion", f"{emoji} {emotion.capitalize()}")
    with col2:
        st.metric("Confidence", f"{confidence:.1%}")

    st.write("**Probability distribution across all 5 classes:**")
    render_probability_chart(result["probabilities"], emotion)

    st.divider()
    with st.expander("About this model"):
        st.markdown(
            f"""
- **Model:** LightSER / LightCNN (CNN + BiGRU + attention pooling)
- **Parameters:** 2.08M
- **Input:** log-mel spectrogram ({N_MELS} mel bins, {SAMPLE_RATE/1000:.0f} kHz, up to {MAX_SECONDS:.0f}s)
- **Classes:** 5 — angry, happy, sad, fear, neutral
- **Checkpoint:** trained LightCNN classifier from the FPT University Capstone project
- **Design goal:** CPU-friendly, lightweight architecture suitable for on-device inference

This is a research/portfolio demo, not a production-ready emotion recognition system.
            """
        )

    st.caption(
        "Note: preprocessing configuration is reconstructed from the available checkpoint "
        "and project documentation. Some log-mel parameters remain documented assumptions "
        "because the original training preprocessing script was not available. "
        "See docs/INFERENCE_NOTES.md for details."
    )


if __name__ == "__main__":
    main()
