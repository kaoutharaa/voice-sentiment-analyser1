"""
Speech Emotion Recognition - Streamlit App
Supports: file upload
Models: Classical MLP + fine-tuned wav2vec 2.0
Model weights loaded from HuggingFace Hub: Kaouthara/voice-emotion-detector
"""

import os, io, json, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import streamlit as st
import librosa
import noisereduce as nr
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydub import AudioSegment
from huggingface_hub import hf_hub_download
import queue
import soundfile as sf
import av
from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="VoiceCare 360 · Laboratoire modèles",
    layout="wide",
)
import ui
ui.setup("Laboratoire modèles", "Comparer les modèles d'émotion vocale sur un enregistrement")

# ──────────────────────────────────────────────
# CSS – WhatsApp/Messenger-style mic button
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.emotion-card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
    margin: 15px 0;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
    color: #1e293b;
    transition: all 0.2s ease;
}
@media (prefers-color-scheme: dark) {
    .emotion-card {
        background-color: #1e293b;
        border-color: #334155;
        color: #f8fafc;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
}
.emotion-card:hover {
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
}
.emotion-model-name {
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #64748b;
    margin-bottom: 12px;
}
.emotion-label {
    font-size: 1.8rem;
    font-weight: 700;
    margin: 10px 0;
    text-transform: capitalize;
}
.emotion-conf {
    font-size: 1rem;
    color: #64748b;
    font-weight: 500;
}
.prob-bar-container {
    margin: 16px 0;
    text-align: left;
}
.prob-bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.9rem;
    margin-bottom: 8px;
    font-weight: 500;
    color: #475569;
}
@media (prefers-color-scheme: dark) {
    .prob-bar-label { color: #cbd5e1; }
}
.prob-bar-bg {
    background: #e2e8f0;
    border-radius: 999px;
    height: 8px;
    overflow: hidden;
}
@media (prefers-color-scheme: dark) {
    .prob-bar-bg { background: #334155; }
}
.prob-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.8s ease-in-out;
}
.stTabs [data-baseweb="tab"] {
    font-size: 1rem;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

from ser_models import HF_FILES, EMOTION_COLORS, to_wav_bytes, load_models, predict_classical, predict_wav2vec

# ──────────────────────────────────────────────
# UI helpers
# ──────────────────────────────────────────────
def render_emotion_card(label: str, probs: dict, model_name: str):
    conf  = probs.get(label, 0)
    color = EMOTION_COLORS.get(label, "#3b82f6")
    
    st.markdown(f"""
    <div class="emotion-card" style="border-top: 4px solid {color};">
        <div class="emotion-model-name">{model_name}</div>
        <div class="emotion-label" style="color: {color}">{label}</div>
        <div class="emotion-conf">Confidence: {conf:.1%}</div>
    </div>""", unsafe_allow_html=True)

    sorted_probs = sorted(probs.items(), key=lambda x: -x[1])
    for emotion, p in sorted_probs:
        bar_w = int(p * 100)
        emo_color = EMOTION_COLORS.get(emotion,'#3b82f6')
        st.markdown(f"""
        <div class="prob-bar-container">
            <div class="prob-bar-label">
                <span>{emotion.capitalize()}</span><span>{p:.1%}</span>
            </div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:{bar_w}%; background-color: {emo_color};"></div>
            </div>
        </div>""", unsafe_allow_html=True)


def run_predictions(audio_bytes, models_loaded, models):
    mlp, scaler, le_mlp, w2v_model, processor, le_w2v, w2v_cfg, device = models
    results = {}
    if "MLP" in models_loaded:
        with st.spinner("Running Classical MLP…"):
            results["MLP"] = predict_classical(audio_bytes, mlp, scaler, le_mlp)
    if "wav2vec" in models_loaded:
        with st.spinner("Running wav2vec 2.0…"):
            results["wav2vec 2.0"] = predict_wav2vec(
                audio_bytes, w2v_model, processor, le_w2v, w2v_cfg, device
            )
    return results



# ──────────────────────────────────────────────
# Sidebar – HuggingFace repo config & model selection
# ──────────────────────────────────────────────
with st.sidebar:
    st.title("Speech Emotion Recognition")
    st.markdown("**System Configuration**")
    st.divider()

    st.subheader("HuggingFace Repository")
    repo_id = st.text_input(
        "Repo ID",
        value="Kaouthara/voice-emotion-detector",
        help="HuggingFace repo that contains your model artefacts.",
    )
    cache_dir = st.text_input(
        "Local cache directory (optional)",
        value="",
        help="Leave blank to use the default HF cache (~/.cache/huggingface).",
    )

    with st.expander("Expected repo file structure", expanded=False):
        st.code("\n".join(HF_FILES.values()), language="text")

    st.divider()
    st.subheader("Active Models")
    use_mlp = st.checkbox("Classical MLP", value=True)
    use_w2v = st.checkbox("wav2vec 2.0",   value=True)
    models_loaded = (["MLP"] if use_mlp else []) + (["wav2vec"] if use_w2v else [])

    load_btn = st.button("Load / Reload Models", use_container_width=True)

# ──────────────────────────────────────────────
# Load models
# ──────────────────────────────────────────────
models = None
if load_btn or "models" not in st.session_state:
    if not repo_id.strip():
        st.sidebar.error("Please enter a HuggingFace repo ID.")
        st.stop()
    try:
        models = load_models(repo_id.strip(), cache_dir.strip() or None)
        st.sidebar.success("Models loaded successfully.")
        st.session_state["models"] = models
    except Exception as e:
        st.sidebar.error(f"Load error: {e}")
        st.stop()
else:
    models = st.session_state.get("models")
    if models is None:
        st.info("Click 'Load / Reload Models' in the sidebar to get started.")
        st.stop()

# ──────────────────────────────────────────────
# Main UI – three tabs
# ──────────────────────────────────────────────
st.title("Speech Emotion Recognition Dashboard")
st.markdown(
    "### Audio Sentiment Analysis\n"
    "Powered by a **Classical MLP** and a **Fine-tuned wav2vec 2.0** model."
)
st.divider()

tab1, tab2, tab3 = st.tabs(["Upload Audio", "Record Audio", "Real-time Stream"])

with tab1:
    st.markdown("#### Upload an Audio File")
    st.markdown("Only `.wav` format is accepted (ffmpeg is required for other formats).")
    
    uploaded = st.file_uploader(
        "Choose an audio file",
        type=["wav"],
        key="uploader"
    )

    if uploaded:
        with st.spinner("Processing audio..."):
            try:
                wav_bytes = to_wav_bytes(uploaded)
                st.success(f"Successfully loaded {uploaded.name} ({len(wav_bytes)//1024} KB)")
                st.audio(wav_bytes, format="audio/wav")
            except Exception as e:
                st.error(f"Conversion failed: {e}")
                st.stop()

        if st.button("Analyse Audio", use_container_width=True, key="analyse_up"):
            results = run_predictions(wav_bytes, models_loaded, models)
            if results:
                st.markdown("### Analysis Results")
                cols = st.columns(len(results))
                for col, (name, (label, probs)) in zip(cols, results.items()):
                    with col:
                        render_emotion_card(label, probs, name)
    else:
        st.info("Upload a file above to analyse its emotional content.")

with tab2:
    st.markdown("#### Record Audio directly from your browser")
    
    recorded_audio = st.audio_input("Click to start recording")
    
    if recorded_audio:
        with st.spinner("Processing recording..."):
            try:
                rec_wav_bytes = to_wav_bytes(recorded_audio)
                st.success(f"Successfully processed recording ({len(rec_wav_bytes)//1024} KB)")
            except Exception as e:
                st.error(f"Processing failed: {e}")
                st.stop()

        if st.button("Analyse Recording", use_container_width=True, key="analyse_rec"):
            results = run_predictions(rec_wav_bytes, models_loaded, models)
            if results:
                st.markdown("### Analysis Results")
                cols = st.columns(len(results))
                for col, (name, (label, probs)) in zip(cols, results.items()):
                    with col:
                        render_emotion_card(label, probs, name)

with tab3:
    st.markdown("#### Real-time Stream Analysis")
    
    class EmotionAudioProcessor(AudioProcessorBase):
        def __init__(self):
            self.audio_queue = queue.Queue()
            self.audio_buffer = []
            self.sample_rate = None

        def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
            audio = frame.to_ndarray()
            # Handle both float32 and int16 WebRTC streams dynamically
            if np.issubdtype(audio.dtype, np.integer):
                audio = audio.astype(np.float32) / 32768.0
            else:
                audio = audio.astype(np.float32)

            self.sample_rate = frame.sample_rate
            self.audio_buffer.extend(audio[0])

            # Process every 3 seconds of audio
            if self.sample_rate and len(self.audio_buffer) >= 3 * self.sample_rate:
                chunk = np.array(self.audio_buffer, dtype=np.float32)
                self.audio_buffer = [] 
                
                # Keep only the latest chunk
                while not self.audio_queue.empty():
                    try:
                        self.audio_queue.get_nowait()
                    except queue.Empty:
                        break
                        
                self.audio_queue.put((chunk, self.sample_rate))

            return frame

    ctx = webrtc_streamer(
        key="emotion-stream",
        mode=WebRtcMode.SENDONLY,
        audio_processor_factory=EmotionAudioProcessor,
        media_stream_constraints={"video": False, "audio": True},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    )

    if ctx and ctx.state.playing:
        st.markdown("### Analysis Results (Live)")
        
        if ctx.audio_processor:
            try:
                chunk, sr = ctx.audio_processor.audio_queue.get(timeout=0.1)
                
                import io
                buf = io.BytesIO()
                sf.write(buf, chunk, sr, format='WAV', subtype='PCM_16')
                wav_bytes = buf.getvalue()
                
                results = run_predictions(wav_bytes, models_loaded, models)
                if results:
                    st.session_state["last_stream_results"] = results
            except queue.Empty:
                pass

        last_results = st.session_state.get("last_stream_results")
        if last_results:
            cols = st.columns(len(last_results))
            for col, (name, (label, probs)) in zip(cols, last_results.items()):
                with col:
                    render_emotion_card(label, probs, name)

        import time
        time.sleep(1.5)
        st.rerun()

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center;opacity:0.5;font-size:0.8rem'>"
    "Speech Emotion Recognition · Classical MLP + wav2vec 2.0 · Built with Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
