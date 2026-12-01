"""Model loading and inference shared by the Streamlit pages."""

import os, io, json

import numpy as np
import streamlit as st
import librosa
import soundfile as sf
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
# Direct submodule imports: the lazy `from transformers import ...` can fail when Streamlit pages import it concurrently
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model
from transformers.models.wav2vec2.feature_extraction_wav2vec2 import Wav2Vec2FeatureExtractor
from transformers.pipelines import pipeline

ASR_MODEL = "openai/whisper-base"
TEXT_SENTIMENT_MODEL = "cmarkea/distilcamembert-base-sentiment"
E2V_MODEL = "emotion2vec/emotion2vec_plus_large"
# emotion2vec labels look like "生气/angry": keep the English part, mapped to this app's label set
E2V_LABELS = {"angry": "angry", "disgusted": "disgust", "fearful": "fear", "happy": "happy", "neutral": "neutral",
              "sad": "sad", "surprised": "surprise", "other": "other", "unknown": "unknown"}
from pydub import AudioSegment
from huggingface_hub import hf_hub_download

# Must match the training notebooks
SR_CLASSICAL = 22050
SR_WAV2VEC   = 16000
MAX_DURATION = 4.0
PRE_EMPHASIS = 0.97
TRIM_TOP_DB  = 40

DEFAULT_REPO_ID = "Kaouthara/voice-emotion-detector"

HF_FILES = {
    "mlp":        "ser_mlp_model.pkl",
    "scaler":     "ser_scaler.pkl",
    "le_mlp":     "ser_label_encoder.pkl",
    "w2v_weights":"best_wav2vec2_ser.pt",
    "w2v_config": "wav2vec2_config.json",
    "le_w2v":     "wav2vec2_label_encoder.pkl",
}

EMOTION_COLORS = {
    "angry":"#ef4444","disgust":"#84cc16","fear":"#8b5cf6",
    "happy":"#eab308","neutral":"#64748b","ps":"#f97316",
    "sad":"#3b82f6","surprise":"#06b6d4",
}


def to_wav_bytes(uploaded_file) -> bytes:
    """Convert any audio format to WAV bytes using pydub."""
    # getvalue() returns the whole file even if a widget (e.g. st.audio) already read the stream
    raw = uploaded_file.getvalue()
    buf = io.BytesIO()
    try:
        # libsndfile decodes wav/flac/ogg/mp3 without ffmpeg
        y, sr = sf.read(io.BytesIO(raw))
        sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    except Exception:
        ext = os.path.splitext(uploaded_file.name)[-1].lower().lstrip(".")
        AudioSegment.from_file(io.BytesIO(raw), format=ext or "wav").export(buf, format="wav")
    return buf.getvalue()


def load_and_clean(audio_bytes: bytes, target_sr: int) -> np.ndarray:
    buf = io.BytesIO(audio_bytes)
    y, sr = librosa.load(buf, sr=target_sr, mono=True)

    # Trim 0.2s at both ends to drop mouse clicks from the UI buttons (only on recordings > 1.5s)
    edge_trim = int(target_sr * 0.2)
    if len(y) > target_sr * 1.5:
        y = y[edge_trim:-edge_trim]

    # No noise reduction: the browser already applies it, and doing it twice destroys emotional frequencies
    y_trimmed, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    if len(y_trimmed) > target_sr * 0.5:
        y = y_trimmed

    y = np.append(y[0], y[1:] - PRE_EMPHASIS * y[:-1])
    rms = np.sqrt(np.mean(y ** 2))
    if rms > 0:
        # Cap amplification so quiet laptop mics don't clip
        multiplier = min(0.1 / rms, 3.0)
        y = y * multiplier
    return y.astype(np.float32)


def extract_features_classical(y: np.ndarray, sr: int) -> np.ndarray:
    feats = []
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    feats.append(np.mean(mfccs, axis=1))
    feats.append(np.mean(librosa.feature.delta(mfccs), axis=1))
    stft_mag = np.abs(librosa.stft(y))
    feats.append(np.mean(librosa.feature.chroma_stft(S=stft_mag, sr=sr), axis=1))
    feats.append(np.mean(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128), axis=1))
    feats.append([np.mean(librosa.feature.zero_crossing_rate(y))])
    feats.append([np.mean(librosa.feature.rms(y=y))])
    return np.hstack(feats).reshape(1, -1)


class Wav2Vec2ForEmotionClassification(nn.Module):
    def __init__(self, model_name, num_classes, dropout=0.3):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        self.wav2vec2.feature_extractor._freeze_parameters()
        hidden_size = self.wav2vec2.config.hidden_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Dropout(dropout),
            nn.Linear(hidden_size, 256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, num_classes)
        )

    def forward(self, input_values, attention_mask=None):
        out    = self.wav2vec2(input_values=input_values, attention_mask=attention_mask)
        pooled = out.last_hidden_state.mean(dim=1)
        return self.classifier(pooled)


@st.cache_resource(show_spinner="Downloading & loading models from HuggingFace…")
def load_models(repo_id: str = DEFAULT_REPO_ID, cache_dir: str | None = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = {key: hf_hub_download(repo_id=repo_id, filename=fname, cache_dir=cache_dir or None)
             for key, fname in HF_FILES.items()}

    mlp    = joblib.load(paths["mlp"])
    scaler = joblib.load(paths["scaler"])
    le_mlp = joblib.load(paths["le_mlp"])

    with open(paths["w2v_config"]) as f:
        w2v_cfg = json.load(f)
    le_w2v    = joblib.load(paths["le_w2v"])
    # Only the audio feature extractor is needed (wav2vec2-base has no tokenizer). Wav2Vec2Processor looks up a
    # processor_config.json online and fails on a network glitch instead of using the cache, so load this directly.
    try:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(w2v_cfg["model_name"])
    except OSError:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(w2v_cfg["model_name"], local_files_only=True)
    w2v_model = Wav2Vec2ForEmotionClassification(
        w2v_cfg["model_name"], w2v_cfg["num_classes"]
    ).to(device)
    w2v_model.load_state_dict(torch.load(paths["w2v_weights"], map_location=device))
    w2v_model.eval()

    return mlp, scaler, le_mlp, w2v_model, processor, le_w2v, w2v_cfg, device


def e2v_available() -> bool:
    """True when FunASR is installed and the emotion2vec weights are already in the local cache."""
    try:
        import funasr  # noqa: F401
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(E2V_MODEL, "model.pt"), str)


@st.cache_resource(show_spinner="Chargement d'emotion2vec+ large…")
def load_e2v():
    from funasr import AutoModel
    return AutoModel(model=E2V_MODEL, hub="hf", disable_update=True)


def predict_e2v(audio_bytes: bytes):
    y, _ = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
    res = load_e2v().generate(y, granularity="utterance", extract_embedding=False)[0]
    probs = {E2V_LABELS.get(l.split("/")[-1], "unknown"): float(s) for l, s in zip(res["labels"], res["scores"])}
    return max(probs, key=probs.get), probs


@st.cache_resource(show_spinner="Chargement du modèle de sentiment du texte (CamemBERT)…")
def load_text_sentiment():
    return pipeline("text-classification", model=TEXT_SENTIMENT_MODEL)


def text_sentiment(text: str) -> tuple[str, int, float] | None:
    """French sentiment of the transcript: (valence, stars 1-5, score), or None when there is no text."""
    if not text.strip():
        return None
    res = load_text_sentiment()(text[:2000])[0]
    stars = int(res["label"].split()[0])
    valence = "négatif" if stars <= 2 else "neutre" if stars == 3 else "positif"
    return valence, stars, float(res["score"])


@st.cache_resource(show_spinner="Chargement du modèle de transcription (Whisper)…")
def load_asr():
    return pipeline("automatic-speech-recognition", model=ASR_MODEL, chunk_length_s=30)


def transcribe(audio_bytes: bytes) -> str:
    y, _ = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
    return load_asr()({"raw": y, "sampling_rate": 16000})["text"].strip()


def predict_classical(audio_bytes, mlp, scaler, le_mlp):
    y = load_and_clean(audio_bytes, SR_CLASSICAL)
    feats_scaled = scaler.transform(extract_features_classical(y, SR_CLASSICAL))
    proba = mlp.predict_proba(feats_scaled)[0]
    pred_label = le_mlp.classes_[np.argmax(proba)]
    return pred_label, {cls: float(p) for cls, p in zip(le_mlp.classes_, proba)}


def predict_wav2vec(audio_bytes, w2v_model, processor, le_w2v, w2v_cfg, device):
    max_len   = w2v_cfg["max_length"]
    target_sr = w2v_cfg["target_sr"]
    y = load_and_clean(audio_bytes, target_sr)
    if len(y) < max_len:
        y = np.pad(y, (0, max_len - len(y)), mode="constant")
    else:
        y = y[:max_len]
    inputs = processor(y, sampling_rate=target_sr, return_tensors="pt", padding=False)
    with torch.no_grad():
        proba = F.softmax(w2v_model(inputs["input_values"].to(device)), dim=-1).cpu().numpy()[0]
    pred_label = le_w2v.classes_[np.argmax(proba)]
    return pred_label, {cls: float(p) for cls, p in zip(le_w2v.classes_, proba)}
