"""Compare voice emotion models and French text sentiment on the generated test calls.

Models use different label sets, so each prediction is mapped to a valence (positif / neutre / négatif),
which is what VoiceCare's decisions rely on. Writes test/model_comparison.csv.
"""

import csv
import io
import os
import sys

import librosa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ser_models import load_models, predict_e2v, predict_wav2vec, to_wav_bytes, transcribe  # noqa: E402
from transformers.pipelines import pipeline  # noqa: E402

FR_SER = "Lajavaness/wav2vec2-lg-xlsr-fr-speech-emotion-recognition"
FR_TEXT = "cmarkea/distilcamembert-base-sentiment"

EXPECTED = {"colere": "négatif", "tristesse": "négatif", "peur": "négatif", "degout": "négatif",
            "frustration": "négatif", "satisfaction": "positif", "surprise": "positif", "neutre": "neutre"}
DEMO = {"sara.mp3": "négatif", "ahmed.mp3": "neutre", "lina.mp3": "positif"}
VOICE_VALENCE = {"angry": "négatif", "disgust": "négatif", "fear": "négatif", "sad": "négatif",
                 "happy": "positif", "ps": "positif",
                 "Sad": "négatif", "Tension": "négatif", "Pleased": "positif", "Relaxed": "positif"}


class AudioFile(io.BytesIO):
    def __init__(self, path):
        with open(path, "rb") as f:
            super().__init__(f.read())
        self.name = os.path.basename(path)


def text_valence(stars_label: str) -> str:
    stars = int(stars_label.split()[0])
    return "négatif" if stars <= 2 else "neutre" if stars == 3 else "positif"


def main():
    files = [(os.path.join(ROOT, "test", "emotions_audio", f), EXPECTED[f.rsplit("_", 1)[0]])
             for f in sorted(os.listdir(os.path.join(ROOT, "test", "emotions_audio"))) if f.endswith(".mp3")]
    files += [(os.path.join(ROOT, "demo_data", "audio", f), v) for f, v in DEMO.items()]

    own = load_models()
    fr_ser = pipeline("audio-classification", model=FR_SER)
    fr_text = pipeline("text-classification", model=FR_TEXT)

    rows = []
    for path, expected in files:
        wav = to_wav_bytes(AudioFile(path))
        y, _ = librosa.load(io.BytesIO(wav), sr=16000, mono=True)
        e2v, p_e2v = predict_e2v(wav)
        mine, p_mine = predict_wav2vec(wav, *own[3:])
        fr = fr_ser({"raw": y, "sampling_rate": 16000})[0]
        text = transcribe(wav)
        sentiment = fr_text(text)[0]
        rows.append({
            "fichier": os.path.basename(path), "attendu": expected,
            "emotion2vec": f"{e2v} {p_e2v[e2v]:.0%}", "emotion2vec_valence": VOICE_VALENCE.get(e2v, "neutre"),
            "wav2vec_perso": f"{mine} {p_mine[mine]:.0%}", "wav2vec_perso_valence": VOICE_VALENCE.get(mine, "neutre"),
            "lajavaness_fr": f"{fr['label']} {fr['score']:.0%}", "lajavaness_fr_valence": VOICE_VALENCE.get(fr["label"], "neutre"),
            "texte_camembert": f"{sentiment['label']} {sentiment['score']:.0%}",
            "texte_camembert_valence": text_valence(sentiment["label"]),
            "transcription": text,
        })
        r = rows[-1]
        print(f"{r['fichier']:24s} attendu={expected:8s} | e2v={r['emotion2vec']:14s} | perso={r['wav2vec_perso']:12s} "
              f"| lajavaness={r['lajavaness_fr']:14s} | texte={r['texte_camembert']}")

    with open(os.path.join(ROOT, "test", "model_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nValence correcte (positif / neutre / négatif) :")
    for model in ["emotion2vec", "wav2vec_perso", "lajavaness_fr", "texte_camembert"]:
        ok = sum(r[f"{model}_valence"] == r["attendu"] for r in rows)
        print(f"  {model:16s} {ok}/{len(rows)} ({ok / len(rows):.0%})")


if __name__ == "__main__":
    main()
