# Voice Sentiment Analyser

Speech emotion recognition from raw audio — the perception layer behind **VoiceCare 360**
(Salesforce Hackathon Stagiaires FY27), where a customer's tone of voice becomes an
explained, consent-based signal for service and marketing teams.

Two models run side by side on the same recording:

| Model | Approach | Test accuracy | Weighted F1 |
|---|---|---|---|
| **wav2vec 2.0** (fine-tuned) | Self-supervised transformer, fine-tuned with PyTorch on 2,880 recordings | **98.4%** | 0.98 |
| Classical MLP | MFCC / chroma / mel-spectrogram features + scikit-learn MLP | baseline for comparison | — |

Detected classes: `angry`, `disgust`, `fear`, `happy`, `neutral`, `ps` (pleasant surprise), `sad`, `surprise`.

Model weights are hosted on Hugging Face Hub
([`Kaouthara/voice-emotion-detector`](https://huggingface.co/Kaouthara/voice-emotion-detector))
and downloaded automatically by the app — no manual file setup required.

## Why this matters for VoiceCare 360

A customer service agent sees "high frustration · repeated complaint" before answering the
phone, instead of discovering it when the customer raises their voice. This repo is the
standalone prototype of that detection step: file upload, live recording and real-time
streaming all feed the same two models, built to later publish an explainable, auditable
emotion score into a Salesforce Data Cloud profile.

## VoiceCare 360 Console

The second page of the app (`pages/1_VoiceCare_Console.py`) runs the full VoiceCare 360 flow
on a real recording: **listen → understand → recommend → act → audit**.

| Step | What happens | Guardrail |
|---|---|---|
| Listen | Record or upload the call | No consent, no analysis. Audio stays in memory and is never written to disk |
| Understand | wav2vec 2.0 detects the emotion; the call notes give the reason; risk is computed from emotion, reason and complaint history | Every score lists why it was given |
| Recommend | Next best action and Marketing Cloud segment (At risk, Recovering, Promoters, Standard, No consent) | No sales offer to a distressed customer |
| Act | Advisor edits, approves or rejects the action | Compensation, high risk and confidence below 60 % always need human approval |
| Audit | Each decision is appended to `voicecare_audit_log.csv` and can be downloaded | Rule flags are recorded with every decision |

The decision rules live in `voicecare_rules.py` (plain Python, no model needed to test them).
In the Salesforce version, the customer panel maps to the Case/Contact, the rules to an
Agentforce action plus an approval Flow, and the segment to a Marketing Cloud journey.

## Run locally

```bash
pip install -r requirements.txt
# ffmpeg is required by pydub for non-WAV formats:
# macOS:   brew install ffmpeg
# Ubuntu:  sudo apt install ffmpeg
# Windows: https://ffmpeg.org/download.html

streamlit run emotion_app.py
```

On first run, enter the Hugging Face repo ID in the sidebar (defaults to
`Kaouthara/voice-emotion-detector`) and click **Load / Reload Models**.

## Features

| Tab | Description |
|---|---|
| 📂 Upload Audio | Any format (mp3/ogg/flac/m4a/wav…), auto-converted to WAV. |
| 🎤 Record Audio | Browser mic recording, analysed on demand. |
| ⚡ Real-time Stream | Continuous analysis in rolling 3-second windows (WebRTC). |

Both models run in parallel; results are shown side-by-side with colour-coded emotion
cards and per-class probability bars.

## Training notebooks

- `notebook_1_enhanced_classifier__works (2).ipynb` — classical feature extraction + MLP.
- `notebook_2_wav2vec2_finetune (3).ipynb` — wav2vec 2.0 fine-tuning and evaluation (98.4% test accuracy).
- `SER_Colab_Test.ipynb` — Colab scratch/test notebook.

## Known limits

Trained on acted emotional speech (not real customer calls) and in English; VoiceCare 360's
next step is retraining and bias-testing on consented French/Arabic/Darija call samples
before any production use.
