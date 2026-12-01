"""Text to speech for the advisor's reply: edge-tts (natural French voice, needs Internet), with the
Windows built-in voice (System.Speech, offline) as a fallback."""

import asyncio
import os
import subprocess
import sys
import tempfile

VOICE = "fr-FR-DeniseNeural"


def _edge(text: str) -> bytes:
    import edge_tts

    async def run() -> bytes:
        chunks = []
        async for part in edge_tts.Communicate(text, VOICE).stream():
            if part["type"] == "audio":
                chunks.append(part["data"])
        return b"".join(chunks)

    return asyncio.run(run())


def _windows(text: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        txt, wav = os.path.join(tmp, "in.txt"), os.path.join(tmp, "out.wav")
        with open(txt, "w", encoding="utf-8") as f:
            f.write(text)
        script = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            "$fr = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'fr*' } | Select-Object -First 1;"
            "if ($fr) { $s.SelectVoice($fr.VoiceInfo.Name) };"
            f"$s.SetOutputToWaveFile('{wav}');"
            f"$s.Speak([IO.File]::ReadAllText('{txt}', [Text.Encoding]::UTF8)); $s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True, capture_output=True, timeout=60)
        with open(wav, "rb") as f:
            return f.read()


def speak(text: str) -> tuple[bytes, str, str]:
    """Return (audio bytes, mime type, voice used). Raises RuntimeError if no voice is available."""
    text = " ".join(text.split())
    try:
        audio = _edge(text)
        if audio:
            return audio, "audio/mpeg", f"voix neuronale {VOICE}"
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            return _windows(text), "audio/wav", "voix Windows hors ligne"
        except Exception as e:
            raise RuntimeError(f"Synthèse vocale indisponible : {e}") from e
    raise RuntimeError("Synthèse vocale indisponible : pas d'accès Internet pour edge-tts.")
