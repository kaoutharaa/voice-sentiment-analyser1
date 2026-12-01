"""Generative step: an LLM drafts the customer reply; the rules in voicecare_rules.py keep the decisions.

Backend order: Claude agent (subscription token), local Ollama, Claude API key, else the rule text.
"""

import os
import re

import anthropic
import requests

from voicecare_rules import EMOTION_FR, Decision

try:
    import voicecare_agent
except ImportError:
    voicecare_agent = None

MODEL = "claude-sonnet-5-5"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

SYSTEM_PROMPT = """Tu rédiges, pour un conseiller du service client, la réponse qu'il dira ou enverra au client.

Le moteur de règles a déjà pris les décisions : le motif, le niveau de risque et l'action à proposer. \
Ta réponse met en œuvre cette action, avec des mots adaptés à ce que le client a dit et à son émotion. \
Tu ne proposes aucun geste commercial, remboursement ou compensation qui ne figure pas dans l'action décidée. \
Si les règles indiquent NO_SALES_TO_DISTRESSED, tu ne proposes aucune offre, aucun produit et aucune promotion : \
le client est en difficulté et l'objectif est de résoudre son problème.

Écris en français, au vouvoiement, en 3 à 5 phrases, sur un ton humain et calme. \
Les données personnelles de la transcription ont été masquées ([EMAIL], [TÉLÉPHONE], [NUMÉRO]) : ne les invente pas. \
Réponds uniquement par le texte de la réponse, sans titre ni commentaire."""

_MASKS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\+?\d(?:[\s.-]?\d){7,}"), "[TÉLÉPHONE]"),
    (re.compile(r"\b\d{4,}\b"), "[NUMÉRO]"),
]


def mask_pii(text: str, names: str = "") -> str:
    """Mask e-mails, phone numbers, long numbers and, when given, each part of the customer's name."""
    for pattern, token in _MASKS:
        text = pattern.sub(token, text)
    for part in re.findall(r"\w{3,}", re.sub(r"\(.*?\)", "", names or "")):  # skip labels like "(sans consentement)"
        text = re.sub(rf"\b{re.escape(part)}\b", "[CLIENT]", text, flags=re.IGNORECASE)
    return text


def ollama_ready() -> bool:
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).json()
    except requests.RequestException:
        return False
    return any(m.get("name", "").startswith(OLLAMA_MODEL) for m in tags.get("models", []))


def claude_configured() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def agent_ready() -> bool:
    return voicecare_agent is not None and voicecare_agent.is_configured()


def backend_name() -> str | None:
    if agent_ready():
        return f"Agent Claude · {voicecare_agent.MODEL}"
    if ollama_ready():
        return f"Ollama · {OLLAMA_MODEL} (local)"
    if claude_configured():
        return f"Claude · {MODEL}"
    return None


def draft_reply(d: Decision, transcript: str, notes: str, customer: str) -> tuple[str, str, list[dict]]:
    """Return (reply, source, agent trace). source names the LLM used, or starts with "règles" and gives the reason.

    `customer` is only used by the agent's tools, in code; it is never sent to the LLM.
    """
    user_content = _build_prompt(d, transcript, notes, customer)
    if agent_ready():
        try:
            reply, trace = voicecare_agent.draft_with_agent(d, user_content, customer)
        except Exception as e:  # SDK/CLI failures (auth, network, subprocess) must not break the console
            reply, trace = None, []
            agent_error = f"erreur de l'agent : {type(e).__name__}"
        else:
            agent_error = "l'agent n'a produit aucune réponse conforme"
        if reply:
            return reply, f"Agent Claude · {voicecare_agent.MODEL} (réponse vérifiée par check_reply)", trace
        return d.action, f"règles ({agent_error})", trace
    reply, source = _draft_without_agent(d, user_content)
    return reply, source, []


def _draft_without_agent(d: Decision, user_content: str) -> tuple[str, str]:
    if ollama_ready():
        try:
            r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=180, json={
                "model": OLLAMA_MODEL, "stream": False, "options": {"temperature": 0.3},
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": user_content}],
            })
            r.raise_for_status()
            text = r.json()["message"]["content"].strip()
            if text:
                return text, f"Ollama · {OLLAMA_MODEL} (local)"
        except (requests.RequestException, KeyError, ValueError):
            pass
    if claude_configured():
        return _draft_with_claude(d, user_content)
    return d.action, "règles (aucun LLM disponible : lancez Ollama ou définissez ANTHROPIC_API_KEY)"


def _build_prompt(d: Decision, transcript: str, notes: str, customer: str = "") -> str:
    emotion = (EMOTION_FR.get(d.emotion, d.emotion) if d.emotion
               else "non applicable (message écrit)" if d.analysed else "non analysée (pas de consentement)")
    return (
        f"Émotion détectée dans la voix : {emotion}\n"
        f"Sentiment retenu (voix + texte) : {d.sentiment or 'non analysé'}\n"
        f"Motif : {d.reason}\n"
        f"Risque : {d.risk}\n"
        f"Action décidée par les règles : {d.action}\n"
        f"Règles appliquées : {', '.join(d.flags) or 'aucune'}\n\n"
        f"Transcription de l'appel (masquée) :\n{mask_pii(transcript, customer) or '(aucune)'}\n\n"
        f"Notes du conseiller (masquées) :\n{mask_pii(notes, customer) or '(aucune)'}"
    )


def _draft_with_claude(d: Decision, user_content: str) -> tuple[str, str]:
    client = anthropic.Anthropic()
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=2000,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
    except anthropic.AuthenticationError:
        return d.action, "règles (clé d'API refusée)"
    except anthropic.RateLimitError:
        return d.action, "règles (limite d'appels atteinte)"
    except anthropic.APIConnectionError:
        return d.action, "règles (pas de connexion Internet)"
    except anthropic.APIStatusError as e:
        return d.action, f"règles (erreur API {e.status_code})"

    if response.stop_reason == "refusal":
        return d.action, "règles (le modèle a refusé la demande)"
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return (text, f"Claude · {MODEL}") if text else (d.action, "règles (réponse vide)")
