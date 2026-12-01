"""Demo customer data (history, orders, demo calls). In production: Salesforce Cases and the order system."""

import json
import os
from datetime import date

from voicecare_rules import read_log

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_data")
MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
          "septembre", "octobre", "novembre", "décembre"]
CUSTOMERS = {
    "Sara Benali": dict(consent=True, complaints=1, resolved=False, channels=["E-mail", "SMS"]),
    "Ahmed Kadiri": dict(consent=True, complaints=0, resolved=False, channels=["E-mail"]),
    "Lina Raji": dict(consent=True, complaints=0, resolved=True, channels=["E-mail", "WhatsApp"]),
    "Youssef Amrani (sans consentement)": dict(consent=False, complaints=2, resolved=False, channels=["E-mail"]),
}
DEMO_AUDIO = {
    "Sara Benali": "sara.mp3",
    "Ahmed Kadiri": "ahmed.mp3",
    "Lina Raji": "lina.mp3",
}


CONSENT_PATH = os.path.join(DATA_DIR, "consent_state.json")
CHANNELS = ["E-mail", "SMS", "WhatsApp"]


def get_consent(customer: str) -> dict:
    """Current consent of a customer: {"voix": bool, "E-mail": bool, "SMS": bool, "WhatsApp": bool}.
    Starts from the demo profile; changes made in the customer space are saved in consent_state.json."""
    preset = CUSTOMERS[customer]
    consent = {"voix": preset["consent"]} | {c: c in preset["channels"] for c in CHANNELS}
    if os.path.exists(CONSENT_PATH):
        with open(CONSENT_PATH, encoding="utf-8") as f:
            consent |= json.load(f).get(customer, {})
    return consent


def set_consent(customer: str, consent: dict) -> None:
    state = {}
    if os.path.exists(CONSENT_PATH):
        with open(CONSENT_PATH, encoding="utf-8") as f:
            state = json.load(f)
    state[customer] = consent
    with open(CONSENT_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def consented_channels(customer: str) -> list[str]:
    consent = get_consent(customer)
    return [c for c in CHANNELS if consent[c]]


def _load(name: str) -> dict:
    with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def fr_date(iso: str | None) -> str | None:
    if not iso:
        return None
    d = date.fromisoformat(iso)
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def history(customer: str) -> list[dict]:
    return _load("history.json").get(customer, [])


def orders(customer: str) -> list[dict]:
    return _load("orders.json").get(customer, [])


def unkept_promises(customer: str) -> list[dict]:
    return [e for e in history(customer) if not e["promesse_tenue"]]


def demo_audio_path(customer: str) -> str | None:
    name = DEMO_AUDIO.get(customer)
    path = os.path.join(DATA_DIR, "audio", name) if name else None
    return path if path and os.path.exists(path) else None


def customer_history_text(customer: str) -> str:
    lines = [f"- {fr_date(e['date'])} · {e['canal']} · {e['motif']} : {e['resume']} "
             f"Promesse : {e['promesse']} ({'tenue' if e['promesse_tenue'] else 'NON tenue'})."
             for e in history(customer)]
    for row in read_log():
        if row["customer"] == customer:
            lines.append(f"- {row['timestamp'][:10]} · décision VoiceCare ({row['decision']}) : {row['action']}")
    return "Historique du client :\n" + "\n".join(lines) if lines else "Aucun contact précédent enregistré."


def order_status_text(customer: str) -> str:
    items = orders(customer)
    if not items:
        return "Aucune commande ni abonnement trouvé pour ce client."
    lines = []
    for o in items:
        line = f"- {o['commande']} · {o['produit']} · statut : {o['statut']}"
        if o.get("date_prevue_initiale"):
            line += f" · date prévue initialement : {fr_date(o['date_prevue_initiale'])}"
        if o.get("nouvelle_date_estimee"):
            line += f" · nouvelle date estimée : {fr_date(o['nouvelle_date_estimee'])}"
        lines.append(line)
    return "Commandes et abonnements :\n" + "\n".join(lines)
