"""Marketing layer: segment per customer from approved decisions, consent-aware journeys, KPIs from the audit log.

Stands in for Data Cloud segments + Marketing Cloud Journey Builder.
"""

from datetime import date, datetime, timedelta

from customer_data import CUSTOMERS, get_consent
from voicecare_rules import read_log

MAX_MESSAGES_PER_7_DAYS = 2
SEGMENTS = ["À risque", "En rétablissement", "Promoteurs", "Standard", "Sans consentement", "Non analysé"]

# (day offset, kind, text, commercial) — kind: "pause", "message" (sent on a consented channel), "humain", "info"
JOURNEYS = {
    "À risque": [
        (0, "pause", "Promotions suspendues pour ce client", False),
        (1, "message", "Point d'étape sur votre dossier et prochaine étape de la résolution", False),
        (3, "humain", "Rappel par un conseiller pour vérifier que le problème est réglé", False),
        (4, "message", "Offre spéciale sur nos nouveaux produits", True),
        (7, "message", "Enquête de satisfaction : votre problème est-il résolu ?", False),
    ],
    "En rétablissement": [
        (7, "message", "Enquête de satisfaction après la résolution", False),
        (14, "info", "Retour aux communications habituelles", False),
    ],
    "Promoteurs": [
        (2, "message", "Remerciement et invitation à laisser un avis", False),
        (10, "message", "Invitation au programme de fidélité", True),
    ],
    "Standard": [(0, "info", "Communications habituelles, sans personnalisation émotionnelle", False)],
    "Sans consentement": [(0, "info", "Parcours standard uniquement, basé sur des données non sensibles", False)],
    "Non analysé": [(0, "info", "Aucun appel analysé et validé pour l'instant", False)],
}


def _canonical(segment: str) -> str:
    segment = segment.replace("(en attente de revue)", "").strip()
    return segment if segment in JOURNEYS else "Standard"


def current_segment(customer: str, log: list[dict] | None = None) -> tuple[str, date | None]:
    """Segment from the latest approved or applied decision; rejected decisions change nothing."""
    if not get_consent(customer)["voix"]:  # consent withdrawn: no emotion-based segment, whatever the history
        return "Sans consentement", None
    log = read_log() if log is None else log
    rows = [r for r in log if r["customer"] == customer and r["decision"].startswith(("approuvé", "appliqué"))
            and r["segment"] != "[effacé]"]
    if rows:
        return _canonical(rows[-1]["segment"]), datetime.fromisoformat(rows[-1]["timestamp"]).date()
    return "Non analysé", None


def plan_journey(segment: str, channels: list[str], start: date) -> list[dict]:
    """Apply the marketing guardrails to a segment's journey and return dated steps with their status."""
    steps, sent_days = [], []
    for offset, kind, text, commercial in JOURNEYS[segment]:
        day = start + timedelta(days=offset)
        step = {"date": day, "kind": kind, "text": text, "channel": "—", "status": "Prévu"}
        if kind == "message":
            if segment == "À risque" and commercial:
                step["status"] = "Bloqué : aucune offre commerciale à un client à risque"
            elif not channels:
                step["status"] = "Bloqué : aucun canal consenti"
            else:
                while sum(1 for s in sent_days if 0 <= (day - s).days < 7) >= MAX_MESSAGES_PER_7_DAYS:
                    day += timedelta(days=1)
                if day != step["date"]:
                    step["status"] = "Décalé : limite de 2 messages par 7 jours"
                    step["date"] = day
                step["channel"] = channels[0]
                sent_days.append(day)
        elif kind == "humain":
            step["channel"] = "Téléphone (conseiller)"
        steps.append(step)
    return steps


def kpis(log: list[dict] | None = None) -> dict:
    log = read_log() if log is None else log
    decisions = [r for r in log if r["reason"]]  # other rows are consent events
    approved = sum(r["decision"].startswith("approuvé") for r in log)
    rejected = sum(r["decision"].startswith("rejeté") for r in log)
    segments = {c: current_segment(c, log)[0] for c in CUSTOMERS}
    return {
        "decisions": len(decisions),
        "human_reviewed": approved + rejected,
        "approved": approved,
        "rejected": rejected,
        "at_risk": sum(s == "À risque" for s in segments.values()),
        "segments": segments,
    }
