"""VoiceCare 360 decision layer: emotion + context -> risk, segment, next best action, guardrails."""

import csv
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

CONFIDENCE_THRESHOLD = 0.60

NEGATIVE = {"angry", "disgust", "fear", "sad"}
POSITIVE = {"happy", "ps"}

EMOTION_FR = {
    "angry": "Colère", "disgust": "Dégoût", "fear": "Inquiétude", "sad": "Tristesse",
    "neutral": "Neutre", "happy": "Satisfaction", "ps": "Bonne surprise", "surprise": "Surprise",
    "other": "Autre", "unknown": "Indéterminée",
}

REASON_KEYWORDS = {
    "Retard de livraison": ["retard", "livraison", "colis", "pas reçu", "pas recu", "delay", "late"],
    "Facturation": ["facture", "prélèvement", "prelevement", "paiement", "rembourse", "bill", "charge"],
    "Produit défectueux": ["cassé", "casse", "défectueux", "defectueux", "panne", "ne marche", "broken"],
    "Réseau / service coupé": ["réseau", "reseau", "coupure", "internet", "connexion", "signal"],
    "Résiliation": ["résilier", "resilier", "partir", "concurrent", "annuler", "cancel"],
}

ACTIONS = {
    "Retard de livraison": "Présenter des excuses, donner la nouvelle date de livraison et proposer un bon de 15 %.",
    "Facturation": "Expliquer la ligne contestée et proposer un remboursement si l'erreur est confirmée.",
    "Produit défectueux": "Proposer un échange immédiat ou un retour gratuit.",
    "Réseau / service coupé": "Ouvrir un ticket technique prioritaire et proposer un geste commercial sur la facture.",
    "Résiliation": "Transférer vers un conseiller fidélisation pour comprendre le motif avant toute offre.",
    "Autre": "Reformuler le besoin du client et proposer un rappel par un conseiller.",
}

AUDIT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voicecare_audit_log.csv")
AUDIT_FIELDS = ["timestamp", "customer", "consent", "emotion", "confidence", "reason",
                "risk", "segment", "action", "decision", "advisor", "rule_flags"]


@dataclass
class Decision:
    analysed: bool
    emotion: str | None
    confidence: float | None
    reason: str
    risk: str               # "Élevé", "Moyen", "Faible", "—"
    segment: str
    journey: str
    action: str
    needs_approval: bool
    explanation: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def detect_reason(notes: str) -> str:
    text = (notes or "").lower()
    for reason, words in REASON_KEYWORDS.items():
        if any(w in text for w in words):
            return reason
    return "Autre"


def decide(consent: bool, emotion: str | None, confidence: float | None,
           notes: str = "", complaints_this_month: int = 0, issue_resolved: bool = False) -> Decision:
    reason = detect_reason(notes)

    if not consent:
        return Decision(
            analysed=False, emotion=None, confidence=None, reason=reason, risk="—",
            segment="Sans consentement",
            journey="Parcours standard uniquement, basé sur des données non sensibles.",
            action=ACTIONS[reason], needs_approval=False,
            explanation=["Le client n'a pas accepté l'analyse vocale : aucune émotion n'est calculée ni stockée."],
            flags=["NO_CONSENT_NO_ANALYSIS"],
        )

    explanation = [f"Émotion détectée dans la voix : {EMOTION_FR.get(emotion, emotion)} ({confidence:.0%} de confiance)."]
    flags = []
    if reason != "Autre":
        explanation.append(f"Motif repéré dans la transcription ou les notes : « {reason} ».")
    else:
        explanation.append("Aucun motif précis repéré dans la transcription ni dans les notes.")
    if complaints_this_month:
        explanation.append(f"{complaints_this_month} réclamation(s) déjà enregistrée(s) ce mois-ci.")

    low_confidence = confidence < CONFIDENCE_THRESHOLD
    if low_confidence:
        flags.append("LOW_CONFIDENCE_HUMAN_REVIEW")
        explanation.append(f"Confiance sous le seuil de {CONFIDENCE_THRESHOLD:.0%} : aucune décision automatique, revue humaine obligatoire.")

    if emotion in NEGATIVE:
        risk = "Élevé" if (emotion == "angry" or complaints_this_month >= 1 or reason == "Résiliation") else "Moyen"
        segment = "À risque"
        journey = "Promotions suspendues ; parcours de soin avec suivi du dossier et rappel d'un conseiller."
        action = ACTIONS[reason]
        flags.append("NO_SALES_TO_DISTRESSED")
        explanation.append("Règle éthique : aucune offre commerciale n'est envoyée à un client en détresse.")
    elif emotion in POSITIVE:
        risk = "Faible"
        segment = "Promoteurs"
        journey = "Remerciement, invitation à laisser un avis ou programme de fidélité."
        action = "Remercier le client et l'inviter à donner son avis." if not issue_resolved else \
                 "Confirmer la résolution et proposer le programme de fidélité."
    else:
        risk = "Faible"
        if issue_resolved:
            segment = "En rétablissement"
            journey = "Enquête de satisfaction à J+7, puis retour aux communications normales."
        else:
            segment = "Standard"
            journey = "Pas de changement de parcours."
        action = ACTIONS[reason]

    if low_confidence:
        segment = f"{segment} (en attente de revue)"

    compensation = any(w in action.lower() for w in ["bon", "rembourse", "geste commercial", "échange"])
    needs_approval = low_confidence or risk == "Élevé" or compensation
    if compensation:
        flags.append("COMPENSATION_REQUIRES_APPROVAL")

    return Decision(True, emotion, confidence, reason, risk, segment, journey, action,
                    needs_approval, explanation, flags)


def log_decision(customer: str, consent: bool, d: Decision, action: str, decision: str, advisor: str,
                 path: str = AUDIT_PATH) -> dict:
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "customer": customer, "consent": consent,
        "emotion": d.emotion or "", "confidence": f"{d.confidence:.3f}" if d.confidence is not None else "",
        "reason": d.reason, "risk": d.risk, "segment": d.segment, "action": action,
        "decision": decision, "advisor": advisor, "rule_flags": "|".join(d.flags),
    }
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return row


def read_log(path: str = AUDIT_PATH) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))
