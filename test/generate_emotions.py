"""Generate French customer-service calls covering several emotions, with a labels.csv.

edge-tts voices cannot act an emotion, so each emotion is approximated with prosody (rate, pitch, volume).
The cues are weaker than a real acted voice: use these files to test the pipeline, not to measure accuracy.
"""

import asyncio
import csv
import os

import edge_tts

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "emotions_audio")
VOICES = {"femme": "fr-FR-DeniseNeural", "homme": "fr-FR-HenriNeural"}

# emotion: (rate, pitch, volume, [sentences])
EMOTIONS = {
    "colere": ("+15%", "+10Hz", "+25%", [
        "C'est inadmissible ! Ça fait trois fois que j'appelle et personne ne règle mon problème !",
        "Vous m'avez facturé deux fois le même mois, je veux une explication immédiatement !",
    ]),
    "tristesse": ("-20%", "-15Hz", "-20%", [
        "Je suis vraiment déçue… c'était un cadeau pour l'anniversaire de ma fille, et il n'est jamais arrivé.",
        "Je ne sais plus quoi faire, je n'ai plus internet depuis une semaine et je travaille de chez moi.",
    ]),
    "surprise": ("+10%", "+30Hz", "+10%", [
        "Ah bon ? Vous avez déjà remboursé ma commande ? Je ne m'y attendais pas du tout !",
        "Quoi, mon colis est déjà arrivé ? Mais on m'avait annoncé la semaine prochaine !",
    ]),
    "peur": ("+20%", "+20Hz", "-10%", [
        "J'ai reçu un message bizarre qui me demande mes codes bancaires, j'ai peur qu'on ait piraté mon compte.",
        "Il y a un débit que je ne reconnais pas sur mon compte, est-ce que quelqu'un utilise ma carte ?",
    ]),
    "satisfaction": ("+5%", "+12Hz", "+5%", [
        "Merci beaucoup, le technicien est passé ce matin et tout fonctionne parfaitement, je suis ravie !",
        "Franchement, bravo à votre équipe, mon problème a été réglé en dix minutes, c'est parfait.",
    ]),
    "degout": ("-10%", "-10Hz", "+0%", [
        "Le produit est arrivé abîmé et sale, c'est vraiment répugnant, je ne veux même pas y toucher.",
        "Votre service est lamentable, honnêtement ça me dégoûte d'avoir été client aussi longtemps.",
    ]),
    "neutre": ("+0%", "+0Hz", "+0%", [
        "Bonjour, je souhaiterais connaître la date de ma prochaine facture, s'il vous plaît.",
        "Je voudrais modifier l'adresse de livraison de ma commande en cours.",
    ]),
    "frustration": ("+5%", "-5Hz", "+15%", [
        "Encore une fois on me dit de patienter, ça fait deux semaines que j'attends une réponse claire.",
        "J'ai déjà expliqué mon problème trois fois, je n'ai pas envie de tout recommencer.",
    ]),
}


async def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "emotion", "voice", "text"])
        for emotion, (rate, pitch, volume, sentences) in EMOTIONS.items():
            for (gender, voice), text in zip(VOICES.items(), sentences):
                filename = f"{emotion}_{gender}.mp3"
                await edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, volume=volume).save(
                    os.path.join(OUTPUT_DIR, filename))
                writer.writerow([filename, emotion, voice, text])
                print(f"Généré : {filename}")


if __name__ == "__main__":
    asyncio.run(main())
