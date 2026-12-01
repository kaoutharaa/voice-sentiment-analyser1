import asyncio
import csv
import os
import edge_tts

# Dossier de sortie
OUTPUT_DIR = "dataset_audio"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Plusieurs voix francophones pour varier les timbres et accents
VOICES = [
    "fr-FR-DeniseNeural",
    "fr-FR-HenriNeural",
    "fr-CA-SylvieNeural",
    "fr-BE-CharlineNeural",
    "fr-CH-ArianeNeural",
    "fr-FR-RemyMultilingualNeural",
]

# Exemples de textes (Plaintes vs Avis positifs sur un service Salesforce / commercial)
DATASET = [
    # --- PLAINTES (negatif) ---
    ("Bonjour, j'appelle parce que notre instance Salesforce plante depuis ce matin et personne du support ne répond.", "negatif"),
    ("C'est inadmissible, on paie des licences très cher et la synchronisation des leads ne fonctionne toujours pas.", "negatif"),
    ("Votre commercial nous avait promis une mise en place en une semaine, ça fait un mois qu'on attend.", "negatif"),
    ("L'interface est beaucoup trop compliquée pour nos équipes de vente, on perd un temps fou à saisir les données.", "negatif"),
    ("Je suis très déçu du service après-vente, mon ticket est ouvert depuis cinq jours sans aucune nouvelle.", "negatif"),
    ("On nous a facturé des options qu'on n'a jamais demandées, je veux annuler notre abonnement.", "negatif"),

    # --- AVIS POSITIFS (positif) ---
    ("Franchement, depuis qu'on utilise Salesforce, notre suivi client est beaucoup plus fluide et organisé.", "positif"),
    ("Je voulais juste remercier votre équipe support, le technicien a résolu notre problème de tableau de bord en dix minutes.", "positif"),
    ("La formation avec votre consultant était super claire, toute l'équipe commerciale a adopté l'outil rapidement.", "positif"),
    ("Les automatisations nous font gagner au moins deux heures par jour sur la gestion des devis, excellent service.", "positif"),
    ("Très satisfait de l'accompagnement, votre chargé de compte est toujours réactif et à l'écoute de nos besoins.", "positif"),
    ("L'intégration avec notre outil d'emailing s'est faite sans aucun souci, je recommande vraiment votre service.", "positif"),
]

async def generate_dataset():
    csv_path = os.path.join(OUTPUT_DIR, "labels.csv")
    
    with open(csv_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "label", "voice", "text"])

        for idx, (text, label) in enumerate(DATASET, start=1):
            voice = VOICES[idx % len(VOICES)]
            filename = f"sample_{idx:02d}_{label}.mp3"
            filepath = os.path.join(OUTPUT_DIR, filename)

            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(filepath)

            writer.writerow([filename, label, voice, text])
            print(f"Généré : {filename} ({voice})")

    print(f"\nTerminé ! Fichiers et labels sauvegardés dans '{OUTPUT_DIR}/'.")

if __name__ == "__main__":
    asyncio.run(generate_dataset())