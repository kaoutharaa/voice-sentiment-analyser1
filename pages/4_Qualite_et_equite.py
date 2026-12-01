import csv, os, sys

# On Windows, loading pyarrow (used by charts and tables) before torch breaks torch's DLLs for the whole server.
import torch  # noqa: F401
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
st.set_page_config(page_title="VoiceCare 360 · Qualité & équité", layout="wide")
import ui  # noqa: E402
from voicecare_rules import fuse_sentiment  # noqa: E402

ui.setup("Qualité & équité", "Ce que valent les modèles, mesuré honnêtement, et comment le pilote testera les biais")

RESULTS = os.path.join(ROOT, "test", "model_comparison.csv")
DEMO_GENDER = {"sara.mp3": "femme", "lina.mp3": "femme", "ahmed.mp3": "homme"}

if not os.path.exists(RESULTS):
    st.info("Aucun résultat de test : lancez `python test/compare_models.py` pour mesurer les modèles.")
    st.stop()

with open(RESULTS, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    r["fusion"], r["conflit"], _ = fuse_sentiment(r["emotion2vec_valence"], r["texte_camembert_valence"],
                                                  r["emotion2vec"].split()[0])
    r["genre"] = DEMO_GENDER.get(r["fichier"]) or r["fichier"].rsplit("_", 1)[1].removesuffix(".mp3")
    r["emotion_jouee"] = "appel de démo" if r["fichier"] in DEMO_GENDER else r["fichier"].rsplit("_", 1)[0]

SIGNALS = {"Fusion voix + texte (retenue)": "fusion", "Texte seul (CamemBERT)": "texte_camembert_valence",
           "Voix seule (emotion2vec+ large)": "emotion2vec_valence", "Mon modèle wav2vec 2.0": "wav2vec_perso_valence",
           "Lajavaness FR (écarté)": "lajavaness_fr_valence"}


def accuracy(subset, key):
    return sum(r[key] == r["attendu"] for r in subset) / len(subset) if subset else 0.0


n = len(rows)
conflicts = [r for r in rows if r["conflit"]]
errors = [r for r in rows if r["fusion"] != r["attendu"]]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sentiment juste (fusion)", f"{accuracy(rows, 'fusion'):.0%}", help=f"Sur {n} appels de test.")
c2.metric("Texte seul", f"{accuracy(rows, 'texte_camembert_valence'):.0%}")
c3.metric("Voix seule", f"{accuracy(rows, 'emotion2vec_valence'):.0%}")
c4.metric("Erreurs envoyées en revue humaine", f"{sum(r['conflit'] for r in errors)}/{len(errors)}",
          help="Erreurs de la fusion repérées par un conflit voix/texte, donc corrigeables par le conseiller.")

st.subheader("Sentiment juste, par signal")
st.bar_chart({name: accuracy(rows, key) * 100 for name, key in SIGNALS.items()}, horizontal=True,
             y_label="% de sentiments justes", height=260)
st.caption("Le sentiment est comparé en trois valeurs (positif, neutre, négatif), car les modèles n'utilisent pas "
           "les mêmes émotions. Le modèle Lajavaness répondait « neutre » à tous les appels : il a été écarté.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Équité : par genre de voix")
    st.dataframe([{"Voix": g, "Appels": len(sub),
                   "Fusion": f"{accuracy(sub, 'fusion'):.0%}",
                   "Texte": f"{accuracy(sub, 'texte_camembert_valence'):.0%}",
                   "Voix seule": f"{accuracy(sub, 'emotion2vec_valence'):.0%}"}
                  for g in ("femme", "homme") for sub in [[r for r in rows if r["genre"] == g]]],
                 use_container_width=True, hide_index=True)
    st.caption("Un écart entre groupes signale un biais possible. Avec si peu d'appels, il ne prouve rien : "
               "c'est le pilote qui le mesurera sur de vraies voix.")
with right:
    st.subheader("Par émotion jouée")
    emotions = sorted({r["emotion_jouee"] for r in rows})
    st.dataframe([{"Émotion": e, "Appels": len(sub), "Fusion juste": sum(r["fusion"] == r["attendu"] for r in sub),
                   "Conflits": sum(r["conflit"] for r in sub)}
                  for e in emotions for sub in [[r for r in rows if r["emotion_jouee"] == e]]],
                 use_container_width=True, hide_index=True)

with st.expander("Détail des appels de test"):
    st.dataframe([{"Fichier": r["fichier"], "Attendu": r["attendu"], "Voix (emotion2vec)": r["emotion2vec"],
                   "Texte (CamemBERT)": r["texte_camembert"], "Fusion": r["fusion"],
                   "Conflit": "oui" if r["conflit"] else "", "Transcription": r["transcription"]} for r in rows],
                 use_container_width=True, hide_index=True)

st.subheader("Limites de ces mesures")
st.markdown(f"""
- **{n} appels seulement**, dont 16 générés en voix de synthèse : la voix y exprime mal l'émotion, ce qui désavantage
  les modèles vocaux. Ce n'est pas un banc d'essai scientifique.
- **Français uniquement** : l'arabe et la darija ne sont pas encore testés.
- Les erreurs restantes viennent surtout du texte, qui lit des phrases de **surprise positive** comme négatives.
""")

st.subheader("Plan de tests de biais du pilote (semaines 1 à 4)")
st.markdown("""
| Dimension | Ce qui est mesuré | Seuil avant toute automatisation |
|---|---|---|
| Langue | Français, arabe, darija, alternance des langues | Écart de précision inférieur à 5 points entre langues |
| Genre et âge | Voix de femmes, d'hommes, de jeunes et de seniors | Écart inférieur à 5 points entre groupes |
| Accent et région | Accents régionaux du Maroc | Aucun groupe sous le seuil global moins 5 points |
| Qualité audio | Ligne téléphonique (8 kHz), bruit, mobile | Précision stable sur appels réels |
| Données | Appels réels collectés avec consentement, annotés par deux personnes | Accord entre annotateurs mesuré |

Tant que ces seuils ne sont pas atteints, **chaque décision sensible reste validée par un conseiller**.
""")
st.caption("Pour remesurer : `python test/compare_models.py`, puis rechargez cette page.")
