import os

import streamlit as st

st.set_page_config(page_title="VoiceCare 360", layout="wide")
import ui  # noqa: E402

ui.setup("Accueil", "Hackathon Stagiaires FY27")

st.markdown("""
<style>
.vc-hero h1 { font-size: 2.3rem; line-height: 1.15; margin: 4px 0 10px; }
.vc-hero p { font-size: 1.08rem; max-width: 62ch; color: #3d4148; }
.vc-flow { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 8px 0 6px; }
@media (max-width: 900px) { .vc-flow { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.vc-flow .vc-card { border-top: 4px solid #0f8a6b; min-height: 170px; }
.vc-flow b.n { color: #0f8a6b; font-size: .75rem; letter-spacing: .08em; text-transform: uppercase; }
.vc-flow h4 { margin: 4px 0 6px; font-family: 'Source Serif 4', Georgia, serif; }
.vc-guard { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 900px) { .vc-guard { grid-template-columns: minmax(0, 1fr); } }
.vc-guard .vc-card h4 { margin: 0 0 4px; font-family: 'Source Serif 4', Georgia, serif; }
.vc-arch { width: 100%; border-collapse: collapse; background: #fff; border-radius: 12px; overflow: hidden; }
.vc-arch th { background: #111317; color: #f3f1ea; text-align: left; padding: 10px 12px; font-size: .9rem; }
.vc-arch td { border-top: 1px solid #e3e5e0; padding: 9px 12px; font-size: .92rem; vertical-align: top; }
</style>
""", unsafe_allow_html=True)

hero, cta = st.columns([3, 2], gap="large")
with hero:
    st.markdown("""
<div class="vc-hero">
<h1>Transformer ce que ressent le client en la bonne action, avec un humain aux commandes.</h1>
<p>Chaque jour, les clients disent ce qu'ils ressentent au téléphone, par e-mail ou par chat. La plupart du temps,
personne ne l'entend à temps : la frustration est repérée trop tard, et un client en colère reçoit la même
promotion qu'un client satisfait. VoiceCare 360 détecte l'émotion, l'explique, propose la bonne réponse,
et laisse le conseiller décider.</p>
</div>""", unsafe_allow_html=True)
with cta:
    st.markdown('<div class="vc-card"><b>Démonstration en direct</b><br>'
                '<span class="vc-muted">Le parcours de Sara : un appel frustré, une alerte expliquée, '
                'une réponse validée par un humain, puis un parcours de soin au lieu d\'une promotion.</span></div>',
                unsafe_allow_html=True)
    st.page_link("pages/1_Console_conseiller.py", label="Lancer la démo : console conseiller", icon=":material/headset_mic:")
    st.page_link("pages/2_Marketing_et_resultats.py", label="Voir les parcours marketing et les résultats",
                 icon=":material/campaign:")
    st.page_link("pages/3_Espace_client.py", label="Espace client : consentement et données", icon=":material/person:")
    st.page_link("pages/4_Qualite_et_equite.py", label="Qualité & équité des modèles", icon=":material/balance:")
    st.page_link("pages/5_Laboratoire_modeles.py", label="Laboratoire : comparer les modèles vocaux",
                 icon=":material/science:")

st.subheader("Comment ça marche")
st.markdown("""
<div class="vc-flow">
<div class="vc-card"><b class="n">Étape 1</b><h4>Écouter</h4>Appels, e-mails et chats sont analysés <b>seulement avec
le consentement</b> du client. Les appels sont transcrits par Whisper ; l'audio reste en mémoire et n'est jamais stocké.</div>
<div class="vc-card"><b class="n">Étape 2</b><h4>Comprendre</h4>emotion2vec+ analyse le ton de la voix, CamemBERT le sens
des mots. Les deux sont <b>fusionnés</b> en un sentiment final, avec le motif et un niveau de risque expliqués.</div>
<div class="vc-card"><b class="n">Étape 3</b><h4>Recommander</h4>Les règles décident de l'action. Un agent Claude consulte
l'historique et la commande, rédige la réponse, et la fait <b>vérifier par des garde-fous</b> avant de la proposer.</div>
<div class="vc-card"><b class="n">Étape 4</b><h4>Agir</h4>Le conseiller <b>approuve ou rejette</b>. Le client change de
segment marketing, sur les seuls canaux consentis, et chaque décision est tracée dans le journal d'audit.</div>
</div>
""", unsafe_allow_html=True)

st.subheader("Architecture : la démo et sa cible Salesforce")
st.markdown("""
<table class="vc-arch">
<tr><th>Couche</th><th>Dans cette démo</th><th>Cible Salesforce</th></tr>
<tr><td>Collecter</td><td>Micro ou fichier audio, statut de consentement</td><td>Service Cloud, voix, email-to-case</td></tr>
<tr><td>Voix</td><td>emotion2vec+ large (local)</td><td>Même modèle, hébergé en service</td></tr>
<tr><td>Texte</td><td>Whisper + CamemBERT (local), données masquées avant tout LLM</td><td>LLM via Einstein Trust Layer</td></tr>
<tr><td>Décider</td><td>Moteur de règles + agent Claude Haiku avec outils et contrôle check_reply</td><td>Agentforce + Flow d'approbation</td></tr>
<tr><td>Unifier</td><td>Historique client et commandes (données de démo)</td><td>Data Cloud, profil unifié</td></tr>
<tr><td>Engager</td><td>Segments et parcours sous garde-fous</td><td>Marketing Cloud Journey Builder</td></tr>
<tr><td>Tracer</td><td>Journal d'audit téléchargeable</td><td>Champs Case + historique, métadonnées prêtes dans <code>salesforce/</code></td></tr>
</table>
""", unsafe_allow_html=True)

st.subheader("Les garde-fous, et où les voir dans la démo")
st.markdown("""
<div class="vc-guard">
<div class="vc-card"><h4>Pas de consentement, pas d'analyse</h4>Client « Youssef » : sa voix n'est jamais analysée,
il reste en parcours standard.</div>
<div class="vc-card"><h4>L'IA propose, l'humain décide</h4>Compensation, risque élevé, confiance faible ou conflit
voix/texte : validation obligatoire du conseiller.</div>
<div class="vc-card"><h4>Chaque score dit pourquoi</h4>Émotion, sentiment du texte, motif, règles appliquées et
raisonnement de l'agent étape par étape.</div>
<div class="vc-card"><h4>Données minimales et masquées</h4>Le LLM ne reçoit ni l'audio ni le nom du client ; e-mails,
téléphones et numéros sont masqués.</div>
<div class="vc-card"><h4>Aucune manipulation</h4>Aucune offre commerciale à un client en détresse : l'agent est
corrigé et la campagne promotionnelle est bloquée.</div>
<div class="vc-card"><h4>Tout est tracé</h4>Chaque approbation ou rejet est enregistré, avec les règles qui l'ont
motivé, et téléchargeable.</div>
</div>
""", unsafe_allow_html=True)

st.subheader("État des composants")
try:
    from huggingface_hub import try_to_load_from_cache
    e2v_ready = isinstance(try_to_load_from_cache("emotion2vec/emotion2vec_plus_large", "model.pt"), str)
except ImportError:
    e2v_ready = False
status = [
    ("Modèle vocal emotion2vec+ large", e2v_ready, "téléchargé" if e2v_ready else "absent : la console utilisera le modèle wav2vec"),
    ("Agent Claude Haiku", bool(os.getenv("CLAUDE_CODE_OAUTH_TOKEN")),
     "jeton configuré" if os.getenv("CLAUDE_CODE_OAUTH_TOKEN") else "jeton absent : réponses issues des règles"),
    ("Synchronisation Salesforce", False, "optionnelle, à activer dans la console après déploiement (voir salesforce/README.md)"),
]
for label, ok, detail in status:
    st.markdown(f'<span class="vc-pill {"vc-low" if ok else "vc-none"}">{"Prêt" if ok else "Inactif"}</span> '
                f'<b>{label}</b> <span class="vc-muted">· {detail}</span>', unsafe_allow_html=True)

st.divider()
st.caption("Kaoutar El Wahid · Élève ingénieure en Ingénierie des Données, ENSA · "
           "Historique client et commandes : données de démonstration.")
