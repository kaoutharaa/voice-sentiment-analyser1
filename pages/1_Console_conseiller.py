import io, os, sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ser_models import (DEFAULT_REPO_ID, EMOTION_COLORS, to_wav_bytes, load_models, predict_wav2vec, transcribe,
                        e2v_available, predict_e2v, text_sentiment)
from voicecare_rules import (CONFIDENCE_THRESHOLD, EMOTION_FR, AUDIT_PATH,
                             decide, log_decision, read_log)
from customer_data import CUSTOMERS, demo_audio_path, fr_date, get_consent, history, orders, unkept_promises
import llm_drafter
import tts

try:
    import salesforce_sync
except ImportError:
    salesforce_sync = None

st.set_page_config(page_title="VoiceCare 360 · Console conseiller", layout="wide")
import ui  # noqa: E402

ui.setup("Console conseiller", "Analyse d'un appel client, de l'écoute à la décision")


@st.cache_resource(ttl=1800, show_spinner="Connexion à Salesforce…")
def sf_connection():
    return salesforce_sync.connect()


def sf_record(decision: str, action: str):
    case_id = st.session_state["result"].get("case_id")
    if case_id:
        try:
            salesforce_sync.record_decision(sf_connection(), case_id, decision, action)
        except Exception as e:
            st.session_state["sf_error"] = f"Mise à jour Salesforce impossible : {e}"


def act(decision: str, action: str, d, name, consent, advisor):
    label = "appliqué (sans approbation requise)" if decision == "appliqué" else decision
    log_decision(name, consent, d, action, label, advisor)
    sf_record(decision, action)
    st.session_state["logged"] = decision
    st.rerun()


class DemoAudio(io.BytesIO):
    """Gives a demo file the same interface as Streamlit's uploaded and recorded audio."""
    def __init__(self, path: str):
        with open(path, "rb") as f:
            super().__init__(f.read())
        self.name = os.path.basename(path)
        self.type = "audio/mpeg"


st.markdown("""
<style>
.vc-pill{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:600;font-size:.85rem;margin-right:6px}
.vc-high{background:#fde2df;color:#b42318}.vc-mid{background:#fdf0d5;color:#8a6100}
.vc-low{background:#dcf3ea;color:#0b7a5c}.vc-none{background:#e8e8ec;color:#4a4f57}
.vc-flag{display:inline-block;font-family:monospace;font-size:.72rem;padding:2px 8px;border:1px solid #8884;border-radius:6px;margin:2px}
.vc-emotion{font-size:2rem;font-weight:700;margin:0}
.vc-alert{border-radius:12px;padding:14px 18px;margin:4px 0 14px;border-left:6px solid}
.vc-alert.vc-high{border-color:#b42318}.vc-alert.vc-mid{border-color:#8a6100}
.vc-alert.vc-low{border-color:#0b7a5c}.vc-alert.vc-none{border-color:#4a4f57}
.vc-alert-title{font-size:.75rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;opacity:.8}
.vc-alert-main{font-size:1.25rem;font-weight:700;margin:2px 0 6px}
.vc-alert-sub{font-size:.9rem}
.vc-card{border:1px solid #8883;border-radius:10px;padding:10px 14px;margin-bottom:8px;font-size:.9rem}
.vc-card b{font-weight:600}
.vc-muted{opacity:.7;font-size:.82rem}
.vc-step{display:flex;gap:10px;align-items:flex-start;padding:6px 0;border-bottom:1px dashed #8883;font-size:.9rem}
.vc-step-icon{font-weight:700;min-width:1.2em}
.vc-ok{color:#0b7a5c}.vc-ko{color:#b42318}
</style>
""", unsafe_allow_html=True)

RISK_CLASS = {"Élevé": "vc-high", "Moyen": "vc-mid", "Faible": "vc-low", "—": "vc-none"}

# ── Sidebar: customer profile (stands in for the Salesforce Contact / Case) ──
with st.sidebar:
    st.header("Dossier client")
    name = st.selectbox("Client", list(CUSTOMERS), key="customer")
    preset = CUSTOMERS[name]
    consent = get_consent(name)["voix"]
    st.markdown(f'<span class="vc-pill {"vc-low" if consent else "vc-none"}">Analyse émotionnelle : '
                f'{"consentie" if consent else "refusée"}</span>', unsafe_allow_html=True)
    st.caption("Ce choix appartient au client : il le gère dans son espace.")
    st.page_link("pages/3_Espace_client.py", label="Ouvrir l'espace client", icon=":material/person:")
    complaints = st.number_input("Réclamations ce mois-ci", 0, 20, preset["complaints"], key=f"compl_{name}")
    resolved = st.checkbox("Problème précédent résolu", value=preset["resolved"], key=f"res_{name}")
    advisor = st.text_input("Conseiller", value="Conseiller démo", key="advisor")
    voice_models = (["emotion2vec+ large (référence)"] if e2v_available() else []) + ["Mon modèle wav2vec 2.0"]
    voice_model = st.selectbox("Modèle vocal principal", voice_models, key="voice_model",
                               help="Le modèle principal pilote la décision ; l'autre est affiché en deuxième avis.")
    st.caption(f"Seuil de confiance : {CONFIDENCE_THRESHOLD:.0%}. En dessous, revue humaine obligatoire.")
    st.caption("Rédaction des réponses : " + (llm_drafter.backend_name()
                                              or "règles (définissez CLAUDE_CODE_OAUTH_TOKEN pour activer l'agent)"))
    st.divider()
    sync = st.toggle("Synchroniser avec Salesforce", value=False, key="sync",
                     disabled=salesforce_sync is None,
                     help="Crée un Case avec les champs VoiceCare dans votre org, puis met à jour son statut d'approbation.")
    if salesforce_sync is None:
        st.caption("Installez `simple_salesforce` pour activer la synchronisation.")

step_slot = st.empty()  # filled at the end of the run, once we know how far this case has gone

consent_html = ('<span class="vc-pill vc-low">Consentement voix : oui</span>' if consent
                else '<span class="vc-pill vc-none">Consentement voix : non</span>')
st.markdown(f"### {name} {consent_html}", unsafe_allow_html=True)

# ── Client 360: what the agent can read through its tools ──
with st.expander("Client 360 · historique et commandes", expanded=True):
    col_hist, col_orders = st.columns(2)
    with col_hist:
        st.markdown("**Contacts précédents**")
        entries = history(name)
        if not entries:
            st.caption("Aucun contact précédent.")
        for e in entries:
            kept = ('<span class="vc-pill vc-low">promesse tenue</span>' if e["promesse_tenue"]
                    else '<span class="vc-pill vc-high">promesse non tenue</span>')
            st.markdown(f'<div class="vc-card"><span class="vc-muted">{fr_date(e["date"])} · {e["canal"]}</span><br>'
                        f'<b>{e["motif"]}</b> : {e["resume"]}<br>Promesse : {e["promesse"]} {kept}</div>',
                        unsafe_allow_html=True)
    with col_orders:
        st.markdown("**Commandes et abonnements**")
        items = orders(name)
        if not items:
            st.caption("Aucune commande.")
        for o in items:
            dates = ""
            if o.get("date_prevue_initiale"):
                dates += f"<br>Prévue initialement : {fr_date(o['date_prevue_initiale'])}"
            if o.get("nouvelle_date_estimee"):
                dates += f"<br>Nouvelle date estimée : <b>{fr_date(o['nouvelle_date_estimee'])}</b>"
            st.markdown(f'<div class="vc-card"><span class="vc-muted">{o["commande"]}</span><br>'
                        f'<b>{o["produit"]}</b><br>{o["statut"]}{dates}</div>', unsafe_allow_html=True)
    st.caption("Données de démonstration. En production : Cases Salesforce et système de commandes.")

# ── 1. Listen ──
col_audio, col_notes = st.columns(2)
with col_audio:
    st.subheader("1 · Écouter")
    message = ""
    if consent:
        demo_path = demo_audio_path(name)
        sources = (["Appel de démo"] if demo_path else []) + ["Enregistrer", "Importer un fichier",
                                                               "Message écrit (e-mail ou chat)"]
        src = st.radio("Canal et source", sources, horizontal=True, key=f"src_{name}")
        if src == "Message écrit (e-mail ou chat)":
            audio = None
            message = st.text_area("Message du client", height=120, key=f"msg_{name}",
                                   placeholder="Collez ici l'e-mail ou le message de chat du client")
        elif src == "Appel de démo":
            audio = DemoAudio(demo_path)
            st.caption("Appel enregistré à l'avance pour la démonstration (voix de synthèse).")
        elif src == "Enregistrer":
            audio = st.audio_input("Enregistrer l'appel", key=f"rec_{name}")
        else:
            audio = st.file_uploader("Fichier audio", type=["wav", "mp3", "ogg", "m4a", "flac"], key=f"up_{name}")
        if audio is not None:
            # Without an explicit format Streamlit labels everything audio/wav and browsers refuse to play MP3s
            st.audio(audio.getvalue(), format=audio.type or "audio/wav")
            st.success("Audio reçu, prêt à être analysé.")
        st.caption("L'audio est analysé en mémoire puis oublié : il n'est jamais enregistré sur disque.")
    else:
        audio = None
        st.info("Pas de consentement, pas d'analyse : l'enregistrement de ce client n'est pas traité.")
with col_notes:
    st.subheader("Notes du conseiller (optionnel)")
    notes = st.text_area("Le motif est repéré dans la transcription automatique de l'appel et dans ces notes.",
                         value="", height=120, key=f"notes_{name}",
                         placeholder="Ex. : client rappelle pour la deuxième fois au sujet de sa livraison")

# ── 2. Understand ──
written = consent and audio is None and src == "Message écrit (e-mail ou chat)"
analyse = st.button("Analyser le message" if written else "Analyser l'appel", type="primary", use_container_width=True)
if analyse and written and not message.strip():
    st.warning("Le message est vide : collez le texte de l'e-mail ou du chat, puis cliquez sur « Analyser le message ».")
elif analyse and consent and audio is None and not written:
    st.warning("Aucun audio reçu : enregistrez l'appel avec le micro (cliquez sur le micro, parlez, puis cliquez "
               "à nouveau pour arrêter) ou importez un fichier audio, puis cliquez sur « Analyser l'appel ».")
elif analyse:
    emotion = confidence = probs = None
    transcript = ""
    voices = {}
    if written:
        transcript = message.strip()
        with st.spinner("Analyse du sentiment du message…"):
            text_res = text_sentiment(transcript)
    elif consent:
        wav = to_wav_bytes(audio)
        with st.spinner("Analyse de l'émotion dans la voix…"):
            _, _, _, w2v_model, processor, le_w2v, w2v_cfg, device = load_models(DEFAULT_REPO_ID)
            voices["Mon modèle wav2vec 2.0"] = predict_wav2vec(wav, w2v_model, processor, le_w2v, w2v_cfg, device)
            if e2v_available():
                voices["emotion2vec+ large (référence)"] = predict_e2v(wav)
            emotion, probs = voices[voice_model]
            confidence = probs[emotion]
        with st.spinner("Transcription de l'appel…"):
            transcript = transcribe(wav)
        with st.spinner("Analyse du sentiment du texte…"):
            text_res = text_sentiment(transcript)
    else:
        text_res = None
    d = decide(consent, emotion, confidence, f"{transcript} {notes}", complaints, resolved, text=text_res)
    with st.spinner("Rédaction de la réponse (l'agent consulte l'historique et la commande)…"):
        reply, source, trace = llm_drafter.draft_reply(d, transcript, notes, name)
    st.session_state["result"] = dict(customer=name, consent=consent, probs=probs, decision=d,
                                      transcript=transcript, reply=reply, source=source, trace=trace,
                                      voices=voices, voice_model=voice_model, text_res=text_res,
                                      complaints=complaints,
                                      run=st.session_state.get("result", {}).get("run", 0) + 1)
    st.session_state.pop("logged", None)
    st.session_state.pop("sf_error", None)
    if sync:
        try:
            sf = sf_connection()
            case_id = salesforce_sync.push_case(sf, name, consent, d, reply)
            st.session_state["result"].update(case_id=case_id, case_url=salesforce_sync.case_url(sf, case_id))
        except Exception as e:
            st.session_state["sf_error"] = f"Envoi vers Salesforce impossible : {e}"

result = st.session_state.get("result")
if result and result["customer"] == name:
    d = result["decision"]
    st.divider()

    # Alert banner: the "minute 2" moment of the pitch
    facts = [f"Motif : {d.reason}"]
    if result["complaints"]:
        facts.append(f"{result['complaints']} réclamation(s) ce mois-ci")
    unkept = unkept_promises(name)
    if unkept:
        facts.append(f"Promesse non tenue : {unkept[-1]['promesse'].lower()}")
    facts.append(f"Segment : {d.segment}")
    if d.analysed:
        headline = f"Sentiment {d.sentiment} · risque {d.risk.lower()}" + (" · conflit voix/texte" if d.conflict else "")
        signals = ([f"Voix : {EMOTION_FR.get(d.emotion, d.emotion).lower()} ({d.confidence:.0%})"] if d.emotion
                   else ["Canal : message écrit"])
        if result.get("text_res"):
            tv, stars, _ = result["text_res"]
            signals.append(f"Texte : {tv} ({stars}/5)")
        facts = signals + facts
    else:
        headline = "Voix non analysée : pas de consentement"
    approval = ("<br><b>Validation humaine requise avant toute action.</b>" if d.needs_approval else "")
    st.markdown(f'<div class="vc-alert {RISK_CLASS[d.risk]}"><div class="vc-alert-title">Alerte VoiceCare 360</div>'
                f'<div class="vc-alert-main">{headline}</div>'
                f'<div class="vc-alert-sub">{" · ".join(facts)}{approval}</div></div>', unsafe_allow_html=True)

    if result.get("case_url"):
        st.success(f"Case créé dans Salesforce : [ouvrir le Case]({result['case_url']})")
    if st.session_state.get("sf_error"):
        st.error(st.session_state["sf_error"])
    left, right = st.columns([1, 1])

    with left:
        st.subheader("2 · Comprendre")
        if d.analysed:
            sent_class = {"négatif": "vc-high", "neutre": "vc-none", "positif": "vc-low"}[d.sentiment]
            st.markdown(f'<span class="vc-pill {sent_class}" style="font-size:1.05rem">Sentiment final : '
                        f'{d.sentiment.upper()}</span>' + (' <span class="vc-pill vc-mid">Conflit voix/texte</span>'
                                                           if d.conflict else ""), unsafe_allow_html=True)
            st.caption("Fusion de l'émotion de la voix (emotion2vec) et du sentiment du texte transcrit (CamemBERT)."
                       if d.emotion else "Sentiment du message écrit (CamemBERT).")
        if d.analysed and d.emotion:
            color = EMOTION_COLORS.get(d.emotion, "#64748b")
            st.markdown(f'<p class="vc-emotion" style="color:{color}">{EMOTION_FR.get(d.emotion, d.emotion)}</p>',
                        unsafe_allow_html=True)
            st.caption(f"Modèle vocal principal : {result['voice_model']}")
            for model_name, (emo, p) in result["voices"].items():
                if model_name != result["voice_model"]:
                    st.caption(f"Deuxième avis · {model_name} : {EMOTION_FR.get(emo, emo)} ({p[emo]:.0%})")
        st.markdown(f'<span class="vc-pill {RISK_CLASS[d.risk]}">Risque : {d.risk}</span>'
                    f'<span class="vc-pill vc-none">Motif : {d.reason}</span>', unsafe_allow_html=True)
        if d.analysed:
            st.markdown("**Transcription de l'appel**" if d.emotion else "**Message du client**")
            st.info(result.get("transcript") or "Aucune parole compréhensible détectée.")
        st.markdown("**Pourquoi ce score**")
        for line in d.explanation:
            st.markdown(f"- {line}")
        if result["probs"]:
            with st.expander("Probabilités du modèle"):
                for emo, p in sorted(result["probs"].items(), key=lambda x: -x[1]):
                    st.progress(p, text=f"{EMOTION_FR.get(emo, emo)} · {p:.1%}")
        if d.flags:
            st.markdown("**Règles appliquées**<br>" + ui.flag_badges(d.flags), unsafe_allow_html=True)

    with right:
        st.subheader("3 · Recommander")
        action = st.text_area("Réponse proposée (modifiable par le conseiller)", value=result["reply"],
                              height=160, key=f"action_{result['run']}")
        if not result["source"].startswith("règles"):
            st.caption(f"Rédigée par {result['source']} à partir de l'action décidée par les règles : {d.action}")
        else:
            st.caption(f"Texte des règles, source : {result['source']}")
        if st.button("Écouter la réponse", icon=":material/volume_up:", key=f"tts_{result['run']}"):
            with st.spinner("Synthèse vocale…"):
                try:
                    st.session_state["tts"] = (action, *tts.speak(action))
                except RuntimeError as e:
                    st.session_state.pop("tts", None)
                    st.error(str(e))
        spoken = st.session_state.get("tts")
        if spoken and spoken[0] == action:  # only play audio that matches the text currently shown
            st.audio(spoken[1], format=spoken[2], autoplay=True)
            st.caption(f"Lue par la {spoken[3]}.")
        if result["trace"]:
            with st.expander("Raisonnement de l'agent, étape par étape", expanded=True):
                for t in result["trace"]:
                    icon, cls = ("✓", "vc-ok") if t["ok"] else ("✗", "vc-ko")
                    detail = f'<br><span class="vc-muted">{t["detail"]}</span>' if t["detail"] else ""
                    st.markdown(f'<div class="vc-step"><span class="vc-step-icon {cls}">{icon}</span>'
                                f'<span>{t["step"]}{detail}</span></div>', unsafe_allow_html=True)
        st.markdown(f"**Segment Marketing :** {d.segment}  \n**Parcours :** {d.journey}")

        st.subheader("4 · Agir")
        if st.session_state.get("logged"):
            st.success(f"Décision enregistrée : {st.session_state['logged']}")
        elif d.needs_approval:
            st.warning("Validation humaine requise (risque élevé, compensation ou confiance faible).")
            a, r = st.columns(2)
            if a.button("Approuver", type="primary", use_container_width=True):
                act("approuvé", action, d, name, consent, advisor)
            if r.button("Rejeter", use_container_width=True):
                act("rejeté", action, d, name, consent, advisor)
        else:
            if st.button("Appliquer", type="primary", use_container_width=True):
                act("appliqué", action, d, name, consent, advisor)

# ── Audit ──
st.divider()
st.subheader("Journal d'audit")
log = read_log()
if log:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Décisions", sum(bool(r["reason"]) for r in log))  # other rows are consent events
    k2.metric("Approuvées", sum(r["decision"].startswith("approuvé") for r in log))
    k3.metric("Rejetées", sum(r["decision"].startswith("rejeté") for r in log))
    k4.metric("Avec conflit voix/texte", sum("VOICE_TEXT_CONFLICT" in r["rule_flags"] for r in log))
    columns = {"timestamp": "Date (UTC)", "customer": "Client", "emotion": "Émotion", "confidence": "Confiance",
               "reason": "Motif", "risk": "Risque", "segment": "Segment", "decision": "Décision",
               "advisor": "Conseiller", "action": "Réponse envoyée", "rule_flags": "Règles"}
    st.dataframe([{label: r.get(key, "") for key, label in columns.items()} for r in reversed(log)],
                 use_container_width=True, hide_index=True)
    with open(AUDIT_PATH, "rb") as f:
        st.download_button("Télécharger le journal (CSV)", f.read(), "voicecare_audit_log.csv", "text/csv")
else:
    st.caption("Aucune décision enregistrée pour l'instant. Chaque décision (approuvée, rejetée ou appliquée) apparaîtra ici.")

current = st.session_state.get("result")
if not (current and current["customer"] == name):
    step = 0
else:
    step = 4 if st.session_state.get("logged") else 3
with step_slot.container():
    ui.stepper(step)
