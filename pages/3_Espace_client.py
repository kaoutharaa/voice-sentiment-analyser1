import os, sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
st.set_page_config(page_title="VoiceCare 360 · Espace client", layout="wide")
import ui  # noqa: E402
from customer_data import CHANNELS, CUSTOMERS, get_consent, set_consent  # noqa: E402
from voicecare_rules import EMOTION_FR, erase_emotional_data, log_event, read_log  # noqa: E402

ui.setup("Espace client", "« Je veux être entendu, pas spammé » : le client garde la main sur ses données")

customer = st.selectbox("Connecté en tant que (démo)", list(CUSTOMERS), key="client_identity")
consent = get_consent(customer)

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Mes choix")
    st.markdown("**Analyse de ma voix et de mes messages**")
    st.caption("Si vous acceptez, l'émotion de vos appels et le ton de vos messages aident le conseiller à mieux vous "
               "répondre. L'audio n'est jamais conservé : seuls le résultat et un résumé sont gardés. "
               "Votre émotion ne sera jamais utilisée pour vous vendre quelque chose.")
    voice = st.toggle("J'accepte l'analyse émotionnelle", value=consent["voix"], key=f"voix_{customer}")

    st.markdown("**Canaux sur lesquels je peux être contacté**")
    channels = {c: st.checkbox(c, value=consent[c], key=f"{c}_{customer}") for c in CHANNELS}
    st.caption("Au plus 2 messages par semaine, et un lien de désinscription dans chacun.")

    if st.button("Enregistrer mes choix", type="primary", use_container_width=True):
        new = {"voix": voice} | channels
        if consent["voix"] and not voice:
            erased = erase_emotional_data(customer)
            log_event(customer, "consentement retiré", "CONSENT_WITHDRAWN")
            log_event(customer, f"données émotionnelles effacées ({erased} décision(s))", "EMOTIONAL_DATA_ERASED")
            st.session_state["client_msg"] = (f"Consentement retiré. Vos données émotionnelles ont été effacées "
                                              f"({erased} décision(s)), et vos appels ne seront plus analysés.")
        elif not consent["voix"] and voice:
            log_event(customer, "consentement donné", "CONSENT_GIVEN")
            st.session_state["client_msg"] = "Merci : vos prochains appels pourront être analysés pour mieux vous répondre."
        else:
            st.session_state["client_msg"] = "Vos choix sont enregistrés."
        if any(channels[c] != consent[c] for c in CHANNELS):
            kept = [c for c in CHANNELS if channels[c]]
            log_event(customer, f"canaux consentis : {', '.join(kept) or 'aucun'}", "CHANNELS_UPDATED")
        set_consent(customer, new)
        st.rerun()

    if st.session_state.get("client_msg"):
        st.success(st.session_state.pop("client_msg"))

with right:
    st.subheader("Ce que VoiceCare conserve sur moi")
    rows = [r for r in read_log() if r["customer"] == customer]
    decisions = [r for r in rows if r["reason"]]
    events = [r for r in rows if not r["reason"]]
    if not decisions:
        st.caption("Aucune analyse enregistrée pour l'instant.")
    for r in reversed(decisions):
        emotion = r["emotion"]
        emotion_txt = ("effacée à votre demande" if emotion == "[effacé]"
                       else EMOTION_FR.get(emotion, emotion) if emotion else "non analysée (message écrit)")
        st.markdown(f'<div class="vc-card"><span class="vc-muted">{r["timestamp"][:16].replace("T", " ")} UTC</span><br>'
                    f'<b>{r["reason"]}</b> · émotion : {emotion_txt} · décision du conseiller : {r["decision"]}<br>'
                    f'<span class="vc-muted">Réponse : {r["action"][:220]}</span></div>', unsafe_allow_html=True)
    if events:
        st.markdown("**Historique de mes choix**")
        for r in reversed(events):
            st.markdown(f'- {r["timestamp"][:16].replace("T", " ")} UTC · {r["decision"]}')
    st.caption("Conformément à la loi 09-08 et au RGPD, vous pouvez retirer votre consentement à tout moment : "
               "l'analyse s'arrête et vos données émotionnelles sont effacées.")
