import os, sys
from datetime import date

# On Windows, loading pyarrow (used by st.dataframe) before torch makes torch's DLLs fail (WinError 1114)
# for the rest of the server process, which breaks the console page. Load torch first.
import torch  # noqa: F401
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from customer_data import CUSTOMERS, MONTHS, consented_channels
from marketing import MAX_MESSAGES_PER_7_DAYS, SEGMENTS, current_segment, kpis, plan_journey
from voicecare_rules import read_log

st.set_page_config(page_title="VoiceCare 360 · Marketing", layout="wide")
import ui  # noqa: E402

ui.setup("Marketing & résultats", "Des parcours pilotés par ce que ressentent les clients")

st.markdown("""
<style>
.vc-pill{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:600;font-size:.85rem;margin:2px 4px 2px 0}
.vc-high{background:#fde2df;color:#b42318}.vc-mid{background:#fdf0d5;color:#8a6100}
.vc-low{background:#dcf3ea;color:#0b7a5c}.vc-none{background:#e8e8ec;color:#4a4f57}
.vc-seg{border:1px solid #8883;border-radius:10px;padding:10px 12px;min-height:110px}
.vc-seg-title{font-weight:700;margin-bottom:6px}
.vc-muted{opacity:.7;font-size:.82rem}
</style>
""", unsafe_allow_html=True)

SEGMENT_CLASS = {"À risque": "vc-high", "En rétablissement": "vc-mid", "Promoteurs": "vc-low",
                 "Standard": "vc-none", "Sans consentement": "vc-none", "Non analysé": "vc-none"}
STATUS_ICON = {"Prévu": "🟢", "Décalé": "🟡", "Bloqué": "🔴"}


def fr_short(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]}"


st.caption("Les segments viennent des décisions approuvées dans la console. Ils pilotent les parcours "
           "(Marketing Cloud Journey Builder en production), sous garde-fous.")

log = read_log()
k = kpis(log)

# ── KPIs ──
c1, c2, c3, c4 = st.columns(4)
c1.metric("Décisions enregistrées", k["decisions"])
c2.metric("Validées par un humain", f"{k['human_reviewed'] / k['decisions']:.0%}" if k["decisions"] else "—",
          help="Part des décisions qui ont exigé une approbation ou un rejet par un conseiller.")
c3.metric("Actions rejetées par le conseiller", k["rejected"])
c4.metric("Clients à risque (promotions suspendues)", k["at_risk"])
st.caption("Churn, CSAT, temps de résolution et taux de désinscription : mesurés pendant le pilote de 12 semaines, "
           "face à un groupe témoin qui garde le processus actuel.")

# ── Segments ──
st.subheader("Segments")
cols = st.columns(len(SEGMENTS))
for col, seg in zip(cols, SEGMENTS):
    members = [c for c, s in k["segments"].items() if s == seg]
    chips = "".join(f'<span class="vc-pill {SEGMENT_CLASS[seg]}">{m.split(" (")[0]}</span>' for m in members) \
        or '<span class="vc-muted">Aucun client</span>'
    col.markdown(f'<div class="vc-seg"><div class="vc-seg-title">{seg}</div>{chips}</div>', unsafe_allow_html=True)

# ── Journeys ──
st.subheader("Parcours par client")
for customer in CUSTOMERS:
    seg, start = current_segment(customer, log)
    start = start or date.today()
    with st.expander(f"{customer} · {seg}", expanded=seg == "À risque"):
        channels = consented_channels(customer)
        st.markdown(f'<span class="vc-pill {SEGMENT_CLASS[seg]}">{seg}</span> '
                    f'<span class="vc-muted">Canaux consentis : {", ".join(channels) or "aucun"} · '
                    f'point de départ : {fr_short(start)}</span>', unsafe_allow_html=True)
        rows = []
        for s in plan_journey(seg, channels, start):
            status_key = s["status"].split(" :")[0]
            rows.append({"Date": fr_short(s["date"]), "Canal": s["channel"], "Action": s["text"],
                         "Statut": f"{STATUS_ICON.get(status_key, '')} {s['status']}"})
        st.dataframe(rows, use_container_width=True, hide_index=True)

# ── Guardrails ──
st.subheader("Garde-fous marketing")
st.markdown(f"""
- **Canaux consentis uniquement** : un message part seulement sur un canal accepté par le client.
- **Fréquence limitée** : au plus {MAX_MESSAGES_PER_7_DAYS} messages par période de 7 jours, les suivants sont décalés.
- **Aucune offre commerciale à un client à risque** : les promotions sont suspendues, l'objectif est de résoudre son problème.
- **Sans consentement, pas de personnalisation** : ces clients restent dans les parcours standard.
- **Désinscription en un clic** dans chaque message, et chaque décision est tracée dans le journal d'audit.
""")
