"""Shared look for every page: brand header, step tracker, readable rule badges."""

import streamlit as st

FLAG_LABELS = {
    "NO_CONSENT_NO_ANALYSIS": ("Pas de consentement, pas d'analyse", "vc-none"),
    "NO_SALES_TO_DISTRESSED": ("Aucune offre à un client en détresse", "vc-high"),
    "COMPENSATION_REQUIRES_APPROVAL": ("Compensation soumise à validation", "vc-mid"),
    "LOW_CONFIDENCE_HUMAN_REVIEW": ("Confiance faible : revue humaine", "vc-mid"),
    "VOICE_TEXT_CONFLICT": ("Conflit voix/texte : revue humaine", "vc-mid"),
}

STEPS = ["Écouter", "Comprendre", "Recommander", "Agir"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&family=Source+Sans+3:wght@400;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText { font-family: 'Source Sans 3', system-ui, sans-serif; }
h1, h2, h3 { font-family: 'Source Serif 4', Georgia, serif !important; letter-spacing: -.01em; }
#MainMenu, footer, [data-testid="stDeployButton"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.2rem; max-width: 1250px; }

.vc-brand { background: #111317; color: #f3f1ea; border-radius: 14px; padding: 18px 24px; margin-bottom: 14px;
            display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }
.vc-brand-name { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.6rem; font-weight: 700; }
.vc-brand-tag { color: #9fd9c3; font-size: .78rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
.vc-brand-page { color: #c9ccd2; font-size: .95rem; }

.vc-steps { display: flex; gap: 8px; margin: 4px 0 16px; flex-wrap: wrap; }
.vc-stepper { flex: 1; min-width: 140px; border-radius: 10px; padding: 8px 12px; font-size: .88rem;
              background: #ffffff; border: 1px solid #e3e5e0; color: #6b6f76; }
.vc-stepper b { display: block; font-size: .72rem; letter-spacing: .06em; text-transform: uppercase; }
.vc-stepper.done { border-color: #0f8a6b; color: #0b5e49; background: #e8f5f0; }
.vc-stepper.current { border-color: #0f8a6b; background: #0f8a6b; color: #ffffff; }

.vc-pill { display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 600; font-size: .85rem;
           margin: 2px 6px 2px 0; }
.vc-high { background: #fde2df; color: #b42318; } .vc-mid { background: #fdf0d5; color: #8a6100; }
.vc-low { background: #dcf3ea; color: #0b7a5c; } .vc-none { background: #e8e8ec; color: #4a4f57; }
.vc-card { background: #ffffff; border: 1px solid #e3e5e0; border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; }
.vc-muted { opacity: .7; font-size: .85rem; }
</style>
"""


def setup(page_title: str, subtitle: str) -> None:
    """Call right after st.set_page_config on every page."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="vc-brand"><div><div class="vc-brand-tag">Salesforce × Responsible AI × Marketing Automation'
                f'</div><div class="vc-brand-name">VoiceCare 360</div></div>'
                f'<div class="vc-brand-page"><b>{page_title}</b><br>{subtitle}</div></div>', unsafe_allow_html=True)


def stepper(current: int) -> None:
    """current: index of the step in progress (0-3); 4 means all done."""
    cells = []
    for i, label in enumerate(STEPS):
        state = "done" if i < current else "current" if i == current else ""
        cells.append(f'<div class="vc-stepper {state}"><b>Étape {i + 1}</b>{label}</div>')
    st.markdown(f'<div class="vc-steps">{"".join(cells)}</div>', unsafe_allow_html=True)


def flag_badges(flags: list[str]) -> str:
    return "".join(f'<span class="vc-pill {FLAG_LABELS.get(f, (f, "vc-none"))[1]}">'
                   f'{FLAG_LABELS.get(f, (f, "vc-none"))[0]}</span>' for f in flags)
