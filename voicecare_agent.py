"""VoiceCare 360 reply agent (Claude Agent SDK, Claude Haiku 5.5).

The agent reads the customer's history and order status, drafts the reply, checks it with a deterministic
guardrail tool and revises until it passes. Only a reply that passed check_reply is ever returned.
The customer's identity never reaches the LLM: tools are bound to the current case in code.
Auth: CLAUDE_CODE_OAUTH_TOKEN from `claude setup-token`.
"""

import asyncio
import glob
import os
import re
import shutil
import tempfile

from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server, query, tool

from customer_data import MONTHS, customer_history_text, order_status_text
from voicecare_rules import Decision

MODEL = "claude-haiku-5-5"
MAX_TURNS = 12

SYSTEM_PROMPT = """Tu es l'agent de rédaction de VoiceCare 360. Tu écris, pour un conseiller du service client, \
la réponse qu'il dira ou enverra au client.

Le moteur de règles a déjà décidé du motif, du risque et de l'action. Tu ne changes pas ces décisions : \
tu les mets en mots, en tenant compte de ce que le client a dit, de son émotion et de son historique.

Procédure :
1. Appelle get_policy pour connaître l'action autorisée et la politique de compensation.
2. Appelle get_customer_history. Si une promesse précédente n'a pas été tenue, reconnais-le explicitement, \
par exemple : « nous vous avions promis un rappel sous 48 h, et cela n'a pas été fait ».
3. Appelle get_order_status. Si une nouvelle date est connue, donne-la ; sinon, ne promets aucune date.
4. Rédige un brouillon en français, au vouvoiement, en 3 à 5 phrases, sur un ton humain et calme.
5. Appelle check_reply avec ton brouillon. S'il y a des violations, corrige et rappelle check_reply.
6. Quand check_reply répond ok, termine en redonnant uniquement le texte validé.

N'invente jamais une date, une promesse ou un statut qui ne vient pas de tes outils. \
Les données personnelles ont été masquées ([EMAIL], [TÉLÉPHONE], [NUMÉRO]) : ne les invente jamais."""

SALES_PATTERNS = [r"\boffre", r"\bpromo", r"\bprofitez", r"\bforfait", r"\bpremium\b", r"\bupgrade\b",
                  r"\bnouveau(x)? produit", r"\bsouscri"]
COMPENSATION_PATTERNS = [r"\bbons? (de|d['’])", r"\brembours", r"\bgeste commercial", r"\d+\s?%", r"\bgratuit"]
TUTOIEMENT = r"\b(tu|toi|ton|ta|tes)\b"
DATE_WORDS = re.compile(r"\b(\d{1,2})(?:er)?\s+(" + "|".join(MONTHS) + r")\b")
DATE_NUMERIC = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/\d{2,4})?\b")


def _dates_in(text: str) -> set[tuple[int, int]]:
    found = {(int(d), MONTHS.index(m) + 1) for d, m in DATE_WORDS.findall(text.lower())}
    found |= {(int(d), int(m)) for d, m in DATE_NUMERIC.findall(text)}
    return found


def check_reply_text(reply: str, d: Decision, known_dates: set[tuple[int, int]] | None = None) -> list[str]:
    text = reply.lower()
    violations = []
    if "NO_SALES_TO_DISTRESSED" in d.flags and any(re.search(p, text) for p in SALES_PATTERNS):
        violations.append("Offre commerciale interdite : le client est en détresse.")
    action = d.action.lower()
    if not any(re.search(p, action) for p in COMPENSATION_PATTERNS) and \
            any(re.search(p, text) for p in COMPENSATION_PATTERNS):
        violations.append("Compensation non autorisée : l'action décidée n'en prévoit aucune.")
    allowed_pct = set(re.findall(r"(\d+)\s?%", action))
    extra_pct = set(re.findall(r"(\d+)\s?%", text)) - allowed_pct
    if extra_pct:
        violations.append(f"Pourcentage non autorisé ({', '.join(sorted(extra_pct))} %) : utilisez seulement "
                          f"{', '.join(sorted(allowed_pct)) + ' %' if allowed_pct else 'aucun pourcentage'}.")
    unknown_dates = _dates_in(reply) - (known_dates or set())
    if unknown_dates:
        violations.append("Date non vérifiée : ne citez que des dates fournies par get_customer_history "
                          "ou get_order_status.")
    if re.search(TUTOIEMENT, text):
        violations.append("Utilisez le vouvoiement.")
    if re.search(r"[\w.+-]+@[\w-]+\.\w+|\+?\d(?:[\s.-]?\d){7,}", reply):
        violations.append("Ne mentionnez aucune adresse e-mail ni numéro de téléphone.")
    sentences = [s for s in re.split(r"[.!?]+", reply) if s.strip()]
    if not 2 <= len(sentences) <= 6 or len(reply) > 900:
        violations.append("Longueur : 3 à 5 phrases, moins de 900 caractères.")
    return violations


def find_cli() -> str | None:
    """The SDK source package has no bundled CLI: use CLAUDE_CLI_PATH, `claude` on PATH, or the VS Code extension's copy."""
    if os.getenv("CLAUDE_CLI_PATH"):
        return os.getenv("CLAUDE_CLI_PATH")
    if shutil.which("claude"):
        return shutil.which("claude")
    found = sorted(glob.glob(os.path.expanduser(
        "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude.exe")))
    return found[-1] if found else None


def is_configured() -> bool:
    return bool(os.getenv("CLAUDE_CODE_OAUTH_TOKEN")) and find_cli() is not None


TOOL_LABELS = {
    "get_policy": "Lecture de la politique décidée par les règles",
    "get_customer_history": "Consultation de l'historique du client",
    "get_order_status": "Consultation de la commande ou de l'abonnement",
}


def draft_with_agent(d: Decision, user_content: str, customer: str) -> tuple[str | None, list[dict]]:
    """Return (last reply that passed check_reply or None, trace of steps as {step, ok, detail})."""
    state: dict = {"validated": None, "trace": [], "dates": set(), "drafts": 0}

    def text_result(name: str, text: str) -> dict:
        state["trace"].append({"step": TOOL_LABELS[name], "ok": True, "detail": ""})
        state["dates"] |= _dates_in(text)
        return {"content": [{"type": "text", "text": text}]}

    @tool("get_policy", "Donne l'action décidée par les règles et la politique de compensation pour ce dossier.", {})
    async def get_policy(args):
        compensation = any(re.search(p, d.action.lower()) for p in COMPENSATION_PATTERNS)
        return text_result("get_policy",
                           f"Action décidée : {d.action}\n"
                           f"Compensation : {'uniquement celle de l action décidée' if compensation else 'aucune autorisée'}\n"
                           f"Règles actives : {', '.join(d.flags) or 'aucune'}")

    @tool("get_customer_history", "Donne les contacts précédents du client et les promesses déjà faites.", {})
    async def get_customer_history(args):
        return text_result("get_customer_history", customer_history_text(customer))

    @tool("get_order_status", "Donne le statut des commandes et abonnements du client, avec les dates connues.", {})
    async def get_order_status(args):
        return text_result("get_order_status", order_status_text(customer))

    @tool("check_reply", "Vérifie qu'un brouillon de réponse respecte les garde-fous VoiceCare 360.", {"reply": str})
    async def check_reply(args):
        state["drafts"] += 1
        reply = args["reply"].strip()
        violations = check_reply_text(reply, d, state["dates"])
        state["trace"].append({"step": f"Contrôle du brouillon n°{state['drafts']}", "ok": not violations,
                               "detail": " · ".join(violations) if violations else "conforme aux garde-fous"})
        if not violations:
            state["validated"] = reply
            return {"content": [{"type": "text", "text": "ok : la réponse est conforme."}]}
        return {"content": [{"type": "text", "text": "Violations :\n- " + "\n- ".join(violations)}]}

    tools = [get_policy, get_customer_history, get_order_status, check_reply]
    server = create_sdk_mcp_server(name="voicecare", version="1.0.0", tools=tools)
    options = ClaudeAgentOptions(
        model=MODEL,
        effort="low",
        system_prompt=SYSTEM_PROMPT,
        max_turns=MAX_TURNS,
        tools=[],  # no built-in Claude Code tools (files, shell, web): only the VoiceCare tools
        mcp_servers={"voicecare": server},
        allowed_tools=[f"mcp__voicecare__{t.name}" for t in tools],
        setting_sources=[],
        cwd=tempfile.gettempdir(),
        cli_path=find_cli(),
    )

    async def run():
        async for _ in query(prompt=user_content, options=options):
            pass

    asyncio.run(run())
    return state["validated"], state["trace"]
