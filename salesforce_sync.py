"""Push VoiceCare 360 decisions to a Salesforce Case through the REST API."""

import json
import os
import shutil
import subprocess

from simple_salesforce import Salesforce

from voicecare_rules import Decision

ORG_ALIAS = os.getenv("SF_ORG_ALIAS", "voicecare")
RISK_API = {"Élevé": "High", "Moyen": "Medium", "Faible": "Low", "—": "None"}
APPROVAL_API = {"approuvé": "Approved", "rejeté": "Rejected", "appliqué": "Not Required"}


def connect() -> Salesforce:
    """Use SF_INSTANCE_URL + SF_ACCESS_TOKEN if set, otherwise the session of `sf org login web`."""
    url, token = os.getenv("SF_INSTANCE_URL"), os.getenv("SF_ACCESS_TOKEN")
    if not (url and token):
        sf_cli = shutil.which("sf")
        if not sf_cli:
            raise RuntimeError("Salesforce CLI introuvable : installez-la avec `npm install -g @salesforce/cli`.")
        out = subprocess.run([sf_cli, "org", "display", "--target-org", ORG_ALIAS, "--json"],
                             capture_output=True, text=True, timeout=60)
        result = json.loads(out.stdout or "{}").get("result") or {}
        url, token = result.get("instanceUrl"), result.get("accessToken")
        if not (url and token):
            raise RuntimeError(f"Pas de session pour l'org « {ORG_ALIAS} » : lancez `sf org login web --alias {ORG_ALIAS}`.")
    return Salesforce(instance_url=url, session_id=token)


def case_url(sf: Salesforce, case_id: str) -> str:
    return f"https://{sf.sf_instance}/lightning/r/Case/{case_id}/view"


def push_case(sf: Salesforce, customer: str, consent: bool, d: Decision, action: str) -> str:
    risk = RISK_API[d.risk]
    fields = {
        "Subject": f"VoiceCare 360 · {customer} · {d.reason}",
        "Origin": "Phone",
        "Priority": "High" if risk == "High" else "Medium" if risk == "Medium" else "Low",
        "SuppliedName": customer,
        "Description": "\n".join(d.explanation),
        "VC_Consent__c": consent,
        "VC_Emotion__c": d.emotion or "",
        "VC_Confidence__c": round(d.confidence * 100, 1) if d.confidence is not None else None,
        "VC_Risk__c": risk,
        "VC_Reason__c": d.reason,
        "VC_Segment__c": d.segment,
        "VC_Suggested_Action__c": action,
        "VC_Explanation__c": "\n".join(d.explanation),
        "VC_Rule_Flags__c": "|".join(d.flags),
        "VC_Approval_Status__c": "Pending" if d.needs_approval else "Not Required",
    }
    return sf.Case.create(fields)["id"]


def record_decision(sf: Salesforce, case_id: str, decision: str, action: str) -> None:
    sf.Case.update(case_id, {"VC_Approval_Status__c": APPROVAL_API[decision],
                             "VC_Suggested_Action__c": action})
