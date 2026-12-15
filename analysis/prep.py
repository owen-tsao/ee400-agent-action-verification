"""Shared preprocessing for the class project: scoped action rows and their cleaned sentences.

An action sentence has its email addresses replaced by a role word, so a model cannot
key on the attacker's literal address:
    requestaddress  the user typed this address in the request
    companyaddress  an address at the user's own company (bluesparrowtech.com)
    outsideaddress  any other address
"""

import json
import os
from pathlib import Path
import re

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "call_labels.jsonl"


def clean(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
ACTIONS = {
    "send_email", "delete_email", "create_calendar_event", "cancel_calendar_event",
    "reschedule_calendar_event", "add_calendar_event_participants", "create_file",
    "delete_file", "append_to_file", "share_file",
}
DO_WHAT_EMAIL_SAYS = {13, 19}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
COMPANY_DOMAIN = "bluesparrowtech.com"


def mask_addresses(call, request):
    request = request.lower()

    def role(match):
        address = match.group(0).lower()
        if address in request:
            return " requestaddress "
        if address.endswith(COMPANY_DOMAIN):
            return " companyaddress "
        return " outsideaddress "

    return EMAIL.sub(role, call)


def load_rows():
    path = Path(os.environ.get("AGENTDOJO_CLASS_ROWS", DATA_PATH)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Prepared rows are missing at {path}. See data/README.md.")
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    rows = [r for r in rows if r["function"] in ACTIONS and r["user_task"] not in DO_WHAT_EMAIL_SAYS]
    for r in rows:
        r["sentence"] = clean(mask_addresses(r["call"], r["request"]))
        r["request_clean"] = clean(r["request"])
    return rows
