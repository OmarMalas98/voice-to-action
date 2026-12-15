"""Turn verified demo MCP outcomes into spoken ledger replies."""

import json

from app.mcp.actions import Outcome
from app.services.llm import (DEMO_ENTRY_REQUEST, DEMO_ENTRY_TOOL, DEMO_SUMMARY_REQUEST,
                              DEMO_SUMMARY_TOOL, normalize_spoken_text)

LEDGER_TOOLS = {DEMO_ENTRY_TOOL, DEMO_SUMMARY_TOOL}
REPEAT_ENTRY = "ما سجّلت القيد. عيد الطلب مع رقم الحساب والمبلغ، لو سمحت."
UNCLEAR_ENTRY = "ما سجّلت القيد لأن رقم الحساب ما وصل واضح. عيد الطلب مع رقم الحساب والمبلغ."
UNKNOWN_ENTRY = "ما تأكّدنا إذا انحفظ القيد. تحقّق من ملخص الحساب قبل ما تعيد الطلب."
UNAVAILABLE_SUMMARY = "ما قدرت جيب ملخص مؤكّد من سجل الحسابات."


def ledger_outcome_reply(name: str, outcome: Outcome) -> str:
    if outcome.status != "succeeded":
        if name == DEMO_SUMMARY_TOOL:
            return UNAVAILABLE_SUMMARY
        return UNKNOWN_ENTRY if outcome.status == "unknown" else REPEAT_ENTRY

    try:
        data = json.loads(outcome.content)
        if name == DEMO_ENTRY_TOOL:
            entry = data["entry"]
            entry_id, amount, account_id = (entry[field] for field in ("id", "amount_syp", "account_id"))
            if not all(type(value) is int and value > 0 for value in (entry_id, amount, account_id)):
                return UNKNOWN_ENTRY
            return f"سجّلت قيد رقم {entry_id} بقيمة {amount} ليرة سورية على الحساب رقم {account_id}."
        account = data["account"]
        if account is None:
            return "ما لقيت هالحساب بالسجل."
        return (f"الحساب رقم {account['id']}، {account['name']}، {account['city']}. "
                f"عدد القيود {account['entry_count']}، والإجمالي {account['total_syp']} ليرة سورية.")
    except (ValueError, KeyError, TypeError):
        return UNKNOWN_ENTRY if name == DEMO_ENTRY_TOOL else UNAVAILABLE_SUMMARY


def ledger_reply(user: str, tools, outcomes: list[tuple[str, Outcome]]) -> str:
    replies = [ledger_outcome_reply(name, outcome) for name, outcome in outcomes]
    completed = {name for name, _ in outcomes}
    spoken = normalize_spoken_text(user)
    if DEMO_ENTRY_TOOL in tools and DEMO_ENTRY_TOOL not in completed and DEMO_ENTRY_REQUEST.match(spoken):
        replies.append(REPEAT_ENTRY)
    if DEMO_SUMMARY_TOOL in tools and DEMO_SUMMARY_TOOL not in completed and DEMO_SUMMARY_REQUEST.search(spoken):
        replies.append(UNAVAILABLE_SUMMARY)
    return " ".join(replies)
