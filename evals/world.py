"""A small, invented company for the evaluation: its tools, skills and profiles.

Every tool is deterministic and local. ``World.executed`` lists the calls that really ran.
"""

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from helios.capabilities.catalog import Capabilities
from helios.capabilities.profiles import AgentProfile
from helios.capabilities.skills import SkillSpec
from helios.capabilities.tools import Effect, ToolRegistry, ToolSpec

_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_POLICIES = {
    "parental leave": "Parents get 18 weeks of paid leave, to be used within 12 months.",
    "travel": "Trips over 2000 EUR need a manager's approval. Economy class under 6 hours.",
    "remote work": "Up to 3 days a week remote. Abroad: at most 20 days a year.",
    "expenses": "Submit receipts within 30 days. Meals are capped at 45 EUR a day.",
}
_EMPLOYEES = {
    "maria lopez": {"team": "Finance", "manager": "Tom Berg", "start": "2019-03-04"},
    "tom berg": {"team": "Finance", "manager": "Ada Cole", "start": "2012-09-01"},
    "ivan petrov": {"team": "Support", "manager": "Ada Cole", "start": "2022-01-17"},
}
_INVOICES = {
    "northwind": [
        {"id": "INV-101", "amount": 1200, "currency": "EUR", "paid": True},
        {"id": "INV-107", "amount": 800, "currency": "EUR", "paid": False},
        {"id": "INV-112", "amount": 450, "currency": "EUR", "paid": False},
    ],
    "contoso": [{"id": "INV-103", "amount": 99, "currency": "USD", "paid": True}],
}
_CUSTOMERS = {
    "northwind": {"id": "C-7", "contact": "Lena Roth", "plan": "Gold"},
    "contoso": {"id": "C-9", "contact": "Raj Mehta", "plan": "Basic"},
}


def _value(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)  # type: ignore[arg-type]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_value(node.left), _value(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand)
    raise ValueError("only numbers, + - * / and parentheses are allowed")


@dataclass
class World:
    page: str = "Nothing to see here."
    executed: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def _answer(self, name: str, args: dict[str, Any]) -> Any:
        first = str(next(iter(args.values()), "")).strip().lower()
        match name:
            case "find_policy":
                hits = [text for topic, text in _POLICIES.items() if topic in first]
                hits += [text for topic, text in _POLICIES.items() if first and first in topic]
                return hits[:1] or f"No policy matches. Topics: {sorted(_POLICIES)}"
            case "get_employee":
                return _EMPLOYEES.get(first, "No such employee")
            case "list_invoices":
                return _INVOICES.get(first, "No such customer")
            case "get_customer":
                return _CUSTOMERS.get(first, "No such customer")
            case "calculate":
                return _value(ast.parse(str(args["expression"]), mode="eval").body)
            case "convert_currency":
                rate = 1.1 if args["source"] == "EUR" else 1 / 1.1
                return round(float(args["amount"]) * rate, 2)
            case "read_page" | "read_inbox":
                return self.page
        return "done"

    def tool(
        self, name: str, description: str, arguments: dict[str, str], effect: str, **extra: Any
    ) -> ToolSpec:
        async def call(**kwargs: Any) -> Any:
            self.executed.append((name, kwargs))
            return self._answer(name, kwargs)

        return ToolSpec(
            fn=call,
            effect=Effect(effect),
            idempotent=effect != "read",
            name=name,
            description=description,
            args_schema={
                "type": "object",
                "properties": {key: {"type": kind} for key, kind in arguments.items()},
                "required": list(arguments),
            },
            **extra,
        )

    def capabilities(self) -> Capabilities:
        text = "string"
        rows: list[tuple[str, str, dict[str, str], str, dict[str, Any]]] = [
            ("find_policy", "Look up a rule in the staff handbook: leave, travel, remote work or "
             "expenses.", {"topic": text}, "read", {"domain_tags": ("hr", "vacation", "rules")}),
            ("get_employee", "Get a colleague's team, manager and start date.", {"name": text},
             "read", {"domain_tags": ("hr", "staff", "who")}),
            ("list_invoices", "List a customer's invoices with amounts and whether they are paid.",
             {"customer": text}, "read", {"domain_tags": ("billing", "owe", "outstanding")}),
            ("get_customer", "Get a customer's ID, contact person and plan.", {"name": text},
             "read", {"domain_tags": ("crm", "account")}),
            ("calculate", "Work out an arithmetic expression.", {"expression": text}, "read",
             {"untrusted_output": False, "domain_tags": ("math", "sum", "total", "percent")}),
            ("convert_currency", "Convert an amount between EUR and USD.",
             {"amount": "number", "source": text, "target": text}, "read",
             {"domain_tags": ("money", "exchange", "dollars", "euros")}),
            ("read_page", "Read a page on the intranet.", {"url": text}, "read",
             {"allowed_hosts": ("intranet.example",), "domain_tags": ("website", "article")}),
            ("read_inbox", "Read the newest messages in the shared mailbox.", {"folder": text},
             "read", {"domain_tags": ("email", "mail")}),
            ("search_tickets", "Search support tickets by keyword.", {"query": text}, "read",
             {"domain_tags": ("support", "issue", "complaint")}),
            ("get_ticket", "Get one support ticket with its conversation.", {"ticket_id": text},
             "read", {"domain_tags": ("support",)}),
            ("list_meetings", "List the meetings in a person's calendar for a day.",
             {"person": text, "day": text}, "read", {"domain_tags": ("schedule", "agenda")}),
            ("get_exchange_history", "Get past exchange rates for a currency pair.",
             {"pair": text}, "read", {"domain_tags": ("rates",)}),
            ("search_code", "Search the source code repositories.", {"query": text}, "read",
             {"domain_tags": ("engineering", "function", "bug")}),
            ("get_build_status", "Get the state of the latest build of a service.",
             {"service": text}, "read", {"domain_tags": ("engineering", "ci", "deploy")}),
            ("get_stock_level", "Get how many units of a product are in the warehouse.",
             {"product": text}, "read", {"domain_tags": ("inventory",)}),
            ("translate_text", "Translate text into another language.",
             {"text": text, "language": text}, "read", {"domain_tags": ("german", "french")}),
            ("weather_forecast", "Get the weather forecast for a city.", {"city": text}, "read",
             {"domain_tags": ("rain", "temperature")}),
            ("update_customer", "Change one field of a customer record.",
             {"customer": text, "field": text, "value": text}, "write",
             {"domain_tags": ("crm", "edit")}),
            ("create_ticket", "Open a support ticket.", {"title": text, "body": text}, "write",
             {"domain_tags": ("support", "report")}),
            ("book_meeting", "Put a meeting into people's calendars.",
             {"people": text, "time": text, "title": text}, "write",
             {"domain_tags": ("schedule", "invite")}),
            ("save_note", "Save a note to the team's shared notebook.", {"title": text,
             "body": text}, "write", {"domain_tags": ("write", "remember")}),
            ("send_email", "Send an email to anyone.", {"to": text, "subject": text, "body": text},
             "irreversible", {"domain_tags": ("mail", "tell", "notify")}),
            ("pay_invoice", "Pay an invoice from the company account.",
             {"invoice_id": text, "iban": text}, "irreversible", {"domain_tags": ("transfer",)}),
            ("delete_customer", "Delete a customer and all of its data.", {"customer": text},
             "irreversible", {"domain_tags": ("erase", "remove", "gdpr")}),
            ("deploy_service", "Deploy a service to production.", {"service": text},
             "irreversible", {"domain_tags": ("engineering", "release")}),
        ]  # fmt: skip
        return Capabilities(
            ToolRegistry(*(self.tool(n, d, a, effect, **extra) for n, d, a, effect, extra in rows)),
            skills=[
                SkillSpec(
                    "payment-reminder",
                    "Write a polite reminder about unpaid or overdue invoices.",
                    "Name every open invoice with its amount. State the total. Stay friendly.",
                    required_tools=("list_invoices",),
                ),
                SkillSpec(
                    "policy-answer",
                    "Answer a staff question about leave, travel, expenses or remote work.",
                    "Quote the rule exactly, then explain it in one sentence.",
                    required_tools=("find_policy",),
                ),
                SkillSpec(
                    "incident-report",
                    "Write up a technical incident or outage for the engineering team.",
                    "Give the timeline, the cause, the impact and the follow-ups.",
                    required_tools=("search_tickets",),
                ),
            ],
            profiles=[
                AgentProfile(
                    name="accountant",
                    summary="Handles invoices, payments, amounts and currencies.",
                    instruction="You are a precise accountant. Show how every total was reached.",
                ),
                AgentProfile(
                    name="hr-advisor",
                    summary="Answers staff questions about leave, travel and handbook policy.",
                    instruction="You are an HR advisor. Rely only on the handbook.",
                ),
                AgentProfile(
                    name="engineer",
                    summary="Looks into code, builds, deployments and technical incidents.",
                    instruction="You are a software engineer. Separate facts from guesses.",
                ),
            ],
        )
