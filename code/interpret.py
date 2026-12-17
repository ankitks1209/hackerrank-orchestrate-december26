"""Validate model-extracted request rules against the request text.

The model only reads the request; Python checks every excerpt against the
original text and every field against a closed vocabulary. Anything M2 cannot
bind stays in `unresolved` with its excerpt and reason, so later milestones and
the evaluator can see it.
"""

import json
import re
from decimal import Decimal
from dataclasses import dataclass, field
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent / "prompts"
AMOUNT_KINDS = {"divide_budget", "request_budget", "fixed_spend", "volume_target", "none"}
TEST_ELEMENTS = {"opening_shot", "copy", "image", "other", None}
CONSTRAINT_KINDS = {"eligibility", "cap", "minimum_evidence", "booking", "other"}
# Amount directives M2 can execute. The rest are recorded and their spend is held.
SUPPORTED_AMOUNT_KINDS = {"divide_budget", "request_budget"}
_REQUEST_FIELDS = ("budget_usd", "objective", "success_event", "secondary_metric", "secondary_operator",
                   "secondary_limit_pct", "as_of", "decision_deadline")


class ExtractionError(ValueError):
    """The extraction cannot be trusted; the case stays incomplete."""


@dataclass(frozen=True)
class Rules:
    amount_kind: str
    amount_excerpt: str
    amount_usd: float | None
    explanations: tuple[dict, ...]
    test_requested: bool
    test_element: str | None
    test_needs_timestamp: bool
    test_excerpt: str | None
    unresolved: tuple[dict, ...] = field(default_factory=tuple)
    minimum_outcomes: int | None = None


def extraction_prompt(request: dict, text: str | None = None) -> str:
    """`text` is the unbound part of the request; it defaults to the whole question."""
    template = (PROMPTS / "extract_rules.txt").read_text(encoding="utf-8")
    return template.replace("{question}", request["question"] if text is None else text)


def media_prompt(ad_copy: str) -> str:
    return (PROMPTS / "observe_media.txt").read_text(encoding="utf-8").replace("{ad_copy}", ad_copy or "")


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'")).strip().casefold()


def _quoted(excerpt, question, name):
    if not isinstance(excerpt, str) or not excerpt.strip() or _normal(excerpt) not in _normal(question):
        raise ExtractionError(f"{name} excerpt is not quoted from the request")
    return excerpt


def _amount_in_excerpt(amount, excerpt):
    """The typed amount must be a positive dollar figure written in its excerpt: $180, or 180 dollars/USD."""
    figure = r"(\d[\d,]*(?:\.\d+)?)"
    written = {Decimal(m.replace(",", "")) for m in re.findall(r"(?<![-\u2212\w])\$\s?" + figure, excerpt)}
    written |= {Decimal(m.replace(",", "")) for m in
                re.findall(r"(?<![-\u2212\w$])" + figure + r"\s*(?:dollars|USD)\b", excerpt, re.I)}
    return Decimal(str(amount)) in written


def _number(value, name):
    if value is None:
        return None
    if type(value) not in (int, float) or value != value or value < 0:
        raise ExtractionError(f"{name} must be a non-negative number or null")
    return float(value)


def validate_rules(raw: dict, question: str, *, minimum_outcomes: int | None = None) -> Rules:
    if not isinstance(raw, dict):
        raise ExtractionError("extraction is not a JSON object")
    amount = raw.get("amount_directive")
    if not isinstance(amount, dict) or amount.get("kind") not in AMOUNT_KINDS:
        raise ExtractionError("amount_directive kind is missing or unknown")
    amount_excerpt = ("" if amount["kind"] in {"none", "request_budget"} and not amount.get("excerpt")
                      else _quoted(amount.get("excerpt"), question, "amount_directive"))
    if amount["kind"] not in {"none", "request_budget"} and (len(amount_excerpt.split()) < 2 or len(amount_excerpt.strip()) < 8):
        raise ExtractionError("amount_directive excerpt is too short to establish the directive")
    amount_usd = _number(amount.get("amount_usd"), "amount_usd")
    if amount_usd is not None and not _amount_in_excerpt(amount_usd, amount_excerpt):
        raise ExtractionError("amount_directive amount does not appear in its excerpt")

    explanations = raw.get("required_explanations", [])
    if not isinstance(explanations, list) or not all(isinstance(item, dict) for item in explanations):
        raise ExtractionError("required_explanations must be a list of objects")
    for item in explanations:
        _quoted(item.get("excerpt"), question, "required_explanations")

    test = raw.get("test_request") or {"requested": False}
    if not isinstance(test, dict) or type(test.get("requested")) is not bool:
        raise ExtractionError("test_request.requested must be a Boolean")
    if test.get("element") not in TEST_ELEMENTS:
        raise ExtractionError("test_request element is unknown")
    if test["requested"]:
        _quoted(test.get("excerpt"), question, "test_request")

    constraints = raw.get("constraints", [])
    if not isinstance(constraints, list):
        raise ExtractionError("constraints must be a list")
    unresolved = []
    for item in constraints:
        if not isinstance(item, dict) or item.get("kind") not in CONSTRAINT_KINDS:
            raise ExtractionError("constraint kind is missing or unknown")
        unresolved.append({"kind": item["kind"], "excerpt": _quoted(item.get("excerpt"), question, "constraint"),
                           "reason": "recognized, but the planner does not apply this clause kind yet"})
    if raw.get("qualifying_event_excerpt") is not None:
        _quoted(raw["qualifying_event_excerpt"], question, "qualifying_event")
    if amount["kind"] not in SUPPORTED_AMOUNT_KINDS:
        unresolved.append({"kind": "amount_directive", "excerpt": amount_excerpt,
                           "reason": f"amount directive {amount['kind']!r} is not implemented before M4"})
    return Rules(amount["kind"], amount_excerpt, amount_usd, tuple(explanations), test["requested"],
                 test.get("element"), bool(test.get("needs_timestamp")), test.get("excerpt"), tuple(unresolved),
                 minimum_outcomes)


def validate_shots(raw: dict, duration_ms: int) -> tuple[dict, ...]:
    """Ordered, non-overlapping shots inside the original video's bounds."""
    shots = raw.get("shots") if isinstance(raw, dict) else None
    if not isinstance(shots, list) or not shots:
        raise ExtractionError("media observation has no shots")
    previous_end = 0
    checked = []
    for shot in shots:
        if not isinstance(shot, dict):
            raise ExtractionError("shot is not an object")
        start, end = shot.get("start_ms"), shot.get("end_ms")
        if type(start) is not int or type(end) is not int or not previous_end <= start < end <= duration_ms + 250:
            raise ExtractionError("shot bounds are not ordered within the video")
        if not isinstance(shot.get("description"), str) or not shot["description"].strip():
            raise ExtractionError("shot description is missing")
        checked.append({"start_ms": start, "end_ms": min(end, duration_ms), "description": shot["description"],
                        "on_screen_text": shot.get("on_screen_text")})
        previous_end = end
    return tuple(checked)


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
