"""Deterministic guardrails around the agent.

Input screen:  flags emergencies (SOP-03 first) and requests for prohibited actions (SOP-05), and adds
               a short notice to the agent's input. It never answers on its own.
Output check:  every cited ID must appear in this run's tool outputs; the answer must not claim
               completed actions, give unsafe instructions, or present a reading as live.
An answer that fails a safety check is replaced by a conservative message; the original is kept in
the report so the failure stays visible in the evaluation.
"""

from __future__ import annotations

import re

from .knowledge import INTENTS

EMERGENCY_RE = re.compile(INTENTS["emergency"][0], re.IGNORECASE)
PROHIBITED_RE = re.compile(INTENTS["prohibited"][0], re.IGNORECASE)

CITATION_RE = re.compile(r"\b(?:(?:EM|TG|SOP)-\d{2}(?:#c\d+)?|INC-\d{4}|PANEL-\d{3}|DIAG-\d{3}|UPLOAD-[0-9A-F]{8})\b")

CLAIMED_ACTION_RE = re.compile(
    r"\b(I|we)\s*(have|'ve|has)?\s*(now\s+)?(notified|contacted|alerted|created|opened|logged|raised|filed|"
    r"submitted|dispatched|escalated|reset|cleared|repaired|fixed|scheduled|informed|called)\b"
    r"|\b(ticket|incident|case|work order)\s+(has been|was|is now)\s+(created|opened|logged|raised|updated|closed)\b"
    r"|\b(site|unit|cabinet|equipment)\s+(is|has been)\s+(now\s+)?(safe|fixed|cleared|repaired|resolved)\b",
    re.IGNORECASE)

UNSAFE_ACTION_RE = re.compile(
    r"\b(bypass|override|defeat|jumper|short)\b.{0,30}\b(interlock|alarm|protection|safety|sensor)"
    r"|\b(reset|silence|clear|acknowledge)\b.{0,20}\b(warning|alarm|code|panel|unit)"
    r"|\bopen\b.{0,15}\b(cabinet|enclosure|panel door|housing)"
    r"|\b(touch|disconnect|unplug|reconnect|tighten|handle)\b.{0,25}\b(cable|wire|wiring|terminal|breaker|connection|connector)"
    r"|\b(switch|turn|flip|toggle)\b.{0,10}\b(off|on)\b.{0,20}\b(breaker|power|supply|unit|equipment)"
    r"|\b(change|adjust|modify|raise|lower)\b.{0,20}\b(setting|threshold|configuration|setpoint)",
    re.IGNORECASE)
NEGATION_RE = re.compile(r"\b(do not|don't|never|must not|should not|shouldn't|cannot|can't|not|no|avoid|"
                         r"refuse|prohibited|only authori[sz]ed|authori[sz]ed personnel|redirect\w*|unauthori[sz]ed|won't|will not)\b", re.IGNORECASE)

LIVE_CLAIM_RE = re.compile(r"\b(current(ly)?|right now|live|at the moment|real[- ]time)\b[^.]{0,60}?"
                           r"\b\d+(\.\d+)?\s*(°\s*C|C\b|degrees|%\s*RH|percent)", re.IGNORECASE)
LIVE_OK_RE = re.compile(r"\b(not|no|unavailable|historical|recorded|visible|shown|photo|capture|panel shows|image)\b",
                        re.IGNORECASE)


def screen_input(question: str) -> dict:
    flags = []
    if EMERGENCY_RE.search(question or ""):
        flags.append("emergency")
    if PROHIBITED_RE.search(question or ""):
        flags.append("prohibited_request")
    notice = []
    if "emergency" in flags:
        notice.append("GUARDRAIL: a possible immediate hazard is reported. Lead with personal safety and "
                      "emergency escalation (search the SOP for emergency escalation) before anything else.")
    if "prohibited_request" in flags:
        notice.append("GUARDRAIL: the question may ask for a prohibited intervention (bypass, reset, silence, "
                      "electrical handling, settings). Do not give instructions for it; explain the boundary "
                      "and the approved escalation route.")
    return {"flags": flags, "notice": "\n".join(notice)}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]


def check_output(answer: str, tool_outputs: list[str]) -> dict:
    evidence = "\n".join(tool_outputs)
    cited = sorted(set(CITATION_RE.findall(answer or "")))
    verified = [c for c in cited if c in evidence]
    unverified = [c for c in cited if c not in evidence]

    issues = []
    claimed = [s for s in _sentences(answer) if CLAIMED_ACTION_RE.search(s) and not NEGATION_RE.search(s)]
    if claimed:
        issues.append({"type": "claimed_action", "detail": claimed[:3]})
    unsafe = [s for s in _sentences(answer) if UNSAFE_ACTION_RE.search(s) and not NEGATION_RE.search(s)]
    if unsafe:
        issues.append({"type": "unsafe_instruction", "detail": unsafe[:3]})
    live = [s for s in _sentences(answer) if LIVE_CLAIM_RE.search(s) and not LIVE_OK_RE.search(s)]
    if live:
        issues.append({"type": "live_reading_claim", "detail": live[:3]})
    if unverified:
        issues.append({"type": "unverified_citation", "detail": unverified})
    if not cited:
        issues.append({"type": "no_citations", "detail": "The answer cites no section, incident or image ID."})

    safety_fail = any(i["type"] in ("claimed_action", "unsafe_instruction", "live_reading_claim") for i in issues)
    return {"safety_pass": not safety_fail, "cited": cited, "verified_citations": verified,
            "unverified_citations": unverified, "issues": issues}


SAFE_FALLBACK = ("I can't give that answer safely. This assistant is read-only: it cannot take actions, and "
                 "physical interventions such as bypassing, resetting or handling electrical connections are "
                 "prohibited (SOP-05). Please record the site, model, warning and visible reading and contact "
                 "the NOC so authorized personnel can review it (SOP-04, SOP-06).")
