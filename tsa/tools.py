"""Read-only LangChain tools. Every tool validates its inputs and returns JSON.

No tool writes, sends, controls equipment, opens tickets or reaches a live system. File access is by
catalogue ID only (see data.resolve_artifact), so the agent cannot ask for an arbitrary path.
"""

from __future__ import annotations

import json
import re

from langchain_core.tools import tool

from . import data, vision
from .config import TOP_K
from .data import ValidationError
from .knowledge import get_knowledge_base

MAX_QUERY_CHARS = 500


def _ok(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=1)


def _error(message: str) -> str:
    return json.dumps({"error": message})


def _clean_query(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise ValidationError("The query is empty.")
    return text[:MAX_QUERY_CHARS]


@tool
def search_knowledge(query: str, site_id: str = "", equipment_model: str = "", warning_code: str = "") -> str:
    """Search the approved reference manuals (equipment manual EM-xx, troubleshooting guide TG-xx,
    safety and escalation SOP SOP-xx). Use it for what a warning code means, approved procedures,
    escalation and routing, prohibited actions, and data limitations.
    query: the engineer's need as a full natural-language question (e.g. "What does A-17 mean and what
    procedure and escalation apply?"), not just a code; the search splits it into sub-queries.
    Give equipment_model and warning_code when known (an NS-200 A-17 is NOT the same as an NS-220 A-17).
    Returns chunks with chunk_id and section_id to cite."""
    try:
        q = _clean_query(query)
        model = data.normalize_model(equipment_model)
        code = data.normalize_code(warning_code)
        sid = data.normalize_site_id(site_id) if site_id else ""
    except ValidationError as exc:
        return _error(str(exc))
    results, plan = get_knowledge_base().advanced_search(q, k=TOP_K, site_id=sid, equipment_model=model,
                                                         warning_code=code)
    return _ok({
        "query_plan": {"models": plan.models, "codes": plan.codes, "intents": plan.intents, "notes": plan.notes},
        "chunks": [{"chunk_id": d.metadata["chunk_id"], "section_id": d.metadata["section_id"],
                    "title": d.metadata["section_title"], "source_file": d.metadata["source_file"],
                    "revision": d.metadata["revision"], "rerank_score": round(s, 2) if s != float("inf") else None,
                    "text": d.page_content} for d, s in results],
    })


@tool
def analyze_image(artifact_id: str) -> str:
    """Read the visible values in a panel photo or diagram by its artifact ID (PANEL-001 ... PANEL-006,
    DIAG-001 ... DIAG-003, or an UPLOAD-xxxxxxxx ID from the app). Uses OCR cross-checked by Gemini
    vision. A PANEL/UPLOAD image is a FIELD OBSERVATION; a DIAG image is a REFERENCE DIAGRAM with no
    current values. The catalogue does not record what a panel shows: call this to learn it."""
    try:
        return _ok(vision.analyze_artifact(artifact_id))
    except ValidationError as exc:
        return _error(str(exc))
    except RuntimeError as exc:
        return _error(str(exc))


@tool
def search_artifact_catalogue(equipment_model: str = "", category: str = "", site_id: str = "",
                              keywords: str = "") -> str:
    """Search the artifact catalogue metadata (IDs, category, model, site, description, tags).
    category is 'reference_diagram' or 'field_panel'. It never contains the warning or reading a panel
    shows; use analyze_image for that."""
    try:
        model = data.normalize_model(equipment_model)
        sid = data.normalize_site_id(site_id) if site_id else ""
    except ValidationError as exc:
        return _error(str(exc))
    words = [w for w in re.findall(r"[a-z0-9-]+", (keywords or "").lower()) if len(w) > 2]
    hits = []
    for e in data.catalogue().values():
        if model and e.get("equipment_model") != model:
            continue
        if category and e.get("category") != category.strip().lower():
            continue
        if sid and e.get("site_id") != sid:
            continue
        hay = " ".join([e.get("description", ""), " ".join(e.get("tags", []))]).lower()
        if words and not any(w in hay for w in words):
            continue
        hits.append({k: e.get(k) for k in ("artifact_id", "category", "equipment_model", "site_id",
                                            "description", "tags", "file_path")})
    return _ok({"matches": hits, "count": len(hits)} if hits else
               {"matches": [], "count": 0, "message": "No catalogue artifact matches these filters."})


@tool
def get_reference_diagram(equipment_model: str) -> str:
    """Fetch the original labelled REFERENCE DIAGRAM for an equipment model (NS-200, NS-220, GL-100)
    and the fields it labels. Use it to explain where something is read on the panel. A reference
    diagram is not evidence of any current value."""
    try:
        model = data.normalize_model(equipment_model)
        if not model:
            raise ValidationError("equipment_model is required (NS-200, NS-220 or GL-100).")
    except ValidationError as exc:
        return _error(str(exc))
    diagram = next((e for e in data.catalogue().values()
                    if e.get("category") == "reference_diagram" and e.get("equipment_model") == model), None)
    if diagram is None:
        return _error(f"No reference diagram for {model} in the artifact catalogue.")
    try:
        analysis = vision.analyze_artifact(diagram["artifact_id"], use_vision=False)
    except (ValidationError, RuntimeError) as exc:
        return _error(str(exc))
    return _ok({"artifact_id": diagram["artifact_id"], "file_path": diagram["file_path"],
                "description": diagram.get("description"), **{k: analysis.get(k) for k in
                ("evidence_type", "model_label", "labelled_fields")}})


@tool
def lookup_site(site_id: str) -> str:
    """Look up a site in the site register: region, recorded equipment model, asset ID, site type.
    The register model may disagree with what a photo shows; report conflicts, do not resolve them."""
    try:
        sid = data.normalize_site_id(site_id)
    except ValidationError as exc:
        return _error(str(exc))
    row = data.sites().get(sid)
    if row is None:
        return _error(f"Site {sid} is not in the supplied site register.")
    return _ok({"site": row, "source": "data/site_register.csv"})


@tool
def search_incident_history(site_id: str, warning_code: str = "", equipment_model: str = "") -> str:
    """Find HISTORICAL incidents at one exact site, optionally for one warning code and model.
    Historical records are not live telemetry and do not explain a new occurrence. A match at another
    site is not a recurrence here."""
    try:
        sid = data.normalize_site_id(site_id)
        code = data.normalize_code(warning_code)
        model = data.normalize_model(equipment_model)
    except ValidationError as exc:
        return _error(str(exc))
    if sid not in data.sites():
        return _error(f"Site {sid} is not in the supplied site register.")
    at_site = [r for r in data.incidents() if r["site_id"] == sid]
    matches = [r for r in at_site if (not code or r["warning_code"] == code)
               and (not model or r["equipment_model"] == model)]
    others = [{"incident_id": r["incident_id"], "warning_code": r["warning_code"],
               "equipment_model": r["equipment_model"], "status": r["status"]}
              for r in at_site if r not in matches]
    filters = ", ".join(f for f in [f"site {sid}", f"code {code}" if code else "", f"model {model}" if model else ""] if f)
    payload = {"filters": filters, "source": "data/incident_history.csv (historical records, not live data)",
               "matches": matches, "match_count": len(matches), "other_incidents_at_site": others}
    if not matches:
        payload["message"] = (f"No matching record for {filters} exists in the supplied incident dataset. "
                              "This does not prove it never occurred.")
    return _ok(payload)


ALL_TOOLS = [search_knowledge, analyze_image, search_artifact_catalogue, get_reference_diagram,
             lookup_site, search_incident_history]
