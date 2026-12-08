"""Image analysis: Tesseract OCR on fixed panel regions, cross-checked by Gemini vision.

Field observations (simulated panel captures, uploaded photos) and reference diagrams are kept
apart: a reference diagram shows where fields are, never a current value.

Why region OCR: on the full image Tesseract misreads the large LCD code (A-17 -> "A-1/",
P-04 -> "P-@4"). Cropping each field, thresholding, and reading the code with a character
whitelist reads every supplied panel correctly. Gemini reads the same image independently;
each field is reported as agree / disagree / single-source so a misread is visible, not hidden.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

from . import data
from .config import CACHE_DIR, tesseract_cmd

# Regions of the 1280x840 simulated panel capture, scaled for other sizes.
PANEL_SIZE = (1280, 840)
REGIONS = {
    "header": (0, 0, 1280, 80),
    "model": (200, 160, 1100, 240),
    "lcd": (240, 285, 1040, 560),
    "code": (255, 350, 760, 460),
    "indicator_text": (300, 620, 800, 680),
    "footer": (0, 760, 1280, 830),
}
INDICATOR_DOT = (273, 648)
CODE_WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
DIAGRAM_LABELS = ("Model label", "Warning field", "Measured value", "Status indicator")


def _tesseract():
    import pytesseract

    cmd = tesseract_cmd()
    if not cmd:
        raise RuntimeError("Tesseract OCR is not installed. Install it or set TESSERACT_CMD in .env.")
    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract


def _crop(img: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    sx, sy = img.width / PANEL_SIZE[0], img.height / PANEL_SIZE[1]
    return img.crop((int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)))


def _prep(region: Image.Image, invert: bool, threshold: int, scale: int) -> Image.Image:
    g = ImageOps.grayscale(region)
    if invert:                                   # light text on dark background
        g = ImageOps.invert(g)
    g = g.point(lambda p: 255 if p > threshold else 0)
    return g.resize((g.width * scale, g.height * scale), Image.LANCZOS)


def _read(img: Image.Image, psm: int, extra: str = "") -> str:
    return _tesseract().image_to_string(img, config=f"--psm {psm} {extra}").strip()


def _indicator_colour(img: Image.Image) -> str:
    sx, sy = img.width / PANEL_SIZE[0], img.height / PANEL_SIZE[1]
    r, g, b = img.convert("RGB").getpixel((int(INDICATOR_DOT[0] * sx), int(INDICATOR_DOT[1] * sy)))
    if r > 180 and 120 < g < 220 and b < 110:
        return "amber"
    if r > 180 and g < 100 and b < 100:
        return "red"
    if g > 150 and r < 120 and b < 120:
        return "green"
    return "unclear"


def ocr_panel(path: Path) -> dict:
    """Read a simulated panel capture field by field."""
    img = Image.open(path).convert("RGB")
    header = _read(_prep(_crop(img, REGIONS["header"]), True, 128, 2), 7)
    model_text = _read(_prep(_crop(img, REGIONS["model"]), True, 128, 2), 7)
    lcd = _read(_prep(_crop(img, REGIONS["lcd"]), False, 120, 3), 6)
    code_text = _read(_prep(_crop(img, REGIONS["code"]), False, 120, 2), 7,
                      f"-c tessedit_char_whitelist={CODE_WHITELIST}")
    indicator = _read(_prep(_crop(img, REGIONS["indicator_text"]), True, 128, 2), 7)
    footer = _read(_prep(_crop(img, REGIONS["footer"]), True, 128, 2), 7)

    models = data.models_in(model_text) or data.models_in(lcd)
    codes = data.codes_in(code_text) or data.codes_in(lcd)
    # The measured value is the "LABEL: value" line under the code, e.g. "TEMP: 48 C" or "TEMP: --".
    readings = re.findall(r"\b([A-Z]{3,}\s*:\s*[^\n|]+)", lcd.upper())
    reading_lines = [re.sub(r"\s+", " ", r).strip() for r in readings if not r.startswith("WARNING")]
    capture = re.search(r"PANEL-\d{3}", header.upper())
    site = re.search(r"[A-Z]{3}-\d{3}", footer.upper())
    return {
        "model": models[0] if models else None,
        "warning_code": codes[0] if codes else None,
        "measured_value": " ".join(reading_lines) or None,
        "indicator": (indicator.upper() or None),
        "indicator_colour": _indicator_colour(img),
        "capture_label": capture.group(0) if capture else None,
        "reported_site": site.group(0) if site else None,
        "raw_text": {"header": header, "model": model_text, "lcd": lcd, "code": code_text,
                     "indicator": indicator, "footer": footer},
    }


def ocr_full(path: Path) -> dict:
    """Whole-image OCR, for diagrams and photos that are not the standard panel capture."""
    img = Image.open(path).convert("RGB")
    text = _read(ImageOps.grayscale(img).resize((img.width * 2, img.height * 2), Image.LANCZOS), 11)
    models = data.models_in(text)
    codes = data.codes_in(text)
    return {"model": models[0] if models else None, "warning_code": codes[0] if codes else None,
            "labels": [lab for lab in DIAGRAM_LABELS if lab.lower() in text.lower()],
            "raw_text": text}


# --- Gemini vision -----------------------------------------------------------------------------

VISION_PROMPT = """You are reading a fictional equipment image for a training exercise.
Report ONLY what is literally visible. Do not guess hidden values and do not infer causes.
Return JSON with these keys (use null when a field is absent or unreadable):
  image_type: "field_panel" | "reference_diagram" | "other"
  model: the equipment model label (e.g. NS-200)
  warning_code: the warning code shown (e.g. A-17), or null if the warning field shows "--"
  measured_value: the measured value or status line exactly as shown (e.g. "TEMP: 48 C")
  indicator: indicator text and colour (e.g. "ADVISORY, amber")
  reported_site: site ID printed on the image, if any
  labels: list of annotation labels if this is a labelled diagram, else []
  notes: one short sentence on anything unclear"""


def _cache_path(path: Path) -> Path:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return CACHE_DIR / "vision" / f"{digest}.json"


def gemini_read(path: Path) -> dict:
    """Ask Gemini to read the image. Cached by image content to save free-tier quota."""
    cache = _cache_path(path)
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from langchain_core.messages import HumanMessage
    from langchain_core.output_parsers import JsonOutputParser

    from .llm import get_vision_llm, with_retry

    mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode()
    msg = HumanMessage(content=[{"type": "text", "text": VISION_PROMPT},
                                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}])
    result = with_retry(lambda: (get_vision_llm() | JsonOutputParser()).invoke([msg]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _norm(value) -> str:
    return re.sub(r"[^A-Z0-9%]", "", str(value or "").upper())


def _compare(ocr_value, vision_value) -> str:
    if ocr_value and vision_value:
        a, b = _norm(ocr_value), _norm(vision_value)
        return "agree" if a == b or (a and b and (a in b or b in a)) else "DISAGREE"
    if ocr_value:
        return "ocr_only"
    if vision_value:
        return "vision_only"
    return "not_visible"


# --- Public entry point ------------------------------------------------------------------------

def analyze_artifact(artifact_id: str, use_vision: bool = True) -> dict:
    """Analyse one catalogue image or uploaded photo by ID. Read-only."""
    entry, path = data.resolve_artifact(artifact_id)
    aid = entry["artifact_id"]
    category = entry.get("category")
    result = {"artifact_id": aid, "file": entry["file_path"], "category": category,
              "catalogue_model": entry.get("equipment_model"), "catalogue_site_id": entry.get("site_id")}

    if category == "reference_diagram":
        ocr = ocr_full(path)
        result.update({
            "evidence_type": "REFERENCE DIAGRAM - shows where fields are on the panel; it is not a "
                             "field observation and contains no current values.",
            "model_label": ocr["model"] or entry.get("equipment_model"),
            "labelled_fields": ocr["labels"],
            "ocr_text": ocr["raw_text"][:600],
        })
        return result

    is_standard_capture = False
    with Image.open(path) as im:
        is_standard_capture = abs(im.width / im.height - PANEL_SIZE[0] / PANEL_SIZE[1]) < 0.02
    ocr = ocr_panel(path) if is_standard_capture else ocr_full(path)
    vision, vision_error = {}, None
    if use_vision:
        try:
            vision = gemini_read(path)
        except Exception as exc:  # vision is a cross-check; OCR still answers
            vision_error = f"Gemini vision unavailable: {str(exc)[:160]}"

    fields = {}
    for key in ("model", "warning_code", "measured_value", "reported_site"):
        o, v = ocr.get(key), vision.get(key) if vision else None
        status = _compare(o, v) if use_vision and not vision_error else ("ocr_only" if o else "not_visible")
        fields[key] = {"ocr": o, "vision": v, "check": status}
    indicator = ocr.get("indicator") or None
    if ocr.get("indicator_colour") and indicator:
        indicator = f"{indicator} ({ocr['indicator_colour']})"
    fields["indicator"] = {"ocr": indicator, "vision": vision.get("indicator") if vision else None}

    def best(key):
        f = fields[key]
        return f["ocr"] if f["check"] in ("agree", "ocr_only") else f["vision"] if f["check"] == "vision_only" else None

    disagreements = [k for k, f in fields.items() if f.get("check") == "DISAGREE"]
    result.update({
        "evidence_type": "FIELD OBSERVATION - values visible in a simulated capture at the time it was "
                         "taken; not live telemetry and not a confirmed diagnosis.",
        "visible": {"model": best("model"), "warning_code": best("warning_code"),
                    "measured_value": best("measured_value"), "indicator": indicator,
                    "reported_site": best("reported_site"), "capture_label": ocr.get("capture_label")},
        "ocr_vs_vision": fields,
        "disagreements": disagreements,
        "method": "region OCR (Tesseract)" + (" + Gemini vision cross-check" if use_vision and not vision_error else ""),
    })
    if vision_error:
        result["vision_error"] = vision_error
    if disagreements:
        result["warning"] = (f"OCR and vision disagree on {', '.join(disagreements)}; treat those fields as "
                             "unverified and ask the engineer to confirm them on the panel.")
    return result
