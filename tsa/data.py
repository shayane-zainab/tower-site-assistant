"""Read-only access to the supplied records, with strict ID and path validation.

Nothing here writes to the starter pack. The only write is saving an image the engineer uploads
in the app, into a dedicated uploads folder under a generated ID.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from .config import ARTIFACT_CATALOGUE, DATA_ROOT, IMAGES_DIR, INCIDENT_HISTORY, SITE_REGISTER, UPLOAD_DIR

SITE_ID_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
ARTIFACT_ID_RE = re.compile(r"^(PANEL|DIAG)-\d{3}$")
UPLOAD_ID_RE = re.compile(r"^UPLOAD-[0-9A-F]{8}$")
WARNING_CODE_RE = re.compile(r"\b([A-Z]-\d{2})\b")
MODEL_RE = re.compile(r"\b(NS-200|NS-220|GL-100)\b", re.IGNORECASE)
KNOWN_MODELS = ("NS-200", "NS-220", "GL-100")
UPLOAD_TYPES = {".png", ".jpg", ".jpeg"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024


class ValidationError(ValueError):
    """An ID, filter value or path that the tools refuse to use."""


def normalize_site_id(value: str) -> str:
    site_id = (value or "").strip().upper()
    if not SITE_ID_RE.match(site_id):
        raise ValidationError(f"'{value}' is not a valid site ID (expected format like LHR-045).")
    return site_id


def normalize_model(value: str) -> str:
    model = (value or "").strip().upper()
    if model and model not in KNOWN_MODELS:
        raise ValidationError(f"Unknown equipment model '{value}'. Known models: {', '.join(KNOWN_MODELS)}.")
    return model


def normalize_code(value: str) -> str:
    code = (value or "").strip().upper()
    if code and not re.fullmatch(r"[A-Z]-\d{2}", code):
        raise ValidationError(f"'{value}' is not a valid warning code (expected format like A-17).")
    return code


def models_in(text: str) -> list[str]:
    return sorted({m.upper() for m in MODEL_RE.findall(text or "")})


def codes_in(text: str) -> list[str]:
    return sorted(set(WARNING_CODE_RE.findall((text or "").upper())))


@lru_cache(maxsize=1)
def sites() -> dict[str, dict]:
    with open(SITE_REGISTER, encoding="utf-8", newline="") as f:
        return {row["site_id"]: row for row in csv.DictReader(f)}


@lru_cache(maxsize=1)
def incidents() -> tuple[dict, ...]:
    with open(INCIDENT_HISTORY, encoding="utf-8", newline="") as f:
        return tuple(csv.DictReader(f))


@lru_cache(maxsize=1)
def catalogue() -> dict[str, dict]:
    entries = json.loads(Path(ARTIFACT_CATALOGUE).read_text(encoding="utf-8"))
    return {e["artifact_id"]: e for e in entries}


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def resolve_artifact(artifact_id: str) -> tuple[dict, Path]:
    """Return (catalogue entry, absolute path) for a catalogue artifact or an uploaded photo.

    Only IDs are accepted, never free-form paths, and the resolved file must stay inside the supplied
    images folder (or the uploads folder for UPLOAD-... IDs).
    """
    aid = (artifact_id or "").strip().upper()
    if UPLOAD_ID_RE.match(aid):
        matches = [p for p in UPLOAD_DIR.glob(f"{aid}.*") if p.suffix.lower() in UPLOAD_TYPES]
        if not matches or not _inside(matches[0], UPLOAD_DIR):
            raise ValidationError(f"No uploaded image with ID {aid}.")
        entry = {"artifact_id": aid, "category": "uploaded_photo", "equipment_model": None,
                 "description": "Photo uploaded by the field engineer", "site_id": None,
                 "file_path": f"uploads/{matches[0].name}", "source_type": "user_upload"}
        return entry, matches[0]
    if not ARTIFACT_ID_RE.match(aid):
        raise ValidationError(f"'{artifact_id}' is not a valid artifact ID (expected PANEL-001, DIAG-002 or UPLOAD-...).")
    entry = catalogue().get(aid)
    if entry is None:
        raise ValidationError(f"Artifact {aid} is not in the artifact catalogue.")
    path = (DATA_ROOT / entry["file_path"]).resolve()
    if not _inside(path, IMAGES_DIR) or not path.is_file():
        raise ValidationError(f"Artifact {aid} points outside the supplied images folder; refusing to open it.")
    return entry, path


def artifact_id_for_path(rel_path: str) -> str | None:
    """Map a test-case image path such as images/panels/panel_001.png to its catalogue ID."""
    rel = (rel_path or "").replace("\\", "/").strip()
    return next((aid for aid, e in catalogue().items() if e["file_path"] == rel), None)


def save_upload(data: bytes, filename: str) -> str:
    """Store an uploaded photo under a content-based ID and return that ID."""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in UPLOAD_TYPES:
        raise ValidationError("Only PNG or JPEG images can be uploaded.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValidationError("The image is larger than 8 MB.")
    from PIL import Image  # verify it really is an image
    import io

    Image.open(io.BytesIO(data)).verify()
    upload_id = "UPLOAD-" + hashlib.sha256(data).hexdigest()[:8].upper()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOAD_DIR / f"{upload_id}{suffix}").write_bytes(data)
    return upload_id
