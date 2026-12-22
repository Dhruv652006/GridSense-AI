"""Security, malicious-file checks, Fernet document encryption, and PII masking for bills."""

from __future__ import annotations

import hashlib
import io
import re
import uuid
from pathlib import Path
from typing import Tuple

from cryptography.fernet import Fernet
from PIL import Image

from backend.core.config import settings


ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}
ALLOWED_MIME_TYPES = {
    "application/pdf": ".pdf",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
}
MAX_IMAGE_PIXELS = 45_000_000

# Suspicious PDF active-content markers (JS, launch actions, embedded executable streams)
SUSPICIOUS_PDF_PATTERNS = (
    b"/JavaScript",
    b"/JS",
    b"/Launch",
    b"/OpenAction",
    b"/EmbeddedFile",
)


class BillSecurityError(ValueError):
    """Raised when an uploaded bill fails file type, size, or malware/safety checks."""


def _get_fernet() -> Fernet:
    """Resolve or create a persistent Fernet encryption key for private bill documents."""
    if settings.bill_encryption_key:
        raw = settings.bill_encryption_key.strip().encode("utf-8")
        return Fernet(raw)

    settings.ensure_directories()
    key_file = settings.data_dir / ".bill_fernet_key"
    if key_file.exists():
        stored = key_file.read_text(encoding="utf-8").strip().encode("utf-8")
        if stored:
            return Fernet(stored)
    generated = Fernet.generate_key()
    key_file.write_text(generated.decode("utf-8"), encoding="utf-8")
    return Fernet(generated)


def sanitize_filename(filename: str) -> str:
    """Strip path traversal and dangerous characters from uploaded filename."""
    base = Path(filename or "electricity_bill").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned[:120] or "electricity_bill"


def validate_and_scan_bill_bytes(
    filename: str,
    content_bytes: bytes,
    content_type: str | None = None,
    max_file_mb: int | None = None,
) -> Tuple[str, str, str]:
    """Validate extension, size, magic bytes, image integrity, and malicious payloads.

    Returns (sanitized_filename, normalized_ext, detected_mime_type).
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise BillSecurityError(
            "Unsupported file type. Please upload a PDF, JPG, JPEG, or PNG electricity bill."
        )

    if not content_bytes or len(content_bytes) < 32:
        raise BillSecurityError("Uploaded file is empty or too small to be a valid electricity bill.")

    limit_mb = max_file_mb or settings.bill_max_file_mb
    max_bytes = int(limit_mb) * 1024 * 1024
    if len(content_bytes) > max_bytes:
        raise BillSecurityError(
            f"File exceeds the {limit_mb} MB limit ({len(content_bytes) / (1024 * 1024):.1f} MB uploaded)."
        )

    # Check magic bytes to prevent renamed executables or spoofed extensions
    head = content_bytes[:16]
    is_pdf = head.startswith(b"%PDF-")
    is_jpeg = head.startswith(b"\xff\xd8\xff")
    is_png = head.startswith(b"\x89PNG\r\n\x1a\n")

    if ext == ".pdf":
        if not is_pdf:
            raise BillSecurityError("File extension is .pdf, but file contents are not a valid PDF document.")
        # Malicious PDF scan
        lower_sample = content_bytes[:2_000_000]
        for marker in SUSPICIOUS_PDF_PATTERNS:
            if marker in lower_sample:
                raise BillSecurityError(
                    "Security check blocked this PDF because it contains active scripts or embedded actions."
                )
        return safe_name, ".pdf", "application/pdf"

    if ext in (".jpg", ".jpeg"):
        if not is_jpeg:
            raise BillSecurityError("File extension is JPEG, but file contents are not a valid JPEG image.")
        _verify_safe_image(content_bytes)
        return safe_name, ext, "image/jpeg"

    if ext == ".png":
        if not is_png:
            raise BillSecurityError("File extension is PNG, but file contents are not a valid PNG image.")
        _verify_safe_image(content_bytes)
        return safe_name, ".png", "image/png"

    raise BillSecurityError("Unsupported bill format.")


def _verify_safe_image(content_bytes: bytes) -> None:
    """Verify image decodes cleanly and is not a decompression/pixel bomb."""
    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(content_bytes)) as im:
            im.verify()
        with Image.open(io.BytesIO(content_bytes)) as im2:
            w, h = im2.size
            if w < 50 or h < 50:
                raise BillSecurityError("Image resolution is too small to read an electricity bill.")
    except BillSecurityError:
        raise
    except Exception as exc:
        raise BillSecurityError(f"Corrupted or unsafe image file: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max


def compute_sha256(content_bytes: bytes) -> str:
    return hashlib.sha256(content_bytes).hexdigest()


def encrypt_and_store_bill(content_bytes: bytes, ext: str) -> str:
    """Encrypt bill bytes with Fernet and store in private non-public bills directory."""
    settings.ensure_directories()
    token = _get_fernet().encrypt(content_bytes)
    secure_ref = f"bill_{uuid.uuid4().hex}{ext}.enc"
    dest = settings.bills_dir / secure_ref
    dest.write_bytes(token)
    return secure_ref


def load_decrypted_bill(secure_ref: str) -> bytes:
    """Decrypt stored private bill bytes safely."""
    safe_ref = Path(secure_ref).name
    target = (settings.bills_dir / safe_ref).resolve()
    if not str(target).startswith(str(settings.bills_dir.resolve())) or not target.exists():
        raise FileNotFoundError("Stored bill document could not be found.")
    return _get_fernet().decrypt(target.read_bytes())


def delete_stored_bill(secure_ref: str) -> None:
    safe_ref = Path(secure_ref).name
    target = settings.bills_dir / safe_ref
    if target.exists():
        target.unlink()


def mask_sensitive_identifier(value: str | None) -> str | None:
    """Mask account/consumer ID keeping only trailing 4 characters."""
    if not value:
        return None
    s = str(value).strip()
    if len(s) <= 4:
        return "*" * len(s)
    return ("*" * (len(s) - 4)) + s[-4:]


def mask_pii_in_text(raw_text: str) -> str:
    """Mask personal names, addresses, phone numbers, emails, and long account numbers before LLM/display."""
    if not raw_text:
        return ""
    masked = raw_text
    # Mask email addresses
    masked = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[REDACTED_EMAIL]", masked)
    # Mask 10-digit phone numbers (Indian/international)
    masked = re.sub(r"(?<!\d)(\+?\d[\d\s\-]{8,13}\d)(?!\d)", lambda m: _mask_phone_if_likely(m.group(1)), masked)
    # Mask Customer / Consumer Name & Address lines (without removing provider or bill lines)
    masked = re.sub(
        r"(?im)^(\s*(?:consumer\s*name|customer\s*name|name\s*of\s*consumer|address|service\s*address|billing\s*address|mobile|phone)\s*[:\-]\s*)(.+)$",
        r"\1[REDACTED_PII]",
        masked,
    )
    # Mask Account ID / RR No / Consumer No middle digits
    masked = re.sub(
        r"(?im)(\b(?:account\s*(?:id|no|number)|consumer\s*(?:id|no|number)|ca\s*no|rr\s*no)\s*[:\-#]*\s*)([A-Za-z0-9\-\/]{5,24})",
        lambda m: m.group(1) + (mask_sensitive_identifier(m.group(2)) or "[MASKED]"),
        masked,
    )
    return masked


def _mask_phone_if_likely(candidate: str) -> str:
    digits = re.sub(r"\D", "", candidate)
    # Do not mask standard dates or decimals; only mask 10-12 digit phone-like sequences
    if 10 <= len(digits) <= 12 and "." not in candidate:
        return ("*" * (len(digits) - 4)) + digits[-4:]
    return candidate
