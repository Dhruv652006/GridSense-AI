"""PDF rendering & OpenCV image preprocessing for electricity bills."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pymupdf

from backend.core.config import settings


def _estimate_blur_score(gray: np.ndarray) -> float:
    """Compute Laplacian variance sharpness score (higher = sharper)."""
    return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate document tilt angle in degrees using thresholded foreground geometry."""
    # Invert binary so text lines are foreground white pixels
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 120:
        return 0.0
    rect = cv2.minAreaRect(coords)
    angle = float(rect[-1])
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0
    # Ignore tiny jitter < 1.2 deg or wild full-aspect flips
    if abs(angle) < 1.2 or abs(angle) > 35.0:
        return 0.0
    return round(angle, 2)


def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image safely while expanding canvas to avoid clipping text."""
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_v = abs(mat[0, 0])
    sin_v = abs(mat[0, 1])
    new_w = int((h * sin_v) + (w * cos_v))
    new_h = int((h * cos_v) + (w * sin_v))
    mat[0, 2] += (new_w / 2.0) - center[0]
    mat[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        img, mat, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def preprocess_image_for_ocr(img_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Upscale small images, correct skew/rotation, denoise, and enhance contrast."""
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Empty image provided for preprocessing.")

    work = img_bgr.copy()
    h, w = work.shape[:2]
    upscaled = False
    if max(h, w) < 1100:
        scale = min(2.2, 1300.0 / max(1, max(h, w)))
        work = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        upscaled = True

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if len(work.shape) == 3 else work
    blur_before = _estimate_blur_score(gray)

    skew_angle = _estimate_skew_angle(gray)
    if abs(skew_angle) >= 1.2:
        work = _rotate_image(work, -skew_angle)
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if len(work.shape) == 3 else work

    # Gentle bilateral denoise + CLAHE local contrast + mild unsharp mask for blurry bills
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=40, sigmaSpace=40)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(denoised)

    sharpened = contrasted
    if blur_before < 120.0:
        gaussian = cv2.GaussianBlur(contrasted, (0, 0), sigmaX=1.5)
        sharpened = cv2.addWeighted(contrasted, 1.55, gaussian, -0.55, 0)

    # Return 3-channel BGR image ready for OCR + preview
    out_bgr = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    info = {
        "original_size": f"{w}x{h}",
        "processed_size": f"{out_bgr.shape[1]}x{out_bgr.shape[0]}",
        "upscaled": upscaled,
        "skew_angle_corrected_deg": skew_angle,
        "blur_score_before": blur_before,
        "blur_warning": blur_before < 45.0,
    }
    return out_bgr, info


def load_bill_pages(
    content_bytes: bytes,
    ext: str,
    max_pages: int | None = None,
) -> Tuple[List[np.ndarray], List[str], Dict[str, Any]]:
    """Decode PDF or image bill into preprocessed OpenCV pages + native PDF text per page."""
    limit_pages = max_pages or settings.bill_max_pdf_pages
    pages_bgr: List[np.ndarray] = []
    native_texts: List[str] = []
    page_infos: List[Dict[str, Any]] = []

    if ext == ".pdf":
        doc = pymupdf.open(stream=content_bytes, filetype="pdf")
        try:
            total_pages = len(doc)
            used_pages = min(total_pages, limit_pages)
            for idx in range(used_pages):
                page = doc.load_page(idx)
                native_texts.append((page.get_text("text") or "").strip())
                pix = page.get_pixmap(dpi=210, alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                proc_bgr, p_info = preprocess_image_for_ocr(bgr)
                pages_bgr.append(proc_bgr)
                page_infos.append(p_info)
        finally:
            doc.close()

        meta = {
            "source_format": "pdf",
            "total_pages": total_pages,
            "processed_pages": len(pages_bgr),
            "truncated_pages": max(0, total_pages - len(pages_bgr)),
            "has_native_pdf_text": any(bool(t) for t in native_texts),
            "blur_warning": any(p["blur_warning"] for p in page_infos),
            "skew_angles": [p["skew_angle_corrected_deg"] for p in page_infos],
        }
        return pages_bgr, native_texts, meta

    # Single-page image (JPG/JPEG/PNG)
    np_buf = np.frombuffer(content_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Unable to decode uploaded bill image.")
    proc_bgr, p_info = preprocess_image_for_ocr(bgr)
    pages_bgr.append(proc_bgr)
    native_texts.append("")
    meta = {
        "source_format": ext.lstrip("."),
        "total_pages": 1,
        "processed_pages": 1,
        "truncated_pages": 0,
        "has_native_pdf_text": False,
        "blur_warning": p_info["blur_warning"],
        "skew_angles": [p_info["skew_angle_corrected_deg"]],
        **p_info,
    }
    return pages_bgr, native_texts, meta


def render_first_page_preview_png(content_bytes: bytes, ext: str) -> bytes:
    """Return PNG bytes of the original document's first page for side-by-side user review."""
    if ext == ".pdf":
        doc = pymupdf.open(stream=content_bytes, filetype="pdf")
        try:
            page = doc.load_page(0)
            pix = page.get_pixmap(dpi=150, alpha=False)
            return pix.tobytes("png")
        finally:
            doc.close()

    np_buf = np.frombuffer(content_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return content_bytes
    ok, enc = cv2.imencode(".png", bgr)
    return enc.tobytes() if ok else content_bytes
