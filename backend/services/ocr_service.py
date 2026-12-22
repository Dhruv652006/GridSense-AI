"""OCR extraction layer strictly separated from AI field interpretation.

Supports PaddleOCR directly when installed (e.g. Python 3.11/3.12 Linux/Docker)
and RapidOCR (PaddleOCR PP-OCR models running on ONNX Runtime) for Python 3.14 / Windows.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

import numpy as np


_ocr_lock = threading.Lock()
_cached_engine: Optional[Any] = None
_cached_engine_name: Optional[str] = None


def _get_ocr_engine():
    global _cached_engine, _cached_engine_name
    if _cached_engine is not None:
        return _cached_engine, _cached_engine_name

    with _ocr_lock:
        if _cached_engine is not None:
            return _cached_engine, _cached_engine_name

        # Prefer PaddleOCR if paddlepaddle + paddleocr are available in this runtime
        try:
            from paddleocr import PaddleOCR  # type: ignore

            _cached_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            _cached_engine_name = "PaddleOCR"
            return _cached_engine, _cached_engine_name
        except Exception:
            pass

        # RapidOCR executes PaddleOCR PP-OCR ONNX models cleanly on Python 3.14 & CPU servers
        from rapidocr import RapidOCR

        _cached_engine = RapidOCR()
        _cached_engine_name = "RapidOCR (PaddleOCR-ONNX)"
        return _cached_engine, _cached_engine_name


def run_ocr_on_pages(
    pages_bgr: List[np.ndarray],
    native_texts: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run OCR across preprocessed bill pages and merge any native PDF text layer."""
    native_texts = native_texts or [""] * len(pages_bgr)
    engine, engine_name = _get_ocr_engine()

    all_lines: List[Dict[str, Any]] = []
    page_blocks: List[str] = []
    confs: List[float] = []

    for page_idx, img in enumerate(pages_bgr):
        native_txt = (native_texts[page_idx] or "").strip()
        ocr_lines_for_page: List[str] = []

        if engine_name == "PaddleOCR":
            raw_res = engine.ocr(img, cls=True)
            entries = raw_res[0] if raw_res and raw_res[0] else []
            for item in entries:
                txt = str(item[1][0]).strip()
                conf = float(item[1][1])
                if txt:
                    ocr_lines_for_page.append(txt)
                    confs.append(conf)
                    all_lines.append({"page": page_idx + 1, "text": txt, "confidence": round(conf, 4)})
        else:
            res = engine(img)
            txts = list(getattr(res, "txts", None) or [])
            scores = list(getattr(res, "scores", None) or [])
            for idx, raw_txt in enumerate(txts):
                txt = str(raw_txt).strip()
                conf = float(scores[idx]) if idx < len(scores) else 0.85
                if txt:
                    ocr_lines_for_page.append(txt)
                    confs.append(conf)
                    all_lines.append({"page": page_idx + 1, "text": txt, "confidence": round(conf, 4)})

        # Prefer rich native PDF text if present while retaining OCR lines if native text is sparse
        if len(native_txt) >= 40:
            merged_page = native_txt
            if ocr_lines_for_page and len(native_txt) < 120:
                merged_page = native_txt + "\n" + "\n".join(ocr_lines_for_page)
            page_blocks.append(f"--- Page {page_idx + 1} ---\n{merged_page}")
            if not confs:
                confs.append(0.96)
        else:
            page_blocks.append(f"--- Page {page_idx + 1} ---\n" + "\n".join(ocr_lines_for_page))

    combined_text = "\n\n".join(page_blocks).strip()
    avg_conf = round(float(sum(confs) / len(confs)), 4) if confs else 0.0
    if any(len((t or "").strip()) >= 40 for t in native_texts):
        effective_engine = f"PyMuPDF + {engine_name}"
    else:
        effective_engine = engine_name

    return {
        "ocr_engine": effective_engine,
        "text": combined_text,
        "lines": all_lines,
        "avg_ocr_confidence": avg_conf,
    }
