"""Bounded, offline OCR and PDF text extraction for screening, not document authentication."""
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import warnings
from PIL import Image, ImageOps, UnidentifiedImageError
import numpy as np
from .model import MAX_LENGTH
from .signals import analyze_message

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_OCR_EDGE = 1800
MAX_PDF_PAGES = 5

@dataclass
class Extraction:
    text: str
    sources: list[str]
    pages_processed: int
    pages_total: int
    truncated: bool
    ocr_mean_confidence: float | None

def _check_size(data):
    if not data:
        raise ValueError("Upload a non-empty file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("File must be 15 MB or smaller.")

@lru_cache(maxsize=1)
def _ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        raise RuntimeError("Install OCR requirements from requirements-media.txt.") from None
    return RapidOCR()

def _read_ocr(pil):
    # RapidOCR's image array interface expects BGR.
    pil = pil.convert("RGB")
    pil.thumbnail((MAX_OCR_EDGE, MAX_OCR_EDGE), Image.Resampling.LANCZOS)
    array = np.asarray(pil)[:, :, ::-1].copy()
    result, _ = _ocr_engine()(array)
    rows = result or []
    text = "\n".join(str(row[1]) for row in rows if len(row) >= 3)
    scores = [float(row[2]) for row in rows if len(row) >= 3]
    return text, scores

def extract_image(data):
    _check_size(data)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as im:
                if im.format not in {"PNG", "JPEG", "WEBP"}:
                    raise ValueError("Use a PNG, JPEG or WebP image.")
                if im.width * im.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image has too many pixels; resize it before uploading.")
                image = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning, OSError):
        raise ValueError("The image could not be opened safely.") from None
    text, scores = _read_ocr(image)
    return Extraction(text[:MAX_LENGTH], ["Image OCR"], 1, 1, len(text)>MAX_LENGTH,
                      float(np.mean(scores)) if scores else None)

def extract_pdf(data, include_visual_text=False):
    """Read text and embedded raster images with pypdf; no PDFium DLL required."""
    _check_size(data)
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise ValueError("This is not a valid PDF file.")
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError("Install the PDF dependency from requirements-media.txt.") from None
    try:
        reader = PdfReader(BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")
        total = len(reader.pages)
    except ValueError:
        raise
    except Exception:
        raise ValueError("Unable to read PDF. The file may be damaged.") from None
    if not total:
        raise ValueError("PDF has no readable pages.")
    processed = min(total, MAX_PDF_PAGES)
    sources, chunks, scores = [], [], []
    partial = total > processed
    remaining_images = 10
    for i in range(processed):
        page = reader.pages[i]
        try:
            embedded = (page.extract_text() or "").strip()
        except Exception:
            embedded = ""
            partial = True
            sources.append(f"Page {i+1}: text extraction incomplete")
        if embedded:
            chunks.append(f"Page {i+1} (embedded text)\n{embedded}")
            sources.append(f"Page {i+1}: embedded text")
        if include_visual_text or len(embedded) < 30:
            try:
                keys = page.images.keys()
                count = len(keys)
            except Exception:
                keys = []
                count = 0
                partial = True
            if count > remaining_images:
                partial = True
            for key in list(keys)[:remaining_images]:
                remaining_images -= 1
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", Image.DecompressionBombWarning)
                        im = page.images[key].image
                        if im is None or im.width * im.height > MAX_IMAGE_PIXELS:
                            partial = True
                            continue
                        # Skip tiny icons instead of treating them as meaningful document text.
                        if min(im.size) < 60:
                            continue
                        text, confidence = _read_ocr(im)
                    if text:
                        chunks.append(f"Page {i+1} (embedded image OCR)\n{text}")
                    scores.extend(confidence)
                    sources.append(f"Page {i+1}: visual OCR")
                except (Image.DecompressionBombError, Image.DecompressionBombWarning):
                    partial = True
                except Exception:
                    partial = True
            if not count and not embedded:
                sources.append(f"Page {i+1}: no extractable text or raster image")
                partial = True
    combined = "\n\n".join(chunks)
    return Extraction(combined[:MAX_LENGTH], sources, processed, total,
                      partial or len(combined)>MAX_LENGTH,
                      float(np.mean(scores)) if scores else None)


def analyze_extraction(extraction):
    if not extraction.text.strip():
        return {"level":"Review manually","signals":[],"score":None,"language":"Unknown","coverage":0}
    result=analyze_message(extraction.text)
    # Model was validated only on English SMS, not documents/screenshots.
    # Always require manual review regardless of the numerical SMS score.
    result["level"]="Review manually"
    return result
