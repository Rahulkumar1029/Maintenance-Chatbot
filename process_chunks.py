import re
import base64
import io
from typing import List, Dict, Tuple
from io import BytesIO
from PIL import Image
import pytesseract
import cv2
import numpy as np

from unstructured.documents.elements import Table

# -------------------------------------------------------------------
# TEXT CHUNK EXTRACTION
# -------------------------------------------------------------------

def extract_text_units_from_chunks(
    chunks,
    max_chars: int = 3000,
    overlap: int = 600
) -> List[str]:
    """
    Extracts clean text units from Unstructured chunks
    with overlap-aware splitting.
    """

    text_units = []

    for chunk in chunks:
        if not hasattr(chunk.metadata, "orig_elements"):
            continue

        buffer = []

        for el in chunk.metadata.orig_elements:
            if el.__class__.__name__ in {
                "Title", "Header", "NarrativeText", "Text"
            }:
                text = getattr(el, "text", "").strip()
                if text:
                    buffer.append(text)

        if not buffer:
            continue

        full_text = "\n".join(buffer)

        start = 0
        while start < len(full_text):
            end = start + max_chars
            text_units.append(full_text[start:end])
            start += max_chars - overlap

    return text_units


# -------------------------------------------------------------------
# IMAGE + OCR CONFIG
# -------------------------------------------------------------------

TESSERACT_CONFIG = r"""
--oem 3
--psm 6
-c preserve_interword_spaces=1
"""

MAX_UP_CONTEXT = 8
MAX_DOWN_CONTEXT = 3
MAX_CONSECUTIVE_IMAGES = 3
MIN_OCR_LEN = 30
MAX_CONTEXT_CHARS = 1200

FIGURE_PATTERN = re.compile(
    r"(figure|fig\.?)\s*\d+[\.\-\d]*\s*[:\-]?\s*.+",
    re.IGNORECASE
)


# -------------------------------------------------------------------
# IMAGE CONTEXT HELPERS
# -------------------------------------------------------------------

def is_section_boundary(el) -> bool:
    return el.__class__.__name__ in {"Title", "Header"}


def collect_image_context(elements, img_index: int) -> str | None:
    context = []
    consecutive_images = 0

    # ---- LOOK UP ----
    for i in range(img_index - 1, -1, -1):
        el = elements[i]

        if el.__class__.__name__ == "Image":
            consecutive_images += 1
            if consecutive_images > MAX_CONSECUTIVE_IMAGES:
                break
            continue
        else:
            consecutive_images = 0

        if is_section_boundary(el):
            break

        if hasattr(el, "text") and el.text:
            context.append(el.text.strip())
            if len(context) >= MAX_UP_CONTEXT:
                break

    context.reverse()

    # ---- LOOK DOWN ----
    down_count = 0
    for i in range(img_index + 1, len(elements)):
        el = elements[i]

        if el.__class__.__name__ == "Image":
            break

        if is_section_boundary(el):
            break

        if hasattr(el, "text") and el.text:
            context.append(el.text.strip())
            down_count += 1
            if down_count >= MAX_DOWN_CONTEXT:
                break

    joined = " ".join(context)
    return joined[:MAX_CONTEXT_CHARS] if joined else None


def extract_caption(context_text: str | None) -> str | None:
    if not context_text:
        return None

    for line in context_text.splitlines():
        line = line.strip()
        if FIGURE_PATTERN.match(line):
            return line

    return None


# -------------------------------------------------------------------
# OCR PIPELINE
# -------------------------------------------------------------------

def decode_base64_to_pil(base64_str: str) -> Image.Image | None:
    try:
        img_bytes = base64.b64decode(base64_str)
        return Image.open(BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return None


def preprocess_for_table_ocr(pil_img: Image.Image):
    img = np.array(pil_img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    gray = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        15, 11
    )
    return gray


def tesseract_ocr_image(base64_str: str) -> str | None:
    pil_img = decode_base64_to_pil(base64_str)
    if pil_img is None:
        return None

    processed = preprocess_for_table_ocr(pil_img)

    text = pytesseract.image_to_string(
        processed,
        config=TESSERACT_CONFIG,
        lang="eng"
    ).strip()

    return text if len(text) > MIN_OCR_LEN else None


# -------------------------------------------------------------------
# IMAGE EXTRACTION
# -------------------------------------------------------------------

def extract_images_with_context_and_ocr(chunks) -> List[Dict]:
    images = []
    img_counter = 0
    last_context = None

    for chunk_id, chunk in enumerate(chunks):
        if not hasattr(chunk.metadata, "orig_elements"):
            continue

        elements = chunk.metadata.orig_elements

        for i, el in enumerate(elements):
            if el.__class__.__name__ != "Image":
                continue

            base64_img = el.metadata.image_base64
            if not base64_img:
                continue

            image_id = f"img_{img_counter}"
            img_counter += 1

            context_text = collect_image_context(elements, i)
            caption = extract_caption(context_text)

            if not context_text and last_context:
                context_text = last_context
            if context_text:
                last_context = context_text

            ocr_text = tesseract_ocr_image(base64_img)

            images.append({
                "image_id": image_id,
                "base64": base64_img,
                "page": el.metadata.page_number,
                "chunk_id": chunk_id,
                "caption": caption,
                "context": context_text,
                "ocr_text": ocr_text
            })

    return images


# -------------------------------------------------------------------
# IMAGE FILTERING
# -------------------------------------------------------------------

def is_big_image_base64(
    b64_str: str,
    min_w: int = 100,
    min_h: int = 100,
    min_area: int = 10_000
) -> bool:
    try:
        img_bytes = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(img_bytes))
        w, h = img.size

        return w >= min_w and h >= min_h and (w * h) >= min_area
    except Exception:
        return False


def filter_small_images(images: List[Dict]) -> List[Dict]:
    return [img for img in images if is_big_image_base64(img["base64"])]


# -------------------------------------------------------------------
# TABLE EXTRACTION
# -------------------------------------------------------------------

def extract_tables_from_chunks(chunks) -> List[Dict]:
    tables = []

    for chunk_id, chunk in enumerate(chunks):
        if not hasattr(chunk.metadata, "orig_elements"):
            continue

        for el in chunk.metadata.orig_elements:
            if isinstance(el, Table):
                tables.append({
                    "table_id": f"table_{len(tables)}",
                    "page": el.metadata.page_number,
                    "chunk_id": chunk_id,
                    "text": el.text.strip() if el.text else "",
                    "html": getattr(el.metadata, "text_as_html", None),
                    "csv": getattr(el.metadata, "text_as_csv", None),
                })

    return tables


# -------------------------------------------------------------------
# MASTER ORCHESTRATOR
# -------------------------------------------------------------------

def process_chunks(chunks) -> Tuple[List[str], List[Dict], List[Dict]]:
    """
    Main processing pipeline.

    Returns:
        text_units, images, tables
    """

    text_units = extract_text_units_from_chunks(chunks)

    images = extract_images_with_context_and_ocr(chunks)
    images = filter_small_images(images)

    tables = extract_tables_from_chunks(chunks)

    return text_units, images, tables
