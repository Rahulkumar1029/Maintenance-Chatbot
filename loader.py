import os
from typing import List
from unstructured.partition.pdf import partition_pdf

# -------------------------------------------------------------------
# ENVIRONMENT SETUP (CRITICAL FOR WINDOWS + UNSTRUCTURED)
# -------------------------------------------------------------------

def setup_environment() -> None:
    """
    Configure environment variables required for PDF parsing,
    OCR, and stability on Windows.
    """

    # OCR + PDF dependencies
    os.environ["PATH"] += r";C:\Program Files\Tesseract-OCR"
    os.environ["PATH"] += r";C:\poppler\Library\bin"

    # Disable oneDNN / MKLDNN (CRITICAL on Windows)
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    # Force PNG for image extraction
    os.environ["UNSTRUCTURED_IMAGE_FORMAT"] = "PNG"


# -------------------------------------------------------------------
# PDF LOADER
# -------------------------------------------------------------------

def load_pdf(
    pdf_path: str,
    max_characters: int = 5500,
    combine_text_under_n_chars: int = 1000,
    new_after_n_chars: int = 3000
) -> List:
    """
    Load and chunk a PDF using Unstructured Hi-Res pipeline.

    Extracts:
    - Text
    - Tables (structured)
    - Images (base64 payload)
    - Metadata (page numbers, titles, etc.)

    Returns:
        List of Unstructured Elements
    """

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at path: {pdf_path}")

    setup_environment()

    chunks = partition_pdf(
        filename=pdf_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
        extract_table_block_to_payload=True,
        chunking_strategy="by_title",
        include_page_breaks=True,
        max_characters=max_characters,
        combine_text_under_n_chars=combine_text_under_n_chars,
        new_after_n_chars=new_after_n_chars,
    )

    return chunks


# -------------------------------------------------------------------
# DEBUG / LOCAL TEST
# -------------------------------------------------------------------