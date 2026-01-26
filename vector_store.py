import json
import os
from typing import Dict, List, Tuple
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from .embedding import embedding_object

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------

PERSIST_DIR = "./chroma_store"
COLLECTION_NAME = "pdf_multimodal_persistent"
DOCSTORE_PATH = "./image_docstore.json"


# -------------------------------------------------------------------
# SINGLETON STORES (PROCESS-LIFETIME)
# -------------------------------------------------------------------

_vectorstore: Chroma | None = None
_image_docstore: Dict[str, Dict] = {}
_docstore_loaded = False



# -------------------------------------------------------------------
# VECTORSTORE ACCESS
# -------------------------------------------------------------------

def _load_docstore_from_disk():
    global _image_docstore, _docstore_loaded

    if _docstore_loaded:
        return

    if os.path.exists(DOCSTORE_PATH):
        with open(DOCSTORE_PATH, "r", encoding="utf-8") as f:
            _image_docstore = json.load(f)

    _docstore_loaded = True


def get_vectorstore() -> Chroma:
    """
    Returns a persistent Chroma vectorstore.
    Loaded once per process.
    """
    global _vectorstore

    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embedding_object,
            persist_directory=PERSIST_DIR,
        )

    return _vectorstore


# -------------------------------------------------------------------
# IMAGE DOCSTORE (IN-MEMORY, SHARED)
# -------------------------------------------------------------------

def get_image_docstore() -> Dict[str, Dict]:
    _load_docstore_from_disk()
    return _image_docstore



def populate_image_docstore(images: List[Dict]) -> None:
    global _image_docstore

    for img in images:
        _image_docstore[img["image_id"]] = {
            "base64": img["base64"],
            "page": img["page"],
            "chunk_id": img["chunk_id"],
        }

    with open(DOCSTORE_PATH, "w", encoding="utf-8") as f:
        json.dump(_image_docstore, f)



# -------------------------------------------------------------------
# DOCUMENT BUILDERS
# -------------------------------------------------------------------

def build_text_documents(texts: List[str]) -> List[Document]:
    return [
        Document(
            page_content=text,
            metadata={"type": "text"}
        )
        for text in texts
    ]


def build_table_documents(tables: List[Dict]) -> List[Document]:
    docs = []

    for table in tables:
        docs.append(
            Document(
                page_content=table["text"],
                metadata={
                    "type": "table",
                    "table_id": table["table_id"],
                    "page": table["page"],
                    "chunk_id": table["chunk_id"],
                }
            )
        )

    return docs


def build_image_documents(images: List[Dict]) -> List[Document]:
    """
    Image embeddings are created from caption + context + OCR.
    """
    docs = []

    for img in images:
        embedding_text = f"""
Caption: {img.get("caption", "")}
Context: {img.get("context", "")}
OCR: {img.get("ocr_text", "")}
""".strip()

        docs.append(
            Document(
                page_content=embedding_text,
                metadata={
                    "type": "image",
                    "image_id": img["image_id"],
                    "page": img["page"],
                    "chunk_id": img["chunk_id"],
                }
            )
        )

    return docs


# -------------------------------------------------------------------
# INGESTION ORCHESTRATOR
# -------------------------------------------------------------------

def ingest_into_vectorstore(
    texts: List[str],
    images: List[Dict],
    tables: List[Dict],
) -> Tuple[int, int, int]:
    """
    Adds text, image, and table documents into persistent vectorstore.
    Image payloads are stored in in-memory docstore.
    """

    vectorstore = get_vectorstore()

    # ---- Text ----
    text_docs = build_text_documents(texts)
    vectorstore.add_documents(text_docs)

    # ---- Tables ----
    table_docs = build_table_documents(tables)
    vectorstore.add_documents(table_docs)

    # ---- Images ----
    image_docs = build_image_documents(images)
    vectorstore.add_documents(image_docs)

    # ---- Image payload store ----
    populate_image_docstore(images)
    vectorstore.persist()

    return (
        len(text_docs),
        len(image_docs),
        len(table_docs),
    )
