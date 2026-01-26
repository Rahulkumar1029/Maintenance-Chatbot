from typing import Dict, Any, List
import base64
from io import BytesIO
from PIL import Image

import streamlit as st

from .pipeline import build_rag_chain
from .vector_store import get_vectorstore, get_image_docstore


# ============================================================
# LOAD EVERYTHING ONCE (CRITICAL)
# ============================================================

@st.cache_resource(show_spinner="Loading knowledge base...")
def _load_rag():
    """
    Loaded exactly once per Streamlit process.
    """
    vectorstore = get_vectorstore()          # loads from disk
    docstore = get_image_docstore()          # loads JSON from disk
    chain = build_rag_chain()                # builds chain

    return chain


chain = _load_rag()


# ============================================================
# CORE QUERY FUNCTION
# ============================================================

def answer_query(user_query: str) -> Dict[str, Any]:
    """
    Main RAG entry point.

    Returns:
    {
        "answer": str,
        "images": [
            {
                "image_id": str,
                "base64": str
            }
        ]
    }
    """

    if not user_query or not user_query.strip():
        return {
            "answer": "Empty query received.",
            "images": []
        }

    result = chain.invoke(user_query)

    return {
        "answer": result.get("answer", "").strip(),
        "images": result.get("images", []) or []
    }


# ============================================================
# IMAGE DECODER (FOR STREAMLIT)
# ============================================================

def decode_base64_image(base64_str: str) -> Image.Image | None:
    try:
        img_bytes = base64.b64decode(base64_str)
        return Image.open(BytesIO(img_bytes))
    except Exception:
        return None
