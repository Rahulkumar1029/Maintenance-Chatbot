import json
import re
from typing import Dict, List, Tuple, Optional

from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableMap,
    RunnablePassthrough,
)

from .vector_store import get_vectorstore, get_image_docstore
from .llms import (
    get_gemini_primary,
    get_gemini_secondary,
    get_gemini_tertiary,
    get_gemini_quaternary,
    get_gemini_fifth,
    get_xiaomi_mimo,
)

# ===================================================================
# LLM FACTORY (LAZY + ROTATION)
# ===================================================================

_llm_cache = {}

def get_llm(name: str):
    if name not in _llm_cache:

        if name == "vision_1":
            _llm_cache[name] = get_gemini_primary()

        elif name == "vision_2":
            _llm_cache[name] = get_gemini_secondary()

        elif name == "vision_3":
            _llm_cache[name] = get_gemini_tertiary()

        elif name == "vision_4":
            _llm_cache[name] = get_gemini_quaternary()

        elif name == "vision_5":
            _llm_cache[name] = get_gemini_fifth()

        elif name == "text":
            _llm_cache[name] = get_xiaomi_mimo()

        else:
            raise ValueError(f"Unknown LLM name: {name}")

    return _llm_cache[name]



VISION_LLM_POOL = [
    "vision_1",
    "vision_2",
    "vision_3",
    "vision_4",
    "vision_5",
]

# ===================================================================
# VECTOR RETRIEVER
# ===================================================================

def get_retriever(k: int = 8):
    return get_vectorstore().as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


# ===================================================================
# DOCUMENT RESOLUTION
# ===================================================================

def resolve_retrieved_documents(
    docs: List[Document],
    image_docstore: Dict,
) -> Dict:

    text_blocks = []
    table_blocks = []
    images_summary = []
    images_for_llm = []

    for d in docs:
        doc_type = d.metadata.get("type")

        if doc_type == "text":
            text_blocks.append(d.page_content)

        elif doc_type == "table":
            table_blocks.append(d.page_content)

        elif doc_type == "image":
            image_id = d.metadata.get("image_id")
            images_summary.append(d.page_content)

            if image_id and image_id in image_docstore:
                images_for_llm.append({
                    "image_id": image_id,
                    "base64": image_docstore[image_id]["base64"],
                    "caption": d.metadata.get("caption"),
                    "context": d.metadata.get("context"),
                    "ocr_text": d.metadata.get("ocr_text"),
                })

    return {
        "texts_for_llm": text_blocks,
        "tables_for_llm": table_blocks,
        "images_summary": images_summary,
        "images_for_llm": images_for_llm,
    }


# ===================================================================
# VISION RESULT SCHEMA
# ===================================================================

class VisionResult(BaseModel):
    image_id: str
    relevance: float = Field(ge=0.0, le=1.0)
    answer: str
    reason: Optional[str] = ""


# ===================================================================
# VISION PROMPT
# ===================================================================

def build_vision_prompt(
    query: str,
    image_id: str,
    caption: str,
    ocr_text: str,
    context: str,
    base64_image: str,
) -> str:

    return f"""
You are an expert industrial vision extraction system.

TASK:
- Judge relevance of the image to the query
- Extract visible answer only (no inference)

QUERY:
{query}

IMAGE ID:
{image_id}

CAPTION:
{caption or "None"}

OCR TEXT:
{ocr_text or "None"}

CONTEXT:
{context or "None"}

IMAGE (base64):
{base64_image}

Return ONLY valid JSON:
{{
  "image_id": "{image_id}",
  "relevance": <float 0-1>,
  "answer": "<visible text or empty>",
  "reason": "<short justification>"
}}
""".strip()


# ===================================================================
# SAFE JSON PARSER
# ===================================================================

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def safe_load_json(text: str) -> Dict:
    match = _JSON_RE.search(text)
    if not match:
        raise ValueError("Vision LLM returned invalid JSON")

    data = json.loads(match.group())
    return VisionResult(**data).dict()


# ===================================================================
# VISION EXECUTION WITH FALLBACK
# ===================================================================

def run_vision_with_fallback(
    query: str,
    images_for_llm: List[Dict],
) -> List[Dict]:

    results = []

    for img in images_for_llm:
        success = False

        for llm_name in VISION_LLM_POOL:
            try:
                llm = get_llm(llm_name)

                prompt = build_vision_prompt(
                    query=query,
                    image_id=img["image_id"],
                    caption=img.get("caption"),
                    ocr_text=img.get("ocr_text"),
                    context=img.get("context"),
                    base64_image=img["base64"],
                )

                resp = llm.invoke(prompt)
                parsed = safe_load_json(resp.content)
                results.append(parsed)

                success = True
                break

            except Exception:
                continue

        if not success:
            results.append({
                "image_id": img["image_id"],
                "relevance": 0.0,
                "answer": "",
                "reason": "All vision models exhausted"
            })

    return results


# ===================================================================
# IMAGE SELECTION
# ===================================================================

def select_images_and_answers(
    vision_results: List[Dict],
    threshold: float = 0.8,
) -> Tuple[List[Dict], List[Dict]]:

    image_docstore = get_image_docstore()

    selected_images = []
    image_answers = []

    for r in vision_results:
        if r["relevance"] >= threshold:
            img_id = r["image_id"]

            if img_id in image_docstore:
                selected_images.append({
                    "image_id": img_id,
                    "base64": image_docstore[img_id]["base64"],
                })

            if r.get("answer"):
                image_answers.append({
                    "image_id": img_id,
                    "answer": r["answer"]
                })

    return selected_images, image_answers


# ===================================================================
# QUERY REFINER
# ===================================================================

class OptimizedQuery(BaseModel):
    optimized_query: str


def refine_query(user_input: str) -> str:
    """
    Robust query refinement.
    Never crashes even if LLM returns junk.
    """

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite the user question into ONE English search query "
            "for a technical maintenance manual. "
            "Do not explain. Do not add thoughts."
        ),
        ("human", "{q}")
    ])

    try:
        llm = get_llm("vision_5")  # Gemini 2.5 Flash
        response = (prompt | llm | StrOutputParser()).invoke({"q": user_input})

        return response.strip().replace("\n", " ")[:300]

    except Exception:
        # absolute fallback
        return user_input


# ===================================================================
# FINAL ANSWER PROMPT
# ===================================================================

def build_answer_prompt(inputs: Dict) -> str:

    text_block = (
        "\n\n".join(inputs["texts_for_llm"])
        if inputs["texts_for_llm"]
        else "No relevant text found."
    )

    table_block = (
        "\n\n".join(inputs["tables_for_llm"])
        if inputs["tables_for_llm"]
        else "No relevant tables found."
    )

    image_block = (
        "\n\n".join(inputs["images_summary"])
        if inputs["images_summary"]
        else "No relevant images found."
    )

    return f"""
You are an industrial maintenance assistant.

QUESTION:
{inputs["query"]}

TEXT:
{text_block}

TABLES:
{table_block}

IMAGES:
{image_block}

If missing, say:
"I could not find this information in the manual."
""".strip()



# ===================================================================
# FINAL MERGE
# ===================================================================

def merge_outputs(x: Dict) -> Dict:
    answer = x["llm_answer"]
    images, image_answers = select_images_and_answers(x["vision_results"])

    if image_answers:
        answer += "\n\nFrom the images:\n"
        for a in image_answers:
            answer += f"- {a['answer']}\n"

    return {
        "answer": answer.strip(),
        "images": images
    }


# ===================================================================
# FINAL RAG CHAIN
# ===================================================================

def build_rag_chain():

    retriever = get_retriever()

    return (
        RunnableLambda(refine_query)
        |
        RunnableMap({
            "query": RunnablePassthrough(),
            "docs": retriever,
        })
        |
        RunnableLambda(
            lambda x: {
                **resolve_retrieved_documents(
                    x["docs"],
                    get_image_docstore()
                ),
                "query": x["query"],
            }
        )
        |
        RunnableMap({
            "llm_answer": (
                RunnableLambda(build_answer_prompt)
                | get_llm("text")
                | StrOutputParser()
            ),
            "vision_results": RunnableLambda(
                lambda x: run_vision_with_fallback(
                    x["query"],
                    x["images_for_llm"]
                )
            ),
        })
        |
        RunnableLambda(merge_outputs)
    )
