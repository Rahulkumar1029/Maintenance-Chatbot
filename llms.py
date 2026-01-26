import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

# -------------------------------------------------------------------
# ENVIRONMENT
# -------------------------------------------------------------------

load_dotenv()


def _require_env(var_name: str) -> str:
    """
    Fail fast if a required environment variable is missing.
    """
    value = os.getenv(var_name)
    if not value:
        raise EnvironmentError(f"Missing required environment variable: {var_name}")
    return value


# -------------------------------------------------------------------
# GOOGLE GEMINI MODELS
# -------------------------------------------------------------------

def get_gemini_primary():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=_require_env("GOOGLE_API_KEY"),
    )


def get_gemini_secondary():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=_require_env("GOOGLE_API_KEY2"),
    )


def get_gemini_tertiary():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=_require_env("GOOGLE_API_KEY3"),
    )


def get_gemini_quaternary():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=_require_env("GOOGLE_API_KEY4"),
    )

def get_gemini_fifth():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=_require_env("GOOGLE_API_KEY5"),
    )


# -------------------------------------------------------------------
# OPENROUTER MODELS
# -------------------------------------------------------------------

def get_xiaomi_mimo():
    return ChatOpenAI(
        model="xiaomi/mimo-v2-flash:free",
        openai_api_key=_require_env("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
    )


def get_gemma_4b():
    return ChatOpenAI(
        model="google/gemma-3-4b-it:free",
        openai_api_key=_require_env("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
    )


# -------------------------------------------------------------------
# HUGGING FACE ROUTER MODELS
# -------------------------------------------------------------------

def get_qwen_vl():
    return ChatOpenAI(
        model="Qwen/Qwen3-VL-30B-A3B-Instruct:novita",
        openai_api_key=_require_env("HUGGINGFACE_API_KEY"),
        openai_api_base="https://router.huggingface.co/v1",
        temperature=0.2,
    )


def get_gemma_27b():
    return ChatOpenAI(
        model="google/gemma-3-27b-it:nebius",
        openai_api_key=_require_env("HUGGINGFACE_API_KEY"),
        openai_api_base="https://router.huggingface.co/v1",
        temperature=0.2,
    )


# -------------------------------------------------------------------
# DEFAULT / ROUTED MODEL (USED BY RAG)
# -------------------------------------------------------------------

def get_default_llm():
    """
    Default LLM for RAG unless overridden.
    """
    return get_gemma_4b()
