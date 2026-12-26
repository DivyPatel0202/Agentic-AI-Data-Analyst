import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def pick_llm(level: str) -> ChatOpenAI:
    """Return a Groq-backed chat model sized for the requested task complexity."""
    lvl = level.lower()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in the environment.")

    if lvl == "low":
        model = os.getenv("GROQ_MODEL_LOW", "openai/gpt-oss-20b")
    elif lvl in {"medium", "high"}:
        model = os.getenv("GROQ_MODEL_HIGH", "openai/gpt-oss-120b")
    else:
        raise ValueError(f"Unsupported level: {level}. Use 'low', 'medium', or 'high'.")

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=GROQ_BASE_URL,
        temperature=0,
    )
