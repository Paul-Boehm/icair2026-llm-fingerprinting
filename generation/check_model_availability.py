"""Read-only check: which of the paper's model snapshots are still reachable via each API.
Does NOT generate any sequences, only lists available models (negligible/no cost).
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).parent / ".env")

TARGET_MODELS = {
    "openai": [
        "gpt-3.5-turbo-0125",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "gpt-5-2025-08-07",
        "gpt-5-nano-2025-08-07",
    ],
    "deepseek": [
        "deepseek-chat",
        "deepseek-reasoner",
    ],
    "gemini": [
        "gemini-2.5-flash",
        "gemini-2.5-flash-preview-05-20",
    ],
}


def check(provider: str, client: OpenAI, targets: list[str]) -> None:
    print(f"\n=== {provider} ===")
    try:
        available = {m.id for m in client.models.list().data}
    except Exception as e:
        print(f"  Could not list models: {e}")
        return
    for name in targets:
        status = "OK  available" if name in available else "--  NOT in model list"
        print(f"  {status}: {name}")
    extra = sorted(m for m in available if any(k in m.lower() for k in ["deepseek", "gpt-4.1", "gpt-5", "gpt-3.5", "gemini-2.5", "gemini-3"]))
    if extra:
        print(f"  (related models actually offered right now: {extra})")


if __name__ == "__main__":
    if os.getenv("OPENAI_API_KEY"):
        check("OpenAI", OpenAI(api_key=os.getenv("OPENAI_API_KEY")), TARGET_MODELS["openai"])
    else:
        print("\n=== OpenAI === skipped (no OPENAI_API_KEY in .env)")

    if os.getenv("DEEPSEEK_API_KEY"):
        check(
            "DeepSeek",
            OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com"),
            TARGET_MODELS["deepseek"],
        )
    else:
        print("\n=== DeepSeek === skipped (no DEEPSEEK_API_KEY in .env)")

    if os.getenv("GOOGLE_API_KEY"):
        check(
            "Gemini",
            OpenAI(
                api_key=os.getenv("GOOGLE_API_KEY"),
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
            TARGET_MODELS["gemini"],
        )
    else:
        print("\n=== Gemini === skipped (no GOOGLE_API_KEY in .env)")
