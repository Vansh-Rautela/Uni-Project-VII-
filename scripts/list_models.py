"""List the models each configured provider actually offers.

Run with ``make llm-models``. Exists because provider model ids change often
and guessing one produces a confusing 404 at request time rather than a clear
configuration error. Use the output to fill in ``LLM_*`` in ``.env``.
"""

from __future__ import annotations

import asyncio

from app.core.config import get_settings


async def list_ollama(host: str) -> list[str]:
    import ollama

    response = await ollama.AsyncClient(host=host).list()
    return sorted(m.model or "" for m in response.models)


async def list_groq(api_key: str) -> list[str]:
    import groq

    client = groq.AsyncGroq(api_key=api_key)
    try:
        return sorted(m.id for m in (await client.models.list()).data)
    finally:
        await client.close()


async def list_gemini(api_key: str) -> list[str]:
    from google import genai

    client = genai.Client(api_key=api_key)
    names: list[str] = []
    for model in await client.aio.models.list():
        actions = model.supported_actions or []
        if not actions or "generateContent" in actions:
            names.append((model.name or "").removeprefix("models/"))
    return sorted(names)


async def list_anthropic(api_key: str | None) -> list[str]:
    import anthropic

    client = anthropic.AsyncAnthropic(api_key=api_key) if api_key else anthropic.AsyncAnthropic()
    try:
        return [m.id async for m in client.models.list()]
    finally:
        await client.close()


async def main() -> None:
    s = get_settings()
    print(f"configured routes: {s.llm_default} (default)")
    for slot, spec in sorted(
        (k, v) for k, v in {
            "supervisor": s.llm_supervisor, "knowledge": s.llm_knowledge, "task": s.llm_task,
            "analysis": s.llm_analysis, "verification": s.llm_verification,
            "nlp": s.llm_nlp, "memory": s.llm_memory,
        }.items() if v
    ):
        print(f"  {slot:<13} {spec}")
    print()

    jobs: dict[str, object] = {"ollama": list_ollama(s.ollama_host)}
    if s.groq_api_key:
        jobs["groq"] = list_groq(s.groq_api_key.get_secret_value())
    if s.gemini_api_key:
        jobs["gemini"] = list_gemini(s.gemini_api_key.get_secret_value())
    jobs["anthropic"] = list_anthropic(
        s.anthropic_api_key.get_secret_value() if s.anthropic_api_key else None
    )

    results = await asyncio.gather(*jobs.values(), return_exceptions=True)  # type: ignore[arg-type]
    for provider, result in zip(jobs, results, strict=True):
        if isinstance(result, BaseException):
            reason = str(result).splitlines()[0][:90] or type(result).__name__
            print(f"{provider}: unavailable -- {reason}")
            continue
        print(f"{provider}: {len(result)} model(s)")
        for name in result:
            print(f"  {provider}:{name}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
