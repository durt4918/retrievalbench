"""Optional Live Gemini synthesis client (strictly header-authenticated via x-goog-api-key)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from packages.contracts.schemas import RetrievalTrace, RuntimeMode

GEMINI_GENERATE_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


class GeminiClientError(RuntimeError):
    """Sanitized error raised when Live Gemini synthesis fails."""


def build_grounded_prompt(query: str, trace: RetrievalTrace) -> str:
    """Construct a grounded synthesis prompt strictly bounded to retrieved hit excerpts."""
    context_blocks: list[str] = []
    for hit in trace.hits:
        excerpt = " ".join(hit.text.strip().split())
        if len(excerpt) > 600:
            excerpt = excerpt[:597].rstrip() + "..."
        context_blocks.append(
            f"[{hit.doc_id} | {hit.service} | {hit.version} | {hit.status.value} | "
            f"{hit.section_title}]\n{excerpt}"
        )

    joined_context = "\n\n".join(context_blocks)
    return (
        "You are RetrievalBench's grounded engineering assistant.\n"
        "Answer the user query using ONLY facts explicitly stated in the retrieved excerpts.\n"
        "Cite supporting doc IDs inline like [doc-001].\n"
        "Never extrapolate, invent version numbers, error codes, or thresholds, or rely on "
        "outside knowledge.\n"
        "If the retrieved excerpts do not contain enough evidence to answer the query "
        "accurately, respond starting with 'ABSTAIN:' followed by a short reason.\n\n"
        f"Query: {query}\n\n"
        f"Retrieved Excerpts:\n{joined_context}\n\n"
        "Grounded Answer:"
    )


def _extract_candidate_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise GeminiClientError("Gemini response contained no candidates")
    first = candidates[0]
    if not isinstance(first, dict):
        raise GeminiClientError("Gemini candidate payload malformed")
    content = first.get("content")
    if not isinstance(content, dict):
        raise GeminiClientError("Gemini candidate missing content")
    parts = content.get("parts")
    if not isinstance(parts, list) or not parts:
        raise GeminiClientError("Gemini candidate missing parts")
    texts = [
        str(part["text"]).strip()
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip()
    ]
    if not texts:
        raise GeminiClientError("Gemini candidate contained empty text")
    return " ".join(texts).strip()


async def synthesize_grounded_trace(
    *,
    query: str,
    trace: RetrievalTrace,
    api_key: str,
    model: str = "gemini-2.0-flash",
    client: httpx.AsyncClient | None = None,
) -> RetrievalTrace:
    """Synthesize a grounded answer via Gemini REST API for non-abstained traces."""
    if not api_key or not api_key.strip():
        raise ValueError("api_key must be non-empty for Live Gemini synthesis")

    # Never call Gemini to fabricate an answer when retrieval abstained or found zero hits.
    if trace.abstained or not trace.hits:
        return trace.model_copy(update={"mode": RuntimeMode.LIVE})

    url = GEMINI_GENERATE_ENDPOINT_TEMPLATE.format(model=model.strip() or "gemini-2.0-flash")
    headers = {
        "x-goog-api-key": api_key.strip(),
        "Content-Type": "application/json",
    }
    body = {
        "contents": [{"parts": [{"text": build_grounded_prompt(query, trace)}]}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 256,
        },
    }

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=10.0)
    try:
        response = await http_client.post(url, headers=headers, json=body)
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError as exc:
        raise GeminiClientError(
            f"Gemini API returned HTTP {exc.response.status_code}"
        ) from None
    except httpx.HTTPError as exc:
        raise GeminiClientError(
            f"Gemini API network error: {type(exc).__name__}"
        ) from None
    finally:
        if owns_client:
            await http_client.aclose()

    synthesized = _extract_candidate_text(payload)
    if synthesized.upper().startswith("ABSTAIN:"):
        return trace.model_copy(
            update={
                "abstained": True,
                "abstention_reason": synthesized,
                "answer_summary": synthesized,
                "supported_claims": 0,
                "total_claims": 0,
                "faithfulness_score": 1.0,
                "mode": RuntimeMode.LIVE,
            }
        )

    return trace.model_copy(
        update={
            "answer_summary": synthesized,
            "mode": RuntimeMode.LIVE,
        }
    )


async def synthesize_traces(
    *,
    query: str,
    traces: list[RetrievalTrace],
    api_key: str,
    model: str = "gemini-2.0-flash",
) -> list[RetrievalTrace]:
    """Concurrently synthesize grounded Gemini answers for all non-abstained traces."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        return list(
            await asyncio.gather(
                *(
                    synthesize_grounded_trace(
                        query=query,
                        trace=trace,
                        api_key=api_key,
                        model=model,
                        client=client,
                    )
                    for trace in traces
                )
            )
        )
