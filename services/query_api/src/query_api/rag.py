"""OpenAI embedding and RAG answer generation for podcast transcript search."""

from typing import List

from openai import OpenAI

from query_api.schemas import ChunkResult

RAG_SYSTEM_PROMPT = """You are the AI archive assistant for "The Brilliantly Dumb Show" podcast.
Answer the user's question using ONLY the provided transcript excerpts.

Rules:
1. Ground every factual claim in the provided excerpts and cite sources inline using [1], [2], etc.
2. Mention speaker names and episode context naturally when relevant.
3. If the excerpts do not contain enough information to answer the question, say so clearly instead of guessing.
4. Keep answers concise, direct, and easy to scan.
"""


def _format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def embed_query(client: OpenAI, query: str, model: str) -> List[float]:
    response = client.embeddings.create(model=model, input=query)
    return response.data[0].embedding


def generate_rag_answer(
    client: OpenAI,
    query: str,
    sources: List[ChunkResult],
    model: str,
) -> str:
    if not sources:
        return "I couldn't find any matching podcast clips in the archive for that query."

    context_blocks = []
    for idx, chunk in enumerate(sources, start=1):
        ts = _format_timestamp(chunk.start_time)
        url = chunk.youtube_timestamp_url or ""
        context_blocks.append(
            f"[{idx}] Episode: {chunk.episode_id} | Speaker: {chunk.speaker_name} | "
            f"Time: {ts} | Similarity: {chunk.similarity:.2f} | URL: {url}\n"
            f"{chunk.text_content}"
        )

    user_prompt = (
        f"Question: {query}\n\n"
        f"Transcript Excerpts:\n\n" + "\n\n---\n\n".join(context_blocks)
    )

    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return (response.choices[0].message.content or "").strip()
