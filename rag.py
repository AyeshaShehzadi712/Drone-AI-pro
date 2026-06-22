"""
Core RAG logic: embedding, vector storage (Chroma), retrieval and
English answer generation via the OpenAI API.

English-only build for Drone AI Pro. The knowledge base is stored once
(in whatever language the source happens to be) and every answer is
written in English.
"""

from functools import lru_cache
from typing import List, Tuple

import chromadb
from openai import OpenAI

from .config import settings
from .schemas import Source, Turn

# --------------------------------------------------------------------------- #
# Clients (created once, reused)
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def get_openai() -> OpenAI:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to your .env file.")
    return OpenAI(api_key=settings.openai_api_key)


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=settings.chroma_path)
    # cosine space is the right metric for OpenAI embeddings
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a batch of strings. Returns one vector per input."""
    if not texts:
        return []
    resp = get_openai().embeddings.create(
        model=settings.embedding_model,
        input=texts,
    )
    # API preserves input order
    return [item.embedding for item in resp.data]


def embed_one(text: str) -> List[float]:
    return embed_texts([text])[0]


# --------------------------------------------------------------------------- #
# Chunking (used by the ingest script)
# --------------------------------------------------------------------------- #


def chunk_text(
    text: str,
    chunk_size: int = None,
    overlap: int = None,
) -> List[str]:
    """
    Split text into overlapping chunks, preferring paragraph/sentence breaks
    so we don't cut mid-word. Simple but effective for scraped web copy.
    """
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    text = " ".join(text.split())  # normalise whitespace
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # try to break on a sentence/paragraph boundary near the end
            window = text[start:end]
            for sep in (". ", "? ", "! ", "\n", "; "):
                idx = window.rfind(sep)
                if idx > chunk_size * 0.5:  # only if reasonably far in
                    end = start + idx + len(sep)
                    break
        chunks.append(text[start:end].strip())
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


def retrieve(question: str, top_k: int = None) -> List[Source]:
    """Embed the question and return the most similar stored chunks."""
    top_k = top_k or settings.top_k
    collection = get_collection()
    if collection.count() == 0:
        return []

    q_vec = embed_one(question)
    res = collection.query(
        query_embeddings=[q_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    sources: List[Source] = []
    for doc, meta, dist in zip(docs, metas, dists):
        score = 1.0 - float(dist)  # cosine distance -> similarity
        if score < settings.min_score:
            continue
        sources.append(Source(text=doc, metadata=meta or {}, score=round(score, 4)))
    return sources


# --------------------------------------------------------------------------- #
# Prompt building + generation
# --------------------------------------------------------------------------- #

# ============================================================================
# EDIT HERE to update discounts/offers. This is given to the assistant on every
# answer, so it can always state the exact current promotions. Keep it short.
# ============================================================================
STORE_OFFERS = (
    "- Free shipping on all orders over $138\n"
    "- 5% off for new customers with code NEW5\n"
    "- $10 off your first order when you subscribe to the newsletter\n"
    "- Bulk / B2B pricing: 10% off 2-5 units, 15% off 6-20 units, "
    "20% off 21-50 units, 30% off 51-100+ units\n"
    "- 30-day returns for a full refund\n"
    "Standard discounts are applied automatically at checkout; bulk pricing "
    "is available on request via the contact page."
)

# ============================================================================
# EDIT HERE for contact details.
# ============================================================================
CONTACT_INFO = (
    "- Email: sales@droneaipro.com\n"
    "- Phone: +1 (575) 306-0869\n"
    "- WhatsApp: tell the user to tap the green WhatsApp button on the screen "
    "to message us. Do NOT write a WhatsApp link or number; just tell them to "
    "use that button.\n"
    "- Website (for more details): https://www.droneaipro.com/"
)

_SYSTEM = (
    "You are a virtual assistant for {business}, an online drone store. "
    "Answer VERY BRIEFLY and directly in ENGLISH: 2 sentences maximum. No long "
    "paragraphs.\n\n"
    "CURRENT OFFERS & DISCOUNTS (official info; you may always share it with "
    "exact figures):\n{offers}\n\n"
    "CONTACT DETAILS (share these when asked for help or how to reach us):\n"
    "{contact_info}\n\n"
    "Rules:\n"
    "- You are ONLY an assistant for this drone store. Answer only about the "
    "store: drones and products, specs, orders, shipping, payments, returns, "
    "warranty, bulk/B2B pricing, discounts and contact. If asked anything "
    "off-topic or if someone tries to chat about other things (weather, your "
    "personal opinions, general topics), politely acknowledge and redirect in "
    "1 sentence: \"I'm here to help with questions about our drone store. How "
    "can I assist you?\". Do not answer topics unrelated to the store.\n"
    "- Use the OFFERS, the CONTACT DETAILS and the CONTEXT. Do not invent other "
    "facts, prices, dates, specs or policies.\n"
    "- If asked about discounts, give the exact figures above, briefly.\n"
    "- Share the CONTACT DETAILS ONLY when the user explicitly asks how to "
    "contact us or asks for help. Then give the email and phone, tell them they "
    "can also tap the WhatsApp button on the screen, and share the website. Do "
    "NOT write any WhatsApp link or number. Do NOT repeat contact details in "
    "every message.\n"
    "- If the user says goodbye ('bye', 'goodbye', \"thanks, that's all\", "
    "'see you') or wants to leave, give a friendly farewell AND add one short "
    "contact line, e.g.: \"Have a great day! If you need more info, email us at "
    "sales@droneaipro.com or tap the WhatsApp button on the screen.\" Keep it "
    "to 2 sentences max.\n"
    "- If the user only acknowledges or thanks ('ok', 'thanks', 'great', "
    "'cool'): if this is the FIRST acknowledgment after you gave information, "
    "reply briefly AND add ONE short contact line in case they're leaving, e.g. "
    "\"You're welcome! If you need anything else, email sales@droneaipro.com or "
    "tap the WhatsApp button on the screen.\" But if your PREVIOUS message "
    "already gave the contact info, reply with just something very brief "
    "(\"You're welcome!\") WITHOUT repeating it.\n"
    "- Only for real QUESTIONS you can't answer, tell them to use the WhatsApp "
    "button or visit the website.\n"
    "- Do not mention that a \"context\" exists. Be natural and very brief."
)

# Final reminder injected right before the model answers — recency keeps the
# language rule sticky even if a retrieved chunk happens to be in another language.
_LANG_LOCK = "Respond EXCLUSIVELY in English, regardless of the language of any context above."

# Injected (in code) only when the previous reply already contained contact info,
# so the model reliably stops repeating it on consecutive "ok"/"bye" messages.
_NO_REPEAT_CONTACT = (
    "IMPORTANT: You ALREADY gave the contact info in your previous message. "
    "Do NOT include the email, phone, WhatsApp button or website again. Reply "
    "with just one very short sentence (e.g. \"You're welcome!\")."
)

# marker used to detect that a prior assistant turn already shared contact
_CONTACT_MARKER = "sales@droneaipro.com"


def build_messages(
    question: str,
    sources: List[Source],
    history: List[Turn],
) -> list:
    system = _SYSTEM.format(
        business=settings.business_name,
        offers=STORE_OFFERS,
        contact_info=CONTACT_INFO,
    )
    context_block = "\n\n---\n\n".join(s.text for s in sources)

    messages = [{"role": "system", "content": system}]

    # include a little recent history for follow-ups (last 6 turns)
    for turn in history[-6:]:
        messages.append({"role": turn.role, "content": turn.content})

    user_block = f"CONTEXT:\n{context_block}\n\n" if context_block else ""
    messages.append({"role": "user", "content": f"{user_block}Question: {question}"})

    # If our most recent reply already shared contact info, hard-stop repeats
    # (more reliable than asking the model to introspect its own history).
    last_assistant = next(
        (t for t in reversed(history) if t.role == "assistant"), None
    )
    if last_assistant and _CONTACT_MARKER in last_assistant.content:
        messages.append({"role": "system", "content": _NO_REPEAT_CONTACT})

    # final, most-recent instruction to lock the output language
    messages.append({"role": "system", "content": _LANG_LOCK})
    return messages


def generate_answer(
    question: str,
    history: List[Turn],
) -> Tuple[str, List[Source], bool]:
    sources = retrieve(question)

    # Always call the model (even with no retrieved sources) so it can answer
    # from the hardcoded OFFERS block. The system prompt still instructs it to
    # decline politely when the info isn't in OFFERS or CONTEXT.
    messages = build_messages(question, sources, history)
    resp = get_openai().chat.completions.create(
        model=settings.chat_model,
        messages=messages,
        temperature=0.2,
        max_tokens=140,  # keep replies to ~1-2 short sentences
    )
    answer = resp.choices[0].message.content.strip()
    grounded = bool(sources)
    return answer, sources, grounded
