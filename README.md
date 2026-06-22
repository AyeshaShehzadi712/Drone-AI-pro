# Drone AI Pro – RAG Chatbot (FastAPI + Chroma + OpenAI)

A standalone, English-only retrieval-augmented chatbot for the Drone AI Pro
store. You store your content once; visitors ask questions and get answers
grounded in your data plus the store's offers and contact info.

## How it works

```
            ingest (one time / when content changes)
data/docs/ ─────────────────────────────────────────► Chroma (vectors + text)
                                                              │
visitor question ──► embed ──► find nearest chunks ──► OpenAI chat ──► answer
                                                          (English)
```

The current offers and contact details live as constants in `app/rag.py`
(`STORE_OFFERS` and `CONTACT_INFO`), so the bot can always quote exact figures
even if they aren't in the scraped knowledge base. Edit those blocks when a
promo changes.

## 1. Setup

```bash
cp .env.example .env          # then put your real OPENAI_API_KEY in it
pip install -r requirements.txt
```

In production set `ALLOWED_ORIGINS=https://www.droneaipro.com`.

## 2. Add your data

Drop your scraped content into `data/docs/`. Three formats work:

- `*.txt` / `*.md` — one file = one document
- `*.json` — a list of objects, each like:
  ```json
  [
    {"text": "We accept Visa, Mastercard and PayPal.", "title": "Payments", "url": "/payments"},
    {"text": "Orders ship within 24 hours.", "title": "Shipping", "url": "/shipping-delivery"}
  ]
  ```
  (`content` works as an alias for `text`; any extra scalar keys are kept as metadata.)

Then ingest:

```bash
python -m scripts.ingest            # add / update
python -m scripts.ingest --reset    # wipe and rebuild from scratch
```

Re-running is safe — chunks are upserted by a stable ID, not duplicated.

## 3. Run

```bash
uvicorn app.main:app --reload --port 8300
```

Or with Docker (persists vectors + docs in the `data/` volume):

```bash
docker compose up -d --build
```

> Note: `docker compose restart` does **not** reload `.env`.
> After editing `.env`, use `docker compose up -d --force-recreate`.

## 4. Test it

Open `widget/index.html` in a browser (set `API_BASE` at the top of its
`<script>` if the API isn't on `localhost:8300`), or hit the API directly:

```bash
curl -X POST http://localhost:8300/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What is your return policy?"}'
```

## API

`POST /chat`
```json
{
  "question": "What payment methods do you accept?",
  "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
}
```
Response:
```json
{
  "answer": "...",
  "sources": [{"text": "...", "metadata": {"source": "payments.txt"}, "score": 0.81}],
  "grounded": true
}
```
`grounded: false` means nothing relevant was retrieved (the answer, if any,
came from the offers/contact constants or a safe fallback). `GET /health`
returns the indexed count.

## Wiring into your site

Keep your OpenAI key on the server only — the browser never sees it; it only
talks to this API. For production behind Cloudflare/Ploi, run the container and
reverse-proxy `/chat` under your domain (e.g. `https://www.droneaipro.com/api/chat`)
so CORS stays simple and the key never leaves the server.

## Tuning

| Setting | What it does |
|---|---|
| `TOP_K` | how many chunks to retrieve (5 is a good start) |
| `MIN_SCORE` | drop weak matches; raise to ~0.25 once you have real data |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | re-ingest after changing these |
| `EMBEDDING_MODEL` | bump to `text-embedding-3-large` for higher accuracy at more cost |
| `CHAT_MODEL` | `gpt-4o-mini` is cheap/fast; `gpt-4o` for harder answers |
