# Video RAG Chat

Chat with YouTube videos that actually remembers what you asked and tells you exactly where to look.

## What it does

- Drop a YouTube video ID, load the transcript, start chatting
- It remembers your conversation (so "why?" actually works as a follow-up)
- Gives timestamps with every answer so you can verify
- Won't crash when you hit rate limits (learned that the hard way)

## Why I built it this way

Started from a basic tutorial. Felt clunky. Fixed the parts that annoyed me:

**Memory** — Added conversation history so follow-ups make sense. No more repeating the full question every time.

**Query rewriting** — When you ask "what about that?" it figures out what "that" means from context before searching.

**Better search** — Switched to MMR instead of basic similarity. Gets you different angles, not the same chunk 3 times.

**Timestamps** — Every answer cites the video. No more blind trust.

**Retry logic** — Built a decorator because back-to-back LLM calls kept crashing. Now it waits and retries instead of dying.

## Stack

- Gemini 2.0 Flash for the brain
- FAISS for vectors
- LangChain for the pipeline
- Streamlit for the UI (had AI help with the CSS, not gonna lie)

## Run it

```bash
pip install -r requirements.txt
# add GOOGLE_API_KEY to .env
streamlit run app.py