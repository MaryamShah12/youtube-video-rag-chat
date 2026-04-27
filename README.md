# Video RAG Chat

Chat with any YouTube video using AI. It remembers your conversation, cites timestamps, and stays honest about what it doesn't know.

## What it does

- Paste a YouTube video ID and start asking questions about it
- Remembers what you asked before so follow-ups like "why?" actually work
- Every answer includes timestamps so you can verify directly in the video
- Handles rate limits gracefully by retrying instead of crashing

## How it works

```
YouTube Video ID
      │
      ▼
Transcript (YouTubeTranscriptApi)
      │
      ▼
2-minute time chunks → FAISS vector store (Gemini embeddings)
      │
      ▼
User asks a question
      │
      ├─ If follow-up → Query rewriting (uses chat history to resolve "that", "it", "why")
      │
      ▼
MMR Retrieval (top 3 diverse chunks)
      │
      ▼
Gemini 2.0 Flash generates answer with timestamps
      │
      ▼
Answer stored in conversation memory (RunnableWithMessageHistory)
```

Chunks are built from 2-minute windows instead of character count so timestamps stay accurate. MMR retrieval gets diverse chunks rather than the same passage three times. Follow-up questions get rewritten using chat history before hitting the retriever, so "what did he mean by that?" actually finds the right thing. A custom retry decorator handles rate limits silently instead of crashing mid-conversation.

## Evaluation (RAGAS)

Evaluated on [3Blue1Brown — "But what is a neural network?"](https://www.youtube.com/watch?v=aircAruvnKk) using 5 test cases.

| Metric | Score | What it means |
|---|---|---|
| Faithfulness | **1.00** | No hallucination — every claim is grounded in the transcript |
| Answer Relevancy | **0.63** | Answers are on-topic, though abstract content drifts slightly |
| Context Precision | **0.93** | Retriever fetches almost no junk |
| Context Recall | **1.00** | All needed information was successfully retrieved |

Evaluated using [RAGAS](https://github.com/explodinggradients/ragas) with Gemini 2.0 Flash as the judge.

## Stack

| Component | Tool |
|---|---|
| LLM | Gemini 2.0 Flash |
| Embeddings | Gemini embedding-001 |
| Vector store | FAISS |
| Pipeline | LangChain |
| UI | Streamlit |
| Evaluation | RAGAS |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Add your `GOOGLE_API_KEY` to a `.env` file before running.

## Project structure

```
├── First.py          # Transcript loading, chunking, retrieval, chains
├── app.py            # Streamlit UI
├── check.py          # RAGAS evaluation script
└── requirements.txt
```