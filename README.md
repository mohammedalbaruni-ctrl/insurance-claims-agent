# Insurance Claims Agent

A small GenAI assistant for an insurance company: it answers policy questions from
the policy wordings (RAG), looks up claims in a database, and can open a new claim,
deciding on its own which tool to use. It runs on a local open-weight model through
Ollama, so it needs no paid API and no data leaves the machine.

The insurer and its policies are **fictional**, written for this project.

Built with LangGraph, LangChain, FastAPI, SQLite and Ollama (Qwen 3.5).

## What it does

```
you> What's the deductible if my car gets stolen?
  (tools: search_policy_documents)
bot> 10% of the claim amount, with a minimum of EUR 250 [motor.md > Deductible].

you> What's happening with claim CLM-2001?
  (tools: get_claim_status)
bot> CLM-2001 is IN_REVIEW. It was opened on 2 Oct 2026 for EUR 1,850.

you> Open a claim on POL-0999, someone scratched my door, about 400 EUR.
  (tools: open_claim)
bot> I can't open it: policy POL-0999 ended on 31 Dec 2024.
```

## How it works

```mermaid
flowchart LR
    U[User / REST client] -->|POST /chat| API[FastAPI<br/>auth, validation, request id]
    API --> G
    subgraph G[LangGraph agent]
        A[agent node<br/>LLM decides] -->|tool calls| T[tools node]
        T --> A
        A -->|final answer| E((end))
    end
    T --> R[search_policy_documents<br/>BM25 or embeddings]
    T --> S[get_claim_status / open_claim<br/>SQLite]
    R --> D[(policy chunks)]
    G <--> M[(session memory<br/>checkpointer)]
```

1. **Ingestion** (`app/ingest.py`): policy documents are split into one chunk per
   section (Deductible, Exclusions, ...). Policy wordings are already organised by
   topic, so a section is a natural unit and makes citations readable.
2. **Retrieval** (`app/retriever.py`): two retrievers behind one interface.
   BM25 keyword ranking works offline and is deterministic, which makes it testable
   in CI. The embedding retriever uses `nomic-embed-text` via Ollama for semantic
   matching.
3. **Agent** (`app/agent.py`): a LangGraph state machine. The model sees the
   conversation and either answers or requests tool calls; the tools node runs them
   and loops back. A checkpointer keeps each session's history, so follow-up
   questions work. A step limit stops runaway loops.
4. **Tools** (`app/tools.py`): every tool validates its arguments with Pydantic
   before touching the database. Business rules (for example, no claims on an
   expired policy) are enforced in code, not left to the model.
5. **API** (`app/api.py`): FastAPI with API-key auth, input validation, and a
   request id returned on every response.

## Security and data protection

- Secrets come from environment variables (`.env`, never committed). The API key is
  compared in constant time.
- Personal data (emails, phone numbers, Italian tax codes, IBANs) is masked before
  anything is written to the logs (`app/redact.py`).
- Policyholders are stored as pseudonymous references, not names.
- Tool inputs are validated against strict formats, so the model cannot pass
  arbitrary strings into SQL. Queries are parameterised anyway.
- The model runs locally, so policy and claim data never go to an external API.
- The Docker image runs as a non-root user.

## Observability

Logs are JSON, one line per event, each carrying the request id. Every graph node and
tool call is logged with its duration, so a single conversation turn can be traced:

```json
{"request_id": "65c28592b328", "msg": "span", "span": "tool.search_policy_documents", "ms": 0.4, "product": "MOTOR"}
```

## Evaluation

Two labelled datasets live in `data/eval/`.

**Retrieval** (`python -m scripts.eval_retrieval`): 20 questions, each labelled with
the section that answers it.

| Retriever | hit@3 | MRR |
|---|---|---|
| BM25, no stemming (first version) | 0.85 | 0.754 |
| BM25 + plural folding (current) | 0.90 | 0.796 |

The first version missed "burst pipe" because the policy says "pipes". The agent
then correctly said it couldn't find an answer instead of making one up, but the
answer was still wrong, so I added light plural folding. The two remaining misses
are synonym gaps ("stolen" vs. "theft", "leave it empty" vs. "unoccupied") that
keyword search can't bridge; that's the case for the embedding retriever
(`--embeddings`). A test in CI fails if BM25 drops below 0.80, so changes to
chunking or ranking can't quietly make retrieval worse.

**Agent, end to end** (`python -m scripts.eval_agent`, needs Ollama): 7 cases that
check whether the agent picked the right tool and whether the answer contains the
required facts (amounts, statuses), including a refusal case (expired policy) and an
out-of-scope question.

Results on my laptop (RTX 2060, 6 GB VRAM), December 2026:

| Model | Passed | Typical time per question |
|---|---|---|
| Qwen 3.5 4B (Q4_K_M) | 7/7 | ~5 s |
| Qwen 3.5 9B (Q4_K_M) | 7/7 | ~40 s |

Both models picked the right tool every time. The 9B model doesn't fit in 6 GB of
VRAM (only 16 of 33 layers on the GPU), so it is about 8x slower for no gain on this
task; the 4B model is the default. The first question of each run is slower because
it includes loading the model.

Two things the first run taught me: the retrieval fix above, and that my grader was
too strict. On the expired-policy case both models answered correctly but phrased
it differently ("no longer active", "December 31, 2024"), so the check now looks
for the year rather than an exact phrase. Grading free text with string matching
is brittle; an LLM-as-judge step would be the next improvement.

## Tests

```bash
pip install ".[dev]"
pytest -v
```

23 tests, no model needed. The agent tests use a scripted model that returns
pre-written replies, which checks the graph wiring (tool routing, memory, error
handling, auth) deterministically. GitHub Actions runs them on every push.

## Run it

You need Python 3.11+ and [Ollama](https://ollama.com).

```bash
ollama pull qwen3.5:4b          # chat model with tool calling (any Ollama model that supports tools works)
ollama pull nomic-embed-text    # only for the embedding retriever

pip install ".[dev]"
cp .env.example .env            # then set ICA_API_KEY

python -m app.ingest            # build the database
python -m scripts.chat          # chat in the terminal
uvicorn app.api:app --reload    # or run the API at http://localhost:8000/docs
```

API example:

```bash
curl -X POST localhost:8000/chat \
  -H "X-API-Key: $ICA_API_KEY" -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "Is flood covered by the home policy?"}'
```

With Docker: `docker compose up -d`, then `docker compose exec ollama ollama pull qwen3.5:4b`.

## Limitations and next steps

- In-memory session storage: conversations are lost on restart. Next step: the
  LangGraph SQLite or Postgres checkpointer.
- Small, synthetic corpus. Real policy wordings are long PDFs; they would need PDF
  parsing and smaller, overlapping chunks.
- Hybrid retrieval (BM25 + embeddings, merged with reciprocal rank fusion) would
  likely fix the vocabulary misses above without losing BM25's precision on exact
  terms like "CAI" or "PIR".
- No human approval step before `open_claim`. In production, a write action like
  this should pause for confirmation (LangGraph supports interrupts for this).
- Small local models sometimes skip the search tool and answer from memory. The
  agent eval measures this; a stricter graph (forced retrieval before answering
  coverage questions) is the fix if the rate is too high.

## Project layout

```
app/
  agent.py          LangGraph graph and system prompt
  api.py            FastAPI app
  config.py         settings from env
  ingest.py         chunking and indexing
  llm.py            Ollama model + scripted model for tests
  observability.py  JSON logs, request ids, timing spans
  redact.py         personal-data masking
  retriever.py      BM25 and embedding retrievers
  store.py          SQLite schema and queries
  tools.py          the three agent tools
data/policies/      fictional policy wordings
data/eval/          labelled eval sets
scripts/            chat, eval_retrieval, eval_agent
tests/              pytest suite
```

## Author

Mohamed Elbarouni, MSc Management Engineering, LIUC. Built as a hands-on project in
agentic AI for insurance, after three years working on ERP implementations.

## License

MIT. See [LICENSE](LICENSE).
