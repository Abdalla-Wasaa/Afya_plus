# AfyaPlus Enterprise RAG-Powered Agent System

An audit-ready medical insurance verification and clinical routing agent
for AfyaPlus Health. Raw user input passes through a privacy-masking
middleware, a LangChain orchestration core, a functional tool space, and a
grounded LlamaIndex knowledge vault, producing a factually grounded,
compliance-safe response.

```
Incoming Raw User Input
        │
        ▼
1. Data-Masking Compliance Pipeline   (PII anonymization filter)
        │  anonymized string
        ▼
2. LangChain Orchestration Core       (ReAct agent + memory)
        │                        │
        │ dynamic tool calling   │ dynamic retrieval tool
        ▼                        ▼
3. Functional Tool Space     4. Grounded LlamaIndex Knowledge Vault
   (clinical math tools)        (ChromaDB-backed compliance retrieval)
        │                        │
        └───────────┬────────────┘
                     ▼
        Compliance De-masking Layer
                     │
                     ▼
        Final Factually Grounded Response
```

## Why this stack

| Concern | Choice | Rationale |
|---|---|---|
| Conversation LLM | **Ollama Cloud** (`langchain-ollama`) | Enterprise-controlled inference, no data sent to a third-party SaaS LLM provider; falls back to a local Ollama daemon for offline dev. |
| Vector storage | **ChromaDB** (`PersistentClient`) | Local, zero-ops persistent vector store — no external vector DB service to provision for a script-based system. |
| RAG framework | **LlamaIndex** | First-class semantic chunking (`SemanticSplitterNodeParser`), clean `VectorStoreIndex` / query-engine abstractions over Chroma. |
| Agent orchestration | **LangChain** (`create_agent`, LangGraph-backed) | Native tool-calling loop, first-class LangGraph checkpointer for memory, straightforward tool interop with LlamaIndex via a plain Python wrapper function. |
| Embeddings | **HuggingFace `all-MiniLM-L6-v2`** (local) | Avoids a second paid API purely for embeddings; fast enough for a knowledge base this size. |

No MCP server is used. An earlier prototype wrapped tools behind an MCP
stdio server; the capstone brief does not require MCP, so tools are now
plain `@tool`-decorated LangChain functions and the retriever is a direct
`StructuredTool` — one fewer moving part, one fewer process to manage.

## Orchestration design

- **Agent**: `langchain.agents.create_agent` builds a ReAct-style LangGraph
  agent from a `ChatOllama` model, the tool list, and a system prompt that
  tells the model (a) to treat PII placeholder tokens as opaque, (b) to
  always call the knowledge-base tool for policy questions and cite
  sources, and (c) to always call the math tools for dosage/BMI questions
  rather than compute them itself.
- **Memory**: an `InMemorySaver` LangGraph checkpointer, keyed by a
  `thread_id` on a `ConversationSession`. One session = one coherent
  multi-turn conversation; swapping in a persistent checkpointer
  (Sqlite/Postgres) later is a one-line change in
  `memory/session.py::build_checkpointer` with no changes anywhere else.
- **Tools**:
  - `calculate_medication_dose` / `calculate_bmi` — typed, docstringed,
    defensively validated clinical math (`tools/clinical_math.py`).
  - `query_compliance_knowledge_base` — wraps a LlamaIndex query engine
    over the Chroma-backed index, with a similarity cutoff
    (`MIN_SIMILARITY = 0.35`) so low-confidence retrieval returns an
    explicit "not documented" signal instead of a hallucinated answer, and
    every response is annotated with its source file(s).
- **Pipeline seam**: `pipeline.handle_message(agent, session, text)` is the
  only function that knows about masking + invoking the agent + demasking.
  `src/main.py` is a thin CLI loop around it. A future API (FastAPI/Flask)
  would import `build_agent()` once at startup and call
  `handle_message()` per request — no other code changes required.

## Token management

- `MAX_OUTPUT_TOKENS` (`.env`, default `512`) bounds `ChatOllama`'s
  `num_predict`, keeping responses short and cost/latency predictable in a
  clinical-routing context where answers should be concise.
- `AGENT_TEMPERATURE` defaults to `0.0` — deterministic, auditable output
  for a compliance-adjacent system.
- `RETRIEVAL_TOP_K` (default `3`) bounds how many chunks are pulled per RAG
  query, keeping the context window fed to the LLM small and relevant
  rather than dumping the whole knowledge base at it.
- `CHUNK_SIZE` / semantic breakpoint threshold keep individual chunks small
  enough that `top_k` results stay well within the model's context window
  even for the largest source document (the 37-page Data Protection Act
  PDF).

## Compliance guardrails

1. **Masking before anything else** — `privacy/masking.py::mask_text` runs
   on every raw user message before it reaches `agent.invoke(...)`. Kenyan
   mobile numbers (all common `+254`/`254`/`0` and spacing/hyphen
   variants) and email addresses are replaced with placeholder tokens
   (`<<PII_PHONE_0>>`, `<<PII_EMAIL_0>>`). The LLM, the tool layer, and the
   LangGraph checkpointer's persisted message history never see real PII.
2. **Grounded, cited answers only** — the knowledge-base tool refuses to
   answer below its similarity threshold rather than guess, and every
   answer names its source file — directly supporting Kenya Data
   Protection Act (2019) requirements around data minimization and not
   fabricating claims about a data subject's rights or the organization's
   obligations.
3. **De-masking only at the very end** — `pipeline.handle_message` calls
   `demask_text` exactly once, on the final approved response, right
   before it's returned/printed. Nothing upstream of that point ever
   operates on real PII.
4. **Defensive tool execution** — every custom tool validates its inputs
   and returns a clear error string on bad input instead of raising, so a
   malformed argument degrades gracefully instead of crashing the agent
   loop.

## Project layout

```
.
├── README.md                 # this file
├── requirements.txt
├── .env.example               # documented config, no secrets
├── data/
│   ├── knowledge_base/        # source manuals (txt + Data Protection Act PDF)
│   └── chroma_db/              # generated Chroma persistence (gitignored)
├── src/
│   ├── main.py                 # runnable entry point (script, not an API — yet)
│   └── afyaplus_agent/
│       ├── config.py            # env-driven settings, validated once
│       ├── pipeline.py          # mask -> agent.invoke -> demask
│       ├── privacy/             # masking.py
│       ├── rag/                 # ingest.py, retriever.py
│       ├── tools/                # clinical_math.py
│       ├── memory/               # session.py
│       └── agent/                 # orchestrator.py
└── tests/
```

## Running it

```bash
source /root/AIEngineeringClass/afyaplus-ai-week1/venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in OLLAMA_API_KEY (https://ollama.com/settings/keys)
python src/main.py
```

The first run builds the Chroma index automatically from
`data/knowledge_base/`. To rebuild after editing a knowledge base document:

```bash
python -m afyaplus_agent.rag.ingest
```

Run tests with:

```bash
pytest
```

## Example prompts to try

Once `python src/main.py` is running, these exercise every structural
requirement. Try them in order within a single run to also exercise
multi-turn memory.

**Grounded RAG (knowledge base) — should answer with a cited source:**
```
What are the patient records backup rules?
How often are clinic stock counts updated?
How many leave days is each staff member entitled to per year?
What does the Data Protection Act say about consent for processing personal data?
```

**Grounded RAG — out-of-scope, should refuse rather than guess:**
```
What is the clinic's Wi-Fi password policy?
```

**PII masking + de-masking (check the printed answer contains your real
phone/email, never a literal `<<PII_...>>` token):**
```
Please confirm you have my contact 0712345678 and jane.doe@example.com on file.
```
```
+254 712-345-678 is my number, call me on that.
```

**Multi-turn memory + de-masking of a recalled token** (ask this right
after either prompt above, in the same run):
```
What contact details did I just give you?
```

**Clinical math tools:**
```
Calculate the medication dose for a 12kg child at 5mg/kg.
What's the BMI for someone who weighs 68kg and is 1.65m tall?
```

**Tool input validation (should return a clear error, not a crash):**
```
Calculate BMI for weight 70 and height 175.
Calculate the dose for a -5kg patient at 5mg/kg.
```

**Dose safety ceiling (should cap and flag instead of returning the raw number):**
```
Calculate dose for a 100kg patient at 10mg/kg with a max safe dose of 500mg.
```

## Scaling to an API

The system intentionally runs as a script today, but `pipeline.py` and
`agent/orchestrator.py` are I/O-agnostic:

- `build_agent()` is a one-time startup call.
- `handle_message(agent, session, text)` takes/returns plain strings.
- Swap `ConversationSession`'s `thread_id` for a per-request/user session
  key, swap `InMemorySaver` for a persistent LangGraph checkpointer, and
  wrap `handle_message` in a FastAPI route — no changes needed to privacy,
  RAG, tools, or agent construction code.
