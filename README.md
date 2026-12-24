# VeriSQL — Verified Text-to-SQL Platform with Read-Only Guardrails & Calibrated Trust

**VeriSQL** is a full-stack Text-to-SQL verification platform designed to tell you when *not* to trust an AI-generated database query. An LLM writes SQL against a read-only PostgreSQL role, a static `sqlparse` guardrail enforces single-statement read safety, and three independent checks—result sanity checks, blind back-translation with a separate judge, and an independent second query—feed a calibrated confidence score that flags wrong answers before you act on them.

This monorepo pairs two complementary modules:
- **`web-app/` (Primary Deployed App):** The production FastAPI + React + Neon PostgreSQL verification pipeline with multi-tier LLM resilience (`Groq openai/gpt-oss-20b` → `Gemini gemini-3.5-flash-lite` → automatic Demo Mode).
- **`ml-router/` (Companion Research & RAG Suite):** A multi-domain NL-to-SQL benchmark and FastAPI service featuring an ONNX-quantized BERT intent classifier, term-gated business glossary retrieval, and CSV upload support.

> **Scope Note:** VeriSQL is a verification-focused analytics and developer tool. Even with calibrated confidence scoring, read-only database isolation, and automated cross-checks, generated SQL should be reviewed against the displayed query and back-translation when used for high-stakes reporting.

---

## Live Preview & Screenshots

- **Interactive Demo (`web-app`):** [https://verisql-ai.vercel.app](https://verisql-ai.vercel.app)
- **Live LLM Stack:** Groq (`openai/gpt-oss-20b`, primary) · Gemini (`gemini-3.5-flash-lite`, fallback) · Deterministic Demo Mode (safety net)
- **Core Stack:** Python 3.12 · FastAPI · React · TypeScript (strict) · Vite · Tailwind v4 · Neon PostgreSQL · Upstash Redis · Vercel

Save the 8 walkthrough screenshots inside `./assets/` using the exact filenames below:

### Stage 1 — Landing Page & Empty Pipeline
| Pipeline Overview & Example Prompts | Manual SQL Editor & How It Works |
| :---: | :---: |
| ![VeriSQL landing page showing empty verification pipeline and example prompts](./assets/stage1-landing-top.png) | ![VeriSQL landing page showing SQL editor and five-step workflow](./assets/stage1-landing-bottom.png) |

### Stage 2 — Ambiguous Query & Clarification Gate
| Needs Clarification Triggered (`2.19 s`) | Two Defensible SQL Readings Presented |
| :---: | :---: |
| ![Ambiguous query triggering clarification instead of guessing](./assets/stage2-clarification-pipeline.png) | ![Side-by-side SQL readings for top customers by revenue vs order count](./assets/stage2-clarification-options.png) |

### Stage 3 — Running the Chosen Reading (Full Verification Pipeline)
| All Checks Passed + Calibrated Confidence (`0.71`) | Verified Neon Results & Chosen Reading SQL |
| :---: | :---: |
| ![Full pipeline run with blind back-translation, second query agreement, and confidence breakdown](./assets/stage3-chosen-pipeline.png) | ![10 verified customer rows from Neon Postgres with chosen reading badge](./assets/stage3-chosen-results.png) |

### Stage 4 — Manual Re-Verification (`Run my SQL` Button)
| Instant Cached Verification (`0 calls · <1 ms`) | Results Table Labeled as `your SQL` |
| :---: | :---: |
| ![Run my SQL triggering cached verification with zero LLM calls](./assets/stage4-run-sql-cached.png) | ![Manual SQL run displaying verified rows and your SQL badge](./assets/stage4-run-sql-results.png) |

---

## Monorepo Layout

```text
VeriSQL/
├── web-app/                        # Primary VeriSQL Text-to-SQL verification app (Vercel)
│   ├── src/
│   │   └── queryguard/
│   │       ├── api/                # FastAPI SSE streaming endpoints & Demo Mode fallback
│   │       ├── llm/                # client.py (Groq → Gemini waterfall, strict=False JSON parsing)
│   │       ├── validation/         # Sanity checks, blind back-translation, judge & second query
│   │       ├── guardrails.py       # sqlparse token-level read-only guardrail (81 unit tests)
│   │       ├── executor.py         # Typed read-only Postgres executor (queryguard_ro)
│   │       ├── generate.py         # Structured SQL / ClarificationNeeded / CannotAnswer generation
│   │       ├── confidence.py       # Out-of-fold calibrated logistic confidence scorer
│   │       └── pipeline.py         # End-to-end SSE stage orchestrator
│   ├── web/                        # Vite + React + TypeScript (strict) + Tailwind v4 UI
│   │   └── src/                    # Header, Pipeline timeline, Verification panel, CodeMirror 6 editor
│   ├── evals/                      # Golden set, mutation generator (104 variants), calibration scripts
│   └── scripts/                    # verify_db.py (proves read-only write denial) & schema introspection
│
├── ml-router/                      # Companion multi-domain NL-to-SQL & glossary RAG suite
│   ├── backend/                    # FastAPI service: dataset uploads, glossary gating, fallback chain
│   ├── frontend/                   # Vite + React + TypeScript + Tailwind + Recharts UI
│   ├── src/                        # ONNX BERT intent classifier, sql_builder, rag_sql, doc_retrieval
│   ├── docs/glossary/              # Business glossaries (healthcare.md, retail.md, saas.md)
│   ├── config/                     # Frozen glossary-gating configuration (stage3c_config.json)
│   ├── eval/                       # Intent, zero-shot vs RAG, and Stage 3/3C SaaS benchmarks
│   ├── data/                       # Healthcare, retail sales, SaaS subscriptions & intent datasets
│   └── tests/                      # pytest suites for SQL safety, metrics, retries & API security
│
├── assets/                         # README screenshots (stage1 through stage4)
├── .gitignore
└── README.md
```

---

## System Architecture

```mermaid
flowchart TD
    Q["User Question\n(or Manual SQL via Run my SQL)"] --> Gen["Generate Stage (generate.py)\nCompact Schema + Column Comments + Metric Glossary"]

    Gen -->|ambiguous| Clarify["ClarificationNeeded\nPresent defensible SQL readings"]
    Gen -->|not in schema| Refuse["CannotAnswer\nExplicitly decline"]
    Gen -->|SQL generated| Guard

    subgraph Safety ["Two Independent Safety Layers"]
        Guard["1. Static Guardrail (guardrails.py)\nsqlparse tokens • single SELECT/WITH • no DML/DDL"]
        Exec["2. Read-Only Executor (executor.py)\nqueryguard_ro role • always rolled back • timeout & row cap"]
    end

    Guard -->|rejected| Block["Blocked (rule named)"]
    Guard -->|allowed| Exec

    Exec --> Sanity["Sanity Checks\nResult shape vs SQL & revenue_status"]
    Exec --> BT["Blind Back-Translation + Judge\nTranslator never sees original question"]
    Exec --> Agree["Independent Second Query\nAlternate SQL generated & results compared"]

    Sanity --> Conf["Calibrated Confidence (confidence.py)\nLogistic model fit with GroupKFold"]
    BT --> Conf
    Agree --> Conf

    Conf --> UI["React + SSE UI\nRows • SQL • Stage Timings • Log-Odds Breakdown"]

    subgraph Resilience ["Multi-Tier LLM Resilience (client.py + app.py)"]
        T1["Tier 1: Groq\nopenai/gpt-oss-20b (12s timeout)"]
        T2["Tier 2: Gemini\ngemini-3.5-flash-lite (15s timeout)"]
        T3["Tier 3: Demo Mode\nSilent fallback when live APIs fail"]
        T1 -->|"429 / 5xx / timeout"| T2
        T2 -->|"503 / 429 / timeout"| T3
    end

    Gen -.-> Resilience
    BT -.-> Resilience
    Agree -.-> Resilience
```

---

## How the Verification Pipeline Works

1. **Generate (`generate.py`):** Sends the question, a compact introspected schema with column comments, a metric glossary, and few-shot examples. Returns typed SQL, `ClarificationNeeded` with runnable alternative readings, or `CannotAnswer`.
2. **Guard and Execute (`guardrails.py`, `executor.py`):** Runs every query through two independent safety boundaries—first a token-level `sqlparse` check, then a strictly read-only PostgreSQL role (`queryguard_ro`). The executor never raises unhandled exceptions; every outcome is a typed result.
3. **Validate (`validation/`):** Executes three orthogonal checks:
   - **Result Sanity Checks:** Detects suspicious result shapes, empty anomalies, and metric-rule issues (such as unpaid order inclusion).
   - **Blind Back-Translation + Judge:** A model translates the SQL back into English *without ever seeing the original question*. A separate judge then compares the two questions without the schema to catch subtle semantic drift.
   - **Independent Second Query:** Generates an alternate SQL query and checks whether both return matching rows and columns in order.
4. **Score (`confidence.py`):** Combines validation signals into a calibrated probability of correctness and displays the per-signal log-odds breakdown (e.g., *Second query agreed +2.68*, *Judge discrepancies -2.19*).
5. **Serve (`api/`, `web/`):** FastAPI streams each pipeline stage live over Server-Sent Events (SSE). The React UI renders real-time timings, interactive result tables, SQL diffs, and lets users edit and re-run their own SQL through the exact same checks (`Run my SQL`).

---

## Multi-Tier LLM Resilience (Zero-Error Demos)

To keep the deployed demo responsive under free-tier provider limits and capacity spikes, `web-app/src/queryguard/llm/client.py` and `api/app.py` implement an automatic three-tier waterfall:

| Tier | Provider & Model | Role | Behavior on Failure |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Primary)** | **Groq** (`openai/gpt-oss-20b`) | Fast SQL generation, back-translation & agreement checks (~12s timeout) | Catches `429`, `500`, `502`, `503`, `504`, URL errors & timeouts and immediately tries Tier 2 |
| **Tier 2 (Fallback)** | **Gemini** (`gemini-3.5-flash-lite`) | Automatic live backup when Groq is rate-limited (~15s timeout) | Catches overload `503` / `429` / timeout and passes control to Tier 3 |
| **Tier 3 (Safety Net)** | **Demo Mode** (`app.py`) | Prevents red crash screens during recruiter demos if both live APIs are down | Silently switches before emitting browser events (`sent == 0`) and serves verified demo output |

In addition, `client.py` parses LLM JSON responses with `json.loads(content, strict=False)` before validating with Pydantic `model_validate()`, preventing `ValidationError` failures when models emit raw newlines inside multi-line SQL strings.

---

## Core Design Decisions

- **The database is the boundary; the guardrail is the second one.**
  - Each layer holds independently: the executor never assumes the guardrail ran.
  - `queryguard_ro` has `SELECT` and nothing else, including on tables created later. `scripts/verify_db.py` verifies writes fail.
  - The guardrail inspects `sqlparse` tokens—never raw substrings—and ships with **81 tests** requiring no database or network.
  - The API stores its own state in SQLite, avoiding any writable Postgres identity. In Docker, it never receives owner credentials: a one-shot `introspect` service builds the schema cache.
- **Blind back-translation.**
  - The translator converting SQL back to natural language never sees the original question; shown both, models read SQL too charitably.
  - A separate judge compares the two questions without seeing the schema.
  - The judge receives the metric glossary only when the question uses a glossary term (otherwise it misread `"total order amount"` as revenue).
- **Mutation-based negatives.**
  - The model only missed 1 of 40 answerable questions on the initial run—too few to calibrate confidence.
  - `evals/mutations.py` creates **104 known-wrong variants** of golden SQL across 9 error types: fan-out join, dropped `WHERE`, column swap, aggregate swap, date shift, literal case, order flip, null flip, and `INNER` → `LEFT` join. Every mutation is verified to alter the result set.
- **Grouped cross-validation.**
  - Calibration uses `GroupKFold` grouped by golden question so a question's golden SQL, mutations, and generated answer always stay in the same fold.
  - Every reported metric is out-of-fold.
- **Dropping self-confidence.**
  - Self-reported model confidence is an injected constant on mutation and golden rows, so it can only act as a "generated row" shortcut. It was kept only if it improved out-of-fold Brier score by > `0.005`; it improved it by `0.00009`, so it was dropped.
- **Cost controls everywhere.**
  - At most **4 API calls per question**, process-wide request caps, per-client rate limits, and a global daily spend ceiling backed by the call ledger.
  - Cache hits cost `$0` and return in `<1 ms`.
  - Unit tests cannot construct real SDK clients, and Demo Mode spends `$0`.

---

## Evaluation Results (`web-app`)

Recorded on the frozen evaluation prompt version **`p-02ea2fb3b358`** across **50 golden questions** and **104 known-wrong mutation queries + 40 golden queries** through the validators (full details in `docs/EVAL_RESULTS.md`):

| Metric | Result |
| :--- | :--- |
| **Execution accuracy** (matches golden result) | **39/40** answerable · **10/10** ambiguous or unanswerable correctly declined |
| **Wrong answers flagged** (calibrated confidence < 0.5) | **99.0%** (103/104) |
| **False flags on correct answers** | **7.6%** (6/79) |
| **Brier score** (hand-set → calibrated out-of-fold) | **0.051 → 0.038** |
| **ECE (10 bins)** (hand-set → calibrated) | **0.109 → 0.072** |
| **Cost per question** (baseline eval model, median) | **$0.0135**, at most 4 API calls |
| **Latency per question** (baseline eval model) | median **10.2 s**, p90 **14.1 s** |

---

## Companion Module: `ml-router/`

Alongside `web-app/`, the `ml-router/` directory houses a standalone multi-domain NL-to-SQL and glossary RAG system supporting CSV uploads across healthcare, retail, and SaaS schemas:

- **ONNX-Quantized BERT Intent Classifier:** Fine-tuned `bert-base-uncased` classifier (`filter`, `count`, `aggregate`, `compare`, `trend`) exported to int8 ONNX (`105 MB`, `1.4 s` load, `13 ms` median latency), reaching **84.0%** accuracy on a 150-question hard test set vs **69.3%** for TF-IDF + LogReg and **24.0%** for keyword fallback.
- **Term-Gated Business Glossary RAG:** On a held-out 60-question SaaS benchmark (Stage 3C), gating definitions by term/alias match lifted `gpt-oss-120b` from **0.0% → 95.0%** on definition-dependent questions (`96.7%` overall) while keeping plain zero-shot questions at **100.0%**.
- **Independent Safety Fallback:** Enforces read-only SQLite execution with authorizer policies, timeouts, and row caps, falling back to a schema-aware rule-based SQL generator if an LLM call fails.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend (`web-app`)** | Python 3.12, `uv`, FastAPI, SQLAlchemy, `psycopg 3`, `sqlparse`, `pandas`, `scikit-learn` |
| **Frontend (`web-app`)** | Vite, React, TypeScript (strict), Tailwind CSS v4, TanStack Query, CodeMirror 6 |
| **Data & Deployment** | Neon PostgreSQL, SQLite (API state), Upstash Redis, Docker, Vercel (Services), GitHub Actions |
| **LLM Providers** | Groq (`openai/gpt-oss-20b`), Gemini (`gemini-3.5-flash-lite`), Anthropic SDK (original eval baseline) |
| **Testing & QA** | `pytest`, Vitest, Playwright, OpenAPI type generation (`make gen-api` drift check in CI) |
| **Companion (`ml-router`)** | FastAPI, ONNX Runtime, Tokenizers, FAISS, `all-MiniLM-L6-v2`, BM25, Recharts |

---

## Quickstart

### 1. Run `web-app` in Demo Mode ($0, no API key)
```bash
cd web-app
docker compose up    # http://localhost:8080 · simulated model, real guardrail & read-only Postgres checks
```

### 2. Run `web-app` with Live Models (Groq Primary + Gemini Fallback)
Copy `.env.example` to `.env` inside `web-app/` and set:

```env
GROQ_API_KEY=gsk_...
GROQ_MODEL=openai/gpt-oss-20b
GEMINI_API_KEY=AIza...
GEMINI_MODEL=gemini-3.5-flash-lite
DATABASE_URL_READONLY=postgresql://queryguard_ro:password@host/db
```

Then start with live inference enabled:

```bash
FAKE=0 docker compose up
```

### 3. Local Development & Full Checks
```bash
cd web-app
cp .env.example .env && docker compose up -d db && uv sync
make dev FAKE=1    # API :8000 + Vite :5173 (demo mode); omit FAKE=1 for live models
make check         # eslint, tsc, pytest, vitest, Playwright e2e, production build
```

### 4. Deploying `web-app` to Vercel
1. Set your Vercel **Root Directory** to `web-app` and push to `main`.
2. Add these Environment Variables under **Settings → Environment Variables** (enable **Production and Preview**):
   - `GROQ_API_KEY` — Groq API key (Tier 1 primary)
   - `GROQ_MODEL` — `openai/gpt-oss-20b`
   - `GEMINI_API_KEY` — Gemini API key (Tier 2 fallback)
   - `GEMINI_MODEL` — `gemini-3.5-flash-lite`
   - `DATABASE_URL_READONLY` — Neon Postgres read-only connection string
   - `DATABASE_URL` / `QUERYGUARD_APP_DB` — app state database URL
   - `QUERYGUARD_LIVE` — live-mode toggle
   - `QUERYGUARD_FAKE_LLM` — `0` for live mode, `1` for Demo Mode
3. Deploy (or **Redeploy** + **Promote to Production** if staged after updating env vars).

---

## Known Limitations

- **Measured on the set it was fixed on:** The first eval caught a blind spot in `refund_04` (*"gross revenue before refunds"*), which summed unpaid orders while passing checks that didn't know the business rule. Adding a metric glossary (schema comments, prompt, and judge for revenue terms) plus a `revenue_status` sanity check fixed it, but a held-out set is needed to measure true generalization.
- **No organic errors in calibration:** All 104 wrong calibration rows are mechanical mutations. Real model errors tend to be plausible, consistent, and silent—probabilities may be overconfident on unseen traffic.
- **Mixed provenance:** For the 144 mutation and golden rows, the second query was reused from earlier runs; 129 predated the metric glossary.
- **Comparison relaxations & narrow scope:** Two golden comparisons (`join_06`, `agg_05`) were loosened after reviewing outputs, and `date_05` now asks for clarification rather than answering. The `web-app` eval uses one synthetic e-commerce schema (40 golden SQLs, 50 questions), so confidence intervals are wide.
- **Free-tier provider limits:** Groq and Gemini free tiers enforce daily/minute caps and occasional `503` spikes. Multi-tier fallback plus Demo Mode protects live demos from crashing, though latency can rise when failing over between providers.

---

## License

This project is released under the **MIT License**. See the `LICENSE` files in the repository for full terms.