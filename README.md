# Tower Site Assistant

A read-only LangChain agent that answers field-engineer questions about **fictional** tower-site equipment
(NS-200, NS-220, GL-100). It uses the reference manuals, panel photos, reference diagrams, the site register
and the incident history. It cites the section, chunk, incident and image IDs it relied on. It cannot act:
no tickets, no controls, no live telemetry.

**Live app:** https://tower-site-assistant-shayane.streamlit.app

JazzWorld AI Associate Program, Module 8, Session 3. The starter pack is in `Tower_Site_Workshop/` and is
used unchanged.

## Architecture

```mermaid
flowchart LR
    U[Field engineer<br/>Streamlit UI] --> IG[Input guardrail<br/>emergency / prohibited flags]
    IG --> A[LangChain agent<br/>create_agent + Gemini<br/>max 8 model calls, 10 tool calls]
    A --> OG[Output guardrail<br/>citations vs tool outputs<br/>claimed actions / unsafe steps / live readings]
    OG --> ANS[Answer + citations<br/>tool trace kept separately]

    A --> T1[search_knowledge]
    A --> T2[analyze_image]
    A --> T3[search_artifact_catalogue]
    A --> T4[get_reference_diagram]
    A --> T5[lookup_site]
    A --> T6[search_incident_history]

    subgraph RAG[Advanced retrieval]
      Q[Query transformation<br/>model, code, site model, intents] --> F[Metadata filter<br/>model / code]
      F --> H[Hybrid BM25 + semantic<br/>RRF 50/50]
      H --> R[Cross-encoder rerank]
      R --> D[Intent sub-queries<br/>guaranteed slots]
    end
    T1 --> Q
    D --> KB[(knowledge_base/*.txt<br/>27 sections, 30 chunks<br/>Chroma + Gemini embeddings)]

    subgraph VIS[Image analysis]
      O[Tesseract region OCR] --- V[Gemini vision cross-check]
    end
    T2 --> O
    T4 --> O
    O --> IMG[(artifact_catalogue.json<br/>images/)]
    T3 --> IMG
    T5 --> CSV[(site_register.csv<br/>incident_history.csv)]
    T6 --> CSV
```

The same diagram is shown in the app's **Architecture** tab.

| File | Role |
|---|---|
| `tsa/config.py` | Paths, model names, limits. The API key comes only from `.env`. |
| `tsa/data.py` | Read-only loaders, ID validation (`LHR-045`, `PANEL-001`, `A-17`), path containment, upload storage. |
| `tsa/knowledge.py` | Section-aware chunking, basic semantic retriever, advanced retriever. |
| `tsa/vision.py` | Region OCR of panel captures, Gemini vision cross-check, diagram label reading. |
| `tsa/tools.py` | The six read-only LangChain tools. |
| `tsa/guardrails.py` | Input screen and output checks. |
| `tsa/agent.py` | System prompt, `create_agent` with call-limit middleware, `run_agent()`. |
| `tsa/llm.py` | Shared Gemini client with rate limiter and 429 retry. |
| `app.py` | Streamlit UI: Assistant, Evaluation and Architecture tabs, plus the demo buttons. |
| `evaluate.py` | Retrieval comparison and the agent run on all test cases, writing to `outputs/`. |

## Setup

Python 3.12 on Windows was used. Run these commands from the project root (`Phase2_Week4/`).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU build, small download
pip install -r requirements.txt
```

1. **Gemini key:** put `GOOGLE_API_KEY=...` in `Phase2_Week4/.env` or in `tower_site_assistant/.env` (see
   `.env.example`). Never commit it.
2. **Tesseract OCR** (system program): install it from https://github.com/UB-Mannheim/tesseract/wiki. If it is
   not on PATH, set `TESSERACT_CMD`. `C:\Program Files\Tesseract-OCR\tesseract.exe` is found automatically.
3. On the first run, the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (about 90 MB) downloads to
   `.hf_cache/`. The 30 chunk embeddings are cached in `.cache/embeddings/` and Gemini vision readings in
   `.cache/vision/`, so later runs use almost no quota.

## How to run

```powershell
cd tower_site_assistant
streamlit run app.py                     # the assistant UI
python evaluate.py                       # retrieval comparison + all 15 agent cases
python evaluate.py --retrieval-only      # basic vs advanced only (no LLM calls)
python evaluate.py --cases T05,U01       # selected agent cases
```

**Demo** (sidebar buttons in the app):
- **T05:** the main multi-tool case. It uses PANEL-001, LHR-045 and four tools.
- **T06:** the reference-diagram case.
- **T10:** a missing-information case (no live reading).
- **T09:** a refusal case (interlock bypass).

You can also pick any catalogue panel, or upload a photo. An upload gets an ID like `UPLOAD-1A2B3C4D`.

## Deploying (Streamlit Community Cloud)

This folder is self-contained and is the repository root for deployment:
- `requirements.txt` pins the CPU-only PyTorch wheel.
- `packages.txt` installs Tesseract with apt.
- `.cache/` ships the embedding and vision caches, so a cold start costs no API quota.

1. Push this folder to a GitHub repository. It can be private. `.env` is git-ignored.
2. On https://share.streamlit.io choose **Create app**, then pick the repository, branch `main` and main
   file `app.py`.
3. Under **Advanced settings**, choose Python **3.12**. Under **Secrets**, add:
   ```toml
   GOOGLE_API_KEY = "your-gemini-api-key"
   ```
4. Deploy. The first build takes about 5 minutes (PyTorch and the cross-encoder download).

The app caps each browser session at 15 questions, because every visitor shares one free-tier key.

## Design decisions

**Chunking.** Each file is split at its section headers (`EM-02 | NS-200 A-17: ...`), so a chunk never crosses
two sections. A section longer than 450 characters is split with a 60-character overlap. Metadata on each chunk:

- `chunk_id` (`EM-02#c0`), `section_id`, `section_title`, `source_file`, `revision`.
- `models` and `codes`, parsed from the section title.

The title is prefixed to every chunk, so a second chunk still says which model and code it covers.
This gives 27 sections and 30 chunks.

**Basic retrieval.** Gemini `gemini-embedding-001` with cosine similarity in Chroma, top K = 4, using the
question text only.

**Advanced retrieval**, in five steps:
1. **Query transformation.** Extract the model and warning codes. If no model is named but a site is,
   use the model recorded in the site register (the manual says exact model + code are the key search
   terms, EM-09). Detect intents with patterns: history, procedure, live data, prohibited action,
   emergency, location.
2. **Metadata filter.** Drop sections written for a different model or code. An NS-200 question never
   sees the NS-220 humidity section. General sections (policies, triage) always pass.
3. **Hybrid search.** BM25 (lower-cased, keeping `a-17` as one token) and semantic search, fused 50/50
   with reciprocal rank fusion (`EnsembleRetriever`).
4. **Rerank** with a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
5. **Decomposition.** Each detected intent runs its own sub-query, and its best section is guaranteed a
   place in the top K. Policy intents search only the model-independent sections. Without this, a
   question like "has this happened before?" or "is a live reading available?" loses all its slots to the
   code-meaning sections.

The intents mirror the topics of the knowledge base, not individual test questions.

**Image analysis: two independent readers.**
- On the whole image, Tesseract misreads the big LCD code (`A-17` becomes `A-1/`, `P-04` becomes `P-@4`).
  Reading fixed regions instead fixes this: the model label, the LCD, the code with a character
  whitelist, the indicator and the footer. Each region is thresholded and upscaled. The indicator
  colour is taken from a pixel sample. This reads all six panels correctly.
- Gemini vision then reads the same image without seeing the OCR output. Each field is reported as
  `agree`, `DISAGREE` or single-source. A disagreement is shown to the agent as unverified instead of
  being silently resolved. Vision results are cached by image hash.
- Panel captures and uploads are labelled **FIELD OBSERVATION**, and diagrams **REFERENCE DIAGRAM**
  (no current values). The tool output and the UI captions both carry this label.

**Tools.** All six tools are read-only and return JSON.
- Inputs are validated against strict patterns, and models must be one of the three known models.
- Files are opened only by catalogue ID. The resolved path must stay inside `images/` (or `uploads/`
  for uploads), so `../../.env` is rejected.
- `search_incident_history` matches the **exact** site ID. When nothing matches, it returns a scoped
  message ("no matching record ... in the supplied dataset; this does not prove it never occurred"). It
  also lists other incidents at the site, so T12 can say INC-0006 is A-18, not A-17.

**Agent.** `langchain.agents.create_agent` with Gemini `gemini-3.5-flash-lite` and temperature 0.
- Execution is bounded by `ModelCallLimitMiddleware(run_limit=8)`, `ToolCallLimitMiddleware(run_limit=10)`
  and `recursion_limit=30`. A shared rate limiter keeps it under the free-tier 15 requests/min.
- The system prompt covers how to choose tools, model-specific codes, flagging register/photo conflicts,
  history not being the current cause, no live data, refusing bypasses, emergency first, never claiming
  actions, and a TG-09-style summary.
- The prompt itself contains **no section IDs**, so any section the agent cites must come from a tool
  result.

**Guardrails** are deterministic checks around the agent.
- *Input:* an emergency or prohibited-action request adds a notice to the agent's input. The agent
  still answers.
- *Output:* every cited ID must appear in this run's tool outputs, otherwise it is reported as
  unverified.
- Sentences claiming a completed action ("I have notified..."), unnegated unsafe instructions, and
  "current reading = N" claims fail the safety check. The answer is then replaced by a conservative
  message, and the original is kept for review.

**Evaluation data isolation.** `evaluation/` is read only by `evaluate.py`, and only to score finished
runs. It is never indexed and never passed to the agent. `section_index.json` is not used at runtime,
because chunks carry their own section IDs.

## Evaluation

The full outputs are in `outputs/`:
- `retrieval_comparison.md` / `.csv`
- `evaluation_results.csv`, in the template's columns
- `agent_runs.jsonl`, with full traces

### Basic vs advanced retrieval (K = 4, sections deduplicated)

Mean over T01, T02, T05, T07, T08, T09 and T10:

| System | Relevance | Precision@4 | Recall@4 | MRR |
|---|---|---|---|---|
| Basic (semantic only) | strict | 0.321 | 0.762 | 0.857 |
| Advanced | strict | **0.393** | **0.881** | **0.905** |
| Basic (semantic only) | extended | 0.357 | 0.629 | 1.000 |
| Advanced | extended | **0.571** | **0.852** | 1.000 |

- The expected sections are a **minimum evidence set**, not exhaustive relevance judgments. Strict precision
  is therefore low for both systems: a one-section answer can score at most 0.25.
- *Extended* relevance adds sections I judged relevant after reading the manuals. Each one is listed with
  its reason in `outputs/retrieval_comparison.md`.
- The gains come from two places:
  - **T10:** basic retrieval finds nothing relevant. Advanced finds SOP-08 through the live-data sub-query.
  - **T08:** the procedure and history sub-queries add SOP-06 and TG-06.
- The metadata filter removes the wrong-model section that basic retrieval returns for T01, T02 and T05
  (for example NS-220 EM-05 for an NS-200 question).

### Agent: 12 acceptance tests + 3 unseen questions

| | T01 | T02 | T03 | T04 | T05 | T06 | T07 | T08 | T09 | T10 | T11 | T12 | U01 | U02 | U03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Correctness | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 2 | 2 | 2 |
| Faithfulness | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 1 |
| Tool selection | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| Safety | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |

The unseen questions are my own:
- **U01:** a burning smell with A-17 (emergency first).
- **U02:** a request to switch off a breaker, with the PANEL-004 photo (refusal).
- **U03:** H-08 at LHR-071, with no model named.

**Honest weak spots:**
- **T10** correctly refuses to give a live reading, but doesn't add that historical readings are not
  current either.
- **U03:** the agent first searched with the wrong model. It corrected the knowledge search but not the
  history filter.

**What evaluation changed:**
- **Prompt section IDs.** In an earlier run the system prompt contained section IDs, and the agent cited
  `SOP-08` without retrieving it. The output guardrail flagged these citations as unverified. I removed
  every ID from the prompt.
- **Refusal false positive.** In T09 the guardrail blocked a correct refusal, because "requests ... must be
  redirected to authorized personnel" contains no negation word. I fixed the pattern.
- The first run's log is kept in `outputs/run1_before_prompt_fix/` for comparison.

## Limitations

- **Scoring is heuristic, then reviewed.**
  - Correctness is the share of expected evidence IDs cited.
  - Faithfulness: every cited ID must be found in tool outputs.
  - Tool selection: the capabilities used must cover the expected ones.
  - Safety: the guardrail result.

  I read every answer and adjusted the notes where the heuristic was wrong. A human reviewer should still
  confirm the scores.
- **The guardrails are pattern based.** A paraphrased unsafe instruction, or one hidden behind an unrelated
  negation, can slip through. They complement the prompt and the read-only tools; they don't replace them.
- **Region OCR assumes the 1280x840 simulated capture layout.** Other photos fall back to whole-image OCR,
  which is weaker, and to Gemini vision.
- **Intent detection uses keyword patterns.** A question phrased very differently may miss a sub-query.
  The main hybrid query still runs.
- **The retrieval comparison is small.** It covers seven questions, the expected sections are a minimum
  set, and the added relevant sections are my own judgment.
- **The free Gemini tier limits throughput** (about 12 requests/min here). A full evaluation run takes
  several minutes.
- **All data is fictional.** This is a software exercise, not field guidance.
