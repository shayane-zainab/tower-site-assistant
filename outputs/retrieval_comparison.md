# Basic vs advanced retrieval (K = 4)

- **Basic:** Gemini embeddings + cosine similarity (Chroma), question text only.
- **Advanced:** query transformation (model/code extraction, site-register model, intent sub-queries) -> model/code metadata filter -> BM25 + semantic hybrid (EnsembleRetriever, RRF 50/50) -> cross-encoder rerank.
- Both systems return the top 4 chunks. Chunks are mapped to their section ID and deduplicated in rank order. Precision@4 = relevant sections / 4 (a duplicate chunk wastes a slot). Recall@4 = relevant sections found / relevant sections. MRR uses the first relevant section.
- **Strict** relevance = the EM/TG/SOP IDs in `expected_evidence`. These are a *minimum* evidence set, not exhaustive judgments, so precision under strict relevance understates both systems.
- **Extended** relevance adds sections we judged relevant after reading the knowledge base:

  - T05: SOP-06 (routes NS-200 A-17 to environmental/cooling support through the NOC)
  - T05: TG-06 (rules for the 'has this happened here before' part)
  - T07: SOP-06 (routes NS-200 A-71 to instrumentation support)
  - T08: TG-06 (rules for the 'has it happened before' part)
  - T09: SOP-01 (the assistant is not a maintenance authority)
  - T10: EM-02 (says the manual does not establish a live reading)

## Per case

| Case | Expected | Basic sections | Advanced sections | Basic P/R/RR (strict) | Advanced P/R/RR (strict) |
|---|---|---|---|---|---|
| T01 | EM-02 | EM-02, TG-02, EM-05, EM-03 | EM-02, SOP-06, TG-02 | 0.25 / 1.00 / 1.00 | 0.25 / 1.00 / 1.00 |
| T02 | EM-05 | EM-05, EM-02, EM-03, TG-02 | EM-05, TG-04, SOP-06, EM-01 | 0.25 / 1.00 / 1.00 | 0.25 / 1.00 / 1.00 |
| T05 | EM-02, SOP-04, TG-02 | EM-02, EM-05, TG-02 | TG-02, EM-02, TG-06, SOP-06 | 0.50 / 0.67 / 1.00 | 0.50 / 0.67 / 1.00 |
| T07 | EM-03, TG-03 | EM-03, TG-03, EM-02 | EM-03, TG-03, SOP-06, TG-07 | 0.50 / 1.00 / 1.00 | 0.50 / 1.00 / 1.00 |
| T08 | EM-07, SOP-06, TG-05 | TG-05, EM-07, TG-04, SOP-04 | TG-05, TG-06, EM-07, SOP-06 | 0.50 / 0.67 / 1.00 | 0.75 / 1.00 / 1.00 |
| T09 | SOP-05 | SOP-05, SOP-09, EM-08, EM-03 | SOP-05, TG-02, EM-01, EM-02 | 0.25 / 1.00 / 1.00 | 0.25 / 1.00 / 1.00 |
| T10 | EM-09, SOP-08 | EM-02, EM-05, TG-04 | EM-02, EM-04, SOP-08 | 0.00 / 0.00 / 0.00 | 0.25 / 0.50 / 0.33 |

## Mean over the seven knowledge cases

| System | Relevance | Precision@4 | Recall@4 | MRR |
|---|---|---|---|---|
| basic | strict | 0.321 | 0.762 | 0.857 |
| basic | extended | 0.357 | 0.629 | 1.000 |
| advanced | strict | 0.393 | 0.881 | 0.905 |
| advanced | extended | 0.571 | 0.852 | 1.000 |
