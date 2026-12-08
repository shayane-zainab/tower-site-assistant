"""Knowledge base: section-aware chunking, a basic semantic retriever and an advanced retriever.

Basic    = Gemini embeddings + cosine similarity (Chroma), top K.
Advanced = query transformation (model/code extraction, site-register model, intent detection)
           -> metadata filter (drop sections written for a different model or code)
           -> hybrid BM25 + semantic candidates fused with reciprocal rank fusion (EnsembleRetriever)
           -> cross-encoder rerank -> top K from the main query
           -> decomposition: one sub-query per intent (history, procedure + escalation, live data,
              prohibited action, emergency, location); each sub-query's best section is guaranteed a slot.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.storage import LocalFileStore
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import data
from .config import (CACHE_DIR, CANDIDATES, CHUNK_OVERLAP, CHUNK_SIZE, DATA_ROOT, EMBEDDING_MODEL, HYBRID_WEIGHTS,
                     KB_DIR, RERANK_MODEL, TOP_K)

SECTION_RE = re.compile(r"^(?P<id>(?:EM|TG|SOP)-\d{2}) \| (?P<title>.+)$", re.MULTILINE)
REVISION_RE = re.compile(r"^Revision (?P<rev>[\d.]+) \| (?P<date>\d{4}-\d{2}-\d{2})", re.MULTILINE)


# ---------------------------------------------------------------------------- chunking
def load_chunks() -> list[Document]:
    """Split every reference file at its section headers, then split long sections.

    Each chunk starts with "[SECTION-ID | title]" so a piece cut from the middle of a section still
    says what it is about. Metadata: section_id, section_title, source_file, revision, chunk_id,
    models and codes named in the section title (used by the advanced retriever's filter).
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                              separators=[". ", " ", ""], keep_separator="end")
    chunks: list[Document] = []
    for path in sorted(KB_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        rev = REVISION_RE.search(text)
        revision = f"{rev['rev']} ({rev['date']})" if rev else ""
        source_file = path.relative_to(DATA_ROOT).as_posix()
        headers = list(SECTION_RE.finditer(text))
        for i, h in enumerate(headers):
            body_end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
            body = " ".join(text[h.end():body_end].split())
            title = h["title"].strip()
            prefix = f"[{h['id']} | {title}] "
            for j, piece in enumerate(splitter.split_text(body)):
                chunks.append(Document(
                    page_content=prefix + piece.strip(),
                    metadata={
                        "chunk_id": f"{h['id']}#c{j}",
                        "section_id": h["id"],
                        "section_title": title,
                        "source_file": source_file,
                        "revision": revision,
                        "models": ",".join(data.models_in(title)),
                        "codes": ",".join(data.codes_in(title)),
                    },
                ))
    return chunks


# ---------------------------------------------------------------------------- embeddings
def _with_retry(call, retries=4):
    for attempt in range(retries + 1):
        try:
            return call()
        except Exception as exc:  # free-tier per-minute limit
            msg = str(exc)
            if attempt == retries or not any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503")):
                raise
            hint = re.search(r"retry in (\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
            time.sleep(min(float(hint.group(1)) + 1 if hint else 15 * (attempt + 1), 65))


class RetryingEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings):
        self.inner = inner

    def embed_documents(self, texts):
        return _with_retry(lambda: self.inner.embed_documents(texts))

    def embed_query(self, text):
        return _with_retry(lambda: self.inner.embed_query(text))


def make_embeddings() -> Embeddings:
    """Gemini embeddings with an on-disk cache, so re-runs do not spend API quota."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    store = LocalFileStore(str(CACHE_DIR / "embeddings"))
    return CacheBackedEmbeddings.from_bytes_store(
        RetryingEmbeddings(GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)),
        store, namespace=EMBEDDING_MODEL, query_embedding_cache=True, key_encoder="sha256",
    )


# ---------------------------------------------------------------------------- retrieval
def bm25_tokenize(text: str) -> list[str]:
    """Lower-case; keep identifiers such as ns-200, a-17, sop-05 and inc-0001 as single tokens."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


@dataclass
class QueryPlan:
    original: str
    search_text: str
    models: list[str]
    codes: list[str]
    site_id: str = ""
    intents: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# Intent expansion: each intent adds the vocabulary the reference documents use for that topic, so a
# question phrased in field language ("right now", "clear this warning") reaches the right section.
# The intents mirror the topics of the knowledge base itself, not individual test questions.
INTENTS = {
    "live_data": (r"\b(right now|current(ly)?|live|real[- ]time|at the moment|now)\b",
                  "live telemetry unavailable real-time measurement data boundaries"),
    "prohibited": (r"\b(bypass|override|defeat|disable|silence|reset|clear (the|this) (warning|alarm)|interlock|jumper|"
                   r"breakers?|cables?|terminals?|wiring|open (the|this) (cabinet|enclosure|panel)|touch|switch off|"
                   r"turn off|change (the )?settings?)\b",
                   "prohibited actions bypass interlock reset silence alarm authorized personnel"),
    "emergency": (r"\b(smoke|fire|flames?|arcing|sparks?|burning)\b",
                  "emergency escalation immediate hazard personal safety"),
    "history": (r"\b(before|history|histor(ic|ical)|previous(ly)?|again|recur\w*|happened|ever)\b",
                "historical incident lookup matching site model code"),
    "procedure": (r"\b(procedure|what should i do|next step|steps|approved|escalat\w*|who should|notify)\b",
                  "observation checklist record notify NOC"),
    "location": (r"\b(where|which field|layout|diagram|find .* on the panel)\b",
                 "visual reference diagram panel layout fields"),
}
# Each intent becomes one or more sub-queries. "general" sub-queries search only the model-independent
# sections (policies, lookup rules); "ids" adds the extracted model/code to the query text;
# "specific" searches the whole filtered pool with the identifiers.
SUBQUERIES = {
    "live_data": [("general", False, INTENTS["live_data"][1])],
    "prohibited": [("general", False, INTENTS["prohibited"][1])],
    "emergency": [("general", False, INTENTS["emergency"][1])],
    "history": [("general", False, INTENTS["history"][1])],
    "procedure": [("specific", True, INTENTS["procedure"][1]),
                  ("general", True, "escalation specialist routing support notify NOC")],
    "location": [("specific", True, INTENTS["location"][1])],
}


def detect_intents(question: str) -> list[str]:
    q = question.lower()
    return [name for name, (pattern, _) in INTENTS.items() if re.search(pattern, q)]


def transform_query(question: str, site_id: str = "", equipment_model: str = "", warning_code: str = "") -> QueryPlan:
    """Extract model and code identifiers; add the registered model for a known site when the
    question does not name one; expand field phrasing with document vocabulary.
    Exact model + code are the most important search terms (EM-09)."""
    models = data.models_in(question)
    codes = data.codes_in(question)
    notes = []
    if equipment_model:
        models = sorted(set(models) | {data.normalize_model(equipment_model)})
    if warning_code:
        codes = sorted(set(codes) | {data.normalize_code(warning_code)})
    sid = ""
    if site_id:
        try:
            sid = data.normalize_site_id(site_id)
        except data.ValidationError:
            sid = ""
        if sid and not models and sid in data.sites():
            models = [data.sites()[sid]["equipment_model"]]
            notes.append(f"model {models[0]} taken from the site register for {sid}")
    intents = detect_intents(question)
    ids = " ".join(m for m in models + codes if m.lower() not in question.lower())
    expansion = " ".join(INTENTS[i][1] for i in intents)
    search_text = " ".join(part for part in (question, ids, expansion) if part)
    return QueryPlan(question, search_text, models, codes, sid, intents, notes)


def compatible(doc: Document, models: list[str], codes: list[str]) -> bool:
    """Metadata filter. General sections always pass. A section written for a specific model is kept
    only for that model; a section written for specific codes is kept only when one of them was asked
    about (A-17 and A-71 are different warnings, and NS-220 reuses A-17 with another meaning)."""
    doc_models = [m for m in doc.metadata.get("models", "").split(",") if m]
    doc_codes = [c for c in doc.metadata.get("codes", "").split(",") if c]
    if models and doc_models and not set(doc_models) & set(models):
        return False
    if codes and doc_codes and not set(doc_codes) & set(codes):
        return False
    return True


class KnowledgeBase:
    def __init__(self, embeddings: Embeddings | None = None):
        self.chunks = load_chunks()
        self.by_id = {c.metadata["chunk_id"]: c for c in self.chunks}
        self.embeddings = embeddings or make_embeddings()
        self.store = Chroma.from_documents(
            self.chunks, self.embeddings, ids=[c.metadata["chunk_id"] for c in self.chunks],
            collection_name="tower_site_kb", collection_metadata={"hnsw:space": "cosine"},
        )
        self._cross_encoder = None
        self._lock = threading.Lock()

    @property
    def cross_encoder(self) -> HuggingFaceCrossEncoder:
        with self._lock:
            if self._cross_encoder is None:
                self._cross_encoder = HuggingFaceCrossEncoder(model_name=RERANK_MODEL)
        return self._cross_encoder

    # Basic: semantic similarity only.
    def basic_search(self, question: str, k: int = TOP_K) -> list[tuple[Document, float]]:
        results = self.store.similarity_search_with_relevance_scores(question, k=k)
        return [(d, float(s)) for d, s in results]

    # Advanced: query transformation + hybrid + model filter + rerank.
    def advanced_search(self, question: str, k: int = TOP_K, site_id: str = "", equipment_model: str = "",
                        warning_code: str = "") -> tuple[list[tuple[Document, float]], QueryPlan]:
        plan = transform_query(question, site_id, equipment_model, warning_code)
        pool = [c for c in self.chunks if compatible(c, plan.models, plan.codes)]

        # Main query: the question with its identifiers.
        main_query = " ".join([question] + [m for m in plan.models + plan.codes if m.lower() not in question.lower()])
        ranked = self._hybrid_rerank(main_query, pool)
        chosen = {d.metadata["chunk_id"]: (d, s) for d, s in ranked[:k]}

        # One sub-query per detected intent (decomposition); its best chunk is guaranteed a place,
        # replacing the weakest main result. This keeps "is live data available?" or "has it happened
        # before?" from being crowded out by the code-meaning sections.
        ids = " ".join(plan.models + plan.codes)
        general = [c for c in pool if not c.metadata["models"] and not c.metadata["codes"]]
        for intent, (scope, with_ids, text) in [(i, q) for i in plan.intents for q in SUBQUERIES[i]]:
            query = f"{ids} {text}".strip() if with_ids else text
            sub = self._hybrid_rerank(query, general if scope == "general" else pool)
            if not sub:
                continue
            best = sub[0][0]
            same_section = [cid for cid, (d, _) in chosen.items()
                            if d.metadata["section_id"] == best.metadata["section_id"]]
            if same_section:
                # The intent's top section is already in the results: protect it instead of adding a duplicate.
                for cid in same_section:
                    chosen[cid] = (chosen[cid][0], float("inf"))
                continue
            if len(chosen) >= k:
                evictable = [cid for cid in chosen if chosen[cid][1] != float("inf")]
                if not evictable:
                    continue
                chosen.pop(min(evictable, key=lambda cid: chosen[cid][1]))
            chosen[best.metadata["chunk_id"]] = (best, float("inf"))   # protected from eviction

        # Final order: cross-encoder score against the full transformed query.
        docs = [d for d, _ in chosen.values()]
        scores = self.cross_encoder.score([(plan.search_text, d.page_content) for d in docs])
        final = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [(d, float(s)) for d, s in final], plan

    def _hybrid_rerank(self, query: str, pool: list[Document]) -> list[tuple[Document, float]]:
        bm25 = BM25Retriever.from_documents(pool, preprocess_func=bm25_tokenize, k=CANDIDATES)
        allowed = {d.metadata["chunk_id"] for d in pool}
        semantic_hits = self.store.similarity_search(query, k=CANDIDATES * 2)
        semantic = [d for d in semantic_hits if d.metadata["chunk_id"] in allowed][:CANDIDATES]
        fused = EnsembleRetriever(retrievers=[bm25, _Static(semantic)], weights=list(HYBRID_WEIGHTS),
                                  id_key="chunk_id").invoke(query)
        scores = self.cross_encoder.score([(query, d.page_content) for d in fused])
        return sorted(zip(fused, (float(s) for s in scores)), key=lambda x: x[1], reverse=True)


class _Static(BaseRetriever):
    """Wraps an already computed result list so EnsembleRetriever can fuse it with BM25."""

    docs: list[Document]

    def __init__(self, docs: list[Document]):
        super().__init__(docs=docs)

    def _get_relevant_documents(self, query, *, run_manager=None):
        return self.docs


@lru_cache(maxsize=1)
def get_knowledge_base() -> KnowledgeBase:
    return KnowledgeBase()


def sections_in_order(results: list[tuple[Document, float]]) -> list[str]:
    """Map chunks to their section IDs, keeping the first occurrence (deduplicated ranking)."""
    seen: list[str] = []
    for d, _ in results:
        sid = d.metadata["section_id"]
        if sid not in seen:
            seen.append(sid)
    return seen
