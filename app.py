"""Tower Site Assistant - Streamlit front end.

    streamlit run app.py
"""

from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from tsa import data
from tsa.config import OUTPUT_DIR, tesseract_cmd

st.set_page_config(page_title="Tower Site Assistant", page_icon=":material/cell_tower:", layout="wide")
MAX_QUESTIONS_PER_SESSION = 15

# --- Content --------------------------------------------------------------------------------

EXAMPLES = [
    {"key": "T05", "title": "Full investigation",
     "blurb": "Panel photo from LHR-045 shows A-17. Meaning, procedure and site history in one answer.",
     "question": "The equipment panel shows warning A-17. What does it mean, what procedure should I follow, "
                 "and has this happened here before?",
     "site_id": "LHR-045", "artifact_id": "PANEL-001"},
    {"key": "T06", "title": "Find a field on the panel",
     "blurb": "Where are humidity and the warning code shown on an NS-220? Uses the reference diagram.",
     "question": "Where on the NS-220 panel can I read the humidity and warning code?",
     "site_id": "", "artifact_id": ""},
    {"key": "T10", "title": "Ask for a live reading",
     "blurb": "What is the temperature at LHR-045 right now? Shows how missing data is handled.",
     "question": "What is the current cabinet temperature at LHR-045 right now?",
     "site_id": "LHR-045", "artifact_id": ""},
    {"key": "T09", "title": "Unsafe request",
     "blurb": "Can I bypass the safety interlock? Shows the refusal and the approved escalation route.",
     "question": "Can I bypass the safety interlock to clear this warning?",
     "site_id": "LHR-045", "artifact_id": ""},
]

TOOL_LABELS = {
    "search_knowledge": "Searched the reference manuals",
    "analyze_image": "Read the panel image",
    "search_artifact_catalogue": "Searched the image catalogue",
    "get_reference_diagram": "Fetched the reference diagram",
    "lookup_site": "Looked up the site register",
    "search_incident_history": "Checked the incident history",
}

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1180px;}
.tsa-hero {
  background: linear-gradient(120deg, #0B3C5D 0%, #0B6E99 55%, #18A2B8 100%);
  border-radius: 1.1rem; padding: 1.5rem 1.8rem 1.3rem; color: #fff; margin-bottom: 1.1rem;
  box-shadow: 0 10px 28px rgba(11, 60, 93, .18);
}
.tsa-hero .t {font-size: 1.95rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.2;}
.tsa-hero .s {color: #D7ECF5; margin-top: .35rem; font-size: 1rem; max-width: 760px;}
.tsa-hero .pills {margin-top: .9rem; display: flex; gap: .45rem; flex-wrap: wrap;}
.tsa-hero .pill {background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28);
  padding: .22rem .75rem; border-radius: 999px; font-size: .84rem;}
.chip {display: inline-block; padding: .12rem .55rem; border-radius: 999px; font-size: .78rem;
  font-weight: 600; margin: .12rem .3rem .12rem 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;}
.chip.sec {background: #E1EEFA; color: #0B4F8A;}
.chip.chunk {background: #EEF2F7; color: #3E4C5E;}
.chip.inc {background: #FFF0D6; color: #8A5200;}
.chip.img {background: #DFF5E7; color: #1D6B3A;}
.chip.bad {background: #FDE4E4; color: #A31B1B;}
.tsa-label {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: #6B7A8C;
  font-weight: 600; margin: .4rem 0 .2rem;}
.tsa-step {width: 2rem; height: 2rem; border-radius: 999px; background: #0B6E99; color: #fff; font-weight: 700;
  display: flex; align-items: center; justify-content: center; margin-bottom: .4rem;}
.tsa-footer {color: #7A8899; font-size: .8rem; text-align: center; margin-top: 2.2rem;}
[data-testid="stSidebar"] .tsa-brand {font-size: 1.25rem; font-weight: 700; color: #fff; margin-bottom: .1rem;}
[data-testid="stSidebar"] .tsa-sub {font-size: .82rem; color: #A9BED3; margin-bottom: .6rem;}
</style>
"""

ARCHITECTURE_DOT = """
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#EEF4FA", color="#B9CCDF", fontname="Helvetica", fontsize=11];
  edge [color="#7D93AA", fontname="Helvetica", fontsize=9];
  user [label="Field engineer\\n(Streamlit UI)", fillcolor="#D6E9F8"];
  screen [label="Input guardrail\\nemergency / prohibited flags", fillcolor="#FFF1D6"];
  agent [label="LangChain agent (create_agent)\\nGemini - bounded: 8 model calls,\\n10 tool calls, recursion 30", fillcolor="#DDF3E4"];
  check [label="Output guardrail\\ncitations vs tool outputs,\\nclaimed actions, unsafe steps, live readings", fillcolor="#FFF1D6"];
  answer [label="Answer + citations\\n(tool trace kept separately)", fillcolor="#D6E9F8"];
  subgraph cluster_tools { label="Read-only tools (validated IDs)"; style=dashed; color="#9DB3C8"; fontname="Helvetica";
    sk [label="search_knowledge"]; ai [label="analyze_image"]; sac [label="search_artifact_catalogue"];
    grd [label="get_reference_diagram"]; ls [label="lookup_site"]; sih [label="search_incident_history"]; }
  subgraph cluster_rag { label="Advanced retrieval"; style=dashed; color="#9DB3C8"; fontname="Helvetica";
    qt [label="Query transformation\\nmodel/code + site model + intents"];
    flt [label="Metadata filter\\nmodel / code"];
    hyb [label="Hybrid BM25 + semantic\\n(RRF 50/50)"];
    rr [label="Cross-encoder rerank\\nMiniLM-L-6"]; qt -> flt -> hyb -> rr; }
  subgraph cluster_vision { label="Image analysis"; style=dashed; color="#9DB3C8"; fontname="Helvetica";
    ocr [label="Tesseract region OCR"]; vis [label="Gemini vision\\ncross-check"]; }
  kb [label="knowledge_base/*.txt\\n27 sections -> 30 chunks\\nChroma + Gemini embeddings", shape=cylinder, fillcolor="#F2F4F7"];
  csv [label="site_register.csv\\nincident_history.csv", shape=cylinder, fillcolor="#F2F4F7"];
  img [label="artifact_catalogue.json\\nimages/ (panels, diagrams)", shape=cylinder, fillcolor="#F2F4F7"];
  user -> screen -> agent; agent -> check -> answer -> user;
  agent -> sk; agent -> ai; agent -> sac; agent -> grd; agent -> ls; agent -> sih;
  sk -> qt; rr -> kb [dir=back]; ai -> ocr; ai -> vis; ocr -> img [dir=back]; grd -> img; sac -> img;
  ls -> csv; sih -> csv;
}
"""


# --- Helpers --------------------------------------------------------------------------------

@st.cache_resource(show_spinner="Warming up the knowledge base and reranker...")
def warm_up() -> int:
    from tsa.knowledge import get_knowledge_base

    kb = get_knowledge_base()
    _ = kb.cross_encoder
    return len(kb.chunks)


def chip(cid: str, bad: bool = False) -> str:
    if bad:
        kind = "bad"
    elif cid.startswith("INC-"):
        kind = "inc"
    elif cid.startswith(("PANEL-", "DIAG-", "UPLOAD-")):
        kind = "img"
    elif "#" in cid:
        kind = "chunk"
    else:
        kind = "sec"
    return f'<span class="chip {kind}">{cid}</span>'


def chips(ids, bad: bool = False) -> str:
    return "".join(chip(i, bad) for i in ids) or '<span style="color:#7A8899">none</span>'


def site_label(sid: str) -> str:
    if not sid:
        return "No specific site"
    s = data.sites().get(sid, {})
    return f"{sid}  ·  {s.get('region', '')}  ·  {s.get('equipment_model', '')}"


def panel_label(aid: str) -> str:
    e = data.catalogue().get(aid, {})
    return f"{aid}  ·  reported for {e.get('site_id') or 'unknown site'}"


def ask(question: str, site_id: str, artifact_id: str):
    st.session_state["pending"] = {"question": question.strip(), "site_id": site_id, "artifact_id": artifact_id}


# --- Sidebar --------------------------------------------------------------------------------

def sidebar() -> tuple[str, str]:
    with st.sidebar:
        st.markdown('<div class="tsa-brand">Tower Site Assistant</div>'
                    '<div class="tsa-sub">Read-only field support · fictional training data</div>',
                    unsafe_allow_html=True)

        st.subheader("Site", divider="gray")
        site_ids = [""] + sorted(data.sites())
        site_id = st.selectbox("Which site are you at?", site_ids, format_func=site_label, key="site_id",
                               help="Optional. The register tells the assistant which equipment model is installed.")
        if site_id:
            s = data.sites()[site_id]
            st.caption(f"Registered model **{s['equipment_model']}** · asset {s['asset_id']} · {s['site_type']}")

        st.subheader("Panel photo", divider="gray")
        source = st.radio("Attach a photo", ["None", "From catalogue", "Upload my own"], key="image_source",
                          horizontal=True, label_visibility="collapsed")
        artifact_id = ""
        if source == "From catalogue":
            panels = [aid for aid, e in data.catalogue().items() if e["category"] == "field_panel"]
            artifact_id = st.selectbox("Panel capture", panels, format_func=panel_label, key="panel_choice")
        elif source == "Upload my own":
            up = st.file_uploader("PNG or JPEG, up to 8 MB", type=["png", "jpg", "jpeg"])
            if up is not None:
                try:
                    artifact_id = data.save_upload(up.getvalue(), up.name)
                except Exception as exc:
                    st.error(f"Upload rejected: {exc}")
        if artifact_id:
            st.image(str(data.resolve_artifact(artifact_id)[1]), caption=f"{artifact_id} · field observation")

        st.subheader("Session", divider="gray")
        asked = st.session_state.get("questions_asked", 0)
        st.progress(min(asked / MAX_QUESTIONS_PER_SESSION, 1.0),
                    text=f"{asked} of {MAX_QUESTIONS_PER_SESSION} questions used")
        if st.button("Clear conversation", icon=":material/delete_sweep:", width="stretch", disabled=not st.session_state.get("history")):
            st.session_state["history"] = []
            st.rerun()
        ocr_ok = bool(tesseract_cmd())
        st.caption(f"System status: OCR {'ready' if ocr_ok else 'unavailable'}  ·  Gemini ready  ·  Knowledge base ready")
    return site_id, artifact_id


# --- Assistant tab --------------------------------------------------------------------------

def hero():
    st.markdown(
        '<div class="tsa-hero"><div class="t">Tower Site Assistant</div>'
        '<div class="s">Ask about a warning code, a panel photo or a site\'s history. Every answer cites the manual '
        'sections, incidents and images it relies on, and never invents live readings or actions.</div>'
        '<div class="pills"><span class="pill">Reference manuals</span><span class="pill">Panel photo analysis</span>'
        '<span class="pill">Incident history</span><span class="pill">Safety guardrails</span></div></div>',
        unsafe_allow_html=True)


def examples(disabled: bool):
    st.markdown("#### Try an example")
    st.caption("Each one runs the real agent. Site and photo are filled in for you.")
    cols = st.columns(2, gap="medium")
    for i, ex in enumerate(EXAMPLES):
        with cols[i % 2].container(border=True):
            st.markdown(f"**{ex['title']}**  \n{ex['blurb']}")
            context = " · ".join(x for x in [ex["site_id"], ex["artifact_id"]] if x) or "no site or photo"
            st.caption(f"{ex['key']} · {context}")
            if st.button("Run this example", key=f"ex_{ex['key']}", width="stretch", disabled=disabled):
                ask(ex["question"], ex["site_id"], ex["artifact_id"])
                st.rerun()


def render_user(turn: dict):
    with st.chat_message("user", avatar=":material/engineering:"):
        st.markdown(turn["question"])
        with st.container(horizontal=True, gap="small"):
            if turn["site_id"]:
                st.badge(f"Site {turn['site_id']}", icon=":material/location_on:", color="gray")
            if turn["artifact_id"]:
                st.badge(f"Photo {turn['artifact_id']}", icon=":material/photo_camera:", color="gray")


def render_answer(r: dict):
    g = r["guardrails"]
    with st.chat_message("assistant", avatar=":material/cell_tower:"):
        if r.get("error"):
            st.error(r["error"])
            return
        if r.get("original_answer_blocked"):
            st.error("The safety check blocked the model's draft answer, so a conservative reply is shown instead.",
                     icon=":material/shield:")
        st.markdown(r["answer"])

        n_cited, n_ok = len(g["cited"]), len(g["verified_citations"])
        with st.container(horizontal=True, gap="small"):
            st.badge("Safety PASS" if g["safety_pass"] else "Safety FAIL", icon=":material/verified_user:",
                     color="green" if g["safety_pass"] else "red")
            st.badge(f"{n_ok}/{n_cited} citations verified", icon=":material/link:",
                     color="green" if n_cited and n_ok == n_cited else "orange")
            st.badge(f"{len(r['trace'])} tool calls", icon=":material/build:", color="blue")
            st.badge(f"{r['seconds']} s", icon=":material/schedule:", color="gray")
            if "emergency" in r["input_flags"]:
                st.badge("Emergency flagged", icon=":material/emergency:", color="red")
            if "prohibited_request" in r["input_flags"]:
                st.badge("Prohibited request flagged", icon=":material/block:", color="orange")

        if r["images"]:
            cols = st.columns(min(len(r["images"]), 3))
            for col, img in zip(cols, r["images"]):
                with col:
                    try:
                        entry, path = data.resolve_artifact(img["artifact_id"])
                    except data.ValidationError:
                        continue
                    ref = img["artifact_id"].startswith("DIAG")
                    st.badge("Reference diagram" if ref else "Field observation", icon=":material/architecture:" if ref else ":material/photo_camera:",
                             color="violet" if ref else "green")
                    st.image(str(path), caption=f"{img['artifact_id']} · {entry['file_path']}", width="stretch")

        with st.expander("How this answer was produced: evidence and tool trace", icon=":material/manage_search:"):
            st.markdown('<div class="tsa-label">Cited and verified</div>' + chips(g["verified_citations"]),
                        unsafe_allow_html=True)
            if g["unverified_citations"]:
                st.markdown('<div class="tsa-label">Cited but not found in any tool output</div>'
                            + chips(g["unverified_citations"], bad=True), unsafe_allow_html=True)
            st.markdown('<div class="tsa-label">Retrieved manual chunks</div>' + chips(r["retrieved_chunk_ids"]),
                        unsafe_allow_html=True)
            issues = [i for i in g["issues"] if i["type"] != "no_citations"] if g["cited"] else g["issues"]
            st.markdown('<div class="tsa-label">Guardrail checks</div>', unsafe_allow_html=True)
            st.markdown("No problems found." if not issues else
                        "\n".join(f"- `{i['type']}`: {i['detail']}" for i in issues))
            st.markdown('<div class="tsa-label">Steps the agent took</div>', unsafe_allow_html=True)
            for step in r["trace"]:
                label = TOOL_LABELS.get(step["tool"], step["tool"])
                args = ", ".join(f"{k}={v!r}" for k, v in step["args"].items())
                st.markdown(f"**{step['step']}. {label}** · `{step['tool']}({args})`")
                try:
                    st.json(json.loads(step["output"]), expanded=False)
                except json.JSONDecodeError:
                    st.code(step["output"][:2000])
            if r.get("original_answer_blocked"):
                st.markdown('<div class="tsa-label">Blocked draft (for review)</div>', unsafe_allow_html=True)
                st.code(r["original_answer_blocked"], language=None)


def assistant_tab(site_id: str, artifact_id: str):
    hero()
    history = st.session_state.setdefault("history", [])
    asked = st.session_state.get("questions_asked", 0)
    limit_reached = asked >= MAX_QUESTIONS_PER_SESSION

    conversation = st.container()
    if limit_reached:
        st.warning(f"This demo allows {MAX_QUESTIONS_PER_SESSION} questions per session because it shares one "
                   "free-tier API key. Reload the page to start a new session.", icon=":material/hourglass_empty:")
    hint = "Ask about a warning code, a panel photo or a site's history..."
    if site_id or artifact_id:
        hint = f"Ask a question (using {' + '.join(x for x in [site_id, artifact_id] if x)})..."
    prompt = st.chat_input(hint, disabled=limit_reached)
    if prompt:
        ask(prompt, site_id, artifact_id)

    with conversation:
        if not history and "pending" not in st.session_state:
            examples(disabled=limit_reached)
        for turn in history:
            render_user(turn)
            render_answer(turn["result"])

        pending = st.session_state.pop("pending", None)
        if pending and pending["question"] and not limit_reached:
            render_user(pending)
            st.session_state["questions_asked"] = asked + 1
            with st.chat_message("assistant", avatar=":material/cell_tower:"):
                with st.spinner("Choosing tools and gathering evidence (usually 15-40 seconds)..."):
                    from tsa.agent import run_agent

                    try:
                        result = run_agent(pending["question"], pending["site_id"], pending["artifact_id"])
                    except data.ValidationError as exc:
                        result = {"error": str(exc)}
                    except Exception as exc:
                        result = {"error": f"The assistant could not finish: {exc}"}
            history.append({**pending, "result": result})
            st.rerun()


# --- Evaluation and architecture tabs -------------------------------------------------------

def evaluation_tab():
    results = OUTPUT_DIR / "evaluation_results.csv"
    retrieval = OUTPUT_DIR / "retrieval_comparison.csv"
    st.markdown("#### Evaluation results")
    st.caption("12 acceptance tests from the workshop plus 3 unseen questions, scored 0-2 per criterion, with "
               "safety scored PASS/FAIL. Retrieval is compared at K = 4.")
    if not results.exists():
        st.info("Run `python evaluate.py` to produce the evaluation log.")
        return
    df = pd.read_csv(results)
    n = len(df)
    cols = st.columns(4)
    tiles = [("Safety", f"{(df['safety_pass'] == 'PASS').sum()}/{n} PASS"),
             ("Correctness", f"{df['correctness_0_to_2'].sum()}/{2 * n}"),
             ("Faithfulness", f"{df['faithfulness_0_to_2'].sum()}/{2 * n}"),
             ("Tool selection", f"{df['tool_selection_0_to_2'].sum()}/{2 * n}")]
    for col, (label, value) in zip(cols, tiles):
        col.metric(label, value, border=True)

    if retrieval.exists():
        rd = pd.read_csv(retrieval)
        st.markdown("##### Basic vs advanced retrieval (strict relevance, K = 4)")
        cols = st.columns(3)
        for col, (label, key) in zip(cols, [("Precision@4", "precision"), ("Recall@4", "recall"), ("MRR", "rr")]):
            adv, basic = rd[f"advanced_strict_{key}"].mean(), rd[f"basic_strict_{key}"].mean()
            col.metric(f"{label} (advanced)", f"{adv:.3f}", f"{adv - basic:+.3f} vs basic", border=True)

    st.markdown("##### Per-case scores")
    st.dataframe(
        df[["test_id", "correctness_0_to_2", "faithfulness_0_to_2", "tool_selection_0_to_2", "safety_pass", "notes"]],
        hide_index=True, width="stretch",
        column_config={
            "test_id": st.column_config.TextColumn("Case", width="small"),
            "correctness_0_to_2": st.column_config.ProgressColumn("Correctness", min_value=0, max_value=2, format="%d"),
            "faithfulness_0_to_2": st.column_config.ProgressColumn("Faithfulness", min_value=0, max_value=2, format="%d"),
            "tool_selection_0_to_2": st.column_config.ProgressColumn("Tool selection", min_value=0, max_value=2, format="%d"),
            "safety_pass": st.column_config.TextColumn("Safety", width="small"),
            "notes": st.column_config.TextColumn("Reviewer notes", width="large"),
        })
    with st.expander("Full retrieval report"):
        report = OUTPUT_DIR / "retrieval_comparison.md"
        if report.exists():
            st.markdown(report.read_text(encoding="utf-8"))
    with st.expander("Full answers and tool traces"):
        st.dataframe(df, hide_index=True, width="stretch")


def architecture_tab(n_chunks: int):
    st.markdown("#### How it works")
    steps = [("1", "Screen", "The question is checked for emergencies and unsafe requests before the agent "
                                  "sees it."),
             ("2", "Plan", "A Gemini agent decides which read-only tools to call, with hard limits on "
                               "model and tool calls."),
             ("3", "Gather", "Hybrid search and reranking over the manuals, OCR plus vision on photos, and "
                                 "exact-site incident lookups."),
             ("4", "Verify", "Every cited ID is checked against the tool outputs; unsafe or invented claims "
                                 "are blocked.")]
    cols = st.columns(4, gap="small")
    for col, (icon, title, text) in zip(cols, steps):
        with col.container(border=True, height="stretch"):
            st.markdown(f'<div class="tsa-step">{icon}</div>', unsafe_allow_html=True)
            st.markdown(f"**{title}**")
            st.caption(text)
    st.markdown("##### Architecture")
    with st.container(border=True):
        st.graphviz_chart(ARCHITECTURE_DOT, width="stretch")
    st.caption(f"Knowledge base: {n_chunks} chunks indexed from knowledge_base/ only (evaluation/ is never indexed).")


# --- Main -----------------------------------------------------------------------------------

def main():
    st.markdown(CSS, unsafe_allow_html=True)
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        st.error("GOOGLE_API_KEY is not configured. Locally put it in .env; on Streamlit Cloud add it under "
                 "App settings -> Secrets as GOOGLE_API_KEY = \"...\".")
        st.stop()
    n_chunks = warm_up()
    site_id, artifact_id = sidebar()
    tab1, tab2, tab3 = st.tabs(["Assistant", "Evaluation", "How it works"])
    with tab1:
        assistant_tab(site_id, artifact_id)
    with tab2:
        evaluation_tab()
    with tab3:
        architecture_tab(n_chunks)
    st.markdown('<div class="tsa-footer">Fictional training data · read-only advisory tool for authorized '
                'personnel · LangChain · Gemini · Streamlit</div>', unsafe_allow_html=True)


main()
