import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")  # set variables win over .env

API_URL = st.sidebar.text_input("API URL", "http://localhost:8000/ask")
TOP_K = st.sidebar.slider("Max excerpts sent to LLM", 1, 10, 5)

st.title("ScienceFit")
st.caption("Research-backed answers on resistance training.")


def auth_headers() -> dict:
    """The API's shared secret, when this environment has one (API_SHARED_SECRET); never shown in the UI."""
    secret = os.getenv("API_SHARED_SECRET") or ""
    return {"X-API-Secret": secret} if secret else {}


DAILY_LIMIT = "Daily limit reached. Try again tomorrow."  # the API's 429 reply (docs/api.md)


def ask(question: str) -> dict:
    try:
        r = requests.post(API_URL, json={"question": question, "top_k": TOP_K}, headers=auth_headers(), timeout=180)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:  # not str(e): it holds the URL
        status = getattr(e.response, "status_code", None)
        reason = f"HTTP {status}" if status else type(e).__name__
        text = DAILY_LIMIT if status == 429 else f"API error: {reason}"
        return {"answer": text, "refused": True, "sources": [], "unverified_citations": [], "no_citations": False}


EVIDENCE_LABELS = {"narrative_review": "narrative review", "scoping_review": "scoping review",
                   "position_stand": "position stand"}
SECONDHAND_PASSAGE = "this passage retells other studies"
ABSTRACT_ONLY = "abstract only"  # text_source "abstract": the library has no full text or PDF for this paper


def source_line(s: dict) -> str:
    title = s.get("title", s["paper_id"])
    link = f"[{title}]({s['doi']})" if s.get("doi") else title
    meta = " · ".join(str(x) for x in (s.get("year"), s.get("journal"), s.get("design")) if x)
    status = "**✓ cited**" if s["cited"] else "_retrieved, not cited_"
    label = EVIDENCE_LABELS.get(s.get("evidence"))  # an older API without the fields: nothing
    if not label and s.get("evidence") == "primary" and s.get("secondhand_passage"):
        label = SECONDHAND_PASSAGE
    if label:
        status += f" · _{label}_"
    if s.get("text_source") == "abstract":
        status += f" · _{ABSTRACT_ONLY}_"
    return f"- **[{s['paper_id']}]** {link}  \n  {meta} · relevance {s['relevance']:.2f} · {status}"


def render_sources(res: dict) -> None:
    if res.get("no_citations"):
        st.warning("This answer has no recognised citations. Check it against the sources.")
    if res.get("unverified_citations"):
        st.warning("Citations not found in the retrieved papers: " + ", ".join(res["unverified_citations"]))
    if res.get("sources"):
        with st.expander(f"Sources ({len(res['sources'])})"):
            st.markdown("\n".join(source_line(s) for s in res["sources"]))


if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn["role"] == "assistant":
            render_sources(turn["res"])

if question := st.chat_input("Ask about hypertrophy, volume, frequency..."):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and reranking papers..."):
            res = ask(question)
        st.markdown(res["answer"])
        render_sources(res)
    st.session_state.history.append({"role": "assistant", "content": res["answer"], "res": res})
