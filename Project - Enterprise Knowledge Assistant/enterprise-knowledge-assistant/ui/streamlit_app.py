"""Streamlit front end: chat with cited answers + the retrieval-path trace.

The UI is a thin client: every action is an HTTP call to the FastAPI
backend (API_BASE_URL). It holds no AI logic of its own.
"""

import os

import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
TIMEOUT = (5, 180)  # (connect, read) seconds — the agent can take a while on a CPU-only local LLM

NODE_ICONS = {
    "guardrail": ":material/shield:",
    "route": ":material/alt_route:",
    "rewrite": ":material/edit_note:",
    "retrieve": ":material/search:",
    "grade": ":material/fact_check:",
    "generate": ":material/chat:",
    "refuse": ":material/block:",
}

SUGGESTIONS = {
    ":material/beach_access: Annual leave": "How many days of annual leave do I get, and can I carry any over?",
    ":material/flight: Long-haul travel": "I'm flying 8 hours to Tokyo for a conference. What class can I fly "
    "and what is my hotel limit?",
    ":material/public: WFA days": "How many WFA days do I get and do they count against my leave?",
    ":material/router: SenseHub LED": "My SenseHub X2 LED is blinking amber. What does that mean?",
}

st.set_page_config(page_title="Enterprise knowledge assistant", page_icon=":material/menu_book:")

# --------------------------------------------------------------- state ----
st.session_state.setdefault("token", None)
st.session_state.setdefault("messages", [])


def api(method: str, path: str, **kwargs) -> requests.Response:
    headers = kwargs.pop("headers", {})
    if st.session_state.token:
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    response = requests.request(method, f"{API_BASE_URL}{path}", headers=headers, timeout=TIMEOUT, **kwargs)
    if response.status_code == 401 and st.session_state.token:
        st.session_state.token = None  # expired — force a fresh login
    return response


def error_detail(response: requests.Response) -> str:
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


# ------------------------------------------------------------- sidebar ----
with st.sidebar:
    st.header("Knowledge assistant")

    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=5).json()
        index = health.get("index", {})
        if health["status"] == "ok":
            st.success(
                f"API healthy · {index.get('chunks', 0)} chunks indexed · reranker {index.get('reranker', '?')}",
                icon=":material/check_circle:",
            )
        else:
            st.warning(f"API degraded: {health['dependencies']}", icon=":material/warning:")
        rebuild = index.get("rebuild", {})
        if rebuild.get("state") == "running":
            st.info(f"Rebuilding index from registry — {rebuild.get('detail', '')}", icon=":material/sync:")
    except requests.RequestException as exc:
        health = None
        st.error(f"Cannot reach the API at {API_BASE_URL}: {exc}", icon=":material/error:")

    if not st.session_state.token:
        with st.form("login"):
            st.subheader("Sign in")
            username = st.text_input(
                "Username", value=os.environ.get("DEMO_USERNAME", "demo"), key="login_username"
            )
            password = st.text_input(
                "Password", type="password", value=os.environ.get("DEMO_PASSWORD", ""), key="login_password"
            )
            if st.form_submit_button("Sign in", icon=":material/login:", width="stretch", key="login_submit"):
                r = requests.post(
                    f"{API_BASE_URL}/api/v1/auth/token",
                    data={"username": username, "password": password},
                    timeout=TIMEOUT,
                )
                if r.ok:
                    st.session_state.token = r.json()["access_token"]
                    st.rerun()
                else:
                    st.error(error_detail(r))
        st.stop()

    st.subheader("Answering")
    pipeline = st.segmented_control(
        "Pipeline",
        key="pipeline",
        options=["agent", "naive"],
        default="agent",
        format_func={"agent": "Agentic (v2)", "naive": "Naive (v1)"}.get,
        help="Naive: retrieve once, answer. Agentic: route → rewrite → retrieve → grade → answer or refuse.",
    )
    retrieval_mode = st.segmented_control(
        "Retrieval",
        key="retrieval_mode",
        options=["vector", "hybrid", "hybrid+rerank"],
        default=(health or {}).get("config", {}).get("retrieval_mode", "hybrid+rerank"),
        help="Switch live to compare: embeddings only, + BM25 keyword fusion, + cross-encoder reranking.",
    )
    # A segmented control returns None when the selected option is clicked again.
    pipeline = pipeline or "agent"
    retrieval_mode = retrieval_mode or "hybrid+rerank"

    st.subheader("Documents")
    uploads = st.file_uploader(
        "Add documents", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True, key="uploader"
    )
    if uploads and st.button("Ingest", icon=":material/upload:", width="stretch"):
        for f in uploads:
            with st.spinner(f"Ingesting {f.name}…"):
                r = api("POST", "/api/v1/documents", files={"file": (f.name, f.getvalue())})
            if r.ok:
                body = r.json()
                verb = "Already ingested" if body["status"] == "duplicate" else "Ingested"
                st.toast(
                    f"{verb}: {f.name} ({body['document']['chunk_count']} chunks)", icon=":material/done:"
                )
            else:
                st.error(f"{f.name}: {error_detail(r)}")

    r = api("GET", "/api/v1/documents")
    docs = r.json() if r.ok else []
    if docs:
        st.dataframe(
            [{"File": d["filename"], "Chunks": d["chunk_count"], "Pages": d["page_count"]} for d in docs],
            hide_index=True,
            alt="Ingested documents",
        )
        to_delete = st.selectbox(
            "Remove a document", options=[None, *docs], format_func=lambda d: d["filename"] if d else "—"
        )
        if to_delete and st.button("Delete", icon=":material/delete:", width="stretch"):
            api("DELETE", f"/api/v1/documents/{to_delete['id']}")
            st.rerun()
    else:
        st.caption("No documents yet. Upload some above, or run `python scripts/seed_documents.py`.")

    if st.button("Clear chat", icon=":material/restart_alt:", width="stretch"):
        st.session_state.messages = []
        st.rerun()


# -------------------------------------------------------------- render ----
def render_trace(trace: list[dict], expanded: bool = False) -> None:
    if not trace:
        return
    with st.status(
        f"Retrieval path · {len(trace)} steps", type="compact", state="complete", expanded=expanded
    ):
        for step in trace:
            node = step.get("node", "?")
            failed = node in ("refuse", "guardrail")
            with st.status(
                f"**{node}** — {step.get('summary', '')}",
                type="step",
                state="error" if failed else "complete",
            ):
                data = step.get("data") or {}
                for chunk in data.get("chunks", []):
                    page = f", p. {chunk['page']}" if chunk.get("page") else ""
                    score = f" · score {chunk['score']:.3f}" if chunk.get("score") is not None else ""
                    st.caption(f"{chunk['source']}{page}{score}")
                if data.get("queries"):
                    st.caption(" · ".join(data["queries"]))
                if data.get("quarantined"):
                    st.caption(f"Quarantined: {', '.join(data['quarantined'])}")
                if data.get("unsupported"):
                    st.caption("Unsupported: " + " / ".join(data["unsupported"]))


def render_answer(msg: dict) -> None:
    meta = msg.get("meta", {})
    if meta.get("refused"):
        st.warning(msg["content"], title="No reliable answer", icon=":material/block:")
    else:
        st.markdown(msg["content"])

    usage = meta.get("usage", {})
    cost = f"${usage.get('cost_usd', 0):.4f}" if usage.get("cost_usd") else "$0 (local)"
    st.caption(
        f"{meta.get('pipeline', '')} · {meta.get('retrieval_mode', '')} · {meta.get('latency_ms', 0) / 1000:.1f}s · "
        f"{usage.get('input_tokens', 0) + usage.get('output_tokens', 0)} tokens · {cost} · "
        f"{meta.get('attempts', 0)} retrieval attempt(s)"
    )

    citations = meta.get("citations") or []
    if citations:
        with st.expander(f"Sources ({len(citations)})", icon=":material/format_quote:"):
            for c in citations:
                page = f", page {c['page']}" if c.get("page") else ""
                st.markdown(f"**[{c['id']}] {c['source']}{page}**")
                st.caption(c["text"])
    render_trace(meta.get("trace") or [])


# ---------------------------------------------------------------- main ----
st.title("Enterprise knowledge assistant")
st.caption(
    "Answers from Acme's own documents — every claim cited, and an honest refusal when the documents don't say."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_answer(msg)
        else:
            st.markdown(msg["content"])

prompt = st.chat_input("Ask about policies, procedures or products", submit_mode="disable", key="chat")

if not st.session_state.messages:
    suggestions = st.empty()
    picked = suggestions.pills("Try asking", list(SUGGESTIONS), label_visibility="collapsed")
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions.empty()

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-4:]]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the documents…"):
            r = api(
                "POST",
                "/api/v1/chat",
                json={
                    "question": prompt,
                    "pipeline": pipeline,
                    "retrieval_mode": retrieval_mode,
                    "history": history,
                },
            )
        if r.ok:
            body = r.json()
            message = {"role": "assistant", "content": body["answer"], "meta": body}
            render_answer(message)
            st.session_state.messages.append(message)
        else:
            st.error(error_detail(r), title=f"Request failed ({r.status_code})")
