import os
import sys
import time
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

API_URL = os.getenv("DOCBRAIN_API_URL", "").rstrip("/")
USE_API = bool(API_URL)

st.set_page_config(page_title="DocBrain", layout="wide", page_icon="📄")


@st.cache_resource
def _direct_components():
    from src.pipeline import Pipeline
    from src.qa import QAEngine

    pipeline = Pipeline(
        classifier_path=Path(os.getenv("DOCBRAIN_CLASSIFIER_PATH", "models/classifier.joblib")),
        db_path=Path(os.getenv("DOCBRAIN_DB_PATH", "chroma_db")),
    )
    return pipeline, QAEngine(retriever=pipeline.retriever)


def _auth_headers() -> dict:
    token = st.session_state.get("token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _api_login(username: str, password: str) -> tuple[bool, str]:
    try:
        r = requests.post(
            f"{API_URL}/auth/login",
            data={"username": username, "password": password},
            timeout=10,
        )
        if r.status_code == 200:
            st.session_state["token"] = r.json()["access_token"]
            st.session_state["username"] = username
            return True, ""
        return False, r.json().get("detail", "login failed")
    except requests.RequestException as e:
        return False, str(e)


def _api_register(username: str, password: str) -> tuple[bool, str]:
    try:
        r = requests.post(
            f"{API_URL}/auth/register",
            json={"username": username, "password": password},
            timeout=10,
        )
        if r.status_code == 201:
            return True, ""
        return False, r.json().get("detail", "register failed")
    except requests.RequestException as e:
        return False, str(e)


def _logout():
    st.session_state.pop("token", None)
    st.session_state.pop("username", None)


def _api_request(method: str, path: str, **kwargs) -> requests.Response:
    headers = kwargs.pop("headers", {}) | _auth_headers()
    r = requests.request(method, f"{API_URL}{path}", headers=headers, **kwargs)
    if r.status_code == 401:
        _logout()
        st.error("session expired, please log in again")
        st.rerun()
    return r


def _stats_via_api() -> dict:
    r = _api_request("GET", "/stats")
    return r.json() if r.ok else {}


def _login_screen():
    st.title("🔐 DocBrain login")
    tab_login, tab_register = st.tabs(["Log in", "Register"])

    with tab_login:
        with st.form("login_form"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Log in") and u and p:
                ok, err = _api_login(u, p)
                if ok:
                    st.rerun()
                else:
                    st.error(err)

    with tab_register:
        with st.form("register_form"):
            u = st.text_input("Username", key="reg_u")
            p = st.text_input("Password (min 8)", type="password", key="reg_p")
            if st.form_submit_button("Register") and u and p:
                ok, err = _api_register(u, p)
                if ok:
                    st.success("Registered. Now log in on the other tab.")
                else:
                    st.error(err)


def _build_filters(doc_type: str) -> dict | None:
    return None if doc_type == "(any)" else {"doc_type": doc_type}


def _process_direct(uploaded_file) -> dict:
    pipeline, _ = _direct_components()
    upload_dir = Path(os.getenv("DOCBRAIN_UPLOAD_DIR", "data/uploads"))
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / uploaded_file.name
    target.write_bytes(uploaded_file.getvalue())
    doc = pipeline.process(target)
    return {
        "doc_name": doc.path.name,
        "doc_type": doc.doc_type,
        "page_count": len(doc.pages),
        "entity_count": len(doc.entities),
    }


if USE_API and "token" not in st.session_state:
    _login_screen()
    st.stop()


st.title("📄 DocBrain")
mode_label = f"API as **{st.session_state['username']}**" if USE_API else "direct (in-process)"
st.caption(f"Mode: {mode_label} • {API_URL or 'no API'}")

with st.sidebar:
    st.header("Stats")
    if USE_API:
        s = _stats_via_api()
        st.metric("Indexed chunks", s.get("indexed_chunks", "?"))
        st.metric("Queued jobs", s.get("queued_jobs", "?"))
        if st.button("Log out"):
            _logout()
            st.rerun()
    else:
        try:
            pipeline, _ = _direct_components()
            st.metric("Indexed chunks", pipeline.retriever.count())
        except Exception as e:
            st.error(f"init failed: {e}")

upload_tab, search_tab, ask_tab = st.tabs(["Upload", "Search", "Ask"])

with upload_tab:
    st.subheader("Upload a document")
    uploaded = st.file_uploader(
        "PDF or scanned image",
        type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"],
    )
    if uploaded and st.button("Process"):
        with st.spinner("processing..."):
            try:
                if USE_API:
                    r = _api_request(
                        "POST",
                        "/upload",
                        files={"file": (uploaded.name, uploaded.getvalue())},
                    )
                    job = r.json()
                    st.success(f"queued: {job['job_id']}")
                    progress = st.progress(0, text="waiting in queue...")
                    for tick in range(120):
                        time.sleep(2)
                        info = _api_request("GET", f"/jobs/{job['job_id']}").json()
                        progress.progress(min((tick + 1) / 30, 1.0), text=f"status: {info['status']}")
                        if info["status"] == "finished":
                            progress.empty()
                            st.success(f"done: {info['result']}")
                            break
                        if info["status"] == "failed":
                            progress.empty()
                            st.error(info.get("error", "job failed"))
                            break
                else:
                    result = _process_direct(uploaded)
                    st.success(result)
            except Exception as e:
                st.error(f"failed: {e}")

with search_tab:
    st.subheader("Semantic search")
    query = st.text_input("Query", placeholder="e.g. termination notice period")
    col1, col2 = st.columns(2)
    with col1:
        k = st.slider("Results", 1, 20, 5)
    with col2:
        doc_type = st.selectbox("Doc type", ["(any)", "invoice", "contract", "report", "memo"])

    if st.button("Search") and query:
        with st.spinner("searching..."):
            try:
                if USE_API:
                    r = _api_request(
                        "POST",
                        "/search",
                        json={"query": query, "k": k, "filters": _build_filters(doc_type)},
                    )
                    hits = r.json() if r.ok else []
                else:
                    hits = [
                        {"chunk_id": h.chunk_id, "text": h.text, "score": h.score, "metadata": h.metadata}
                        for h in _direct_components()[0].retriever.search(
                            query, k=k, filters=_build_filters(doc_type)
                        )
                    ]
            except Exception as e:
                st.error(f"failed: {e}")
                hits = []

        for i, h in enumerate(hits, 1):
            with st.expander(
                f"[{i}] {h['metadata'].get('doc_name')} p.{h['metadata'].get('page_num')} — score {h['score']:.3f}"
            ):
                st.write(h["text"])
                st.json(h["metadata"])

with ask_tab:
    st.subheader("Ask a question")
    question = st.text_area("Question", placeholder="What is the termination clause?")
    col1, col2 = st.columns(2)
    with col1:
        k = st.slider("Context chunks", 1, 15, 5, key="ask_k")
    with col2:
        doc_type = st.selectbox(
            "Doc type",
            ["(any)", "invoice", "contract", "report", "memo"],
            key="ask_dt",
        )

    if st.button("Ask") and question:
        with st.spinner("thinking..."):
            try:
                if USE_API:
                    r = _api_request(
                        "POST",
                        "/ask",
                        json={"question": question, "k": k, "filters": _build_filters(doc_type)},
                    )
                    ans = r.json()
                else:
                    a = _direct_components()[1].ask(question, k=k, filters=_build_filters(doc_type))
                    ans = {
                        "answer": a.text,
                        "citations": [
                            {"chunk_id": c.chunk_id, "text": c.text, "metadata": c.metadata}
                            for c in a.citations
                        ],
                        "backend": a.backend,
                    }

                st.markdown(f"**Answer** _(via {ans['backend']})_")
                st.write(ans["answer"])
                if ans["citations"]:
                    st.markdown("**Citations**")
                    for i, c in enumerate(ans["citations"], 1):
                        with st.expander(
                            f"[{i}] {c['metadata'].get('doc_name')} p.{c['metadata'].get('page_num')}"
                        ):
                            st.write(c["text"])
            except Exception as e:
                st.error(f"failed: {e}")
