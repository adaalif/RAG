import os
import json
import streamlit as st
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000")

# ── Page Config ────────────────────────────────────────────────────
st.set_page_config(page_title="RAG Notebook", page_icon="📓", layout="wide")

# ── Session State Init ─────────────────────────────────────────────
if "selected_notebook" not in st.session_state:
    st.session_state.selected_notebook = None
if "messages" not in st.session_state:
    st.session_state.messages = []


# ── API Helpers ────────────────────────────────────────────────────
def api_get(path: str):
    try:
        r = requests.get(f"{API_URL}{path}", timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend. Make sure the FastAPI server is running on port 8000.")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post(path: str, json_data=None, files=None):
    try:
        r = requests.post(f"{API_URL}{path}", json=json_data, files=files, timeout=300)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend.")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post_stream(path: str, json_data=None):
    """POST and return the raw response for SSE streaming."""
    try:
        r = requests.post(f"{API_URL}{path}", json=json_data, stream=True, timeout=120)
        r.raise_for_status()
        return r
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend.")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_delete(path: str):
    try:
        r = requests.delete(f"{API_URL}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def parse_sse_stream(response):
    """Parse SSE stream, yielding text tokens and capturing sources."""
    sources = []
    next_is_sources = False

    for line in response.iter_lines(decode_unicode=True):
        if not line:
            next_is_sources = False
            continue
        if line.startswith("event: sources"):
            next_is_sources = True
            continue
        if line.startswith("data: "):
            payload = line[6:]
            if next_is_sources:
                try:
                    sources.extend(json.loads(payload))
                except json.JSONDecodeError:
                    pass
                next_is_sources = False
            else:
                yield payload

    # Store sources in session state so we can access them after streaming
    st.session_state._last_sources = sources


# ── Sidebar ────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📓 RAG Notebook")
    st.markdown("---")

    # Create notebook
    st.subheader("Create Notebook")
    new_name = st.text_input("Notebook name", placeholder="My Research")
    if st.button("➕ Create", use_container_width=True):
        if new_name.strip():
            result = api_post("/notebooks", json_data={"name": new_name.strip()})
            if result:
                st.session_state.selected_notebook = result["id"]
                st.session_state.messages = []
                st.rerun()
        else:
            st.warning("Enter a name first.")

    st.markdown("---")

    # Select notebook
    st.subheader("Notebooks")
    notebooks = api_get("/notebooks")
    if notebooks:
        for nb in notebooks:
            col1, col2 = st.columns([4, 1])
            with col1:
                is_selected = st.session_state.selected_notebook == nb["id"]
                label = f"{'📖 ' if is_selected else '📕 '}{nb['name']}"
                if st.button(label, key=f"sel_{nb['id']}", use_container_width=True):
                    st.session_state.selected_notebook = nb["id"]
                    st.session_state.messages = []
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"del_{nb['id']}"):
                    api_delete(f"/notebooks/{nb['id']}")
                    if st.session_state.selected_notebook == nb["id"]:
                        st.session_state.selected_notebook = None
                        st.session_state.messages = []
                    st.rerun()
    else:
        st.caption("No notebooks yet. Create one above.")

    # Upload documents (only if notebook selected)
    if st.session_state.selected_notebook:
        st.markdown("---")
        st.subheader("Upload Documents")
        uploaded_files = st.file_uploader(
            "Drop PDF, TXT, or MD files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="file_uploader",
        )
        if uploaded_files and st.button("📤 Upload & Ingest", use_container_width=True):
            total = len(uploaded_files)
            progress = st.progress(0, text="Starting ingestion...")
            for i, uf in enumerate(uploaded_files):
                progress.progress(
                    i / total,
                    text=f"⏳ Ingesting {uf.name}... ({i+1}/{total}) — this may take a minute on first run",
                )
                result = api_post(
                    f"/notebooks/{st.session_state.selected_notebook}/upload",
                    files={"file": (uf.name, uf.getvalue(), uf.type or "application/octet-stream")},
                )
                if result:
                    st.success(f"✅ {uf.name} → {result['chunks']} chunks")
                else:
                    st.error(f"❌ Failed to ingest {uf.name}")
            progress.progress(1.0, text="✅ Ingestion complete!")
            st.toast("📄 All documents ingested!", icon="✅")
            st.balloons()
            import time; time.sleep(2)
            st.rerun()

        # Show sources
        sources = api_get(f"/notebooks/{st.session_state.selected_notebook}/sources")
        if sources and sources.get("sources"):
            st.markdown("---")
            st.subheader("Sources")
            for s in sources["sources"]:
                st.caption(f"📄 {s}")


# ── Main Chat Area ────────────────────────────────────────────────
if not st.session_state.selected_notebook:
    st.markdown(
        """
        <div style="text-align: center; padding: 100px 20px;">
            <h1>📓 RAG Notebook</h1>
            <p style="font-size: 1.2em; color: #888;">
                Create or select a notebook from the sidebar to start chatting with your documents.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    # Get notebook info for header
    notebooks_list = api_get("/notebooks") or []
    nb_name = "Notebook"
    for nb in notebooks_list:
        if nb["id"] == st.session_state.selected_notebook:
            nb_name = nb["name"]
            break

    st.header(f"📖 {nb_name}")

    # Display message history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📚 Sources"):
                    for src in msg["sources"]:
                        st.caption(f"**{src['source']}**: {src['snippet']}...")

    # Chat input
    if question := st.chat_input("Ask a question about your documents..."):
        # Show user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Stream response from backend
        with st.chat_message("assistant"):
            st.session_state._last_sources = []
            response = api_post_stream(
                f"/notebooks/{st.session_state.selected_notebook}/query",
                json_data={"question": question},
            )

            if response:
                answer = st.write_stream(parse_sse_stream(response))
                response.close()

                sources = st.session_state._last_sources
                if sources:
                    with st.expander("📚 Sources"):
                        for src in sources:
                            st.caption(f"**{src['source']}**: {src['snippet']}...")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
            else:
                error_msg = "Sorry, something went wrong. Please try again."
                st.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

