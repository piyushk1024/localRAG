# app.py — minimal Streamlit skeleton for your local RAG
import os, sys
from dotenv import load_dotenv
import streamlit as st
import BasicRag as BR

load_dotenv()

st.set_page_config(page_title="Local RAG UI", layout="wide")
st.title("Local RAG UI (Skeleton)")

# ---- Sidebar: basic env info (read-only) ----
st.sidebar.header("Config (read-only)")
st.sidebar.markdown(f"**DATA_ROOT**: `{os.getenv('DATA_ROOT', './data')}`")
st.sidebar.markdown(f"**DB_ROOT**: `{os.getenv('DB_ROOT', './db')}`")
st.sidebar.markdown(f"**REGISTRY_FILE**: `{os.getenv('REGISTRY_FILE', './registry.json')}`")

# ---- Main: tabs (placeholders only) ----
tab_ingest, tab_ask, tab_registry, tab_eval = st.tabs(
    ["Ingest", "Ask", "Registry / Vectors", "Evaluate"]
)

with tab_ingest:
    st.subheader("Ingest")
    st.caption("Upload docs to a domain and save them under DATA_ROOT.")

    data_root = os.getenv("DATA_ROOT", "./data")
    os.makedirs(data_root, exist_ok=True)

    # list existing domains
    domains = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
    domain_choice = st.selectbox("Choose domain", ["<new domain>"] + domains)

    if domain_choice == "<new domain>":
        new_domain = st.text_input("New domain name")
        target_domain = new_domain.strip()
    else:
        target_domain = domain_choice

    uploaded_files = st.file_uploader("Upload files", type=["txt", "pdf"], accept_multiple_files=True)
    
    dest_dir = os.path.join(data_root, target_domain)

    if st.button("Save files to domain"):
        if not target_domain:
            st.error("Please enter or select a domain")
        else:
            for f in uploaded_files or []:
                with open(os.path.join(dest_dir, f.name), "wb") as out:
                    out.write(f.read())

            # now trigger your RAG ingestion            
            changed = BR.ingest_all()   # this re-scans DATA_ROOT and updates vector DB
            if changed:
                st.success(f"Ingested/updated {len(changed)} docs")
                st.json(changed)
            else:
                st.info("No new changes detected")


with tab_ask:
    st.subheader("Ask")
    registry_path = os.getenv("REGISTRY_FILE", "./registry.json")
    
    registry = BR.load_registry()
    all_domains = sorted(list(registry.keys()))
    dom_sel = st.multiselect("Domains (optional)", options=all_domains, default=all_domains)

    docs = []
    for d in dom_sel or []:
        try:
            for k, meta in registry.get(d, {}).items():
                src = meta.get("source")
                if src:
                    docs.append(src)
        except Exception:
            pass
    docs = sorted(list(set(docs)))
    doc_sel = st.multiselect("Docs (optional)", options=docs)

    # ---- Retrieval knobs (guarded; only set if present in BR) ----

    st.markdown("**Retrieval (MMR) knobs**")
    col1, col2, col3, col4 = st.columns(4)
    with col1:  k = st.slider("k", 1, 20, int(os.getenv("MMR_K", 8)))
    with col2:  fetch_k = st.slider("fetch_k", 1, 50, int(os.getenv("MMR_FETCH_K", 20)))
    with col3:  per_src = st.slider("per-source", 1, 10, int(os.getenv("PER_SOURCE_MAX", 4)))
    with col4:  lambda_mult = st.slider("lambda", 0.0, 1.0, float(os.getenv("LAMBDA_MULT", 0.5)))

    # Apply if attributes exist
    if hasattr(BR, "MMR_K"): BR.MMR_K = int(k)
    if hasattr(BR, "MMR_FETCH_K"): BR.MMR_FETCH_K = int(fetch_k)
    if hasattr(BR, "PER_SOURCE_MAX"): BR.PER_SOURCE_MAX = int(per_src)
    if hasattr(BR, "LAMBDA_MULT"): BR.LAMBDA_MULT = float(lambda_mult)

    # ---- Question input + run ----
    q = st.text_area("Your question", height=80, placeholder="Ask across your corpus…")
    if st.button("Run QA", type="primary"):
        if not q.strip():
            st.error("Enter a question.")
        else:
            try:
                answer = BR.qa_cross_doc(q, domains=dom_sel or None, docs=doc_sel or None)
                st.markdown("**Answer:**")
                st.write(answer)
            except Exception as e:
                st.error(f"QA failed: {e}")
    
with tab_registry:
    st.subheader("Registry / Vectors")
    st.caption("View registry JSON and per-domain vector counts.")
    st.write("TODO: load & display registry, count vectors")

with tab_eval:
    st.subheader("Evaluate")
    st.caption("Single-question RAGAS metrics + CSV log.")
    st.write("TODO: question + reference inputs, metrics, CSV append")
