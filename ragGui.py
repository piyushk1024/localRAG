# app.py — minimal Streamlit skeleton for your local RAG
import os, sys
from dotenv import load_dotenv
import streamlit as st
import BasicRag as BR
import ragEvaluation as evaluator
import pandas as pd
import datetime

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

    st.markdown("**Retrieval (MMR) knobs (Dynamic adjusted now)**")
    col1, col2, col3, col4 = st.columns(4)
    with col1:  k = st.slider("k", 1, 20, int(os.getenv("MMR_K", 8)),disabled=True)
    with col2:  fetch_k = st.slider("fetch_k", 1, 50, int(os.getenv("MMR_FETCH_K", 20)),disabled=True)
    with col3:  per_src = st.slider("per-source", 1, 10, int(os.getenv("PER_SOURCE_MAX", 4)),disabled=True)
    with col4:  lambda_mult = st.slider("lambda", 0.0, 1.0, float(os.getenv("LAMBDA_MULT", 0.5)),disabled=True)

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

    reg = BR.get_registry()
    if not reg:
        st.info("Registry empty. Ingest documents first.")
    else:
        all_domains = sorted(list(reg.keys()))
        dom_sel = st.multiselect(
            "Domains (optional)", 
            options=all_domains, 
            default=all_domains,
            key="registry_domains"
        )

        rows = []
        for currDomain in dom_sel:
            for doc_key, meta in reg[currDomain].items():
                rows.append({
                    "domain": currDomain,   # add domain here
                    "doc_key": doc_key,
                    "source": meta.get("source"),
                    "version": meta.get("version"),
                    "path": meta.get("path"),
                })

        df = pd.DataFrame(rows, columns=["domain", "source", "doc_key", "version", "path"])
        st.dataframe(df, use_container_width=True, height=360)

        if rows:
            st.markdown("### Registry Actions")
            # Select a single domain + doc key for destructive actions
            sel_domain = st.selectbox("Select domain", dom_sel, key="reg_action_domain")
            doc_keys = [r["doc_key"] for r in rows if r["domain"] == sel_domain]  # compare against sel_domain, not dom_sel
            sel_doc_key = st.selectbox("Select doc_key", doc_keys, key="reg_action_doc_key")

            c1, c2 = st.columns(2)
            with c1:
                confirm_purge = st.checkbox("Confirm purge vectors", key="confirm_purge")
                if st.button("Purge vectors", type="primary", use_container_width=True, disabled=not confirm_purge, key="btn_purge"):
                    res = BR.purge_vectors(sel_domain, sel_doc_key)
                    (st.success if res.get("ok") else st.error)(res.get("msg"))

            with c2:
                confirm_remove = st.checkbox("Confirm remove entry", key="confirm_remove")
                if st.button("Remove registry entry", use_container_width=True, disabled=not confirm_remove, key="btn_remove"):
                    res = BR.remove_registry_entry(sel_domain, sel_doc_key)
                    (st.success if res.get("ok") else st.error)(res.get("msg"))



with tab_eval:    
    st.subheader("RAG Evaluation (RAGAS)")
    st.caption("Run a one-off evaluation on your vector store and view metrics.")

    # Inputs
    q = st.text_area("Question", value=os.getenv("EVAL_QUERY", ""), height=100)
    ref = st.text_area("Reference Answer (optional)", value=os.getenv("EVAL_REFERENCE", ""), height=80)

    # Domain & doc selection (same style as Registry/Ask)
    reg = BR.get_registry()
    all_domains = sorted(reg.keys())
    dom_sel = st.multiselect("Domains", options=all_domains, default=all_domains, key="eval_domains")

    # Optional doc filter
    docs_available = []
    for d in dom_sel:
        docs_available.extend([meta["source"] for meta in reg[d].values()])
    doc_sel = st.multiselect("Docs (optional)(Non functional, WIP)", options=docs_available, key="eval_docs",disabled=True)

    if st.button("Run Evaluation", type="primary"):
        with st.spinner("Running QA + RAGAS evaluation..."):
            answer, contexts, scores = evaluator.run_evaluation(
                question=q, reference=ref, domains=dom_sel, docs=doc_sel or None
            )
        st.markdown("### Final Answer")
        st.write(answer)

        st.markdown("### Contexts Used")
        for c in contexts:
            st.markdown(f"- {c[:200]}...")

        st.markdown("### Metrics")
        st.write({
            "faithfulness": scores["faithfulness"][0],
            "answer_relevancy": scores["answer_relevancy"][0],
            "context_recall": scores["context_recall"][0]
        })

        if st.checkbox("Append to CSV log", value=True):
            pd.DataFrame([{
                "timestamp": datetime.datetime.now().isoformat(),
                "question": q,
                "answer": answer,
                "reference": ref,
                "faithfulness": scores["faithfulness"][0],
                "answer_relevancy": scores["answer_relevancy"][0],
                "context_recall": scores["context_recall"][0],
            }]).to_csv(os.getenv("CSV_LOG","evaluation_scores.csv"),
                      mode="a", header=not os.path.exists(os.getenv("CSV_LOG","evaluation_scores.csv")), index=False)
            st.success("Metrics appended to log.")

