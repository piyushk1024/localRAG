# ragEvaluator.py — evaluation-only (assumes vector DBs already exist)

from dotenv import load_dotenv
import os, json
from collections import defaultdict
import datetime
import pandas as pd

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.prompts import PromptTemplate

# RAGAS
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import answer_relevancy, faithfulness, context_recall
from ragas.run_config import RunConfig
from ragas import evaluate
from datasets import Dataset

# ------------------ Config ------------------
load_dotenv()

DATA_ROOT     = os.getenv("DATA_ROOT")            # same layout as BasicRag: data/<domain>/*
DB_ROOT       = os.getenv("DB_ROOT")              # db/<domain> persisted by prior ingestion
LLM_MODEL     = os.getenv("LLM_MODEL")
EMBED_MODEL   = os.getenv("EMBED_MODEL")

# Retrieval knobs (MMR) — same semantics as BasicRag
MMR_K          = int(os.getenv("MMR_K", 8))
MMR_FETCH_K    = int(os.getenv("MMR_FETCH_K", 20))
PER_SOURCE_MAX = int(os.getenv("PER_SOURCE_MAX", 4))
LAMBDA_MULT    = float(os.getenv("LAMBDA_MULT", 0.5))

# Evaluation inputs
EVAL_QUERY     = os.getenv("EVAL_QUERY", "What caused the Apollo 13 mission to be aborted, and how did the crew survive the return to Earth?")
EVAL_REFERENCE = os.getenv("EVAL_REFERENCE", "The Apollo 13 mission was aborted due to an oxygen tank explosion in the Service Module.The crew survived by using the Lunar Module as a lifeboat and relying on mission control’s improvised procedures to return safely to Earth.")
CSV_LOG        = os.getenv("CSV_LOG", "evaluation_scores.csv")

# ------------------ Models ------------------
llm = OllamaLLM(model=LLM_MODEL, options={"num_ctx": 12288})
embeddings = OllamaEmbeddings(model=EMBED_MODEL)

# ------------------ Domain / Vectorstore (no ingestion here) ------------------
def domain_dirs() -> list:
    if not os.path.isdir(DATA_ROOT):
        return []
    return sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])

def build_vectorstore_for_domain(domain: str) -> Chroma:
    persist_dir = os.path.join(DB_ROOT, domain)
    # assumes persistence already exists
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)

# ------------------ Retrieval ------------------
def make_domain_retriever(domain: str, doc_filter: list | None = None):
    vs = build_vectorstore_for_domain(domain)
    search_kwargs = {"k": MMR_K, "fetch_k": MMR_FETCH_K, "lambda_mult": LAMBDA_MULT}
    if doc_filter:
        search_kwargs["filter"] = {"source": {"$in": doc_filter}}
    return vs.as_retriever(search_type="mmr", search_kwargs=search_kwargs)

# ------------------ Prompts (map → reduce) ------------------
MAP_PROMPT = PromptTemplate(
    input_variables=["source", "chunks", "question"],
    template=(
        "You are grounded to the given source. Using ONLY these excerpts from [{source}], "
        "answer the question. If not answerable from these excerpts, reply exactly: 'Unknown for this source.'\n\n"
        "EXCERPTS:\n{chunks}\n\nQUESTION: {question}\nCONCISE ANSWER:"
    )
)

REDUCE_PROMPT = PromptTemplate(
    input_variables=["answers", "question"],
    template=(
        "Combine the per-document answers below. Keep facts tied to their sources. "
        "If sources conflict, say so explicitly. Return a concise final answer with inline [source] tags.\n\n"
        "{answers}\n\nQUESTION: {question}\nFINAL:"
    )
)

# ------------------ QA (returns answer + MAP contexts) ------------------
def qa_cross_doc(question: str, domains: list[str] | None = None, docs: list[str] | None = None):
    domains = domains or domain_dirs()
    hits = []
    for d in domains:
        r = make_domain_retriever(d, doc_filter=docs)
        try:
            hits.extend(r.invoke(question))
        except Exception:
            continue

    if not hits:
        return "No relevant passages found.", []

    by_src = defaultdict(list)
    for h in hits:
        by_src[h.metadata.get("source", "unknown")].append(h)

    per_src_answers = []
    used_contexts = []

    for src, items in by_src.items():
        items = items[:PER_SOURCE_MAX]
        block = "\n---\n".join([it.page_content for it in items])
        used_contexts.extend([it.page_content for it in items])

        map_prompt = MAP_PROMPT.format(source=src, chunks=block, question=question)
        ans = llm.invoke(map_prompt)
        per_src_answers.append(f"[{src}] {ans.strip()}")

    combined = "\n".join(per_src_answers)
    reduce_prompt = REDUCE_PROMPT.format(answers=combined, question=question)
    final = llm.invoke(reduce_prompt)
    return final.strip(), used_contexts

# ------------------ Evaluate once with RAGAS ------------------
def main():
    answer, contexts = qa_cross_doc(EVAL_QUERY)

    # RAGAS setup
    wrapped_llm = LangchainLLMWrapper(llm)
    wrapped_emb = LangchainEmbeddingsWrapper(embeddings)
    metrics = [answer_relevancy, faithfulness, context_recall]
    for m in metrics:
        m.llm = wrapped_llm
        m.embeddings = wrapped_emb
        m.init(RunConfig())

    dataset = Dataset.from_list([{
        "question": EVAL_QUERY,
        "answer": answer,
        "contexts": contexts,
        "reference": EVAL_REFERENCE
    }])

    scores = evaluate(dataset, metrics=metrics)
    print("\n--- ANSWER ---\n", answer)
    print("\n--- RAGAS ---\n", scores)

    # CSV log
    row = {
        "timestamp": datetime.datetime.now().isoformat(),
        "question": EVAL_QUERY,
        "answer": answer,
        "reference": EVAL_REFERENCE,
        "faithfulness": scores["faithfulness"][0],
        "answer_relevancy": scores["answer_relevancy"][0],
        "context_recall": scores["context_recall"][0],
    }
    pd.DataFrame([row]).to_csv(CSV_LOG, mode="a", header=not os.path.exists(CSV_LOG), index=False)
    print(f"\nAppended metrics → {CSV_LOG}")

# helper function for UI
def run_evaluation(question: str, reference: str = None, domains=None, docs=None):
    answer, contexts = qa_cross_doc(question, domains=domains, docs=docs)

    wrapped_llm = LangchainLLMWrapper(llm)
    wrapped_emb = LangchainEmbeddingsWrapper(embeddings)
    metrics = [answer_relevancy, faithfulness, context_recall]
    for m in metrics:
        m.llm = wrapped_llm
        m.embeddings = wrapped_emb
        m.init(RunConfig())

    dataset = Dataset.from_list([{
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "reference": reference or ""
    }])

    scores = evaluate(dataset, metrics=metrics)
    return answer, contexts, scores

if __name__ == "__main__":
    main()
