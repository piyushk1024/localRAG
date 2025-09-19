from langchain_ollama import OllamaLLM, OllamaEmbeddings
# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import TextLoader,PyMuPDFLoader
# from langchain_community.document_loaders import PyMuPDFLoader
import os
import pickle
import hashlib
import json
from collections import defaultdict
import glob
from dotenv import load_dotenv


load_dotenv()

DATA_ROOT     = os.getenv("DATA_ROOT")       # expects subfolders as domains: ./data/space, ./data/motorsport
DB_ROOT       = os.getenv("DB_ROOT")           # each domain persists to ./db/<domain>
REGISTRY_FILE = os.getenv("REGISTRY_FILE")

LLM_MODEL     = os.getenv("LLM_MODEL")
EMBED_MODEL   = os.getenv("EMBED_MODEL")

CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP"))

# Retrieval knobs
MMR_K          = int(os.getenv("MMR_K"))
MMR_FETCH_K    = int(os.getenv("MMR_FETCH_K"))
PER_SOURCE_MAX = int(os.getenv("PER_SOURCE_MAX"))

# Dynamically pick retriever parameters based on doc/chunk counts and token budget.
def dynamic_search_kwargs(matched_docs, matched_chunks, avg_tokens, ctx_window=8192,
                          system_tokens=300, query_tokens=50):

    

    # token budget for context
    # for 8k window T = 8192 - 300 - 50 - 819   # (10% of 8192 ≈ 819)
    # T // avg_tokens = 7023 // 200 = 35

    T = ctx_window - system_tokens - query_tokens - int(0.1 * ctx_window)
    k_budget = max(3, min(35, T // max(avg_tokens, 1)))

    if matched_docs == 1:
        lambda_mult, fetch_k, k = 0.2, min(40, matched_chunks), min(k_budget, 20)
        per_doc_cap, page_window = None, 2
    elif matched_docs <= 5:
        lambda_mult, fetch_k, k = 0.3, min(60, matched_chunks), min(k_budget, 10)
        per_doc_cap, page_window = 4, None
    else:
        lambda_mult, fetch_k, k = 0.45, min(120, matched_chunks), min(k_budget, 12)
        per_doc_cap, page_window = 3, None

    return {
        "k": k,
        "fetch_k": fetch_k,
        "lambda_mult": lambda_mult,
        "per_doc_cap": per_doc_cap,
        "page_window": page_window
    }


llm = OllamaLLM(model=LLM_MODEL)
                # options={"gpu_layers": 999,
                                            #    "num_ctx": 12288,})
                                            #    "num_batch": 256,
                                            #    "temperature": 0.1}))
embeddings = OllamaEmbeddings(model=EMBED_MODEL)



# ---- STEP 2: Hash document content ----
def file_md5(file_path: str) -> str:
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def stable_doc_key(path: str) -> str:
    # Stable across versions; based on relative path from DATA_ROOT
    rel = os.path.relpath(path, DATA_ROOT).replace("\\", "/")
    return hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]

def load_registry() -> dict:
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_registry(reg: dict) -> None:
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2, ensure_ascii=False)

def domain_dirs() -> list:
    if not os.path.isdir(DATA_ROOT):
        return []
    return sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])

allDomains = domain_dirs()

def build_vectorstore_for_domain(domain: str) -> Chroma:
    persist_dir = os.path.join(DB_ROOT, domain)
    os.makedirs(persist_dir, exist_ok=True)
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings) 

# GUI Helper functions:

def get_registry() -> dict:
    return load_registry()

def registry_rows() -> list[dict]:
    reg = load_registry()
    rows = []
    for domain, entries in (reg or {}).items():
        for doc_key, meta in (entries or {}).items():
            rows.append({
                "domain": domain,
                "doc_key": doc_key,
                "source": meta.get("source"),
                "path": meta.get("path"),
                "version": meta.get("version"),
            })
    return rows

# def vector_count_domain(domain: str) -> int | None:
#     vs = build_vectorstore_for_domain(domain)
#     return count_vectors(vs)

# def doc_chunk_count(domain: str, doc_key: str) -> int:
#     vs = build_vectorstore_for_domain(domain)
#     coll = vs._collection
#     try:
#         res = coll.get(where={"doc_key": doc_key}, include=[])
#         return len(res.get("ids", []))
#     except Exception:
#         md = coll.get(include=["metadatas"]).get("metadatas", [])
#         return sum(1 for m in md if m.get("doc_key") == doc_key)

def purge_vectors(domain: str, doc_key: str) -> dict:
    vs = build_vectorstore_for_domain(domain)
    try:
        vs.delete(where={"doc_key": doc_key})
        return {"ok": True, "msg": "Vectors purged"}
    except Exception as e:
        return {"ok": False, "msg": f"Purge failed: {e}"}

def remove_registry_entry(domain: str, doc_key: str) -> dict:
    reg = load_registry()
    if domain not in reg or doc_key not in reg[domain]:
        return {"ok": False, "msg": "Entry not found"}
    del reg[domain][doc_key]
    if not reg[domain]:
        del reg[domain]
    save_registry(reg)
    return {"ok": True, "msg": "Registry entry removed"}


# ---- STEP 3: Create or Load Vector DB ----
def load_and_split(path: str, domain: str, doc_key: str, version: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        loader = TextLoader(path, encoding="utf-8")
    elif ext == ".pdf":
        loader = PyMuPDFLoader(path)
    else:
        return []
    

    docs = loader.load()
    for d in docs:
        d.metadata.setdefault("source", os.path.basename(path))
        d.metadata.setdefault("domain", domain)
        d.metadata["doc_key"] = doc_key
        d.metadata["version"] = version
        # page may already exist from PyMuPDF; if not, leave unset
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    
    return splitter.split_documents(docs)

def upsert_document(vs: Chroma, domain: str, path: str, reg: dict):
    os.makedirs(os.path.join(DB_ROOT, domain), exist_ok=True)
    doc_key = stable_doc_key(path)
    version = file_md5(path)

    prev = reg.get(domain, {}).get(doc_key)
    if prev and prev.get("version") == version:
        return False  # no change

    # delete old vectors for this doc_key
    try:
        vs.delete(where={"doc_key": doc_key})
    except Exception:
        # older Chroma may not support where delete; fall back to ignoring errors
        pass

    # add fresh
    chunks = load_and_split(path, domain, doc_key, version)
    if not chunks:
        return False

    # create deterministic IDs for chunks to enable future id-based deletes (optional)
    ids = [f"{doc_key}:{i}" for i in range(len(chunks))]
    vs.add_documents(chunks, ids=ids)
    
    print(f"[diag] domain={domain}, added={len(chunks)}, total={count_vectors(vs)}")

    # update registry
    reg.setdefault(domain, {})[doc_key] = {
        "path": path,
        "version": version,
        "source": os.path.basename(path)
    }
    return True

def count_vectors(vs):
    try:
        return vs._collection.count()  # direct access to chromadb collection
    except Exception:
        return None

# After upsert_document:

def ingest_all():
    reg = load_registry()
    changed = []
    files = []
    for domain in allDomains:
        vs = build_vectorstore_for_domain(domain)
        currentDomainFiles = []
        # accepted file types
        
        for pattern in ("*.txt", "*.pdf"):
            currentDomainFiles.extend(glob.glob(os.path.join(DATA_ROOT, domain, pattern)))
        for p in sorted(currentDomainFiles):            
            if upsert_document(vs, domain, p, reg):
                changed.append((domain, os.path.basename(p)))
        files += currentDomainFiles
    save_registry(reg)
    return changed




# ---- STEP 4: Build RAG Chain ----
# --- Retrieval / Synthesis ---
# handler function for docnames

def resolve_doc_filter(doc_filter, domain=None):
    if not doc_filter:
        return None

    reg = load_registry()  # {domain: {doc_key: {path, source, ...}}}
    domains = [domain] if domain else list(reg.keys())

    want = set(doc_filter)                      
    want_base = {os.path.basename(p) for p in want}

    resolved = []
    for d in domains:
        for meta in (reg.get(d, {}) or {}).values():
            path_ = meta.get("path")           # e.g. "Documents\\Cars\\MclarenF1.txt"
            src_  = meta.get("source")         # e.g. "MclarenF1.txt"
            if not path_:
                continue
            # match if user gave exact path, or filename equals source/basename(path)
            if path_ in want or (src_ and src_ in want) or os.path.basename(path_) in want_base:
                resolved.append(path_)
    # de-dup, preserve order
    resolved = list(dict.fromkeys(resolved))
    return resolved or None

def make_domain_retriever(domain: str, doc_filter: list | None = None):
    vs = build_vectorstore_for_domain(domain)

        # --- compute context about this domain ---
    coll = vs._collection  # Chroma collection
    matched_chunks = coll.count()
    matched_docs = len(set([md["doc_key"] for md in coll.get(include=["metadatas"])["metadatas"] if "doc_key" in md]))
    avg_tokens = 200  # crude estimate; replace with tiktoken count if available

    # --- dynamic parameters ---
    dyn = dynamic_search_kwargs(matched_docs, matched_chunks, avg_tokens)

    search_kwargs = {
        "k": dyn["k"],
        "fetch_k": dyn["fetch_k"],
        "lambda_mult": dyn["lambda_mult"]
    }   

    # search_kwargs = {"k": MMR_K, "fetch_k": MMR_FETCH_K, "lambda_mult": 0.5}
    if doc_filter:
        resolved = resolve_doc_filter(doc_filter, domain)   
        # print (resolved)  
        search_kwargs["filter"] = {"source": {"$in": resolved}}

    
    return vs.as_retriever(search_type="mmr", search_kwargs=search_kwargs),dyn["per_doc_cap"]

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

def qa_cross_doc(question: str, domains: list[str] | None = None, docs: list[str] | None = None) -> str:
    # domains default → all
    domains = domains or allDomains
    # gather hits from each selected domain    
    hits = []
    for d in domains:
        r,per_doc_cap = make_domain_retriever(d, doc_filter=docs)
        try:
            hits.extend(r.invoke(question))
        except Exception:
            # empty or non-existent domain index
            continue
    
    if not hits:
        return "No relevant passages found."

    # group by source (filename) to preserve boundaries; cap per-source
    by_src = defaultdict(list)
    for h in hits:
        # print (h.metadata)
        by_src[h.metadata.get("source", "unknown")].append(h)

    # build per-source map answers
    per_src_answers = []
    for src, items in by_src.items():
        # keep top-N passages per source - shifting to make_domain_retriever
        if per_doc_cap:
            items = items[:per_doc_cap]
        block = "\n---\n".join([it.page_content for it in items])
        map_prompt = MAP_PROMPT.format(source=src, chunks=block, question=question)
        ans = llm.invoke(map_prompt)
        per_src_answers.append(f"[{src}] {ans.strip()}")

    combined = "\n".join(per_src_answers)
    reduce_prompt = REDUCE_PROMPT.format(answers=combined, question=question)
    final = llm.invoke(reduce_prompt)
    return final.strip()

def getAllNames() -> list[list[str],list[str]]: #returns list of all domains and files
    reg = load_registry()
    # print (reg)
    domainlist = sorted(reg.keys())
    filelist = []
    for domain in domainlist:
        for value in reg[domain]:
            filelist.append(reg[domain][value]['source'])
    return [", ".join(domainlist),", ".join(filelist)]


# print (domaintext,filetext)
# [domains_text,filtext] = getAllNames()
# --- CLI ---
if __name__ == "__main__":
    print("Ingesting (delta) …")
    changed = ingest_all()
    if changed:
        for d, s in changed:
            print(f"Updated: {d} → {s}")
    else:
        print("No changes.")
    
    
    
    [domaintext,filetext] = getAllNames()

    print(f"\nAvailable domains: {allDomains}")
    print("Tips:")
    print("- Type your question directly to search ALL domains (subfolders of DATA_ROOT).")
    print(f"- Scope to domains:  @domains: {domaintext}  <your question>")
    print(f"- Scope to docs:     @docs:    {filetext}  <your question>")
    print("Type 'bye' to exit.\n")

    while True:
        q = input("You: ").strip()
        if not q:
            continue
        if q.lower() == "bye":
            print("Goodbye.")
            break

        # parse optional scoping
        sel_domains, sel_docs = None, None
        if q.startswith("@"):
            # very simple parser
            parts = q.split("  ", 1)  # two spaces separate scope and question
            scope = parts[0]
            q = parts[1] if len(parts) > 1 else ""
            for seg in scope.split():
                if seg.startswith("@domains:"):
                    sel_domains = [s.strip() for s in seg.split(":",1)[1].split(",") if s.strip()]
                if seg.startswith("@docs:"):
                    sel_docs = [s.strip() for s in seg.split(":",1)[1].split(",") if s.strip()]
        
        ans = qa_cross_doc(q, domains=sel_domains, docs=sel_docs)        
        print("AI:", ans, "\n")
# @docs:Apollo_13.pdf summarise the doc(s)
# @domains:Space summarise the doc(s)
# summarise the doc(s)