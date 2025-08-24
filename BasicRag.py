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

llm = OllamaLLM(model=LLM_MODEL, options={"gpu_layers": 999,
                                               "num_ctx": 12288,})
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

def make_domain_retriever(domain: str, doc_filter: list | None = None):
    vs = build_vectorstore_for_domain(domain)
    # Optional: filter to specific docs by doc_key or source
    # where = {}
    # if doc_filter:
    #     where = {"source": {"$in": doc_filter}}
    # return vs.as_retriever(
    #     search_type="mmr",
    #     search_kwargs={"k": MMR_K, "fetch_k": MMR_FETCH_K, "lambda_mult": 0.5, "filter": where}
    # )
    search_kwargs = {"k": MMR_K, "fetch_k": MMR_FETCH_K, "lambda_mult": 0.5}
    if doc_filter:
        search_kwargs["filter"] = {"source": {"$in": doc_filter}}
    return vs.as_retriever(search_type="mmr", search_kwargs=search_kwargs)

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
        r = make_domain_retriever(d, doc_filter=docs)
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
        by_src[h.metadata.get("source", "unknown")].append(h)

    # build per-source map answers
    per_src_answers = []
    for src, items in by_src.items():
        # keep top-N passages per source
        items = items[:PER_SOURCE_MAX]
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
    print (reg)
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

# for k in reg.keys():
#     for kk in reg[k]:
#         print (kk,reg[k][kk]['source'])