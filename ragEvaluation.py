from dotenv import load_dotenv
import os
import hashlib
import pickle

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import answer_relevancy, faithfulness, context_recall
from ragas.run_config import RunConfig
from ragas import evaluate
from datasets import Dataset
import datetime
import pandas as pd

# ---- Load config ----
load_dotenv()
BOOK_PATH = os.getenv("BOOK_PATH")
DB_DIR = os.getenv("DB_DIR")
HASH_FILE = os.getenv("HASH_FILE")
MODEL = os.getenv("MODEL")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

# ---- LLM + Embeddings ----
llm = OllamaLLM(model=MODEL)
embeddings = OllamaEmbeddings(model=MODEL)

# ---- Hash check ----
def get_file_hash(file_path):
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

current_hash = get_file_hash(BOOK_PATH)
hash_changed = True
if os.path.exists(HASH_FILE):
    with open(HASH_FILE, "rb") as f:
        saved_hash = pickle.load(f)
        hash_changed = saved_hash != current_hash

# ---- Load or Build Chroma DB ----
if not os.path.exists(DB_DIR) or hash_changed:
    ext = os.path.splitext(BOOK_PATH)[1].lower()

    if ext == ".txt":
        loader = TextLoader(BOOK_PATH, encoding="utf-8")
    elif ext == ".pdf":
        loader = PyMuPDFLoader(BOOK_PATH)
    else:
        raise ValueError(f"❌ Unsupported file type: {ext}")    
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    split_docs = splitter.split_documents(docs)
    
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    split_docs = splitter.split_documents(docs)

    db = Chroma.from_documents(split_docs, embeddings, persist_directory=DB_DIR)
    with open(HASH_FILE, "wb") as f:
        pickle.dump(current_hash, f)
else:
    db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

# ---- Build RAG Chain ----
retriever = db.as_retriever(search_kwargs={"k": 4})
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant. Use only the provided context to answer the question.
If the answer cannot be found in the context, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True
)

# ---- Run single query for evaluation ----
query = "Summarize the document in one line"
result = qa_chain.invoke({"query": query})
contexts = [doc.page_content for doc in result["source_documents"]]
print (result)
# print (contexts)

# ---- Evaluation setup ----
wrapped_llm = LangchainLLMWrapper(llm)
wrapped_emb = LangchainEmbeddingsWrapper(embeddings)
metrics = [answer_relevancy, faithfulness, context_recall]
for m in metrics:
    m.llm = wrapped_llm
    m.embeddings = wrapped_emb
    m.init(RunConfig())

# ---- Dataset for RAGAS (manually specify reference answer here) ----
datasetList = [{
    "question": "Summarize the document in one line",
    "answer": result["result"],
    "contexts": contexts,
    "reference": "The McLaren F1 is a legendary British supercar known for its central driving position, cutting-edge engineering, and record-breaking speed."
}]
dataset = Dataset.from_list(datasetList)

# ---- Evaluate ----
scores = evaluate(dataset, metrics=metrics)
print(scores)

#log to csv
timestamp = datetime.datetime.now().isoformat()
csv_file = "evaluation_scores.csv"

df = pd.DataFrame([{
    "timestamp": timestamp,
    "question": query,
    "answer": result["result"],
    "reference": datasetList[0]["reference"],
    "faithfulness": scores["faithfulness"][0],
    "answer_relevancy": scores["answer_relevancy"][0],
    "context_recall": scores["context_recall"][0],
}])

df.to_csv(csv_file, mode="a", header=not os.path.exists(csv_file), index=False)
