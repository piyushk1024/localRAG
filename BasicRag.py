from langchain_ollama import OllamaLLM, OllamaEmbeddings
# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import TextLoader
# from langchain_community.document_loaders import PyMuPDFLoader
import os
import pickle
import hashlib
from dotenv import load_dotenv

# BOOK_PATH = os.getenv("BOOK_PATH", "book.txt")
# DB_DIR = os.getenv("DB_DIR", "chroma_db")
# HASH_FILE = os.getenv("HASH_FILE", "doc_hash.pkl")
# Model = os.getenv("MODEL", "llama3.1:8b")
# CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
# CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

load_dotenv()

BOOK_PATH = os.getenv("BOOK_PATH")
DB_DIR = os.getenv("DB_DIR")
HASH_FILE = os.getenv("HASH_FILE")
Model = os.getenv("MODEL")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP"))


load_dotenv()

llm = OllamaLLM(model=Model)
embeddings = OllamaEmbeddings(model=Model)


# ---- STEP 2: Hash document content ----
def get_file_hash(file_path):
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()
    
current_hash = get_file_hash(BOOK_PATH)
hash_changed = True

print ("current Hash:",current_hash)
if os.path.exists(HASH_FILE):    
    with open(HASH_FILE, "rb") as f:
        saved_hash = pickle.load(f)
        hash_changed = saved_hash != current_hash    
    print ("Previous Hash:",saved_hash)

# ---- STEP 3: Create or Load Vector DB ----
if not os.path.exists(DB_DIR) or hash_changed:
    print("Building new vector DB...")

    loader = TextLoader(BOOK_PATH)# encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    split_docs = splitter.split_documents(docs)

    db = Chroma.from_documents(split_docs, embeddings, persist_directory=DB_DIR)

    with open(HASH_FILE, "wb") as f:
        pickle.dump(current_hash, f)
    print ("Done!")
else:
    print("Loading existing vector DB...")
    db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

# ---- STEP 4: Build RAG Chain ----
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

qa_chain = RetrievalQA.from_chain_type(llm=llm,
                                       retriever=retriever,
                                       chain_type="stuff",
                                       chain_type_kwargs={"prompt": prompt})

# --- Interactive Q&A Loop ---
print(" Ask me anything about the document. Type 'bye' to exit.\n")
while True:
    query = input("You: ").strip()
    if query.lower() == "bye":
        print("👋 Goodbye!")
        break
    if not query:
        continue
    response = qa_chain.invoke(query)['result']
    print("AI:", response, "\n")