from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.document_loaders  import TextLoader

# 1. Create Ollama LLM
# llm = Ollama(model="llama3")
Model = "llama3.1:8b"#"gemma3:12b-it-qat"
llm = OllamaLLM(model=Model)

# 2. Load sample documents
# documents = [
#     {"text": "LangChain is a framework for developing applications powered by large language models."},
#     {"text": "Ollama is a tool that runs LLMs locally on your computer."},
#     {"text": "Retrieval-Augmented Generation (RAG) combines LLMs with a retriever to provide context-aware answers."}
# ]

loader = TextLoader("flatlands.txt", encoding="utf-8")
docs = loader.load()

# 3. Split text into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

for d in documents:
    docs.extend(splitter.create_documents([d["text"]]))

# 4. Create vector database
embeddings = OllamaEmbeddings(model=Model)
db = Chroma.from_documents(docs, embeddings)

# 5. Create retrieval-based QA chain
retriever = db.as_retriever(search_kwargs={"k": 2})
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

# 6. Ask a question
query = "What is RAG?"
result = qa_chain.run(query)
print("Q:", query)
print("A:", result)
