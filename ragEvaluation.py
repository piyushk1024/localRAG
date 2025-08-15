# 1. Import everything you need
from langchain_ollama import OllamaLLM, OllamaEmbeddings
# from langchain.vectorstores import Chroma
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from datasets import Dataset

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import answer_relevancy, faithfulness, context_recall
from ragas.run_config import RunConfig
from ragas import evaluate

import datetime
import pandas as pd
import os

timestamp = datetime.datetime.now().isoformat()
csv_file = "evaluation_log.csv"

# 2. Setup LLM + Embeddings
Model = "llama3.1:8b"#"gemma3:12b-it-qat"
llm = OllamaLLM(model=Model)
embeddings = OllamaEmbeddings(model=Model)

# 3. Prepare some documents
texts = [
    "LangChain is for building LLM apps.",
    "Ollama lets you run models locally.",
    "RAG combines retrieval with generation."
]

# SPLIT & STORE DOCS 
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
docs = []
for d in texts:
    docs.extend(splitter.create_documents([d]))

# CREATE VECTOR STORE 
embeddings = OllamaEmbeddings(model=Model)
db = Chroma.from_documents(docs, embeddings)

# CREATE RETRIEVER + QA CHAIN 
retriever = db.as_retriever(search_kwargs={"k": 2})
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    return_source_documents=True
)

# ASK A QUESTION 
# Get both the answer AND the retrieved docs
# query = "What is RAG?"

result = qa_chain.invoke({"query":"What is RAG?"})
# print("Q:", query)
# print("A:", result)
print (result)

# 4. Wrap LLM + embeddings for Ragas
wrapped_llm = LangchainLLMWrapper(llm)
wrapped_emb = LangchainEmbeddingsWrapper(embeddings)

metrics = [answer_relevancy, faithfulness, context_recall]
for m in metrics:
    m.llm = wrapped_llm
    m.embeddings = wrapped_emb
    m.init(RunConfig())

# 5. Build dataset for evaluation
contexts = [doc.page_content for doc in result["source_documents"]]
print (contexts)

datasetList = [
    {
        "question": result["query"],       
        "answer": result["result"],        
        "contexts": contexts,
        "reference": "RAG is Retrieval-Augmented Generation."  # ground truth
    }
]
dataset = Dataset.from_list(datasetList)

# 6. Evaluate
scores = evaluate(dataset, metrics=metrics)
print(scores)


df = pd.DataFrame([{
    "timestamp": timestamp,
    "question": datasetList[0]["question"],
    "answer": datasetList[0]["answer"],
    "reference": datasetList[0]["reference"],
    "faithfulness_score": scores["faithfulness"][0],
    "answer_relevancy_score": scores["answer_relevancy"][0],
    "context_recall": scores["context_recall"][0]
}])

# Append to CSV, write header only if file is new
df.to_csv(csv_file, mode="a", header=not os.path.exists(csv_file), index=False)
print(f"Logged to {csv_file}")