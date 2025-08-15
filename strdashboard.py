import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="RAG Evaluation Dashboard", layout="wide")
st.title("📊 RAG Evaluation Dashboard")

csv_file = "evaluation_log.csv"

if not os.path.exists(csv_file):
    st.warning("No evaluation_log.csv file found. Run evaluator first.")
    st.stop()

df = pd.read_csv(csv_file)

# Show key metrics
st.subheader("📈 Summary Metrics")
col1, col2, col3 = st.columns(3)
col1.metric("Total Queries", len(df))
col2.metric("Avg Faithfulness", round(df["faithfulness_score"].mean(), 2))
col3.metric("Avg Relevance", round(df["answer_relevancy_score"].mean(), 2))

# Time-series chart
st.subheader("📊 Score Trends Over Time")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")
st.line_chart(df.set_index("timestamp")[["faithfulness_score", "answer_relevancy_score"]])

# Table
st.subheader("📋 Logged Responses")
st.dataframe(df.sort_values("timestamp", ascending=False), use_container_width=True)
