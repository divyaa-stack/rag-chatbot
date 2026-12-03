"""Streamlit UI. Run: streamlit run app.py"""
import streamlit as st

from rag.chain import RAGChatbot
from rag.ingest import load_bytes, split_documents

st.set_page_config(page_title="RAG Chatbot", page_icon="📄")
st.title("📄 Chat with your documents")

if "bot" not in st.session_state:
    st.session_state.bot = RAGChatbot()
    st.session_state.messages = []
bot: RAGChatbot = st.session_state.bot

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload .pdf, .txt or .md", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Index documents", disabled=not files):
        docs = [d for f in files for d in load_bytes(f.name, f.getvalue())]
        n = bot.add_documents(split_documents(docs))
        st.success(f"Indexed {n} chunks from {len(files)} file(s)")
    if st.button("Clear chat"):
        bot.reset()
        st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    result = bot.ask(question)
    reply = result["answer"] + (f"\n\n*Sources: {', '.join(result['sources'])}*" if result["sources"] else "")
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
