# Generative AI RAG Chatbot

Upload documents and chat with them. Answers come **from your documents, not the model's general knowledge**, with source citations and follow-up question support. Built with **LangChain** and **Streamlit**.

## How it works

```
upload ──► load + clean ──► RecursiveCharacterTextSplitter ──► embeddings ──► vector store
                                                                                  │
question ──► condense follow-up with chat history ──► similarity search (top-k) ──┘
                                                          │
                       grounded prompt (context only, cite [source]) ──► LLM ──► answer
```

| Step | Implementation |
|---|---|
| Document processing | `.pdf` (pypdf), `.txt`, `.md` loaders, text cleaning, chunking with overlap and source/page metadata |
| Embeddings | `OpenAIEmbeddings` (text-embedding-3-small) when a key is set, otherwise local hashing embeddings so it runs offline |
| Vector store | LangChain `InMemoryVectorStore` with cosine similarity search (swap in FAISS/Chroma/Pinecone for persistence) |
| Retrieval | Top-k semantic search |
| Follow-ups | History-aware rewrite: "Can they carry it over?" becomes a standalone question before retrieval |
| Grounding | Prompt restricts the answer to retrieved context, requires `[source]` citations, and says "I don't know" otherwise |
| UI | Streamlit chat with file upload, indexing, and clear-chat |

## Run

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...     # optional: without it, answers are extractive from the retrieved text
streamlit run app.py
pytest -q                     # 5 tests
```

Try it with the files in `sample_docs/`:

```
Q: How do I export my notes?
A: Users can export all notes as Markdown or PDF from Settings, then Export. [product_faq.md]
Q: Does it expire?
A: Exports are emailed as a download link that expires after 7 days. [product_faq.md]
```

## Layout

```
rag/ingest.py      loaders, cleaning, splitting
rag/embeddings.py  OpenAI or local embeddings
rag/chain.py       vector store, history-aware retrieval, grounded generation
app.py             Streamlit UI
sample_docs/       demo documents
tests/             pytest suite
```
