"""Retrieval + generation with conversation history."""
import os
import re

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.vectorstores import InMemoryVectorStore

from .embeddings import get_embeddings

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below. If the answer is not in the "
     "context, say \"I don't know based on the uploaded documents.\" Cite sources as [source].\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the follow-up question as a standalone question using the chat history. "
               "Return only the rewritten question."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

STOPWORDS = {"the", "and", "for", "are", "can", "what", "how", "does", "with", "from", "this", "that",
             "you", "your", "they", "their", "its", "who", "when", "where", "which", "about", "into", "per"}

FOLLOW_UP = re.compile(r"\b(it|its|they|them|that|this|those|these|he|she|more)\b", re.I)


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata.get('source', 'doc')}] {d.page_content}" for d in docs)


class RAGChatbot:
    def __init__(self, k: int = 4):
        self.k = k
        self.store = InMemoryVectorStore(get_embeddings())
        self.history: list = []
        self.llm = None
        if os.getenv("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI
            self.llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)

    # ---- indexing -------------------------------------------------------
    def add_documents(self, chunks: list[Document]) -> int:
        self.store.add_documents(chunks)
        return len(chunks)

    # ---- retrieval ------------------------------------------------------
    def standalone_question(self, question: str) -> str:
        """Make follow-ups like 'what about its cost?' searchable on their own."""
        if not self.history or not FOLLOW_UP.search(question):
            return question
        if self.llm:
            return (CONDENSE_PROMPT | self.llm | StrOutputParser()).invoke(
                {"history": self.history, "question": question})
        last_q = next(m.content for m in reversed(self.history) if isinstance(m, HumanMessage))
        return f"{last_q} {question}"

    def retrieve(self, question: str) -> list[Document]:
        return self.store.similarity_search(question, k=self.k)

    # ---- generation -----------------------------------------------------
    def ask(self, question: str) -> dict:
        query = self.standalone_question(question)
        docs = self.retrieve(query)
        if self.llm:
            answer = (ANSWER_PROMPT | self.llm | StrOutputParser()).invoke(
                {"context": format_docs(docs), "history": self.history, "question": question})
        else:
            answer = self._extractive_answer(question, query, docs)
        self.history += [HumanMessage(question), AIMessage(answer)]
        return {"answer": answer, "standalone_question": query,
                "sources": sorted({d.metadata.get("source", "doc") for d in docs})}

    @staticmethod
    def _terms(text: str) -> set[str]:
        # crude stemming (first 4 letters) so "carry" matches "carried"
        return {w[:4] for w in re.findall(r"[a-z0-9$]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}

    def _extractive_answer(self, question: str, query: str, docs: list[Document]) -> str:
        """Offline fallback: return the retrieved sentence that best matches the question.
        Words from the user's latest message count double, history words count once."""
        latest, context = self._terms(question), self._terms(query)
        best, score = None, 0
        for d in docs:
            for s in re.split(r"(?<=[.!?])\s+|\n+", d.page_content):
                if not s.strip() or s.lstrip().startswith("#"):
                    continue
                terms = self._terms(s)
                overlap = 2 * len(latest & terms) + len(context & terms)
                if overlap > score:
                    best, score = f"{s.strip()} [{d.metadata.get('source', 'doc')}]", overlap
        return best if score >= 3 else "I don't know based on the uploaded documents."

    def reset(self) -> None:
        self.history = []
