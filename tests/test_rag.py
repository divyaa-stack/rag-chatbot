from pathlib import Path

import pytest

from rag.chain import RAGChatbot
from rag.ingest import clean_text, load_folder, split_documents

DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    b = RAGChatbot(k=3)
    b.add_documents(split_documents(load_folder(DOCS), chunk_size=300, chunk_overlap=50))
    return b


def test_clean_text_collapses_whitespace():
    assert clean_text("a   b\n\n\n\nc") == "a b\n\nc"


def test_splitter_keeps_source_metadata():
    chunks = split_documents(load_folder(DOCS), chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 4
    assert all("source" in c.metadata for c in chunks)


def test_answers_from_the_right_document(bot):
    out = bot.ask("How much does the Pro plan cost per month?")
    assert "$8" in out["answer"]
    assert "product_faq.md" in out["answer"]


def test_follow_up_uses_history(bot):
    bot.ask("How many days of paid time off do employees get?")
    out = bot.ask("Can they carry it over?")
    assert "paid time off" in out["standalone_question"].lower()
    assert "carried over" in out["answer"]


def test_says_dont_know_when_not_in_docs(bot):
    out = bot.ask("What is the capital of Australia?")
    assert "don't know" in out["answer"]
