"""The parts that a real chat model or embedder uses, tested with fakes."""

from __future__ import annotations

import json
import sys
import types

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agentrecall.agent.session import AgentSession
from agentrecall.config import Settings
from agentrecall.curation.synonyms import normalize_text
from agentrecall.embeddings import SentenceEmbedder
from agentrecall.eval.harness import usage_cost
from agentrecall.eval.real import (
    LABELS,
    pair_key,
    read_lines,
    score_curation,
    score_recall,
    to_record,
)
from agentrecall.llm import StubChatModel, adjudicate, answer_from_memories, classify_intent
from agentrecall.memory.semantic import SemanticMemory
from agentrecall.memory.store import MemoryStore
from agentrecall.models import MemoryRecord


def fake(*replies: str) -> FakeListChatModel:
    return FakeListChatModel(responses=list(replies))


# Replies


def test_intent_is_read_from_untidy_replies():
    assert classify_intent("x", fake("`draft_job_deck`.")) == "draft_job_deck"
    assert classify_intent("x", fake("I think it is a job deck")) == "unknown"
    assert classify_intent("x", fake("")) == "unknown"


def test_adjudication_reads_json_in_a_code_block():
    reply = '```json\n{"winner": "B", "reason": "newer"}\n```'
    assert adjudicate({}, {}, fake(reply)) == {"winner": "B", "reason": "newer"}
    assert "unparseable" in adjudicate({}, {}, fake('{"winner": "both"}'))["reason"]


def test_answer_is_none_when_the_memories_do_not_hold_it():
    assert answer_from_memories("q", ["m"], fake("40 bilayers.")) == "40 bilayers."
    assert answer_from_memories("q", ["m"], fake("NOT_FOUND")) is None
    assert answer_from_memories("q", ["m"], StubChatModel()) is None


# The agent


@pytest.fixture()
def ask(engine, settings, embedder, redis_client):
    memory = SemanticMemory(engine=engine, embedder=embedder, settings=settings)
    memory.write(MemoryRecord(subject="total euv dose", claim="the total euv dose was 212 mj/cm2"))

    def run(question: str, llm) -> dict:
        store = MemoryStore(
            engine=engine, redis_client=redis_client, embedder=embedder, llm=llm, settings=settings
        )
        session = AgentSession("s", store=store, llm=llm, settings=settings)
        session.ask(question)
        return session.last_state

    return run


def test_a_question_outside_the_recipes_is_answered_from_memory(ask):
    state = ask("Who was exposed to what?", fake("unknown", "212 mj/cm2 in total."))
    assert state["answer"] == "212 mj/cm2 in total."
    assert state["outcome"] == "answered_from_memory"


def test_the_stub_still_asks_for_clarification(ask):
    state = ask("Who was exposed to what?", StubChatModel())
    assert state["outcome"] == "clarification"


def test_not_found_is_not_replaced_by_a_memory_with_a_matching_word(ask):
    question = "What dose breaks the cation?"
    state = ask(question, fake("lookup_recipe_parameter", "NOT_FOUND"))
    assert state["outcome"] != "answered_from_memory"


# Embeddings and cost


def test_sentence_embedder_checks_the_width(monkeypatch):
    class Model:
        def __init__(self, name, device):
            pass

        def encode(self, texts, **_):
            return [[0.6, 0.8] for _ in texts]

    module = types.SimpleNamespace(SentenceTransformer=Model)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    assert SentenceEmbedder("m", dim=2).embed_query("x") == [0.6, 0.8]
    with pytest.raises(ValueError, match="2-dimensional"):
        SentenceEmbedder("m", dim=384)


def test_cost_counts_cached_tokens_at_their_own_price():
    usage = {
        "m": {
            "input_tokens": 1_000_000,
            "output_tokens": 500_000,
            "input_token_details": {"cache_read": 400_000},
        }
    }
    cost = usage_cost(usage, Settings(llm_usd_per_1m=(1.0, 0.1, 2.0)))
    assert cost["usd"] == pytest.approx(0.6 + 0.04 + 1.0)
    assert usage_cost({}, Settings())["usd"] == 0


# The real corpus


def test_corpus_files_fit_together():
    facts = {f["id"]: f for f in read_lines("facts.jsonl")}
    papers = {p["id"] for p in json.loads((LABELS.parent / "papers.json").read_text("utf-8"))}
    questions = read_lines("questions.jsonl")
    assert len(questions) == 30
    assert {f["paper"] for f in facts.values()} == papers
    for question in questions:
        assert set(question["facts"]) <= facts.keys()
        assert bool(question["facts"]) == bool(question["expect"])
    for pair in json.loads(LABELS.read_text()):
        assert set(pair.split()) <= facts.keys()


def test_recall_needs_a_memory_with_the_right_claim(engine, settings, embedder):
    facts = [f for f in read_lines("facts.jsonl") if f["id"] in ("F034", "F049")]
    store = SemanticMemory(engine=engine, embedder=embedder, settings=settings)
    for fact in facts:
        record = to_record(fact).model_copy(
            update={"claim": normalize_text(fact["claim"]), "source_doc_id": None}
        )
        store.write(record)
    claims = {f["id"]: normalize_text(f["claim"]) for f in facts}
    known = {"id": "a", "q": "electron threshold energy", "facts": ["F034"]}
    result = score_recall(store, [known], claims)
    assert result["recall_at_1"] == 1 and result["missed"] == []
    claims["F034"] = "something else"
    assert score_recall(store, [known], claims)["missed"] == ["a"]


def test_curation_is_scored_against_the_labels():
    labels = {
        pair_key("F2", "F1"): "same",
        pair_key("F3", "F1"): "different",
        pair_key("F4", "F1"): "same",
        pair_key("F5", "F1"): "same",
    }
    decisions = [
        {"fact": "F1", "action": "accept"},
        {"fact": "F2", "action": "merge", "rival": "F1"},
        {"fact": "F3", "action": "merge", "rival": "F1"},
        {"fact": "F4", "action": "supersede", "rival": "F1"},
        {"fact": "F5", "action": "accept"},
    ]
    score = score_curation(decisions, labels)
    assert (score["joined"], score["joined_and_really_the_same"]) == (2, 1)
    assert (score["conflicts"], score["conflicts_that_are_real"]) == (1, 0)
    assert (score["facts_noted_before"], score["facts_noted_before_and_joined"]) == (3, 1)
