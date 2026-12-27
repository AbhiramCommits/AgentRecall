"""Evaluate memory on facts from six lithography papers: curation, recall and answers.

    python -m agentrecall.eval.real results/real/<name>.json

Runs with whatever embedder and chat model the settings name. Empties the memory tables first.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import redis as redis_lib
from langchain_core.callbacks import get_usage_metadata_callback

from agentrecall.agent.session import AgentSession
from agentrecall.config import get_settings
from agentrecall.curation.pipeline import CurationPipeline
from agentrecall.curation.synonyms import content_hash, normalize_text
from agentrecall.data.corpus import insert_source_docs
from agentrecall.db import get_engine, reset_schema
from agentrecall.eval.harness import _reset_corpus, percentile, usage_cost
from agentrecall.memory.semantic import SemanticMemory
from agentrecall.models import MemoryRecord, SourceDoc

DATA = Path("data/real")
LABELS = DATA / "pair_labels.json"


def read_lines(name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (DATA / name).read_text("utf-8").splitlines()]


def record_id(fact_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"agentrecall/{fact_id}"))


def to_record(fact: dict[str, Any]) -> MemoryRecord:
    return MemoryRecord(
        id=record_id(fact["id"]),
        subject=fact["subject"],
        claim=fact["claim"],
        source_doc_id=fact["paper"],
        session_id=f"reading-{fact['session']}",
        provenance={"quote": fact["quote"], "session_id": f"reading-{fact['session']}"},
        confidence=0.8,
    )


def score_recall(
    store: SemanticMemory, questions: list[dict[str, Any]], claims: dict[str, str]
) -> dict[str, Any]:
    """A question is served when a memory with the claim of one of its facts comes back."""
    ranks = []
    for question in questions:
        wanted = {claims[fact] for fact in question["facts"]}
        found = [hit.record.claim for hit in store.search(question["q"], k=5)]
        ranks.append(next((i for i, claim in enumerate(found, start=1) if claim in wanted), None))
    count = len(ranks)
    return {
        "questions": count,
        "recall_at_1": round(sum(rank == 1 for rank in ranks) / count, 3),
        "recall_at_5": round(sum(rank is not None for rank in ranks) / count, 3),
        "mrr": round(sum(1 / rank for rank in ranks if rank) / count, 3),
        "missed": [q["id"] for q, rank in zip(questions, ranks, strict=True) if rank is None],
    }


def pair_key(a: str, b: str) -> str:
    return " ".join(sorted((a, b)))


def score_curation(decisions: list[dict[str, Any]], labels: dict[str, str]) -> dict[str, Any]:
    """Compare merges and conflicts with the labelled pairs."""
    joined = [d for d in decisions if d["action"] in ("merge", "skip_duplicate")]
    conflicts = [d for d in decisions if d["action"] in ("supersede", "reject_conflict")]
    label = {id(d): labels.get(pair_key(d["fact"], d["rival"])) for d in (*joined, *conflicts)}
    repeats = {f for pair, name in labels.items() if name == "same" for f in [max(pair.split())]}
    caught = {d["fact"] for d in joined if label[id(d)] == "same"}
    return {
        "actions": dict(Counter(d["action"] for d in decisions)),
        "joined": len(joined),
        "joined_and_really_the_same": sum(label[id(d)] == "same" for d in joined),
        "conflicts": len(conflicts),
        "conflicts_that_are_real": sum(label[id(d)] == "contradict" for d in conflicts),
        "conflicts_that_are_the_same_fact": sum(label[id(d)] == "same" for d in conflicts),
        "facts_noted_before": len(repeats),
        "facts_noted_before_and_joined": len(caught & repeats),
        "unlabelled": sum(name is None for name in label.values()),
    }


def run(out: Path) -> dict[str, Any]:
    settings = get_settings()
    engine = get_engine(settings)
    reset_schema(engine)
    facts, questions = read_lines("facts.jsonl"), read_lines("questions.jsonl")
    fact_of = {record_id(f["id"]): f["id"] for f in facts}
    claims = {f["id"]: normalize_text(f["claim"]) for f in facts}
    answerable = [q for q in questions if q["facts"]]
    papers = [
        SourceDoc(id=p["id"], uri=f"https://doi.org/{p['doi']}", title=p["title"], body="",
                  content_hash=content_hash(p["id"], p["title"]))
        for p in json.loads((DATA / "papers.json").read_text("utf-8"))
    ]  # fmt: skip

    # Every fact stored as it comes
    _reset_corpus(engine)
    insert_source_docs(engine, papers)
    pipeline = CurationPipeline(engine=engine, settings=settings)
    for fact in facts:
        pipeline.semantic.write(pipeline.normalize(to_record(fact)))
    raw = score_recall(pipeline.semantic, answerable, claims)

    # The same facts through curation
    _reset_corpus(engine)
    insert_source_docs(engine, papers)
    decisions = []
    with get_usage_metadata_callback() as curation_usage:
        for fact in facts:
            made = pipeline.ingest(to_record(fact))
            decision = {"fact": fact["id"], "action": made.action}
            if made.action != "accept":
                rivals = (made.target_id, made.rival_id)
                rival = next(r for r in rivals if r and fact_of.get(r) not in (None, fact["id"]))
                decision |= {"rival": fact_of[rival], "similarity": round(made.similarity, 3)}
            decisions.append(decision)
    curated = score_recall(pipeline.semantic, answerable, claims)
    kept = pipeline.semantic.count("active")

    # Questions to the agent, each in its own session
    client = redis_lib.Redis.from_url(settings.redis_url, decode_responses=True)
    client.flushdb()
    rows = []
    with get_usage_metadata_callback() as ask_usage:
        for question in questions:
            session = AgentSession(f"real-{question['id']}", settings=settings)
            started = time.perf_counter()
            answer = session.ask(question["q"])
            seconds = time.perf_counter() - started
            state = session.last_state or {}
            from_memory = state.get("outcome") == "answered_from_memory"
            if question["facts"]:
                right = from_memory and all(
                    re.search(pattern, normalize_text(answer), re.IGNORECASE)
                    for pattern in question["expect"]
                )
            else:
                right = state.get("outcome") in ("tool_error", "clarification")
            rows.append(
                {"id": question["id"], "question": question["q"], "answer": answer,
                 "intent": state.get("intent"), "outcome": state.get("outcome"),
                 "right": right, "ms": round(1000 * seconds)}
            )  # fmt: skip
    times = [float(row["ms"]) for row in rows]
    unanswerable = [r for r, q in zip(rows, questions, strict=True) if not q["facts"]]
    labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
    report = {
        "embedder": settings.embed_model or "hashing",
        "chat_model": settings.llm_model if settings.llm_base_url else "stub",
        "facts": len(facts),
        "active_after_curation": kept,
        "recall_raw": raw,
        "recall_curated": curated,
        "curation": score_curation(decisions, labels),
        "answers": {
            "right": sum(r["right"] for r in rows if r not in unanswerable),
            "answerable": len(answerable),
            "declined": sum(r["right"] for r in unanswerable),
            "unanswerable": len(unanswerable),
            "p50_ms": statistics.median(times),
            "p95_ms": percentile(times, 0.95),
        },
        "usage": {
            "curation": usage_cost(curation_usage.usage_metadata, settings),
            "questions": usage_cost(ask_usage.usage_metadata, settings),
        },
        "rows": rows,
        "decisions": [d for d in decisions if d["action"] != "accept"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", "utf-8")
    return report


if __name__ == "__main__":
    result = run(Path(sys.argv[1]))
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "decisions")}, indent=1))
