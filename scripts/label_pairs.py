"""Ask a stronger model whether two facts say the same thing, contradict each other, or neither.

    AGENTRECALL_LLM_MODEL=... python scripts/label_pairs.py results/real/*.json

Labels every pair that curation acted on in the given result files, and for each fact the three
closest earlier facts from the same paper. Adds them to data/real/pair_labels.json.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage

from agentrecall.embeddings import SentenceEmbedder
from agentrecall.eval.real import LABELS, pair_key, read_lines
from agentrecall.llm import _json_reply, llm_factory

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PROMPT = """For each numbered pair of notes from lithography papers, decide:
same: both state the same fact, even if the wording or the amount of detail differs.
contradict: they are about the same quantity in the same situation and cannot both be true.
different: anything else, for example another quantity, material, condition or aspect.

Reply with JSON only: {"1": "same", "2": "different", ...}"""


def close_pairs(facts: list[dict]) -> set[str]:
    vectors = np.array(
        SentenceEmbedder(MODEL).embed_documents([f"{f['subject']} {f['claim']}" for f in facts])
    )
    pairs = set()
    for i, fact in enumerate(facts):
        earlier = [j for j in range(i) if facts[j]["paper"] == fact["paper"]]
        earlier.sort(key=lambda j: -float(vectors[i] @ vectors[j]))
        pairs |= {pair_key(fact["id"], facts[j]["id"]) for j in earlier[:3]}
    return pairs


def main() -> None:
    facts = read_lines("facts.jsonl")
    text = {f["id"]: f"{f['subject']}: {f['claim']}" for f in facts}
    labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
    wanted = close_pairs(facts)
    for path in sys.argv[1:]:
        for d in json.loads(Path(path).read_text("utf-8"))["decisions"]:
            wanted.add(pair_key(d["fact"], d["rival"]))
    todo = sorted(wanted - labels.keys())

    def label(batch: list[str]) -> dict[str, str]:
        lines = []
        for number, pair in enumerate(batch, start=1):
            a, b = pair.split()
            lines.append(f"{number}.\n  A: {text[a]}\n  B: {text[b]}")
        reply = llm_factory().invoke([SystemMessage(PROMPT), HumanMessage("\n".join(lines))])
        found = _json_reply(str(reply.content)) or {}
        names = ("same", "contradict", "different")
        return {
            pair: found[str(number)]
            for number, pair in enumerate(batch, start=1)
            if found.get(str(number)) in names
        }

    with ThreadPoolExecutor(8) as pool:
        for found in pool.map(label, [todo[i : i + 20] for i in range(0, len(todo), 20)]):
            labels |= found
    LABELS.write_text(json.dumps(dict(sorted(labels.items())), indent=0) + "\n")
    print(len(todo), "pairs asked,", len(labels), "labelled")


if __name__ == "__main__":
    main()
