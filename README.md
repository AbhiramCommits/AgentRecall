# AgentRecall

[![ci](https://github.com/AbhiramCommits/AgentRecall/actions/workflows/ci.yml/badge.svg)](https://github.com/AbhiramCommits/AgentRecall/actions/workflows/ci.yml)

I built this to give an engineering agent a memory that lasts between sessions.
It keeps recent turns in Redis, and session summaries and facts in PostgreSQL. New facts are checked for duplicates and contradictions before they are stored.
The example domain is chip lithography.

**Setup:** my M3 MacBook Air with PostgreSQL + pgvector and Redis. The chat model is DeepSeek (`deepseek-flash`) and the embeddings are `all-MiniLM-L6-v2`. An offline mode replaces both, with a rule-based stub and hashed words.

## Results

### Real papers

430 facts from [six open-access lithography papers](data/real/README.md), each paper read twice so that facts repeat in other words. 30 questions, 3 of them with no answer in the papers.

| Embeddings | Chat model | Recall@1 | Recall@5 | Right answers | Declined when there is no answer | p50 per question |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hashing | Stub | 0.370 | 0.630 | 1 / 27 | 3 / 3 | 6 ms |
| MiniLM | Stub | 0.556 | 0.815 | 1 / 27 | 3 / 3 | 14 ms |
| Hashing | DeepSeek | 0.370 | 0.630 | 16 / 27 | 3 / 3 | 1,468 ms |
| **MiniLM** | **DeepSeek** | **0.556** | **0.815** | **23 / 27** | 3 / 3 | 1,628 ms |

- The 30 questions cost $0.002 with DeepSeek.
- The stub only knows five fixed request types, so it cannot answer open questions.
- The best setup missed four. Twice it said it did not know. Twice the recipe lookup returned the wrong stored number: 212 mJ/cm2 instead of 40, and a numerical aperture instead of an angle.

What curation did with the repeated facts:

| | Hashing | MiniLM |
| --- | ---: | ---: |
| Facts joined with an earlier one | 49 | 71 |
| Of those, really the same fact | 48 | 68 |
| Repeated facts found, out of 215 | 48 | 68 |
| Pairs treated as contradictions | 4 | 8 |
| Of those, real contradictions | 0 | 0 |
| Recall@5 before curation | 0.593 | 0.778 |
| Recall@5 after curation | 0.630 | 0.815 |

- When it joins two facts it is almost always right, but it misses more than two thirds of the repeats. It only compares facts with exactly the same subject, and the model rarely names a subject the same way twice.
- It takes extra detail for a contradiction. "EUV uses 13.5 nm" and "EUV uses 13.5 nm and prints sub-10 nm features" have different sets of numbers, so one replaces the other.

Files: [results/real](results/real).

### Synthetic set

60 labelled facts and 40 tasks that run over three sessions ([results/synthetic](results/synthetic)). The offline version runs in CI.

| Embeddings | Chat model | Tasks right with memory | Without memory | Duplicates and contradictions found | Recall@5 | p50 per request |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hashing | Stub | 40 / 40 | 0 / 40 | 30 / 30 | 1.000 | 3 ms |
| MiniLM | Stub | 40 / 40 | 0 / 40 | 30 / 30 | 0.587 | 10 ms |
| Hashing | DeepSeek | 40 / 40 | 0 / 40 | 30 / 30 | 1.000 | 981 ms |
| MiniLM | DeepSeek | 40 / 40 | 0 / 40 | 30 / 30 | 0.587 | 770 ms |

These tasks need a value from an earlier session, so 0 without memory is expected. Hashing wins here because the queries differ only in names like "stack A" and "stack B". On the real papers it is the other way around.

## How it works

```
                        ┌──────────────────────────── LangGraph ────────────────────────────┐
 request ──────────────▶│ classify_intent ─▶ recall_memory ─▶ plan ──(missing slots, once)──┐│
                        │        ▲                                  │                       ││
                        │        └──────────────────────────────────┘                       ││
                        │                                           ▼                       ││
                        │              route_tool ─▶ execute ─▶ reflect_and_write ─▶ summarize_turn ─▶ END
                        └───────────────────────────────────────────────────────────────────┘
                                                   │                    │
                                                   │                    └── CurationPipeline.ingest (closes the loop)
                                                   ▼
      ┌────────────────────────────── three memory tiers ──────────────────────────────┐
      │ SCRATCH      Redis list per session, last 50 turns, 24 h TTL                   │
      │ EPISODIC     LLM session summaries, embedded, cosine search over summaries     │
      │ SEMANTIC     memory_entries + pgvector HNSW, recency/relevance/usage re-rank    │
      └────────────────────────────────────────────────────────────────────────────────┘
```

- **Ranking:** 60% similarity, 25% how recently the fact was used, 15% how often. Facts not used for 90 days drop to 5% of their score.
- **Curation:** same subject and similarity of at least 0.94 joins two facts. Different numbers or a negation at 0.86 or more counts as a contradiction, and the chat model picks one. Nothing is deleted: the old version stays in the history.
- **Maintenance:** finds facts whose source changed, embeds them again, and retires old versions.

## What was and was not validated

Validated: all four combinations above, on both sets, and the maintenance jobs on the synthetic set.

Not validated:
- Any chat model other than DeepSeek.
- Contradictions in real text. The papers hold almost none.
- Many users or a large store. The largest had 430 facts.

## How to run

Needs Docker and Python 3.11.

```bash
pip install -e ".[dev]"
docker compose up -d --wait
agentrecall init-db
agentrecall ask "Remember: pilot stack P99 uses a qualified dose of 44 mJ/cm2." --session demo-1
agentrecall ask "What is the qualified dose for pilot stack P99?" --session demo-2

agentrecall eval run --seed 7                                  # synthetic set
python -m agentrecall.eval.real results/real/my-run.json       # real papers
```

Both evaluations empty the memory tables first. To use real models:

```bash
pip install -e ".[llm]"
export AGENTRECALL_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
export AGENTRECALL_LLM_BASE_URL=... AGENTRECALL_LLM_MODEL=... AGENTRECALL_LLM_API_KEY=...
```

The embedding model must give 384 numbers per text.

## Limitations

- An AI model wrote the questions and labelled which facts are the same. No person checked them, and at least one label is wrong.
- The papers are only six, and the questions have short factual answers.
- The numeric check knows a few units (nm, mJ/cm2, %, s, kV).
- There are no user accounts, so everyone shares one memory.

## What I learned

- TODO
- TODO
- TODO
