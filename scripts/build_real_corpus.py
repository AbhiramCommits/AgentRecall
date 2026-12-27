"""Turn six open-access lithography papers (CC BY 4.0) into memories.

Downloads the papers from Europe PMC and asks a chat model to note down their facts, twice:
two sessions that read the same papers word the same facts differently, which is what the
curation step has to deal with. A fact is kept only if its quote is really in the paper.

    AGENTRECALL_LLM_BASE_URL=... AGENTRECALL_LLM_API_KEY=... AGENTRECALL_LLM_MODEL=... \
        python scripts/build_real_corpus.py

Writes data/real/facts.jsonl and data/real/papers.json. Both are committed.
"""

from __future__ import annotations

import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from agentrecall.llm import _json_reply, llm_factory

OUT = Path(__file__).resolve().parent.parent / "data" / "real"
PAPERS = [
    "PMC12654474", "PMC8706712", "PMC12844123", "PMC6082283", "PMC12447401", "PMC12843865",
]  # fmt: skip
URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{}/fullTextXML"
WORDS_PER_CALL = 1800

PROMPT = """You keep notes for a lithography engineer. From the section below, write down the
facts worth remembering: measured values, settings, material properties, and clear findings.
Skip background everybody knows, and descriptions of figures. At most {limit} facts.

Reply with JSON only:
{{"facts": [{{"subject": "...", "claim": "...", "quote": "..."}}]}}

subject: what the fact is about, in 2 to 5 words. Use the same words for the same thing.
claim: one sentence that is clear without the paper, with numbers and units.
quote: the exact words of the paper that show it, copied, at most 30 words."""


def clean(node: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(node.itertext())).strip()


def fetch(paper: str) -> tuple[dict, list[str]]:
    request = urllib.request.Request(URL.format(paper), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        root = ET.fromstring(response.read())
    names = [clean(n) for n in root.findall(".//front//contrib/name/surname")]
    doi = root.find(".//front//article-id[@pub-id-type='doi']").text
    info = {
        "id": paper,
        "title": clean(root.find(".//front//article-title")),
        "authors": names[0] + (" et al." if len(names) > 1 else ""),
        "journal": clean(root.find(".//front//journal-title")),
        "year": min(int(y.text) for y in root.findall(".//front//pub-date/year")),
        "doi": doi,
        "license": "CC BY 4.0",
    }
    nodes = root.findall(".//front//abstract//p") + root.findall(".//body//p")
    paragraphs = [clean(node) for node in nodes]
    parts, size = [[]], 0
    for paragraph in paragraphs:
        parts[-1].append(paragraph)
        size += len(paragraph.split())
        if size > WORDS_PER_CALL:
            parts.append([])
            size = 0
    return info, ["\n\n".join(part) for part in parts if part]


def note_facts(job: tuple[str, int, int, str]) -> list[dict]:
    paper, session, part, section = job
    system = PROMPT.format(limit=10)
    if session == 2:
        system += "\nPhrase the claims in your own words."
    reply = llm_factory().invoke([SystemMessage(system), HumanMessage(section)]).content
    squeezed = re.sub(r"\W+", "", section).lower()
    facts = []
    for fact in (_json_reply(str(reply)) or {}).get("facts", []):
        quote = re.sub(r"\W+", "", str(fact.get("quote", ""))).lower()
        if quote and quote in squeezed and fact.get("subject") and fact.get("claim"):
            facts.append({"paper": paper, "session": session, "part": part, **fact})
    return facts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    papers, jobs = [], []
    for paper in PAPERS:
        info, sections = fetch(paper)
        papers.append(info)
        jobs += [(paper, s, i, text) for s in (1, 2) for i, text in enumerate(sections, start=1)]
    with ThreadPoolExecutor(8) as pool:
        notes = list(pool.map(note_facts, jobs))
    facts = sorted((f for note in notes for f in note), key=lambda f: f["session"])
    with (OUT / "facts.jsonl").open("w", encoding="utf-8") as file:
        for number, fact in enumerate(facts, start=1):
            file.write(json.dumps({"id": f"F{number:03d}", **fact}, ensure_ascii=False) + "\n")
    listing = json.dumps(papers, indent=1, ensure_ascii=False)
    (OUT / "papers.json").write_text(listing + "\n", "utf-8")
    print(len(papers), "papers,", len(facts), "facts")


if __name__ == "__main__":
    main()
