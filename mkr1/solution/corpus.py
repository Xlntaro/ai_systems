"""Read Markdown cells and rank them with the lexical baseline."""

import json
import math
import re
from collections import Counter
from pathlib import Path
from textwrap import wrap

ROOT = Path(__file__).resolve().parents[2]


def load_passages(root):
    passages = []
    for notebook in sorted(root.glob("lab*/*.ipynb")):
        data = json.loads(notebook.read_text(encoding="utf-8"))
        for number, cell in enumerate(data["cells"], 1):
            if cell["cell_type"] != "markdown":
                continue
            text = " ".join("".join(cell["source"]).split())
            for part in wrap(text, width=850, break_long_words=False, break_on_hyphens=False):
                if re.search(r"[^\W\d_]", part):
                    passages.append({
                        "path": notebook.relative_to(root).as_posix(),
                        "cell": number,
                        "id": cell.get("id"),
                        "text": part,
                    })
    if not passages:
        raise ValueError(f"У {root} немає Markdown-клітинок у lab*/*.ipynb.")
    return passages


def words(text):
    return re.findall(r"\w+", text.casefold())


def top_cells(passages, scores, limit, *, positive_only=False):
    ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    seen = set()
    hits = []
    for index in ranked:
        score = float(scores[index])
        if positive_only and score <= 0:
            break
        passage = passages[index]
        cell = (passage["path"], passage["cell"])
        if cell in seen:
            continue
        seen.add(cell)
        hits.append({**passage, "score": round(score, 6)})
        if len(hits) == limit:
            break
    return hits


class LexicalSearch:
    def __init__(self, passages):
        self.passages = passages
        self.terms = [Counter(words(passage["text"])) for passage in passages]
        lengths = [terms.total() for terms in self.terms]
        average_length = sum(lengths) / len(lengths)
        self.length_factors = [1.5 * (0.25 + 0.75 * length / average_length) for length in lengths]
        frequencies = Counter(term for terms in self.terms for term in terms)
        self.idf = {
            term: math.log1p((len(passages) - count + 0.5) / (count + 0.5))
            for term, count in frequencies.items()
        }

    def search(self, query, limit):
        query_weights = {term: self.idf[term] for term in sorted(set(words(query))) if term in self.idf}
        scores = []
        for terms, length_factor in zip(self.terms, self.length_factors):
            scores.append(sum(
                weight * 2.5 * terms[term] / (terms[term] + length_factor)
                for term, weight in query_weights.items()
            ))
        return top_cells(self.passages, scores, limit, positive_only=True)
