"""Replay the labeled queries and print the measured results as JSON."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from corpus import ROOT, LexicalSearch, load_passages


def benchmark(search, queries, setup_seconds):
    results = []
    for case in queries:
        start = perf_counter()
        hits = search(case["query"], 3)
        elapsed_ms = (perf_counter() - start) * 1000
        rank = next(
            (i for i, hit in enumerate(hits, 1)
             if hit["path"] == case["path"] and hit["cell"] in case["cells"]),
            None,
        )
        results.append({**case, "rank": rank, "query_ms": round(elapsed_ms, 3), "hits": hits})
    return {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "setup_seconds": round(setup_seconds, 3),
        "query_count": len(results),
        "hit_at_1": sum(row["rank"] == 1 for row in results),
        "hit_at_3": sum(row["rank"] is not None for row in results),
        "median_query_ms": round(median(row["query_ms"] for row in results), 3),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lexical", "semantic", "hybrid"), required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--queries", type=Path, default=ROOT / "mkr1/evidence/queries.json")
    args = parser.parse_args()
    queries = json.loads(args.queries.read_text(encoding="utf-8"))
    start = perf_counter()
    passages = load_passages(args.root)
    if args.mode == "lexical":
        engine = LexicalSearch(passages)
    else:
        from semantic import DEFAULT_MODEL_DIR, Embedder, HybridSearch, SemanticSearch

        engine = SemanticSearch.build(Embedder(args.model_dir or DEFAULT_MODEL_DIR), passages)
        if args.mode == "hybrid":
            engine = HybridSearch(engine)
    setup_seconds = perf_counter() - start
    result = {"mode": args.mode, "passage_count": len(passages)}
    result.update(benchmark(engine.search, queries, setup_seconds))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
