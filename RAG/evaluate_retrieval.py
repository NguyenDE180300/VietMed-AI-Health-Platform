"""Evaluate ranked RAG results against a small human-labeled JSONL set."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, item in enumerate(ranked_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_ids) / len(relevant_ids)


def ndcg_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(rank + 1) for rank, item in enumerate(ranked_ids[:k], start=1) if item in relevant_ids)
    ideal_count = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def evaluate(path: Path) -> dict:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("ranked_ids"), list) or not isinstance(row.get("relevant_ids"), list):
                raise ValueError(f"Line {line_number} must contain ranked_ids and relevant_ids arrays.")
            rows.append((list(map(str, row["ranked_ids"])), set(map(str, row["relevant_ids"]))))
    if not rows:
        raise ValueError("The evaluation file contains no labeled queries.")

    result = {"query_count": len(rows), "mrr": 0.0, "recall": {}, "ndcg": {}}
    result["mrr"] = sum(reciprocal_rank(ranked, relevant) for ranked, relevant in rows) / len(rows)
    for k in (1, 3, 5, 10):
        result["recall"][str(k)] = sum(recall_at_k(ranked, relevant, k) for ranked, relevant in rows) / len(rows)
        result["ndcg"][str(k)] = sum(ndcg_at_k(ranked, relevant, k) for ranked, relevant in rows) / len(rows)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judgments", type=Path, help="JSONL with ranked_ids and relevant_ids per query.")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON metrics report.")
    args = parser.parse_args()
    report = evaluate(args.judgments)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
