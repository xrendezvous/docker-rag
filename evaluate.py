import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from rag import CHAT_MODEL, ROOT, ask, atomic_json, read_index, retrieve


def run(top_k, generate, output):
    questions = json.loads((ROOT / "evaluation.json").read_text(encoding="utf-8"))
    index = read_index()
    rows = []

    for case in questions:
        print(f"Запитання {case['id']}/{len(questions)}", flush=True)
        hits = retrieve(case["question"], top_k)
        found = {hit["document_id"] for hit in hits}
        expected = set(case["expected_source_ids"])

        row = {
            **case, "retrieved_chunk_ids": [h["chunk_id"] for h in hits],
            "retrieved_document_ids": sorted(found),
            "document_hit_at_k": bool(found & expected) if expected else None,
            "document_recall_at_k": len(found & expected) / len(expected) if expected else None,
        }

        if generate:
            order = [True, False] if case["id"] % 2 else [False, True]
            for enabled in order:
                row["rag" if enabled else "baseline"] = ask(case["question"], enabled, top_k)
        row["manual_review"] = {"rag_correct": None, "baseline_correct": None, "citations_supported": None}
        rows.append(row)

    scored = [row for row in rows if row["document_hit_at_k"] is not None]
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": CHAT_MODEL if generate else None, "top_k": top_k,
        "embedding_model": index["embedding_model"],
        "embedding_digest": index["embedding_digest"],
        "corpus_sha256": index["corpus_sha256"],
        "question_count": len(rows), "answerable_count": len(scored),
        "document_hit_at_k": sum(r["document_hit_at_k"] for r in scored) / len(scored),
        "mean_document_recall_at_k": sum(r["document_recall_at_k"] for r in scored) / len(scored),
        "note": "Пошукові метрики рахуються на рівні документа, не доводять правильність відповіді. "
                "Час включає завантаження моделей.",
        "results": rows,
    }

    atomic_json(output, result)
    print(f"Document Hit@{top_k}: {result['document_hit_at_k']:.3f}")
    print(f"Mean document Recall@{top_k}: {result['mean_document_recall_at_k']:.3f}")
    print(f"Результати: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--generate", action="store_true", help="Також отримати відповіді LLM у двох режимах")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "evaluation.json")

    args = parser.parse_args()
    try:
        run(args.top_k, args.generate, args.output)
    except Exception as exc:
        parser.exit(1, f"Помилка: {exc}\n")
