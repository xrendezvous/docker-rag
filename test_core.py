import json
import tempfile
import unittest
import numpy as np
import rag
from pathlib import Path
from unittest.mock import patch
from prepare import extract_article


class CoreTests(unittest.TestCase):
    def test_chunking_covers_text_and_terminates(self):
        text = ("docker logs --tail 50 web\n" * 200) + "КІНЕЦЬ"
        parts = list(rag.split_text(text, 400, 50))
        self.assertTrue(parts[-1]["text"].endswith("КІНЕЦЬ"))
        self.assertTrue(all(len(p["text"]) <= 400 for p in parts))

        for left, right in zip(parts, parts[1:]):
            self.assertEqual(left["end"] - right["start"], 50)
        self.assertEqual(list(rag.split_text("")), [])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            list(rag.split_text("abc", 10, 10))

    def test_cosine_ranking_not_vector_magnitude(self):
        index = {"vectors": [[10, 0], [0, 1], [1, 1]], "chunks": [{"text": "a"}, {"text": "b"}, {"text": "c"}]}
        hits = rag.rank_chunks(index, [0, 2], 2)
        self.assertEqual([h["text"] for h in hits], ["b", "c"])
        self.assertAlmostEqual(hits[0]["score"], 1)

    def test_reject_nan_and_zero_vectors(self):
        for values in [[[0, 0]], [[np.nan, 1]]]:
            with self.assertRaises(ValueError):
                rag.unit_vectors(values)

    def test_article_excludes_navigation_and_preserves_code(self):
        html = '<nav>OUTSIDE</nav><article><nav>INSIDE NAV</nav><h1>Title</h1><p>' + 'Docker text. ' * 15 + '</p><pre>if True:\n    print(1)</pre><button>Copy</button></article>'
        text = extract_article(html)
        self.assertNotIn("OUTSIDE", text)
        self.assertNotIn("INSIDE NAV", text)
        self.assertNotIn("Copy", text)
        self.assertIn("    print(1)", text)

    def test_baseline_receives_no_documents(self):
        hits = [{"title": "Unique document", "text": "private-sentinel"}]
        self.assertIn("private-sentinel", rag.messages_for("Q", hits)[1]["content"])
        self.assertNotIn("private-sentinel", json.dumps(rag.messages_for("Q")))

    def test_invalid_citation_detected(self):
        self.assertTrue(rag.citation_warnings("answer [9]", [{"text": "x"}]))
        self.assertEqual(rag.citation_warnings("answer [1]", [{"text": "x"}]), [])

    def test_ask_modes_and_citation_mapping_with_mocked_api(self):
        hits = [{"title": "Doc", "text": "sample", "chunk_id": "doc:1"}]
        with patch.object(rag, "retrieve", return_value=hits), patch.object(rag, "ollama", return_value={"message": {"content": "Відповідь [1]"}}) as api:
            result = rag.ask("Запитання")
            self.assertEqual(result["sources"], hits)
            self.assertIn("sample", api.call_args.args[1]["messages"][1]["content"])
        with patch.object(rag, "retrieve") as retrieval, patch.object(rag, "ollama", return_value={"message": {"content": "Відповідь"}}):
            result = rag.ask("Запитання", use_rag=False)
            retrieval.assert_not_called()
            self.assertEqual(result["sources"], [])

    def test_changed_corpus_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            corpus = Path(temp) / "corpus.json"
            index = Path(temp) / "index.json"
            corpus.write_text("changed", encoding="utf-8")
            rag.atomic_json(index, {"version": 1, "corpus_sha256": "old"})
            with patch.object(rag, "CORPUS", corpus), patch.object(rag, "INDEX", index):
                with self.assertRaisesRegex(RuntimeError, "Документи змінилися"):
                    rag.read_index()


if __name__ == "__main__":
    unittest.main()
