"""Tests for the verbose runtime decision report."""

from __future__ import annotations

import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import _print_verbose
from rag.types import Answer, Chunk


class VerboseOutputTests(unittest.TestCase):
    def test_reports_models_retrieval_counts_and_actual_prompt(self) -> None:
        chunk = Chunk("docs/a.md#0", "docs/a.md", 0, "A useful passage.")
        answer = Answer(
            text="A useful answer.",
            citations=[],
            abstained=False,
            retrieved=[(chunk, 0.9)],
            shown=[chunk],
            prompt_tokens=14,
            prompt="Using only the context.\nContext: A useful passage.\nQuestion: Why?",
        )
        output = StringIO()
        with redirect_stdout(output):
            _print_verbose(answer, "embed-model", "answer-model", top_k=3)

        report = output.getvalue()
        self.assertIn("Embedding model: embed-model", report)
        self.assertIn("Generation model: answer-model (called)", report)
        self.assertIn("Retrieved passages: 1 (requested top-k: 3)", report)
        self.assertIn("Passages supplied to model: 1", report)
        self.assertIn("Exact prompt sent to model:", report)
        self.assertIn(answer.prompt, report)

    def test_explains_that_a_gate_rejection_skips_generation(self) -> None:
        answer = Answer(
            text="I don't know.",
            citations=[],
            abstained=True,
            retrieved=[],
            shown=[],
        )
        output = StringIO()
        with redirect_stdout(output):
            _print_verbose(answer, "embed-model", "answer-model", top_k=3)

        report = output.getvalue()
        self.assertIn(
            "Generation model: answer-model (not called (similarity gate))",
            report,
        )
        self.assertIn(
            "Prompt: not sent; the similarity gate rejected the question.",
            report,
        )


if __name__ == "__main__":
    unittest.main()