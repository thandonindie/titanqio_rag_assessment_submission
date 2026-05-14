from __future__ import annotations

import unittest

from rag.pipeline import RagPipeline


class RagPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = RagPipeline("data/titanqio_dataset.json")
        cls.pipeline.ingest()

    def assert_top_source(self, question: str, expected_title: str) -> None:
        response = self.pipeline.ask(question)
        self.assertTrue(response.retrieved)
        self.assertEqual(response.retrieved[0].chunk.title, expected_title)

    def test_required_queries_retrieve_expected_sources(self) -> None:
        cases = {
            "What does TitanQIO specialise in?": "Company Overview",
            "How does TitanQIO use RAG?": "AI Architecture",
            "What technologies are commonly used?": "Technology Stack",
            "What are the main use cases of TitanQIO systems?": "Use Cases",
            "Describe a possible business scenario where this system is used.": "Business Scenario",
        }
        for question, expected_title in cases.items():
            with self.subTest(question=question):
                self.assert_top_source(question, expected_title)

    def test_unknown_question_does_not_invent_answer(self) -> None:
        response = self.pipeline.ask("What is TitanQIO's annual revenue?")
        self.assertIn("could not find", response.answer.lower())


if __name__ == "__main__":
    unittest.main()
