"""
Preprocessor for MultiTQ dataset from HuggingFace.
https://huggingface.co/datasets/chenziyang/MultiTQ
"""

from typing import Dict, List, Any
from datasets import load_dataset
from .base import BasePreprocessor


class MultiTQPreprocessor(BasePreprocessor):
    """Preprocessor for MultiTQ dataset."""

    @property
    def dataset_name(self) -> str:
        return "multitq"

    def load_raw_data(self) -> List[Dict[str, Any]]:
        """Load MultiTQ dataset from HuggingFace."""
        dataset = load_dataset("chenziyang/MultiTQ", trust_remote_code=True)

        # Combine all splits
        all_data = []
        for split in dataset.keys():
            all_data.extend(list(dataset[split]))

        return all_data

    def process_example(self, example: Dict[str, Any], index: int) -> Dict[str, Any]:
        """
        Process a MultiTQ example.

        MultiTQ is a multi-hop temporal QA dataset.
        """
        # Extract question
        question = example.get('question', '').strip()
        if not question:
            return None

        # Extract and normalize answers
        # MultiTQ may have multiple answer formats
        answer = example.get('answer', example.get('answers', ''))
        answers = self._normalize_answer(answer)

        if not answers or not answers[0]:
            return None

        # Create unified format
        return {
            "id": f"multitq_{index}",
            "dataset": self.dataset_name,
            "question": question,
            "answers": answers,
            "metadata": {
                "original_data": example,
                "question_type": example.get('type', None),
                "temporal_expressions": example.get('temporal_expressions', []),
                "source": "MultiTQ",
            }
        }
