"""
Preprocessor for TimeQA dataset from HuggingFace.
https://huggingface.co/datasets/hugosousa/TimeQA
"""

from typing import Dict, List, Any
from datasets import load_dataset
from .base import BasePreprocessor


class TimeQAPreprocessor(BasePreprocessor):
    """Preprocessor for TimeQA dataset."""

    @property
    def dataset_name(self) -> str:
        return "timeqa"

    def load_raw_data(self) -> List[Dict[str, Any]]:
        """Load TimeQA dataset from HuggingFace."""
        # TimeQA might have train/test splits
        dataset = load_dataset("hugosousa/TimeQA", trust_remote_code=True)

        # Combine all splits
        all_data = []
        for split in dataset.keys():
            all_data.extend(list(dataset[split]))

        return all_data

    def process_example(self, example: Dict[str, Any], index: int) -> Dict[str, Any]:
        """
        Process a TimeQA example.

        TimeQA format typically includes:
        - question: str
        - answer: str or list
        - temporal_signal: temporal information
        """
        # Extract question
        question = example.get('question', '').strip()
        if not question:
            return None

        # Extract and normalize answers
        answer = example.get('answer', example.get('answers', ''))
        answers = self._normalize_answer(answer)

        if not answers or not answers[0]:
            return None

        # Create unified format
        return {
            "id": f"timeqa_{index}",
            "dataset": self.dataset_name,
            "question": question,
            "answers": answers,
            "metadata": {
                "original_data": example,
                "temporal_signal": example.get('temporal_signal', None),
                "source": "TimeQA",
            }
        }
