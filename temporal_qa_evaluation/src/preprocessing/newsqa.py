"""
Preprocessor for NewsQA dataset from HuggingFace.
https://huggingface.co/datasets/gabrieltorresgamez/newsqa
"""

from typing import Dict, List, Any
from datasets import load_dataset
from .base import BasePreprocessor


class NewsQAPreprocessor(BasePreprocessor):
    """Preprocessor for NewsQA dataset."""

    @property
    def dataset_name(self) -> str:
        return "newsqa"

    def load_raw_data(self) -> List[Dict[str, Any]]:
        """Load NewsQA dataset from HuggingFace."""
        try:
            dataset = load_dataset("gabrieltorresgamez/newsqa", trust_remote_code=True)
        except:
            # Fallback to original newsqa if the above doesn't work
            dataset = load_dataset("newsqa", trust_remote_code=True)

        # Combine all splits
        all_data = []
        for split in dataset.keys():
            all_data.extend(list(dataset[split]))

        return all_data

    def process_example(self, example: Dict[str, Any], index: int) -> Dict[str, Any]:
        """
        Process a NewsQA example.

        NewsQA format typically includes:
        - question: str
        - answer: dict with 'text' or list of answer texts
        """
        # Extract question
        question = example.get('question', '').strip()
        if not question:
            return None

        # Extract and normalize answers
        # NewsQA has complex answer format with consensus answers
        answer = None
        if 'consensus' in example:
            answer = example['consensus'].get('s', example['consensus'].get('text', ''))
        elif 'answers' in example:
            answer = example['answers']
        elif 'answer' in example:
            answer = example['answer']

        if not answer:
            return None

        answers = self._normalize_answer(answer)

        if not answers or not answers[0]:
            return None

        # Create unified format
        return {
            "id": f"newsqa_{index}",
            "dataset": self.dataset_name,
            "question": question,
            "answers": answers,
            "metadata": {
                "original_data": example,
                "story_text": example.get('story_text', '')[:200] + '...',  # Truncate for storage
                "source": "NewsQA",
            }
        }
