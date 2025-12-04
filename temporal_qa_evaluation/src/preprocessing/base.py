"""
Base preprocessor class for temporal QA datasets.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Any
import json
import jsonlines


class BasePreprocessor(ABC):
    """
    Abstract base class for dataset preprocessors.

    Each dataset preprocessor should inherit from this class and implement
    the load_raw_data() and process_example() methods.
    """

    def __init__(self, raw_data_path: str, output_path: str):
        """
        Initialize the preprocessor.

        Args:
            raw_data_path: Path to the raw dataset
            output_path: Path where processed data will be saved
        """
        self.raw_data_path = Path(raw_data_path)
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    @abstractmethod
    def dataset_name(self) -> str:
        """Return the name of the dataset."""
        pass

    @abstractmethod
    def load_raw_data(self) -> List[Dict[str, Any]]:
        """
        Load raw data from the dataset.

        Returns:
            List of raw data examples
        """
        pass

    @abstractmethod
    def process_example(self, example: Dict[str, Any], index: int) -> Dict[str, Any]:
        """
        Process a single example into the unified format.

        Args:
            example: Raw example from the dataset
            index: Index of the example

        Returns:
            Processed example in unified format with fields:
            {
                "id": str,  # Unique identifier
                "dataset": str,  # Dataset name
                "question": str,  # The question
                "answers": List[str],  # List of acceptable answers
                "metadata": Dict[str, Any]  # Original data and additional info
            }
        """
        pass

    def preprocess(self) -> int:
        """
        Load, process, and save the dataset.

        Returns:
            Number of examples processed
        """
        print(f"Processing {self.dataset_name}...")

        # Load raw data
        raw_data = self.load_raw_data()
        print(f"Loaded {len(raw_data)} raw examples from {self.dataset_name}")

        # Process each example
        processed_data = []
        for idx, example in enumerate(raw_data):
            try:
                processed = self.process_example(example, idx)
                if processed is not None:
                    processed_data.append(processed)
            except Exception as e:
                print(f"Warning: Failed to process example {idx}: {e}")
                continue

        # Save processed data
        self._save_jsonl(processed_data, self.output_path)
        print(f"Saved {len(processed_data)} processed examples to {self.output_path}")

        return len(processed_data)

    def _save_jsonl(self, data: List[Dict[str, Any]], path: Path):
        """Save data in JSONL format."""
        with jsonlines.open(path, mode='w') as writer:
            writer.write_all(data)

    def _normalize_answer(self, answer: Any) -> List[str]:
        """
        Normalize answer format to a list of strings.

        Args:
            answer: Answer in various formats (str, list, dict, etc.)

        Returns:
            List of answer strings
        """
        if isinstance(answer, str):
            return [answer.strip()]
        elif isinstance(answer, list):
            return [str(a).strip() for a in answer if a]
        elif isinstance(answer, dict):
            # Some datasets have answer dicts with 'text' field
            if 'text' in answer:
                return self._normalize_answer(answer['text'])
            elif 'answer' in answer:
                return self._normalize_answer(answer['answer'])
            else:
                return [str(answer)]
        else:
            return [str(answer).strip()]
