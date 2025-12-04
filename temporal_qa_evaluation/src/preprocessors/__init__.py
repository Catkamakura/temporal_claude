"""Dataset preprocessors for temporal QA datasets"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any
import json
from pathlib import Path


class BasePreprocessor(ABC):
    """Base class for dataset preprocessors"""

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name

    @abstractmethod
    def load_dataset(self, data_path: str) -> Any:
        """Load the raw dataset from the specified path"""
        pass

    @abstractmethod
    def extract_qa_pairs(self, dataset: Any) -> List[Dict[str, Any]]:
        """Extract QA pairs from the dataset and convert to unified format"""
        pass

    def to_unified_format(self, question: str, answer: Any, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert to unified format

        Args:
            question: The question text
            answer: The answer (can be string, list, or dict)
            metadata: Original dataset metadata for analysis

        Returns:
            Unified format dictionary
        """
        # Normalize answer to list format
        if isinstance(answer, str):
            answers = [answer]
        elif isinstance(answer, list):
            answers = answer
        elif isinstance(answer, dict):
            # Handle case where answer is a dict with 'text' or 'answer' field
            if 'text' in answer:
                answers = [answer['text']] if isinstance(answer['text'], str) else answer['text']
            elif 'answer' in answer:
                answers = [answer['answer']] if isinstance(answer['answer'], str) else answer['answer']
            else:
                answers = [str(answer)]
        else:
            answers = [str(answer)]

        return {
            "dataset": self.dataset_name,
            "question": question.strip(),
            "answers": [str(a).strip() for a in answers],  # List of acceptable answers
            "metadata": metadata
        }

    def save_processed_data(self, data: List[Dict[str, Any]], output_path: str) -> None:
        """Save processed data to JSONL format"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        print(f"Saved {len(data)} items to {output_path}")

    def process(self, data_path: str, output_path: str) -> None:
        """Main processing pipeline"""
        print(f"Processing {self.dataset_name}...")
        dataset = self.load_dataset(data_path)
        qa_pairs = self.extract_qa_pairs(dataset)
        self.save_processed_data(qa_pairs, output_path)
        print(f"✓ Completed processing {self.dataset_name}")


__all__ = ['BasePreprocessor']
