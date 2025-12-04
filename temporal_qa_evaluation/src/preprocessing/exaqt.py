"""
Preprocessor for ExaQT dataset.
https://exaqt.mpi-inf.mpg.de/

ExaQT needs to be downloaded manually from the website.
Expected format: JSON files with questions and answers.
"""

from typing import Dict, List, Any
import json
from pathlib import Path
from .base import BasePreprocessor


class ExaQTPreprocessor(BasePreprocessor):
    """Preprocessor for ExaQT dataset."""

    @property
    def dataset_name(self) -> str:
        return "exaqt"

    def load_raw_data(self) -> List[Dict[str, Any]]:
        """
        Load ExaQT dataset from local files.

        ExaQT should be downloaded manually and placed in the raw data directory.
        The dataset typically comes as JSON files.
        """
        all_data = []

        # Check for common file patterns
        data_path = Path(self.raw_data_path)

        # Look for JSON files
        json_files = list(data_path.glob("*.json")) + list(data_path.glob("**/*.json"))

        if not json_files:
            print(f"Warning: No JSON files found in {data_path}")
            print("Please download ExaQT dataset manually from https://exaqt.mpi-inf.mpg.de/")
            return []

        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                    # Handle different JSON structures
                    if isinstance(data, list):
                        all_data.extend(data)
                    elif isinstance(data, dict):
                        # If it's a dict with a 'questions' or 'data' key
                        if 'questions' in data:
                            all_data.extend(data['questions'])
                        elif 'data' in data:
                            all_data.extend(data['data'])
                        else:
                            all_data.append(data)
            except Exception as e:
                print(f"Warning: Failed to load {json_file}: {e}")
                continue

        return all_data

    def process_example(self, example: Dict[str, Any], index: int) -> Dict[str, Any]:
        """
        Process an ExaQT example.

        ExaQT focuses on temporal questions with explicit time expressions.
        """
        # Extract question
        question = example.get('question', example.get('Question', '')).strip()
        if not question:
            return None

        # Extract and normalize answers
        answer = example.get('answer', example.get('Answer', example.get('answers', '')))
        answers = self._normalize_answer(answer)

        if not answers or not answers[0]:
            return None

        # Create unified format
        return {
            "id": f"exaqt_{index}",
            "dataset": self.dataset_name,
            "question": question,
            "answers": answers,
            "metadata": {
                "original_data": example,
                "temporal_expression": example.get('temporal_expression', None),
                "question_type": example.get('type', None),
                "source": "ExaQT",
            }
        }
