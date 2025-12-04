"""
Preprocessor for FAITH dataset.
https://faith.mpi-inf.mpg.de/

FAITH (Faithful AI for Temporal and Historical QA) needs to be downloaded manually.
Expected format: JSON/JSONL files with questions and temporal information.
"""

from typing import Dict, List, Any
import json
import jsonlines
from pathlib import Path
from .base import BasePreprocessor


class FAITHPreprocessor(BasePreprocessor):
    """Preprocessor for FAITH dataset."""

    @property
    def dataset_name(self) -> str:
        return "faith"

    def load_raw_data(self) -> List[Dict[str, Any]]:
        """
        Load FAITH dataset from local files.

        FAITH should be downloaded manually and placed in the raw data directory.
        """
        all_data = []
        data_path = Path(self.raw_data_path)

        # Look for JSONL files first (common format)
        jsonl_files = list(data_path.glob("*.jsonl")) + list(data_path.glob("**/*.jsonl"))

        for jsonl_file in jsonl_files:
            try:
                with jsonlines.open(jsonl_file, 'r') as reader:
                    all_data.extend(list(reader))
            except Exception as e:
                print(f"Warning: Failed to load {jsonl_file}: {e}")
                continue

        # Also check for JSON files
        json_files = list(data_path.glob("*.json")) + list(data_path.glob("**/*.json"))

        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                    if isinstance(data, list):
                        all_data.extend(data)
                    elif isinstance(data, dict):
                        if 'questions' in data:
                            all_data.extend(data['questions'])
                        elif 'data' in data:
                            all_data.extend(data['data'])
                        else:
                            all_data.append(data)
            except Exception as e:
                print(f"Warning: Failed to load {json_file}: {e}")
                continue

        if not all_data:
            print(f"Warning: No data files found in {data_path}")
            print("Please download FAITH dataset manually from https://faith.mpi-inf.mpg.de/")

        return all_data

    def process_example(self, example: Dict[str, Any], index: int) -> Dict[str, Any]:
        """
        Process a FAITH example.

        FAITH focuses on temporal and historical questions with verification.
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
            "id": f"faith_{index}",
            "dataset": self.dataset_name,
            "question": question,
            "answers": answers,
            "metadata": {
                "original_data": example,
                "temporal_scope": example.get('temporal_scope', None),
                "verification": example.get('verification', None),
                "source": "FAITH",
            }
        }
