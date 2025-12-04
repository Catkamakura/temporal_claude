"""FAITH dataset preprocessor

Dataset: https://faith.mpi-inf.mpg.de/
FAITH (Faithful AI for Temporal and Historical Information)

Note: This dataset needs to be manually downloaded from the website.
Place the downloaded files in data/raw/faith/
"""

from typing import Any, Dict, List
import json
from pathlib import Path
from . import BasePreprocessor


class FAITHPreprocessor(BasePreprocessor):
    """Preprocessor for FAITH dataset"""

    def __init__(self):
        super().__init__("FAITH")

    def load_dataset(self, data_path: str) -> Any:
        """
        Load FAITH dataset from local files

        Args:
            data_path: Path to the FAITH dataset file or directory

        Expected format: JSON or JSONL file with QA pairs
        """
        data_path = Path(data_path)

        if not data_path.exists():
            raise FileNotFoundError(
                f"FAITH dataset not found at {data_path}. "
                f"Please download it from https://faith.mpi-inf.mpg.de/ "
                f"and place it in data/raw/faith/"
            )

        dataset = []

        if data_path.is_file():
            # Single file
            if data_path.suffix == '.jsonl':
                with open(data_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        dataset.append(json.loads(line))
            elif data_path.suffix == '.json':
                with open(data_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        dataset = data
                    elif isinstance(data, dict):
                        # Might have splits or nested structure
                        for split_name, split_data in data.items():
                            if isinstance(split_data, list):
                                for item in split_data:
                                    item['_split'] = split_name
                                    dataset.append(item)
        else:
            # Directory with multiple files
            for file_path in data_path.glob('*.json*'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    if file_path.suffix == '.jsonl':
                        for line in f:
                            item = json.loads(line)
                            item['_file'] = file_path.name
                            dataset.append(item)
                    else:
                        data = json.load(f)
                        if isinstance(data, list):
                            for item in data:
                                item['_file'] = file_path.name
                                dataset.append(item)
                        elif isinstance(data, dict) and 'data' in data:
                            # Handle nested structure
                            for item in data['data']:
                                item['_file'] = file_path.name
                                dataset.append(item)

        print(f"Loaded {len(dataset)} items from FAITH")
        return dataset

    def extract_qa_pairs(self, dataset: Any) -> List[Dict[str, Any]]:
        """
        Extract QA pairs from FAITH dataset

        FAITH focuses on temporal and historical information with fields like:
        - question: the temporal/historical question
        - answer: the answer(s)
        - temporal_info: temporal information
        - factual_claim: the factual claim being verified
        """
        qa_pairs = []

        for idx, item in enumerate(dataset):
            try:
                # Extract question
                question = item.get('question', item.get('Question', item.get('claim', '')))

                # Extract answer(s)
                answer = item.get('answer', item.get('Answer', item.get('answers', '')))

                # FAITH might have different answer formats
                if isinstance(answer, dict):
                    if 'value' in answer:
                        answer = answer['value']
                    elif 'text' in answer:
                        answer = answer['text']
                    elif 'label' in answer:
                        answer = answer['label']

                # Skip if question or answer is empty
                if not question or not answer:
                    continue

                # Prepare metadata
                metadata = {
                    "original_index": idx,
                    "temporal_info": item.get('temporal_info', item.get('time', '')),
                    "temporal_expression": item.get('temporal_expression', ''),
                    "factual_claim": item.get('factual_claim', item.get('claim', '')),
                    "question_type": item.get('type', item.get('question_type', '')),
                    "entities": item.get('entities', []),
                    "relations": item.get('relations', []),
                }

                # Add split/file information if available
                if '_split' in item:
                    metadata['split'] = item['_split']
                if '_file' in item:
                    metadata['file'] = item['_file']

                # Add other small fields
                for key, value in item.items():
                    if key not in ['question', 'Question', 'answer', 'Answer', 'answers',
                                   'claim', 'context', 'evidence', '_split', '_file'] and key not in metadata:
                        if not isinstance(value, (list, dict)) or len(str(value)) < 500:
                            metadata[key] = value

                unified_item = self.to_unified_format(question, answer, metadata)
                qa_pairs.append(unified_item)

            except Exception as e:
                print(f"Error processing item {idx}: {e}")
                continue

        print(f"Extracted {len(qa_pairs)} QA pairs from FAITH")
        return qa_pairs


if __name__ == "__main__":
    # For testing the preprocessor
    import sys

    if len(sys.argv) < 2:
        print("Usage: python faith.py <path_to_faith_data>")
        print("Example: python faith.py ../../data/raw/faith/")
        sys.exit(1)

    preprocessor = FAITHPreprocessor()
    input_path = sys.argv[1]
    output_path = Path(__file__).parent.parent.parent / "data" / "processed" / "faith.jsonl"
    preprocessor.process(input_path, str(output_path))
