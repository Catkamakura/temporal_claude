"""ExaQT dataset preprocessor

Dataset: https://exaqt.mpi-inf.mpg.de/
ExaQT (Explainable Question Answering over Temporal Knowledge Graphs)

Note: This dataset needs to be manually downloaded from the website.
Place the downloaded files in data/raw/exaqt/
"""

from typing import Any, Dict, List
import json
from pathlib import Path
from . import BasePreprocessor


class ExaQTPreprocessor(BasePreprocessor):
    """Preprocessor for ExaQT dataset"""

    def __init__(self):
        super().__init__("ExaQT")

    def load_dataset(self, data_path: str) -> Any:
        """
        Load ExaQT dataset from local files

        Args:
            data_path: Path to the ExaQT dataset file or directory

        Expected format: JSON or JSONL file with QA pairs
        """
        data_path = Path(data_path)

        if not data_path.exists():
            raise FileNotFoundError(
                f"ExaQT dataset not found at {data_path}. "
                f"Please download it from https://exaqt.mpi-inf.mpg.de/ "
                f"and place it in data/raw/exaqt/"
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
                        # Might have splits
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

        print(f"Loaded {len(dataset)} items from ExaQT")
        return dataset

    def extract_qa_pairs(self, dataset: Any) -> List[Dict[str, Any]]:
        """
        Extract QA pairs from ExaQT dataset

        ExaQT typically has fields like:
        - question: the temporal question
        - answer: the answer(s)
        - temporal_constraint: temporal information
        - sparql: SPARQL query (for reference)
        """
        qa_pairs = []

        for idx, item in enumerate(dataset):
            try:
                # Extract question
                question = item.get('question', item.get('Question', item.get('query', '')))

                # Extract answer(s)
                answer = item.get('answer', item.get('Answer', item.get('answers', '')))

                # ExaQT answers might be in different formats
                if isinstance(answer, dict):
                    if 'value' in answer:
                        answer = answer['value']
                    elif 'text' in answer:
                        answer = answer['text']

                # Skip if question or answer is empty
                if not question or not answer:
                    continue

                # Prepare metadata
                metadata = {
                    "original_index": idx,
                    "temporal_constraint": item.get('temporal_constraint', ''),
                    "temporal_expression": item.get('temporal_expression', ''),
                    "question_type": item.get('type', item.get('question_type', '')),
                    "sparql": item.get('sparql', ''),
                    "entities": item.get('entities', []),
                }

                # Add split/file information if available
                if '_split' in item:
                    metadata['split'] = item['_split']
                if '_file' in item:
                    metadata['file'] = item['_file']

                # Add other small fields
                for key, value in item.items():
                    if key not in ['question', 'Question', 'answer', 'Answer', 'answers',
                                   'query', 'context', '_split', '_file'] and key not in metadata:
                        if not isinstance(value, (list, dict)) or len(str(value)) < 500:
                            metadata[key] = value

                unified_item = self.to_unified_format(question, answer, metadata)
                qa_pairs.append(unified_item)

            except Exception as e:
                print(f"Error processing item {idx}: {e}")
                continue

        print(f"Extracted {len(qa_pairs)} QA pairs from ExaQT")
        return qa_pairs


if __name__ == "__main__":
    # For testing the preprocessor
    import sys

    if len(sys.argv) < 2:
        print("Usage: python exaqt.py <path_to_exaqt_data>")
        print("Example: python exaqt.py ../../data/raw/exaqt/")
        sys.exit(1)

    preprocessor = ExaQTPreprocessor()
    input_path = sys.argv[1]
    output_path = Path(__file__).parent.parent.parent / "data" / "processed" / "exaqt.jsonl"
    preprocessor.process(input_path, str(output_path))
