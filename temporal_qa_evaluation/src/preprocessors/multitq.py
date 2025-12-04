"""MultiTQ dataset preprocessor

Dataset: https://huggingface.co/datasets/chenziyang/MultiTQ
"""

from typing import Any, Dict, List
from datasets import load_dataset
from . import BasePreprocessor


class MultiTQPreprocessor(BasePreprocessor):
    """Preprocessor for MultiTQ dataset"""

    def __init__(self):
        super().__init__("MultiTQ")

    def load_dataset(self, data_path: str = None) -> Any:
        """
        Load MultiTQ dataset from HuggingFace

        Args:
            data_path: Not used for HuggingFace datasets, but kept for interface consistency
        """
        try:
            # Load from HuggingFace
            dataset = load_dataset("chenziyang/MultiTQ", trust_remote_code=True)
            return dataset
        except Exception as e:
            print(f"Error loading MultiTQ: {e}")
            print("Attempting to load from local path if provided...")
            if data_path:
                dataset = load_dataset("json", data_files=data_path)
                return dataset
            raise

    def extract_qa_pairs(self, dataset: Any) -> List[Dict[str, Any]]:
        """
        Extract QA pairs from MultiTQ dataset

        MultiTQ typically has fields like:
        - question: the question text
        - answer: the answer(s)
        - temporal_expression: temporal information
        - context: supporting context (we'll ignore this for closed-book setting)
        """
        qa_pairs = []

        # Process all available splits
        for split_name in dataset.keys():
            print(f"Processing split: {split_name}")
            split_data = dataset[split_name]

            for idx, item in enumerate(split_data):
                try:
                    # Extract question
                    question = item.get('question', item.get('Question', ''))

                    # Extract answer(s)
                    # MultiTQ might have multiple answer formats
                    answer = item.get('answer', item.get('Answer', item.get('answers', '')))

                    # Skip if question or answer is empty
                    if not question or not answer:
                        continue

                    # Prepare metadata (excluding context for closed-book setting)
                    metadata = {
                        "original_index": idx,
                        "split": split_name,
                        "temporal_expression": item.get('temporal_expression', ''),
                        "question_id": item.get('id', item.get('question_id', '')),
                        "question_type": item.get('question_type', ''),
                        "difficulty": item.get('difficulty', ''),
                    }

                    # Add any other fields except context
                    for key, value in item.items():
                        if key not in ['question', 'Question', 'answer', 'Answer', 'answers', 'context', 'Context'] and key not in metadata:
                            if not isinstance(value, (list, dict)) or len(str(value)) < 500:  # Skip large fields
                                metadata[key] = value

                    unified_item = self.to_unified_format(question, answer, metadata)
                    qa_pairs.append(unified_item)

                except Exception as e:
                    print(f"Error processing item {idx} in split {split_name}: {e}")
                    continue

        print(f"Extracted {len(qa_pairs)} QA pairs from MultiTQ")
        return qa_pairs


if __name__ == "__main__":
    # For testing the preprocessor
    from pathlib import Path

    preprocessor = MultiTQPreprocessor()
    output_path = Path(__file__).parent.parent.parent / "data" / "processed" / "multitq.jsonl"
    preprocessor.process(None, str(output_path))
