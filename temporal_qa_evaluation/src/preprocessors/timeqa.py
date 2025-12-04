"""TimeQA dataset preprocessor

Dataset: https://huggingface.co/datasets/hugosousa/TimeQA
"""

from typing import Any, Dict, List
from datasets import load_dataset
from . import BasePreprocessor


class TimeQAPreprocessor(BasePreprocessor):
    """Preprocessor for TimeQA dataset"""

    def __init__(self):
        super().__init__("TimeQA")

    def load_dataset(self, data_path: str = None) -> Any:
        """
        Load TimeQA dataset from HuggingFace

        Args:
            data_path: Not used for HuggingFace datasets, but kept for interface consistency
        """
        try:
            # Load from HuggingFace
            dataset = load_dataset("hugosousa/TimeQA", trust_remote_code=True)
            return dataset
        except Exception as e:
            print(f"Error loading TimeQA: {e}")
            print("Attempting to load from local path if provided...")
            if data_path:
                dataset = load_dataset("json", data_files=data_path)
                return dataset
            raise

    def extract_qa_pairs(self, dataset: Any) -> List[Dict[str, Any]]:
        """
        Extract QA pairs from TimeQA dataset

        TimeQA typically has fields like:
        - question: the question text
        - answer: the answer(s)
        - temporal_signal: temporal information
        """
        qa_pairs = []

        # TimeQA might have different splits (train, validation, test)
        # We'll process all available splits
        for split_name in dataset.keys():
            print(f"Processing split: {split_name}")
            split_data = dataset[split_name]

            for idx, item in enumerate(split_data):
                try:
                    # Extract question
                    question = item.get('question', item.get('Question', ''))

                    # Extract answer(s)
                    answer = item.get('answer', item.get('Answer', item.get('answers', '')))

                    # Skip if question or answer is empty
                    if not question or not answer:
                        continue

                    # Prepare metadata
                    metadata = {
                        "original_index": idx,
                        "split": split_name,
                        "temporal_signal": item.get('temporal_signal', item.get('Temporal_signal', '')),
                        "source": item.get('source', ''),
                        "question_type": item.get('question_type', ''),
                    }

                    # Add any other fields that exist
                    for key, value in item.items():
                        if key not in ['question', 'Question', 'answer', 'Answer', 'answers'] and key not in metadata:
                            metadata[key] = value

                    unified_item = self.to_unified_format(question, answer, metadata)
                    qa_pairs.append(unified_item)

                except Exception as e:
                    print(f"Error processing item {idx} in split {split_name}: {e}")
                    continue

        print(f"Extracted {len(qa_pairs)} QA pairs from TimeQA")
        return qa_pairs


if __name__ == "__main__":
    # For testing the preprocessor
    import sys
    from pathlib import Path

    preprocessor = TimeQAPreprocessor()
    output_path = Path(__file__).parent.parent.parent / "data" / "processed" / "timeqa.jsonl"
    preprocessor.process(None, str(output_path))
