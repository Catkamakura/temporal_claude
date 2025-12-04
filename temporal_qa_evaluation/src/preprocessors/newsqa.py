"""NewsQA dataset preprocessor

Dataset: https://huggingface.co/datasets/gabrieltorresgamez/newsqa
Note: Original NewsQA is not specifically temporal, but news-based QA
"""

from typing import Any, Dict, List
from datasets import load_dataset
from . import BasePreprocessor


class NewsQAPreprocessor(BasePreprocessor):
    """Preprocessor for NewsQA dataset"""

    def __init__(self):
        super().__init__("NewsQA")

    def load_dataset(self, data_path: str = None) -> Any:
        """
        Load NewsQA dataset from HuggingFace

        Args:
            data_path: Not used for HuggingFace datasets, but kept for interface consistency
        """
        try:
            # Load from HuggingFace
            dataset = load_dataset("gabrieltorresgamez/newsqa", trust_remote_code=True)
            return dataset
        except Exception as e:
            print(f"Error loading NewsQA: {e}")
            print("Attempting alternative loading methods...")
            try:
                # Try loading the original NewsQA dataset
                dataset = load_dataset("newsqa", trust_remote_code=True)
                return dataset
            except:
                if data_path:
                    dataset = load_dataset("json", data_files=data_path)
                    return dataset
                raise

    def extract_qa_pairs(self, dataset: Any) -> List[Dict[str, Any]]:
        """
        Extract QA pairs from NewsQA dataset

        NewsQA typically has fields like:
        - question: the question text
        - answer: the answer text or answer spans
        - story_text: the news article (we'll ignore for closed-book)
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
                    # NewsQA might have answer_char_ranges, we need the actual text
                    answer = None
                    if 'answer' in item:
                        answer = item['answer']
                    elif 'Answer' in item:
                        answer = item['Answer']
                    elif 'answers' in item:
                        answers_data = item['answers']
                        if isinstance(answers_data, dict):
                            answer = answers_data.get('text', answers_data.get('answer', ''))
                        else:
                            answer = answers_data
                    elif 'consensus' in item:
                        # Some versions have consensus answers
                        consensus = item['consensus']
                        if isinstance(consensus, dict):
                            answer = consensus.get('answer', '')

                    # Skip if question or answer is empty or None
                    if not question or not answer:
                        continue

                    # Skip if answer is marked as invalid
                    if isinstance(answer, str) and answer.lower() in ['none', 'null', 'n/a', '']:
                        continue

                    # Prepare metadata (excluding story_text for closed-book)
                    metadata = {
                        "original_index": idx,
                        "split": split_name,
                        "story_id": item.get('story_id', ''),
                        "question_id": item.get('question_id', item.get('id', '')),
                    }

                    # Add other small fields
                    for key, value in item.items():
                        if key not in ['question', 'Question', 'answer', 'Answer', 'answers',
                                       'story_text', 'context', 'text'] and key not in metadata:
                            if not isinstance(value, (list, dict)) or len(str(value)) < 500:
                                metadata[key] = value

                    unified_item = self.to_unified_format(question, answer, metadata)
                    qa_pairs.append(unified_item)

                except Exception as e:
                    print(f"Error processing item {idx} in split {split_name}: {e}")
                    continue

        print(f"Extracted {len(qa_pairs)} QA pairs from NewsQA")
        return qa_pairs


if __name__ == "__main__":
    # For testing the preprocessor
    from pathlib import Path

    preprocessor = NewsQAPreprocessor()
    output_path = Path(__file__).parent.parent.parent / "data" / "processed" / "newsqa.jsonl"
    preprocessor.process(None, str(output_path))
