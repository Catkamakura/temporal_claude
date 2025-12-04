"""
Sampling and dataset unification module.

This module handles random sampling from processed datasets and combines them
into a unified dataset for evaluation.
"""

import random
from pathlib import Path
from typing import List, Dict, Any
import jsonlines
import json


class DatasetSampler:
    """Sample and unify multiple processed datasets."""

    def __init__(self, processed_data_dir: str, output_path: str, random_seed: int = 42):
        """
        Initialize the sampler.

        Args:
            processed_data_dir: Directory containing processed JSONL files
            output_path: Path where unified dataset will be saved
            random_seed: Random seed for reproducibility
        """
        self.processed_data_dir = Path(processed_data_dir)
        self.output_path = Path(output_path)
        self.random_seed = random_seed
        random.seed(random_seed)

    def load_processed_dataset(self, dataset_path: Path) -> List[Dict[str, Any]]:
        """Load a processed dataset from JSONL file."""
        data = []
        try:
            with jsonlines.open(dataset_path, 'r') as reader:
                data = list(reader)
        except Exception as e:
            print(f"Warning: Failed to load {dataset_path}: {e}")
        return data

    def sample_dataset(
        self,
        dataset_name: str,
        num_samples: int,
        stratified: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Sample examples from a specific dataset.

        Args:
            dataset_name: Name of the dataset
            num_samples: Number of samples to draw
            stratified: Whether to use stratified sampling (if metadata available)

        Returns:
            List of sampled examples
        """
        dataset_path = self.processed_data_dir / f"{dataset_name}.jsonl"

        if not dataset_path.exists():
            print(f"Warning: Dataset file not found: {dataset_path}")
            return []

        # Load all data
        all_data = self.load_processed_dataset(dataset_path)

        if not all_data:
            print(f"Warning: No data loaded from {dataset_name}")
            return []

        # Sample
        num_samples = min(num_samples, len(all_data))

        if stratified and 'metadata' in all_data[0]:
            # Try to stratify by question type or other metadata
            sampled = self._stratified_sample(all_data, num_samples)
        else:
            # Simple random sampling
            sampled = random.sample(all_data, num_samples)

        print(f"Sampled {len(sampled)} examples from {dataset_name}")
        return sampled

    def _stratified_sample(
        self,
        data: List[Dict[str, Any]],
        num_samples: int
    ) -> List[Dict[str, Any]]:
        """
        Perform stratified sampling based on metadata.

        Args:
            data: Full dataset
            num_samples: Number of samples to draw

        Returns:
            Stratified sample
        """
        # Group by question type if available
        strata = {}
        for example in data:
            metadata = example.get('metadata', {})
            qtype = metadata.get('question_type', metadata.get('type', 'unknown'))
            if qtype not in strata:
                strata[qtype] = []
            strata[qtype].append(example)

        # Calculate samples per stratum
        sampled = []
        samples_per_stratum = max(1, num_samples // len(strata))

        for stratum_name, stratum_data in strata.items():
            n = min(samples_per_stratum, len(stratum_data))
            sampled.extend(random.sample(stratum_data, n))

        # If we haven't reached num_samples, randomly sample the rest
        if len(sampled) < num_samples:
            remaining = [ex for ex in data if ex not in sampled]
            additional = random.sample(remaining, min(num_samples - len(sampled), len(remaining)))
            sampled.extend(additional)

        # If we have too many, trim
        if len(sampled) > num_samples:
            sampled = random.sample(sampled, num_samples)

        return sampled

    def create_unified_dataset(
        self,
        dataset_configs: Dict[str, int],
        shuffle: bool = True
    ) -> int:
        """
        Create a unified dataset by sampling from multiple datasets.

        Args:
            dataset_configs: Dict mapping dataset names to number of samples
            shuffle: Whether to shuffle the final unified dataset

        Returns:
            Total number of examples in unified dataset
        """
        print("Creating unified dataset...")

        unified_data = []

        for dataset_name, num_samples in dataset_configs.items():
            if num_samples > 0:
                samples = self.sample_dataset(dataset_name, num_samples)
                unified_data.extend(samples)

        # Shuffle if requested
        if shuffle:
            random.shuffle(unified_data)

        # Add unified dataset index
        for idx, example in enumerate(unified_data):
            example['unified_id'] = idx

        # Save unified dataset
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with jsonlines.open(self.output_path, mode='w') as writer:
            writer.write_all(unified_data)

        print(f"Unified dataset saved to {self.output_path}")
        print(f"Total examples: {len(unified_data)}")

        # Print statistics
        self._print_statistics(unified_data)

        return len(unified_data)

    def _print_statistics(self, data: List[Dict[str, Any]]):
        """Print statistics about the unified dataset."""
        print("\n=== Dataset Statistics ===")

        # Count by dataset
        dataset_counts = {}
        for example in data:
            dataset = example.get('dataset', 'unknown')
            dataset_counts[dataset] = dataset_counts.get(dataset, 0) + 1

        print("\nExamples per dataset:")
        for dataset, count in sorted(dataset_counts.items()):
            print(f"  {dataset}: {count}")

        # Average answer length
        answer_lengths = [len(ex.get('answers', [])) for ex in data]
        avg_answers = sum(answer_lengths) / len(answer_lengths) if answer_lengths else 0
        print(f"\nAverage number of answers per question: {avg_answers:.2f}")

        # Questions with multiple answers
        multi_answer = sum(1 for ex in data if len(ex.get('answers', [])) > 1)
        print(f"Questions with multiple answers: {multi_answer} ({100*multi_answer/len(data):.1f}%)")

        print("========================\n")


def load_unified_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    """
    Load a unified dataset from JSONL file.

    Args:
        dataset_path: Path to unified dataset JSONL file

    Returns:
        List of examples
    """
    with jsonlines.open(dataset_path, 'r') as reader:
        return list(reader)
