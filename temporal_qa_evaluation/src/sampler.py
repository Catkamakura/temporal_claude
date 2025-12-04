"""Dataset sampler and merger

Randomly samples questions from each processed dataset and merges them into a unified dataset.
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any
from collections import defaultdict


class DatasetSampler:
    """Sample and merge datasets"""

    def __init__(self, seed: int = 42):
        """
        Initialize the sampler

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        random.seed(seed)

    def load_processed_dataset(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Load a processed dataset from JSONL file

        Args:
            file_path: Path to the processed JSONL file

        Returns:
            List of QA pairs
        """
        data = []
        file_path = Path(file_path)

        if not file_path.exists():
            print(f"Warning: File not found: {file_path}")
            return data

        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    item = json.loads(line.strip())
                    data.append(item)
                except json.JSONDecodeError as e:
                    print(f"Error decoding JSON at line {line_num} in {file_path}: {e}")
                    continue

        print(f"Loaded {len(data)} items from {file_path.name}")
        return data

    def sample_dataset(self, data: List[Dict[str, Any]], sample_size: int) -> List[Dict[str, Any]]:
        """
        Randomly sample items from a dataset

        Args:
            data: List of QA pairs
            sample_size: Number of items to sample

        Returns:
            Sampled list of QA pairs
        """
        if len(data) <= sample_size:
            print(f"Dataset has {len(data)} items, returning all (requested {sample_size})")
            return data.copy()

        sampled = random.sample(data, sample_size)
        print(f"Sampled {len(sampled)} items from {len(data)} total items")
        return sampled

    def merge_datasets(
        self,
        processed_dir: str,
        output_path: str,
        sample_sizes: Dict[str, int] = None,
        default_sample_size: int = 50
    ) -> Dict[str, Any]:
        """
        Merge multiple processed datasets into a single unified dataset

        Args:
            processed_dir: Directory containing processed JSONL files
            output_path: Path to save the merged dataset
            sample_sizes: Dictionary mapping dataset names to sample sizes
                         e.g., {"TimeQA": 100, "MultiTQ": 50}
            default_sample_size: Default sample size if not specified in sample_sizes

        Returns:
            Statistics about the merged dataset
        """
        processed_dir = Path(processed_dir)
        sample_sizes = sample_sizes or {}

        merged_data = []
        stats = defaultdict(int)

        # Find all processed JSONL files
        jsonl_files = list(processed_dir.glob("*.jsonl"))

        if not jsonl_files:
            raise FileNotFoundError(f"No JSONL files found in {processed_dir}")

        print(f"\nFound {len(jsonl_files)} processed datasets")
        print("=" * 60)

        for jsonl_file in sorted(jsonl_files):
            dataset_name = jsonl_file.stem  # e.g., "timeqa" from "timeqa.jsonl"

            # Load dataset
            data = self.load_processed_dataset(str(jsonl_file))

            if not data:
                print(f"Skipping empty dataset: {dataset_name}")
                continue

            # Determine sample size
            sample_size = sample_sizes.get(dataset_name, default_sample_size)

            # Sample data
            print(f"\nSampling {dataset_name}:")
            sampled_data = self.sample_dataset(data, sample_size)

            # Add to merged dataset
            merged_data.extend(sampled_data)

            # Update statistics
            stats[f"{dataset_name}_total"] = len(data)
            stats[f"{dataset_name}_sampled"] = len(sampled_data)
            stats["total_sampled"] += len(sampled_data)

        # Shuffle the merged dataset
        random.shuffle(merged_data)

        # Add unique IDs to each item
        for idx, item in enumerate(merged_data):
            item["id"] = f"Q{idx:05d}"

        # Save merged dataset
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            for item in merged_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        print("\n" + "=" * 60)
        print(f"✓ Merged dataset saved to {output_path}")
        print(f"Total questions: {len(merged_data)}")
        print("\nDataset breakdown:")
        for key, value in sorted(stats.items()):
            if not key.startswith("total"):
                print(f"  {key}: {value}")

        # Save statistics
        stats_output = output_path.parent / f"{output_path.stem}_stats.json"
        with open(stats_output, 'w', encoding='utf-8') as f:
            json.dump(dict(stats), f, indent=2)
        print(f"\nStatistics saved to {stats_output}")

        return dict(stats)


def main():
    """Main function for command-line usage"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Sample and merge temporal QA datasets"
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Directory containing processed JSONL files"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/sampled/merged_dataset.jsonl",
        help="Output path for merged dataset"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50,
        help="Default sample size per dataset"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--custom-sizes",
        type=str,
        help="Custom sample sizes as JSON string, e.g., '{\"timeqa\": 100, \"multitq\": 75}'"
    )

    args = parser.parse_args()

    # Parse custom sizes if provided
    custom_sizes = {}
    if args.custom_sizes:
        custom_sizes = json.loads(args.custom_sizes)

    # Create sampler and merge
    sampler = DatasetSampler(seed=args.seed)
    sampler.merge_datasets(
        processed_dir=args.processed_dir,
        output_path=args.output,
        sample_sizes=custom_sizes,
        default_sample_size=args.sample_size
    )


if __name__ == "__main__":
    main()
