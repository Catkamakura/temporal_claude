"""
Script to preprocess all downloaded datasets into unified format.
"""

import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import (
    TimeQAPreprocessor,
    MultiTQPreprocessor,
    NewsQAPreprocessor,
    ExaQTPreprocessor,
    FAITHPreprocessor
)


def main():
    """Main preprocessing function."""
    # Get project root
    project_root = Path(__file__).parent.parent
    raw_data_dir = project_root / "data" / "raw"
    processed_data_dir = project_root / "data" / "processed"

    # Create processed data directory
    processed_data_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Temporal QA Dataset Preprocessing")
    print("=" * 60)
    print(f"Raw data directory: {raw_data_dir}")
    print(f"Processed data directory: {processed_data_dir}")
    print()

    # Define preprocessors
    preprocessors = [
        ("TimeQA", TimeQAPreprocessor(
            raw_data_dir / "timeqa",
            processed_data_dir / "timeqa.jsonl"
        )),
        ("MultiTQ", MultiTQPreprocessor(
            raw_data_dir / "multitq",
            processed_data_dir / "multitq.jsonl"
        )),
        ("NewsQA", NewsQAPreprocessor(
            raw_data_dir / "newsqa",
            processed_data_dir / "newsqa.jsonl"
        )),
        ("ExaQT", ExaQTPreprocessor(
            raw_data_dir / "exaqt",
            processed_data_dir / "exaqt.jsonl"
        )),
        ("FAITH", FAITHPreprocessor(
            raw_data_dir / "faith",
            processed_data_dir / "faith.jsonl"
        )),
    ]

    # Process each dataset
    results = {}

    for dataset_name, preprocessor in preprocessors:
        print(f"\n{'=' * 60}")
        print(f"Processing {dataset_name}")
        print(f"{'=' * 60}")

        try:
            num_processed = preprocessor.preprocess()
            results[dataset_name] = {
                "success": True,
                "count": num_processed
            }
        except Exception as e:
            print(f"✗ Failed to process {dataset_name}: {e}")
            results[dataset_name] = {
                "success": False,
                "error": str(e)
            }

    # Print summary
    print("\n\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)

    for dataset_name, result in results.items():
        if result["success"]:
            print(f"✓ {dataset_name}: {result['count']} examples processed")
        else:
            print(f"✗ {dataset_name}: Failed - {result.get('error', 'Unknown error')}")

    print("\n✓ Preprocessing complete!")
    print("\nNext step: Run 03_create_unified_dataset.py")


if __name__ == "__main__":
    main()
