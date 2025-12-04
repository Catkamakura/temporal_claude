"""
Script to download all temporal QA datasets.

This script downloads datasets from HuggingFace and provides instructions
for manually downloading datasets that require it (ExaQT, FAITH).
"""

import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_dataset


def download_huggingface_datasets(data_dir: Path):
    """Download datasets available on HuggingFace."""

    print("=" * 60)
    print("Downloading HuggingFace Datasets")
    print("=" * 60)

    # TimeQA
    print("\n1. Downloading TimeQA...")
    try:
        dataset = load_dataset("hugosousa/TimeQA", trust_remote_code=True)
        timeqa_dir = data_dir / "timeqa"
        timeqa_dir.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(timeqa_dir))
        print("   ✓ TimeQA downloaded successfully")
    except Exception as e:
        print(f"   ✗ Failed to download TimeQA: {e}")

    # MultiTQ
    print("\n2. Downloading MultiTQ...")
    try:
        dataset = load_dataset("chenziyang/MultiTQ", trust_remote_code=True)
        multitq_dir = data_dir / "multitq"
        multitq_dir.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(multitq_dir))
        print("   ✓ MultiTQ downloaded successfully")
    except Exception as e:
        print(f"   ✗ Failed to download MultiTQ: {e}")

    # NewsQA
    print("\n3. Downloading NewsQA...")
    try:
        dataset = load_dataset("gabrieltorresgamez/newsqa", trust_remote_code=True)
        newsqa_dir = data_dir / "newsqa"
        newsqa_dir.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(newsqa_dir))
        print("   ✓ NewsQA downloaded successfully")
    except Exception as e:
        print(f"   ✗ Failed to download NewsQA: {e}")
        print("   Trying alternative NewsQA source...")
        try:
            dataset = load_dataset("newsqa", trust_remote_code=True)
            dataset.save_to_disk(str(newsqa_dir))
            print("   ✓ NewsQA downloaded successfully (alternative source)")
        except Exception as e2:
            print(f"   ✗ Failed to download NewsQA from alternative source: {e2}")


def print_manual_download_instructions(data_dir: Path):
    """Print instructions for manually downloading datasets."""

    print("\n\n" + "=" * 60)
    print("Manual Download Required")
    print("=" * 60)

    print("\nSome datasets need to be downloaded manually:")

    # ExaQT
    print("\n4. ExaQT Dataset")
    print("   URL: https://exaqt.mpi-inf.mpg.de/")
    print("   Steps:")
    print("   1. Visit the website and download the dataset")
    print(f"   2. Extract the files to: {data_dir / 'exaqt'}")
    print("   3. Ensure JSON files are in the directory")

    # FAITH
    print("\n5. FAITH Dataset")
    print("   URL: https://faith.mpi-inf.mpg.de/")
    print("   Steps:")
    print("   1. Visit the website and download the dataset")
    print(f"   2. Extract the files to: {data_dir / 'faith'}")
    print("   3. Ensure JSON/JSONL files are in the directory")

    print("\n" + "=" * 60)

    # Create placeholder directories
    (data_dir / "exaqt").mkdir(parents=True, exist_ok=True)
    (data_dir / "faith").mkdir(parents=True, exist_ok=True)

    print(f"\nPlaceholder directories created at:")
    print(f"  - {data_dir / 'exaqt'}")
    print(f"  - {data_dir / 'faith'}")
    print("\nPlease download and place the datasets in these directories.")


def main():
    """Main function."""
    # Get project root
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data" / "raw"

    print("Temporal QA Dataset Downloader")
    print("=" * 60)
    print(f"Data directory: {data_dir}")
    print()

    # Create data directory
    data_dir.mkdir(parents=True, exist_ok=True)

    # Download HuggingFace datasets
    download_huggingface_datasets(data_dir)

    # Print manual download instructions
    print_manual_download_instructions(data_dir)

    print("\n✓ Dataset download process complete!")
    print("\nNext step: Run 02_preprocess_datasets.py after downloading manual datasets")


if __name__ == "__main__":
    main()
