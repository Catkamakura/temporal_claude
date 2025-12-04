"""
Script to create unified dataset by sampling from processed datasets.
"""

import os
import sys
from pathlib import Path
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.sampling import DatasetSampler


def main():
    """Main function to create unified dataset."""
    # Get project root
    project_root = Path(__file__).parent.parent

    # Load config
    config_path = project_root / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Get paths
    processed_data_dir = project_root / "data" / "processed"
    unified_output = project_root / config['output']['unified_dataset']

    # Get sampling configuration
    samples_per_dataset = config['sampling']['samples_per_dataset']
    random_seed = config['sampling']['random_seed']

    print("=" * 60)
    print("Creating Unified Temporal QA Dataset")
    print("=" * 60)
    print(f"Samples per dataset: {samples_per_dataset}")
    print(f"Random seed: {random_seed}")
    print()

    # Initialize sampler
    sampler = DatasetSampler(
        processed_data_dir=str(processed_data_dir),
        output_path=str(unified_output),
        random_seed=random_seed
    )

    # Define datasets to sample from
    datasets = config.get('datasets', {})
    dataset_configs = {}

    for dataset_name, dataset_config in datasets.items():
        if dataset_config.get('enabled', True):
            dataset_configs[dataset_name] = samples_per_dataset

    print("Datasets to include:")
    for name, count in dataset_configs.items():
        print(f"  - {name}: {count} samples")
    print()

    # Create unified dataset
    try:
        total_examples = sampler.create_unified_dataset(
            dataset_configs=dataset_configs,
            shuffle=True
        )

        print(f"\n✓ Unified dataset created successfully!")
        print(f"Total examples: {total_examples}")
        print(f"Saved to: {unified_output}")
        print("\nNext step: Run 04_run_llm_evaluation.py")

    except Exception as e:
        print(f"\n✗ Failed to create unified dataset: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
