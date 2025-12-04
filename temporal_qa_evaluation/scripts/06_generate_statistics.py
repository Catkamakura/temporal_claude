"""
Script to generate statistics and visualizations from judged results.
"""

import os
import sys
from pathlib import Path
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.statistics import StatisticsAnalyzer


def main():
    """Main function to generate statistics."""
    # Get project root
    project_root = Path(__file__).parent.parent

    # Load config
    config_path = project_root / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    judgements_dir = project_root / config['output']['judgements']
    statistics_dir = project_root / config['output']['statistics']

    print("=" * 60)
    print("Statistics and Analysis Generation")
    print("=" * 60)
    print()

    # Find judged result files
    judged_files = list(judgements_dir.glob("judged_*.jsonl"))

    if not judged_files:
        print(f"✗ No judged result files found in {judgements_dir}")
        print("Please run 05_judge_responses.py first")
        return

    print(f"Found {len(judged_files)} judged result file(s):")
    for i, file in enumerate(judged_files, 1):
        print(f"  {i}. {file.name}")
    print()

    # Ask user which file to analyze
    if len(judged_files) == 1:
        selected_file = judged_files[0]
        print(f"Analyzing: {selected_file.name}")
    else:
        print("Options:")
        print("1. Analyze all files separately")
        print("2. Select specific file")

        choice = input("\nEnter your choice (1/2): ").strip()

        if choice == "2":
            file_idx = int(input(f"Enter file number (1-{len(judged_files)}): ").strip()) - 1
            if 0 <= file_idx < len(judged_files):
                selected_file = judged_files[file_idx]
                print(f"Analyzing: {selected_file.name}")
            else:
                print("✗ Invalid file number")
                return
        else:
            # Analyze all files
            for judged_file in judged_files:
                file_stats_dir = statistics_dir / judged_file.stem
                print(f"\n{'=' * 60}")
                print(f"Analyzing: {judged_file.name}")
                print(f"{'=' * 60}")

                analyzer = StatisticsAnalyzer(str(file_stats_dir))

                try:
                    analyzer.analyze_all(str(judged_file), generate_plots=True)
                except Exception as e:
                    print(f"✗ Failed to analyze {judged_file.name}: {e}")
                    import traceback
                    traceback.print_exc()

            print("\n✓ All analyses complete!")
            print(f"\nResults saved to: {statistics_dir}")
            return

    # Single file analysis
    analyzer = StatisticsAnalyzer(str(statistics_dir))

    try:
        analyzer.analyze_all(str(selected_file), generate_plots=True)
        print("\n✓ Analysis complete!")
        print(f"\nResults saved to: {statistics_dir}")

    except Exception as e:
        print(f"\n✗ Failed to generate statistics: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
