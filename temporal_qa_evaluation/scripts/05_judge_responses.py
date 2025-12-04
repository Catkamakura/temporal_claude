"""
Script to judge LLM responses using LLM-as-judge.
"""

import os
import sys
from pathlib import Path
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.judge import LLMJudge


def main():
    """Main function to judge responses."""
    # Get project root
    project_root = Path(__file__).parent.parent

    # Load config and prompts
    config_path = project_root / "config" / "config.yaml"
    prompts_path = project_root / "config" / "prompts.json"

    print("=" * 60)
    print("LLM-as-Judge Evaluation")
    print("=" * 60)
    print()

    # Initialize judge
    judge = LLMJudge(str(config_path), str(prompts_path))

    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    responses_dir = project_root / config['output']['responses']
    judgements_dir = project_root / config['output']['judgements']

    # Find response files
    response_files = list(responses_dir.glob("*.jsonl"))

    if not response_files:
        print(f"✗ No response files found in {responses_dir}")
        print("Please run 04_run_llm_evaluation.py first")
        return

    print(f"Found {len(response_files)} response file(s):")
    for i, file in enumerate(response_files, 1):
        print(f"  {i}. {file.name}")
    print()

    # Ask user which files to judge
    print("Options:")
    print("1. Judge all files")
    print("2. Select specific file(s)")

    choice = input("\nEnter your choice (1/2): ").strip()

    files_to_judge = []

    if choice == "2":
        selected = input("Enter file numbers (comma-separated, e.g., 1,2): ").strip()
        indices = [int(x.strip()) - 1 for x in selected.split(',')]
        files_to_judge = [response_files[i] for i in indices if 0 <= i < len(response_files)]
    else:
        files_to_judge = response_files

    if not files_to_judge:
        print("✗ No files selected")
        return

    # Select judgment prompt template
    print("\nSelect judgment template:")
    print("1. strict_judge (all-or-nothing)")
    print("2. lenient_judge (allow reasonable variations)")

    template_choice = input("Enter choice (1/2, default=1): ").strip() or "1"

    if template_choice == "2":
        judge_template = "judge_lenient"
    else:
        judge_template = "judge_strict"

    print(f"\nUsing template: {judge_template}")
    print()

    # Judge each file
    for response_file in files_to_judge:
        print(f"\n{'=' * 60}")
        print(f"Judging: {response_file.name}")
        print(f"{'=' * 60}")

        output_file = judgements_dir / f"judged_{response_file.name}"

        try:
            judge.judge_responses(
                input_path=str(response_file),
                output_path=str(output_file),
                prompt_template=judge_template
            )
        except Exception as e:
            print(f"✗ Failed to judge {response_file.name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n✓ Judgment complete!")
    print("\nNext step: Run 06_generate_statistics.py")


if __name__ == "__main__":
    main()
