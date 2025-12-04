"""
Example usage script demonstrating the full evaluation pipeline.

This script shows how to use the temporal QA evaluation framework programmatically.
"""

import sys
from pathlib import Path
import yaml
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessing import TimeQAPreprocessor
from src.sampling import DatasetSampler
from src.llm_processor import LLMProcessor
from src.judge import LLMJudge
from src.statistics import StatisticsAnalyzer


def example_full_pipeline():
    """
    Example: Run the complete evaluation pipeline programmatically.
    """
    print("=" * 60)
    print("EXAMPLE: Full Temporal QA Evaluation Pipeline")
    print("=" * 60)

    project_root = Path(__file__).parent

    # Load configuration
    config_path = project_root / "config" / "config.yaml"
    prompts_path = project_root / "config" / "prompts.json"

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Step 1: Preprocess a dataset
    print("\n1. Preprocessing TimeQA dataset...")
    preprocessor = TimeQAPreprocessor(
        raw_data_path=project_root / "data" / "raw" / "timeqa",
        output_path=project_root / "data" / "processed" / "timeqa.jsonl"
    )
    # num_processed = preprocessor.preprocess()  # Uncomment to actually run

    # Step 2: Create unified dataset
    print("\n2. Creating unified dataset...")
    sampler = DatasetSampler(
        processed_data_dir=project_root / "data" / "processed",
        output_path=project_root / "data" / "unified" / "example_dataset.jsonl",
        random_seed=42
    )
    # total = sampler.create_unified_dataset(
    #     dataset_configs={"timeqa": 10},  # Sample 10 questions
    #     shuffle=True
    # )  # Uncomment to actually run

    # Step 3: Run LLM evaluation
    print("\n3. Running LLM evaluation...")
    processor = LLMProcessor(str(config_path), str(prompts_path))
    # processor.process_dataset(
    #     input_path=str(project_root / "data" / "unified" / "example_dataset.jsonl"),
    #     output_path=str(project_root / "outputs" / "responses" / "example_responses.jsonl"),
    #     model_names=["gpt-4o-mini"],
    #     prompt_template="direct_answer",
    #     max_questions=10
    # )  # Uncomment to actually run

    # Step 4: Judge responses
    print("\n4. Judging responses...")
    judge = LLMJudge(str(config_path), str(prompts_path))
    # judge.judge_responses(
    #     input_path=str(project_root / "outputs" / "responses" / "example_responses.jsonl"),
    #     output_path=str(project_root / "outputs" / "judgements" / "example_judgements.jsonl"),
    #     prompt_template="judge_strict"
    # )  # Uncomment to actually run

    # Step 5: Generate statistics
    print("\n5. Generating statistics...")
    analyzer = StatisticsAnalyzer(str(project_root / "outputs" / "statistics" / "example"))
    # analyzer.analyze_all(
    #     str(project_root / "outputs" / "judgements" / "example_judgements.jsonl"),
    #     generate_plots=True
    # )  # Uncomment to actually run

    print("\n✓ Example pipeline complete!")
    print("\nNote: This example shows the structure. Uncomment the lines to actually run.")


def example_custom_evaluation():
    """
    Example: Custom evaluation with specific parameters.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Custom Evaluation")
    print("=" * 60)

    project_root = Path(__file__).parent

    # Load configuration
    config_path = project_root / "config" / "config.yaml"
    prompts_path = project_root / "config" / "prompts.json"

    # Initialize LLM processor
    processor = LLMProcessor(str(config_path), str(prompts_path))

    # Load a small dataset
    dataset_path = project_root / "data" / "unified" / "temporal_qa_unified.jsonl"

    if not dataset_path.exists():
        print("Dataset not found. Please run 03_create_unified_dataset.py first.")
        return

    # Load and limit to 5 questions for quick test
    with open(dataset_path, 'r') as f:
        dataset = [json.loads(line) for line in f][:5]

    print(f"\nLoaded {len(dataset)} questions")

    # Example: Test different prompts
    prompt_templates = ["direct_answer", "json_format", "concise_answer"]

    for prompt_template in prompt_templates:
        print(f"\nTesting prompt template: {prompt_template}")

        # Process with single model
        # results = processor.process_dataset(
        #     input_path=dataset_path,
        #     output_path=project_root / "outputs" / "responses" / f"test_{prompt_template}.jsonl",
        #     model_names=["gpt-4o-mini"],
        #     prompt_template=prompt_template,
        #     max_questions=5
        # )  # Uncomment to run

    print("\n✓ Custom evaluation example complete!")


def example_analyze_results():
    """
    Example: Analyze existing results programmatically.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Programmatic Result Analysis")
    print("=" * 60)

    project_root = Path(__file__).parent
    judgements_dir = project_root / "outputs" / "judgements"

    # Find judged results
    judged_files = list(judgements_dir.glob("judged_*.jsonl"))

    if not judged_files:
        print("No judged results found.")
        return

    print(f"Found {len(judged_files)} judged result file(s)")

    # Load first file
    with open(judged_files[0], 'r') as f:
        results = [json.loads(line) for line in f]

    print(f"\nAnalyzing {len(results)} judged questions...")

    # Calculate custom metrics
    model_performance = {}

    for item in results:
        judgments = item.get('judgments', {})

        for model_name, judgment_data in judgments.items():
            if model_name not in model_performance:
                model_performance[model_name] = {
                    'correct': 0,
                    'total': 0,
                    'multi_answer_correct': 0,
                    'multi_answer_total': 0
                }

            is_correct = judgment_data.get('judgment', {}).get('correct', False)
            is_multi_answer = len(item.get('answers', [])) > 1

            model_performance[model_name]['total'] += 1
            if is_correct:
                model_performance[model_name]['correct'] += 1

            if is_multi_answer:
                model_performance[model_name]['multi_answer_total'] += 1
                if is_correct:
                    model_performance[model_name]['multi_answer_correct'] += 1

    # Print custom analysis
    print("\nCustom Performance Analysis:")
    print("-" * 60)

    for model_name, stats in model_performance.items():
        overall_acc = stats['correct'] / stats['total'] * 100 if stats['total'] > 0 else 0

        multi_acc = (
            stats['multi_answer_correct'] / stats['multi_answer_total'] * 100
            if stats['multi_answer_total'] > 0 else 0
        )

        print(f"\n{model_name}:")
        print(f"  Overall: {stats['correct']}/{stats['total']} ({overall_acc:.1f}%)")
        print(f"  Multi-answer: {stats['multi_answer_correct']}/{stats['multi_answer_total']} ({multi_acc:.1f}%)")

    print("\n✓ Analysis complete!")


def example_error_analysis():
    """
    Example: Analyze errors and patterns in incorrect answers.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Error Analysis")
    print("=" * 60)

    project_root = Path(__file__).parent
    judgements_dir = project_root / "outputs" / "judgements"

    judged_files = list(judgements_dir.glob("judged_*.jsonl"))

    if not judged_files:
        print("No judged results found.")
        return

    # Load results
    with open(judged_files[0], 'r') as f:
        results = [json.loads(line) for line in f]

    # Analyze errors for a specific model
    model_name = list(results[0].get('judgments', {}).keys())[0]

    print(f"Analyzing errors for: {model_name}\n")

    incorrect_cases = []

    for item in results:
        judgment = item.get('judgments', {}).get(model_name, {})
        is_correct = judgment.get('judgment', {}).get('correct', False)

        if not is_correct:
            incorrect_cases.append({
                'question': item['question'],
                'correct_answers': item['answers'],
                'model_answer': item.get('llm_responses', {}).get(model_name, {}).get('content', ''),
                'explanation': judgment.get('judgment', {}).get('explanation', '')
            })

    print(f"Found {len(incorrect_cases)} incorrect answers\n")

    # Show first 3 examples
    for i, case in enumerate(incorrect_cases[:3], 1):
        print(f"Example {i}:")
        print(f"  Question: {case['question']}")
        print(f"  Correct: {', '.join(case['correct_answers'])}")
        print(f"  Model: {case['model_answer']}")
        print(f"  Why wrong: {case['explanation'][:100]}...")
        print()

    print("✓ Error analysis complete!")


def main():
    """Run all examples."""
    print("Temporal QA Evaluation - Example Usage\n")

    print("This script demonstrates how to use the framework programmatically.")
    print("\nAvailable examples:")
    print("  1. Full pipeline example")
    print("  2. Custom evaluation")
    print("  3. Analyze results")
    print("  4. Error analysis")
    print("  5. Run all examples")

    choice = input("\nSelect example (1-5): ").strip()

    if choice == "1":
        example_full_pipeline()
    elif choice == "2":
        example_custom_evaluation()
    elif choice == "3":
        example_analyze_results()
    elif choice == "4":
        example_error_analysis()
    elif choice == "5":
        example_full_pipeline()
        example_custom_evaluation()
        example_analyze_results()
        example_error_analysis()
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
