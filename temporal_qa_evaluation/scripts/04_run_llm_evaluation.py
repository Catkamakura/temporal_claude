"""
Script to run LLM evaluation on the unified dataset.
"""

import os
import sys
from pathlib import Path
import yaml
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.llm_processor import LLMProcessor


def main():
    """Main function to run LLM evaluation."""
    # Get project root
    project_root = Path(__file__).parent.parent

    # Load config and prompts
    config_path = project_root / "config" / "config.yaml"
    prompts_path = project_root / "config" / "prompts.json"

    print("=" * 60)
    print("LLM Evaluation on Temporal QA")
    print("=" * 60)
    print(f"Config: {config_path}")
    print(f"Prompts: {prompts_path}")
    print()

    # Check if environment variables are set
    print("Checking environment variables...")
    env_vars = ["OPENAI_API_KEY", "GEMINI_API_KEY", "KIMI_API_KEY"]
    for var in env_vars:
        if os.getenv(var):
            print(f"  ✓ {var} is set")
        else:
            print(f"  ✗ {var} is not set (optional if not using this API)")
    print()

    # Initialize LLM processor
    processor = LLMProcessor(str(config_path), str(prompts_path))

    # Load config to get dataset path
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    unified_dataset = project_root / config['output']['unified_dataset']
    responses_dir = project_root / config['output']['responses']

    if not unified_dataset.exists():
        print(f"✗ Unified dataset not found: {unified_dataset}")
        print("Please run 03_create_unified_dataset.py first")
        return

    print(f"Dataset: {unified_dataset}")
    print(f"Responses will be saved to: {responses_dir}")
    print()

    # Ask user which models to evaluate
    print("Available model configurations:")
    print("1. All enabled models")
    print("2. Specify models manually")
    print("3. Test run (first 5 questions, single model)")

    choice = input("\nEnter your choice (1/2/3): ").strip()

    if choice == "3":
        # Test run
        print("\nRunning test evaluation (5 questions)...")

        # Get first enabled model
        model_names = [
            name for name, conf in config['models'].items()
            if conf.get('enabled', True)
        ]

        if not model_names:
            print("✗ No enabled models found in config")
            return

        test_model = model_names[0]
        print(f"Using test model: {test_model}")

        # Use first prompt template
        prompt_templates = list(config['prompts']['answer_generation'].keys())
        test_prompt = prompt_templates[0]

        # Load dataset and limit to 5
        with open(unified_dataset, 'r') as f:
            dataset = [json.loads(line) for line in f][:5]

        # Save test dataset
        test_dataset_path = responses_dir.parent / "test_dataset.jsonl"
        with open(test_dataset_path, 'w') as f:
            for item in dataset:
                f.write(json.dumps(item) + '\n')

        # Run test
        processor.process_dataset(
            input_path=str(test_dataset_path),
            output_path=str(responses_dir / f"test_{test_model}.jsonl"),
            model_names=[test_model],
            prompt_template=test_prompt,
            max_questions=5
        )

        print("\n✓ Test evaluation complete!")
        print(f"Check the output in: {responses_dir}")

    elif choice == "2":
        # Manual model selection
        available_models = [
            name for name, conf in config['models'].items()
            if conf.get('enabled', True)
        ]

        print("\nAvailable models:")
        for i, model in enumerate(available_models, 1):
            print(f"  {i}. {model}")

        selected = input("\nEnter model numbers (comma-separated, e.g., 1,2,3): ").strip()
        indices = [int(x.strip()) - 1 for x in selected.split(',')]
        model_names = [available_models[i] for i in indices if 0 <= i < len(available_models)]

        if not model_names:
            print("✗ No valid models selected")
            return

        print(f"\nSelected models: {', '.join(model_names)}")

        # Select prompt template
        prompt_templates = list(config['prompts']['answer_generation'].keys())
        print("\nAvailable prompt templates:")
        for i, template in enumerate(prompt_templates, 1):
            print(f"  {i}. {template}")

        template_idx = int(input("\nSelect prompt template (enter number): ").strip()) - 1
        if 0 <= template_idx < len(prompt_templates):
            prompt_template = prompt_templates[template_idx]
        else:
            prompt_template = prompt_templates[0]

        print(f"Using prompt template: {prompt_template}")

        # Run evaluation
        processor.process_dataset(
            input_path=str(unified_dataset),
            output_path=str(responses_dir / f"responses_{prompt_template}.jsonl"),
            model_names=model_names,
            prompt_template=prompt_template
        )

    else:
        # All enabled models
        print("\nRunning evaluation with all enabled models...")

        # Get prompt template
        prompt_templates = list(config['prompts']['answer_generation'].keys())
        print("\nAvailable prompt templates:")
        for i, template in enumerate(prompt_templates, 1):
            print(f"  {i}. {template}")

        template_idx = int(input("\nSelect prompt template (enter number, default=1): ").strip() or "1") - 1
        if 0 <= template_idx < len(prompt_templates):
            prompt_template = prompt_templates[template_idx]
        else:
            prompt_template = prompt_templates[0]

        processor.process_dataset(
            input_path=str(unified_dataset),
            output_path=str(responses_dir / f"responses_{prompt_template}.jsonl"),
            model_names=None,  # Use all enabled models
            prompt_template=prompt_template
        )

    print("\n✓ Evaluation complete!")
    print("\nNext step: Run 05_judge_responses.py")


if __name__ == "__main__":
    main()
