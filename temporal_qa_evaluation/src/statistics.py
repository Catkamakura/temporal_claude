"""
Statistics and analysis module for temporal QA evaluation results.

Generates comprehensive statistics and visualizations of model performance.
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class StatisticsAnalyzer:
    """Analyze and visualize evaluation results."""

    def __init__(self, output_dir: str):
        """
        Initialize statistics analyzer.

        Args:
            output_dir: Directory to save statistics and plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set plotting style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)

    def load_judged_results(self, judged_file: str) -> List[Dict[str, Any]]:
        """Load judged results from JSONL file."""
        with open(judged_file, 'r', encoding='utf-8') as f:
            return [json.loads(line) for line in f]

    def calculate_model_accuracy(
        self,
        results: List[Dict[str, Any]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate accuracy for each model.

        Args:
            results: List of judged results

        Returns:
            Dictionary mapping model names to accuracy metrics
        """
        model_stats = defaultdict(lambda: {"correct": 0, "total": 0})

        for item in results:
            judgments = item.get('judgments', {})

            for model_name, judgment_data in judgments.items():
                judgment = judgment_data.get('judgment', {})
                is_correct = judgment.get('correct', False)

                model_stats[model_name]['total'] += 1
                if is_correct:
                    model_stats[model_name]['correct'] += 1

        # Calculate accuracy
        accuracy_dict = {}
        for model_name, stats in model_stats.items():
            total = stats['total']
            correct = stats['correct']
            accuracy = correct / total if total > 0 else 0.0

            accuracy_dict[model_name] = {
                "correct": correct,
                "total": total,
                "accuracy": accuracy,
                "incorrect": total - correct
            }

        return accuracy_dict

    def calculate_dataset_accuracy(
        self,
        results: List[Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Calculate accuracy broken down by dataset.

        Args:
            results: List of judged results

        Returns:
            Dictionary with dataset-level statistics
        """
        dataset_model_stats = defaultdict(
            lambda: defaultdict(lambda: {"correct": 0, "total": 0})
        )

        for item in results:
            dataset = item.get('dataset', 'unknown')
            judgments = item.get('judgments', {})

            for model_name, judgment_data in judgments.items():
                judgment = judgment_data.get('judgment', {})
                is_correct = judgment.get('correct', False)

                dataset_model_stats[dataset][model_name]['total'] += 1
                if is_correct:
                    dataset_model_stats[dataset][model_name]['correct'] += 1

        # Calculate accuracies
        dataset_accuracy = {}
        for dataset, model_stats in dataset_model_stats.items():
            dataset_accuracy[dataset] = {}

            for model_name, stats in model_stats.items():
                total = stats['total']
                correct = stats['correct']
                accuracy = correct / total if total > 0 else 0.0

                dataset_accuracy[dataset][model_name] = {
                    "correct": correct,
                    "total": total,
                    "accuracy": accuracy
                }

        return dataset_accuracy

    def generate_statistics_report(
        self,
        results: List[Dict[str, Any]],
        output_file: str = "statistics_report.txt"
    ):
        """
        Generate a comprehensive text statistics report.

        Args:
            results: List of judged results
            output_file: Output filename
        """
        output_path = self.output_dir / output_file

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("TEMPORAL QA EVALUATION - STATISTICS REPORT\n")
            f.write("=" * 80 + "\n\n")

            # Overall statistics
            f.write("OVERALL STATISTICS\n")
            f.write("-" * 80 + "\n")

            model_accuracy = self.calculate_model_accuracy(results)

            # Sort by accuracy
            sorted_models = sorted(
                model_accuracy.items(),
                key=lambda x: x[1]['accuracy'],
                reverse=True
            )

            f.write(f"{'Model':<40} {'Correct':<10} {'Total':<10} {'Accuracy':<10}\n")
            f.write("-" * 80 + "\n")

            for model_name, stats in sorted_models:
                f.write(
                    f"{model_name:<40} "
                    f"{stats['correct']:<10} "
                    f"{stats['total']:<10} "
                    f"{stats['accuracy']*100:>9.2f}%\n"
                )

            # Dataset-level statistics
            f.write("\n\n")
            f.write("DATASET-LEVEL STATISTICS\n")
            f.write("-" * 80 + "\n\n")

            dataset_accuracy = self.calculate_dataset_accuracy(results)

            for dataset, model_stats in sorted(dataset_accuracy.items()):
                f.write(f"\nDataset: {dataset}\n")
                f.write("-" * 40 + "\n")

                # Sort models by accuracy within this dataset
                sorted_dataset_models = sorted(
                    model_stats.items(),
                    key=lambda x: x[1]['accuracy'],
                    reverse=True
                )

                for model_name, stats in sorted_dataset_models:
                    f.write(
                        f"  {model_name:<36} "
                        f"{stats['correct']:>3}/{stats['total']:<3} "
                        f"({stats['accuracy']*100:>6.2f}%)\n"
                    )

            # Questions with multiple correct answers
            f.write("\n\n")
            f.write("MULTI-ANSWER QUESTIONS ANALYSIS\n")
            f.write("-" * 80 + "\n")

            multi_answer_questions = [
                item for item in results
                if len(item.get('answers', [])) > 1
            ]

            f.write(f"Total multi-answer questions: {len(multi_answer_questions)}\n")
            f.write(f"Total single-answer questions: {len(results) - len(multi_answer_questions)}\n\n")

            if multi_answer_questions:
                f.write("Performance on multi-answer questions:\n\n")

                multi_model_stats = defaultdict(lambda: {"correct": 0, "total": 0})

                for item in multi_answer_questions:
                    judgments = item.get('judgments', {})

                    for model_name, judgment_data in judgments.items():
                        judgment = judgment_data.get('judgment', {})
                        is_correct = judgment.get('correct', False)

                        multi_model_stats[model_name]['total'] += 1
                        if is_correct:
                            multi_model_stats[model_name]['correct'] += 1

                for model_name, stats in sorted(multi_model_stats.items()):
                    total = stats['total']
                    correct = stats['correct']
                    accuracy = correct / total if total > 0 else 0.0

                    f.write(
                        f"  {model_name:<36} "
                        f"{correct:>3}/{total:<3} "
                        f"({accuracy*100:>6.2f}%)\n"
                    )

        print(f"\n✓ Statistics report saved to {output_path}")

    def plot_model_comparison(
        self,
        results: List[Dict[str, Any]],
        output_file: str = "model_comparison.png"
    ):
        """
        Create bar plot comparing model accuracies.

        Args:
            results: List of judged results
            output_file: Output filename for plot
        """
        model_accuracy = self.calculate_model_accuracy(results)

        # Prepare data for plotting
        models = []
        accuracies = []

        for model_name, stats in sorted(
            model_accuracy.items(),
            key=lambda x: x[1]['accuracy'],
            reverse=True
        ):
            models.append(model_name)
            accuracies.append(stats['accuracy'] * 100)

        # Create plot
        plt.figure(figsize=(12, 6))
        bars = plt.bar(range(len(models)), accuracies, color='steelblue', alpha=0.8)

        # Add value labels on bars
        for i, (bar, acc) in enumerate(zip(bars, accuracies)):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f'{acc:.1f}%',
                ha='center',
                va='bottom',
                fontsize=10
            )

        plt.xlabel('Model', fontsize=12)
        plt.ylabel('Accuracy (%)', fontsize=12)
        plt.title('Model Performance Comparison on Temporal QA', fontsize=14, fontweight='bold')
        plt.xticks(range(len(models)), models, rotation=45, ha='right')
        plt.ylim(0, 105)
        plt.tight_layout()

        output_path = self.output_dir / output_file
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ Model comparison plot saved to {output_path}")

    def plot_dataset_heatmap(
        self,
        results: List[Dict[str, Any]],
        output_file: str = "dataset_heatmap.png"
    ):
        """
        Create heatmap of model performance across datasets.

        Args:
            results: List of judged results
            output_file: Output filename for plot
        """
        dataset_accuracy = self.calculate_dataset_accuracy(results)

        # Prepare data for heatmap
        datasets = sorted(dataset_accuracy.keys())
        models = set()
        for dataset_stats in dataset_accuracy.values():
            models.update(dataset_stats.keys())
        models = sorted(models)

        # Create matrix
        matrix = []
        for model in models:
            row = []
            for dataset in datasets:
                accuracy = dataset_accuracy[dataset].get(model, {}).get('accuracy', 0)
                row.append(accuracy * 100)
            matrix.append(row)

        # Create heatmap
        plt.figure(figsize=(10, max(6, len(models) * 0.5)))
        sns.heatmap(
            matrix,
            annot=True,
            fmt='.1f',
            cmap='YlGnBu',
            xticklabels=datasets,
            yticklabels=models,
            cbar_kws={'label': 'Accuracy (%)'},
            vmin=0,
            vmax=100
        )

        plt.xlabel('Dataset', fontsize=12)
        plt.ylabel('Model', fontsize=12)
        plt.title('Model Performance Across Datasets', fontsize=14, fontweight='bold')
        plt.tight_layout()

        output_path = self.output_dir / output_file
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ Dataset heatmap saved to {output_path}")

    def export_to_csv(
        self,
        results: List[Dict[str, Any]],
        output_file: str = "detailed_results.csv"
    ):
        """
        Export detailed results to CSV for further analysis.

        Args:
            results: List of judged results
            output_file: Output CSV filename
        """
        rows = []

        for item in results:
            question = item['question']
            dataset = item.get('dataset', 'unknown')
            answers = '; '.join(item.get('answers', []))
            judgments = item.get('judgments', {})

            for model_name, judgment_data in judgments.items():
                judgment = judgment_data.get('judgment', {})

                # Get model response
                llm_response = item.get('llm_responses', {}).get(model_name, {})
                model_answer = llm_response.get('content', '')

                row = {
                    'question': question,
                    'dataset': dataset,
                    'correct_answers': answers,
                    'model': model_name,
                    'model_answer': model_answer,
                    'correct': judgment.get('correct', False),
                    'explanation': judgment.get('explanation', '')
                }

                rows.append(row)

        # Create DataFrame and save
        df = pd.DataFrame(rows)

        output_path = self.output_dir / output_file
        df.to_csv(output_path, index=False, encoding='utf-8')

        print(f"✓ Detailed results exported to {output_path}")

    def analyze_all(
        self,
        judged_file: str,
        generate_plots: bool = True
    ):
        """
        Run complete analysis pipeline.

        Args:
            judged_file: Path to judged results JSONL
            generate_plots: Whether to generate visualization plots
        """
        print(f"\nAnalyzing results from {judged_file}...")

        # Load results
        results = self.load_judged_results(judged_file)
        print(f"Loaded {len(results)} judged results")

        # Generate statistics report
        self.generate_statistics_report(results)

        # Export to CSV
        self.export_to_csv(results)

        # Generate plots if requested
        if generate_plots:
            try:
                self.plot_model_comparison(results)
                self.plot_dataset_heatmap(results)
            except Exception as e:
                print(f"Warning: Failed to generate plots: {e}")

        print(f"\n✓ Analysis complete! Results saved to {self.output_dir}")


def main():
    """Main function for command-line usage."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Analyze temporal QA evaluation results"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL file with judged results"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/statistics",
        help="Directory to save statistics and plots"
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable plot generation"
    )

    args = parser.parse_args()

    analyzer = StatisticsAnalyzer(args.output_dir)
    analyzer.analyze_all(args.input, generate_plots=not args.no_plots)


if __name__ == "__main__":
    main()
