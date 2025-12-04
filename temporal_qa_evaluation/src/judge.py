"""LLM-as-Judge for evaluating answer correctness

Uses an LLM to judge whether the generated answer is correct.
Implements strict "all or nothing" judgment - the answer must contain all correct answers.
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
from tqdm import tqdm
import yaml
from dotenv import load_dotenv
import os
import re

# Load environment variables
load_dotenv()


class LLMJudge:
    """Judge LLM responses for correctness"""

    def __init__(self, config_path: str, prompts_path: str):
        """
        Initialize the LLM judge

        Args:
            config_path: Path to YAML config file
            prompts_path: Path to JSON prompts file
        """
        # Load configuration
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        # Load prompts
        with open(prompts_path, 'r', encoding='utf-8') as f:
            self.prompts = json.load(f)

        # Initialize judge client
        self.judge_model = self.config.get('judge', {}).get('model', 'gpt-4')
        self.judge_provider = self.config.get('judge', {}).get('provider', 'openai')
        self.client = None
        self._initialize_client()

    def _initialize_client(self):
        """Initialize the judge model client"""
        try:
            if self.judge_provider == 'openai':
                from openai import OpenAI
                api_key = os.getenv('OPENAI_API_KEY')
                self.client = OpenAI(api_key=api_key)

            elif self.judge_provider == 'vllm':
                from openai import OpenAI
                api_key = 'EMPTY'
                base_url = os.getenv('VLLM_API_BASE', 'http://localhost:8000/v1')
                self.client = OpenAI(api_key=api_key, base_url=base_url)

            elif self.judge_provider == 'google':
                import google.generativeai as genai
                api_key = os.getenv('GOOGLE_API_KEY')
                genai.configure(api_key=api_key)
                self.client = genai

            elif self.judge_provider == 'anthropic':
                from anthropic import Anthropic
                api_key = os.getenv('ANTHROPIC_API_KEY')
                self.client = Anthropic(api_key=api_key)

            print(f"✓ Initialized judge client: {self.judge_model} ({self.judge_provider})")

        except Exception as e:
            print(f"✗ Failed to initialize judge: {e}")
            raise

    def format_judgment_prompt(
        self,
        question: str,
        correct_answers: List[str],
        model_answer: str,
        prompt_template: str = "judge_strict"
    ) -> Dict[str, str]:
        """
        Format the judgment prompt

        Args:
            question: The original question
            correct_answers: List of correct answers
            model_answer: The model's answer
            prompt_template: Template name for judgment

        Returns:
            Dictionary with 'system' and 'user' prompts
        """
        template = self.prompts.get(prompt_template, {})

        system_prompt = template.get('system', '')
        user_template = template.get('user', '')

        # Format the correct answers
        if len(correct_answers) == 1:
            answers_text = correct_answers[0]
        else:
            answers_text = " OR ".join(f'"{ans}"' for ans in correct_answers)

        user_prompt = user_template.format(
            question=question,
            correct_answers=answers_text,
            model_answer=model_answer
        )

        return {
            "system": system_prompt,
            "user": user_prompt
        }

    def call_judge(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """
        Call the judge model

        Args:
            system_prompt: System prompt
            user_prompt: User prompt

        Returns:
            Dictionary with judgment result
        """
        start_time = time.time()

        try:
            if self.judge_provider in ['openai', 'vllm']:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": user_prompt})

                response = self.client.chat.completions.create(
                    model=self.judge_model,
                    messages=messages,
                    temperature=0.0,  # Use temperature 0 for consistent judgments
                    max_tokens=500,
                )

                content = response.choices[0].message.content

            elif self.judge_provider == 'google':
                model = self.client.GenerativeModel(self.judge_model)
                full_prompt = f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt

                response = model.generate_content(
                    full_prompt,
                    generation_config={'temperature': 0.0, 'max_output_tokens': 500}
                )

                content = response.text

            elif self.judge_provider == 'anthropic':
                kwargs = {
                    "model": self.judge_model,
                    "max_tokens": 500,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": user_prompt}]
                }

                if system_prompt:
                    kwargs["system"] = system_prompt

                response = self.client.messages.create(**kwargs)
                content = response.content[0].text

            else:
                raise ValueError(f"Unknown provider: {self.judge_provider}")

            elapsed_time = time.time() - start_time

            # Parse the judgment
            judgment = self._parse_judgment(content)

            return {
                "success": True,
                "raw_response": content,
                "judgment": judgment,
                "elapsed_time": elapsed_time
            }

        except Exception as e:
            elapsed_time = time.time() - start_time
            return {
                "success": False,
                "error": str(e),
                "elapsed_time": elapsed_time
            }

    def _parse_judgment(self, response: str) -> Dict[str, Any]:
        """
        Parse the judgment from the response

        Expected format includes:
        - CORRECT or INCORRECT (case-insensitive)
        - Explanation

        Args:
            response: Raw response from judge

        Returns:
            Dictionary with 'correct' (bool) and 'explanation' (str)
        """
        response_lower = response.lower()

        # Try to extract structured response if JSON
        try:
            # Check if response is JSON
            if response.strip().startswith('{'):
                data = json.loads(response)
                correct = data.get('correct', data.get('judgment', False))
                if isinstance(correct, str):
                    correct = correct.lower() in ['correct', 'yes', 'true', '1']
                explanation = data.get('explanation', data.get('reason', response))
                return {
                    "correct": bool(correct),
                    "explanation": explanation
                }
        except json.JSONDecodeError:
            pass

        # Parse text response
        # Look for explicit CORRECT or INCORRECT
        if 'incorrect' in response_lower or 'wrong' in response_lower or 'false' in response_lower:
            if 'correct' in response_lower and response_lower.index('correct') < response_lower.index('incorrect'):
                correct = True
            else:
                correct = False
        elif 'correct' in response_lower or 'right' in response_lower or 'true' in response_lower or 'yes' in response_lower:
            correct = True
        else:
            # Default to incorrect if unclear
            correct = False

        return {
            "correct": correct,
            "explanation": response.strip()
        }

    def judge_responses(
        self,
        input_path: str,
        output_path: str,
        prompt_template: str = "judge_strict"
    ):
        """
        Judge all responses in a dataset

        Args:
            input_path: Path to JSONL file with LLM responses
            output_path: Path to save judged results
            prompt_template: Template for judgment prompt
        """
        # Load results
        with open(input_path, 'r', encoding='utf-8') as f:
            dataset = [json.loads(line) for line in f]

        print(f"\nJudging responses for {len(dataset)} questions")
        print(f"Judge model: {self.judge_model}")
        print(f"Judgment template: {prompt_template}")
        print("=" * 60)

        judged_results = []

        for item in tqdm(dataset, desc="Judging responses"):
            question = item['question']
            correct_answers = item['answers']
            llm_responses = item.get('llm_responses', {})

            # Judge each model's response
            judgments = {}

            for model_name, response_data in llm_responses.items():
                if not response_data.get('success', False):
                    # Model failed to generate response
                    judgments[model_name] = {
                        "judgment": {
                            "correct": False,
                            "explanation": f"Model failed: {response_data.get('error', 'Unknown error')}"
                        },
                        "judged": False
                    }
                    continue

                model_answer = response_data.get('content', '')

                # Format judgment prompt
                prompts = self.format_judgment_prompt(
                    question, correct_answers, model_answer, prompt_template
                )

                # Call judge
                judgment_result = self.call_judge(prompts['system'], prompts['user'])

                judgments[model_name] = judgment_result

                # Rate limiting
                time.sleep(self.config.get('rate_limit', {}).get('delay', 0))

            # Add judgments to item
            judged_item = item.copy()
            judged_item['judgments'] = judgments
            judged_item['judge_model'] = self.judge_model
            judged_item['judge_template'] = prompt_template
            judged_results.append(judged_item)

        # Save judged results
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            for item in judged_results:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        print(f"\n✓ Judged results saved to {output_path}")

        # Print summary
        self._print_judgment_summary(judged_results)

    def _print_judgment_summary(self, results: List[Dict]):
        """Print summary of judgments"""
        print("\n" + "=" * 60)
        print("JUDGMENT SUMMARY")
        print("=" * 60)

        # Get all model names
        model_names = set()
        for item in results:
            model_names.update(item.get('judgments', {}).keys())

        for model_name in sorted(model_names):
            correct_count = sum(
                1 for item in results
                if item.get('judgments', {}).get(model_name, {}).get('judgment', {}).get('correct', False)
            )
            total_count = len(results)
            accuracy = correct_count / total_count * 100 if total_count > 0 else 0

            print(f"\n{model_name}:")
            print(f"  Correct: {correct_count}/{total_count} ({accuracy:.1f}%)")


def main():
    """Main function for command-line usage"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Judge LLM responses for temporal QA"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL file with LLM responses"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSONL file for judged results"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default="config/prompts.json",
        help="Path to prompts file"
    )
    parser.add_argument(
        "--prompt-template",
        type=str,
        default="judge_strict",
        help="Judgment prompt template to use"
    )

    args = parser.parse_args()

    judge = LLMJudge(args.config, args.prompts)
    judge.judge_responses(
        input_path=args.input,
        output_path=args.output,
        prompt_template=args.prompt_template
    )


if __name__ == "__main__":
    main()
