"""LLM Processor for generating answers to temporal QA questions

Supports both API-based models (OpenAI, Gemini, Kimi) and local models via vLLM.
"""

import json
import os
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
from tqdm import tqdm
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class LLMProcessor:
    """Process questions using various LLM models"""

    def __init__(self, config_path: str, prompts_path: str):
        """
        Initialize the LLM processor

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

        # Initialize clients
        self.clients = {}
        self._initialize_clients()

    def _initialize_clients(self):
        """Initialize API clients based on configuration"""
        models_config = self.config.get('models', {})

        for model_name, model_config in models_config.items():
            if not model_config.get('enabled', True):
                continue

            provider = model_config.get('provider', 'openai')

            try:
                if provider == 'openai':
                    from openai import OpenAI
                    api_key = os.getenv(model_config.get('api_key_env', 'OPENAI_API_KEY'))
                    base_url = model_config.get('api_base', None)
                    self.clients[model_name] = OpenAI(
                        api_key=api_key,
                        base_url=base_url
                    )

                elif provider == 'vllm':
                    from openai import OpenAI
                    api_key = model_config.get('api_key', 'EMPTY')  # vLLM doesn't need real key
                    base_url = model_config.get('api_base', os.getenv('VLLM_API_BASE', 'http://localhost:8000/v1'))
                    self.clients[model_name] = OpenAI(
                        api_key=api_key,
                        base_url=base_url
                    )

                elif provider == 'google':
                    import google.generativeai as genai
                    api_key = os.getenv(model_config.get('api_key_env', 'GOOGLE_API_KEY'))
                    genai.configure(api_key=api_key)
                    self.clients[model_name] = genai

                elif provider == 'anthropic':
                    from anthropic import Anthropic
                    api_key = os.getenv(model_config.get('api_key_env', 'ANTHROPIC_API_KEY'))
                    self.clients[model_name] = Anthropic(api_key=api_key)

                print(f"✓ Initialized client for {model_name} ({provider})")

            except Exception as e:
                print(f"✗ Failed to initialize {model_name}: {e}")

    def format_prompt(self, question: str, prompt_template: str) -> str:
        """
        Format the prompt with the question

        Args:
            question: The question to answer
            prompt_template: The prompt template name

        Returns:
            Formatted prompt string
        """
        template = self.prompts.get(prompt_template, {})
        system_prompt = template.get('system', '')
        user_template = template.get('user', '{question}')

        user_prompt = user_template.format(question=question)

        # For some models, we need to combine system and user prompts
        if system_prompt:
            return f"{system_prompt}\n\n{user_prompt}"
        return user_prompt

    def call_model(
        self,
        model_name: str,
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Call a model to generate a response

        Args:
            model_name: Name of the model to use
            prompt: The prompt to send
            system_prompt: Optional system prompt

        Returns:
            Dictionary with response and metadata
        """
        if model_name not in self.clients:
            raise ValueError(f"Model {model_name} not initialized")

        model_config = self.config['models'][model_name]
        provider = model_config.get('provider', 'openai')
        model_id = model_config.get('model_id', model_name)

        generation_config = self.config.get('generation', {})
        temperature = generation_config.get('temperature', 0.7)
        max_tokens = generation_config.get('max_tokens', 100)
        top_p = generation_config.get('top_p', 0.9)

        start_time = time.time()

        try:
            if provider in ['openai', 'vllm']:
                client = self.clients[model_name]

                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})

                response = client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    seed=generation_config.get('seed', None)
                )

                content = response.choices[0].message.content
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }

            elif provider == 'google':
                genai = self.clients[model_name]
                model = genai.GenerativeModel(model_id)

                full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

                response = model.generate_content(
                    full_prompt,
                    generation_config={
                        'temperature': temperature,
                        'max_output_tokens': max_tokens,
                        'top_p': top_p,
                    }
                )

                content = response.text
                usage = {
                    "prompt_tokens": response.usage_metadata.prompt_token_count if hasattr(response, 'usage_metadata') else 0,
                    "completion_tokens": response.usage_metadata.candidates_token_count if hasattr(response, 'usage_metadata') else 0,
                }

            elif provider == 'anthropic':
                client = self.clients[model_name]

                kwargs = {
                    "model": model_id,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "messages": [{"role": "user", "content": prompt}]
                }

                if system_prompt:
                    kwargs["system"] = system_prompt

                response = client.messages.create(**kwargs)

                content = response.content[0].text
                usage = {
                    "prompt_tokens": response.usage.input_tokens,
                    "completion_tokens": response.usage.output_tokens,
                }

            else:
                raise ValueError(f"Unknown provider: {provider}")

            elapsed_time = time.time() - start_time

            return {
                "success": True,
                "content": content.strip(),
                "usage": usage,
                "elapsed_time": elapsed_time,
                "model": model_name,
                "model_id": model_id
            }

        except Exception as e:
            elapsed_time = time.time() - start_time
            return {
                "success": False,
                "error": str(e),
                "elapsed_time": elapsed_time,
                "model": model_name,
                "model_id": model_id
            }

    def process_dataset(
        self,
        input_path: str,
        output_path: str,
        model_names: Optional[List[str]] = None,
        prompt_template: str = "default",
        max_questions: Optional[int] = None
    ):
        """
        Process a dataset with one or more models

        Args:
            input_path: Path to input JSONL file
            output_path: Path to output JSONL file
            model_names: List of model names to use (None = all enabled models)
            prompt_template: Name of prompt template to use
            max_questions: Maximum number of questions to process (for testing)
        """
        # Load dataset
        with open(input_path, 'r', encoding='utf-8') as f:
            dataset = [json.loads(line) for line in f]

        if max_questions:
            dataset = dataset[:max_questions]

        # Determine which models to use
        if model_names is None:
            model_names = [
                name for name, config in self.config['models'].items()
                if config.get('enabled', True) and name in self.clients
            ]

        print(f"\nProcessing {len(dataset)} questions with {len(model_names)} models")
        print(f"Models: {', '.join(model_names)}")
        print(f"Prompt template: {prompt_template}")
        print("=" * 60)

        # Get template
        template = self.prompts.get(prompt_template, {})
        system_prompt = template.get('system', None)
        user_template = template.get('user', '{question}')

        # Process each question
        results = []
        total_calls = len(dataset) * len(model_names)

        with tqdm(total=total_calls, desc="Generating responses") as pbar:
            for item in dataset:
                question = item['question']
                user_prompt = user_template.format(question=question)

                # Call each model
                responses = {}
                for model_name in model_names:
                    response = self.call_model(model_name, user_prompt, system_prompt)
                    responses[model_name] = response

                    pbar.update(1)

                    # Rate limiting
                    time.sleep(self.config.get('rate_limit', {}).get('delay', 0))

                # Add responses to item
                result_item = item.copy()
                result_item['llm_responses'] = responses
                result_item['prompt_template'] = prompt_template
                results.append(result_item)

        # Save results
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        print(f"\n✓ Results saved to {output_path}")

        # Print summary statistics
        self._print_summary(results, model_names)

    def _print_summary(self, results: List[Dict], model_names: List[str]):
        """Print summary statistics"""
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)

        for model_name in model_names:
            success_count = sum(
                1 for item in results
                if item['llm_responses'][model_name].get('success', False)
            )
            total_count = len(results)
            success_rate = success_count / total_count * 100

            total_time = sum(
                item['llm_responses'][model_name].get('elapsed_time', 0)
                for item in results
            )
            avg_time = total_time / total_count if total_count > 0 else 0

            print(f"\n{model_name}:")
            print(f"  Success rate: {success_count}/{total_count} ({success_rate:.1f}%)")
            print(f"  Average time: {avg_time:.2f}s")


def main():
    """Main function for command-line usage"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Process temporal QA questions with LLMs"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL file with questions"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSONL file for responses"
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
        "--models",
        type=str,
        nargs="+",
        help="List of models to use (default: all enabled models)"
    )
    parser.add_argument(
        "--prompt-template",
        type=str,
        default="default",
        help="Prompt template to use"
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        help="Maximum number of questions to process (for testing)"
    )

    args = parser.parse_args()

    processor = LLMProcessor(args.config, args.prompts)
    processor.process_dataset(
        input_path=args.input,
        output_path=args.output,
        model_names=args.models,
        prompt_template=args.prompt_template,
        max_questions=args.max_questions
    )


if __name__ == "__main__":
    main()
