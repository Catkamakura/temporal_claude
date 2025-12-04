# Temporal QA Evaluation Framework

A comprehensive framework for evaluating Large Language Models (LLMs) on temporal question-answering tasks in a **closed-book setting** (without retrieval).

## Overview

This project addresses a critical question in temporal QA research: **Are modern LLMs solving temporal QA tasks through retrieval or through internal memorized knowledge and reasoning?**

### Motivation

Many temporal QA benchmarks (TimeQA, MultiTQ, NewsQA, ExaQT, FAITH) were created from news articles and Wikipedia. With advanced training, modern LLMs might solve these tasks using:
- Internal memorized knowledge
- Improved reasoning capabilities
- **Rather than requiring retrieval systems**

This makes it unclear whether improvements in temporal RAG systems come from:
1. Better retrieval mechanisms
2. Better internal knowledge
3. Better reasoning capabilities

### Solution

This framework evaluates LLMs on temporal QA datasets in **closed-book mode**:
- No context documents provided
- Only the question is given
- Tests pure reasoning and memorized knowledge
- Helps identify whether retrieval is actually necessary

## Features

- **Multi-Dataset Support**: TimeQA, MultiTQ, NewsQA, ExaQT, FAITH
- **Unified Processing Pipeline**: Converts different dataset formats to a common structure
- **Flexible LLM Integration**:
  - API-based models (OpenAI, Gemini, Kimi, etc.)
  - Local models via vLLM
- **LLM-as-Judge**: Automated correctness evaluation
- **Comprehensive Analysis**: Statistics, visualizations, and detailed reports
- **Beginner-Friendly**: Step-by-step scripts with clear instructions

## Project Structure

```
temporal_qa_evaluation/
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── config/
│   ├── config.yaml            # Main configuration file
│   └── prompts.json           # Prompt templates
├── data/
│   ├── raw/                   # Raw downloaded datasets
│   ├── processed/             # Preprocessed datasets
│   └── unified/               # Unified sampled dataset
├── src/
│   ├── preprocessing/         # Dataset preprocessors
│   │   ├── base.py           # Base preprocessor class
│   │   ├── timeqa.py         # TimeQA preprocessor
│   │   ├── multitq.py        # MultiTQ preprocessor
│   │   ├── newsqa.py         # NewsQA preprocessor
│   │   ├── exaqt.py          # ExaQT preprocessor
│   │   └── faith.py          # FAITH preprocessor
│   ├── sampling.py            # Dataset sampling and unification
│   ├── llm_processor.py       # LLM inference engine
│   ├── judge.py               # LLM-as-judge evaluation
│   └── statistics.py          # Analysis and visualization
├── scripts/
│   ├── 01_download_datasets.py      # Download datasets
│   ├── 02_preprocess_datasets.py    # Preprocess to unified format
│   ├── 03_create_unified_dataset.py # Sample and combine datasets
│   ├── 04_run_llm_evaluation.py     # Generate LLM responses
│   ├── 05_judge_responses.py        # Judge response correctness
│   └── 06_generate_statistics.py    # Generate analysis
└── outputs/
    ├── responses/             # LLM responses
    ├── judgements/            # Judged results
    └── statistics/            # Statistics and plots
```

## Quick Start

### 1. Environment Setup

```bash
# Clone or navigate to the project directory
cd temporal_qa_evaluation

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

Create a `.env` file in the project root:

```bash
# OpenAI API (required for GPT models and judge)
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Other APIs
GEMINI_API_KEY=your_gemini_api_key_here
KIMI_API_KEY=your_kimi_api_key_here

# Optional: For local vLLM server
VLLM_API_BASE=http://localhost:8000/v1
```

### 3. Configure Models and Parameters

Edit [config/config.yaml](config/config.yaml):

```yaml
sampling:
  samples_per_dataset: 100  # Number of questions per dataset
  random_seed: 42

llm_apis:
  openai:
    models:
      - "gpt-4o"
      - "gpt-4o-mini"
  # Add your models here

generation:
  temperature: 0.0  # Use 0 for deterministic outputs
  max_tokens: 100
```

Edit [config/prompts.json](config/prompts.json) to customize prompts.

## Step-by-Step Usage

### Step 1: Download Datasets

```bash
python scripts/01_download_datasets.py
```

**What it does:**
- Downloads HuggingFace datasets (TimeQA, MultiTQ, NewsQA)
- Provides instructions for manual downloads (ExaQT, FAITH)

**Manual Downloads Required:**
- **ExaQT**: Visit https://exaqt.mpi-inf.mpg.de/ and place files in `data/raw/exaqt/`
- **FAITH**: Visit https://faith.mpi-inf.mpg.de/ and place files in `data/raw/faith/`

### Step 2: Preprocess Datasets

```bash
python scripts/02_preprocess_datasets.py
```

**What it does:**
- Converts each dataset to unified JSONL format
- Extracts: question, answers, metadata
- Saves to `data/processed/*.jsonl`

**Output Format:**
```json
{
  "id": "timeqa_0",
  "dataset": "timeqa",
  "question": "Who was the president in 2020?",
  "answers": ["Joe Biden"],
  "metadata": {
    "original_data": {...},
    "source": "TimeQA"
  }
}
```

### Step 3: Create Unified Dataset

```bash
python scripts/03_create_unified_dataset.py
```

**What it does:**
- Samples N questions from each dataset (configurable)
- Combines into single unified dataset
- Shuffles and adds unified IDs
- Saves to `data/unified/temporal_qa_unified.jsonl`

### Step 4: Run LLM Evaluation

```bash
python scripts/04_run_llm_evaluation.py
```

**Options:**
1. **Test run**: 5 questions, single model (recommended first)
2. **Selected models**: Choose specific models
3. **All models**: Run all enabled models

**What it does:**
- Loads unified dataset
- Sends questions to LLMs (no context provided!)
- Saves responses with metadata
- Outputs to `outputs/responses/responses_*.jsonl`

**Output Format:**
```json
{
  "id": "timeqa_0",
  "question": "Who was the president in 2020?",
  "answers": ["Joe Biden"],
  "llm_responses": {
    "gpt-4o": {
      "success": true,
      "content": "Joe Biden",
      "usage": {...},
      "elapsed_time": 1.23
    }
  }
}
```

### Step 5: Judge Responses

```bash
python scripts/05_judge_responses.py
```

**Options:**
- **Judge all files** or **select specific files**
- **strict_judge**: All-or-nothing (must have ALL correct answers)
- **lenient_judge**: Allows reasonable variations

**What it does:**
- Uses LLM (default: GPT-4) to judge correctness
- Compares model answer vs. ground truth
- Strict mode: Requires all answers, no extra incorrect info
- Saves judgments to `outputs/judgements/judged_*.jsonl`

**Output Format:**
```json
{
  "question": "...",
  "answers": ["..."],
  "llm_responses": {...},
  "judgments": {
    "gpt-4o": {
      "success": true,
      "judgment": {
        "correct": true,
        "explanation": "The answer matches..."
      }
    }
  }
}
```

### Step 6: Generate Statistics

```bash
python scripts/06_generate_statistics.py
```

**What it does:**
- Calculates accuracy per model
- Breaks down accuracy by dataset
- Analyzes multi-answer questions
- Generates visualizations
- Exports detailed CSV

**Outputs:**
- `statistics_report.txt`: Comprehensive text report
- `model_comparison.png`: Bar chart of model accuracies
- `dataset_heatmap.png`: Heatmap of performance across datasets
- `detailed_results.csv`: Full results for custom analysis

## Configuration Guide

### config.yaml

#### Sampling Configuration
```yaml
sampling:
  samples_per_dataset: 100  # Adjust based on needs (50-100 recommended)
  random_seed: 42           # For reproducibility
```

#### LLM API Configuration
```yaml
llm_apis:
  openai:
    api_key: ${OPENAI_API_KEY}  # Uses environment variable
    base_url: "https://api.openai.com/v1"
    models:
      - "gpt-4o"
      - "gpt-4o-mini"

  vllm:  # For local models
    base_url: "http://localhost:8000/v1"
    api_key: "EMPTY"
    models:
      - "Qwen/Qwen2.5-72B-Instruct"
```

#### Generation Parameters
```yaml
generation:
  temperature: 0.0    # Use 0 for consistent results
  max_tokens: 100     # Limit response length
  top_p: 1.0
  seed: 42
```

#### Judge Configuration
```yaml
judge:
  model: "gpt-4o"     # Model for judging
  api_type: "openai"
  temperature: 0.0    # Use 0 for consistent judgments
```

### prompts.json

Three types of prompts included:

1. **direct_answer**: Simple, concise answers
2. **json_format**: Structured JSON output
3. **concise_answer**: Emphasis on brevity

Example:
```json
{
  "answer_generation": {
    "direct_answer": {
      "system": "You are a helpful assistant...",
      "user": "Question: {question}\n\nProvide a concise answer..."
    }
  },
  "judge": {
    "strict_judge": {
      "system": "You are an expert evaluator...",
      "user": "Question: {question}\nGround Truth: {ground_truth}..."
    }
  }
}
```

## Using Local Models with vLLM

### 1. Install vLLM

```bash
pip install vllm
```

### 2. Start vLLM Server

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-72B-Instruct \
    --host 0.0.0.0 \
    --port 8000
```

### 3. Update Configuration

In [config/config.yaml](config/config.yaml):

```yaml
llm_apis:
  vllm:
    base_url: "http://localhost:8000/v1"
    api_key: "EMPTY"
    models:
      - "Qwen/Qwen2.5-72B-Instruct"
```

### 4. Run Evaluation

The scripts will automatically use the vLLM server as an OpenAI-compatible endpoint.

## Understanding the Results

### Accuracy Metrics

- **Overall Accuracy**: Percentage of correctly answered questions
- **Per-Dataset Accuracy**: How well models perform on each dataset
- **Multi-Answer Accuracy**: Performance on questions with multiple acceptable answers

### Interpreting High Accuracy

High accuracy in closed-book mode suggests:
- LLM has memorized the information
- Strong internal reasoning capabilities
- **Retrieval may not be necessary** for these questions

### Interpreting Low Accuracy

Low accuracy suggests:
- Information not in training data
- Retrieval-augmented generation would help
- These are good evaluation questions for temporal RAG systems

## Advanced Usage

### Custom Prompt Testing

Test different prompts to see impact on performance:

1. Edit [config/prompts.json](config/prompts.json)
2. Add new prompt template
3. Update [config/config.yaml](config/config.yaml) to include it
4. Run evaluation with new prompt
5. Compare results

### Batch Processing Multiple Prompts

```python
# In your custom script
from src.llm_processor import LLMProcessor

processor = LLMProcessor("config/config.yaml", "config/prompts.json")

for prompt_name in ["direct_answer", "json_format", "concise_answer"]:
    processor.process_dataset(
        dataset_path="data/unified/temporal_qa_unified.jsonl",
        models_config=[{"model": "gpt-4o", "api_type": "openai"}],
        prompt_templates=[prompt_name]
    )
```

### Analyzing Specific Error Cases

```python
import jsonlines

# Load judged results
with jsonlines.open("outputs/judgements/judged_responses.jsonl") as f:
    results = list(f)

# Find incorrect answers
incorrect = [
    r for r in results
    if not r['judgments']['gpt-4o']['judgment']['correct']
]

# Analyze patterns
for item in incorrect:
    print(f"Q: {item['question']}")
    print(f"Correct: {item['answers']}")
    print(f"Model: {item['llm_responses']['gpt-4o']['content']}")
    print()
```

## Troubleshooting

### API Key Issues

**Error**: "Authentication failed"
**Solution**: Check `.env` file and ensure API keys are correct

### Rate Limiting

**Error**: "Rate limit exceeded"
**Solution**:
- Increase delay in config: `rate_limit: {delay: 1.0}`
- Use smaller batch sizes
- Upgrade API tier

### Memory Issues with Large Datasets

**Solution**:
- Reduce `samples_per_dataset` in config
- Process datasets individually
- Use streaming for large files

### vLLM Connection Issues

**Error**: "Connection refused"
**Solution**:
- Ensure vLLM server is running
- Check port and host settings
- Verify firewall settings

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{temporal_qa_eval,
  title={Temporal QA Evaluation Framework},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/temporal_qa_evaluation}
}
```

## Dataset Citations

- **TimeQA**: [Citation from dataset page]
- **MultiTQ**: [Citation from dataset page]
- **NewsQA**: [Citation from dataset page]
- **ExaQT**: [Citation from dataset page]
- **FAITH**: [Citation from dataset page]

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## License

MIT License - see LICENSE file for details

## Acknowledgments

This project builds on the excellent work of:
- HuggingFace Datasets team
- OpenAI, Google, and other LLM providers
- The temporal QA research community

## Contact

For questions or issues:
- Open an issue on GitHub
- Email: your.email@example.com

---

**Happy Evaluating! 🚀**
